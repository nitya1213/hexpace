"""!
@file src/pipeline/train_pipeline.py
@brief End-to-end, reproducible training pipeline.

@code
    python run.py pipeline
@endcode

Stages: data quality -> features -> H3 resolution experiment -> leakage audit ->
model comparison & experiments -> tuning -> final model -> rolling backtest -> quantile models
+ conformal calibration -> single holdout evaluation -> reliability analytics -> zone discovery
-> SHAP -> versioned artifacts and app payloads.

@author nitya
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.data.loader import file_fingerprint, load_raw_trips
from src.data.quality import run_quality_audit
from src.evaluation import reliability as REL
from src.evaluation.metrics import error_distribution, interval_metrics, regression_metrics
from src.explainability.shap_analysis import (
    ShapExplainer,
    beeswarm_payload,
    global_importance,
    save_static_plots,
)
from src.features import leakage as LEAK
from src.features.pipeline import all_resolutions, build_base_frame, build_training_features, history_events
from src.geospatial.clustering import choose_zone_resolution, zone_resolution_table
from src.geospatial.zones import load_taxi_zones
from src.models import experiments as EXP
from src.models import regression as R
from src.models.artifacts import environment_info, new_run
from src.models.quantile import QuantileEnsemble
from src.pipeline import figures as FIG
from src.pipeline import payloads as PAY
from src.pipeline import stages as ST
from src.utils.config import Config
from src.utils.logging import get_logger, log_duration

logger = get_logger(__name__)


def _gain_importance(model: R.TrainedModel) -> np.ndarray | None:
    """!
    @brief Split-gain feature importance of a LightGBM or XGBoost model.
    @param model Trained model wrapper; its estimator is inspected for `booster_` (LightGBM) or
           `get_booster` (XGBoost).
    @return Gain per feature in `model.feature_cols` order (0 for features XGBoost never split
            on), or `None` for other estimators.
    @throws None.
    """
    est = model.estimator
    if hasattr(est, "booster_"):
        return est.booster_.feature_importance(importance_type="gain").astype(float)
    if hasattr(est, "get_booster"):
        score = est.get_booster().get_score(importance_type="gain")
        return np.array([score.get(f"f{i}", 0.0) for i in range(len(model.feature_cols))])
    return None


def run_pipeline(config: Config) -> str:
    """!
    @brief Run the full training and analytics pipeline and publish a new artifact version.

    Loads and audits the raw trips, builds features, chooses the H3 resolution, runs the
    leakage audit, model comparison, target-transform and split experiments and random-search
    tuning, selects LightGBM or XGBoost by validation RMSLE and refits it on the full training
    window, runs a rolling-origin backtest, fits and conformally calibrates quantile models,
    evaluates once on the June holdout, computes reliability analytics, zone clustering, SHAP
    explanations and figures, then saves models, metrics and app payloads and marks the
    version as latest.
    @param config Project configuration.
    @return The published artifact version string.
    @throws RuntimeError If the leakage audit fails.
    @throws DatasetNotFoundError If the raw training file does not exist.
    """
    t0 = time.perf_counter()
    seed = int(config["project"]["random_seed"])
    art = new_run(config)
    logger.info("Starting pipeline run %s", art.version)
    viz = art.dir("visualizations")

    # ------------------------------------------------------------------ 1. data
    with log_duration(logger, "Load + quality audit"):
        raw = load_raw_trips(config, "train")
        quality = run_quality_audit(raw, config)
        inp_mask = quality.input_valid_mask.to_numpy()
        inp = raw.loc[inp_mask].reset_index(drop=True)
        clean_mask = quality.clean_mask.to_numpy()[inp_mask]
        clean_trips = inp.loc[clean_mask].reset_index(drop=True)
    art.save_json(quality.report, "metrics", "data_quality")

    # -------------------------------------------------------------- 2. features
    h3cfg = config["features"]["h3"]
    offset = h3cfg["route_resolution_offset"]
    candidates = list(h3cfg["candidate_resolutions"])
    all_res = all_resolutions(config)
    with log_duration(logger, "Base features"):
        base = build_base_frame(inp, config, all_res)
        base["trip_duration"] = inp["trip_duration"].to_numpy()
        base["is_clean"] = clean_mask
    clean_series = pd.Series(clean_mask)

    def build(res: int):
        """!
        @brief Build the training features and temporal splits at one H3 resolution.
        @param res Candidate H3 cell resolution.
        @return `(frame, feature_cols, splits)` for that resolution.
        @throws None.
        """
        fs = build_training_features(base, clean_trips, clean_series, config, res)
        return fs.frame, fs.feature_cols, EXP.make_splits(fs.frame, config)

    # ------------------------------------------------ 3. H3 resolution experiment
    with log_duration(logger, "H3 resolution experiment"):
        res_exp = EXP.resolution_experiment(build, candidates, config, seed)
    cell_res = res_exp["chosen_resolution"]
    route_res = cell_res - offset
    logger.info("Chosen H3 resolution: r%d (routes r%d)", cell_res, route_res)

    fs = build_training_features(base, clean_trips, clean_series, config, cell_res)
    frame, cols = fs.frame, fs.feature_cols
    sp = EXP.make_splits(frame, config)
    split_summary = sp.summary(frame)
    logger.info("Splits: %s", {k: v["rows"] for k, v in split_summary.items()})

    # ------------------------------------------------------------ 4. leakage audit
    with log_duration(logger, "Leakage audit"):
        events = history_events(base.loc[clean_mask].reset_index(drop=True), clean_trips)
        q_idx = EXP.sample_idx(np.arange(len(frame)), 150_000, seed)
        key_cols = sorted({k for s in fs.history.specs for k in s.keys} | {"query_date"})
        pit = LEAK.point_in_time_test(
            fs.history,
            events,
            frame.iloc[q_idx][key_cols],
            cutoff=pd.Timestamp(config["split"]["train_end"]) + pd.Timedelta(days=1),
            seed=seed,
        )
        tr_s = EXP.sample_idx(sp.train, 200_000, seed)
        leakage = {
            "static": LEAK.static_audit(cols),
            "point_in_time": pit,
            "target_proxy": LEAK.target_proxy_check(frame.iloc[tr_s], cols, frame["trip_duration"].iloc[tr_s]),
        }
        leakage["passed"] = all(leakage[k]["passed"] for k in ("static", "point_in_time", "target_proxy"))
    if not leakage["passed"]:
        raise RuntimeError(f"Leakage audit failed: {leakage}")
    art.save_json(leakage, "metrics", "leakage_audit")

    # ------------------------------------------------------ 5. model experiments
    with log_duration(logger, "Model comparison"):
        comparison = EXP.model_comparison(frame, cols, sp, config, seed)
    with log_duration(logger, "Target transform experiment"):
        target_exp = EXP.target_transform_experiment(frame, cols, sp, config, seed)
    with log_duration(logger, "Split strategy experiment"):
        split_exp = EXP.split_strategy_experiment(frame, cols, sp, config, seed)

    # ------------------------------------------------------------- 6. tuning
    n_iter = int(config["models"]["tuning"]["n_iter"])
    with log_duration(logger, "LightGBM random search"):
        lgb_search = EXP.random_search(frame, cols, sp, config, seed, "lightgbm", n_iter)
    with log_duration(logger, "XGBoost random search"):
        xgb_search = EXP.random_search(frame, cols, sp, config, seed, "xgboost", max(4, n_iter // 2))

    # ---------------------------------------------------- 7. final candidates
    X_fit, y_fit = frame.iloc[sp.fit], frame["trip_duration"].to_numpy()[sp.fit].astype(float)
    X_es, y_es = frame.iloc[sp.early_stop], frame["trip_duration"].to_numpy()[sp.early_stop].astype(float)
    candidates_final = {}
    with log_duration(logger, "Final LightGBM candidate (full fit slice)"):
        candidates_final["lightgbm"] = R.fit_lightgbm(
            X_fit, y_fit, cols, EXP.lgbm_params(config, **lgb_search["best_params"]), seed, X_es, y_es
        )
    with log_duration(logger, "Final XGBoost candidate (full fit slice)"):
        candidates_final["xgboost"] = R.fit_xgboost(
            X_fit, y_fit, cols, EXP.xgb_params(config, **xgb_search["best_params"]), seed, X_es, y_es
        )
    cand_metrics = {k: EXP.evaluate(m, frame, sp.val) for k, m in candidates_final.items()}
    for k, m in candidates_final.items():
        comparison.append(
            {
                "key": f"{k}_tuned",
                "model": m.name,
                "stage": "tuned (full train slice, lr=0.05)",
                "train_rows": len(sp.fit),
                "fit_seconds": m.fit_seconds,
                "best_iteration": m.best_iteration,
                **{f"val_{mk}": mv for mk, mv in cand_metrics[k].items()},
            }
        )
    selected_key = min(cand_metrics, key=lambda k: cand_metrics[k]["rmsle"])
    logger.info("Selected %s by validation RMSLE (%.4f)", selected_key, cand_metrics[selected_key]["rmsle"])

    with log_duration(logger, "Refit selected model on the full training window"):
        X_train = frame.iloc[sp.train]
        y_train = frame["trip_duration"].to_numpy()[sp.train].astype(float)
        final = R.refit_with_iterations(candidates_final[selected_key], X_train, y_train, seed)
    val_metrics = EXP.evaluate(final, frame, sp.val)
    comparison.append(
        {
            "key": "final",
            "model": final.name,
            "stage": "final (refit on Jan 29 - Apr 30)",
            "train_rows": len(sp.train),
            "fit_seconds": final.fit_seconds,
            "best_iteration": final.best_iteration,
            **{f"val_{mk}": mv for mk, mv in val_metrics.items()},
        }
    )
    selected_params = (lgb_search if selected_key == "lightgbm" else xgb_search)["best_params"]

    with log_duration(logger, "Rolling-origin backtest"):
        base_params = (
            EXP.lgbm_params(config, **selected_params)
            if selected_key == "lightgbm"
            else EXP.xgb_params(config, **selected_params)
        )
        backtest = EXP.rolling_backtest(
            frame, cols, base_params, selected_key, config, seed, n_estimators=int(final.best_iteration)
        )

    # ------------------------------------------------------ 8. quantile models
    rel_cfg = config["reliability"]
    q_fit = EXP.sample_idx(sp.fit, rel_cfg["train_sample"], seed)
    q_params = EXP.lgbm_params(config, **lgb_search["best_params"], learning_rate=rel_cfg["learning_rate"])
    q_models = {}
    with log_duration(logger, "Quantile models"):
        for alpha in rel_cfg["quantiles"]:
            q_models[alpha] = R.fit_lightgbm(
                frame.iloc[q_fit],
                frame["trip_duration"].to_numpy()[q_fit].astype(float),
                cols,
                q_params,
                seed,
                X_es,
                y_es,
                objective="quantile",
                alpha=alpha,
                name=f"LightGBM quantile {alpha:.2f}",
            )
            logger.info("  q%.2f trees=%s", alpha, q_models[alpha].best_iteration)
    qens = QuantileEnsemble(q_models)
    X_val = frame.iloc[sp.val]
    y_val = frame["trip_duration"].to_numpy()[sp.val].astype(float)
    val_q_raw = qens.predict(X_val, calibrated=False)
    calibration = qens.calibrate(X_val, y_val)
    val_q = qens.predict(X_val)

    # --------------------------------------------- 9. single holdout evaluation
    with log_duration(logger, "Holdout evaluation (June, evaluated once)"):
        X_test = frame.iloc[sp.test]
        y_test = frame["trip_duration"].to_numpy()[sp.test].astype(float)
        test_pred_point = final.predict(X_test)
        test_metrics = regression_metrics(y_test, test_pred_point)
        test_all_metrics = EXP.evaluate(final, frame, sp.test_input_valid)
        test_q_raw = qens.predict(X_test, calibrated=False)
        test_q = qens.predict(X_test)
        baseline = R.fit_dummy(X_train, y_train, cols)
        test_baseline = regression_metrics(y_test, baseline.predict(X_test))
        intervals = {
            "validation_raw": interval_metrics(y_val, val_q_raw),
            "validation_calibrated": interval_metrics(y_val, val_q),
            "test_raw": interval_metrics(y_test, test_q_raw),
            "test_calibrated": interval_metrics(y_test, test_q),
            "calibration": calibration,
        }
    logger.info(
        "TEST: RMSLE=%.4f MAE=%.1fs MedAE=%.1fs | P90 coverage=%.3f",
        test_metrics["rmsle"],
        test_metrics["mae_s"],
        test_metrics["medae_s"],
        intervals["test_calibrated"]["quantiles"]["0.9"]["empirical_coverage"],
    )

    # Zone analytics need enough trips per zone for stable profiles, which is a different
    # trade-off from the model's feature resolution, so it gets its own data-driven choice.
    clean_frame = frame.loc[frame["is_clean"]].reset_index(drop=True)
    zone_res_table = zone_resolution_table(
        clean_frame, [r for r in all_res if r >= 7], config["clustering"]["min_trips_per_zone"]
    )
    zone_res_choice = choose_zone_resolution(zone_res_table)
    zone_res = zone_res_choice["resolution"]
    logger.info("Zone analytics resolution: r%d", zone_res)

    # --------------------------------------------------- 10. reliability analytics
    with log_duration(logger, "Reliability analytics"):
        val_pred = REL.prediction_frame(frame, sp.val, final.predict(X_val), val_q, zone_res, route_res)
        test_pred = REL.prediction_frame(frame, sp.test, test_pred_point, test_q, zone_res, route_res)
        segments = REL.segment_reports(test_pred, rel_cfg["min_trips_per_zone"])
        routes = REL.route_uncertainty(test_pred, rel_cfg["min_trips_per_route"])
        simulation = REL.eta_buffer_simulation(val_pred, test_pred)

    # ----------------------------------------------------- 11. zone discovery
    taxi_zones = load_taxi_zones(config.path("taxi_zones"))
    with log_duration(logger, "Zone profiling + clustering"):
        zone_result = ST.zone_analysis(clean_frame, zone_res, taxi_zones, config, seed)
        cluster_prof = ST.cluster_profiles(zone_result, clean_frame, test_pred, zone_res)
        route_cells = np.unique(np.concatenate([routes["route_from"], routes["route_to"]]))
        route_names = ST.name_cells(route_cells, taxi_zones)
        route_stats = ST.route_observed_stats(clean_frame, route_res)

    # ------------------------------------------------------------- 12. SHAP
    with log_duration(logger, "SHAP explanations"):
        explainer = ShapExplainer(final)
        g_idx = EXP.sample_idx(np.arange(len(X_test)), config["explainability"]["global_sample"], seed)
        X_g = X_test.iloc[g_idx]
        sv = explainer.values(X_g)
        additivity = float(np.max(np.abs(explainer.base_value + sv.sum(axis=1) - final.predict_raw(X_g))))
        importance = global_importance(sv, X_g, cols, _gain_importance(final))
        top = importance["feature"].head(15).tolist()
        beeswarm = beeswarm_payload(sv, X_g, cols, top, 1200, seed)
        ex_idx = EXP.sample_idx(np.arange(len(X_test)), config["explainability"]["local_examples"], seed + 7)
        example_rows = X_test.iloc[ex_idx]
        example_sv = explainer.values(example_rows)
        static = save_static_plots(sv, X_g, cols, explainer.base_value, 0, viz)
    logger.info("SHAP additivity max error: %.2e", additivity)

    # ------------------------------------------------------------ 13. figures
    fig_paths = {
        **static,
        "model_comparison": FIG.model_comparison(comparison, viz / "model_comparison.png"),
        "reliability_by_hour": FIG.reliability_by_hour(segments["by_hour"], viz / "reliability_by_hour.png"),
        "cluster_map": FIG.cluster_map(zone_result["zones"], taxi_zones, zone_result["names"], viz / "cluster_map.png"),
        "residuals": FIG.residuals(test_pred, viz / "residuals.png"),
    }

    # ------------------------------------------------- 14. artifacts & payloads
    snapshot = fs.history.snapshot()
    art.save_model(final, "point_model")
    art.save_model(qens, "quantile_ensemble")
    art.save_model(snapshot, "history_snapshot")
    art.save_model(route_stats, "route_observed_stats")

    experiments = {
        "resolution": {**res_exp, "table": res_exp["table"]},
        "comparison": comparison,
        "target_transform": target_exp,
        "split_strategy": split_exp,
        "tuning": {"lightgbm": lgb_search, "xgboost": xgb_search},
        "backtest": backtest,
        "selected": selected_key,
        "selected_params": selected_params,
        "zone_resolution": {"table": zone_res_table, **zone_res_choice},
    }
    model_card = {
        "version": art.version,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "data": {
            "source": "Kaggle NYC Taxi Trip Duration (train.csv)",
            "fingerprint": file_fingerprint(config.path("raw_train")),
            "sample_fraction": float(config.get("sample_fraction", 1.0)),
        },
        "config_fingerprint": config.fingerprint(),
        "environment": environment_info(),
        "h3": {"cell_resolution": cell_res, "route_resolution": route_res, "zone_resolution": zone_res},
        "features": cols,
        "point_model": {
            "name": final.name,
            "family": selected_key,
            "target_transform": final.target_transform,
            "params": final.params,
            "n_estimators": final.best_iteration,
        },
        "quantile_models": {
            "alphas": qens.alphas,
            "offsets_log": qens.offsets,
            "trees": {str(a): m.best_iteration for a, m in q_models.items()},
        },
        "splits": split_summary,
        "metrics": {
            "validation": val_metrics,
            "test": test_metrics,
            "test_input_valid": test_all_metrics,
            "test_baseline": test_baseline,
        },
        "history_snapshot_as_of": str(snapshot["as_of"].date()),
        "leakage_audit_passed": leakage["passed"],
        "shap_additivity_max_error": additivity,
        "pipeline_minutes": (time.perf_counter() - t0) / 60,
    }
    art.save_json(model_card, "models", "model_card")
    art.save_json(model_card, "metrics", "model_card")
    art.save_json(PAY.serialize_experiments(experiments), "metrics", "experiments")
    art.save_json(intervals, "metrics", "intervals")
    art.save_json(simulation, "metrics", "eta_simulation")

    PAY.write_app_payloads(
        art,
        ctx=PAY.PayloadContext(
            config=config,
            quality=quality.report,
            frame=frame,
            clean_frame=clean_frame,
            splits=sp,
            cell_res=cell_res,
            route_res=route_res,
            zone_res=zone_res,
            model_card=model_card,
            experiments=experiments,
            leakage=leakage,
            intervals=intervals,
            segments=segments,
            routes=routes,
            route_names=route_names,
            simulation=simulation,
            zone_result=zone_result,
            cluster_profiles=cluster_prof,
            importance=importance,
            beeswarm=beeswarm,
            explainer_base=explainer.base_value,
            example_rows=example_rows,
            example_sv=example_sv,
            example_actual=y_test[ex_idx],
            example_pred=test_pred_point[ex_idx],
            example_q={a: q[ex_idx] for a, q in test_q.items()},
            test_pred=test_pred,
            figures=fig_paths,
            error_hist=error_distribution(y_test, test_pred_point),
        ),
    )
    art.publish()
    logger.info("Pipeline finished in %.1f min -> %s", (time.perf_counter() - t0) / 60, art.version)
    return art.version
