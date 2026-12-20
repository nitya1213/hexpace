"""SHAP explanations for the final tree model.

SHAP values are additive contributions on the model's output scale, which here is
log1p(seconds). For a trip: ``base_value + sum(shap) = predicted log1p(duration)``.
A contribution of +0.10 therefore means "multiplies the predicted duration by ~e^0.10 ≈ 1.105
relative to the reference". Contributions describe the *model's* behaviour, not causal effects
of the real world: correlated features share credit, and the model never observed interventions.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from src.features.catalog import group, label  # noqa: E402
from src.models.regression import TrainedModel  # noqa: E402

DARK_BG, PANEL, TEXT, MUTED, CYAN, ROSE = "#0b1220", "#111a2e", "#e6edf7", "#8a97b0", "#2dd4bf", "#fb7185"


class ShapExplainer:
    def __init__(self, model: TrainedModel):
        self.model = model
        self.explainer = shap.TreeExplainer(model.estimator)
        ev = self.explainer.expected_value
        self.base_value = float(np.atleast_1d(ev)[0])

    def values(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.explainer.shap_values(X[self.model.feature_cols].to_numpy(np.float32)))

    def explain_row(self, X_row: pd.DataFrame) -> dict:
        """Local explanation for a single trip, sorted by absolute contribution."""
        sv = self.values(X_row)[0]
        feats = self.model.feature_cols
        pred_log = self.base_value + float(sv.sum())
        contributions = sorted(
            (
                {
                    "feature": f,
                    "label": label(f),
                    "group": group(f),
                    "value": float(X_row.iloc[0][f]),
                    "shap": float(v),
                    "multiplier": float(np.exp(v)),
                }
                for f, v in zip(feats, sv)
            ),
            key=lambda r: -abs(r["shap"]),
        )
        return {
            "base_value_log": self.base_value,
            "base_seconds": float(np.expm1(self.base_value)),
            "prediction_log": pred_log,
            "prediction_seconds": float(np.expm1(pred_log)),
            "contributions": contributions,
        }


def global_importance(
    sv: np.ndarray, X: pd.DataFrame, feature_cols: list[str], gain: np.ndarray | None
) -> pd.DataFrame:
    mean_abs = np.abs(sv).mean(axis=0)
    # Direction: correlation between a feature's value and its SHAP contribution.
    direction = []
    for j, f in enumerate(feature_cols):
        x = X[f].to_numpy(float)
        direction.append(float(np.corrcoef(x, sv[:, j])[0, 1]) if np.std(x) > 0 and np.std(sv[:, j]) > 0 else 0.0)
    df = pd.DataFrame(
        {
            "feature": feature_cols,
            "label": [label(f) for f in feature_cols],
            "group": [group(f) for f in feature_cols],
            "mean_abs_shap": mean_abs,
            "value_shap_correlation": direction,
        }
    )
    if gain is not None:
        df["gain_importance_share"] = gain / gain.sum()
    df["shap_share"] = df["mean_abs_shap"] / df["mean_abs_shap"].sum()
    return df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def beeswarm_payload(
    sv: np.ndarray, X: pd.DataFrame, feature_cols: list[str], top: list[str], n_points: int, seed: int
) -> list[dict]:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(n_points, len(X)), replace=False)
    out = []
    for f in top:
        j = feature_cols.index(f)
        x = X[f].to_numpy(float)[idx]
        lo, hi = np.nanpercentile(x, [2, 98])
        norm = np.clip((x - lo) / (hi - lo), 0, 1) if hi > lo else np.full_like(x, 0.5)
        out.append(
            {
                "feature": f,
                "label": label(f),
                "shap": np.round(sv[idx, j], 4).tolist(),
                "value_norm": np.round(norm, 3).tolist(),
            }
        )
    return out


def _style_dark(fig):
    fig.patch.set_facecolor(DARK_BG)
    for ax in fig.axes:
        ax.set_facecolor(DARK_BG)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)
        for spine in ax.spines.values():
            spine.set_color("#24324d")


def save_static_plots(
    sv: np.ndarray, X: pd.DataFrame, feature_cols: list[str], base_value: float, example_idx: int, out_dir: Path
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [label(f) for f in feature_cols]
    Xd = X[feature_cols].copy()
    Xd.columns = names
    paths = {}

    shap.summary_plot(sv, Xd, show=False, max_display=15, plot_size=(9, 7), color_bar_label="Feature value")
    fig = plt.gcf()
    _style_dark(fig)
    fig.axes[0].set_xlabel("SHAP value (impact on log1p duration)")
    paths["summary"] = str(out_dir / "shap_summary.png")
    fig.savefig(paths["summary"], dpi=160, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)

    explanation = shap.Explanation(
        values=sv[example_idx], base_values=base_value, data=Xd.iloc[example_idx].to_numpy(), feature_names=names
    )
    plt.figure()
    shap.plots.waterfall(explanation, max_display=12, show=False)
    fig = plt.gcf()
    fig.set_size_inches(9, 6.5)
    _style_dark(fig)
    paths["waterfall"] = str(out_dir / "shap_waterfall_example.png")
    fig.savefig(paths["waterfall"], dpi=160, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)

    imp = np.abs(sv).mean(axis=0)
    order = np.argsort(imp)[-15:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([names[i] for i in order], imp[order], color=CYAN)
    ax.set_xlabel("mean |SHAP| (log1p seconds)")
    ax.set_title("Global feature importance (SHAP)")
    _style_dark(fig)
    paths["bar"] = str(out_dir / "shap_importance_bar.png")
    fig.savefig(paths["bar"], dpi=160, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    return paths
