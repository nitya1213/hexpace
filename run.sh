#!/usr/bin/env bash
# Start the web app on macOS/Linux, wait until it is healthy, open the browser. Ctrl+C stops it.
#
#   ./run.sh [--port N] [--bind ADDRESS] [--no-browser] [--timeout SECONDS]
#
#   --port N        port to serve on (default: MMI_PORT from .env, else 5055)
#   --bind ADDRESS  address to bind (default: MMI_HOST from .env, else 127.0.0.1)
#   --no-browser    do not open the browser (for CI and remote shells)
#   --timeout S     seconds to wait for the health check (default: 120)
set -euo pipefail
#
# @file run.sh
# @brief Launcher for macOS and Linux: start, health-check, open browser, stop on Ctrl+C.
# @author nitya
cd "$(dirname "$0")"

port=""
bind=""
open_browser=1
timeout=120
while [ $# -gt 0 ]; do
  case "$1" in
    --port) port="$2"; shift 2 ;;
    --bind) bind="$2"; shift 2 ;;
    --no-browser) open_browser=0; shift ;;
    --timeout) timeout="$2"; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
done

venv_python=".venv/bin/python"
if [ ! -x "$venv_python" ]; then
  echo "No .venv found. Run ./setup.sh first." >&2
  exit 1
fi

# Load .env (KEY=VALUE lines) without executing it; command-line options override it.
if [ -f .env ]; then
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%$'\r'}"
    if [[ "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)[[:space:]]*=[[:space:]]*(.*)$ ]]; then
      export "${BASH_REMATCH[1]}=${BASH_REMATCH[2]}"
    fi
  done < .env
fi
[ -n "$port" ] && export MMI_PORT="$port"
[ -n "$bind" ] && export MMI_HOST="$bind"
export MMI_PORT="${MMI_PORT:-5055}"
export MMI_HOST="${MMI_HOST:-127.0.0.1}"

# Health checks always go to IPv4 loopback, also when binding 0.0.0.0.
probe_host="$MMI_HOST"
[ "$probe_host" = "0.0.0.0" ] && probe_host="127.0.0.1"
url="http://${probe_host}:${MMI_PORT}"

printf '\033[36m==> Starting web app on %s:%s\033[0m\n' "$MMI_HOST" "$MMI_PORT"
"$venv_python" run.py serve &
server_pid=$!

stop() {
  if kill -0 "$server_pid" 2>/dev/null; then
    printf '\033[36m==> Stopping web app\033[0m\n'
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
}
trap stop EXIT
trap 'exit 130' INT TERM

status=""
deadline=$(( $(date +%s) + timeout ))
while [ "$(date +%s)" -lt "$deadline" ]; do
  if ! kill -0 "$server_pid" 2>/dev/null; then
    echo "The server exited before it became healthy." >&2
    exit 1
  fi
  status="$("$venv_python" -c "import json, sys, urllib.request; print(json.load(urllib.request.urlopen(sys.argv[1], timeout=2))['status'])" "$url/api/health" 2>/dev/null || true)"
  [ -n "$status" ] && break
  sleep 0.5
done
if [ "$status" != "ok" ]; then
  if [ -n "$status" ]; then
    echo "Health check says '$status': no trained artifacts. Run ./setup.sh." >&2
  else
    echo "The server did not become healthy within ${timeout} s." >&2
  fi
  exit 1
fi

printf '\033[32m==> Ready: %s\033[0m\n' "$url"
if [ "$open_browser" = 1 ]; then
  if command -v open >/dev/null 2>&1; then open "$url"
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$url" >/dev/null 2>&1 || true
  fi
fi
echo "Press Ctrl+C to stop."
wait "$server_pid"
