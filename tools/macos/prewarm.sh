#!/bin/sh
# Pre-translate and pre-compile pipelines for a title into the on-disk DXIL
# shader cache and Metal binary archive cache before playing.
#
# Usage:
#   tools/macos/prewarm.sh [options] /path/to/your/title/executable.exe [extra run.sh args...]
#
# Options:
#   --mode auto|early|active|fast|all
#       auto (default): uses `early` when `early-pipelines.txt` already exists
#                       (compiles only recorded gameplay pipelines, fastest!),
#                       or `active` on a cold cache (compiles compute, mesh, and
#                       screen-pass pipelines without flooding 50,000+ unused
#                       graphics variants).
#       early:          precompile only `early-pipelines.txt` recorded pipelines.
#       active / fast:  precompile `early-pipelines.txt` plus all compute, mesh,
#                       and screen-pass pipelines.
#       all:            precompile every created pipeline (prioritizing `early`
#                       and active pipelines in Tier 1 ahead of Tier 2 background).
#   --offline-shaders   first run `gdk-run translate --cache` on the title's
#                       folder to pre-translate standalone DXBC/DXIL containers.
#   --timeout <secs>    max seconds to wait (default: PALMERA_PREWARM_TIMEOUT or 600).
#   --flush-wait <secs> quiet wait after compilation finishes so Metal binary
#                       archive shards flush cleanly to disk (default: 20).
#
# Environment overrides:
#   PALMERA_PREWARM=early|active|all  overrides `--mode`
#   PALMERA_PREWARM_ALL=1             legacy alias for `--mode all`
#   PALMERA_PREWARM_TIMEOUT=600       max seconds to wait
#   PALMERA_KEYS='30:Enter:0.6'       auto-advance past a title screen during prewarm
#   PALMERA_CACHE_DIR=...             custom DXIL / early-pipelines cache path
#   PALMERA_METAL_CACHE=...           custom Metal binary archive cache path
set -eu
cd "$(dirname "$0")/../.."

usage() {
    echo "Usage: $0 [--mode auto|early|active|fast|all] [--offline-shaders] [--timeout SECS] [--flush-wait SECS] /path/to/title.exe [extra run.sh args...]" >&2
    exit 1
}

MODE="${PALMERA_PREWARM:-}"
OFFLINE_SHADERS=0
TIMEOUT="${PALMERA_PREWARM_TIMEOUT:-600}"
FLUSH_WAIT="${PALMERA_PREWARM_FLUSH_WAIT:-20}"

while [ $# -gt 0 ]; do
    case "$1" in
        --mode)
            [ $# -ge 2 ] || usage
            MODE="$2"
            shift 2
            ;;
        --mode=*)
            MODE="${1#*=}"
            shift
            ;;
        --offline-shaders)
            OFFLINE_SHADERS=1
            shift
            ;;
        --timeout)
            [ $# -ge 2 ] || usage
            TIMEOUT="$2"
            shift 2
            ;;
        --timeout=*)
            TIMEOUT="${1#*=}"
            shift
            ;;
        --flush-wait)
            [ $# -ge 2 ] || usage
            FLUSH_WAIT="$2"
            shift 2
            ;;
        --flush-wait=*)
            FLUSH_WAIT="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            ;;
        --)
            shift
            break
            ;;
        -*)
            echo "palmera prewarm: unknown option: $1" >&2
            usage
            ;;
        *)
            break
            ;;
    esac
done

[ $# -ge 1 ] || usage
EXE="$1"
shift

# Resolve effective mode: respect explicit --mode / PALMERA_PREWARM, legacy
# PALMERA_PREWARM_ALL=1, or auto-detect based on whether early-pipelines.txt exists.
if [ -z "$MODE" ]; then
    if [ "${PALMERA_PREWARM_ALL:-0}" = "1" ]; then
        MODE="all"
    else
        MODE="auto"
    fi
fi

EARLY_FILE=""
if [ -n "${PALMERA_CACHE_DIR:-}" ]; then
    EARLY_FILE="$PALMERA_CACHE_DIR/shaders/early-pipelines.txt"
else
    WINEPREFIX_EFF="${WINEPREFIX:-$HOME/Library/Caches/palmera/wineprefix}"
    CANDIDATE="$WINEPREFIX_EFF/drive_c/users/$USER/AppData/Local/palmera/cache/shaders/early-pipelines.txt"
    [ -s "$CANDIDATE" ] && EARLY_FILE="$CANDIDATE"
fi

if [ "$MODE" = "auto" ]; then
    if [ -n "$EARLY_FILE" ] && [ -s "$EARLY_FILE" ]; then
        EARLY_COUNT=$(wc -l < "$EARLY_FILE" | tr -d ' ')
        MODE="early"
        echo "palmera prewarm: found $EARLY_COUNT recorded gameplay pipelines in early-pipelines.txt -> using mode=early"
    else
        MODE="active"
        echo "palmera prewarm: no early-pipelines.txt yet (cold cache) -> using mode=active (compute/mesh/screen)"
    fi
fi

case "$MODE" in
    early|active|fast|all) ;;
    *)
        echo "palmera prewarm: invalid mode '$MODE' (expected auto, early, active, fast, or all)" >&2
        exit 1
        ;;
esac

if [ "$OFFLINE_SHADERS" = "1" ]; then
    TITLE_DIR="$(dirname "$EXE")"
    echo "palmera prewarm: pre-translating standalone DXBC/DXIL shaders in $TITLE_DIR..."
    PALMERA_GPU="${PALMERA_GPU:-metal}" tools/macos/run.sh translate --cache "$TITLE_DIR"
fi

LOG="$(mktemp -t palmera-prewarm.XXXXXX.log)"
PID=""
cleanup() {
    if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
        kill -TERM "$PID" 2>/dev/null || true
        wait "$PID" 2>/dev/null || true
    fi
    rm -f "$LOG"
}
trap cleanup EXIT INT TERM

echo "palmera prewarm: launching with PALMERA_PREWARM=$MODE (timeout=${TIMEOUT}s, flush_wait=${FLUSH_WAIT}s)..."

PALMERA_GPU="${PALMERA_GPU:-metal}" \
PALMERA_PREWARM="$MODE" \
PALMERA_PREWARM_BOOST=1 \
PALMERA_PREWARM_PROGRESS=1 \
PALMERA_LOG=info \
PALMERA_METAL_RETINA=0 \
PALMERA_WINDOW_MAX="${PALMERA_WINDOW_MAX:-1280x720}" \
  tools/macos/run.sh run --execute "$EXE" "$@" >"$LOG" 2>&1 &
PID=$!

ELAPSED=0
IDLE=0
LAST_LINE=""
NOTED_EARLY=0
NOTED_EARLY_DONE=0
while kill -0 "$PID" 2>/dev/null && [ "$ELAPSED" -lt "$TIMEOUT" ]; do
    sleep 5
    ELAPSED=$((ELAPSED + 5))

    if [ "$NOTED_EARLY" -eq 0 ]; then
        EARLY_LINE=$(grep 'title pipelines to start early' "$LOG" 2>/dev/null | tail -n 1 || true)
        if [ -n "$EARLY_LINE" ]; then
            echo "  [${ELAPSED}s] $EARLY_LINE"
            NOTED_EARLY=1
        fi
    fi

    if [ "$NOTED_EARLY_DONE" -eq 0 ]; then
        EARLY_DONE_LINE=$(grep 'prewarm early pipelines complete' "$LOG" 2>/dev/null | tail -n 1 || true)
        if [ -n "$EARLY_DONE_LINE" ]; then
            echo "  [${ELAPSED}s] $EARLY_DONE_LINE"
            NOTED_EARLY_DONE=1
        fi
    fi

    PROG=$(grep 'prewarm progress' "$LOG" 2>/dev/null | tail -n 1 || true)
    PIPES=$(grep -o 'pipelines=\[[^]]*\]' "$LOG" 2>/dev/null | tail -n 1 || true)
    CUR="${PROG:-$PIPES}"
    if [ -n "$CUR" ] && [ "$CUR" != "$LAST_LINE" ]; then
        echo "  [${ELAPSED}s] $CUR"
        LAST_LINE="$CUR"
        IDLE=0
    elif [ -n "$CUR" ] || grep -q 'host pipelines all made' "$LOG" 2>/dev/null; then
        IDLE=$((IDLE + 5))
    fi

    # Stop cleanly once compilation has drained and stayed quiet for FLUSH_WAIT
    # seconds so Metal's 15s binary archive save timer flushes every shard.
    if [ "$IDLE" -ge "$FLUSH_WAIT" ]; then
        if grep -q 'host pipelines all made' "$LOG" 2>/dev/null; then
            echo "palmera prewarm: all queued pipelines compiled in ${ELAPSED}s!"
            break
        elif [ "$MODE" != "all" ] && [ "$NOTED_EARLY_DONE" -eq 1 ]; then
            echo "palmera prewarm: all early/active pipelines compiled in ${ELAPSED}s!"
            break
        fi
    fi
done

if [ "$ELAPSED" -ge "$TIMEOUT" ] && kill -0 "$PID" 2>/dev/null; then
    echo "palmera prewarm: reached timeout (${TIMEOUT}s); stopping cleanly." >&2
fi

kill -TERM "$PID" 2>/dev/null || true
wait "$PID" 2>/dev/null || true
PID=""

METAL_CACHE_DIR="${PALMERA_METAL_CACHE:-$HOME/Library/Caches/palmera/metal-cache}"
if [ -d "$METAL_CACHE_DIR" ]; then
    METAL_SZ=$(du -sh "$METAL_CACHE_DIR" 2>/dev/null | awk '{print $1}')
    echo "palmera prewarm: Metal archive cache $METAL_CACHE_DIR ($METAL_SZ)"
fi
echo "palmera prewarm: done. Your shader and Metal caches are now warm."
