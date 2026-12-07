#!/bin/sh
# Pre-translate and pre-compile all created pipelines for a title into the
# on-disk DXIL and Metal binary archive caches before playing.
#
# Usage:
#   tools/macos/prewarm.sh /path/to/your/title/executable.exe [extra run.sh args...]
#
# Optional environment overrides:
#   MACBOX_PREWARM_TIMEOUT=600   max seconds to wait (default: 600)
#   MACBOX_KEYS='30:Enter:0.6'   auto-advance past a title screen during prewarm
#   MACBOX_CACHE_DIR=...         custom DXIL shader cache path
#   MACBOX_METAL_CACHE=...       custom Metal binary archive cache path
set -eu
cd "$(dirname "$0")/../.."
[ $# -ge 1 ] || {
    echo "Usage: $0 /path/to/your/title/executable.exe [extra run.sh args...]" >&2
    exit 1
}
EXE="$1"
shift
TIMEOUT="${MACBOX_PREWARM_TIMEOUT:-600}"
LOG="$(mktemp -t macbox-prewarm.XXXXXX.log)"
trap 'rm -f "$LOG"' EXIT

echo "macbox prewarm: launching with MACBOX_PREWARM_ALL=1 (timeout=${TIMEOUT}s)..."
echo "macbox prewarm: waiting for title to create and compile all pipelines..."

MACBOX_GPU="${MACBOX_GPU:-metal}" \
MACBOX_PREWARM_ALL=1 \
MACBOX_LOG=info \
MACBOX_METAL_RETINA=0 \
MACBOX_WINDOW_MAX="${MACBOX_WINDOW_MAX:-1280x720}" \
  tools/macos/run.sh run --execute "$EXE" "$@" >"$LOG" 2>&1 &
PID=$!

ELAPSED=0
IDLE=0
LAST_PIPES=""
while kill -0 "$PID" 2>/dev/null && [ "$ELAPSED" -lt "$TIMEOUT" ]; do
    sleep 5
    ELAPSED=$((ELAPSED + 5))
    PIPES=$(grep -o 'pipelines=\[[^]]*\]' "$LOG" 2>/dev/null | tail -n 1 || true)
    if [ -n "$PIPES" ] && [ "$PIPES" != "$LAST_PIPES" ]; then
        echo "  [${ELAPSED}s] $PIPES"
        LAST_PIPES="$PIPES"
        IDLE=0
    elif [ -n "$PIPES" ]; then
        IDLE=$((IDLE + 5))
    fi
    # Stop cleanly once `host pipelines all made` has fired and no new pipelines
    # have appeared for 20 seconds (ensures binary archive shards finish flushing).
    if [ "$IDLE" -ge 20 ] && grep -q 'host pipelines all made' "$LOG" 2>/dev/null; then
        echo "macbox prewarm: all created pipelines compiled ($LAST_PIPES) in ${ELAPSED}s!"
        break
    fi
done

kill -TERM "$PID" 2>/dev/null || true
wait "$PID" 2>/dev/null || true
echo "macbox prewarm: done. Your shader and Metal caches are now warm."
