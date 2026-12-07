#!/bin/bash
# Sunshine / Moonlight 4K TV launcher for Palmera on Apple Silicon macOS.
#
# Usage (from ~/.config/sunshine/apps.json):
#   sunshine-launch.sh prepare                                 # optional BetterDisplay 16:9 4K60 switch
#   sunshine-launch.sh launch /path/to/title.exe [run.sh args] # launch title with 4K TV defaults
#   sunshine-launch.sh restore                                 # restore original display mode
#
# Optional BetterDisplay env vars for 16:9 4K60 virtual display switching:
#   PALMERA_TV_VIRTUAL_DISPLAY="TV 4K"       # name of your 16:9 BetterDisplay virtual screen
#   PALMERA_TV_TARGET_UUID="<display-uuid>"  # physical display UUID to mirror onto
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"

better_display="/Applications/BetterDisplay.app/Contents/MacOS/BetterDisplay"
virtual_name="${PALMERA_TV_VIRTUAL_DISPLAY:-}"
target_uuid="${PALMERA_TV_TARGET_UUID:-}"
state="${PALMERA_TV_STATE:-$HOME/.config/sunshine/palmera-display.previous}"
sunshine_log="${PALMERA_SUNSHINE_LOG:-$HOME/.config/sunshine/sunshine.log}"

get_mode() {
    "$better_display" get "-uuid=$target_uuid" -displayModeNumber
}

set_mode() {
    "$better_display" set "-uuid=$target_uuid" "-displayModeNumber=$1" >&2
    for _ in {1..20}; do
        if [[ "$(get_mode)" == "$1" ]]; then
            return 0
        fi
        sleep 0.15
    done
    return 1
}

start_better_display() {
    [[ -x "$better_display" ]] || return 1
    if ! /usr/bin/pgrep -fxq "$better_display"; then
        /usr/bin/open -g -b pro.betterdisplay.BetterDisplay || return 1
        for _ in {1..30}; do
            if /usr/bin/pgrep -fxq "$better_display" && "$better_display" get "-uuid=$target_uuid" -connected >/dev/null 2>&1; then
                return 0
            fi
            sleep 0.25
        done
        return 1
    fi
}

prepare_4k() {
    local vd="-name=$virtual_name"
    "$better_display" set "$vd" -connected=on >&2 || return 1
    local mode=""
    for _ in {1..20}; do
        mode=$("$better_display" get "$vd" -objectType=display -displayModeNumber 2>/dev/null) || true
        if [[ "$mode" =~ ^[0-9]+$ ]]; then
            break
        fi
        sleep 0.15
    done
    [[ "$mode" =~ ^[0-9]+$ ]] || return 1
    "$better_display" set "$vd" -objectType=display -resolution=1920x1080 -hiDPI=on -refreshRate=60Hz >&2 || return 1
    "$better_display" set "$vd" -objectType=display -mirror=on "-targetUUID=$target_uuid" >&2 || return 1
    for _ in {1..20}; do
        if [[ "$("$better_display" get "$vd" -objectType=display -main)" == true ]]; then
            return 0
        fi
        sleep 0.15
    done
    return 1
}

disconnect_virtual_display() {
    local vd="-name=$virtual_name"
    if [[ "$("$better_display" get "$vd" -connected 2>/dev/null || true)" == *on* ]]; then
        "$better_display" set "$vd" -mirror=off >&2 || true
        "$better_display" set "$vd" -connected=off >&2 || return 1
        for _ in {1..20}; do
            if [[ "$("$better_display" get "$vd" -connected 2>/dev/null || true)" == off ]]; then
                return 0
            fi
            sleep 0.15
        done
        return 1
    fi
}

bring_to_front() {
    local parent_pid="$1"
    local tries=0
    while [[ "$tries" -lt 180 ]] && kill -0 "$parent_pid" 2>/dev/null; do
        for pid in $(/usr/bin/pgrep -f 'gdk-run\.exe' || true); do
            local windows
            windows=$(/usr/bin/osascript -e "tell application \"System Events\" to count windows of (first process whose unix id is $pid)" 2>/dev/null || echo 0)
            if [[ "${windows:-0}" -gt 0 ]]; then
                /usr/bin/osascript -e "tell application \"System Events\" to set frontmost of (first process whose unix id is $pid) to true" >/dev/null 2>&1 || true
                return 0
            fi
        done
        sleep 1
        tries=$((tries + 1))
    done
}

watch_stream() {
    local line
    while IFS= read -r line; do
        case "$line" in
            *"Info: New streaming session started "*) "$0" prepare || true ;;
            *"Info: CLIENT DISCONNECTED"|*"Info: "*"Ping Timeout") "$0" restore || true ;;
        esac
    done
}

cleanup() {
    if [[ -n "${game_pid:-}" ]] && kill -0 "$game_pid" 2>/dev/null; then
        kill -TERM "$game_pid" 2>/dev/null || true
    fi
    if [[ -n "${exe_base:-}" ]] && /usr/bin/pgrep -fq "gdk-run\.exe.*$exe_base"; then
        /usr/bin/pkill -TERM -f "gdk-run\.exe.*$exe_base" 2>/dev/null || true
        for _ in {1..25}; do
            /usr/bin/pgrep -fq "gdk-run\.exe.*$exe_base" || break
            sleep 0.2
        done
    fi
    kill "${watcher:-}" "${log_follower:-}" "${focus_pid:-}" 2>/dev/null || true
    wait "${watcher:-}" "${log_follower:-}" "${focus_pid:-}" 2>/dev/null || true
}

case "${1:-}" in
    launch)
        shift
        if [[ $# -lt 1 ]]; then
            printf 'Usage: %s launch /path/to/title.exe [extra run.sh args]\n' "$0" >&2
            exit 2
        fi
        exe="$1"
        shift
        exe_base="$(basename -- "$exe")"
        if /usr/bin/pgrep -fq "gdk-run\.exe.*$exe_base"; then
            printf 'Close the existing %s instance before starting it from Sunshine.\n' "$exe_base" >&2
            exit 1
        fi
        if [[ -n "$virtual_name" && -n "$target_uuid" && -f "$sunshine_log" ]]; then
            exec 3< <(exec /usr/bin/tail -n 0 -F "$sunshine_log")
            log_follower=$!
            watch_stream <&3 &
            watcher=$!
        fi
        trap cleanup EXIT
        trap 'exit 143' TERM INT

        export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"
        export PALMERA_GPU="${PALMERA_GPU:-metal}"
        export PALMERA_FULLSCREEN="${PALMERA_FULLSCREEN:-1}"
        export PALMERA_METAL_RETINA="${PALMERA_METAL_RETINA:-backing}"
        export PALMERA_METAL_PRESENT_UPSCALE="${PALMERA_METAL_PRESENT_UPSCALE:-1}"
        export PALMERA_BVH_BUILDER="${PALMERA_BVH_BUILDER:-0}"
        export PALMERA_FIDELITYFX_METALFX="${PALMERA_FIDELITYFX_METALFX:-temporal}"
        export PALMERA_METALFX_SHARPNESS="${PALMERA_METALFX_SHARPNESS:-0.35}"
        export PALMERA_METAL_STRETCH="${PALMERA_METAL_STRETCH:-0}"
        export PALMERA_METALFX_FG="${PALMERA_METALFX_FG:-1}"
        export PALMERA_METAL_VSYNC="${PALMERA_METAL_VSYNC:-1}"
        export PALMERA_METAL_FPS_OVERLAY="${PALMERA_METAL_FPS_OVERLAY:-0}"
        export PALMERA_ONE_PAD="${PALMERA_ONE_PAD:-1}"
        export PALMERA_AUDIO_FOLLOW_DEFAULT="${PALMERA_AUDIO_FOLLOW_DEFAULT:-1}"

        if [[ "$PALMERA_FULLSCREEN" = 1 ]]; then
            bring_to_front "$$" &
            focus_pid=$!
        fi
        cd "$REPO_ROOT"
        if [[ -n "${log_follower:-}" ]]; then
            tools/macos/run.sh run --execute "$exe" "$@" 3<&- &
        else
            tools/macos/run.sh run --execute "$exe" "$@" &
        fi
        game_pid=$!
        wait "$game_pid"
        ;;
    prepare)
        [[ -n "$virtual_name" && -n "$target_uuid" ]] || exit 0
        [[ ! -f "$state" ]] || exit 0
        start_better_display || exit 1
        if [[ "$("$better_display" get "-uuid=$target_uuid" -connected)" != on ]]; then
            exit 0
        fi
        current=$(get_mode)
        [[ "$current" =~ ^[0-9]+$ ]]
        mkdir -p "$(dirname -- "$state")"
        printf '%s\n' "$current" > "$state"
        if ! prepare_4k; then
            "$0" restore || true
            exit 1
        fi
        ;;
    restore)
        [[ -n "$virtual_name" && -n "$target_uuid" ]] || exit 0
        [[ -f "$state" ]] || exit 0
        start_better_display || exit 1
        previous=$(<"$state")
        [[ "$previous" =~ ^[0-9]+$ ]]
        disconnect_virtual_display
        if [[ "$(get_mode)" != "$previous" ]]; then
            set_mode "$previous"
        fi
        rm -f "$state"
        ;;
    *)
        printf 'Usage: %s prepare|launch|restore ...\n' "$0" >&2
        exit 2
        ;;
esac
