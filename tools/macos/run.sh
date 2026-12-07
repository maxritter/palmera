#!/bin/sh
# Builds Palmera for Windows and runs it on macOS under CrossOver Wine.
# Defaults to the native Metal backend (PALMERA_GPU=metal) with Apple Silicon
# compatibility switches enabled; any environment variable you set wins.
#
# Usage:
#   tools/macos/run.sh config
#   tools/macos/run.sh inspect /path/to/your/title.exe
#   tools/macos/run.sh run --execute /path/to/your/title.exe
#   PALMERA_GPU=d3d12 tools/macos/run.sh run --execute /path/to/your/title.exe
#
# POSIX paths (/...) in arguments (before `--`) and PALMERA_* path variables
# are converted to Wine Z:\... paths automatically.
# PALMERA_DIAGNOSTICS=1 builds with the diagnostics Cargo feature.
set -e
cd "$(dirname "$0")/../.."
ROOT="$PWD"
TARGET=x86_64-pc-windows-gnullvm
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"

d() { eval "[ -n \"\${$1+x}\" ]" || export "$1=$2"; }
winpath() {
    case "$1" in
        /*) printf 'Z:%s' "$1" | tr '/' '\\' ;;
        *)  printf '%s' "$1" ;;
    esac
}

if [ -z "${WINE:-}" ]; then
    WINE="$ROOT/target/wine-cx/bin/wine"
    [ -x "$WINE" ] || WINE="$HOME/Library/Caches/palmera/target/wine-cx/bin/wine"
fi
[ -x "$WINE" ] || { echo "no Wine at $WINE: run ./setup.sh first" >&2; exit 1; }
WINE_LIB="$(dirname "$WINE")/../lib"
[ -d "$WINE_LIB/external/D3DMetal.framework" ] || [ -f "${PALMERA_MSC_LIB:-}" ] || {
    echo "D3DMetal is missing: run ./setup.sh (or set PALMERA_MSC_LIB to libmetalirconverter.dylib)" >&2
    exit 1
}

# Build the D3DMetal DXC helper if available so build-time shader probes work.
DXC_LIB="${DXC_LIB:-$WINE_LIB/external/D3DMetal.framework/Versions/A/Resources/libdxcompiler.dylib}"
if [ -z "${PALMERA_HELPER_DXC:-}" ] && [ -f "$DXC_LIB" ]; then
    helper="$ROOT/target/dxc-d3dmetal"
    mkdir -p "$ROOT/target"
    if [ ! -x "$helper" ] || [ tools/macos/dxc-d3dmetal.sh -nt "$helper" ]; then
        sh tools/macos/dxc-d3dmetal.sh "$helper" || helper=
    fi
    if [ -n "$helper" ]; then
        export DXC_LIB PALMERA_HELPER_DXC="$helper"
    fi
fi

# Default to the native Metal backend and auto-wire its Unix/PE bridge + MSC.
d PALMERA_GPU metal
if [ "$PALMERA_GPU" = metal ]; then
    BRIDGE="$ROOT/target/metal"
    STUB="$BRIDGE/x86_64-windows/palmera_metal.dll"
    UNIX_SO="$BRIDGE/x86_64-unix/palmera_metal.so"
    if [ ! -f "$STUB" ] || [ ! -f "$UNIX_SO" ] || [ tools/macos/metal-bridge.sh -nt "$UNIX_SO" ]; then
        CC_WIN="${CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER:-$ROOT/tools/macos/gnullvm-cc.sh}"
        sh tools/macos/metal-bridge.sh "$BRIDGE" "$CC_WIN"
    fi
    d PALMERA_METAL_DLL "$(winpath "$STUB")"
    d PALMERA_MSC_LIB "$WINE_LIB/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib"
    d PALMERA_METAL_CACHE "$HOME/Library/Caches/palmera/metal-cache"
    export WINEDLLPATH="$BRIDGE${WINEDLLPATH:+:$WINEDLLPATH}"
fi

# Generic Apple Silicon / RDNA2 wave64-to-SIMD32 / DirectStorage compatibility
# defaults (override any switch in your environment).
# macOS 26.x Rosetta cannot resume 32-byte AVX stores across write-guarded
# pages; default fault tracking off below macOS 27 unless explicitly set.
MACOS_MAJOR="$(sw_vers -productVersion 2>/dev/null | cut -d. -f1)"
if [ "${MACOS_MAJOR:-0}" -ge 27 ] 2>/dev/null; then
    d PALMERA_FAULT_TRACKING 1
else
    d PALMERA_FAULT_TRACKING 0
fi
# With fault tracking on (macOS 27+) and the Metal backend, default to the
# picture-safe staged-copy rules (`PALMERA_NMT_PAGES=1`: count, copies and
# views): full write-fault guarding of streaming memory stutters. Set
# PALMERA_NMT_PAGES=0 to guard everything as before.
if [ "$PALMERA_GPU" = metal ] && [ "$PALMERA_FAULT_TRACKING" = 1 ]; then
    d PALMERA_NMT_PAGES 1
fi
d PALMERA_VETTED_PAGES 1
d PALMERA_OPENED_FAULTS 1
d PALMERA_WATCH_RUNS 1
d PALMERA_NMT_COPIES locks
d PALMERA_ALIAS_BUFFERS 1
d PALMERA_COPY_ORDER split
d PALMERA_DSTORAGE_ORDER 1
d PALMERA_DSTORAGE_WORKERS 6
d PALMERA_DSTORAGE_OPTIONS 1
d PALMERA_SCREEN_PASS_WAIT 15
d PALMERA_PRESENT_COMPOSITE 1
d PALMERA_HALVES_LOCAL 1
d PALMERA_HALVES_SHARED_LDS 1
d PALMERA_PAIRED_WAVES 1
d PALMERA_HALVES_LDS_ORDER 1
d PALMERA_HALVES_ORDER 1
d PALMERA_HALVES_EXCHANGE 1
d PALMERA_HALVES_WALK 1
d PALMERA_WALK_PARTIAL auto
d PALMERA_HALVES_LDS_ROUNDS 1
d PALMERA_HALVES_WHOLE_WAVE 1
d PALMERA_HALVES_FAST_FIRST 1
d PALMERA_UAV_SIZE_LEVEL0 1
d PALMERA_CODE_TABLE_LOADS 1
d PALMERA_SHADER_CLEAN 1
d PALMERA_FAST_MATH 1
d PALMERA_FAST_FLUSH 1
d PALMERA_F16_HOST 1
d PALMERA_DESCRIPTOR_AS_DATA 1
d PALMERA_SHADER_OPT 64
d PALMERA_QUAD_SWAP 1
d PALMERA_BVH_BUILDER 0
d PALMERA_FIDELITYFX_METALFX temporal
d PALMERA_METALFX_FG 1
d PALMERA_METALFX_SHARPNESS 0.35
d PALMERA_METAL_PRESENT_UPSCALE 1
d PALMERA_METAL_VSYNC 1
d PALMERA_METAL_TEX_HEAPS 1
d PALMERA_ONE_PAD 1
d PALMERA_DISPATCH_CLAMPS 1
d PALMERA_BATCH_CLAMPS 1
d PALMERA_METAL_BC_CASTS 1
d PALMERA_METAL_FAST_IR nan
d PALMERA_METAL_DIRECT_INDIRECT_COMPUTE 1
d PALMERA_NULL_PAGE 1
d PALMERA_PLACED_TWIN 1
d PALMERA_VIEW_INLINE all
d PALMERA_INPUT_LATCH 1
d PALMERA_TEXTURE_BACK 1

# Convert POSIX /... path env vars to Wine Z:\... paths for gdk-run.exe.
for var in PALMERA_GAME_DIR PALMERA_CACHE_DIR PALMERA_DATA_DIR PALMERA_FIDELITYFX_DIR PALMERA_BCPACK_TABLES PALMERA_CONFIG; do
    eval "val=\${$var:-}"
    if [ -n "$val" ]; then
        export "$var=$(winpath "$val")"
    fi
done

if [ "${PALMERA_DIAGNOSTICS:-0}" = 1 ]; then
    cargo build --quiet --release -p gdk-run --features diagnostics --target "$TARGET"
else
    cargo build --quiet --release -p gdk-run --target "$TARGET"
fi
metadata=$(cargo metadata --format-version 1 --no-deps)
target_dir=$(printf '%s\n' "$metadata" | /usr/bin/plutil -extract target_directory raw -o - -)

# Keep the default Wine prefix outside the repository so default %LOCALAPPDATA%
# cache/data directories always satisfy Palmera's external-data policy.
export WINEPREFIX="${WINEPREFIX:-$HOME/Library/Caches/palmera/wineprefix}"
mkdir -p "$WINEPREFIX"
export WINEDEBUG="${WINEDEBUG:--all}"
d WINEMSYNC 1
export WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d;d3d12,d3d12core,dxgi=b${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"
export ROSETTA_ADVERTISE_AVX=1

# Convert leading POSIX path arguments (before `--`) to Wine Z:\... paths.
pass_raw=0
count=$#
i=0
while [ "$i" -lt "$count" ]; do
    arg="$1"
    shift
    i=$((i + 1))
    if [ "$pass_raw" -eq 0 ] && [ "$arg" = "--" ]; then
        pass_raw=1
        set -- "$@" "$arg"
    elif [ "$pass_raw" -eq 0 ]; then
        set -- "$@" "$(winpath "$arg")"
    else
        set -- "$@" "$arg"
    fi
done

exec "$WINE" "$target_dir/$TARGET/release/gdk-run.exe" "$@"
