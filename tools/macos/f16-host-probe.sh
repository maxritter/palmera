#!/bin/zsh
# Measures how D3DMetal converts f32 to f16 (`dx.op.legacyF32ToF16`) and so
# whether PALMERA_F16_HOST=1 (gdk-shader `lower::host16`) gives the exact
# forms' results on this Mac: the GPU test
# emit::f16_host_tests::gpu::host_f16_forms_on_this_gpu, run under Wine. It
# needs no game and no game data, and opens no window.
# Usage: tools/macos/f16-host-probe.sh
# WINE and WINEPREFIX can override the local Wine and isolated test prefix.
set -e
cd "$(dirname "$0")/../.."
ROOT="$PWD"
# Homebrew's rustup is keg-only (see test-wine.sh).
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
if [[ -z "${WINE:-}" ]]; then
    for wine in "$ROOT/target/wine-cx/bin/wine" "$HOME/Library/Caches/palmera/target/wine-cx/bin/wine"; do
        [[ -x "$wine" ]] && { WINE="$wine"; break; }
    done
fi
[[ -x "${WINE:-}" ]] || { echo "set WINE to a wine binary with D3DMetal" >&2; exit 1; }
TARGET=x86_64-pc-windows-gnullvm
OUT="$ROOT/target/f16-host-probe"
mkdir -p "$OUT"
# The test binary, from the line cargo prints for it (relative to the
# checkout, or absolute under CARGO_TARGET_DIR).
EXE="$(nice -n 10 cargo test -j 4 --no-run -p gdk-shader --lib --target "$TARGET" 2>&1 |
    sed -n 's/^ *Executable unittests src\/lib.rs (\(.*\))$/\1/p')"
[[ "$EXE" == /* ]] || EXE="$ROOT/$EXE"
[[ -f "$EXE" ]] || { echo "the test binary did not build: cargo test --no-run -p gdk-shader --lib --target $TARGET" >&2; exit 1; }
export WINEPREFIX="${WINEPREFIX:-$ROOT/target/wineprefix-probe}"
export WINEDEBUG="${WINEDEBUG:--all}"
# No Mono or Gecko install prompts and no crash dialog (as test-wine.sh),
# and D3DMetal's D3D12.
export WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d;d3d12,d3d12core,dxgi=b${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"
# Not the launchers' defaults (as test-wine.sh), nor a switch the test sets
# itself per translation.
unset PALMERA_NULL_PAGE PALMERA_POINTER_PAGES PALMERA_F16_HOST
rc=0
"$WINE" "$EXE" --ignored --exact emit::f16_host_tests::gpu::host_f16_forms_on_this_gpu \
    --test-threads=1 --nocapture > "$OUT/output.log" 2>&1 || rc=$?
grep -v '^\(running\|test \|$\)' "$OUT/output.log" | head -120
echo "f16-host-probe.sh: exit $rc (0: D3DMetal's conversion is what the switch needs); log $OUT/output.log"
exit $rc
