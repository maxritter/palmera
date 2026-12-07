#!/bin/sh
# Builds MacBox for Windows (gnullvm) on macOS and runs its tests under Wine.
# Usage: tools/macos/test-wine.sh [cargo test arguments]
# WINE names the wine binary. Cargo splits the runner on spaces, so the
# runner is a wrapper script in a temporary folder without spaces.
set -e
cd "$(dirname "$0")/../.."
ROOT="$PWD"
# Homebrew's rustup is keg-only, so another cargo, such as Homebrew's rust,
# can come first on PATH. That one has no gnullvm standard library, and the
# first build below fails. macbox.sh puts rustup first in the same way.
export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
# Unset, WINE is this checkout's own Wine (setup.sh builds it into
# target/wine-cx), else the one behind the space-free link in the cache
# folder (a checkout of its own that ran setup, such as a worktree's main
# checkout), else a wine on PATH. The link names whichever checkout ran
# setup last, a fleet task's too, so this checkout's own comes first.
if [ -z "${WINE:-}" ]; then
    for wine in "$ROOT/target/wine-cx/bin/wine" "$HOME/Library/Caches/macbox-gdk/target/wine-cx/bin/wine"; do
        [ -x "$wine" ] && { WINE="$wine"; break; }
    done
fi
WINE="${WINE:-$(command -v wine || true)}"
[ -x "$WINE" ] || { echo "set WINE to a wine binary" >&2; exit 1; }
TARGET=x86_64-pc-windows-gnullvm
mkdir -p target/macos
# A wrapper rather than a symlink: some Wine builds find their loader next
# to the path they were started from.
RUNNER_DIR="$(mktemp -d /tmp/macbox-wine.XXXXXX)"
LINK="$RUNNER_DIR/wine"
trap 'rm -f "$LINK" && rmdir "$RUNNER_DIR" || true' EXIT
printf '#!/bin/sh\nexec "%s" "$@"\n' "$WINE" > "$LINK"
chmod +x "$LINK"
export WINEPREFIX="${WINEPREFIX:-$ROOT/target/wineprefix}"
export WINEDEBUG="${WINEDEBUG:--all}"
# A new prefix would wait on hidden Mono and Gecko install prompts, and the
# tests need neither. Wine's crash dialog is turned off for the same reason.
export WINEDLLOVERRIDES="mscoree,mshtml=;winedbg.exe=d${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"
export CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_RUNNER="$LINK"
cargo build --quiet --manifest-path tests/fixtures/hle-probe/Cargo.toml \
    --target-dir target/fixtures --target "$TARGET"
MACBOX_HLE_PROBE="Z:$(printf '%s' "$ROOT" | tr / '\\')\\target\\fixtures\\$TARGET\\debug\\hle_probe.dll"
export MACBOX_HLE_PROBE
# Tests must not inherit launcher defaults: MACBOX_NULL_PAGE=1
# (a launcher default since) and MACBOX_POINTER_PAGES change what the
# memory tests expect, and memory::tests fail under them.
unset MACBOX_NULL_PAGE MACBOX_POINTER_PAGES
cargo test --target "$TARGET" "$@"
