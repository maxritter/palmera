#!/bin/zsh
# Exercise the Wine upgrade without compiling Wine or touching the shared cache.
set -eu
ROOT="${0:A:h:h:h:h}"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/macbox-controller.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
fail() { print -u2 -- "$*"; exit 1; }

prepare() {
  local fixture="$tmp/$1"
  mkdir -p "$fixture/tools/macos" "$fixture/bin"
  # Isolate the shared cache and native wrappers from every real checkout.
  sed 's|ALIAS="$HOME/Library/Caches/macbox-gdk"|ALIAS="$CONTROLLER_TEST_CACHE"|' \
    "$ROOT/tools/macos/build-crossover-wine.sh" > "$fixture/tools/macos/build-crossover-wine.sh"
  grep -q 'ALIAS="$CONTROLLER_TEST_CACHE"' "$fixture/tools/macos/build-crossover-wine.sh" \
    || fail "test cache isolation did not apply"
  print 'NATIVE_TOOLS="$CONTROLLER_TEST_BIN"' > "$fixture/tools/macos/native-build-tools.sh"
  local prefix="$fixture/target/wine-cx" obj="$fixture/target/crossover/build"
  local src="$fixture/target/crossover/sources/wine"
  mkdir -p "$src/dlls/win32u" "$obj/include" "$prefix/bin" \
    "$prefix/lib/wine/x86_64-unix" "$prefix/lib/external/D3DMetal.framework" \
    "$fixture/target/deps/lib"
  print '/* macbox-gdk fallback */' > "$src/dlls/win32u/vulkan.c"
  print 'old configuration' > "$obj/Makefile"
  print '/* no SDL */' > "$obj/include/config.h"
  print 'previous-install' > "$prefix/.macbox-patches"
  print 'keep D3DMetal' > "$prefix/lib/external/D3DMetal.framework/sentinel"
  print 'SDL fixture' > "$fixture/target/deps/lib/libSDL2-2.0.0.dylib"
  touch "$fixture/target/deps/.relinked"
  printf '#!/bin/sh\nexit 0\n' > "$prefix/bin/wine"
  printf '#!/bin/sh\nshift\nexec "$@"\n' > "$fixture/bin/arch"
  printf '#!/bin/sh\nprintf "1\\n"\n' > "$fixture/bin/sysctl"
  cat > "$src/configure" <<'CONFIGURE'
#!/bin/sh
set -eu
printf '%s\n' "$@" > configure.args
mkdir -p include
if [ "${CONTROLLER_TEST_NO_SDL:-0}" = 0 ]; then
  printf '#define SONAME_LIBSDL2 "libSDL2-2.0.0.dylib"\n' > include/config.h
fi
CONFIGURE
  cat > "$fixture/bin/make" <<'MAKE'
#!/bin/sh
set -eu
for target in "$@"; do
  case "$target" in
    -j*) ;;
    server/wineserver|dlls/ntdll/ntdll.so|dlls/winebus.sys/winebus.so|dlls/winecoreaudio.drv/winecoreaudio.so)
      mkdir -p "$(dirname "$target")"
      printf 'rebuilt %s\n' "$target" > "$target" ;;
    *) echo "unexpected full build/install: $target" >&2; exit 1 ;;
  esac
done
MAKE
  chmod +x "$prefix/bin/wine" "$src/configure" "$fixture/bin/"*
}

run_build() {
  local fixture="$tmp/$1"
  CONTROLLER_TEST_CACHE="$fixture/cache" CONTROLLER_TEST_BIN="$fixture/bin" \
    CONTROLLER_TEST_NO_SDL="${2:-0}" DEPS="$fixture/target/deps" \
    PATH="$fixture/bin:/usr/bin:/bin:/usr/sbin:/sbin" \
    zsh "$fixture/tools/macos/build-crossover-wine.sh" > "$fixture/log" 2>&1
}

prepare upgrade
run_build upgrade || { cat "$tmp/upgrade/log"; fail "upgrade failed"; }
prefix="$tmp/upgrade/target/wine-cx"
[[ -f $prefix/lib/wine/x86_64-unix/winebus.so ]] || fail "existing Wine did not gain the SDL controller bus"
[[ "$(< "$prefix/lib/wine/x86_64-unix/winebus.so")" == 'rebuilt dlls/winebus.sys/winebus.so' ]] || fail "wrong controller bus installed"
[[ -f $prefix/lib/wine/x86_64-unix/winecoreaudio.so ]] || fail "existing Wine did not gain the patched CoreAudio driver"
[[ "$(< "$prefix/lib/wine/x86_64-unix/winecoreaudio.so")" == 'rebuilt dlls/winecoreaudio.drv/winecoreaudio.so' ]] || fail "wrong CoreAudio driver installed"
cmp "$prefix/lib/libSDL2-2.0.0.dylib" "$tmp/upgrade/target/deps/lib/libSDL2-2.0.0.dylib"
[[ "$(< "$prefix/lib/external/D3DMetal.framework/sentinel")" == 'keep D3DMetal' ]] || fail "D3DMetal changed"
args="$tmp/upgrade/target/crossover/build/configure.args"
! grep -q -- '--without-sdl' "$args" || fail "SDL disabled"
grep -q '^SDL2_LIBS=' "$args" || fail "SDL library flags missing"
[[ -f $prefix/.macbox-patches ]] || fail "successful upgrade not stamped"
expected_stamp="$(zsh "$tmp/upgrade/tools/macos/build-crossover-wine.sh" --stamp)"
[[ "$(< "$prefix/.macbox-patches")" == "$expected_stamp" ]] || fail "successful upgrade kept the previous stamp"

prepare missing-sdl
if run_build missing-sdl 1; then fail "configure without SDL was accepted"; fi
grep -q 'configure did not find SDL2' "$tmp/missing-sdl/log" || { cat "$tmp/missing-sdl/log"; fail "wrong configure error"; }
prefix="$tmp/missing-sdl/target/wine-cx"
[[ -f $prefix/.macbox-patches ]] || fail "failed build removed the previous stamp"
[[ "$(< "$prefix/.macbox-patches")" == previous-install ]] || fail "failed build changed the previous stamp"
[[ ! -e $prefix/lib/wine/x86_64-unix/winebus.so ]] || fail "failed build installed controller bus"
[[ "$(< "$prefix/lib/external/D3DMetal.framework/sentinel")" == 'keep D3DMetal' ]] || fail "failed build changed D3DMetal"
print 'controller build: 2 checks passed'
