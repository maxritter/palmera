# Palmera on Apple Silicon macOS

Palmera runs Xbox Series X|S (GDK) executables on Apple Silicon under Rosetta 2 and patched x86_64 CrossOver Wine. It translates D3D12.X directly to **Apple Metal** (`PALMERA_GPU=metal`), with Apple's D3DMetal (`PALMERA_GPU=d3d12`) as fallback.

## Setup

Run `./setup.sh` from the repository root on macOS 15 or newer (Apple Silicon):

1. Installs required build tools through Homebrew (`rustup`, `llvm`, `lld`, `mingw-w64`, `bison`, `flex`, `pkgconf`).
2. Installs the pinned Rust toolchain and `x86_64-pc-windows-gnullvm` target.
3. Builds x86_64 dependencies (`tools/macos/build-deps.sh`) and patched CrossOver Wine (`tools/macos/build-crossover-wine.sh`) with SDL2 controller support. Applies the patches in `tools/macos/patches/` for virtual memory, `NtQueryDirectoryObject`, CoreAudio polling streams, and live audio output switching.
4. Extracts `D3DMetal.framework` (and `libmetalirconverter.dylib`) from Apple's Game Porting Toolkit `.dmg`.
5. Signs Wine's loader (`bin/wine` and `lib/wine/x86_64-unix/wine`) ad hoc, because MetalFX temporal upscaling requires a process with a valid code signature.
6. Builds the native Metal bridge (`palmera_metal.so` / `.dll`) and `gdk-run.exe`.

To verify the CoreAudio timer patch, run `tools/macos/tests/coreaudio-event-timer.sh` with MinGW-w64 installed and a default audio output device available. Set `WINE` to test a specific CrossOver executable. Pass `--expect-unpatched` to check the original timer counts on an unpatched CrossOver 26.3.0 runtime.

## Running a GDK Executable

`tools/macos/run.sh` defaults to `PALMERA_GPU=metal`, builds `target/metal` when missing or outdated, and wires `PALMERA_METAL_DLL`, `PALMERA_MSC_LIB`, `WINEDLLPATH`, and `PALMERA_METAL_CACHE`. It enables Apple Silicon compatibility defaults, keeps the Wine prefix in `~/Library/Caches/palmera/wineprefix`, and converts POSIX `/...` paths in arguments and `PALMERA_*` variables to Wine `Z:\...` paths:

```bash
# Optional: precompile shaders into the on-disk DXIL & Metal archive caches
tools/macos/prewarm.sh --mode auto /path/to/your/gdk-title/your_title.exe --console series-s

# Default (Series S profile, native Metal)
tools/macos/run.sh run --execute /path/to/your/gdk-title/your_title.exe

# Series X profile
tools/macos/run.sh run --execute /path/to/your/gdk-title/your_title.exe --console series-x
```

To rebuild the native Metal bridge manually:

```bash
sh tools/macos/metal-bridge.sh target/metal tools/macos/gnullvm-cc.sh
```

This builds `target/metal/x86_64-unix/palmera_metal.so` and `target/metal/x86_64-windows/palmera_metal.dll`. If you invoke `gdk-run.exe` directly under Wine without `tools/macos/run.sh`, set `PALMERA_GPU=metal`, `WINEDLLPATH=/path/to/target/metal`, `PALMERA_METAL_DLL=Z:\path\to\target\metal\x86_64-windows\palmera_metal.dll`, and `PALMERA_MSC_LIB=/path/to/libmetalirconverter.dylib`.

## Key Environment Variables

| Variable | Effect |
| --- | --- |
| `PALMERA_GPU=metal` | Use the native Metal backend (`tools/macos/run.sh` default; set `d3d12` for D3DMetal). |
| `PALMERA_MEM_TIER=low\|mid\|high` | Override automatic unified-memory tiering (`low`: 16 GB class, `mid`: 24–36 GB, `high`: 48–64+ GB); live macOS memory-pressure events also trim idle archives and heaps automatically. |
| `PALMERA_METALFX_FG=0\|1` | Enable `MTLFXFrameInterpolator` frame generation with error-diffused display pacing (`tools/macos/run.sh` defaults to `1`; set `0` for native pacing). |
| `PALMERA_BVH_BUILDER=0\|1` | Enable software BVH ray-tracing builds (`tools/macos/run.sh` defaults to `0` for ~9–10 ms faster GPU frames; set `1` to enable RT). |
| `PALMERA_FRAME_HZ=<hz>` | Override GDK `SetFrameIntervalX` pacing (unset respects the title's requested interval; some titles tie menus or physics to their 30 Hz tick). |
| `PALMERA_FIDELITYFX_METALFX=temporal\|spatial\|bilinear` | Select the MetalFX upscaler backend (`temporal` default: `MTLFXTemporalScaler` with Halton jitter; `spatial`: `MTLFXSpatialScaler`; `bilinear`: compute fallback). Temporal requires Wine's loader to be code-signed, which `./setup.sh` handles. |
| `PALMERA_FIDELITYFX_SCALE=<float>` | Optional FidelityFX quality ratio override (`1.0`–`3.0`) when a title queries quality-mode ratios; unset preserves the title's requested ratio. |
| `PALMERA_METALFX_SHARPNESS=<0..1>` | Perceptual RCAS post-upscale sharpening strength (default `0.35` when a title passes `0`, or set `0` to disable). |
| `PALMERA_METAL_PRESENT_UPSCALE=0\|1` | Upscale the presented frame to the display drawable with `MTLFXSpatialScaler` when the drawable exceeds the swapchain (default `1`, e.g., 1080p to 4K TV). |
| `PALMERA_METAL_TEX_HEAPS=0\|1` | Pool small/medium private textures in shared heaps (`1`, default, minimizes residency-set validation overhead) or allocate every private texture standalone (`0`). |
| `PALMERA_WALK_PARTIAL=auto\|0` | Partially open wave64 walks where cross-lane reads need exactness across 32-lane halves (default `auto` in `run.sh`). |
| `PALMERA_PREWARM=early\|active\|fast\|all` | Pipeline precompilation mode used by `tools/macos/prewarm.sh` (`early`: recorded gameplay pipelines; `active`/`fast`: recorded plus compute, mesh, and screen passes; `all`: all created pipelines with Tier 1 priority ahead of Tier 2 background). |
| `PALMERA_BCPACK_TABLES=<file>` | Optional override path for BCPack constant tables (defaults to bundled format tables). |
| `PALMERA_CACHE_DIR=<dir>` | Override shader/pipeline cache directory (must be outside this repository). |
| `PALMERA_DATA_DIR=<dir>` | Override persistent save-data directory (must be outside this repository). |
| `PALMERA_SKIP_PIPELINES=<hash,...>` | Leave out pipelines that use these 16-digit shader hashes (diagnostic workaround). |
| `PALMERA_FAULT_TRACKING=0\|1` | Write-watch page tracking (`tools/macos/run.sh` defaults to `1` on macOS 27+ and `0` on macOS 26.x, where Rosetta cannot resume cross-page 32-byte AVX stores). |
| `PALMERA_NMT_PAGES=<rules>` | Fewer guarded pages via staged copy tracking (`count`, `copies`, `views`, `heaps`, or `1` = `count,copies,views`; default `1` with fault tracking on Metal; `0`/`off` guards everything). |
| `PALMERA_FIDELITYFX_SPATIAL=0` | Disable the native MetalFX stand-in and run the title's own FidelityFX binaries. |
| `PALMERA_METAL_STRETCH=1` | Stretch the presented frame to fill the drawable instead of aspect-preserving letterboxing. |
| `PALMERA_METAL_RETINA=0\|1\|backing` | Match physical display pixels 1:1 (`1`, default, capped to panel native resolution), logical points (`0`), or full macOS virtual HiDPI backing scale (`backing`). |
| `PALMERA_METAL_VSYNC=0\|1` | Toggle display-synced presentation (`1` default). |
| `PALMERA_COMPUTE_BUDGET_MS=<ms>` | Live-gameplay per-frame wait budget for newly compiled compute pipelines (adaptive default: `6` ms on first use when `<= 8` pipelines are queued, `4` ms during bursts or repeats). |
| `PALMERA_GRAPHICS_BUDGET_MS=<ms>` | Live-gameplay per-frame wait budget for newly compiled graphics pipelines (adaptive default: `4` ms on first use when `<= 8` pipelines are queued, `2` ms during bursts or repeats). |
| `PALMERA_WINDOW_MAX=<WxH>` | Maximum initial window size (for example `1280x720`). |
| `PALMERA_FULLSCREEN=1` | Borderless window covering the display (or `PALMERA_WINDOW_SECONDARY` if set). Quitting Wine (`Option+Cmd+Q` or Dock Quit) suspends the title cleanly so it can save before exiting. |
| `PALMERA_PRESENT_PLANE=<n>` | Override presented swapchain plane index (Series S multi-plane defaults to plane `0`). |
| `PALMERA_PRESENT_COMPOSITE=0\|1` | Force overlay plane compositing off or on (Series S defaults to `1`). |
| `PALMERA_SCREEN_PASS_WAIT=<sec>` | Wait budget in seconds for full-screen pipelines (default `15`, `0` disables). |
| `PALMERA_BVH_BUILDER=0\|1` | Toggle ray-tracing BVH builder execution (`tools/macos/run.sh` defaults to `1`). |
| `PALMERA_METAL_STATS=1\|2\|3` | Hardware Metal profiler (`1`: encoder counters, `2`: GPU pass timings, `3`: per-pipeline compute timings). |
| `PALMERA_METAL_FPS_OVERLAY=0` | Disable the Metal present FPS HUD overlay. |
| `PALMERA_METAL_CACHE=<dir>` | Override sharded `MTLBinaryArchive` cache directory. |
| `PALMERA_METAL_NO_CACHE=1` | Disable `MTLBinaryArchive` persistence. |
| `PALMERA_METAL_SERIAL_COMPUTE=pipeline\|1\|0` | Compute encoder sync mode (default `pipeline`: concurrent within one pipeline, barrier on switch; `1`: strict serial; `0`: concurrent). |
| `PALMERA_METAL_PER_CB_RESIDENCY=0` | Attach `MTLResidencySet` to `MTLCommandQueue` instead of per command buffer (default per-CB). |
| `PALMERA_METAL_RT_COMPRESS=1` | Omit speculative `MTLTextureUsageShaderWrite` on pure render targets to preserve lossless TBDR compression. |
| `PALMERA_METAL_FAST_IR=0\|1\|2\|nan` | Metal Shader Converter instrumentation level (`tools/macos/run.sh` defaults to `nan`: preserves bounds/NaN safety while dropping loop yields). |
| `PALMERA_TRANSLATE_CLZERO=0\|1` | Toggle PE load-time translation of AMD `clzero` clear loops on hosts without `CLZERO` (auto-enabled on Rosetta). |
| `PALMERA_REWRITE_TRAPS=0` | Keep emulating trapped AMD-only instructions instead of rewriting each site on first trap (`monitorx`, `mwaitx`, `rdpru`, single `clwb`, `insertq`; default on). |
| `PALMERA_FAST_MATH=0\|1` | Toggle fast-math lowering in `gdk-shader` (`tools/macos/run.sh` defaults to `1`). |
| `PALMERA_FAST_FLUSH=0\|1` | Skip redundant 32-bit denormal flushes in `gdk-shader` (`tools/macos/run.sh` defaults to `1`). |
| `PALMERA_SHADER_CLEAN=0\|1` | Toggle IR cleanup passes in `gdk-shader` (`tools/macos/run.sh` defaults to `1`). |
| `PALMERA_UAV_SIZE_LEVEL0=0\|1` | Query mip level 0 for writable image dimensions on Metal (`tools/macos/run.sh` defaults to `1`). |
| `PALMERA_APU_ASYNC=0` / `PALMERA_DSP_ASYNC=0` | Disable async worker-pool offloading for Opus APU decoding or convolution DSP (both default on). |
| `PALMERA_AUDIO_FOLLOW_DEFAULT=0` | Pin CoreAudio render streams to the startup `AudioDeviceID` (`kAudioUnitSubType_HALOutput`) instead of following macOS default output switches (`kAudioUnitSubType_DefaultOutput`). |
| `PALMERA_TEXTURE_BACK=0\|1` | Copy GPU-written displacement/height textures back to CPU memory so physics readbacks work (`tools/macos/run.sh` defaults to `1`). |
| `PALMERA_MOUSE_PAD=0\|1` | Native AppKit mouse-to-gamepad look (click window to capture cursor, `LMB` = RT, `RMB` = LT, `Scroll` = LB/RB, `Esc` / `F8` releases; default `1`). |
| `PALMERA_MOUSE_SENS=<float>` | Mouse-to-right-stick sensitivity per delta unit (default `0.025`, range `0.001`–`1.0`). |
| `PALMERA_KEYS=<spec>` | Timed key presses (`<sec>:<Key>[:<hold_sec>],...`, for example `16:Enter:0.4`). |
| `PALMERA_LOG=<level>` | Log verbosity (`warn`, `info`, `debug`). |
| `PALMERA_DIAGNOSTICS=1` | Build `tools/macos/run.sh` with the `diagnostics` Cargo feature. |

## Controllers & Keyboard/Mouse

Wine is built with SDL2 (`tools/macos/build-deps.sh`). Wireless Xbox controllers work out of the box. For DualShock 4 or DualSense controllers, if HID input conflicts with SDL2, disable hidraw in the Wine prefix registry (`HKLM\System\CurrentControlSet\Services\WineBus` → `DisableHidraw = 1`).

When no physical controller is connected, keyboard and mouse drive a virtual Xbox gamepad:

- **Left stick:** `W` / `A` / `S` / `D`
- **Right stick (camera/aim):** Click inside the window to capture and hide the cursor for native relative mouse-look (`Esc`, `F8`, or losing focus releases), or use `I` / `J` / `K` / `L`
- **Triggers:** `Right Click` / `Z` (LT), `Left Click` / `C` (RT)
- **Shoulders:** `Scroll Up` / `Q` (LB), `Scroll Down` / `E` (RB)
- **Buttons:** `Space` / `Enter` (A), `Esc` / `Backspace` (B), `X` (X), `Y` (Y), `F` / `H` (LS / RS), `Tab` (Menu), `V` (View), Arrow keys (D-pad)

## Running Tests Under Wine

```bash
# Host-native unit tests and static asset/compliance policy
cargo test --workspace
cargo xtask policy

# Synthetic Metal GPU backend tests under Wine (105 tests)
tools/macos/test-metal.sh
```

The Metal test runner requires the local bridge, Wine, a shader compiler, and Apple's Metal Shader Converter. It checks the full test count and reports missing hardware cases as failures. Set `WINE` for a custom Wine build; its `lib/wine/x86_64-unix/wine` loader must have a valid code signature (an ad hoc one, `codesign -f -s -`, is enough), or the runner stops. For a separately installed toolkit, set `DXC_LIB` and `PALMERA_MSC_LIB` to its compiler and converter libraries.

To check Wine's NT object-directory enumeration under Rosetta, run the synthetic probe:

```bash
tools/macos/tests/query-directory.sh
```

The probe checks continuation, end-of-directory, and restart when the Windows x64 caller leaves a nonzero padding byte next to the restart flag.
