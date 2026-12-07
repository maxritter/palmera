# MacBox GDK

Clean-room Xbox Series X|S (GDK) compatibility layer for Apple Silicon Macs and Windows. Combines a PE32+ loader, console runtime libraries (`xgameruntime`, `d3d12_xs`, `dstorage`, `GameInput`, `XMem`, `XAudio2`/`XMA`), an RDNA2-to-DXIL shader recompiler, and a native Apple Metal backend (`MACBOX_GPU=metal`).

User-supplied, unencrypted executables only. This repository contains no game files, keys, screenshots, title-specific patches, or DRM bypasses.

## Quick Start (macOS Apple Silicon)

### Prerequisites
- Apple Silicon Mac (M1/M2/M3/M4, 16 GiB+ RAM recommended; 24 GiB+ ideal for heavy titles) on **macOS 15+**
- **Rosetta 2**: `softwareupdate --install-rosetta --agree-to-license`
- **Xcode Command Line Tools**: `xcode-select --install`
- **Homebrew**: https://brew.sh
- **Apple Game Porting Toolkit (GPTK)** `.dmg` downloaded from [Apple Developer](https://developer.apple.com/download/all/?q=game%20porting%20toolkit) (provides `D3DMetal.framework` and `libmetalirconverter.dylib`)

### 1. Clone and build everything (one command)

```bash
git clone https://github.com/srt54558/macbox-gdk.git
cd macbox-gdk
GPTK_DMG=/path/to/Game_Porting_Toolkit.dmg ./setup.sh
```

`./setup.sh` automatically installs Rust (`x86_64-pc-windows-gnullvm`), builds patched x86_64 CrossOver Wine, extracts `D3DMetal.framework` and `libmetalirconverter.dylib` (auto-detected from `~/Downloads` if `GPTK_DMG` is omitted), compiles the native Metal bridge (`target/metal`), and builds `gdk-run.exe`.

### 2. Run a title (recommended optimized Metal baseline)

Always launch through `tools/macos/run.sh` rather than invoking `gdk-run.exe` directly. `run.sh` applies the verified Apple Silicon Metal defaults (3-tier residency sets, `ComputeWave` per-resource barrier planning, paced texture eviction, clear-pass merging, `zlib-rs` DirectStorage worker reuse, MetalFX temporal upscaling, wave64-to-SIMD32 compute compatibility, and POSIX-to-Wine path conversion).

```bash
MACBOX_GPU=metal \
MACBOX_METAL_RETINA=0 \
MACBOX_METAL_RT_COMPRESS=1 \
MACBOX_WINDOW_MAX=1280x720 \
  tools/macos/run.sh run --execute /path/to/your/title/executable.exe
```

> **Tip — Pre-warming shaders:** Keep title packages, caches, and save data outside this repository (the runtime rejects paths inside the source tree). To avoid first-run shader compile stutters, you can pre-translate and pre-compile all created pipelines into your local SSD caches beforehand:
> ```bash
> tools/macos/prewarm.sh /path/to/your/title/executable.exe
> ```
> (Add `MACBOX_KEYS='30:Enter:0.6'` if the title waits on a title screen.)

### 3. Optional overrides

Prefix the launch command above with any of these switches:

```bash
# Store shader/pipeline caches and save data in custom directories (e.g. external SSD)
MACBOX_CACHE_DIR=/path/to/cache \
MACBOX_DATA_DIR=/path/to/saves \
MACBOX_METAL_CACHE=/path/to/metal-cache \
  tools/macos/run.sh run --execute /path/to/your/title/executable.exe

# Optional MetalFX Frame Generation (experimental, doubles perceived FPS on macOS 15+)
MACBOX_METALFX_FG=1

# Common tuning / debug switches
MACBOX_METAL_FPS_OVERLAY=0               # hide the FPS overlay
MACBOX_WINDOW_MAX=1280x720               # cap window size (raise for sharper output)
MACBOX_FIDELITYFX_METALFX=spatial        # temporal (default), spatial, or bilinear
MACBOX_LOG=info MACBOX_METAL_STATS=2     # print per-frame GPU/CPU/memory/HUD stats
```

Add `--console series-x` after the executable path to report Series X instead of the default Series S profile (Series S is recommended for lower memory and GPU load). See [docs/macos.md](docs/macos.md) for the full list of switches and keyboard/controller mappings.

## Testing

```bash
cargo test --workspace        # host unit tests
cargo xtask policy            # clean-room asset and compliance checks
tools/macos/test-metal.sh     # 83 synthetic Metal GPU tests under Wine
```

## Changelog

### 2026-12-06
- `f12ab26` — Reused thread-local `zlib-rs` deflate decoders per DirectStorage worker and merged consecutive single-slice clear-only Metal render passes (`83/83` Metal tests).
- `c6b97b8` — Native Metal optimization baseline: queue-attached 3-tier `MTLResidencySet`, `ComputeWave` per-resource compute barrier planner, render pass merging across barriers, paced texture detach (`PENDING_DETACH`) with tighter unified-memory eviction, and default-off read/write marks on Metal (`83/83` Metal tests).

### 2026-12-02
- `67beea2` — Isolated MetalFX temporal/spatial encoding in dedicated retained command buffers with synchronous initialization, input usage checks, and transient `MTLCompilerService` XPC retries (`66/66` Metal tests).
- `f816a81` — Defaulted `MACBOX_FAULT_TRACKING` off below macOS 27 in `tools/macos/run.sh` and fixed `docs/macos.md` env documentation.
- `6ec2754` — Refreshed `tools/macos/patches/wineserver-view-tree.patch` against CrossOver 26.3.0 so `./setup.sh` applies cleanly.
- `9aae538` — Aligned `tools/macos/run.sh` defaults (`WINEMSYNC=1`, `MACBOX_DSTORAGE_WORKERS=6`, `MACBOX_SCREEN_PASS_WAIT=15`, `MACBOX_PRESENT_COMPOSITE=1`).
- `60c3ac4` — Cut streaming write-watch, texture upload, descriptor-heap sync, and segment-resolution CPU overhead (`MACBOX_HOT_OPEN=4` Metal default, frame-windowed `take_many` streaks, `PAGE_SCRATCH` direct-reservation hashing, `WRAPS`-backed descriptor sync, `REMOVED_RING`/`GROW_RING` validation, `MACBOX_METAL_STATS=1` CPU breakdown; `65/65` Metal tests).
- `6a23247` — Defaulted `MACBOX_UAV_SIZE_LEVEL0` and `MACBOX_CODE_TABLE_LOADS` on native Metal.

### 2026-12-01
- `7a267fd` — Cut moving memory footprint, lock contention, and compile stalls (console-RAM-bounded texture eviction, lock-light wrapping, coalesced physical spans, `WrapCacheGuard`, live compute/graphics pipeline wait budgets; `64/64` Metal tests).
- `f1bae74` — Added native MetalFX temporal upscaling (`MTLFXTemporalScaler`), `RGB9E5` packing, linear aspect-preserving presentation, and exact client-ratio window sizing.
- `bf16169` — Enabled pipeline-ordered concurrent Metal compute (`MACBOX_METAL_SERIAL_COMPUTE=pipeline`) and `MACBOX_METAL_FAST_IR=1` (`60/60` Metal tests).
- `25076a8` — Sized Metal texture eviction to host working set and reduced write-watch contention.
- `42d0a52` — Translated AMD `clzero` clear loops on non-CLZERO / Rosetta hosts.
- `3dbfac8` — Enabled generic shader clarity and compute defaults in `tools/macos/run.sh`.
- `4a83a22` / `ca7d552` — Added GitHub Actions CI (`policy`, host tests, Windows non-GPU tests, Clippy correctness).
- `414e2db` — Bundled BCPack format constant tables by default.
- `1c39214` — Streamlined the native Metal macOS launcher, setup script, and docs (`59/59` Metal tests).
- `f59bbea` — Initial clean-room MacBox GDK repository with native Metal backend (`58/58` Metal tests).

## Roadmap

- [ ] Cut remaining CPU time spent scanning and mirroring large shader-visible descriptor heaps during heavy multi-zone streaming.
- [ ] Cap long-session Metal texture/heap/staging allocations so extended runs stay flat on unified memory.
- [ ] Expand exact wave64-to-SIMD32 cross-half LDS/UAV ordering (`MACBOX_HALVES_ORDER`, `MACBOX_HALVES_LDS_ORDER`, `MACBOX_HALVES_ACROSS`) with minimal barrier cost.
- [ ] Reduce per-frame `gpu_ms` through tighter encoder batching, IR lowering cleanup, and redundant barrier elimination.
- [ ] Grow synthetic test coverage in `tests/fixtures/hle-probe` and `tools/macos/test-metal.sh`.

## Docs & Contributing

- [docs/macos.md](docs/macos.md) — macOS Metal backend, environment switches, and controls
- [docs/architecture.md](docs/architecture.md) — crate layout and runtime data flow
- [docs/replay.md](docs/replay.md) — single-frame GPU capture and offline replay
- [docs/asset-policy.md](docs/asset-policy.md) — clean-room and static policy rules
- [CONTRIBUTING.md](CONTRIBUTING.md) / [DEVELOPING.md](DEVELOPING.md) — workflow and PR guidelines

Bug reports and PRs are welcome on [GitHub](https://github.com/0xjohnnydev/macbox-gdk/issues). Include your Apple Silicon model, commit hash, exact command, and relevant `MACBOX_LOG=info` / `MACBOX_METAL_STATS=1` output — keep everything clean-room (no proprietary binaries, assets, screenshots, or hashes).

## License

Declared GPL-3.0-or-later; see [LICENSE](LICENSE) and [docs/provenance.md](docs/provenance.md).
