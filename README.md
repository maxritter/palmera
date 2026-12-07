<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/brand/palmera-mark.svg">
  <img src="docs/brand/palmera-mark-light.svg" alt="Palmera" width="96">
</picture>

<h1>Palmera<br><sub>Xbox Series X|S GDK runtime for Apple Silicon</sub></h1>

**Run Xbox Series X|S GDK binaries natively on macOS with Metal and MetalFX.**

<a href="docs/macos.md"><img src="https://img.shields.io/badge/macOS-Apple%20Silicon-0f766e?style=for-the-badge&amp;labelColor=30363d" alt="macOS Apple Silicon"></a>
<a href="docs/architecture.md"><img src="https://img.shields.io/badge/GPU-Metal%20%2B%20MetalFX-0f766e?style=for-the-badge&amp;labelColor=30363d" alt="Metal and MetalFX"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-0f766e?style=for-the-badge&amp;labelColor=30363d" alt="License: GPL-3.0"></a>

<p>
  <a href="#quick-start">Quick Start</a> •
  <a href="#how-it-works">How it works</a> •
  <a href="#reference">Reference</a> •
  <a href="#acknowledgements">Acknowledgements</a> •
  <a href="docs/macos.md">Docs</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/brand/palmera-hero-dark.svg">
  <img src="docs/brand/palmera-hero-light.svg" alt="Palmera pipeline: GDK binary to PE loader and console HLE, RDNA2-to-AIR shaders, and native Metal with MetalFX on Apple Silicon." width="800">
</picture>

<sub>Apple Silicon macOS only (M1–M5, 16 GB+ RAM, macOS 15+) · Bring your own GDK binary.</sub>

</div>

---

<h2 id="how-it-works">How it works</h2>

Palmera runs user-supplied Xbox Series X|S GDK binaries under Rosetta 2 and patched CrossOver Wine, translating console APIs, shaders, storage, and audio directly onto Apple Silicon hardware.

| Stage | What happens |
| --- | --- |
| **1. Loader & Console HLE** | Converts console PE32+ executables into relocatable DLLs, rewrites Rosetta-incompatible AVX stores on exact `.pdata` instruction boundaries, and implements `xgameruntime`, `XMem`, `GameInput`, `XAudio2`, `XUser`, and `XPackage`. |
| **2. RDNA2 Shader Compiler** | Decodes GFX10.3 bytecode, lowers wave64 semantics to Apple Silicon SIMD32 with float-domain optimizations, and emits Shader Model 6.6 DXIL for Apple's Metal Shader Converter. |
| **3. Native Metal & MetalFX** | Translates D3D12.X queues, bindless descriptors, and physical aliases straight to Metal (`PALMERA_GPU=metal`), with MetalFX upscaling, ray tracing, and optional frame generation. |
| **4. Storage, Audio & Memory** | Streams zlib and BCPack DirectStorage across worker threads and offloads Opus/DSP audio. Automatically scales memory budgets for 16–64 GB Macs under live macOS pressure. |

---

<h2 id="quick-start">Quick Start</h2>

### Prerequisites

| Requirement | How to install |
| --- | --- |
| **Apple Silicon Mac** | M1–M5, 16 GB+ unified memory, ~15 GB free disk space for first build |
| **macOS 15 Sequoia+** | Software Update (macOS 26+ recommended for latest MetalFX) |
| **Rosetta 2** | `softwareupdate --install-rosetta` |
| **Xcode Command Line Tools** | `xcode-select --install` |
| **Homebrew** | Install from [brew.sh](https://brew.sh) (`setup.sh` installs `rustup`, `llvm`, `lld`, `mingw-w64`, `bison`, `flex`, `pkgconf`) |
| **Apple Game Porting Toolkit** | Download the `.dmg` from [Apple Developer](https://developer.apple.com/download/all/?q=game%20porting%20toolkit) into `~/Downloads` |

### Build & run

```bash
# 1. Clone and build (skips finished steps on re-run)
git clone https://github.com/maxritter/palmera.git && cd palmera
./setup.sh

# 2. Precompile active shaders once (optional, avoids first-run hitches)
tools/macos/prewarm.sh --mode auto /path/to/title.exe --console series-s

# 3. Launch on native Metal
tools/macos/run.sh run --execute /path/to/title.exe
```

`tools/macos/run.sh` maps POSIX paths to Wine `Z:\...` paths automatically and keeps caches outside the repository. It enables MetalFX upscaling, 4K/Retina present scaling, RCAS sharpening (`0.35`), and Frame Generation by default. Pass `PALMERA_BVH_BUILDER=1` for software BVH ray tracing, `PALMERA_METALFX_FG=0` for native pacing, `--console series-x` for Series X, or `PALMERA_MEM_TIER=low|mid|high` to override RAM tiering.

**Playing on a 4K TV?** Stream from your Mac over **Sunshine** and **Moonlight** (Samsung [`moonlight-tizen`](https://github.com/brightcraft/moonlight-tizen), Apple TV, webOS, Android TV) with a Bluetooth gamepad paired to the TV. See the **[TV streaming guide](docs/tv-streaming.md)** and [`tools/macos/sunshine-launch.sh`](tools/macos/sunshine-launch.sh). See [`docs/macos.md`](docs/macos.md) for local controllers, mouse-look, and troubleshooting.

---

<h2 id="reference">Reference</h2>

<details>
<summary><b>Runtime overrides</b></summary>

Set before `tools/macos/run.sh`, or configure external paths in `palmera.toml` (from [`palmera.example.toml`](palmera.example.toml)).

| Variable | Effect |
| --- | --- |
| `PALMERA_GPU=metal\|d3d12` | Native Metal (default) or host D3D12 / D3DMetal fallback. |
| `PALMERA_METALFX_FG=0\|1` | Toggle `MTLFXFrameInterpolator` frame generation (default `1` in `run.sh`). |
| `PALMERA_BVH_BUILDER=0\|1` | Toggle software BVH ray tracing (default `0` in `run.sh` for higher FPS; `1` enables RT). |
| `PALMERA_FIDELITYFX_METALFX=temporal\|spatial\|bilinear` | MetalFX upscaler mode (default `temporal`). |
| `PALMERA_METALFX_SHARPNESS=<0..1>` | Perceptual RCAS sharpening strength (default `0.35`; `0` disables). |
| `PALMERA_METAL_PRESENT_UPSCALE=0\|1` | Edge-directed `MTLFXSpatialScaler` upscale to 4K/Retina at present (default `1`). |
| `PALMERA_MEM_TIER=low\|mid\|high` | Override automatic 16 / 24–36 / 48–64+ GB RAM tier detection. |
| `PALMERA_FRAME_HZ=<hz>` | Optional override for GDK `SetFrameIntervalX` pacing (unset respects the title's requested interval). |
| `PALMERA_FULLSCREEN=1` | Borderless fullscreen on the active display. |
| `PALMERA_METAL_RETINA=0\|1\|backing` | 1:1 physical pixels (`1`, default), 1× logical (`0`), or full HiDPI (`backing`). |
| `PALMERA_METAL_VSYNC=0\|1` | Display-synced presentation (default `1`). |
| `PALMERA_CACHE_DIR` / `PALMERA_DATA_DIR` | External shader cache and persistent save directories. |
| `PALMERA_METAL_STATS=1\|2\|3` | Metal encoder counters (`1`), stage timings (`2`), or per-shader breakdown (`3`). |

</details>

<details>
<summary><b>Tests and checks</b></summary>

```bash
cargo xtask policy                                # clean-room asset policy check
cargo test --workspace                            # host-native unit and integration tests
cargo clippy --workspace --all-targets -- -D warnings
tools/macos/test-metal.sh                         # 105 synthetic Metal GPU & MetalFX tests
tools/macos/test-wine.sh -p gdk-hle --lib         # Windows-target HLE tests under Wine
```

All tests use synthetic shaders, buffers, and fixtures authored inside this repository.

</details>

<details>
<summary><b>Documentation and layout</b></summary>

| Path | Contents |
| --- | --- |
| [`docs/macos.md`](docs/macos.md) | Setup, full `PALMERA_*` reference, controllers, and Wine probes |
| [`docs/tv-streaming.md`](docs/tv-streaming.md) | 4K TV streaming with Sunshine, Moonlight (`moonlight-tizen`, Apple TV, webOS, Android TV), and Bluetooth controllers |
| [`docs/architecture.md`](docs/architecture.md) | Workspace crate layout, data flow, and backend boundaries |
| [`docs/replay.md`](docs/replay.md) | Frame capture and standalone GPU replay profiler |
| [`docs/asset-policy.md`](docs/asset-policy.md) | Clean-room rules and `cargo xtask policy` enforcement |
| [`docs/provenance.md`](docs/provenance.md) | Upstream license notices and component provenance |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`DEVELOPING.md`](DEVELOPING.md) | Contribution rules, hooks, and cross-compilation |

</details>

---

<h2 id="acknowledgements">Acknowledgements</h2>

- **[macbox-gdk](docs/provenance.md)** — upstream GPL-3.0-or-later clean-room GDK runtime foundation that Palmera forks and extends.
- **CrossOver Wine** — LGPL-2.1-or-later x86_64 macOS Wine runtime base.
- **Apple Game Porting Toolkit, Metal Shader Converter & MetalFX** — DXIL-to-AIR compilation, upscaling, and frame interpolation on Apple Silicon.
- **Open-source Metal research** — patterns inspired by [`kid-with-sword-remake`](https://github.com/cheemu21/kid-with-sword-remake), [`DXMT`](https://github.com/3Shain/dxmt), and [`MoltenVK`](https://github.com/KhronosGroup/MoltenVK).
- **Upstream libraries** — **Mesa** (`addrlib`, `ACO`), **FFmpeg** (`wmaprodec`), `iced-x86`, `zlib-rs`, `opus-pure`, `rayon`, and `blake3`.

---

<div align="center">

Licensed under **GPL-3.0-or-later** ([`LICENSE`](LICENSE)). Independent open-source project, not affiliated with Microsoft, AMD, Apple, or any game publisher.<br>
[Docs](docs/macos.md) · [Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md) · [License](LICENSE)

</div>
