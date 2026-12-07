# Architecture

MacBox GDK is organized as a modular Rust workspace with clean separation between platform abstractions, shader translation, and host GPU backends:

```text
user-supplied GDK executable & DLLs (outside repo)
        │
        ▼
  apps/gdk-run ──► crates/gdk-pe ──► crates/gdk-loader
        │                                  │
        │                                  ▼
        └──────────────────────────► crates/gdk-hle
                                           │
                      ┌────────────────────┴────────────────────┐
                      ▼                                         ▼
              crates/gdk-formats                         crates/gdk-gpu
         (detiling, XMA, BCPack)                (D3D12.X -> Metal / Host D3D12)
                                                                │
                                                  ┌─────────────┴─────────────┐
                                                  ▼                           ▼
                                          crates/gdk-shader        tools/macos/metal-bridge.sh
                                         (RDNA2 -> DXIL IR)       (macbox_metal.so / .dll)
```

## Crate Responsibilities

- **`gdk-core`**: Configuration loading (`macbox.toml` / `MACBOX_*` env vars), tracing setup, and `ensure_outside_repo` enforcement.
- **`gdk-pe`**: Portable PE32+ image parser, import/export tables, TLS metadata, and `.lib` export listing.
- **`gdk-loader`**: Converts a console PE into a relocatable DLL, binds imports against `gdk-hle` / host / title-shipped DLLs, generates trap/zero thunks for unresolved imports, and handles Rosetta-specific store/CLWB compatibility.
- **`gdk-hle`**: High-level emulation of Xbox Series console libraries (`xgameruntime`, `d3d12_xs`, `dstorage`, `GameInput`, `XMem`, `XAudio2`, `XG`, `XUser`, `XPackage`, `XStore`, etc.).
- **`gdk-formats`**: Pure-Rust texture swizzling/detiling, page-table helpers, XMA audio decoding, and a BCPack decoder that reads user-supplied external tables at runtime.
- **`gdk-shader`**: Decodes console RDNA2 (GFX10.3) native shader bytecode, reconstructs structured control flow, lowers console resource/wave/descriptor semantics, and emits valid Shader Model 6.6 DXIL.
- **`gdk-gpu`**: Implements the D3D12.X device, queues, command lists, fences, heaps, descriptor tables, and pipelines on either:
  - **Native Metal** (`MACBOX_GPU=metal`) via `src/metal/`, `src/list/metal.rs`, `src/pipeline/metal.rs`, and the Objective-C bridge in `tools/macos/metal-bridge.sh` (using Apple's Metal Shader Converter).
  - **Host D3D12** (Windows or Wine + D3DMetal).
- **`gdk-pipeline`**: Persistent on-disk caching for translated shaders and compiled pipelines outside the repository.
- **`apps/gdk-run`**: CLI driver tying the workspace together (`inspect`, `census`, `lib-exports`, `shader-info`, `translate`, `run`, `replay`, `config`, `gpu-check`).
- **`xtask`**: Repository compliance & asset-policy verification (`cargo xtask policy`), pre-commit hook installation, and local SDK slot auditing.

The loader integration test builds the authored `tests/fixtures/hle-probe` fixture. Metal tests use synthetic shaders and buffers. Optional SDK comparison tests require separately supplied files.
