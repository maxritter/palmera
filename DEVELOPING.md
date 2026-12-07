# Developing Palmera

## First-Time Setup

```bash
cargo xtask install-hooks
cargo xtask policy
cargo test --workspace
```

The pre-commit hook runs `cargo xtask policy --staged` to check staged files against the asset policy.

## Building & Testing

### Host-native (macOS / Linux / Windows)
```bash
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo xtask policy
```

### Cross-compiling for Wine on macOS (`x86_64-pc-windows-gnullvm`)
```bash
cargo build --release -p gdk-run --target x86_64-pc-windows-gnullvm
sh tools/macos/metal-bridge.sh target/metal tools/macos/gnullvm-cc.sh
tools/macos/test-metal.sh
```

## Runtime Data Placement

Never point caches, captures, or test binaries inside this repository. `gdk_core::ensure_outside_repo` checks for the `.palmera-root` marker file and refuses writes inside any clone. Configure external paths via `palmera.toml` (copied from [palmera.example.toml](palmera.example.toml)) or `PALMERA_*` environment variables.
