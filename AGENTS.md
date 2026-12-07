# Instructions for AI Agents

- Read [docs/asset-policy.md](docs/asset-policy.md) and [CONTRIBUTING.md](CONTRIBUTING.md) before making changes.
- **Strict asset policy:** Never commit game assets, SDK headers/binaries, images, or captures. Only the explicitly exempted BCPack constant tables (`crates/gdk-formats/src/bcpack-tables.bin`) are permitted as binary data. Run `xtask/src/policy.rs` checks and verify the origin of imported material.
- Run `cargo xtask policy` and `cargo test --workspace` after every change; for changes to `tools/macos/metal-bridge.sh` or `crates/gdk-gpu/src/metal/`, also rebuild the bridge and run `tools/macos/test-wine.sh -p gdk-gpu --lib metal::`.
