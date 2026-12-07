# Instructions for AI Agents

- Read [docs/asset-policy.md](docs/asset-policy.md) and [CONTRIBUTING.md](CONTRIBUTING.md) before making changes.
- **Strictly title-agnostic:** Never add commercial title names, screenshots, videos, external media links, executable hashes, per-build RVAs, binary patches, or hardcoded game shader hashes anywhere in code, tests, comments, or docs.
- **Strict asset policy:** Never commit game assets, SDK headers/binaries, images, or captures. Only the explicitly exempted BCPack constant tables (`crates/gdk-formats/src/bcpack-tables.bin`) are permitted as binary data. Run `xtask/src/policy.rs` checks and verify the origin of imported material.
- Run `cargo xtask policy` and `cargo test --workspace` after every change; for changes to `tools/macos/metal-bridge.sh` or `crates/gdk-gpu/src/metal/`, also rebuild the bridge and run `tools/macos/test-wine.sh -p gdk-gpu --lib metal::`.
