# Asset & Compliance Policy

Keep proprietary inputs and derived output outside this repository. Use authored fixtures and authorized platform documentation for development.

## Strictly Prohibited

In any form (files, string literals, comments, tests, fixtures, docs, or URLs):

- Proprietary assets: models, textures, shaders, audio, video, text, archives, screenshots, or gameplay clips (including external links to hosted screenshot/video attachments or release-hosted media galleries).
- Commercial game executables, DLLs, or excerpts: data sections, strings, tables, resources, executable hashes, per-build RVAs, or byte-level code patches.
- Hardcoded commercial shader names, shader hashes, or single-title rendering workarounds.
- Console SDK headers, binaries, or executables.
- Anything derived from proprietary titles: converted assets, decompiled or disassembled code, shader dumps, frame captures, or extracted tables.

## Allowed

- Clean-room platform-level code implementing public/documented GDK, D3D12.X, RDNA2, DXIL, and Metal specifications.
- Small interoperability constants (magic numbers, enum values, ABI structs) written clean-room.
- The single explicitly exempted 77,982-byte BCPack format constant-table file (`crates/gdk-formats/src/bcpack-tables.bin`), checked by exact path and size in `xtask/src/policy.rs`.
- The clean-room vector brand and architecture SVGs under `docs/brand/` (`palmera-mark.svg`, `palmera-mark-light.svg`, `palmera-hero-dark.svg`, `palmera-hero-light.svg`), referenced only from `README.md`. `xtask/src/policy.rs` pins their exact paths and rejects raster embeds or external URLs.
- Synthetic test data, HLSL test shaders, and clean-room probe binaries (`tests/fixtures/hle-probe`) authored in this repository.

## Runtime data

Store caches, captures, recordings and shader output outside the source tree. Configure external paths in `palmera.toml` or through the documented environment variables.

## Automated checks

The pre-commit hook checks staged files. Run `cargo xtask policy` to inspect the working tree, including non-ignored untracked files. The checker inspects Git file modes, UTF-8, file sizes, encoded data, long decimal byte arrays, fingerprint-shaped Rust strings and media markers. Optionally set `PALMERA_POLICY_TERMS` to an external UTF-8 file with one restricted identifier per line. Keep the restricted inventory outside version control.

Review the origin of fixtures, short numeric tables and platform interfaces before distribution. Automated checks cannot establish authorship or permission. See [source provenance](provenance.md).
