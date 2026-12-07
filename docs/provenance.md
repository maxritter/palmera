# Source provenance

| Component | Source and notice |
|---|---|
| Upstream GDK runtime foundation | Palmera is forked from upstream `macbox-gdk` under **GPL-3.0-or-later** (`LICENSE`). All upstream copyright and license notices remain intact. |
| XMA decoder and tables | Adapted from FFmpeg's `libavcodec/wmaprodec.c` and `wmaprodata.h` under LGPL-2.1-or-later. The Rust files identify the upstream copyright holders and their GPL licensing choice. |
| Texture layout | AMD addrlib, distributed with Mesa. The MIT notice accompanies `crates/gdk-formats/src/texture.rs`. |
| GFX10 opcode names | Generated from Mesa's `aco_opcodes.py` at tag `mesa-22.3.0`. The Valve copyright and permission notice accompany `crates/gdk-shader/src/gfx10/opcodes.rs`. |
| Wine patches | The patches in `tools/macos/patches` declare [LGPL-2.1](licenses/LGPL-2.1.txt)-or-later. The view-tree patch identifies related upstream work. Its exact backport history and the original author of the host-mapping patch still need confirmation. The directory restart and CoreAudio timer patches target the public CrossOver 26.3.0 Wine source and are verified with authored x86-64 Windows probes. |
| Inherited loader, runtime and shader code | Source comments preserve known contributor credits and upstream revisions. The initial import does not identify an authoritative source and license grant for every file. |
| Wave synchronization and shader regressions | Inherited implementation notes attribute some workloads to observations of title shaders. The tests construct instructions and use a CPU model. Independent source authorization remains undocumented for these observations. |
| Console shader-container layouts | `crates/gdk-shader/src/native.rs` records layouts observed in shipped titles. The repository does not document authorization for the original samples or an independent derivation. |
| BCPack constant tables | `crates/gdk-formats/src/bcpack-tables.bin` (77,982 bytes) holds the static rANS probability models, rank tables, BC7 control codes, and dictionaries required to decode console BCPack DirectStorage streams (explicitly exempted in `xtask/src/policy.rs`). |

Changes to the imported source on December 1, 2026 include store entitlement handling, diagnostic output checks, replacement loader test inputs and removal of a benchmark attributed to title shader disassembly. Keep upstream notices with redistributed files. Resolve the outstanding source and license questions before publishing the full workspace.

FFmpeg references: [decoder](https://github.com/FFmpeg/FFmpeg/blob/n7.1/libavcodec/wmaprodec.c) and [tables](https://github.com/FFmpeg/FFmpeg/blob/n7.1/libavcodec/wmaprodata.h). These references identify the notices. The exact FFmpeg import revision is unrecorded.
