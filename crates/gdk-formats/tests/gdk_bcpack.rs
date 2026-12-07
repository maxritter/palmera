//! Our BCPack decoder against the console SDK's own packer, under Wine or
//! on Windows: blocks of every format we decode are packed by `BCPack.dll`
//! and must come back unchanged from [`gdk_formats::bcpack::decode`].
//!
//! `BCPack.dll` is the user's own copy, from the Microsoft GDK
//! (`GXDK/bin/Scarlett`); it is only loaded, never copied. Run with
//! `PALMERA_GDK_BIN=<that folder> tools/macos/test-wine.sh -p gdk-formats
//! --test gdk_bcpack -- --ignored`.
#![cfg(windows)]

use std::ffi::c_void;

use gdk_formats::bcpack::{Tables, decode};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
}

/// `BCPackCompress(bc, &packed size, out, out size, in, in size)`.
type Compress = unsafe extern "C" fn(usize, *mut usize, *mut u8, usize, *const u8, usize) -> i32;
/// `BCPackDecompress(bc, out, out size, packed, packed size)`.
type Decompress = unsafe extern "C" fn(usize, *mut u8, usize, *const u8, usize) -> i32;

struct Packer {
    compress: Compress,
    decompress: Decompress,
}

impl Packer {
    fn load() -> Packer {
        let folder = std::env::var_os("PALMERA_GDK_BIN").expect("PALMERA_GDK_BIN");
        let path = std::path::Path::new(&folder).join("BCPack.dll");
        let name: Vec<u16> = path.to_string_lossy().encode_utf16().chain([0]).collect();
        // SAFETY: plain Win32 calls with NUL-terminated names; the two
        // exports have the signatures above (the SDK's BCPack.h).
        unsafe {
            let module = LoadLibraryW(name.as_ptr());
            assert!(!module.is_null(), "cannot load {}", path.display());
            let compress = GetProcAddress(module, c"BCPackCompress".as_ptr().cast());
            let decompress = GetProcAddress(module, c"BCPackDecompress".as_ptr().cast());
            assert!(
                !compress.is_null() && !decompress.is_null(),
                "BCPack.dll lacks its exports"
            );
            Packer {
                compress: std::mem::transmute::<*mut c_void, Compress>(compress),
                decompress: std::mem::transmute::<*mut c_void, Decompress>(decompress),
            }
        }
    }

    fn pack(&self, bc: u8, blocks: &[u8]) -> Result<Vec<u8>, i32> {
        let mut out = vec![0u8; blocks.len() * 2 + 4096];
        let mut size = 0usize;
        // SAFETY: both buffers are as long as the sizes passed.
        let hr = unsafe {
            (self.compress)(
                bc.into(),
                &mut size,
                out.as_mut_ptr(),
                out.len(),
                blocks.as_ptr(),
                blocks.len(),
            )
        };
        if hr < 0 || size > out.len() {
            return Err(hr);
        }
        out.truncate(size);
        Ok(out)
    }

    fn unpack(&self, bc: u8, packed: &[u8], len: usize) -> Result<Vec<u8>, i32> {
        let mut out = vec![0u8; len];
        // SAFETY: both buffers are as long as the sizes passed.
        let hr = unsafe {
            (self.decompress)(
                bc.into(),
                out.as_mut_ptr(),
                len,
                packed.as_ptr(),
                packed.len(),
            )
        };
        if hr < 0 { Err(hr) } else { Ok(out) }
    }
}

/// xorshift64*: the same blocks on every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn fill(&mut self, out: &mut [u8]) {
        for b in out {
            *b = self.next() as u8;
        }
    }
}

fn block_size(bc: u8) -> usize {
    if matches!(bc, 1 | 4) { 8 } else { 16 }
}

/// A run of blocks as a texture has them: a few random ones, exact repeats of a
/// recent block (back references), repeats with new indices (shared
/// endpoints), flat blocks and all-zero ones. BC6H and BC7 blocks get a
/// valid mode: the SDK packer reads past its buffers on reserved ones.
fn blocks(bc: u8, count: usize, rng: &mut Rng) -> Vec<u8> {
    let size = block_size(bc);
    let mut out = vec![0u8; count * size];
    for i in 0..count {
        let kind = rng.next() % 8;
        let (done, block) = out.split_at_mut(i * size);
        let block = &mut block[..size];
        match kind {
            0 => rng.fill(block),
            1..=3 if i > 0 => {
                let back = 1 + (rng.next() as usize % i.min(300));
                block.copy_from_slice(&done[(i - back) * size..][..size]);
            }
            4 | 5 if i > 0 => {
                let back = 1 + (rng.next() as usize % i.min(300));
                block.copy_from_slice(&done[(i - back) * size..][..size]);
                let half = size / 2;
                rng.fill(&mut block[half..]);
            }
            6 => {}
            _ => {
                rng.fill(block);
                let half = size / 2;
                block[half..].fill(0);
            }
        }
        if bc == 7 && block[0] == 0 {
            block[0] = 1 << (rng.next() % 8);
        }
        if bc == 6 {
            // A valid mode: two bits (0b00, 0b01) or five, the reserved
            // five-bit ones (0b10011, 0b10111, 0b11011, 0b11111) left out.
            const MODES: [u8; 12] = [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7];
            let mode = MODES[rng.next() as usize % MODES.len()];
            let bits = if mode < 2 { 2 } else { 5 };
            block[0] = block[0] & !((1u8 << bits) - 1) | mode;
        }
    }
    out
}

#[test]
#[ignore = "needs BCPack.dll (PALMERA_GDK_BIN) and external tables (PALMERA_BCPACK_TABLES)"]
fn the_sdk_packer_round_trips_through_our_decoder() {
    let packer = Packer::load();
    let tables_path = std::env::var("PALMERA_BCPACK_TABLES")
        .expect("set PALMERA_BCPACK_TABLES to a user-supplied BCPack tables file");
    let tables = Tables::parse(&std::fs::read(&tables_path).unwrap()).unwrap();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut failures = Vec::new();
    let mut checked = 0;
    let mut skipped = 0;
    let mut per_format = Vec::new();
    for bc in [1u8, 3, 4, 5, 6, 7] {
        let before = checked;
        for count in [1usize, 2, 7, 64, 255, 256, 257, 1000, 4096] {
            for round in 0..4 {
                let input = blocks(bc, count, &mut rng);
                let packed = match packer.pack(bc, &input) {
                    Ok(p) => p,
                    // E_FAIL: the packer would not make the blocks smaller.
                    Err(_) => {
                        skipped += 1;
                        continue;
                    }
                };
                // The SDK's own decoder agrees, or the case says nothing.
                match packer.unpack(bc, &packed, input.len()) {
                    Ok(back) if back == input => {}
                    other => {
                        failures.push(format!(
                            "bc{bc} {count} blocks #{round}: the SDK's own round trip fails ({})",
                            if other.is_ok() {
                                "different".into()
                            } else {
                                format!("{other:?}")
                            }
                        ));
                        continue;
                    }
                }
                let mut ours = vec![0u8; input.len()];
                match decode(bc, &packed, &mut ours, &tables) {
                    Ok(()) if ours == input => {}
                    Ok(()) => {
                        let first = ours.iter().zip(&input).position(|(a, b)| a != b).unwrap();
                        failures.push(format!(
                            "bc{bc} {count} blocks #{round}: block {} differs ({} packed bytes)",
                            first / block_size(bc),
                            packed.len()
                        ));
                    }
                    Err(e) => failures.push(format!(
                        "bc{bc} {count} blocks #{round}: {e} ({} packed bytes)",
                        packed.len()
                    )),
                }
                checked += 1;
            }
        }
        per_format.push((bc, checked - before));
    }
    println!("{checked} streams checked against the SDK packer, {skipped} it would not pack");
    for (bc, n) in &per_format {
        if *n < 8 {
            failures.push(format!(
                "bc{bc}: only {n} streams packed; the check says little"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
