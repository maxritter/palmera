use std::{env, path::PathBuf, process::Command};

// Only a build with PALMERA_HELPER_DXC set runs the compiler. CI never sets it,
// so the DXC path is not built or tested there: it is checked by hand with the
// ignored test `hardware_uses_precompiled_clamp` (see docs/macos.md).
fn main() {
    println!("cargo:rustc-check-cfg=cfg(palmera_dxc_clamp)");
    println!("cargo:rustc-check-cfg=cfg(palmera_dxc_metal)");
    println!("cargo:rerun-if-env-changed=PALMERA_HELPER_DXC");
    println!("cargo:rerun-if-env-changed=DXC_EXE");
    println!("cargo:rerun-if-changed=src/indirect-clamp.hlsl");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let Some(compiler) = env::var_os("PALMERA_HELPER_DXC") else {
        return;
    };
    let compiler = PathBuf::from(compiler);
    if compiler.is_file() {
        println!("cargo:rerun-if-changed={}", compiler.display());
    }
    if let Some(exe) = env::var_os("DXC_EXE") {
        println!("cargo:rerun-if-changed={}", PathBuf::from(exe).display());
    }
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let compile = |profile: &str, entry: &str, src: &std::path::Path, dst: &str| {
        let status = Command::new(&compiler)
            .args(["-T", profile, "-E", entry, "-Fo"])
            .arg(out_dir.join(dst))
            .arg(src)
            .status()
            .expect("start the configured DXC compiler");
        assert!(status.success(), "DXC failed for {} ({entry})", src.display());
    };
    for (src, dst) in [
        ("src/metal/binding-test.hlsl", "metal-binding.dxil"),
        ("src/metal/pages-test.hlsl", "metal-pages.dxil"),
        ("src/metal/typed-test.hlsl", "metal-typed.dxil"),
        ("src/metal/kind-test.hlsl", "metal-kind.dxil"),
        ("src/metal/oob-write-test.hlsl", "metal-oob-write.dxil"),
        ("src/metal/bounds-test.hlsl", "metal-bounds.dxil"),
        ("src/metal/root-view-test.hlsl", "metal-root-view.dxil"),
        ("src/metal/count-test.hlsl", "metal-count.dxil"),
        ("src/metal/indirect-producer-test.hlsl", "metal-indirect-producer.dxil"),
    ] {
        println!("cargo:rerun-if-changed={src}");
        compile("cs_6_6", "main", std::path::Path::new(src), dst);
    }
    let bare_source = out_dir.join("binding-test-bare.hlsl");
    let source = std::fs::read_to_string("src/metal/binding-test.hlsl").expect("read binding-test.hlsl");
    std::fs::write(&bare_source, format!("#define BARE 1\n{source}")).expect("write binding-test-bare.hlsl");
    compile("cs_6_6", "main", &bare_source, "metal-binding-bare.dxil");
    println!("cargo:rerun-if-changed=src/metal/draw-test.hlsl");
    for (profile, entry, dst) in [
        ("vs_6_6", "vs_main", "metal-draw-vs.dxil"),
        ("ps_6_6", "ps_main", "metal-draw-ps.dxil"),
        ("ms_6_6", "ms_main", "metal-draw-ms.dxil"),
        ("vs_6_6", "vs_rect", "metal-draw-rect.dxil"),
        ("ps_6_6", "ps_dual", "metal-draw-dual.dxil"),
        ("vs_6_6", "vs_input", "metal-draw-input.dxil"),
    ] {
        compile(profile, entry, std::path::Path::new("src/metal/draw-test.hlsl"), dst);
    }
    println!("cargo:rustc-cfg=palmera_dxc_metal");
    compile("cs_6_0", "main", std::path::Path::new("src/indirect-clamp.hlsl"), "indirect-clamp.dxil");
    println!("cargo:rustc-cfg=palmera_dxc_clamp");
}
