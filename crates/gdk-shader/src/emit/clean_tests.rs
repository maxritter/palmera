//! Mac: `Options::shader_clean` (the clean-up passes of `bitcode::opt`,
//! from staged-copy) reaches the translation; off, the translation is the
//! one without it, byte for byte.

use super::bitcode::opt::check;
use super::container::SigElement;
use super::shader::{CleanScope, Shader, clean_in_tests};
use super::{Options, clean, container, emit_with};
use crate::dxbc::{Container, FourCC};
use crate::native::{HwStage, NativeProgram, StageIo};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// `v_mov_b32 v<dst>, <src>` (128 + k: the constant k).
const fn v_mov(dst: u8, src: u32) -> u32 {
    0x7E00_0200 | (dst as u32) << 17 | src
}

/// A pixel program: four constants to render target 0.
fn colour() -> NativeProgram {
    let mut w: Vec<u32> = (0..4).map(|k| v_mov(k, 128 + u32::from(k))).collect();
    w.extend([0xF800_180F, 0x0302_0100]); // exp mrt0, v0, v1, v2, v3 done vm
    w.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0xF02,
            db_shader_control: 0,
            patches: vec![],
        },
        code: w.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// A program gets the passes of its thread's scope; a scope's end gives
/// the earlier ones back.
#[test]
fn a_program_gets_the_clean_up_of_its_scope() {
    let base = clean_in_tests();
    assert_eq!(Shader::new(false).clean, base);
    {
        let _outer = CleanScope::new(clean::ALL);
        assert_eq!(Shader::new(true).clean, clean::ALL);
        {
            let _inner = CleanScope::new(clean::DEAD | 64);
            assert_eq!(
                Shader::new(true).clean,
                clean::DEAD | base,
                "bits past the passes are dropped"
            );
        }
        assert_eq!(Shader::new(true).clean, clean::ALL);
    }
    assert_eq!(Shader::new(false).clean, base);
    // The suite's switch, when it is set.
    if std::env::var("PALMERA_SHADER_CLEAN_TESTS").is_ok_and(|v| v.trim() == "1") {
        assert_eq!(base, clean::ALL);
    }
}

/// Off, the translation is the default one; on, the passes run on it,
/// leave no more instructions than there were and do what it did.
#[test]
fn the_clean_up_option_reaches_the_translation() {
    if clean_in_tests() != 0 {
        // Every program already gets the passes: off cannot be told apart.
        return;
    }
    let native = colour();
    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    };
    let osg1 = container::signature(&[target], false);
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes).unwrap();
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let emit = |options| emit_with(&c, &native, &p, &st, &io, &res, options).unwrap();
    let plain = emit(Options::default());
    assert_eq!(
        emit(Options {
            shader_clean: 0,
            ..Default::default()
        })
        .dxil,
        plain.dxil
    );
    check::arm(true);
    let on = emit(Options {
        shader_clean: clean::ALL,
        ..Default::default()
    });
    let report = check::take(&on.dxil).expect("the passes ran on the module written");
    check::arm(false);
    assert!(
        report.after.1 <= report.before.1,
        "instruction count grew from {} to {} (bitcode: {} to {} bytes)",
        report.before.1, report.after.1, report.bytes_before, report.bitcode.0
    );
    assert_eq!(report.differs, None);
    assert_eq!(
        (report.ssa_before.as_deref(), report.ssa_after.as_deref()),
        (None, None)
    );
}
