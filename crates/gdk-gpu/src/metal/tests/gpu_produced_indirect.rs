use super::{COUNT, Duration, Memory, Stream, bridge, stream};
use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};

const PRODUCER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-indirect-producer.dxil"));
const SENTINEL: u32 = 0xcafe_beef;
const COUNT_WORD: usize = 0x100 / 4;
const OUTPUT_WORD: usize = 0x200 / 4;
const SEED_WORD: usize = 0x300 / 4;
const RECORDS: [[u32; 3]; 4] = [[3, 1, 1], [70000, 70000, 1], [2, 2, 1], [5, 1, 1]];

#[test]
fn gpu_written_arguments_drive_indirect_dispatch_in_one_submission() {
    let name = "gpu_written_arguments_drive_indirect_dispatch_in_one_submission";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param {
            kind: ParamKind::Uav,
            register: 0,
            space: 0,
            visibility: Visibility::All,
        }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    }
    .serialize();
    let pipeline = |code| {
        let container = with_root_signature(code, &layout).expect("shader container");
        m.compute_pipeline(&container)
            .unwrap_or_else(|e| panic!("compute pipeline: {e}"))
    };
    let (producer, consumer) = (pipeline(PRODUCER), pipeline(COUNT));
    let memory = Memory::new(1 << 16);
    let wrapped = m.wrap(memory.at, memory.len).expect("wrapped memory");
    let output = (wrapped.gpu + 0x200).to_le_bytes();
    let previous_errors = m.errors();

    for (count, expected_groups) in [(0, 0), (3, 7), (u32::MAX, 12), (2, 3)] {
        // Publish only the test input. The shader must write the three
        // indirect inputs (records, count and the consumer's counter).
        memory.words().fill(SENTINEL);
        memory.words()[SEED_WORD] = count;
        let mut list = Stream::default();
        list.dispatch(
            producer.handle,
            producer.threads,
            (0, 0),
            &wrapped.gpu.to_le_bytes(),
            [1, 1, 1],
        );
        list.barrier();
        let command = stream::Indirect::Dispatch {
            pipeline: consumer.handle,
            threads: consumer.threads,
            heaps: (0, 0),
            arguments: &output,
        };
        list.indirect(
            command,
            (wrapped.handle, 0),
            16,
            4,
            Some((wrapped.handle, 0x100)),
            1 << 20,
        );
        let serial = m
            .submit(&mut list)
            .unwrap_or_else(|word| panic!("stream rejected at word {word}"));
        assert!(
            m.wait(serial, Duration::from_secs(5)) >= serial,
            "GPU did not finish"
        );
        assert_eq!(m.errors(), previous_errors, "GPU command error");

        let mut expected = vec![SENTINEL; memory.len / 4];
        for (i, record) in RECORDS.iter().enumerate() {
            expected[4 * i..4 * i + 3].copy_from_slice(record);
        }
        expected[SEED_WORD] = count;
        expected[COUNT_WORD] = count;
        expected[OUTPUT_WORD] = expected_groups;
        for (i, (&actual, &want)) in memory.words().iter().zip(&expected).enumerate() {
            assert_eq!(actual, want, "count {count}, word {i}");
        }
    }
    m.release(wrapped.handle);
    m.release(producer.handle);
    m.release(consumer.handle);
}

#[test]
fn gpu_written_single_record_uncounted_indirect_dispatch_in_one_submission() {
    let name = "gpu_written_single_record_uncounted_indirect_dispatch_in_one_submission";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param {
            kind: ParamKind::Uav,
            register: 0,
            space: 0,
            visibility: Visibility::All,
        }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    }
    .serialize();
    let pipeline = |code| {
        let container = with_root_signature(code, &layout).expect("shader container");
        m.compute_pipeline(&container)
            .unwrap_or_else(|e| panic!("compute pipeline: {e}"))
    };
    let (producer, consumer) = (pipeline(PRODUCER), pipeline(COUNT));
    let memory = Memory::new(1 << 16);
    let wrapped = m.wrap(memory.at, memory.len).expect("wrapped memory");
    let output = (wrapped.gpu + 0x200).to_le_bytes();
    let previous_errors = m.errors();

    for iter in 0..64u32 {
        // Fill the indirect argument buffer with zero before each submission so
        // an unordered indirect fetch would run 0 groups instead of producer's
        // [3,1,1] + [2,2,1] + [5,1,1] = 12 groups.
        memory.words().fill(0);
        memory.words()[SEED_WORD] = 4;
        let mut list = Stream::default();
        for _ in 0..2 {
            list.dispatch(
                producer.handle,
                producer.threads,
                (0, 0),
                &wrapped.gpu.to_le_bytes(),
                [1, 1, 1],
            );
            list.barrier();
            for off in [0u64, 32, 48] {
                let command = stream::Indirect::Dispatch {
                    pipeline: consumer.handle,
                    threads: consumer.threads,
                    heaps: (0, 0),
                    arguments: &output,
                };
                list.indirect(command, (wrapped.handle, off), 16, 1, None, 1 << 20);
            }
            list.barrier();
        }
        let serial = m
            .submit(&mut list)
            .unwrap_or_else(|word| panic!("stream rejected at word {word}"));
        assert!(
            m.wait(serial, Duration::from_secs(5)) >= serial,
            "GPU did not finish on iter {iter}"
        );
        assert_eq!(m.errors(), previous_errors, "GPU command error on iter {iter}");
        assert_eq!(
            memory.words()[OUTPUT_WORD],
            12,
            "iter {iter}: expected 3+4+5=12 groups from GPU-written single-record uncounted indirect dispatches"
        );
    }
    m.release(wrapped.handle);
    m.release(producer.handle);
    m.release(consumer.handle);
}

/// The GPU supplies the counts for a red draw and a green indexed draw.
/// In the two-buffer case both records end at the last byte of their buffer.
#[test]
fn gpu_written_counts_drive_single_record_draws_and_indexed_draws() {
    use super::{DRAW_PS, DRAW_VS, Program, RenderTargets, TextureArgs, blend_word, format};
    let name = "gpu_written_counts_drive_single_record_draws_and_indexed_draws";
    let Some(m) = bridge(name) else { return };
    let layout = |kind, visibility| RootLayout {
        params: vec![Param { kind, register: 0, space: 0, visibility }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let compute = layout(ParamKind::Uav, Visibility::All).serialize();
    let producer = with_root_signature(PRODUCER, &compute).unwrap();
    let producer = m.compute_pipeline(&producer).expect("producer");
    let graphics = layout(ParamKind::Constants { dwords: 4 }, Visibility::Pixel);
    let vs = with_root_signature(DRAW_VS, &graphics.for_stage(Visibility::Vertex).serialize()).unwrap();
    let ps = with_root_signature(DRAW_PS, &graphics.for_stage(Visibility::Pixel).serialize()).unwrap();
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = format::mtl::RGBA8_UNORM;
    targets.blend[0] = blend_word(true, [1, 1, 0], [1, 1, 0], 15);
    let render = m.render_pipeline(Program::Vertex(&vs), Some(&ps), &targets, &[]).expect("render");
    let target = m.texture(TextureArgs {
        kind: 2, format: targets.colors[0], width: 64, height: 64, usage: 5, storage: 0, ..Default::default()
    }).expect("target");
    let a = Memory::new(65536);
    let b = Memory::new(65536);
    let wa = m.wrap(a.at, a.len).expect("ordinary");
    let wb = m.wrap(b.at, b.len).expect("indexed");
    // Indices 0..3 are degenerate. The visible indexed draw starts at index 3.
    b.bytes()[6..12].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
    let red: Vec<_> = [1.0f32, 0.0, 0.0, 0.0].into_iter().flat_map(f32::to_le_bytes).collect();
    let green: Vec<_> = [0.0f32, 1.0, 0.0, 0.0].into_iter().flat_map(f32::to_le_bytes).collect();
    let previous_errors = m.errors();
    for (source, counted) in [(wa.handle, false), (wb.handle, false), (wb.handle, true)] {
        // Use a separate tail for the indexed record in the single-source batch.
        let draw = if source == wa.handle { 65500 } else { 65520 };
        a.words()[draw / 4..].fill(0);
        b.words()[65516 / 4..].fill(0);
        let indexed = if source == wa.handle { &a } else { &b };
        indexed.words()[65516 / 4 + 2] = 3;
        a.words()[SEED_WORD] = 0;
        let mut s = Stream::default();
        s.dispatch(producer.handle, producer.threads, (0, 0), &wa.gpu.to_le_bytes(), [1, 1, 1]);
        s.barrier();
        // Copy only the producer's [3, 1] so the two starts stay distinct.
        s.copy((wa.handle, 0), (wa.handle, draw as u64), 8);
        s.copy((wa.handle, 0), (source, 65516), 8);
        s.barrier();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(render.handle, 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Fragment, (0, 0), &red);
        // The 257th job runs in a partial group. A dynamic count of zero
        // suppresses only this last draw and requires the general kernel.
        s.indirect(stream::Indirect::Draw { primitive: 3 }, (wa.handle, 1024), 16, 1, None, 1 << 20);
        for i in 0..128 {
            let offset = if i == 0 { draw as u64 } else { 1024 + 16 * i };
            s.indirect(stream::Indirect::Draw { primitive: 3 }, (wa.handle, offset), 16, 1, None, 1 << 20);
            if i == 127 {
                s.args(stream::RenderStage::Fragment, (0, 0), &green);
            }
            let what = stream::Indirect::Indexed { primitive: 3, wide: false, index: (wb.handle, 0) };
            let offset = if i == 127 { 65516 } else { 4096 + 20 * i };
            let count = (counted && i == 127).then_some((wa.handle, 0x100));
            s.indirect(what, (source, offset), 20, 1, count, 1 << 20);
        }
        s.end_pass();
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), previous_errors);
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        let expected = [255, if counted { 0 } else { 255 }, 0, 0];
        for pixel in pixels.chunks_exact(4) {
            assert_eq!(pixel, expected, "counted={counted}");
        }
    }
    for handle in [target.handle, render.handle, producer.handle, wa.handle, wb.handle] {
        m.release(handle);
    }
}

#[test]
fn truncated_indirect_header_stops_before_lookahead() {
    let Some(m) = bridge("truncated_indirect_header_stops_before_lookahead") else { return };
    let mut s = Stream::default();
    s.barrier();
    let at = s.words().len();
    s.indirect(stream::Indirect::Draw { primitive: 3 }, (0, 0), 16, 1, None, 1 << 20);
    for n in 1..17 {
        assert_eq!(m.submit_words(&s.words()[..at + n]), Err(at as u64));
    }
}
