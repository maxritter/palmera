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
