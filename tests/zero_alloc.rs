//! Automated allocation-count verification using a counting `GlobalAlloc`.
//!
//! Proves that steady-state decoding with a warm `Scratch` performs **0 heap allocations**
//! across all 4 sub-codecs (`blosclz`, `lz4`, `zlib`, `zstd`), split & non-split blocks,
//! and `none` / `shuffle` / `bitshuffle` filters.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::PathBuf;

use blosc_decode::{Chunk, DecodeLimits, Scratch};

/// Thread-local counting allocator so allocations from `libtest`'s harness thread cannot
/// pollute measurements taken on the test thread.
struct ThreadLocalCountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc(bytes: usize) {
    let _ = COUNTING.try_with(|c| {
        if c.get() {
            ALLOCS.with(|a| a.set(a.get() + 1));
            BYTES.with(|b| b.set(b.get() + bytes));
        }
    });
}

// SAFETY: delegates directly to `System` after recording per-thread counts in const-initialized
// TLS (which never allocates).
unsafe impl GlobalAlloc for ThreadLocalCountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        // SAFETY: `layout` satisfies `GlobalAlloc::alloc` preconditions forwarded from the caller.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` and `layout` satisfy `GlobalAlloc::dealloc` preconditions forwarded from the caller.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        // SAFETY: `layout` satisfies `GlobalAlloc::alloc_zeroed` preconditions forwarded from the caller.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size.saturating_sub(layout.size()));
        // SAFETY: `ptr`, `layout`, and `new_size` satisfy `GlobalAlloc::realloc` preconditions forwarded from the caller.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: ThreadLocalCountingAlloc = ThreadLocalCountingAlloc;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

struct CountingGuard;

impl Drop for CountingGuard {
    fn drop(&mut self) {
        COUNTING.with(|c| c.set(false));
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    ALLOCS.with(|a| a.set(0));
    BYTES.with(|b| b.set(0));
    COUNTING.with(|c| c.set(true));
    let _guard = CountingGuard;
    let out = f();
    COUNTING.with(|c| c.set(false));
    let allocs = ALLOCS.with(Cell::get);
    let bytes = BYTES.with(Cell::get);
    (out, allocs, bytes)
}

#[test]
fn steady_state_zero_allocs_all_codecs_and_filters() {
    let base = fixtures();

    #[allow(unused_mut)]
    let mut cases: Vec<(&str, &str, &str)> = vec![
        (
            "blosclz_noshuffle_split",
            "blosc_split/smooth_f32.blosclz_noshuffle.blosc",
            "blosc_split/smooth_f32.raw.bin",
        ),
        (
            "blosclz_shuffle_split",
            "blosc_split/smooth_f32.blosclz_shuffle.blosc",
            "blosc_split/smooth_f32.raw.bin",
        ),
        (
            "blosclz_bitshuffle_split",
            "blosc_split/smooth_f32.blosclz_bitshuffle.blosc",
            "blosc_split/smooth_f32.raw.bin",
        ),
        (
            "lz4_noshuffle_split",
            "blosc_split/smooth_f32.lz4_noshuffle.blosc",
            "blosc_split/smooth_f32.raw.bin",
        ),
        (
            "lz4_shuffle_split",
            "blosc_split/smooth_f32.lz4_shuffle.blosc",
            "blosc_split/smooth_f32.raw.bin",
        ),
        (
            "lz4_bitshuffle_split",
            "blosc_split/smooth_f32.lz4_bitshuffle.blosc",
            "blosc_split/smooth_f32.raw.bin",
        ),
        (
            "lz4_bitshuffle_multi_65k",
            "blosc_reference/lz4_bitshuffle_i4_19387_bs65536.blosc",
            "blosc_reference/lz4_bitshuffle_i4_19387_bs65536.raw",
        ),
        (
            "lz4_shuffle_c16_513",
            "blosc_reference/lz4_shuffle_c16_513.blosc",
            "blosc_reference/lz4_shuffle_c16_513.raw",
        ),
    ];

    #[cfg(feature = "zlib")]
    cases.extend([
        (
            "zlib_noshuffle_split",
            "blosc_reference/zlib_noshuffle_f4_4096.blosc",
            "blosc_reference/zlib_noshuffle_f4_4096.raw",
        ),
        (
            "zlib_shuffle_split",
            "blosc_reference/zlib_shuffle_f4_4096.blosc",
            "blosc_reference/zlib_shuffle_f4_4096.raw",
        ),
        (
            "zlib_bitshuffle_split",
            "blosc_reference/zlib_bitshuffle_f4_4096.blosc",
            "blosc_reference/zlib_bitshuffle_f4_4096.raw",
        ),
    ]);

    #[cfg(feature = "zstd")]
    cases.extend([
        (
            "zstd_bitshuffle_f4_4096",
            "blosc_reference/zstd_bitshuffle_f4_4096.blosc",
            "blosc_reference/zstd_bitshuffle_f4_4096.raw",
        ),
        (
            "zstd_bitshuffle_multi",
            "blosc_reference/zstd_bitshuffle_i4_3003_bs4096.blosc",
            "blosc_reference/zstd_bitshuffle_i4_3003_bs4096.raw",
        ),
        (
            "zstd_shuffle_f8_1001",
            "blosc_reference/zstd_shuffle_f8_1001.blosc",
            "blosc_reference/zstd_shuffle_f8_1001.raw",
        ),
        (
            "zstd_bitshuffle_t12_256",
            "blosc_reference/zstd_bitshuffle_t12_256.blosc",
            "blosc_reference/zstd_bitshuffle_t12_256.raw",
        ),
    ]);

    for (name, rel_blosc, rel_raw) in cases {
        let enc = std::fs::read(base.join(rel_blosc)).unwrap();
        let raw = std::fs::read(base.join(rel_raw)).unwrap();
        let mut out = vec![0u8; raw.len()];
        let mut scratch = Scratch::new();

        // Cold call warms `scratch`.
        let (n, cold_allocs, cold_bytes) =
            measure_allocs(|| scratch.decompress_into(&enc, &mut out).unwrap());
        assert_eq!(n, raw.len(), "{name} cold len");
        assert_eq!(out, raw, "{name} cold bytes");

        // Warm call via `Scratch::decompress_into`: MUST perform 0 allocations/reallocations.
        out.fill(0xAA);
        let (n, warm_allocs, warm_bytes) =
            measure_allocs(|| scratch.decompress_into(&enc, &mut out).unwrap());
        assert_eq!(n, raw.len(), "{name} warm len");
        assert_eq!(out, raw, "{name} warm bytes");
        eprintln!(
            "{name:<28} cold: {cold_allocs:>3} allocs ({cold_bytes:>8} B) | warm: {warm_allocs:>3} allocs ({warm_bytes:>8} B)"
        );
        assert_eq!(
            warm_allocs, 0,
            "{name}: expected 0 steady-state allocations via Scratch::decompress_into, got {warm_allocs} ({warm_bytes} B)"
        );

        // Warm call via `Scratch::decompress_into_with`: MUST perform 0 allocations/reallocations.
        out.fill(0x55);
        let limits = DecodeLimits::new(out.len());
        let (n, with_allocs, with_bytes) = measure_allocs(|| {
            scratch
                .decompress_into_with(&enc, &mut out, limits)
                .unwrap()
        });
        assert_eq!(n, raw.len(), "{name} with len");
        assert_eq!(out, raw, "{name} with bytes");
        assert_eq!(
            with_allocs, 0,
            "{name}: expected 0 steady-state allocations via Scratch::decompress_into_with, got {with_allocs} ({with_bytes} B)"
        );

        // Warm call via `Scratch::decompress_with`: MUST allocate ONLY the output Vec (1 alloc).
        let (owned, owned_allocs, owned_bytes) =
            measure_allocs(|| scratch.decompress_with(&enc, limits).unwrap());
        assert_eq!(owned, raw, "{name} owned bytes");
        assert_eq!(
            owned_allocs, 1,
            "{name}: expected exactly 1 allocation (output Vec) via Scratch::decompress_with, got {owned_allocs} ({owned_bytes} B)"
        );
        assert_eq!(owned_bytes, raw.len(), "{name} owned alloc bytes");

        // `Scratch::shrink_to` with a cap >= current block capacity is a zero-alloc no-op.
        let cap = scratch.allocated_bytes();
        scratch.shrink_to(cap);
        out.fill(0x33);
        let (n, shrink_allocs, shrink_bytes) =
            measure_allocs(|| scratch.decompress_into(&enc, &mut out).unwrap());
        assert_eq!(n, raw.len(), "{name} post-shrink len");
        assert_eq!(out, raw, "{name} post-shrink bytes");
        assert_eq!(
            shrink_allocs, 0,
            "{name}: expected 0 steady-state allocations after no-op shrink_to, got {shrink_allocs} ({shrink_bytes} B)"
        );

        // Warm call via `Chunk::open` + `Chunk::decode_block_into`: MUST perform 0 allocations.
        out.fill(0xCC);
        let ((), block_allocs, block_bytes) = measure_allocs(|| {
            let chunk = Chunk::open(&enc, limits).unwrap();
            for j in 0..chunk.nblocks() {
                let range = chunk.block_range(j).unwrap();
                let written = chunk
                    .decode_block_into(j, &mut out[range], &mut scratch)
                    .unwrap();
                assert_eq!(written, chunk.block_range(j).unwrap().len());
            }
        });
        assert_eq!(out, raw, "{name} block bytes");
        assert_eq!(
            block_allocs, 0,
            "{name}: expected 0 steady-state allocations via decode_block_into, got {block_allocs} ({block_bytes} B)"
        );
    }

    #[cfg(feature = "zstd")]
    {
        // 1) Pure RLE zstd frame: true 0 allocations in steady state.
        let zstd_rle_frame = [0x28u8, 0xb5, 0x2f, 0xfd, 0x20, 64, 0x03, 0x02, 0, 42];
        let bstart = 20u32;
        let frame_size = zstd_rle_frame.len() as u32;
        let cbytes = bstart + 4 + frame_size;
        let mut rle_blosc = vec![2u8, 1, 0x10 | (4 << 5), 1];
        for v in [64u32, 64, cbytes, bstart, frame_size] {
            rle_blosc.extend_from_slice(&v.to_le_bytes());
        }
        rle_blosc.extend_from_slice(&zstd_rle_frame);
        let mut out = [0u8; 64];
        let mut scratch = Scratch::new();
        let (_, cold_allocs, cold_bytes) =
            measure_allocs(|| scratch.decompress_into(&rle_blosc, &mut out).unwrap());
        let (_, warm_allocs, warm_bytes) =
            measure_allocs(|| scratch.decompress_into(&rle_blosc, &mut out).unwrap());
        eprintln!(
            "{:<28} cold: {cold_allocs:>3} allocs ({cold_bytes:>8} B) | warm: {warm_allocs:>3} allocs ({warm_bytes:>8} B)",
            "zstd_rle_64"
        );
        assert_eq!(out, [42u8; 64]);
        assert_eq!(
            warm_allocs, 0,
            "zstd_rle_64: expected 0 steady-state allocations"
        );
    }
}

/// Deterministic, moderately compressible test data: pseudo-random words, runs and noise.
#[cfg(any(feature = "zstd", feature = "zlib"))]
fn sample_data(len: usize) -> Vec<u8> {
    const WORDS: [&[u8]; 8] = [
        b"zarr ",
        b"chunk ",
        b"blosc ",
        b"decode ",
        b"parquet ",
        b"page ",
        b"\n",
        b"0.125 ",
    ];
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut out = Vec::with_capacity(len + 16);
    while out.len() < len {
        let r = next();
        match r % 16 {
            0 => out.extend(std::iter::repeat_n((r >> 8) as u8, (r >> 16) as usize % 64)),
            1 => out.extend((0..(r >> 16) % 32).map(|_| next() as u8)),
            _ => out.extend_from_slice(WORDS[(r >> 8) as usize % WORDS.len()]),
        }
    }
    out.truncate(len);
    out
}

#[cfg(feature = "zstd")]
#[test]
fn standalone_zstd_steady_state_zero_allocs() {
    use blosc_decode::zstd::{ZstdScratch, decompress_frames_into, decompress_into};
    use ruzstd::encoding::{CompressionLevel, compress_to_vec};

    // `ruzstd` stores literals raw; the decoder reads them in place, so even the cold call
    // allocates nothing.
    let raw = sample_data(300_000);
    let ruzstd_frame = compress_to_vec(&raw[..], CompressionLevel::Fastest);
    let mut out = vec![0u8; 2 * raw.len()];
    let mut scratch = ZstdScratch::new();
    let (n, raw_lits_allocs, _) =
        measure_allocs(|| decompress_into(&ruzstd_frame, &mut out, 1 << 20, &mut scratch).unwrap());
    assert_eq!(&out[..n], &raw[..]);
    assert_eq!((raw_lits_allocs, scratch.allocated_bytes()), (0, 0));

    // Three blocks of 100 000 RLE-coded literals each: these are decoded into the scratch's
    // literals buffer, which reaches its peak size on the cold call.
    let mut frame = vec![0x28, 0xB5, 0x2F, 0xFD, 0xA0]; // single segment, 4-byte content size
    frame.extend_from_slice(&300_000u32.to_le_bytes());
    let mut raw = Vec::new();
    for (i, byte) in (*b"xyz").into_iter().enumerate() {
        let block_header = u32::from(i == 2) | (2 << 1) | (5 << 3); // Compressed_Block, 5 B
        frame.extend_from_slice(&block_header.to_le_bytes()[..3]);
        let literals_header = (100_000u32 << 4) | (3 << 2) | 1; // RLE, 20-bit size
        frame.extend_from_slice(&literals_header.to_le_bytes()[..3]);
        frame.extend([byte, 0]); // the RLE byte, then zero sequences
        raw.resize(raw.len() + 100_000, byte);
    }

    let (n, cold_allocs, _) =
        measure_allocs(|| decompress_into(&frame, &mut out, 1 << 20, &mut scratch).unwrap());
    assert_eq!(&out[..n], &raw[..]);
    assert!(cold_allocs >= 1 && scratch.allocated_bytes() > 0);

    let (n, warm_allocs, warm_bytes) =
        measure_allocs(|| decompress_into(&frame, &mut out, 1 << 20, &mut scratch).unwrap());
    assert_eq!(&out[..n], &raw[..]);
    assert_eq!(
        warm_allocs, 0,
        "warm decompress_into allocated {warm_bytes} B"
    );

    let two_frames = [&frame[..], &frame[..]].concat();
    let (n, multi_allocs, _) = measure_allocs(|| {
        decompress_frames_into(&two_frames, &mut out, 1 << 20, &mut scratch).unwrap()
    });
    assert_eq!(n, 2 * raw.len());
    assert_eq!(&out[..raw.len()], &raw[..]);
    assert_eq!(&out[raw.len()..n], &raw[..]);
    assert_eq!(multi_allocs, 0, "warm decompress_frames_into allocated");

    // `clear` releases the literals buffer; the next decode re-grows it once.
    scratch.clear();
    assert_eq!(scratch.allocated_bytes(), 0);
    decompress_into(&frame, &mut out, 1 << 20, &mut scratch).unwrap();
    let (_, rewarm_allocs, _) =
        measure_allocs(|| decompress_into(&frame, &mut out, 1 << 20, &mut scratch).unwrap());
    assert_eq!(rewarm_allocs, 0);
}

#[cfg(feature = "zlib")]
#[test]
fn standalone_zlib_never_allocates() {
    use blosc_decode::zlib::{ZlibScratch, decompress_into};
    use std::io::Write;

    let raw = sample_data(200_000);
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(&raw).unwrap();
    let stream = enc.finish().unwrap();

    let mut out = vec![0u8; raw.len()];
    let (n, allocs, bytes) = measure_allocs(|| {
        let mut scratch = ZlibScratch::new();
        decompress_into(&stream, &mut out, &mut scratch).unwrap()
    });
    assert_eq!(&out[..n], &raw[..]);
    assert_eq!(
        allocs, 0,
        "zlib decode (including scratch creation) allocated {bytes} B"
    );
}

#[cfg(all(feature = "zlib", feature = "zstd"))]
#[test]
fn disjoint_block_slice_decode_zero_alloc_warm() {
    use blosc_decode::{Header, Scratch};

    let fixtures: &[&[u8]] = &[
        include_bytes!("fixtures/blosc_reference/zstd_bitshuffle_f4_4096.blosc"),
        include_bytes!("fixtures/blosc_reference/zlib_shuffle_f4_4096.blosc"),
        include_bytes!("fixtures/blosc_reference/lz4_bitshuffle_i4_19387_bs65536.blosc"),
        include_bytes!("fixtures/blosc_reference/blosclz_bitshuffle_f8_1001.blosc"),
    ];

    let mut scratch = Scratch::new();
    let max_block = fixtures
        .iter()
        .map(|f| Header::parse(&f[..Header::LEN]).unwrap().max_block_len())
        .max()
        .unwrap();
    let mut out = vec![0u8; max_block];

    // Warm up scratch across all codecs
    for encoded in fixtures {
        let hdr = Header::parse(&encoded[..Header::LEN]).unwrap();
        let table = hdr.block_table_range().map_or(&[][..], |r| &encoded[r]);
        for j in 0..hdr.nblocks() {
            let r = hdr.block_compressed_range(table, j).unwrap();
            hdr.decode_block_slice_into(j, &encoded[r], &mut out, &mut scratch)
                .unwrap();
        }
    }

    // Measure steady-state disjoint per-block decoding: must perform 0 heap allocations.
    let ((), allocs, bytes) = measure_allocs(|| {
        for encoded in fixtures {
            let hdr = Header::parse(&encoded[..Header::LEN]).unwrap();
            let table = hdr.block_table_range().map_or(&[][..], |r| &encoded[r]);
            for j in 0..hdr.nblocks() {
                let r = hdr.block_compressed_range(table, j).unwrap();
                let (n, _) = hdr
                    .decode_block_slice_into(j, &encoded[r], &mut out, &mut scratch)
                    .unwrap();
                assert_eq!(n, hdr.block_range(j).unwrap().len());
            }
        }
    });
    assert_eq!(
        allocs, 0,
        "warm disjoint block decode allocated {allocs} times ({bytes} B)"
    );
}

/// cargo test --release --test zero_alloc streaming_throughput -- --ignored --nocapture
/// Repeat one real split LZ4+bitshuffle block so every cold allocation stays
/// live through the last block. For this workload the sum of allocation sizes
/// therefore equals peak live bytes (no codec allocations or temporary sort).
#[test]
#[ignore = "release benchmark"]
fn streaming_throughput() {
    use blosc_decode::{StreamingBloscDecoder, decompress};
    use std::{hint::black_box, time::Instant};

    let fixture = include_bytes!("fixtures/blosc_reference/lz4_bitshuffle_i4_19387_bs65536.blosc");
    let word = |i| u32::from_le_bytes(fixture[i..i + 4].try_into().unwrap()) as usize;
    let payload = &fixture[word(16)..word(20)];
    let count = 256;
    let size = word(8) * count;
    let start = 16 + 4 * count;
    let mut input = fixture[..4].to_vec();
    for n in [size, word(8), start + count * payload.len()]
        .into_iter()
        .chain((0..count).map(|j| start + j * payload.len()))
    {
        input.extend_from_slice(&(n as u32).to_le_bytes());
    }
    input.extend(payload.repeat(count));
    let (expected, _, whole) = measure_allocs(|| decompress(&input).unwrap());
    let mut out = vec![0; size];
    let mut scratch = Scratch::new();
    let (_, _, into) = measure_allocs(|| scratch.decompress_into(&input, &mut out).unwrap());
    assert_eq!(out, expected);
    assert_eq!(whole, size + into);
    assert_eq!(into, scratch.allocated_bytes());
    let mut decoder = StreamingBloscDecoder::new(DecodeLimits::default());
    let stream = |d: &mut StreamingBloscDecoder, verify: bool| {
        d.reset();
        for part in input.chunks(4096) {
            d.push(part, |r, b| {
                if verify {
                    assert_eq!(b, &expected[r]);
                }
                black_box(b);
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(d.finish().unwrap(), size);
    };
    let (_, _, peak) = measure_allocs(|| stream(&mut decoder, true));
    assert_eq!(peak, decoder.allocated_bytes());
    assert_eq!(measure_allocs(|| stream(&mut decoder, false)).1, 0);
    println!(
        "input={} output={size} block={} payload={} blocks={count}",
        input.len(),
        word(8),
        payload.len()
    );
    let time = |name: &str, bytes, run: &mut dyn FnMut()| {
        let mut samples = [0.0; 7];
        for rate in &mut samples {
            let start = Instant::now();
            for _ in 0..10 {
                run();
            }
            *rate = 10.0 * size as f64 / 1048576.0 / start.elapsed().as_secs_f64();
        }
        samples.sort_by(f64::total_cmp);
        println!("{name}: peak={bytes} B median={:.2} MiB/s", samples[3]);
    };
    time("decompress", whole, &mut || {
        black_box(decompress(black_box(&input)).unwrap());
    });
    time("Scratch::decompress_into", into, &mut || {
        scratch
            .decompress_into(black_box(&input), black_box(&mut out))
            .unwrap();
    });
    let mut direct = StreamingBloscDecoder::new(DecodeLimits::default());
    let push_into = |d: &mut StreamingBloscDecoder, dst: &mut [u8]| {
        d.reset();
        for part in input.chunks(4096) {
            d.push_into(part, dst).unwrap();
        }
        assert_eq!(d.finish().unwrap(), size);
    };
    out.fill(0);
    let (_, _, direct_peak) = measure_allocs(|| push_into(&mut direct, &mut out));
    assert_eq!(out, expected);
    assert_eq!(direct_peak, direct.allocated_bytes());
    assert_eq!(measure_allocs(|| push_into(&mut direct, &mut out)).1, 0);
    time("push_into", direct_peak, &mut || {
        push_into(&mut direct, black_box(&mut out))
    });
    time("push", peak, &mut || stream(&mut decoder, false));
}

#[test]
fn streaming_reuses_table_and_fragment_buffers() {
    use blosc_decode::StreamingBloscDecoder;
    let input = include_bytes!("fixtures/blosc_reference/lz4_bitshuffle_i4_19387_bs65536.blosc");
    let mut d = StreamingBloscDecoder::new(DecodeLimits::default());
    let mut run = || {
        d.reset();
        for part in input.chunks(37) {
            d.push(part, |_, _| Ok(())).unwrap();
        }
        d.finish().unwrap()
    };
    let n = run();
    assert_eq!(measure_allocs(run), (n, 0, 0));
}
