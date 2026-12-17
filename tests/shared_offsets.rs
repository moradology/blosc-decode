//! Shared physical blocks in Blosc1 offset tables.
use blosc_decode::{
    Chunk, DecodeLimits, Header, Scratch, StreamingBloscDecoder, decompress, decompress_into,
};

// Each physical block contains one verbatim stream.
fn frame(ids: &[usize]) -> Vec<u8> {
    let base = 16 + 4 * ids.len();
    let count = ids.iter().max().unwrap() + 1;
    let mut src = vec![2, 1, 0x10, 1];
    for value in [4 * ids.len(), 4, base + 8 * count]
        .into_iter()
        .chain(ids.iter().map(|id| base + 8 * id))
    {
        src.extend((value as u32).to_le_bytes());
    }
    for i in 0..count {
        src.extend(4u32.to_le_bytes());
        src.extend([i as u8 + 1; 4]);
    }
    src
}

fn check(ids: &[usize]) {
    let src = frame(ids);
    let expected: Vec<_> = ids.iter().flat_map(|&id| [id as u8 + 1; 4]).collect();
    assert_eq!(decompress(&src).unwrap(), expected);
    let mut out = vec![0; expected.len()];
    assert_eq!(decompress_into(&src, &mut out), Ok(expected.len()));
    assert_eq!(out, expected);
    let limits = DecodeLimits::default();
    let chunk = Chunk::open(&src, limits).unwrap();
    let mut scratch = Scratch::new();
    out.fill(0);
    assert_eq!(
        chunk.decode_into(&mut out, &mut scratch),
        Ok(expected.len())
    );
    assert_eq!(out, expected);
    let h = Header::parse(&src).unwrap();
    let table = &src[h.block_table_range().unwrap()];
    let mut ranges = vec![0..0; ids.len()];
    h.block_compressed_ranges_into(table, &mut ranges).unwrap();
    for (j, &id) in ids.iter().enumerate() {
        let start = 16 + table.len() + 8 * id;
        assert_eq!(ranges[j], start..start + 8);
        // The single-range API scans the table on each call.
        if ids.len() < 100 || j == 0 {
            assert_eq!(h.block_compressed_range(table, j).unwrap(), ranges[j]);
        }
        let mut block = [0; 4];
        assert_eq!(chunk.decode_block_into(j, &mut block, &mut scratch), Ok(4));
        assert_eq!(block, expected[4 * j..4 * j + 4]);
    }
    let mut stream = StreamingBloscDecoder::new(limits);
    out.fill(0);
    for part in src.chunks(3) {
        assert_eq!(stream.push_into(part, &mut out), Ok(part.len()));
    }
    assert_eq!(stream.finish(), Ok(expected.len()));
    assert_eq!(out, expected);
}

#[test]
fn ordered() {
    check(&[0, 0, 1]);
    check(&[0, 1, 1, 1]);
    check(&[0, 0, 0]);
}
#[test]
fn permuted() {
    check(&[1, 0, 2, 0, 1]);
}
#[test]
fn long_run() {
    check(&vec![0; 100_000]);
}

#[test]
fn invalid_offsets() {
    for bad in [27, 35, 44, 45, u32::MAX] {
        let mut src = frame(&[0, 0, 1]);
        src[24..28].copy_from_slice(&bad.to_le_bytes());
        assert!(decompress(&src).is_err());
        let mut stream = StreamingBloscDecoder::new(DecodeLimits::default());
        assert!(stream.push_into(&src, &mut [0; 12]).is_err());
    }
    let src = frame(&[0, 0, 1]);
    assert!(decompress(&src[..src.len() - 1]).is_err());
}

#[test]
fn prefix_aliases_stop_at_next_distinct_offset() {
    use blosc_decode::PrefixOpen;
    let mut src = frame(&[0, 0, 1]);
    for next in [36u32, 35] {
        src[24..28].copy_from_slice(&next.to_le_bytes());
        let PrefixOpen::Ready(chunk) =
            Chunk::open_prefix(&src[..36], src.len(), DecodeLimits::default()).unwrap()
        else {
            panic!("complete table")
        };
        assert_eq!(chunk.block_available(0), next == 36);
        assert_eq!(chunk.block_available(1), next == 36);
        assert!(!chunk.block_available(2));
    }
}
