use blosc_decode::{Scratch, shuffle::unshuffle_into};
use std::{hint::black_box, time::Instant};

fn rate(n: usize, mut run: impl FnMut()) -> usize {
    let mut times = [0; 7];
    for t in &mut times {
        let start = Instant::now();
        for _ in 0..(16777216 / n) {
            run();
        }
        *t = (16.0 / start.elapsed().as_secs_f64()) as usize;
    }
    times.sort();
    times[3]
}

fn main() {
    for w in 1..=255 {
        for tail in 0..w {
            let n = w * 17;
            let src: Vec<_> = (0..n + tail).map(|i| i as u8).collect();
            let mut dst = vec![0; src.len() + 1];
            unshuffle_into(&src, &mut dst, w).unwrap();
            for i in 0..n {
                assert_eq!(dst[i], src[i % w * 17 + i / w]);
            }
            assert_eq!(&dst[n..src.len()], &src[n..]);
            assert_eq!(dst[src.len()], 0);
        }
    }
    let mut s = Scratch::new();
    for n in [4096, 65536, 1048576] {
        for w in [2, 4, 8, 16] {
            let src = std::fs::read(format!("../{n}-{w}")).unwrap();
            let mut dst = vec![0; n];
            assert_eq!(s.decompress_into(&src, &mut dst).unwrap(), n);
            for (i, bytes) in dst.chunks_exact(w).enumerate() {
                assert_eq!(bytes, &((i % 997) as u128).to_le_bytes()[..w]);
            }
            let buf = dst.clone();
            let flat = rate(n, || {
                unshuffle_into(black_box(&buf), black_box(&mut dst), w).unwrap();
            });
            let full = rate(n, || {
                s.decompress_into(black_box(&src), black_box(&mut dst))
                    .unwrap();
            });
            println!("MiB/s {n} {w} {flat} {full}");
        }
    }
}
