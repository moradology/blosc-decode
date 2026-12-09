#!/usr/bin/env python3
"""Build seed corpora for the fuzz targets from the repository's Blosc fixtures.

* corpus/frame_prefix/: 18 zero parameter bytes (defaults) + each `.blosc` fixture.
* corpus/raw_lz4/: every compressed LZ4 stream inside the lz4/lz4hc fixtures, prefixed with
  its decoded size as a little-endian u32 `dst_capacity`.

Usage (from the repository root or `fuzz/`): python3 -I fuzz/make_seeds.py
"""
import struct
import sys
from pathlib import Path

FUZZ = Path(__file__).resolve().parent
FIXTURES = FUZZ.parent / "tests" / "fixtures"
FRAME_PARAMS_LEN = 18


def lz4_streams(frame: bytes):
    if len(frame) < 16:
        return
    _ver, _verlz, flags, typesize = frame[:4]
    nbytes, blocksize, cbytes = struct.unpack_from("<III", frame, 4)
    if flags & 0x02 or flags >> 5 != 1 or nbytes == 0 or blocksize == 0:
        return
    nblocks = -(-nbytes // blocksize)
    for j in range(nblocks):
        bsize = blocksize if j + 1 < nblocks else nbytes - j * blocksize
        (pos,) = struct.unpack_from("<i", frame, 16 + 4 * j)
        split = (
            not flags & 0x10
            and typesize <= 16
            and bsize // typesize >= 128
            and bsize == blocksize
        )
        nstreams = typesize if split else 1
        for _ in range(nstreams):
            (ct,) = struct.unpack_from("<i", frame, pos)
            payload = frame[pos + 4 : pos + 4 + ct]
            pos += 4 + ct
            if 0 < ct != bsize // nstreams:
                yield bsize // nstreams, payload


def main() -> int:
    frames = sorted(FIXTURES.glob("*/*.blosc"))
    if not frames:
        print(f"no fixtures under {FIXTURES}", file=sys.stderr)
        return 1
    prefix_dir = FUZZ / "corpus" / "frame_prefix"
    lz4_dir = FUZZ / "corpus" / "raw_lz4"
    prefix_dir.mkdir(parents=True, exist_ok=True)
    lz4_dir.mkdir(parents=True, exist_ok=True)
    n_lz4 = 0
    for path in frames:
        frame = path.read_bytes()
        name = f"{path.parent.name}__{path.stem}"
        (prefix_dir / name).write_bytes(bytes(FRAME_PARAMS_LEN) + frame)
        for k, (capacity, payload) in enumerate(lz4_streams(frame)):
            (lz4_dir / f"{name}__{k}").write_bytes(struct.pack("<I", capacity) + payload)
            n_lz4 += 1
    print(f"{len(frames)} frame_prefix seeds, {n_lz4} raw_lz4 seeds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
