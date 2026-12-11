#!/usr/bin/env python3
"""Build seed corpora for the fuzz targets from the repository's Blosc fixtures.

* corpus/frame_prefix/: 18 zero parameter bytes (defaults) + each `.blosc` fixture.
* corpus/raw_lz4/: every compressed LZ4 stream inside the lz4/lz4hc fixtures, prefixed with
  its decoded size as a little-endian u32 `dst_capacity`.

Usage (from the repository root or `fuzz/`): python3 -I fuzz/make_seeds.py
"""
import gzip
import struct
import sys
from pathlib import Path

FUZZ = Path(__file__).resolve().parent
FIXTURES = FUZZ.parent / "tests" / "fixtures"
FRAME_PARAMS_LEN = 18


def subcodec_streams(frame: bytes, codec_id: int):
    if len(frame) < 16:
        return
    _ver, _verlz, flags, typesize = frame[:4]
    nbytes, blocksize, cbytes = struct.unpack_from("<III", frame, 4)
    if flags & 0x02 or flags >> 5 != codec_id or nbytes == 0 or blocksize == 0:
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
    zstd_dir = FUZZ / "corpus" / "zstd_diff"
    for sub in (
        "frame_prefix",
        "raw_lz4",
        "zstd_diff",
        "zstd_structured",
        "zstd_adversarial",
        "zlib_diff",
        "zlib_structured",
        "shuffle_diff",
        "gzip_diff",
    ):
        (FUZZ / "corpus" / sub).mkdir(parents=True, exist_ok=True)
    n_lz4 = 0
    n_zstd = 0
    for path in frames:
        frame = path.read_bytes()
        name = f"{path.parent.name}__{path.stem}"
        (prefix_dir / name).write_bytes(bytes(FRAME_PARAMS_LEN) + frame)
        for k, (capacity, payload) in enumerate(subcodec_streams(frame, 1)):
            (lz4_dir / f"{name}__{k}").write_bytes(struct.pack("<I", capacity) + payload)
            n_lz4 += 1
        for k, (capacity, payload) in enumerate(subcodec_streams(frame, 4)):
            (zstd_dir / f"{name}__{k}_m0").write_bytes(
                struct.pack("<IBB", capacity, 10, 0) + payload
            )
            (zstd_dir / f"{name}__{k}_m1").write_bytes(
                struct.pack("<IBB", capacity, 10, 1) + payload
            )
            n_zstd += 2
    shuffle_dir = FUZZ / "corpus" / "shuffle_diff"
    n_shuffle = 0
    for ts in (0, 1, 2, 3, 4, 7, 8, 16, 24, 32, 64):
        for length in (0, 1, 7, 8, 15, 32, 64, 256, 519, 1024):
            payload = bytes((i * 31 + ts * 7) & 0xFF for i in range(length))
            extra = (length ^ ts) & 0xFF
            (shuffle_dir / f"ts{ts}_len{length}").write_bytes(
                struct.pack("<BB", ts, extra) + payload
            )
            n_shuffle += 1

    gzip_dir = FUZZ / "corpus" / "gzip_diff"
    gzip_payloads = [
        ("empty", b""),
        ("hello", b"hello blosc-decode gzip world!"),
        ("repeat", b"ABCD" * 256),
        ("mixed", bytes(range(256)) * 4),
    ]
    n_gzip = 0
    for gname, raw in gzip_payloads:
        gz = gzip.compress(raw, compresslevel=6, mtime=0)
        # Raw mode (`mode & 1 == 0`) with 2-byte LE capacity header.
        (gzip_dir / f"{gname}").write_bytes(struct.pack("<BH", 0, len(raw)) + gz)
        n_gzip += 1
    # Concatenated two-member gzip seed.
    gz2 = gzip.compress(b"first-member", mtime=0) + gzip.compress(b"second-member", mtime=0)
    (gzip_dir / "concat_2members").write_bytes(struct.pack("<BH", 0, 25) + gz2)
    n_gzip += 1

    print(
        f"{len(frames)} frame_prefix seeds, {n_lz4} raw_lz4 seeds, {n_zstd} zstd_diff seeds, "
        f"{n_shuffle} shuffle_diff seeds, {n_gzip} gzip_diff seeds"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
