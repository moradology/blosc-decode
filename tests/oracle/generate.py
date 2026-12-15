"""Writes fresh c-blosc frames for the differential oracle (tests/oracle.rs).

Run via `tests/oracle/run.sh`; pinned versions live there. Usage: generate.py OUT_DIR

Layout of OUT_DIR:
  valid.tsv      name \t frame-file \t raw-file     (every one must decode byte-for-byte)
  lz4.tsv        name \t block-file \t raw-file     (raw LZ4 blocks from LZ4_compress_default)
  malformed.tsv  name \t frame-file \t reference accepts (1) / rejects (0)  (informational)
"""

import itertools
import os
import random
import struct
import sys

import blosc
import lz4.block

CNAMES = ["blosclz", "lz4", "lz4hc", "zlib", "zstd"]
FILTERS = {"nofilter": blosc.NOSHUFFLE, "shuffle": blosc.SHUFFLE, "bitshuffle": blosc.BITSHUFFLE}
TYPESIZES = [1, 2, 3, 4, 5, 7, 8, 12, 16, 17, 31, 32, 255]
# 0 asks c-blosc to pick; small explicit sizes force many blocks, partial last blocks and
# blocks below / above the 128-byte split threshold (MIN_BUFFERSIZE) per stream.
BLOCKSIZES = [0, 64, 256, 1000, 4096, 65536]
LENGTHS = [0, 1, 7, 31, 32, 33, 127, 128, 129, 255, 1000, 4099, 10007, 70001]


def payload(rng, kind, n):
    if kind == "zeros":
        return bytes(n)
    if kind == "random":
        return rng.randbytes(n)
    if kind == "ramp":  # compressible, with byte-plane structure shuffle likes
        return bytes((i // 8 * 3 + (i % 8)) & 0xFF for i in range(n))
    words = [rng.randrange(0, 1 << 16) for _ in range(n // 2 + 1)]
    return b"".join(struct.pack("<H", w & 0xFF0F) for w in words)[:n]  # mixed


def write(out, name, data):
    with open(os.path.join(out, name), "wb") as f:
        f.write(data)


def main(out):
    os.makedirs(out, exist_ok=True)
    rng = random.Random(0xB10C)
    valid, lz4_rows, malformed = [], [], []
    index = itertools.count()
    blosc.set_nthreads(1)

    def add(cname, fname, ts, bs, n, kind, clevel):
        raw = payload(rng, kind, n)
        blosc.set_blocksize(bs)
        try:
            frame = blosc.compress(raw, typesize=ts, clevel=clevel, shuffle=FILTERS[fname], cname=cname)
        finally:
            blosc.set_blocksize(0)
        assert blosc.decompress(frame) == raw, "reference does not round-trip itself"
        name = f"{next(index):05d}_{cname}_{fname}_t{ts}_bs{bs}_n{n}_{kind}_c{clevel}"
        write(out, name + ".blosc", frame)
        write(out, name + ".raw", raw)
        valid.append((name, name + ".blosc", name + ".raw"))
        return name, frame

    # Full matrix on a thinner slice, then a randomized sample over the whole cross product.
    for cname, fname in itertools.product(CNAMES, FILTERS):
        for ts in TYPESIZES:
            for n in LENGTHS:
                add(cname, fname, ts, 0, n, "ramp" if n % 2 else "mixed", 5)
    combos = list(itertools.product(CNAMES, FILTERS, TYPESIZES, BLOCKSIZES, LENGTHS,
                                    ["zeros", "random", "ramp", "mixed"], [1, 5, 9]))
    for c in rng.sample(combos, 1500):
        add(*c)

    # Malformed-input acceptance differences (not failures): mutate real frames.
    seeds = [add("lz4", "shuffle", 4, 0, 4099, "ramp", 5), add("zstd", "bitshuffle", 8, 1000, 4099, "mixed", 5)]
    for base, frame in seeds:
        muts = {
            "version_0": (0, 0), "version_3": (0, 3), "version_255": (0, 255),
            "lz4ver_0": (1, 0), "lz4ver_9": (1, 9), "lz4ver_255": (1, 255),
        }
        cases = {k: bytes([*frame[:p], v, *frame[p + 1:]]) for k, (p, v) in muts.items()}
        cases["trailing_junk"] = frame + b"\xde\xad\xbe\xef"
        cases["truncated_header"] = frame[:12]
        cases["truncated_body"] = frame[: len(frame) // 2]
        cases["cbytes_gt_len"] = frame[:12] + struct.pack("<I", len(frame) + 100) + frame[16:]
        cases["nbytes_x2"] = frame[:4] + struct.pack("<I", struct.unpack("<I", frame[4:8])[0] * 2) + frame[8:]
        for k, bad in cases.items():
            try:
                blosc.decompress(bad)
                ok = 1
            except Exception:
                ok = 0
            name = f"{next(index):05d}_mal_{base}_{k}"
            write(out, name + ".blosc", bad)
            malformed.append((name, name + ".blosc", str(ok)))

    # Raw LZ4 blocks straight from liblz4 (no blosc framing).
    for n in [1, 5, 12, 13, 64, 255, 256, 1000, 65535, 70000, 300000]:
        for kind in ["zeros", "random", "ramp", "mixed"]:
            raw = payload(rng, kind, n)
            for mode, kw in [("default", {}), ("hc", {"mode": "high_compression", "compression": 9})]:
                blk = lz4.block.compress(raw, store_size=False, **kw)
                name = f"{next(index):05d}_lz4raw_{mode}_{kind}_{n}"
                write(out, name + ".lz4", blk)
                write(out, name + ".raw", raw)
                lz4_rows.append((name, name + ".lz4", name + ".raw"))

    filenames = [path for row in valid + lz4_rows for path in row[1:]]
    filenames.extend(row[1] for row in malformed)
    assert len(set(filenames)) == len(filenames), "duplicate oracle fixture filename"

    for fn, rows in [("valid.tsv", valid), ("lz4.tsv", lz4_rows), ("malformed.tsv", malformed)]:
        with open(os.path.join(out, fn), "w") as f:
            f.writelines("\t".join(r) + "\n" for r in rows)
    print(f"c-blosc {blosc.blosclib_version}: {len(valid)} valid frames, {len(lz4_rows)} lz4 blocks, "
          f"{len(malformed)} malformed")


if __name__ == "__main__":
    main(sys.argv[1])
