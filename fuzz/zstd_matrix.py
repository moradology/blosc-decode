# /// script
# dependencies = ["zstandard==0.26.0"]
# ///
"""Generate valid C libzstd frames and replay them through zstd_diff.

Run with uv run --python 3.12 fuzz/zstd_matrix.py from the repository.
"""

import itertools
import os
import random
import struct
import subprocess
import tempfile
from pathlib import Path

import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]


def cases():
    rng = random.Random(25)
    sizes = [0, 1, 31, 255, 256, 4097, 65536, 131071, 131072, 131073, 262144]
    for strategy, checksum, content_size, size in itertools.product(
        range(1, 10), (0, 1), (0, 1), sizes
    ):
        # Include both single and multi-block frames, with and without long
        # distance matching. Keep the window within the replay harness limit.
        for kind in range(4):
            if kind == 0:
                data = bytes(size)
            elif kind == 1:
                data = rng.randbytes(size)
            elif kind == 2:
                data = (rng.randbytes(257) * (size // 257 + 1))[:size]
            else:
                data = bytes(rng.choices(range(17), k=size))
            params = zstd.ZstdCompressionParameters.from_level(
                5,
                strategy=strategy,
                window_log=20,
                write_checksum=checksum,
                write_content_size=content_size,
                enable_ldm=int(kind == 2),
            )
            yield data, zstd.ZstdCompressor(compression_params=params).compress(data)

    # Vary the compression level and the repeat distance independently of
    # the fixed boundary cases. Seeded for reproducible release checks.
    for _ in range(8192):
        size = rng.randrange(1, 16385)
        pattern = rng.randbytes(rng.randint(1, size))
        data = (pattern * (size // len(pattern) + 1))[:size]
        encoder = zstd.ZstdCompressor(
            level=rng.choice([-5, 1, 3, 9, 15]),
            write_content_size=rng.choice([True, False]),
            write_checksum=rng.choice([True, False]),
        )
        yield data, encoder.compress(data)


def main():
    print("libzstd", zstd.ZSTD_VERSION, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        corpus = base / "corpus"
        corpus.mkdir()
        with (base / "frames").open("wb") as out:
            for i, (raw, frame) in enumerate(cases()):
                out.write(struct.pack("<II", len(raw), len(frame)))
                out.write(raw)
                out.write(frame)
                (corpus / str(i)).write_bytes(
                    struct.pack("<IBB", len(raw), 10, i % 3) + frame
                )
        for flags in ([], ["--features", "simd"]):
            subprocess.run(
                [
                    "cargo",
                    "test",
                    "--release",
                    "--test",
                    "zstd_matrix",
                    *flags,
                    "--",
                    "--ignored",
                    "--nocapture",
                ],
                cwd=ROOT,
                check=True,
                env=dict(os.environ, ZSTD_MATRIX=str(base / "frames")),
            )
        subprocess.run(
            [
                "cargo",
                "+nightly",
                "fuzz",
                "run",
                "zstd_diff",
                str(corpus),
                "--",
                "-runs=0",
                "-max_len=270000",
            ],
            cwd=ROOT / "fuzz",
            check=True,
        )


if __name__ == "__main__":
    main()
