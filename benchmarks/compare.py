# /// script
# dependencies = ["blosc==1.11.3", "lz4==4.4.4"]
# ///
"""uv run --python 3.12 benchmarks/compare.py /path/to/deltiff [rust-target ...]"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import blosc

root = Path(__file__).resolve().parents[1]
other = Path(sys.argv[1]).resolve(strict=True)
targets = sys.argv[2:] or [subprocess.check_output(["rustc", "-vV"], text=True).split("host: ")[1].splitlines()[0]]


def candidate(path):
    with (path / "Cargo.toml").open("a") as f:
        print('\n[dependencies.deltiff]\noptional=true\ndefault-features=false\npath=', json.dumps(str(other)), file=f)
    manifest = path / "Cargo.toml"
    manifest.write_text(manifest.read_text().replace('simd = []', 'simd = ["dep:deltiff"]')
                        .replace('std = []', 'std = ["deltiff?/std"]'))
    source = path / "src/shuffle.rs"
    text = source.read_text()
    for width, args, length in [(2, "[p0,p1]", "p0"), (4, "[p0,p1,p2,p3]", "p0"),
                                (8, "planes", "planes[0]"), (16, "planes", "planes[0]")]:
        pos = text.index("{", text.index(f"fn unshuffle_planes_{width}(")) + 1
        text = text[:pos] + f"""
    #[cfg(feature="simd")]
    if !{length}.is_empty() {{
        deltiff::shuffle::unshuffle_planes({args}, &mut dst[..{length}.len()*{width}]).unwrap();
        return;
    }}
""" + text[pos:]
    pos = text.index("{", text.index("fn unshuffle_slice(")) + 1
    source.write_text(text[:pos] + """
    #[cfg(feature="simd")]
    if src.len() >= elem_size {
        let n = src.len()/elem_size*elem_size;
        deltiff::shuffle::unshuffle_bytes(&src[..n], &mut dst[..n], elem_size).unwrap();
        dst[n..].copy_from_slice(&src[n..]);
        return;
    }
""" + text[pos:])


with tempfile.TemporaryDirectory() as tmp:
    base = Path(tmp)
    frames = base / "oracle"
    frames.mkdir()
    subprocess.run([sys.executable, root / "tests/oracle/generate.py", frames], check=True)
    os.environ["BLOSC_ORACLE_DIR"] = str(frames)
    for n in (4096, 65536, 1048576):
        for w in (2, 4, 8, 16):
            raw = b"".join((i % 997).to_bytes(w, "little") for i in range(n // w))
            frame = blosc.compress(raw, typesize=w, shuffle=blosc.SHUFFLE, cname="lz4")
            assert frame[2] & 3 == 1
            (base / f"{n}-{w}").write_bytes(frame)
    for name in ("stock", "shared"):
        path = base / name
        shutil.copytree(root, path, ignore=shutil.ignore_patterns(".git", "target", "fuzz"))
        if name == "shared":
            candidate(path)
        (path / "examples").mkdir(exist_ok=True)
        shutil.copy(path / "benchmarks/time.rs", path / "examples/time.rs")
        os.chdir(path)
        os.environ["CARGO_TARGET_DIR"] = str(path / "target")

        def cargo(*args, **env):
            subprocess.run(["cargo", *args], env={**os.environ, **env}, check=True)

        cargo("test", "--features", "simd", "--lib", "--test", "oracle")
        cargo("tree", "--edges", "normal")
        for flags in ("", "-C target-feature=+simd128"):
            cargo("check", "--no-default-features", "--features", "simd",
                  "--target", "wasm32-unknown-unknown", RUSTFLAGS=flags)
        for target in targets:
            print(name, target, flush=True)
            cargo("run", "--release", "--features", "simd", "--example", "time", "--target", target)
