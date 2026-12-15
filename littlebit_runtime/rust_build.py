"""Build an optional local Rust extension and the selected native inference worker."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def build_env():
    env = dict(os.environ, PYO3_PYTHON=sys.executable, CARGO_TARGET_DIR=str(ROOT / "target"))
    local = ROOT / "build/rust-tools"
    if (local / "cargo/bin/cargo").is_file():
        env.update(
            CARGO_HOME=str(local / "cargo"),
            RUSTUP_HOME=str(local / "rustup"),
            PATH=str(local / "cargo/bin") + os.pathsep + env["PATH"],
        )
    return env


def _install(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dest)


def build(backend, *, core_only=False):
    from .cli import native_binary

    env = build_env()
    cargo = shutil.which("cargo", path=env["PATH"])
    if not cargo:
        raise ValueError("Install Rust with Cargo to build the optional native runtime.")
    cmd = [cargo, "build", "--locked", "--release"]
    subprocess.run(cmd + ["--lib", "--features", "python"], cwd=ROOT, check=True, env=env)
    src = {"win32": "lmengine_core.dll", "darwin": "liblmengine_core.dylib"}.get(
        sys.platform, "liblmengine_core.so"
    )
    extension = "lmengine_core.pyd" if sys.platform == "win32" else "lmengine_core.so"
    _install(ROOT / "target/release" / src, ROOT / "build/rust" / extension)
    if not core_only:
        dest = native_binary(backend, "lmengine-gguf")
        if not native_binary(backend, "llama-server").is_file():
            raise ValueError(f"Build the {backend} backend first or use --core-only")
        env["LMENGINE_NATIVE_DIR"] = str(dest.parent)
        subprocess.run(cmd + ["--bin", "lmengine-gguf", "--features", "gguf"], cwd=ROOT, check=True, env=env)
        _install(ROOT / "target/release" / dest.name, dest)


def main(argv):
    from .cli import native_default

    parser = argparse.ArgumentParser(prog="LMengine build-rust", description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "metal", "cuda"), default=native_default())
    parser.add_argument("--core-only", action="store_true")
    args = parser.parse_args(argv)
    build(args.backend, core_only=args.core_only)
