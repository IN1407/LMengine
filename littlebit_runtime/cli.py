"""Build and launch the LMengine inference runtimes."""
import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCES = {
    "LittleBit": ("https://github.com/SamsungLabs/LittleBit.git", "42d658b0c79f76450b34b6a3547462c7cdc3e1a0"),
    "llama.cpp": ("https://github.com/ggml-org/llama.cpp.git", "184862801a8747ca9fc0a84501419581aa9d37aa"),
}
ALIASES = {"run": "cli", "completion": "completion", "serve": "server",
           "bench": "bench", "tokenize": "tokenize", "perplexity": "perplexity"}


def setup():
    for dirname, (url, rev) in SOURCES.items():
        path = ROOT / dirname
        if not path.exists():
            # A clone into a temporary sibling never leaves a partial checkout at path.
            import tempfile
            with tempfile.TemporaryDirectory(dir=ROOT) as work:
                clone = Path(work) / "repo"
                subprocess.run(["git", "init", "-q", str(clone)], check=True)
                for args in (["remote", "add", "origin", url], ["fetch", "-q", "--depth=1", "origin", rev],
                             ["checkout", "-q", "--detach", "FETCH_HEAD"]):
                    subprocess.run(["git", "-C", str(clone), *args], check=True)
                clone.rename(path)
        head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        if head != rev:
            raise ValueError(f"{path} is checked out at {head}. This runtime requires {rev}.")

    git = ["git", "-C", str(ROOT / "llama.cpp"), "apply"]
    for filename in ("llama-littlebit.patch", "server-memory.patch", "latent.patch", "server-raw.patch"):
        patch = str(ROOT / "patches" / filename)
        if subprocess.run([*git, "--reverse", "--check", patch], capture_output=True).returncode != 0:
            subprocess.run([*git, "--check", patch], check=True)
            subprocess.run([*git, patch], check=True)


def reference_setup():
    """Fetch the exact author source snapshots used by reference adapters."""
    import json
    import tempfile
    sources = json.loads((ROOT / "docs/reference-sources.json").read_text())
    directory = ROOT / "research"
    directory.mkdir(exist_ok=True)
    for name, source in sources.items():
        path = directory / name
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=directory) as temporary:
                clone = Path(temporary) / "repo"
                subprocess.run(["git", "init", "-q", str(clone)], check=True)
                git = ["git", "-C", str(clone)]
                for args in (["remote", "add", "origin", source["url"]],
                             ["fetch", "-q", "--depth=1", "origin", source["commit"]],
                             ["checkout", "-q", "--detach", "FETCH_HEAD"]):
                    subprocess.run([*git, *args], check=True)
                clone.rename(path)
        current = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        if current != source["commit"]:
            raise ValueError(f"{path} has revision {current}; expected {source['commit']}")
        print(f"{name}: {current}", flush=True)
    # Only code/configuration for the latent reference; never full weights here.
    from huggingface_hub import snapshot_download
    latent = json.loads((ROOT / "docs/latent-sources.json").read_text())["ouro"]
    snapshot_download(latent["repository"], revision=latent["revision"],
                      allow_patterns=["*.py", "config.json", "README.md"],
                      local_dir=directory / "Ouro-1.4B")


def native_default():
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "metal"
    if native_binary("cuda", "llama-cli").is_file() or shutil.which("nvcc"):
        return "cuda"
    return "cpu"


def native_binary(backend, name, root=None):
    root = ROOT if root is None else Path(root)
    filename = name + (".exe" if platform.system() == "Windows" else "")
    directory = root / "build" / backend
    candidates = [directory / "bin" / filename, directory / "bin/Release" / filename,
                  directory / "Release/bin" / filename]
    return next((path for path in candidates if path.is_file()), candidates[0])


def build(argv):
    parser = argparse.ArgumentParser(prog="LMengine build")
    parser.add_argument("--backend", choices=("cpu", "cuda", "metal"), default=native_default())
    parser.add_argument("-j", "--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("cmake_options", nargs=argparse.REMAINDER, help="extra CMake options following --")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    setup()
    env = os.environ.copy()
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    cmake = shutil.which("cmake", path=env["PATH"])
    if not cmake:
        raise ValueError("CMake is required. Install CMake or run python -m pip install cmake ninja.")
    dest = ROOT / "build" / args.backend
    generator = ["-G", "Ninja"] if not (dest / "CMakeCache.txt").exists() and shutil.which("ninja", path=env["PATH"]) else []
    extra = args.cmake_options
    if extra[:1] == ["--"]:
        extra = extra[1:]
    subprocess.run([cmake, "-S", str(ROOT / "llama.cpp"), "-B", str(dest), *generator,
                    "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_BUILD_TESTS=OFF",
                    "-DGGML_CUDA=" + ("ON" if args.backend == "cuda" else "OFF"),
                    "-DGGML_METAL=" + ("ON" if args.backend == "metal" else "OFF"), *extra],
                   check=True, env=env)
    subprocess.run([cmake, "--build", str(dest), "--config", "Release", "--parallel", str(args.jobs)], check=True, env=env)
    if os.getenv("LMENGINE_DISABLE_RUST") != "1":
        from littlebit_runtime import rust_build
        if shutil.which("cargo", path=rust_build.build_env()["PATH"]):
            try:
                rust_build.build(args.backend)
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                print(f"Native build succeeded. Optional Rust build failed ({exc}). "
                      f"Retry with bin/lmengine build-rust --backend {args.backend}.", file=sys.stderr)
        else:
            print("Install Rust and run bin/lmengine build-rust for experimental GGUF inference.", file=sys.stderr)


def native(command, argv):
    parser = argparse.ArgumentParser(prog="LMengine " + command, add_help=False, allow_abbrev=False)
    parser.add_argument("--backend", choices=("cpu", "cuda", "metal"), default=native_default())
    args, rest = parser.parse_known_args(argv)
    if command == "tool":
        if not rest or rest[0].startswith("-"):
            raise ValueError("Usage: LMengine tool [--backend cpu|cuda|metal] NAME [llama.cpp arguments]")
        name = rest.pop(0)
        if not name or not all(c.isalnum() or c == "-" for c in name):
            raise ValueError("Expected a llama.cpp tool name, e.g. gguf-split")
        tool = name if name == "llama" or name.startswith("llama-") else "llama-" + name
    elif command == "latent":
        tool = "llama-latent"
        if not any(flag in rest for flag in ("--gpu-layers", "-ngl")):
            rest.extend(["--gpu-layers", "0" if args.backend == "cpu" else "99"])
    else:
        tool = "llama-" + ALIASES[command]
    binary = native_binary(args.backend, tool)
    if not binary.is_file():
        raise ValueError(f"{binary} is missing. Run bin/lmengine build --backend {args.backend}.")
    os.execv(binary, [str(binary), *rest])


def main(argv):
    commands = ["setup", "build", "build-rust", "convert", "web", "latent", *ALIASES, "tool", "mlx-generate", "mlx-server",
                "reference-setup", "reference-run", "reference-server", "mlx-latent", "architectures",
                "ssd-setup", "ssd-serve"]
    parser = argparse.ArgumentParser(prog="LMengine", description=__doc__, epilog=(
        "Use COMMAND --help for arguments. run, completion, serve, bench, tokenize and perplexity "
        "forward llama.cpp flags. tool NAME invokes another built llama.cpp utility."))
    parser.add_argument("command", choices=commands)
    if not argv:
        parser.print_help()
        return 0
    command = parser.parse_args(argv[:1]).command
    args = argv[1:]
    if command == "setup":
        argparse.ArgumentParser(prog="LMengine setup", description="Fetch pinned repositories and apply the native runtime patch.").parse_args(args)
        setup()
    elif command == "build":
        build(args)
    elif command == "build-rust":
        from littlebit_runtime.rust_build import main as rust_main
        rust_main(args)
    elif command == "web":
        from littlebit_runtime.web import main as web_main
        web_main(args)
    elif command == "convert":
        from littlebit_runtime.convert import main as convert_main
        convert_main(args)
    elif command == "reference-setup":
        argparse.ArgumentParser(prog="LMengine reference-setup").parse_args(args)
        reference_setup()
    elif command == "architectures":
        from littlebit_runtime.architectures import main as architectures_main
        architectures_main(args)
    elif command == "ssd-setup":
        from littlebit_runtime.ssd import setup_main
        setup_main(args)
    elif command == "ssd-serve":
        from littlebit_runtime.ssd import main as ssd_main
        return ssd_main(args)
    elif command.startswith("reference-"):
        from littlebit_runtime.reference import main as reference_main
        reference_main(args, serve=command == "reference-server")
    elif command == "mlx-latent":
        from littlebit_runtime.mlx_latent import main as latent_main
        latent_main(args)
    elif command.startswith("mlx-"):
        from littlebit_runtime import mlx_backend
        (mlx_backend.generate_main if command == "mlx-generate" else mlx_backend.server_main)(args)
    else:
        native(command, args)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, ImportError, NotImplementedError, subprocess.CalledProcessError) as error:
        sys.exit(f"LMengine: {error}")
