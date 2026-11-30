"""Windows setup entry point, invoked by setup.cmd."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher-only", action="store_true")
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--desktop-dir", type=Path)
    args = parser.parse_args(argv)
    if sys.platform != "win32":
        parser.error("Use setup.sh on macOS/Linux")
    python = ROOT / ".venv/Scripts/python.exe"
    if not python.is_file():
        raise ValueError("Run setup.cmd to create the Python environment")
    backend = args.backend
    if backend == "auto":
        backend = "cuda" if shutil.which("nvcc") else "cpu"
    if not args.launcher_only:
        uv = shutil.which("uv")
        if not uv or not shutil.which("git"):
            raise ValueError("Install uv and Git, then rerun setup.cmd")
        if not shutil.which("cl"):
            raise ValueError("Install Visual Studio Build Tools with Desktop development with C++, then rerun setup.cmd")
        for command in (
            [str(python), "littlebit_runtime/cli.py", "setup"],
            [uv, "pip", "install", "--python", str(python), "-r", "requirements.txt", "cmake", "ninja"],
            [str(python), "littlebit_runtime/cli.py", "build", "--backend", backend],
        ):
            subprocess.run(command, cwd=ROOT, check=True)
    (ROOT / "models").mkdir(exist_ok=True)
    from littlebit_runtime.desktop import default_desktop, install_launcher
    path = install_launcher(args.desktop_dir or default_desktop(), backend)
    print(f"Desktop launcher created: {path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"LMengine setup: {error}", file=sys.stderr)
        raise SystemExit(1)
