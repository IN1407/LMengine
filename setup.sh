#!/bin/sh
# Copyright 2026 IN1407 and LMengine contributors. Apache-2.0.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
backend=auto
launcher_only=0
install_mlx=1
desktop_dir=
usage() {
    cat <<'HELP'
Usage: ./setup.sh [--launcher-only] [--backend auto|cpu|metal|cuda]
                  [--no-mlx] [--desktop-dir PATH]

Installs dependencies, fetches pinned source, builds a native backend, and
creates a Desktop launcher. No model weights are downloaded.
Use --launcher-only for an already installed checkout.
Git, uv, and a C/C++ toolchain must already be installed for a full setup.
HELP
}
while [ "$#" -gt 0 ]; do
    case "$1" in
        --launcher-only) launcher_only=1; shift ;;
        --no-mlx) install_mlx=0; shift ;;
        --backend|--desktop-dir)
            [ "$#" -ge 2 ] || { usage >&2; exit 2; }
            case "$1" in --backend) backend=$2 ;; --desktop-dir) desktop_dir=$2 ;; esac
            shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
case "$backend" in auto|cpu|metal|cuda) ;; *) printf 'Invalid backend: %s\n' "$backend" >&2; exit 2 ;; esac
cd "$root"
# Finder starts commands with a minimal PATH. Include normal user/tool locations.
PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export PATH
if [ "$launcher_only" -eq 0 ]; then
    command -v git >/dev/null 2>&1 || { printf 'Install Git before running setup.\n' >&2; exit 1; }
    command -v uv >/dev/null 2>&1 || { printf 'Install uv from https://docs.astral.sh/uv/getting-started/installation/ and rerun setup.\n' >&2; exit 1; }
    if [ ! -x .venv/bin/python ]; then uv venv --python 3.13 .venv; fi
    .venv/bin/python littlebit_runtime/cli.py setup
    uv pip install --python .venv/bin/python -r requirements.txt cmake ninja
    if [ "$backend" = auto ]; then
        if [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ]; then backend=metal
        elif command -v nvcc >/dev/null 2>&1; then backend=cuda
        else backend=cpu; fi
    fi
    if [ "$install_mlx" -eq 1 ] && [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ]; then
        uv pip install --python .venv/bin/python -r requirements-mlx.txt
    fi
    .venv/bin/python littlebit_runtime/cli.py build --backend "$backend"
fi
[ -x .venv/bin/python ] || { printf 'Run ./setup.sh first to create the Python environment.\n' >&2; exit 1; }
mkdir -p models
if [ -z "$desktop_dir" ]; then
    if command -v xdg-user-dir >/dev/null 2>&1 && [ "$(uname -s)" != Darwin ]; then desktop_dir=$(xdg-user-dir DESKTOP); fi
    desktop_dir=${desktop_dir:-"$HOME/Desktop"}
fi
if [ "$backend" = auto ]; then
    .venv/bin/python -m littlebit_runtime.desktop --install-launcher "$desktop_dir"
else
    .venv/bin/python -m littlebit_runtime.desktop --install-launcher "$desktop_dir" --backend "$backend"
fi
