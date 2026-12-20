"""Entry point for the isolated Rust extension and LMengine's existing SDKs."""

import argparse
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load_extension():
    lib = ROOT / "build/apple-rust/release/liblmengine_apple.dylib"
    loader = importlib.machinery.ExtensionFileLoader("lmengine_apple", str(lib))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description="Opt-in Apple Silicon inference server")
    parser.add_argument("--model", type=Path, help="Local GGUF file or MLX model directory")
    parser.add_argument(
        "--profile", default="basinkv", help="Combine profiles with +, e.g. repeat+prefill+basinkv"
    )
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument(
        "--kv-mib", type=int, default=0, help="Maximum estimated packed KV MiB (default 1/4 of RAM)"
    )
    parser.add_argument(
        "--expert-mib", type=int, default=0, help="Opt-in cache for routed Qwen4 MLX expert weights in MiB"
    )
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--alias")
    parser.add_argument("--print-plan", action="store_true")
    parser.add_argument("--managed", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--prefill-limit", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--self-test", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    extension = load_extension()
    if args.self_test:
        from checks import run

        run(extension)
        return
    if not args.model or not 1 <= args.port <= 65535:
        parser.error("Specify --model and a valid port")
    args.host = "127.0.0.1"
    args.model = args.model.expanduser().resolve()
    args.alias = args.alias or args.model.name
    if args.model.is_dir():
        backend = "mlx"
    elif args.model.is_file() and args.model.suffix.lower() == ".gguf":
        backend = "metal"
    else:
        parser.error("Provide a local .gguf file or a local MLX directory")
    from littlebit_runtime.runtime_core import memory_mib, optimization_name

    ram = memory_mib()
    if not ram:
        print("RAM detection unavailable. Using a conservative 4 GiB planning limit.", file=sys.stderr)
        ram = 4096
    try:
        args.profile = optimization_name(args.profile)
        plan = json.loads(
            extension.profile(backend, args.profile, args.ctx_size, ram, args.kv_mib, args.model,
                              args.managed and args.print_plan)
        )
    except (ValueError, OverflowError) as exc:
        parser.error(str(exc))
    if args.expert_mib:
        if not plan.get("sparse") or not 0 < args.expert_mib <= ram - plan["kv_estimate_mib"]:
            parser.error("Choose a positive expert budget within RAM for a Qwen4 MLX cache profile")
        plan["expert_mib"] = args.expert_mib
    if args.prefill_limit is not None:
        if backend != "mlx" or args.prefill_limit < 1:
            parser.error("A positive prefill limit requires an MLX model")
        for key in ("prefill", "prefill_max"):
            plan[key] = min(plan[key], args.prefill_limit)
    if args.managed and not args.print_plan:
        print("littlebit_apple_plan=" + json.dumps(plan), flush=True)
    else:
        print(json.dumps(plan, indent=2), flush=True)
    if args.print_plan:
        return
    if backend == "metal":
        from littlebit_runtime.cli import native_binary

        server = native_binary("metal", "llama-server")
        if not server.is_file():
            parser.error("Build the Metal worker first with bin/lmengine build --backend metal")
        os.execv(
            server,
            [
                str(server),
                "-m",
                str(args.model),
                "--alias",
                args.alias,
                "--host",
                args.host,
                "--port",
                str(args.port),
                "-c",
                str(args.ctx_size),
                *plan["flags"],
            ],
        )
    from adapter import serve

    serve(extension, args, plan)


if __name__ == "__main__":
    main()
