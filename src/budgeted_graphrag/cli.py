"""Inspect, demonstrate, or run the frozen default profile."""

from argparse import ArgumentParser
import json
from pathlib import Path

from .app import GraphAssets, answer, release_profile, result_payload, save_trace


def main(argv=None):
    root = ArgumentParser(prog="budgeted-graphrag")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("config", help="Print the frozen configuration")
    smoke = commands.add_parser("demo", help="Run a CPU-only synthetic demonstration")
    smoke.add_argument("--out", type=Path, help="Write the full run trace in a new directory")
    live = commands.add_parser("run", help="Run the locked Qwen 165 and DeepSeek pipeline")
    live.add_argument("question")
    live.add_argument("--index", type=Path, required=True)
    live.add_argument("--model", type=Path, required=True)
    live.add_argument("--adapter", type=Path, required=True)
    live.add_argument("--out", type=Path, help="Write the full run trace in a new directory")
    args = root.parse_args(argv)
    try:
        if args.command == "config":
            print(json.dumps(release_profile(), ensure_ascii=True, indent=2))
            return 0
        if args.out is not None and args.out.exists():
            root.error("--out must name a new directory")
        if args.command == "demo":
            from .demo import demo

            result = demo()
            execution = "synthetic_scripted"
        else:
            from .live import DeepSeekReader, LiveQwen

            graph = GraphAssets(args.index, verified_release=True)
            with DeepSeekReader() as reader, LiveQwen(args.model, args.adapter) as qwen:
                result = answer(args.question, graph, qwen.native, qwen.generate, reader.invoke)
            execution = "live"
        summary = result_payload(result, execution=execution)
        if args.out is not None:
            save_trace(args.out, result, summary)
        print(json.dumps(summary, ensure_ascii=True, indent=2))
        return int(summary["state"] != "completed")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        root.error(str(exc))
