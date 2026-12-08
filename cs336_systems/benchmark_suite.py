"""Run model configurations in separate processes and save timings to CSV."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


CONFIGS = {
    "small": dict(d_model=768, d_ff=3072, num_layers=12, num_heads=12),
    "medium": dict(d_model=1024, d_ff=4096, num_layers=24, num_heads=16),
    # these won't fit onto my mac
    #"large": dict(d_model=1280, d_ff=5120, num_layers=36, num_heads=20),
    #"xl": dict(d_model=2560, d_ff=10240, num_layers=32, num_heads=32),
    #"10B": dict(d_model=4608, d_ff=12288, num_layers=50, num_heads=36),
}
MODES = ("forward-only", "forward-and-backward", "forward-backward-and-optimizer")
ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--input-length", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measurement-steps", type=int, default=10)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/benchmark_results.csv"),
        help="CSV name and parent directory; a unique run directory is created inside the parent",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running or writing files")
    args = parser.parse_args()

    for name in ("vocab_size", "context_length", "input_length", "batch_size"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.input_length > args.context_length:
        parser.error("--input-length must not exceed --context-length")
    if args.warmup_steps < 0 or args.measurement_steps < 2:
        parser.error("Require nonnegative warmup steps and at least two measurement steps")

    shared = {name: getattr(args, name) for name in (
        "vocab_size", "context_length", "input_length", "batch_size",
        "warmup_steps", "measurement_steps",
    )}
    jobs = []
    for size in args.configs:
        for mode in args.modes:
            settings = {**CONFIGS[size], **shared, "mode": mode}
            command = [sys.executable, "-u", "-m", "cs336_systems.benchmark"]
            for name, value in settings.items():
                command.extend([f"--{name.replace('_', '-')}", str(value)])
            jobs.append((size, settings, command))

    if args.dry_run:
        for size, settings, command in jobs:
            print(f"{size} / {settings['mode']}: {shlex.join(command)}")
        print(f"{len(jobs)} runs planned. No benchmarks executed or files written.")
        return

    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(tempfile.mkdtemp(
        prefix=f"{args.output.stem}_{timestamp}_", dir=args.output.parent,
    ))
    args.output = run_dir / args.output.name
    print(f"Run directory: {run_dir}", flush=True)
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "size", "mode", *CONFIGS["small"], *shared,
        "device", "mean_ms", "std_ms", "status", "returncode", "error", "log_file",
    ]
    # Each invocation has its own CSV; flush each row to preserve progress.
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        output.flush()
        for i, (size, settings, command) in enumerate(jobs, 1):
            log_file = log_dir / f"{size}_{settings['mode']}.log"
            row = {"size": size, **settings, "log_file": str(log_file)}
            print(f"[{i}/{len(jobs)}] {size} / {settings['mode']}", flush=True)
            # A fresh process releases model/optimizer memory between runs.
            with tempfile.TemporaryDirectory() as temporary:
                result_file = Path(temporary) / "result.json"
                with log_file.open("w", encoding="utf-8") as log:
                    result = subprocess.run(
                        [*command, "--result-json", str(result_file)],
                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    )
                row["returncode"] = result.returncode
                if result.returncode != 0:
                    row.update(status="failed", error=f"Process exited with {result.returncode}; see log")
                else:
                    try:
                        timings = json.loads(result_file.read_text(encoding="utf-8"))
                        row.update({name: timings[name] for name in ("device", "mean_ms", "std_ms")})
                        row["status"] = "ok"
                    except (OSError, ValueError, KeyError) as error:
                        row.update(status="failed", error=str(error))
            writer.writerow(row)
            output.flush()
            if row["status"] == "ok":
                print(f"  {row['mean_ms']:.3f} ± {row['std_ms']:.3f} ms/step", flush=True)
            else:
                print(f"  Failed: {row['error']} ({log_file})", flush=True)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
