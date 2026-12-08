import argparse
import json
from pathlib import Path
import statistics
import timeit
from contextlib import contextmanager, nullcontext
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.nn_utils import *
import torch
from torch.cpu import is_available

class Arguments(argparse.Namespace):
    vocab_size: int
    context_length: int
    batch_size: int
    d_model:int
    d_ff: int
    num_layers: int
    num_heads: int
    input_length:int
    warmup_steps:int
    measurement_steps:int
    mode: str
    result_json: Path | None
    mixed_precision: bool
    profile_time: bool
    profile_memory: bool

def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    # CPU needs no explicit synchronization.

@contextmanager
def timer(stats: list, device: torch.device):
    synchronize(device)
    start = timeit.default_timer()
    try:
        yield
    finally:
        synchronize(device)
        elapsed = timeit.default_timer() - start
        stats.append(elapsed)

def run(steps: int, data: torch.Tensor, target: torch.Tensor, model: torch.nn.Module, optimizer: torch.optim.Optimizer, mode: str, mixed_precision: bool) -> tuple:
    stats = []
    for i in range(steps):
        optimizer.zero_grad()

        with timer(stats, data.device):
            with torch.autocast(device_type=data.device.type, dtype=torch.bfloat16, enabled=mixed_precision):
                output = model(data)
                if mode == 'forward-only':
                    continue
                
                loss = cross_entropy(output, target)
            loss.backward()
            if mode == 'forward-and-backward':
                continue

            optimizer.step()
    
    avg = statistics.mean(stats)
    std = statistics.stdev(stats) if len(stats) > 1 else float("nan")
    return (avg, std)


def main():
    parser = argparse.ArgumentParser(description="Benchmark forward/backward/optimizer step in wall clock time")

    parser.add_argument("--vocab-size", type=int, default=10000)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--d-model", type=int, default=768)
    parser.add_argument("--d-ff", type=int, default=3072)
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--num-heads", type=int, default=12)
    parser.add_argument("--input-length", type=int, default=128)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measurement-steps", type=int, default=10)
    parser.add_argument("--result-json", type=Path, help="Optional machine-readable timing result")
    parser.add_argument(
        "--mode",
        type=str,
        choices=("forward-only", "forward-and-backward", "forward-backward-and-optimizer"),
        default="forward-only",
    )
    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Enable BF16 autocast",
    )
    parser.add_argument(
        "--profile-time",
        action="store_true",
        help="profile time",
    )
    parser.add_argument(
        "--profile-memory",
        action="store_true",
        help="profile memory",
    )
    
    args = Arguments()
    parser.parse_args(namespace=args)

    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be nonnegative")
    if args.measurement_steps < 2:
        parser.error("--measurement-steps must be at least 2 to compute sample standard deviation")

    print("Running benchmark")

    model = BasicsTransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        d_ff=args.d_ff
    )
    data = torch.randint(low = 0, high = args.vocab_size, size = (args.batch_size, args.input_length))
    target = torch.randint(low = 0, high = args.vocab_size, size = (args.batch_size, args.input_length))

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")    
    model = model.to(device)
    data = data.to(device)
    target = target.to(device)
    optimizer = AdamW(params=model.parameters())

    # print all args
    print("Benchmark configuration:")
    for name, value in vars(args).items():
        print(f"  {name}: {value}")

    # warmup
    if args.warmup_steps:
        _ = run(args.warmup_steps, data, target, model, optimizer, args.mode, args.mixed_precision)
    
    # measure
    # NVTX is used on CUDA; other devices run normally.
    capture = (
        torch.cuda.nvtx.range("measurement")
        if device.type == "cuda" and args.profile_time
        else nullcontext()
    )
    with capture:
        # Start recording memory history.
        if device.type == "cuda" and args.profile_memory:
            torch.cuda.memory._record_memory_history(max_entries=1000000)

        avg, std = run(
            args.measurement_steps,
            data,
            target,
            model,
            optimizer,
            args.mode,
            args.mixed_precision
        )
        synchronize(device)
        
        if device.type == "cuda" and args.profile_memory:
            # Save a pickle file to be loaded by PyTorch's online tool.
            torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")
            # Stop recording history.
            torch.cuda.memory._record_memory_history(enabled=None)
    # print result 
    print(f"Timing over {args.measurement_steps} measured steps (warmup excluded):")
    print(f"  Mean: {avg * 1000:.3f} ms/step")
    print(f"  Sample standard deviation: {std * 1000:.3f} ms/step")
    if args.result_json is not None:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(json.dumps({
            "device": str(device),
            "mean_ms": avg * 1000,
            "std_ms": std * 1000,
        }, indent=2), encoding="utf-8")

if __name__ == '__main__':
    main()
