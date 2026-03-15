"""
Iterates over all config candidates from write_submissions.py, benchmarks each
one against the 3 benchmark shapes, and writes results to a JSON file.

Mirror of eval.py: lives in helion/ and chdirs into the problem directory so
that write_submissions.py (which lives alongside submission.py) can import
reference.py, utils.py, etc.

Usage:
    python write_evals.py <problem_dir> [--output results.json] [--max-configs N]

Example:
    python write_evals.py causal_conv1d_py
    python write_evals.py causal_conv1d_py -o results.json --max-configs 50
"""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import torch
import helion
import helion.language as hl


# --- Kernel definition at module level (no closures) ---

def _make_kernel(config: helion.Config):
    """Same kernel definition as submission.py."""
    @helion.kernel(static_shapes=True, config=config)
    def kernel(
        x_pad: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        B = x_pad.size(0)
        D = x_pad.size(1)
        L = x_pad.size(2)
        W = hl.specialize(w.size(1))
        N = L - W + 1

        y = torch.empty(B, D, N, dtype=x_pad.dtype, device=x_pad.device)

        for rb, rd, rs in hl.tile([B, D, N], block_size=[1, None, None]):
            bi = rb.begin
            acc = hl.zeros([rd, rs], dtype=torch.float32)
            for j in range(W):
                c = w[rd, j].to(torch.float32)
                x = hl.load(x_pad, [bi, rd, rs.index + j]).to(torch.float32)
                acc = acc + x * c[:, None]
            acc = acc + b[rd].to(torch.float32)[:, None]
            y[rb, rd, rs] = acc[None, :, :].to(y.dtype)

        return y

    return kernel


def _run_kernel(kernel, x, weight, bias):
    """Pad input and run kernel, same as custom_kernel in submission.py."""
    B, D, S = x.shape
    W = weight.shape[1]
    pad_zeros = torch.zeros(B, D, W - 1, dtype=x.dtype, device=x.device)
    padded = torch.cat([pad_zeros, x], dim=2)
    return kernel(padded, weight, bias)


def main():
    parser = argparse.ArgumentParser(description="Sweep helion configs and benchmark")
    parser.add_argument("problem_dir", help="Path to problem directory (e.g. causal_conv1d_py)")
    parser.add_argument("--output", "-o", default="sweep_results.json", help="Output JSON path")
    parser.add_argument("--max-configs", type=int, default=None, help="Cap on number of config combos to try")
    args = parser.parse_args()

    # Resolve and chdir into the problem directory (same pattern as eval.py)
    problem_dir = Path(args.problem_dir).resolve()
    if not problem_dir.exists():
        print(f"Error: {problem_dir} does not exist", file=sys.stderr)
        return 1

    os.chdir(problem_dir)
    sys.path.insert(0, str(problem_dir))

    # Now we can import from the problem directory
    from reference import generate_input, ref_kernel
    from utils import set_seed, verbose_allclose
    from write_submissions import generate_configs, config_to_dict, total_configs

    # Read benchmark seeds from task.yml
    import yaml
    task = yaml.safe_load((problem_dir / "task.yml").read_text())
    benchmark_seeds = {}
    for bench in task.get("benchmarks", []):
        shape = (bench["B"], bench["D"], bench["S"], bench["W"])
        benchmark_seeds[shape] = bench["seed"]

    def check_correctness(kernel, shape):
        """Return (ok, message) checking kernel output against reference."""
        B, D, S, W = shape
        seed = benchmark_seeds[shape]
        data = generate_input(B, D, S, W, seed)
        x, weight, bias = data

        try:
            output = _run_kernel(kernel, x, weight, bias)
            torch.cuda.synchronize()
        except Exception as e:
            return False, f"kernel launch failed: {e}"

        expected = ref_kernel(data)
        reasons = verbose_allclose(output, expected, rtol=1e-2, atol=1e-2)
        if reasons:
            return False, " ".join(reasons)
        return True, ""

    def benchmark_kernel(kernel, shape, n_warmup=5, n_rep=20):
        """Return median latency in ms using CUDA events with L2 flush."""
        B, D, S, W = shape
        seed = benchmark_seeds[shape]
        data = generate_input(B, D, S, W, seed)
        x, weight, bias = data

        cache = torch.empty(32 * 1024 * 1024, dtype=torch.int64, device="cuda")

        # warmup
        for _ in range(n_warmup):
            cache.zero_()
            _run_kernel(kernel, x, weight, bias)
        torch.cuda.synchronize()

        # timed runs
        times_ms = []
        for _ in range(n_rep):
            cache.zero_()
            torch.cuda.synchronize()

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _run_kernel(kernel, x, weight, bias)
            end.record()
            torch.cuda.synchronize()
            times_ms.append(start.elapsed_time(end))

        times_ms.sort()
        median = times_ms[len(times_ms) // 2]
        mean = sum(times_ms) / len(times_ms)
        best = times_ms[0]
        worst = times_ms[-1]
        return {"median_ms": median, "mean_ms": mean, "best_ms": best, "worst_ms": worst}

    # --- Main sweep ---
    set_seed(42)
    total = total_configs()
    cap = args.max_configs or total
    print(f"Total search space: {total} | running up to {cap}")

    results = []
    seen_configs = 0
    prev_params = None

    for shape, params, cfg in generate_configs():
        # Track unique config combos (each combo runs across all 3 shapes)
        if params != prev_params:
            seen_configs += 1
            prev_params = params
            if seen_configs > (cap // 3 if cap < total else cap):
                break

        shape_str = f"B={shape[0]},D={shape[1]},S={shape[2]},W={shape[3]}"
        config_dict = config_to_dict(params)
        entry = {
            "shape": {"B": shape[0], "D": shape[1], "S": shape[2], "W": shape[3]},
            "config": config_dict,
        }

        print(f"[{len(results)+1}] {shape_str} | {config_dict}")

        # Try to compile the kernel
        try:
            kernel = _make_kernel(cfg)
        except Exception as e:
            entry["status"] = "compile_error"
            entry["error"] = str(e)
            results.append(entry)
            print(f"  -> COMPILE ERROR: {e}")
            continue

        # Correctness check
        try:
            ok, msg = check_correctness(kernel, shape)
        except Exception as e:
            entry["status"] = "correctness_error"
            entry["error"] = traceback.format_exc()
            results.append(entry)
            print(f"  -> CORRECTNESS ERROR: {e}")
            continue

        if not ok:
            entry["status"] = "incorrect"
            entry["error"] = msg
            results.append(entry)
            print(f"  -> INCORRECT: {msg[:80]}")
            continue

        # Benchmark
        try:
            timing = benchmark_kernel(kernel, shape)
            entry["status"] = "ok"
            entry["timing"] = timing
            print(f"  -> {timing['median_ms']:.4f} ms (median)")
        except Exception as e:
            entry["status"] = "benchmark_error"
            entry["error"] = str(e)
            print(f"  -> BENCHMARK ERROR: {e}")

        results.append(entry)

    # Write results
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = problem_dir / output_path

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nWrote {len(results)} results to {output_path}")

    # Print summary of best configs per shape
    print("\n=== Best configs per shape (by median latency) ===")
    for shape in sorted(benchmark_seeds.keys()):
        shape_results = [
            r for r in results
            if r["status"] == "ok"
            and r["shape"] == {"B": shape[0], "D": shape[1], "S": shape[2], "W": shape[3]}
        ]
        if shape_results:
            best = min(shape_results, key=lambda r: r["timing"]["median_ms"])
            print(f"\n  {shape}:")
            print(f"    {best['timing']['median_ms']:.4f} ms")
            print(f"    config: {best['config']}")
        else:
            print(f"\n  {shape}: no passing configs")


if __name__ == "__main__":
    sys.exit(main())
