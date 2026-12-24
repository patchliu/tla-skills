"""Validate and time the included kernels on the current Ascend 950 device."""

import argparse
import importlib
import json
import math
import random
import statistics
import sys
import time
from functools import partial
from pathlib import Path

from measure import compare, time_block
from probe import report

EXAMPLES = Path(__file__).resolve().parents[1] / "assets"
DEFAULTS = {
    "softmax": [(127, 256), (2048, 1024)],
    "topk": [(127, 256, 8), (2048, 1024, 8)],
    "gemm": [(256, 1024, 1024), (1024, 1024, 1024)],
    "projection": [(256, 1024, 128), (1024, 1024, 128)],
}
TILES = [(64, 64, 64), (64, 128, 128), (128, 128, 64)]


def validate(op, shape):
    if len(shape) != (2 if op == "softmax" else 3) or min(shape) < 1:
        raise ValueError("expected positive rows,N for softmax or M,N,K for the other examples")
    m, n, k = (*shape, 1) if op == "softmax" else shape
    if max(m * n, m * k, n * k) >= 2**31:
        raise ValueError("example pointer offsets must fit in signed int32")
    if op in ("softmax", "topk"):
        if n < 64 or n > (1024 if op == "softmax" else 4096) or n & (n - 1):
            raise ValueError("N must be a power of two from 64 through 1024 (softmax) or 4096 (topk)")
        if op == "topk" and k not in (8, 16, 32, 64):
            raise ValueError("values-only TopK supports K in 8, 16, 32, 64")
    elif n % 64 or k % 64 or (op == "projection" and (k != 128 or m % 64)):
        raise ValueError("N and K must be multiples of 64. Projection also requires K=128 and M divisible by 64")


def make_data(torch, op, shape, seed):
    rng = torch.Generator().manual_seed(seed)
    m, n = shape[:2]
    if op in ("softmax", "topk"):
        x = torch.randn(m, n, generator=rng)
        if m > 3:
            x[0].zero_()
        if m > 1:
            x[1, ::2] = 80.0
            x[1, 1::2] = -80.0
        if op == "topk":
            if m > 2:
                x[2].fill_(-float("inf"))
            return (x,), x.topk(shape[2]).values, (0, 0)
        if m > 2:
            x[2].zero_()
            x[2, n // 2] = 16.0
        return (x,), x.double().softmax(-1).float(), (3e-4, 2e-6)
    k = shape[2]
    a = torch.randn(m, k, generator=rng).bfloat16()
    b = torch.randn(n, k, generator=rng).bfloat16()
    ref = a.float() @ b.float().T
    if op == "projection":
        return (a, b), torch.nn.functional.silu(ref), (1e-3, 3e-4)
    return (a, b), ref.bfloat16(), (0.008, 0.002)


def softmax_errors(actual, reference, rtol):
    row_error = (actual.double().sum(-1) - 1).abs().max().item()
    if not row_error <= rtol:
        raise AssertionError(f"softmax row sum error {row_error} exceeds {rtol}")
    return {"max_abs_error": (actual - reference).abs().max().item(), "max_row_sum_error": row_error}


def bind_device(kernel, blocks, *args, **options):
    return partial(kernel[(blocks,)], *args, **options)


def bind_tail(kernel, inputs, y, start, cube, side, bind):
    """Pad only the last 1..63 rows. The scratch buffers are private to this serial benchmark."""
    a, w = inputs
    src, dst = a[start:], y[start:]
    rows, k = src.shape
    n = w.shape[0]
    padded = (rows + 15) // 16 * 16
    tasks = (padded // 16) * (n // 64)
    x = a.new_zeros((padded, k))
    out = y.new_empty((padded, n))
    extra = (False,) if side == "triton" else ()
    tail = bind(kernel, min(cube, tasks), x, w, out, tasks, n, k, 16, 64, 64, *extra)

    def run():
        x[:rows].copy_(src)
        tail()
        dst.copy_(out[:rows])

    return run


def chain(body, tail):
    if tail is None:
        return body

    def run():
        body()
        tail()

    return run


def launches(op, shape, inputs, y, device, side, bind=bind_device):
    """Generate legal configurations, including a real multi-tile Triton baseline."""
    cube, vector = device["cube"], device["vector"]
    m, n = shape[:2]
    module = importlib.import_module(op)
    if op in ("topk", "softmax"):
        kernel = module.baseline if side == "triton" else getattr(module, op)
        options = {"multibuffer": False} if op == "topk" and side == "tla" else {}
        for blocks in sorted({min(m, vector), min(m, 2 * vector)}):
            if side == "triton":
                yield f"grid={blocks}", bind(kernel, blocks, *inputs, y, *shape)
                continue
            for fused in (False, True):
                yield (
                    f"grid={blocks},fused={fused}",
                    bind(kernel, blocks, *inputs, y, *shape, fused, **options),
                )
        return
    k = shape[2]
    if op == "projection" and side == "tla":
        if vector != 2 * cube:
            raise ValueError("ROW_SPLIT example needs two vector sub-blocks per cube")
        tasks = (m // 64) * (n // 64)
        yield (
            "row_split",
            bind(
                module.projection,
                min(cube, tasks),
                *inputs,
                y,
                tasks,
                n,
                enable_auto_bind_sub_block=False,
                enable_preload=False,
                sanitize_overflow=False,
            ),
        )
        return
    gemm = importlib.import_module("gemm")
    kernel = gemm.baseline if side == "triton" else gemm.gemm
    tail = None
    if m % 64:
        m -= m % 64
        tail = bind_tail(kernel, inputs, y, m, cube, side, bind)
        if m == 0:
            yield "tail-only", tail
            return
    for bm, bn, bk in TILES:
        if m % bm or n % bn or k % bk:
            continue
        tasks = (m // bm) * (n // bn)
        args = (*inputs, y, tasks, n, k, bm, bn, bk)
        if side == "triton":
            args += (op == "projection",)
        label = f"{bm}x{bn}x{bk}"
        yield label, chain(bind(kernel, min(tasks, cube), *args), tail)
        if side == "tla" and k % (2 * bk) == 0:
            yield (
                label + "-paired",
                chain(bind(gemm.paired_k, min(tasks, cube), *args, multibuffer=False), tail),
            )


def run_case(torch, op, shape, device, args):
    cpu, ref, (rtol, atol) = make_data(torch, op, shape, args.seed)
    inputs = tuple(x.to("npu") for x in cpu)
    # Keep contiguous guard rows before and after the logical extent.
    storage = {
        side: torch.full((ref.shape[0] + 2, ref.shape[1]), -17, dtype=ref.dtype, device="npu")
        for side in ("triton", "tla")
    }
    outputs = {side: buf[1:-1] for side, buf in storage.items()}
    candidates = {
        (side, label): fn for side, y in outputs.items() for label, fn in launches(op, shape, inputs, y, device, side)
    }
    timings = {}
    for (side, label), fn in candidates.items():
        # Poison outputs before each first call so a missing tile cannot pass.
        y = outputs[side]
        y.fill_(float("nan"))
        torch.npu.synchronize()
        start = time.perf_counter()
        fn()
        torch.npu.synchronize()
        first = (time.perf_counter() - start) * 1e3
        actual = y.cpu()
        torch.testing.assert_close(actual, ref, rtol=rtol, atol=atol)
        guard = storage[side]
        if not (guard[0].cpu().eq(-17).all() and guard[-1].cpu().eq(-17).all()):
            raise AssertionError(f"guard row overwritten by {side}/{label}")
        metrics = {"first_call_ms": first, "tune_us": []}
        if op == "softmax":
            metrics.update(softmax_errors(actual, ref, rtol))
        timings[side + "/" + label] = metrics
    for x, original in zip(inputs, cpu):
        torch.testing.assert_close(x.cpu(), original, rtol=0, atol=0)
    row = dict(op=op, shape=shape, accuracy="pass", candidates=timings)
    if args.check_only:
        return row

    for fn in candidates.values():
        for _ in range(args.warmup):
            fn()
    torch.npu.synchronize()
    rng = random.Random(args.seed)
    order = list(candidates)
    for _ in range(5):
        rng.shuffle(order)
        for key in order:
            timings["/".join(key)]["tune_us"].append(time_block(candidates[key], args.repeats, torch.npu))
    chosen = [
        min((k for k in candidates if k[0] == side), key=lambda k: statistics.median(timings["/".join(k)]["tune_us"]))
        for side in outputs
    ]
    row["selected"] = dict(chosen)
    row.update(compare(*(candidates[k] for k in chosen), torch.npu, args.rounds, args.repeats, args.target))
    for y in outputs.values():
        torch.testing.assert_close(y.cpu(), ref, rtol=rtol, atol=atol)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=[*DEFAULTS, "all"])
    p.add_argument("--shape", action="append", help="comma-separated dimensions, repeat for more cases")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--target", type=float, default=1.1)
    p.add_argument("--require-target", action="store_true", help="exit 2 if any paired case misses the target")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, help="save JSON including raw per-round samples")
    a = p.parse_args()
    if a.shape and a.op == "all":
        p.error("use --shape with one operator")
    if a.check_only and a.require_target:
        p.error("cannot require a speedup without timing")
    if min(a.warmup, a.repeats) < 1 or a.rounds < 2 or a.rounds % 2 or not math.isfinite(a.target) or a.target <= 0:
        p.error("choose positive counts and target and an even number of rounds")
    ops = list(DEFAULTS) if a.op == "all" else [a.op]
    cases = [
        (op, shape)
        for op in ops
        for shape in ([tuple(map(int, s.split(","))) for s in a.shape] if a.shape else DEFAULTS[op])
    ]
    for op, shape in cases:
        validate(op, shape)
    env = report(ops, device=True)
    if env.get("error") or env.get("missing"):
        raise SystemExit(json.dumps(env, indent=2))
    if "950" not in env["device"]["name"]:
        raise SystemExit("examples target Ascend 950")
    import torch

    sys.path.insert(0, str(EXAMPLES))
    rows = []
    result = {"environment": env, "settings": {k: v for k, v in vars(a).items() if k != "out"}, "cases": rows}
    print(env["device"], env["packages"])
    for op, shape in cases:
        print(f"Checking {op} {shape}", flush=True)
        row = run_case(torch, op, shape, env["device"], a)
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "candidates" and "raw" not in k}), flush=True)
        if a.out:
            a.out.write_text(json.dumps(result, indent=2) + "\n")
    if not a.check_only:
        print(f"{sum(r['meets_target'] for r in rows)}/{len(rows)} reached {a.target}x in both orders")
        if a.require_target and not all(r["meets_target"] for r in rows):
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
