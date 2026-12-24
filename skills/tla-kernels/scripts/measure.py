"""Pair device events in balanced AB/BA order. All times are per call in microseconds."""

import math
import statistics


def summary(samples):
    if not samples or any(t <= 0 or not math.isfinite(t) for t in samples):
        raise ValueError("expected finite positive samples")
    ordered = sorted(samples)
    return {"median": statistics.median(samples), "p90": ordered[math.ceil(0.9 * len(samples)) - 1]}


def paired(baseline, candidate, target=1.1):
    if len(baseline) != len(candidate) or len(baseline) < 2 or len(baseline) % 2:
        raise ValueError("use equal, positive, even round counts")
    if not math.isfinite(target) or target <= 0:
        raise ValueError("target must be finite and positive")
    base = summary(baseline)
    test = summary(candidate)
    ratios = [a / b for a, b in zip(baseline, candidate)]
    speedup = statistics.median(ratios)
    even, odd = (statistics.median(ratios[i::2]) for i in range(2))
    return {
        "triton_us": base,
        "tla_us": test,
        "paired_speedup": speedup,
        "order_speedups": [even, odd],
        "target": target,
        "meets_target": min(even, odd, speedup) >= target,
        "triton_raw_us": baseline,
        "tla_raw_us": candidate,
    }


def time_block(fn, repeats, npu):
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    start, end = npu.Event(enable_timing=True), npu.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / repeats


def compare(baseline, candidate, npu, rounds=12, repeats=20, target=1.1):
    samples = [[], []]
    fns = (baseline, candidate)
    for r in range(rounds):
        for i in (0, 1) if r % 2 == 0 else (1, 0):
            samples[i].append(time_block(fns[i], repeats, npu))
    return paired(*samples, target)
