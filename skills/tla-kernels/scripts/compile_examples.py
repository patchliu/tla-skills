"""Offline compiler smoke test for the bundled examples, with explicit target properties."""

import argparse
import json
import sys
from pathlib import Path

import bench
from ir import save_ir

EXTRA = {
    "gemm": [(1, 64, 64), (64, 64, 64), (127, 128, 128), (128, 128, 128), (129, 128, 128)],
    "topk": [(3, 64, 64), (7, 4096, 32)],
    "softmax": [(1, 64)],
    "projection": [(64, 64, 128)],
}


def build(target, context, kernel, blocks, *args, **options):
    import torch
    import triton
    from triton.compiler import ASTSource

    if blocks <= 0:
        raise ValueError("empty grid")
    sig, constants = {}, {}
    for i, (name, value) in enumerate(zip(kernel.arg_names, args, strict=True)):
        if i in kernel.constexprs:
            constants[name] = value
            sig[name] = "constexpr"
        elif isinstance(value, int):
            sig[name] = "i32"
        else:
            sig[name] = {torch.bfloat16: "*bf16", torch.float32: "*fp32"}[value.dtype]
    # Use the frontend selected by the JIT decorator. The compiler API is version-sensitive.
    source = getattr(kernel, "ASTSource", ASTSource)(kernel, sig, constants)
    compile_fn = getattr(kernel, "compile", triton.compile)
    binary = compile_fn(source, target=target, options=dict(block_compile_context=context, **options))
    if not binary.asm.get("npubin"):
        raise RuntimeError(f"no NPU binary for {kernel.__name__}")
    return binary, constants


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", required=True, help="target architecture string of the installed compiler")
    p.add_argument("--cube", required=True, type=int)
    p.add_argument("--vector", required=True, type=int)
    p.add_argument("--op", choices=list(bench.DEFAULTS), action="append")
    p.add_argument("--shape", help="one comma-separated shape for a single --op")
    p.add_argument("--ir-dir", type=Path, help="new directory for TTIR, TTAdapter and specialization index")
    p.add_argument("--debug", action="store_true", help="pass debug=True to the backend for diagnostics only")
    a = p.parse_args()
    if a.shape is not None:
        if not a.op or len(a.op) != 1:
            p.error("--shape requires exactly one --op")
        try:
            shape_filter = tuple(map(int, a.shape.split(",")))
            bench.validate(a.op[0], shape_filter)
        except ValueError as exc:
            p.error(str(exc))
    if min(a.cube, a.vector) < 1:
        p.error("positive core counts required")
    import torch
    from triton.backends.compiler import GPUTarget

    sys.path.insert(0, str(bench.EXAMPLES))
    target = GPUTarget("npu", a.arch, 0)
    context = (a.arch, a.cube, (False, a.cube, a.vector), None)

    device = {"cube": a.cube, "vector": a.vector}
    cases = 0
    keys = []

    if a.ir_dir:
        a.ir_dir.mkdir(parents=True, exist_ok=False)

    def bind(kernel, blocks, *args, **kwargs):
        if a.debug:
            kwargs["debug"] = True
        binary, constants = build(target, context, kernel, blocks, *args, **kwargs)
        if a.ir_dir:
            folder = f"{len(keys):03d}-{op}-{side}"
            stages = save_ir(binary, a.ir_dir / folder)
            record = dict(folder=folder, kernel=kernel.__name__, shape=shape, grid=blocks,
                          constexpr=constants, options=kwargs, hash=binary.hash, stages=stages,
                          arch=a.arch, cube=a.cube, vector=a.vector)
            with (a.ir_dir / "index.jsonl").open("a", encoding="utf-8") as index:
                print(json.dumps(record), file=index)
        keys.append(binary.hash)
        return None

    for op in a.op or bench.DEFAULTS:
        for shape in ([shape_filter] if a.shape is not None else bench.DEFAULTS[op] + EXTRA[op]):
            bench.validate(op, shape)
            inputs, ref, _ = bench.make_data(torch, op, shape, 42)
            for side in ("tla", "triton"):
                if not list(bench.launches(op, shape, inputs, ref, device, side, bind)):
                    raise RuntimeError(f"no candidates for {op} {shape} {side}")
            cases += 1
            print(f"OK {op} {shape}", flush=True)
    print(
        f"{cases} workloads, {len(keys)} compile requests, {len(set(keys))} unique compiler keys. No device execution."
    )


if __name__ == "__main__":
    main()
