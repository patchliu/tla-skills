"""Offline compiler smoke test for the bundled examples, with explicit target properties."""

import argparse
import sys


import bench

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
    return binary.hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arch", required=True, help="target architecture string of the installed compiler")
    p.add_argument("--cube", required=True, type=int)
    p.add_argument("--vector", required=True, type=int)
    p.add_argument("--op", choices=list(bench.DEFAULTS), action="append")
    a = p.parse_args()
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

    def bind(*args, **kwargs):
        keys.append(build(target, context, *args, **kwargs))
        return None

    for op in a.op or bench.DEFAULTS:
        for shape in bench.DEFAULTS[op] + EXTRA[op]:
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
