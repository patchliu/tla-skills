"""FP32 finite logits, contiguous [rows, N], N in {64, 128, 256, 512, 1024}."""

import triton
import triton.language as tl
import triton.language.extra.tla as tla

v = tla.simd


@tla.jit(do_not_specialize=["rows"])
def softmax(X, Y, rows, N: tl.constexpr, FUSED: tl.constexpr):
    tl.static_assert(N % 64 == 0 and 64 <= N and N <= 1024)
    with tla.scope.vector():
        for r in range(tl.program_id(0), rows, tl.num_programs(0)):
            x = tla.alloc((N,), tl.float32, space="ub")
            y = tla.alloc((N,), tl.float32, space="ub")
            tla.load_gm_to_ub(tla.view(X + r * N, (N,)), x)
            with tla.scope.simd():
                # Keep a small row live. Wide rows need a loop or a two-pass algorithm.
                parts = ()
                for j in tl.static_range(N // 64):
                    parts += (v.vlds(x[j * 64]),)
                hi = parts[0]
                for j in tl.static_range(1, N // 64):
                    hi = v.vmax(hi, parts[j])
                peak = v.vdupv(v.vreduce(hi, "max"))
                numerators = ()
                acc = v.vdup(0.0, tl.float32)
                for j in tl.static_range(N // 64):
                    p = v.vexpdif(parts[j], peak) if FUSED else v.vexp(v.vsub(parts[j], peak))
                    numerators += (p,)
                    acc = v.vadd(acc, p)
                inv = v.vdiv(v.vdup(1.0, tl.float32), v.vdupv(v.vcadd(acc)))
                for j in tl.static_range(N // 64):
                    v.vsts(y[j * 64], v.vmul(numerators[j], inv))
            tla.store_ub_to_gm(y, tla.view(Y + r * N, (N,)))


@triton.jit(do_not_specialize=["rows"])
def baseline(X, Y, rows, N: tl.constexpr):
    for r in range(tl.program_id(0), rows, tl.num_programs(0)):
        offs = r * N + tl.arange(0, N)
        x = tl.load(X + offs)
        p = tl.exp(x - tl.max(x, axis=0))
        tl.store(Y + offs, p / tl.sum(p, axis=0))
