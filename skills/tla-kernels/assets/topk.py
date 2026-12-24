"""Descending values only. NaN-free FP32. N and K are powers of two."""

import triton
import triton.language as tl
import triton.language.extra.tla as tla

v = tla.simd


@tla.jit(do_not_specialize=["rows"])
def topk(X, Y, rows, N: tl.constexpr, K: tl.constexpr, FUSED: tl.constexpr):
    tl.static_assert(64 <= N and N <= 4096 and N & (N - 1) == 0)
    tl.static_assert(8 <= K and K <= 64 and K & (K - 1) == 0)
    with tla.scope.vector():
        # Payloads are independent of the scores, so initialize once per program.
        ids = tla.alloc((N,), tl.uint32, space="ub")
        with tla.scope.simd():
            lane = v.vbitcast(v.vci(0), "uint32")
            for j in range(0, N, 64):
                v.vsts(ids[j], v.vadds(lane, tl.cast(j, tl.uint32)))
        for r in range(tl.program_id(0), rows, tl.num_programs(0)):
            x = tla.alloc((N,), tl.float32, space="ub")
            pairs = tla.alloc((2 * N,), tl.float32, space="ub")
            scratch = tla.alloc((2 * N,), tl.uint32, space="ub")
            out = tla.alloc((64,), tl.float32, space="ub")
            tla.load_gm_to_ub(tla.view(X + r * N, (N,)), x)
            tla.sort_pairs(x, ids, pairs, scratch)
            with tla.scope.simd():
                if FUSED:
                    scores, payload = v.vld2(pairs, dist="DINTLV_B32")
                else:
                    scores, payload = v.vdintlv(v.vlds(pairs[0]), v.vlds(pairs[64]))
                v.vsts(out[0], scores)
            tla.store_ub_to_gm(tla.subview(out, (0,), (K,)), tla.view(Y + r * K, (K,)))


@triton.jit(do_not_specialize=["rows"])
def baseline(X, Y, rows, N: tl.constexpr, K: tl.constexpr):
    for r in range(tl.program_id(0), rows, tl.num_programs(0)):
        x = tl.load(X + r * N + tl.arange(0, N))
        tl.store(Y + r * K + tl.arange(0, K), tl.topk(x, K))
