"""Contiguous BF16 A[M,K], W[N,K] -> BF16 A @ W.T. Full tiles only."""

import triton
import triton.language as tl
import triton.language.extra.tla as tla


@tla.jit(do_not_specialize=["tasks"])
def gemm(A, W, Y, tasks, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tl.static_assert(N % BN == 0 and K % BK == 0)
    tl.static_assert(BM % 16 == 0 and BN % 16 == 0 and BK % 16 == 0)
    with tla.scope.cube():
        for t in range(tl.program_id(0), tasks, tl.num_programs(0)):
            m = t // (N // BN) * BM
            n = t % (N // BN) * BN
            acc = tla.alloc((BN // 16, BM // 16, 16, 16), tl.float32, space="l0c")
            # This frontend needs a compile-time clear flag. Peel the first K tile.
            for phase in tl.static_range(2):
                for k in range(phase * BK, BK if phase == 0 else K, BK):
                    a = tla.alloc((BK // 16, BM // 16, 16, 16), tl.bfloat16, space="l1")
                    b = tla.alloc((BK // 16, BN // 16, 16, 16), tl.bfloat16, space="l1")
                    tla.load_gm_to_l1(tla.view(A + m * K + k, (BM, BK), strides=(K, 1)), a)
                    tla.load_gm_to_l1(tla.view(W + n * K + k, (BN, BK), strides=(K, 1)), b)
                    tla.cube.mmad(a, b, acc, transpose_b=True, clear_accum=phase == 0)
            tla.store_l0c_to_gm(
                acc,
                tla.view(Y + m * N + n, (BM, BN), strides=(N, 1)),
                tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND, pre_quant=tla.FixpipePreQuantMode.F322BF16),
            )


@triton.jit(do_not_specialize=["tasks"])
def baseline(
    A,
    W,
    Y,
    tasks,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SILU: tl.constexpr,
):
    for t in range(tl.program_id(0), tasks, tl.num_programs(0)):
        m = t // (N // BN) * BM + tl.arange(0, BM)
        n = t % (N // BN) * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        for k in range(0, K, BK):
            d = k + tl.arange(0, BK)
            a = tl.load(A + m[:, None] * K + d[None, :])
            b = tl.load(W + n[:, None] * K + d[None, :])
            acc = tl.dot(a, tl.trans(b), acc)
        if SILU:
            acc = acc / (1.0 + tl.exp(-acc))
        tl.store(Y + m[:, None] * N + n[None, :], acc.to(Y.dtype.element_ty))


@tla.jit(do_not_specialize=["tasks"])
def paired_k(A, W, Y, tasks, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Two L1 slots. Requires an even count of complete K tiles, at least two."""
    tl.static_assert(N % BN == 0 and K % (2 * BK) == 0)
    tl.static_assert(BM % 16 == 0 and BN % 16 == 0 and BK % 16 == 0)
    with tla.scope.cube():
        for t in range(tl.program_id(0), tasks, tl.num_programs(0)):
            m = t // (N // BN) * BM
            n = t % (N // BN) * BN
            acc = tla.alloc((BN // 16, BM // 16, 16, 16), tl.float32, space="l0c")
            slots = ()
            for s in tl.static_range(2):
                lhs = tla.alloc((BK // 16, BM // 16, 16, 16), tl.bfloat16, space="l1")
                rhs = tla.alloc((BK // 16, BN // 16, 16, 16), tl.bfloat16, space="l1")
                slots += ((lhs, rhs),)
            # Fill 0. Every subsequent DMA to slot s precedes the MMAD using 1-s.
            for phase in tl.static_range(2):
                for base in range(phase * 2, 2 if phase == 0 else K // BK, 2):
                    for s in tl.static_range(2):
                        a, b = slots[s]
                        d = (base + s) * BK
                        tla.load_gm_to_l1(tla.view(A + m * K + d, (BM, BK), strides=(K, 1)), a)
                        tla.load_gm_to_l1(tla.view(W + n * K + d, (BN, BK), strides=(K, 1)), b)
                        if phase != 0 or s != 0:
                            prev_a, prev_b = slots[1 - s]
                            tla.cube.mmad(prev_a, prev_b, acc, transpose_b=True, clear_accum=phase == 0)
            last_a, last_b = slots[1]
            tla.cube.mmad(last_a, last_b, acc, transpose_b=True)
            tla.store_l0c_to_gm(
                acc,
                tla.view(Y + m * N + n, (BM, BN), strides=(N, 1)),
                tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND, pre_quant=tla.FixpipePreQuantMode.F322BF16),
            )
