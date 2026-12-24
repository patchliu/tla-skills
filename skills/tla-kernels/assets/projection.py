"""Mixed Cube/Vector example. BF16 X[M,128], W[N,128] -> FP32 SiLU(X @ W.T)."""

import triton.language as tl
import triton.language.extra.tla as tla

v = tla.simd


@tla.jit(do_not_specialize=["tasks"])
def projection(X, W, Y, tasks, N: tl.constexpr):
    tl.static_assert(N % 64 == 0)
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    sub = tla.sub_block_id()
    # The host launches at most tasks programs. Each sub-block owns 32 rows.
    for step in tla.pipeline(tl.cdiv(tasks - pid, stride)):
        tile = step * stride + pid
        m = tile // (N // 64) * 64
        n = tile % (N // 64) * 64
        half = tla.alloc((32, 64), tl.float32, space="ub")
        with tla.scope.cube().task("project", stage=0):
            a = tla.alloc((8, 4, 16, 16), tl.bfloat16, space="l1")
            b = tla.alloc((8, 4, 16, 16), tl.bfloat16, space="l1")
            c = tla.alloc((4, 4, 16, 16), tl.float32, space="l0c")
            tla.load_gm_to_l1(tla.view(X + m * 128, (64, 128)), a)
            tla.load_gm_to_l1(tla.view(W + n * 128, (64, 128)), b)
            tla.cube.mmad(a, b, c, transpose_b=True, clear_accum=True)
            tla.copy_l0c_to_ub(
                c,
                half,
                tla.FixpipeL0C2UBParams(
                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                    dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                    sub_block_idx=None,
                ),
            )
        with tla.scope.vector().task("activate", stage=1):
            out = tla.alloc((32, 64), tl.float32, space="ub")
            with tla.scope.simd():
                one = v.vdup(1.0, tl.float32)
                for j in range(32):
                    x = v.vlds(half[j, 0])
                    y = v.vdiv(x, v.vadd(one, v.vexp(v.vmuls(x, -1.0))))
                    v.vsts(out[j, 0], y)
            offset = (m + sub * 32) * N + n
            tla.store_ub_to_gm(out, tla.view(Y + offset, (32, 64), strides=(N, 1)))
