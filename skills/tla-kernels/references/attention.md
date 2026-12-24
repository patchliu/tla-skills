# 注意力、稀疏访存与递推

## FlashAttention 或 SWA 前向

对每个 query 行维护 FP32 最大值 m、分母 l 和未归一化的输出累加器 u。设计四个依赖清晰的任务。

| 任务 | 操作 | 生命周期 |
| --- | --- | --- |
| QK | 复用 query，在 L1 载入下个 K，Cube 点积，Fixpipe 送至两个 Vector | 让同一 query 行所需的 key 在同一归约域内，否则要显式合并 |
| softmax | 缩放并掩码，在线更新最大值和分母，把 P 变换到下一次 MMAD 需要的布局 | P 给 PV 消费，修正系数给该次输出累积消费，不得早覆盖 |
| PV | P 与 V 在 Cube 相乘，送出 FP32 部分和 | 不将整张概率矩阵落到 GM |
| accumulate | 应用同一块的重缩放系数，最后一次除分母并写出 | 保留上一状态，查询切换时重置。反向需要的 LSE 要与指数底数匹配 |

用自然指数时，对已缩放的分数块 s，计算 m' = max(m,max(s))、a = exp(m−m')、p = exp(s−m')、l' = a·l + sum(p)、u' = a·u + pV。初始 l=u=0，第一块有有效项时令 a=0。全掩码块跳过更新，避免 −∞ 减 −∞。整行无有效 key 时按参考合同处理。用 exp2 时同时调整缩放系数、LSE 和反向公式。

**窗口的实际例子**。若 token i 的局部半径是 w，因果局部区间为 [max(0,i−w),i]。全局前缀 g 的有效区间为 [0,min(g−1,i)]。取并集。i=6、w=4、g=4 时应只处理 0…6，不能把 2、3 两次送入分母。在块级先去重，再逐元素 mask，尤其是前缀与第一块交叠处。滑窗长度与半径相差一，先读调用点。变长时按本序列局部位置计算，不能跨 cu_seqlens。GQA 连续映射常用 h//group，交织映射常用 h%Hkv，必须与模型核对。

## 反向所有权

令 Dᵢ=sum(dOᵢ·Oᵢ)。由 QK 与保存的 LSE 重建 P，计算 dP=dO·Vᵀ 和 dS=P·(dP−D)。dQ=scale·dS·K，dK=scale·dSᵀ·Q，dV=Pᵀ·dO。dropout、softcap 或额外输出会改变公式，不能复用未修改的反向。

- 按 query 分段时 dQ 可独占，多个 query 会写同一 dK/dV。按 (batch,KV head) 独占可避免冲突，但短 batch 或少 KV head 时会空核。比较每头再分段，专门合并前缀与窗口跨边界部分。用 FP32 分片按固定次序合并，计入 workspace 与第二次 launch。
- 验证前向、dQ、dK、dV。固定 dO，比较独立 FP32 参考与同精度基线。取长度 1、127、128、129、两段不等长、空段、跨窗口边界、长段和不同分组。分别测前向、反向及合计。不要在每次反向重建图的计时中混淆前向开销。

## DSA、MLA 与 paged KV

- 稀疏索引先检查页号、有效长度和无效哨兵，再计算物理地址。不要把无效索引简单改成 0 后当真 key 用。K/V 载入要安全，分数也必须 mask。重复索引保留还是去重由模型决定。
- 先测小 head 组和大 head 组，例如 H=16、32、64、128。小组的稀疏 gather 和 launch 常占比高，可在同一 KV tile 上合并更多 query head。大组要限制寄存器和 UB 活跃范围。不要把某个 H 的最优 tile 外推。
- 低并发 decode 可沿 KV 分片。分片输出用 (m,l,u) 归并，m=max(mⱼ)，l=Σexp(mⱼ−m)lⱼ，u 同理，跳过空分片。最后再归一化。比较分页直接读、只对活跃页打包和跨步缓存，计入页表与准备成本。

## GDN 与 KDA

先从参考实现写出状态递推及方向。例如一种 gated delta 形式为 S₀=decay·S_prev，r=v−kᵀS₀，S=S₀+βkrᵀ，o=qᵀS。核实输出用更新前还是更新后的状态、门是标量还是分通道，以及 q/k 的归一化。模型不同公式会变。

单步 decode 优先按序列、头和值维分片，让同一状态块有唯一写者。沿 K 切分会使 kᵀS 变成跨分片规约。长序列 prefill 先把块内下三角依赖和块间状态传递分离，测不同 chunk 长度的 Cube 利用率、UB 峰值与重算。GDN 的标量衰减假设不能直接用于逐通道 KDA。

必测初始状态非零、最后短块、包含多个请求的 packed 输入、重排后的状态索引。将同一序列拆两次执行，第一段最终状态作为第二段初始状态，拼接输出与整段参考比对。训练模式还要比对初态梯度和最终状态的上游梯度。

公开实现可从 [SWA](https://github.com/XPU-Forces/mojo_opset/blob/6d76b24a302ded5c50a77f1bbdef71f5d294da36/mojo_opset/kernels/npu_a5_tla/_swa_kernel.py)、[DSA](https://github.com/triton-lang/triton-ascend/tree/main-dev/third_party/ascend/unittest/tla_ut/kernels/dsa) 和 [MLA](https://github.com/triton-lang/triton-ascend/tree/main-dev/third_party/ascend/unittest/tla_ut/kernels/mla) 跟读。先读测试输入和 reference，再看取块与数据所有权。
