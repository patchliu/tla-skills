# 以运行中的包为准

## 建立可复现环境

使用独立 Python 环境。根据 [上游安装指南](https://github.com/triton-lang/triton-ascend/blob/main-dev/docs/en/installation_guide.md) 匹配驱动、CANN、torch 与 torch_npu，先加载实际安装的 CANN 环境，再安装匹配平台和 Python ABI 的 wheel。已配置的项目优先沿用自己的锁文件。

```bash
git ls-remote https://github.com/triton-lang/triton-ascend.git refs/heads/main-dev
# 已有源码时，记录实际源码与子模块
git -C "$TRITON_ASCEND_SRC" rev-parse HEAD
git -C "$TRITON_ASCEND_SRC" ls-tree HEAD third_party/ascend/AscendNPU-IR
git -C "$TRITON_ASCEND_SRC" submodule status third_party/ascend/AscendNPU-IR
# 对可信来源、架构匹配的主线构建产物执行
sha256sum "$TLA_WHEEL"
python -m pip install "$TLA_WHEEL"
python -m pip check
python scripts/probe.py --feature gemm --feature mx --feature topk
```

比较远端 SHA、构建记录及源码 checkout。main-dev 与默认分支可能不同。nightly 标签、归档再初始化产生的短 Git ID、包文件名均不能单独证明源码版本。固定 gitlink 后才可复现其配套 NPU-IR。若另选 stable，额外记录其真实提交及编译器路径。

本项目核对过 [Triton Ascend 8060b4e5](https://github.com/triton-lang/triton-ascend/tree/8060b4e5780251d1380c3a262a69a2972c345058/third_party/ascend/language/tla) 和 [AscendNPU-IR f99a9a22](https://gitcode.com/Ascend/AscendNPU-IR/tree/f99a9a22de19b2c28e0415d44331a2a704051d32)。读者安装时重新解析主线。遇到差异，以当前包的实际签名和最小编译为准。

## 探针与排查

```bash
python scripts/probe.py --feature runs --feature radix --api sort_pairs --api simd.vscatter --doc
python scripts/probe.py --feature l0 --feature sync --feature atomic --api cube.mmad_l0
python scripts/probe.py --device --feature projection
```

- 第一列证据是 import 路径、版本、符号及签名。脚本通过当前解释器读取实际包，默认不查询卡。编译器路径是候选位置，复现失败还应记录真实编译日志中的可执行文件及 argv。日志对外发送前清理机器路径和敏感信息。
- 第二列是目标二进制。检查完整 lowering 至 npubin。仅前端 IR 成功时，布局、空间、模板、后端和链接仍可能失败。
- 第三列是运行。用正确性用例验证启动、数值、流、缓存和时序。不要在 Alarm 卡上做性能结论。首次运行超时先隔离到单个 shape、单个进程，检查设备健康和并行作业。
- 缺符号先查包遮蔽和版本。遇到 `create_tla_buffer_type` 或 `parse_attr` 并涉及嵌套 JIT 时，先把最小例子展平到一个 `@tla.jit` 入口，复现后再抽象。不要 monkey-patch 前端。
- `tl.constexpr` 处理尺寸和有限分支，启用 `tl.static_range` 展开小而固定的元组，长循环保留动态控制流。若前端拒绝 `a <= b <= c`，在编译期检查中拆成 `a <= b and b <= c`。动态标量条件与向量 mask 分开处理。
- 确认实际 SoC、dtype 和下沉路径后再用特性。当前指令契约的可运行最小例子可到 [上游单测目录](https://github.com/triton-lang/triton-ascend/tree/main-dev/third_party/ascend/unittest/tla_ut) 按函数名找。

## 无设备的离线编译

在装好匹配 CANN、PyTorch 与主线 wheel 的构建环境中，按真实目标显式传架构与资源。以下参数只描述一次 950PR 实验。

```bash
python scripts/compile_examples.py --arch Ascend950PR_9579 --cube 28 --vector 56
```

可加 `--op topk` 或 `--op gemm` 缩小范围。此脚本与设备测试共享调度，针对装饰器选择的前端检查 npubin。使用编译器的 ASTSource、GPUTarget 和 block_compile_context 接口，这些测试接口可能随版本变化，不是生产内核依赖。输入通过 CPU 构造，只抽取指针类型、普通 i32 和 constexpr。输出按请求次数与编译键去重统计。离线键未包含实际地址对齐、运行时特化和运行时图缓存，不能替代真实重编译统计或数值检查。
