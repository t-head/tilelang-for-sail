# PPU Target 合入开源 TileLang 主线：单 PR 改造清单

> - 源仓库：`t-head/tilelang-for-sail`
> - 源分支：`upstream/ppu-target`
> - 目标仓库：`tile-ai/tilelang`
> - 合入方式：**单个完整 PR**；文档中的“分组”均指同一 PR 内的提交和评审单元，不建议默认拆成多个 PR。
> - 审计日期：2026-12-08

状态约定：“当前/已核实”表示静态代码事实；“应/需要”表示待实施改造；“验证”表示必须在目标主线重新构建或运行测试；第 10 节列出待维护者或 PPU owner 决策的事项。本文不把研究结论表述为已经完成的修改或验证结果。

实施补充：PPU owner 已允许使用 CMake configure 前 pre-patch。实施时先保留 `kDLPPU=19` 与 Torch `kDLCUDA` 兼容基线，但必须把当前隐式 `file(WRITE)` 收敛为 checked-in、版本受控、幂等且 fail-fast 的标准 patch；允许的是受控兼容机制，不是任意修改第三方源码。

## 0. 结论摘要

PPU 后端的主体架构与当前主线基本一致：已经有独立 dialect、target/`BackendModule`、完整 `PassPipeline`、host/device codegen、native op 注册，以及 `tvm_ffi`/`hgrtc`/`cython` 执行后端声明。合入工作应以**整理公共代码、明确 ABI、恢复平台中立构建、修复执行正确性、重建可信 CI**为主，不需要重写 PPU backend 骨架。Ascend 的对照也表明，目标不是“公共代码零 PPU 字符串”：host ABI、wrapper/libgen 和 cache 可以保留集中、可解释的并列 target 接入，真正需要消除的是散落特判、默认行为回归和无统一合约的 ABI 绕过。

当前不能直接把 `upstream/ppu-target` cherry-pick 或整体 diff 到主线，主要阻断项是：

1. `cmake/load_tvm.cmake` 在 configure 阶段直接改写 TVM/DLPack 源码，并注入 `kDLPPU=19`、stream 映射和全局 linker 替换。
2. 默认构建被改成 PPU-only，pip 全局强制 `USE_PPU=ON`，版本默认附加 `+ppu.1.0.0`。
3. `tilelang/cuda/language/random.py` 把 CUDA 默认 RNG 类型改成了 `acrand`，会改变并可能破坏现有 CUDA RNG codegen。
4. `thread_storage_sync.cc` 硬编码 Z3 `rlimit=30000`，覆盖公共 PassContext 配置并影响所有 target。
5. HGRTC 仍有默认 stream、device 0/context、availability 和 arch 命名不一致等执行正确性问题。
6. 共享 CI 中 CUDA/ROCm/Metal 与 CuTeDSL 被禁用或改写；PPU CI 又绑定内部 runner、镜像、Kubernetes、NAS 和 SDK。
7. 自定义测试 runner 会漏收集测试、删除 skip 记录，并允许零测试成功，当前 CI 结果不足以证明测试完整通过。

**实施方向（用户已明确）：直接基于 `/ppuswhome/daniu.ld/github/upstream/tilelang-for-sail` 的 `upstream/ppu-target` 工作，保留该分支已有 PPU 实现并就地整理；后续再按授权同步 tile-ai 最新主线，不另从干净 main 重做一套。**

## 1. 比较基线与改动规模

### 1.1 基线

| 项目 | Commit / 说明 |
| --- | --- |
| 源分支 HEAD | `ebb3daff5f743e3709dcba7aa5603962ad2f6bc1` |
| PPU 改动隔离基线 | `v0.1.16 = 640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1` |
| 源分支相对基线 | 56 个提交，其中包含 merge commit |
| 本次审计的目标主线 | `58ebb24c905428c8e8516206427e1a35de025d55` |
| 目标主线相对基线 | 24 个提交 |

`merge-base(upstream/ppu-target, v0.1.16)` 就是 `v0.1.16`，所以 `v0.1.16...upstream/ppu-target` 适合识别 PPU 改动；真正实施时仍要以**当时的最新目标主线**为准重新核对。

### 1.2 规模

| 范围 | 规模 |
| --- | ---: |
| 全量 diff | 413 文件，`+124270/-489` |
| `tilelang/ppu` | 47 文件，约 8188 行 |
| `src/ppu` | 43 文件，约 19137 行 |
| `src/tl_templates/ppu` | 21 文件，约 5821 行 |
| HGCC/HGRTC 工具链和执行实现 | 约 7 文件、1628 行 |
| 公共代码和集成面（粗略扣除上述 PPU 专属实现） | 约 65 文件，`+1290/-185` |
| 测试树 | 106 文件变化，约 24274 行新增；98 个新增、8 个已有文件修改 |

PPU 历史包含多次 upstream merge 和冲突解决。直接重放提交可能丢失 merge 中的冲突解决，或把旧 upstream 树、PPU 发行策略重新带回主线，因此应按最终行为手工整理，而不是机械重放 56 个提交。

## 2. 已完成的 PPU 改动概览

| 层 | 主要实现 | 合入判断 |
| --- | --- | --- |
| Language dialect | `tilelang/ppu/language/`、`src/ppu/op/`；从 common dialect 组合并设置 `__tilelang_dialect__="ppu"` | 主体保留；PPU-only API 不应泄漏到默认 CUDA/common facade |
| Target / context | `tilelang/ppu/target.py`、`tilelang/ppu/backend.py`、`src/ppu/target/`、`src/ppu/target_utils.cc` | 保留显式 target 和 `BackendModule`；删除公共 auto-detect 的 PPU 优先排序 |
| Pass pipeline | `tilelang/ppu/pipeline.py`、`tilelang/ppu/transform/`、`src/ppu/transform/` | 保留独立 pass 顺序；同步主线后续语义保护，不在 `engine/lower.py` 加 target 分派 |
| Host/device codegen | `tilelang/ppu/codegen.py`、`src/ppu/codegen/`、`src/tl_templates/ppu/` | 保留 compiled/source-only 两种入口；拆分无 SDK codegen 与 SDK runtime 依赖 |
| Native tile ops | `src/ppu/op/gemm.cc`、`copy.cc`、`reduce.cc`，以及 Python GEMM registry | 使用主线已有注册机制，主体保留 |
| Runtime / execution | `src/ppu/runtime/`、`tilelang/ppu/execution_backend.py`、`tilelang/contrib/hgcc.py`、`hgrtc.py`、`tilelang/jit/adapter/hgrtc/` | `tvm_ffi`、`hgrtc`、`cython` 三条路径必须分别证明 Build/load/launch、cache 和 stream/device 合约 |
| 构建与依赖 | `src/ppu/CMakeLists.txt`、`3rdparty/actlize`、PPU SDK | 改为平台中立、显式 opt-in；确认 ACTLIZE 的公开获取、许可证和再分发方式 |
| 高级能力 | GEMM/MMA、AIU/async copy、atomics、sparse/block-scaled、SWZL cost model、host-mapped、FP4/subbyte、multi-device autotune | 功能覆盖丰富，但必须同步给出支持矩阵、回归测试和明确的不支持项 |

### 2.1 参考 Ascend：它与 CUDA 的真实耦合边界

主线 Ascend 既不是 CUDA pipeline/codegen 的变体，也不是与 CUDA 零耦合。准确模型是：**独立 target backend 和 device runtime，复用公共执行基础设施，在少量 wrapper/language helper 上直接复用 CUDA，并在若干公共 ABI 文件中保留集中式并列 target 分支。**

| 耦合类型 | Ascend 的实际实现 | 对 PPU 的参考意义 |
| --- | --- | --- |
| 直接复用 CUDA | `tilelang/ascend/language/random.py` import CUDA RNG helper；`TLAscendSourceWrapper(TLCUDASourceWrapper)` 位于公共 `jit/adapter/wrapper.py`；少量 Ascend native pass include CUDA builtin 声明 | 可以局部复用，但必须列出继承的通用部分并覆盖 launch、stream、runtime 等 target 语义；不能通过修改 CUDA 默认值服务 PPU |
| 复用公共基础设施 | `BackendModule`、独立 `PassPipeline`、`CodeGenTileLangCBase`、`STANDARD_HOST_CODEGENS`、共享 `tvm_ffi`/`cython`、公共 JIT/export 和 cache 基类 | 这是 PPU 应优先复用的主干；PPU 当前四段式 backend 骨架与该模式基本一致 |
| 公共文件中的并列 target 分支 | host-mapped whitelist、MakePackedAPI current-device、TVM-FFI binder/adapter、Cython adapter、wrapper factory、libgen compiler factory、cache dispatch | 不要求“公共代码零 PPU 字符串”；允许集中、可解释、默认行为不变的 PPU 分支，配合 PPU-owned helper 和跨执行路径测试 |
| Ascend 独立实现 | `src/ascend/target.cc`、完整 Ascend pipeline、Ascend device codegen/templates、ACL runtime、Bisheng compiler；普通 Ascend 不使用 NVRTC | PPU pipeline/codegen/HGGC runtime 继续保持独立；HGRTC 是新 execution mode，应参考 PTO 的全链路接线，而不是把普通 Ascend 当作新 adapter 示例 |

Ascend 直接复用 CUDA RNG 时，保留 `curandStatePhilox4_32_10_t` 默认值，只在自己的 dialect wrapper 中改写默认 sequence。这直接支持本文“回退 CUDA RNG 默认值”的 P0 要求。

### 2.2 Ascend 与 PPU 的设备 ABI 不能等同

| 项目 | Ascend 主线 | PPU 当前实现 |
| --- | --- | --- |
| target device type | `TVM_REGISTER_TARGET_KIND("ascend", kDLExtDev)`，即 12 | 自定义 `kDLPPU=19` |
| Torch tensor device | `torch_npu` tensor 同样使用 `kDLExtDev=12` | Torch PPU tensor 对外以 `kDLCUDA` 出现 |
| stream 对齐 | `torch_npu_exchange.pyx` 只截获 device type 12，其他类型委托原 callback；native launch 用 12 查询 TVM-FFI stream | 通过 CMake patch 和 adapter 特判在 19 与 `kDLCUDA` 间转换 |
| output allocator anchor | Torch NPU tensor 与 target device type 一致 | 必须额外处理 prototype/anchor 的 19 与 `kDLCUDA` 差异 |
| runtime 构建 | ACL stub 动态加载，CANN 不是构建和 import 的硬依赖 | 当前直接链接 `hggc`/`hggcrt1`，仍有 SDK 路径硬编码 |

因此，Ascend 证明了“复用已有 DLPack 类型可以避免 TVM 源码 patch”，但**不能证明 PPU 自定义 19 号 ABI 或 `kDLCUDA` 兼容已经解决**。尤其不能照搬 Ascend 的全局 stream exchange 去截获 `kDLCUDA`：真实 CUDA 与 PPU 伪装 CUDA 会共享 device type，callback 无法只凭 device type/device id 安全分流。

PPU 必须单独定义并测试：正式 device 编号、输入转换边界、output allocation、stream owner、真实 CUDA 共存和多设备行为。公共 ABI 校验不能被简单的 `TargetIsPPU` whitelist 绕过。

### 2.3 哪些 Ascend 模式可以直接采用，哪些只能有条件采用

**可直接采用：**

- 正常包导入注册 target hook 和 manifest，完整 pipeline 留在 backend-owned 文件。
- device codegen 复用公共 C-like 基类，host codegen 复用标准 C/LLVM，不在 `engine/lower.py` 加 target dispatch。
- 普通执行复用共享 `tvm_ffi`/`cython`，不新增 PPU-local adapter 重复通用 Build/load/launch。
- CMake 区分 always-safe 源和 backend-active 源；用 stub/动态加载实现无 SDK build/import。
- `toolchain_stamp` 同时进入 binary/full-kernel cache identity，cache 子类只承载确有必要的 artifact layout 差异。
- `Feature` compile/run 分离、collection gate、安装后 wheel 真机 smoke。

**有条件采用：**

- PPU 当前的 `TLPPUSourceWrapper(TLCUDASourceWrapper)` 已经与 Ascend 采用同一复用模式，初版应优先保留，不必只为“目录纯度”迁到 target-local。需要逐项审查并保留对 HGGC launch、stream、error handling、dynamic smem、TMA/L2 CUDA-only host 逻辑和类型语义的覆盖；只有维护者明确要求重新划分 ownership 时才迁移。
- 公共 wrapper/libgen/cache dispatch 中可以增加 PPU 并列分支，但应集中、最小且有测试；长期是否抽象为注册接口属于后续架构改进，不是本 PR 盲目扩大重构的理由。
- target 能力可优先用属性表达。Ascend 的 `supports_kernel_status_return` 在公共 `split_host_device.cc` 中覆盖 device-type heuristic，比新增散落 target 特判更值得参考。

**不能借 Ascend 宣称已覆盖：**

- `TargetHasAsyncCopy`：当前主线只有 CUDA/ROCm 分支，Ascend 没有接入；PPU 只有复用公共 async-copy pipeline 语义时才应增加，并附公共 pipeline 测试。
- NVRTC/HGRTC：普通 Ascend 不使用 NVRTC，不能作为 HGRTC 复用或正确性的证据。
- 通用 multi-device autotune：Ascend 可复用普通 autotune，但 grouped/multi-device 并未形成通用模板，PPU 仍需独立验证。
- 自定义 `kDLPPU=19` 与外部 `kDLCUDA` tensor 的映射：Ascend 没有这类跨 device type ABI。

总体上，Ascend 用于参考**集成边界、可选依赖、执行复用和 CI**，不是替代 PPU 的调度语义参考。PPU 的 SIMT launch、`<<<>>>`、async copy、warp/GEMM lowering 仍应同时对照 CUDA/ROCm；不能把 Ascend AutoSchedule、AIC/AIV 或 DMA pipeline 机械套到 PPU。

## 3. 单 PR 的实施与整理方式

### 3.1 基线和冲突处理

1. 在 `/ppuswhome/daniu.ld/github/upstream/tilelang-for-sail` 的 `upstream/ppu-target` 上直接实施，保留分支已有 PPU backend、公共修复和测试。
2. 以本文的文件级清单审查并最终同步 tile-ai 最新主线，保留主线在 `v0.1.16` 后的修复；merge/rebase、commit 和 push 另行授权。
3. 不恢复主线已经删除的 `tilelang.carver` 依赖，不覆盖主线 CPU template、JIT race/eager lookup、NVRTC/wrapper 等后续改动。
4. `tilelang/jit/adapter/wrapper.py` 已确认存在文本冲突：主线 `TLCPUSourceWrapper` 有后续 CPU FP16/动态参数改动，必须手工合并，不能直接应用 PPU 整文件 diff。
5. 在 `tilelang/ppu/pipeline.py` 的 `PipelinePlanning` 前补入主线的 `DisablePipelineForIrregularLoop`，位置参考当前主线 `tilelang/rocm/pipeline.py`。
6. 每次 native 改动后使用对齐的 TVM submodule 重新构建，不能用旧 shared library 的结果代替当前分支验证。

### 3.2 同一 PR 内建议的提交顺序

| 顺序 | 提交单元 | 内容 |
| --- | --- | --- |
| 1 | 范围回退、ABI 与构建前置 | 固定 TVM/DLPack 依赖并规范受控 pre-patch、恢复默认后端/target/版本、回退 CUDA RNG 和 Z3 覆盖、确定 ACTLIZE 与执行 ABI |
| 2 | 目标无关的通用修复 | Layout、StorageRewrite、reduce batch buffer、Cython subbyte、TVM backport 等；每项附对应回归测试 |
| 3 | PPU 编译器主体 | PPU CMake opt-in、dialect、target/manifest、pipeline、native op、codegen、runtime、templates 和最小公共注册 |
| 4 | 执行与公共 ABI | `tvm_ffi`、Cython、host-mapped、output allocation、HGRTC、cache/autotune 接入 |
| 5 | 测试整理 | 公共回归、无硬件测试、PPU 硬件测试、marker/能力 gate、CI 自测 |
| 6 | CI、打包和文档 | 公共 host CI、可选 PPU CI、wheel/smoke、支持矩阵和安装/target 文档 |

这样仍是一个完整 PR，但公共 bugfix、PPU 集成和新执行后端可以分别评审、分别定位回归，避免把 3 万多行 backend 与公共行为变化混成一个 commit。

## 4. P0：合入前必须解决的阻断项

| 阻断项 | 当前位置 | 必须完成的改造 | 验证 |
| --- | --- | --- | --- |
| configure 时改写 TVM/DLPack | `cmake/load_tvm.cmake` | 保留 owner 允许的 pre-patch，但改为 checked-in standard patch + 小 helper；校验固定依赖 pin，preflight 后应用，重复 configure 幂等，unexpected/partial 状态 fail-fast；通用 backport 与 PPU ABI 分组 | 重复 configure 和 sdist 构建通过；submodule 仅包含 manifest 允许的预期 diff，无额外污染 |
| 私有设备 ABI | `kDLPPU=19`、`env_context.cc` patch、MakePackedAPI/binder/adapter | 明确 DLPack 编号是否正式稳定；统一 device、Torch `kDLCUDA` 映射、stream 和 direct-address 合约；删除散落的 magic number | 输入/输出 DLPack device、current stream、多设备、cache hit/export 一致 |
| PPU-only 默认构建 | `cmake/BackendOptions.cmake`、`pyproject.toml`、`version_provider.py` | 恢复主线平台默认；初版 `USE_PPU=OFF`；删除全局 pip 强制开关和默认 `+ppu` 后缀，专用发行策略留在 PPU 构建 profile | 无 SDK 默认构建不变；PPU ON/OFF、wheel 和版本矩阵通过 |
| CUDA RNG 回归 | `tilelang/cuda/language/random.py` | 默认恢复 `curandStatePhilox4_32_10_t`，移除 CUDA dialect 中的 `acrand` 默认值/允许项；PPU 继续使用自己的 `tilelang/ppu/language/random.py` | CUDA 默认 RNG 生成代码可编译，PPU RNG 测试不受影响 |
| 全局 Z3 budget | `src/transform/thread_storage_sync.cc` | 删除两处 `SetRLimit(30000)` 或改用现有 PassContext/analyzer 配置；不得覆盖用户 `arith.z3_rlimit` | 配置优先级测试及 CUDA/ROCm/PPU 同步回归 |
| HGRTC 执行正确性 | `tilelang/jit/adapter/hgrtc/`、`tilelang/contrib/hgrtc.py`、`hgcc.py` | 修复默认 stream、device/context、availability 和 arch normalization；未通过完整验证前不能声明可用 | 非默认 stream、多设备、多线程、fresh/cache、HGCC/HGRTC 编译组合 |
| 共享 CI 被破坏 | `.github/workflows/ci.yml` | 以主线 CI 为基恢复 CUDA/ROCm/Metal/CuTeDSL，不保留 `if: false` 和被削弱的旧 job | 路径过滤和 `ci:run-all` 下各后端 job 选择正确 |
| ACTLIZE 依赖不明确 | `.gitmodules`、`pyproject.toml`、`LICENSE`、`tilelang/env.py` | 确认公开依赖、许可证/NOTICE、wheel 再分发要求；避免非 PPU import 时无条件 warning | 无 ACTLIZE 的非 PPU import 无干扰，PPU wheel 内容完整 |

关于默认值需要区分“主线现状”和“PPU 合入策略”：Ascend 在 Linux 默认 `USE_ASCEND=ON`，但它依靠 always-safe source、无 CANN 的 source codegen、本地 ACL 声明和动态 stub 来保证无 SDK 构建/import；不能据此要求 PPU 立即默认 ON。PPU 初版默认 OFF 是在自定义 ABI 和 SDK stub 尚未解决前的保守选择。若后续达到同等的无 SDK 安全性，可再与维护者讨论 Ascend 风格 fat-wheel/default-ON，而不是通过全局 pip 开关和 `+ppu` 后缀实现。

### 4.1 TVM/DLPack 改动的具体处置

`cmake/load_tvm.cmake` 目前混合了四类问题，不能作为一个整体保留：

- `lld -> gold`：影响所有 target 的 linker workaround；应删除，或证明必要性后缩小到明确的工具链条件和平台。
- `kDLPPU`、device string、direct-address、stream redirect：属于跨项目 ABI，应进入固定依赖版本，而不是构建时字符串替换。
- loop-analysis zero-trip 修复：通用 TVM bugfix，附独立回归。
- IterMap 非正 divisor 修复：通用 TVM bugfix，附独立回归。

pre-patch 采用标准 `.patch` 文件和 `git apply --no-index`，同时支持 submodule 与无 `.git` 的 sdist。先对所有选中补丁执行 preflight，再应用；通过逐文件 before/after SHA256 识别未应用、完整已应用、部分应用和意外修改状态，禁止 force 或自动 reverse。对 sdist 中失效的文本 gitlink，apply 子进程使用临时 `GIT_DIR` 和显式 `GIT_WORK_TREE` 隔离仓库发现，不删除或改写原 `.git` 文件。补丁应用与 `USE_PPU` 开关解耦，stream redirect 由专用 compile definition 控制，避免切换 PPU/CUDA 配置后残留行为。`lld -> gold` 不随初版移植，除非有明确工具链证据和局部条件。

## 5. 公共代码逐项改造清单

### 5.1 通用 bugfix：与 PPU 注册分开提交和验证

| 文件 | 当前改动 | 风险与处置 | 必需测试 |
| --- | --- | --- | --- |
| `src/layout/layout.cc` | `OutputShape()` fallback 从 `max-min+1` 改为 `max+1` | 非零最小物理 index 仍需要 prefix 空间，逻辑合理；作为通用语义修复保留候选 | 非零 min 的 layout output/allocation 回归，证明不越界且不误缩小 |
| `src/transform/storage_rewrite.cc` | scalar index 的 modular coefficient 条件改为 `coeff % factor == 0` | 改变所有 target 可接受的 IR；保留候选，不依赖 PPU 测试单独证明 | scalar stride/storage shuffle，合法与非法系数边界 |
| `src/backend/common/op/reduce.h` | 单个 batch pack buffer 改为 `Array<Buffer>` | 与 PPU projection 是不同问题；在单独 commit 中保留并说明旧行为漏分配的场景 | 多 batch pack buffer 的 reduce，覆盖非 PPU target |
| `tilelang/jit/adapter/cython/adapter.py`、`cython_wrapper.pyx` | subbyte/FP4 logical shape、物理 byte shape、stride、output allocation 和动态符号处理 | 通用 Cython 行为变化；保留候选，不能只用 PPU FP4 结果背书 | packed 最后一维/非最后一维 stride、静态/动态 shape、输入和 callee-allocated output |
| `cmake/load_tvm.cmake` 中 TVM backport | loop constraint scope、IterMap divisor | 使用 checked-in common pre-patch 或固定包含修复的 TVM 依赖；不再用隐式字符串替换，分别记录上游来源和验证 | zero-trip loop、negative/zero divisor fallback |
| `src/transform/inject_pipeline.cc` | `unroll_loop` 时增加 `pragma_unroll_explicit=1` | 会真实展开循环，影响所有 target 的 IR、代码大小和编译时间；不是无害 hint | CUDA/ROCm/PPU pipeline prologue/epilogue、wait immediate、代码体积和编译时间 |
| `tilelang/jit/adapter/tvm_ffi.py` | cache hit 从 raw module 改为 `runtime.Executable(...)` | 改变所有 TVM-FFI target 的 JIT/export 返回语义；证明必要后才保留 | fresh/cache hit、`.jit()`、export、错误传播和返回类型一致 |
| `src/ascend/transform/parallel_to_pto_utils.h` | `Var()` 显式初始化 | 与 PPU 无直接关系；无编译/正确性证据则回退，避免无关改动 | 若保留，提供 Ascend 编译或回归证据 |

通用修复应“按行为分组”，不是为了拆 PR，而是让单 PR 的每个公共行为变化都有独立解释和回归证据。

### 5.2 必要的 PPU 集成钩子：默认路径必须不变

| 文件/文件组 | 处置 |
| --- | --- |
| `tilelang/__init__.py` | 保留正常包导入和 PPU manifest 注册；新增 fresh-process、无 SDK import 测试 |
| `tilelang/backend/target.py` | 删除公共函数中的 PPU-first 硬编码；通过 PPU 包注册 detector，并测试与 CUDA/ROCm 同时可用时的注册顺序。Ascend 实际先于 CUDA 导入/注册，首个命中并不等于无优先级；PPU CI 和示例仍显式指定 target |
| `src/backend/common/target_utils.cc/.h` | `TargetHasAsyncCopy` 等可增加 PPU，但当前主线该 helper 只有 CUDA/ROCm，Ascend 并未接入；只有复用公共 async-copy pipeline 语义时才增加 PPU，并附公共 pipeline 测试 |
| `src/op/logical.cc`、`src/op/math.cc` | PPU lowering 注册可保留；确认无 SDK 构建时注册和链接可用 |
| `tilelang/language/tir/exports.py`、`ir.pyi` | 使用现有 backend-only export/typing 分类；实现仍归 `tilelang.ppu.language` |
| `tilelang/transform/pass_config.py`、`src/ppu/op/builtin.cc` | PPU config 可保留，但尽量由 PPU 原生模块集中注册，避免公共层出现无 owner 的 key |
| `tilelang/engine/callback.py` | HGGC compiler callback 可保留；遵守 backend callback 边界，不增加 engine target 分派 |
| `tilelang/testing/__init__.py`、`testing/python/backend/test_tilelang_backend_module.py` | 保留 PPU backend 注册断言；test helper 改为主线 `Feature` compile/run 分离模式 |
| `tilelang/env.py` | ACTLIZE 改为 PPU 使用时的 lazy 初始化；非 PPU 用户不应收到无关 warning |
| `src/ppu/CMakeLists.txt` | 参考 Ascend 区分 always-safe target/helper 源和 backend-active 源；`USE_PPU=OFF` 不链接 SDK，ON 时通过 stub/动态加载避免硬依赖，或给出可操作错误 |
| `tilelang/layout/__init__.py`、`tilelang/layout/swizzle.py` | 通用 min-width 机制可保留；`make_ppu_swizzled_layout` 等 PPU-only facade 移到 PPU 命名空间 |

`src/ppu/CMakeLists.txt` 目前在 `USE_PPU=OFF` 时仍编译少量 target/helper 源。这不一定要机械删除，因为公共注册可能依赖它们；Ascend 的 `src/ascend/CMakeLists.txt` 也无条件编译 `target_utils.cc`、IR object 和 layout 注册。真正需要保证的是：这些源不含 SDK 依赖、其他 target 可构建、SDK codegen/runtime 不被误启用。

Ascend 的另一个可直接参考点是 `TILELANG_USE_ASCEND_STUBS`：stub 只链接动态加载设施，在首次使用时查找真实 ACL；禁用 stub 时才要求本机 CANN。PPU 可据此拆分 source codegen、runtime module 和 HGGC/HGRTC 动态加载，目标是无 SDK wheel 可 import、缺工具链时在实际使用点报错，而不是让所有 pip 构建都依赖 `/usr/local/PPU_SDK`。

### 5.3 Atomic scope：先定义公共 API 合约

涉及：

- `tilelang/language/atomic.py`
- `src/op/builtin.cc/.h`
- `src/transform/loop_vectorize.cc`、`vectorize_loop.cc`
- CUDA、HIP、Metal、CPU C、CuTeDSL codegen
- PPU codegen/templates 和共享/PPU 测试

当前新增 `block/device/system` 三种 scope，默认 `device`；block/system 使用 PPU scalar intrinsic，并附带 memory order 和 scope。改造要求：

1. 保持现有调用和默认 `device` 的 IR/codegen 行为兼容。
2. 明确 scope 与 `memory_order`、`return_prev`、dtype、scalar/vector、tile-region 的组合矩阵。
3. 如果 scope 仍只服务 PPU，优先把 PPU typed wrapper 和 PPU dtype/order 校验放入 `tilelang.ppu.language`，避免 `_validate_ppu_*` 留在 backend-neutral common API。
4. 如果保留为公共 API，公共层只定义 target-neutral 语义；所有 backend 必须一致地实现或给出可操作的 unsupported 诊断。当前 Ascend/WebGPU 缺少对应 guard，需要补齐能力边界。
5. 非 device scope 禁止错误 vectorize/hoist；默认 device atomics 不应被改变。
6. 更新 builtin 注释，当前部分注释仍只描述 device/block，与 system 实现不一致。

测试至少覆盖：旧 CUDA/ROCm 调用不变、PPU block/system 数值、非法 scope/order/dtype、`return_prev`、scalar/vector 边界，以及非 PPU backend 的明确拒绝。

### 5.4 Reduce、sync、parallel 和 layout

- `src/backend/common/op/reduce.h`：PPU subtraction-free projection 与 batch buffer 修复分离。给公共 helper 增加 `Target` 可以保留，但非 PPU 分支必须保持原公式并有回归。
- `src/transform/lower_thread_allreduce.cc`：PPU subword 使用独立 `tl.ppu.transform.LowerThreadAllreduce` 的方向合理；保持公共 FFI 默认值和 CUDA/ROCm/Metal 行为。
- `src/transform/merge_shared_memory_allocations.cc`：AIU load 的 alignment 分支只应作用于 PPU intrinsic，并补对齐/别名回归。
- `src/transform/thread_storage_sync.cc`：AIU async context 特判可保留；Z3 全局改动按 P0 处理。
- `src/op/parallel.cc`、`src/layout/layout.h`：最小 coalesced width 默认保持 1，只有 PPU copy 设置；测试默认 planner 不变和 PPU 最小宽度生效。
- `src/layout/layout.cc` 的 `tl.detect_swizzle_mode` 导出：说明公共 FFI 是否确有多 backend 用途；若只有 PPU cost model 使用，优先放到 PPU namespace。

### 5.5 Host-mapped、DLPack、JIT 和 wrapper

| 文件 | 当前职责 | 改造要求 |
| --- | --- | --- |
| `src/transform/make_packed_api.cc` | PPU host-mapped、current-device、allocator/output device 特判 | 可以采用 Ascend 式集中公共并列分支，但必须与 execution spec 一起审查；避免原 CUDA/Ascend 二选一 fallback 把 PPU 错送到 Ascend helper，并证明 output ABI 与 cache restore 一致 |
| `src/transform/tvm_ffi_binder.cc` | 允许 PPU 输入以 `kDLCUDA` 出现，处理 host-mapped pointer | 可仿照 CUDA/Ascend 的集中 mapped-pointer 分派，但 PPU 普通 tensor 还存在 actual/target device type 不一致；必须定义明确转换合约，不能只扩 whitelist 或落入 Ascend 分支 |
| `tilelang/engine/host_mapped.py`、`tilelang/language/annotations.py` | host-mapped 标记和目标白名单 | 保持通用 API，不为 PPU 添加无约束旁路；覆盖 nullable 和全 host 参数 |
| `tilelang/jit/adapter/tvm_ffi.py` | PPU raw stream、all-host-mapped、cache Executable | 参考 Ascend 使用 `target.get_target_device_type()`，删除 `tvm.device(19, ...)` magic number；但 PPU 不能复制只截获 12 号设备的 stream exchange，需验证真实 CUDA 共存、current stream、fresh/cache/export |
| `tilelang/jit/adapter/wrapper.py`、`libgen.py`、`utils.py` | `TLPPUSourceWrapper`、HGCC library、launch 和 fast-math | PPU 当前继承 CUDA wrapper 的方式与 Ascend 一致，优先保留该公共复用；逐项核对 launch/stream/error/dynamic-smem 及 TMA/L2 CUDA-only 逻辑。手工合并主线 CPU 改动，不恢复 carver |
| `tilelang/cache/__init__.py` | HGRTC 和 PPU artifact cache dispatch | 普通路径优先复用 generic cache；确有 source suffix/artifact layout 差异时，参考 Ascend 继承公共 cache 并按 resolved `BackendModule` 选择 map，避免按未解析 target 字符串分派 |
| `tilelang/jit/adapter/nvrtc/` | 抽取 launch render 供 HGRTC 复用，调整 companion 路径 | 保持 NVRTC 参数和 artifact 行为；只有真正 target-neutral 的逻辑才进入公共 helper |
| CUDA/HIP wrapper `_TYPE_MAP` | 新增 FP4 类型 | 作为公共类型支持单独验证，不因 PPU 需要就默认所有 backend 都支持 |
| `tilelang/autotuner/grouped_compile.py`、`tuner.py`、`param.py` | PPU multi-device、HGRTC artifact、公共类型 | 统一 execution-name dispatch；覆盖多设备、cache restore 和 companion 文件；删除未完成的 early-stop 状态 |

### 5.6 HGRTC：按新 execution backend 完整验收

HGRTC 不只是 PPU codegen 选项，还修改了：

- `tilelang/jit/__init__.py`、`tilelang/jit/kernel.py`
- `tilelang/cache/__init__.py`、`tilelang/cache/kernel_cache.py`
- `tilelang/autotuner/param.py`、`tuner.py`
- `tilelang/jit/adapter/__init__.py`

普通 Ascend 只声明共享 `tvm_ffi`/`cython`，没有 `AscendKernelAdapter`；主线中更接近 HGRTC 新执行模式的参考是 PTO：`PTOKernelAdapter` 同时接入 fresh compile、cache restore、wrapper/libgen 和 export。因此 HGRTC 不能用“普通 Ascend 也有公共 target 分支”来降低验收要求。

`tilelang/ppu/backend.py` 已有 `toolchain_stamp`，应保留并验证其覆盖 HGCC/HGRTC、SDK、arch 和编译选项；disk cache key 还应隔离 execution backend、target arch、ABI、编译选项和所需 companion artifacts。device ordinal/current stream 不应被错误烘焙进可复用编译 artifact，loaded module/context 应在 runtime 按设备管理。Ascend 的 binary cache key 同时包含 code、target arch、compile format、options 和 Bisheng/CANN toolchain，可作为直接测试模板。

当前已核实的阻断问题：

1. `hgrtc/adapter.py` 在未传 stream 时使用 `stream=0`，没有遵循 Torch current stream。
2. `hgrtc/libgen.py` 固定 `hgDeviceGet(..., 0)` 并保留 device 0 primary context，和多设备目标冲突。
3. `jit/adapter/hgrtc/__init__.py` 只检查 `bin/hgcc`，`tilelang/contrib/hgrtc.py` 则检查 `libhgrtc.so` 和 device headers，availability 合约不一致。
4. `hgcc.py` 要求 `ppu_15` 形式，却提示用户使用 `ppu0015`；HGRTC 又使用另一种拼写。
5. `have_mbarrier()` 永远返回 true，但 pipeline 又声称 pre-PPU1.5 会拒绝 mbarrier，能力检查自相矛盾。

单 PR 中应统一在 target normalizer 接受并规范化 arch alias，只在工具链边界转换；availability 必须覆盖实际编译和加载依赖；执行路径必须遵循调用方 current device/stream。若这些路径本 PR 不准备完成验证，应在**同一 PR 的整理过程中**裁剪未验证的 execution 声明和公共 dispatch，而不是保留“声明可用但实际不完整”的状态。

### 5.7 直接清理项

- 回退 `tilelang/backend/pass_pipeline/pipeline.py` 的纯空行变化。
- 删除 `tilelang/autotuner/tuner.py` 中只赋值、无读取者的 `_early_stop_*` 状态，或补全为真正功能；不得保留半成品。
- 无兼容性证据时回退 `pyproject.toml` 的全局 `cython<3.3`；若确有需要，统一 build/dev requirements 并补版本矩阵。
- 删除注释掉的旧 CMake 默认逻辑、临时分支触发器、调试日志和无关注释变化。
- PPU Edition README/CONTRIBUTING、fork branch strategy、本地工具 ignore 和私有版本策略不进入开源 PR。
- 统一 `ppu_10`/`ppu_15`/`ppu001`/`ppu0015` 的用户文档、错误信息和工具链转换。
- 不把 `make_ppu_swizzled_layout` 等 PPU-only 符号加入公共 `tilelang.layout` facade；减少 magic number 和无集中契约的散落 target 特判，但允许第 2.1 节所述集中、经测试的公共并列接入点。

### 5.8 当前 common 差异总账（2026-12-09）

为避免把分支年龄误算成 PPU 改造，本次使用两个口径：

- **PPU 功能口径**：`640fdcae`（fork 基点）到当前工作区，排除 `src/ppu/**`、`src/tl_templates/ppu/**`、`tilelang/ppu/**` 和 `tilelang/jit/adapter/hgrtc/**`。已跟踪的 common 生产代码共 63 个文件、`+1544/-171`：原生 24 文件、`+232/-56`；Python 35 文件、`+1277/-111`；构建 4 文件、`+35/-4`。另有未跟踪的 `cmake/apply_tvm_patches.py`、`cmake/patches/` 等新增文件，不包含在上述行数中。
- **目标主线口径**：直接对 `origin/main@577fa8be` 比较会看到 125 个 common 文件，其中混有主线后续删除/重构的旧 fork 文件。因此该数字只能用于 rebase 冲突审查，不能直接写成“PPU 修改了 125 个公共文件”。

| 类别 | 主要文件 | 实际行为 | 当前结论 |
| --- | --- | --- | --- |
| 通用 native bugfix | `src/layout/layout.cc`、`src/transform/storage_rewrite.cc` | 修正非零最小物理 index 的 OutputShape，以及 scalar stride 的 modular coefficient 判定 | 保留为独立公共修复；均有真实修复前失败和修复后回归 |
| TVM common backport | `cmake/patches/tvm/common/*.patch` | loop-analysis scope、IterMap 非正 divisor、int_set parametric bounds | IterMap/int_set 有真实红绿证据；loop-analysis 仍缺独立修复前失败，只能标注为待验证 backport |
| 通用 reduce buffer 修复 | `src/backend/common/op/reduce.h` 的 `batch_pack_buffers` | 每个 thread-step 保留并分配独立 pack buffer，不再复用未定义/不足的单个 buffer | 与 PPU projection 分开评审和提交；已有非 PPU compile-only 回归 |
| Scoped atomic 公共语义 | `src/op/builtin.cc/.h`、`loop_vectorize.cc`、`vectorize_loop.cc`、CPU/CUDA/CuTeDSL/HIP/Metal codegen、`tilelang/language/atomic.py` | builtin 接受可选 memory order/scope；非 device atomic 禁止错误 vectorize/hoist；未实现的 backend 明确拒绝 | 公共层只保留 target-neutral scope 合约，PPU dtype/order 校验已移到 PPU wrapper；共享 scoped-atomic 套件已覆盖 |
| 通用 planner/reducer 行为 | `src/layout/layout.h`、`src/op/parallel.cc`、`src/transform/inject_pipeline.cc`、`lower_thread_allreduce.cc`、reduce projection | 新增 min-coalesced-width hint；pipeline prologue/epilogue 强制显式 unroll；PPU subword allreduce 使用独立 FFI；PPU reduce 使用 subtraction-free projection | min-width 已有默认等价和 thread-layout floor 回归；PPU projection 已有双 arch/双 lane-width compile-only 正向回归。prologue/epilogue 在赋值前已 eager 展开，显式 unroll annotation 没有可观察 seam，不添加伪测试；真实数值执行仍需硬件 |
| PPU native 并列钩子 | `target_utils.cc/.h`、`logical.cc`、`math.cc`、`merge_shared_memory_allocations.cc`、`thread_storage_sync.cc` | async-copy capability、any/all/pow/infinity/round lowering、AIU load alignment 和 async-sync context | 可作为 Ascend 式集中接入保留；`tl.TargetHasAsyncCopy` 已增加双 PPU arch 正向和 LLVM 负向 host 回归，既有 PPU lowering 测试覆盖 AIU alignment/sync；仍需默认构建检查 |
| Host-mapped 与 DLPack ABI | `make_packed_api.cc`、`tvm_ffi_binder.cc`、`engine/host_mapped.py`、`language/annotations.py`、`jit/adapter/tvm_ffi.py` | PPU 使用内部 `kDLPPU`，输入/输出与 Torch 交换时兼容外部 `kDLCUDA`；增加 current-device、allocator anchor 和 mapped-pointer 分支 | **P0 高风险**，不是普通 whitelist 改动；19 号 ABI、`kDLCUDA` 映射、stream owner、真实 CUDA 共存和 output allocation 必须由 owner 确认并做硬件验证 |
| JIT、wrapper、cache 与 autotune | `tilelang/jit/**`、`tilelang/cache/**`、`tilelang/autotuner/**` | 增加 PPU wrapper/HGCC、HGRTC execution-name dispatch、artifact/cache/export/autotune 接线；NVRTC wrapper 另有行为等价的 launch-render 抽取 | 保留最小 execution 桥接，不在 compiler pass 增加 execution-name 分派；当前 HGRTC 已独立实现，NVRTC 等价重构不是本 PR 必需项。cache/export/autotune 和真实 Build/load/launch 尚未闭环 |
| 构建、工具链和注册 | 根 `CMakeLists.txt`、`BackendOptions.cmake`、`load_tvm.cmake`、`pyproject.toml`、`tilelang/__init__.py`、`engine/callback.py`、`env.py`、`contrib/hgcc.py`、`contrib/hgrtc.py`、`transform/pass_config.py` | PPU opt-in、source-only/runtime 分离、受控 TVM pre-patch、ACTLIZE 打包、HGCC/HGRTC callback 和 pass config 注册 | 默认 PPU OFF、无 SDK import/build 已验证；`contrib` 工具链可参照 Ascend `bisheng.py` 保留，但不能重新引入全局 PPU-only 默认 |
| 公共 Python surface 与测试支持 | `language/tir/exports.py`、`ir.pyi`、`layout/__init__.py`、`layout/swizzle.py`、`transform/pass_config.py`、`tilelang/testing/__init__.py`、`backend/README.md` | dialect typing/export、swizzle helper、PPU pass config、Feature/marker 和 backend registry 文档 | `make_ppu_swizzled_layout` 已迁至 `tilelang/ppu/layout.py`，公共 `ppu_aiu_load` stub 已删除，五组 PPU-only key 已迁至 `tilelang.ppu.PassConfigKey`；公共 `TL_PPU_COMPILER` 因共享 execution 使用保留 |

二次 Python 只读审查新增以下**合入前问题**。其中 1–3 已于 2026-12-10 在当前工作区修复并获得 host/mock 回归，4–6 仍待处理；这些结果均不等于真实硬件验证：

1. `tilelang/jit/adapter/tvm_ffi.py`：新增 `_call_ppu_with_torch_stream`，普通输出和 callee-allocated output 都在 PPU raw-stream context 内经过 `_call_on_device`，绑定 Torch current stream 并恢复调用方设备；mixed host-mapped 仍保持 current-device 合约。新增普通输出、`out_idx`/callee output、非当前设备、stream 绑定和恢复测试。
2. `tilelang/contrib/hgrtc.py`：分离 `log_size` 与 `binary_size`，检查 log size/get 和 HGBIN size/get 状态，destroy 失败使用 warning 避免覆盖原始编译异常。fake library 覆盖四类取数失败、不同 log/binary 长度和 destroy warning。
3. `tilelang/contrib/hgcc.py` 和 `tilelang/testing/__init__.py`：设备探测改为通过 PPU `Target.get_target_device_type()` 获取 native 注册值，不再使用 `getattr(..., "kDLPPU", 19)`；HGCC 复用同一个 device 对象读取 `exist` 和 `compute_version`。该方式不依赖 Python enum 是否额外暴露 `kDLPPU`。
4. PPU-only 公共 swizzle、TIR stub 和五组 pass-config 已完成命名空间收敛；NVRTC `__init__.py`、`wrapper.py`、`libgen.py` 已恢复 fork 基线，删除 HGRTC 不使用的 launch-render/companion-path 差异。`env.py` 死字符串和 CUDA RNG 纯格式差异仍是可选的低风险清理，不影响本轮执行正确性。
5. PPU grouped/multi-device 已补 grouped mode/fallback、设备去重和 direct/timeout worker device+current-stream mock 回归，并加入 source-only CI。真实两设备 worker、cache restore 和异常传播仍需硬件/集成测试，mock 不覆盖 primary-context 或跨设备 FFI。
6. `disable_pipeline_for_irregular_loop.py` 及其测试仍是未跟踪文件。它属于 mainline backport/同步内容，而不是 PPU 自有 common 功能；rebase 后若与 main 一致应从最终 diff 消失，但当前构造提交时必须确保文件和 import 不缺失。

以下差异属于**主线漂移，不应作为 PPU 功能重新提交**：旧 `tilelang/carver/**`、旧 CPU/C++ templates、`language/eager/builder.py`、Ascend VMI/Bisheng、CUDA/ROCm/Metal pipeline 和 macro generator 等。最终同步主线时必须保留目标 main 的实现，只叠加上面确认保留的 PPU/公共修复，不能用 fork 旧文件整体覆盖。

已经撤销或恢复的公共行为包括：PPU-first auto-detect、全局 `USE_PPU=ON`、默认 `+ppu` 版本后缀、CUDA 默认 `acrand`、ThreadSync 的全局 Z3 rlimit、无调用方证据的 cache-hit `Executable(...)` 包装、autotuner dead early-stop 字段和无 PPU 依据的 Ascend `Var()` 初始化。这些不应再出现在最终 PR 的有效公共 diff 中。

下一步 common 收敛顺序是：在真实 PPU 上复核已修复的 TVM-FFI/HGRTC、reduce 和 grouped/multi-device 路径并冻结 DLPack/stream ABI；补 loop-analysis 的有效红绿证据，显式 unroll 只有在存在可观察 IR seam 时才增加直接测试；可选清理 `env.py` 死字符串和 CUDA RNG 纯格式差异；最后在最新 main 上按“通用修复、native 接入、执行 ABI、HGRTC 桥接”组织同一 PR 内的逻辑提交。

## 6. CI 改造清单

### 6.1 先恢复主线，再增加 PPU

以目标主线 `.github/workflows/ci.yml` 为基，而不是在 PPU fork 的旧 CI 上继续修补：

1. 恢复共享 `tests` 和 CuTeDSL job，包括 `-m "not cutedsl"` 和 CuTeDSL 单测。
2. 复用主线 `dorny/paths-filter` 和动态 matrix，增加 `run-ppu`：common 改动触发相关后端，PPU-only 改动不必触发所有硬件。
3. 保留 `ci:run-all` 和 filter 失败时 fail-open 的全量保护。
4. 用 `RUNNER_TEMP` 隔离 `TMPDIR`、TileLang/Triton/TorchInductor cache；删除 `/tmp/tmp*.so` 等通配清理。
5. PPU 测试显式设置 `TILELANG_DEFAULT_TARGET=ppu` 或显式 target，不依赖公共 PPU 优先 auto-detect。
6. 普通 PR 运行 host checks 和最小设备 smoke；双板全量、长 GEMM sweep、performance 放到受控手动/nightly 矩阵。

主线 Ascend filter 也不能机械照抄：当前其他 backend 的过滤规则并未完整排除所有 `src/ascend/**`、`tilelang/ascend/**`。PPU 应把 `src/ppu`、`tilelang/ppu`、templates、tests、examples 和专用依赖全部纳入互斥规则，并用 workflow 自测验证 common/PPU-only/other-backend 三类路径的 matrix 选择。

### 6.2 内部基础设施不能直接复制到公共主线

当前 PPU workflow 绑定：

- `k8s-runner-group-cpu-thead`
- `download.t-head.cn` 内部镜像
- `ppu-sched` namespace、板型 selector
- `/nas_aisw`、`/wl_nas`、`/mnt/wl_nas`
- 内部 gerrit 配置和 `/usr/local/PPU_SDK`
- `t-head/ci-infra/cluster-run@main` 等未固定 action

公共 PR 不应让 tile-ai 的必需 CI 依赖这些资源。可采用：

- 非敏感配置使用 `vars.PPU_*`，凭据使用 secrets；未配置时明确跳过或只允许 `workflow_dispatch`。
- 内部 runner/NAS 保留在 PPU fork 的可选 workflow，公共主线只接收可复用的 host CI、测试和公开 smoke 合约。
- action/reusable workflow 固定完整 SHA，容器固定 digest；删除 `latest` 和 `@main`。
- 删除 `feature/ci-build-matrix`、`feature/ci-testing-dev` 等临时 push 触发器。
- 发布使用受保护 Environment/审批，与 PR 测试隔离；token 不拼入命令行 URL。
- 依赖使用 requirements/constraints，不在 job 中全局 `apt-get upgrade`、卸载 NVIDIA 包或混装不固定版本。

### 6.3 三个 workflow 的处置

| Workflow | 保留价值 | 必须改造 |
| --- | --- | --- |
| `ci.yml` 的 `ppu-tests` | wheel 构建、真机测试、双板覆盖 | 去除共享 CI 禁用和内部强依赖；接入路径过滤、标准 marker、公开 artifact、最小 PR 矩阵 |
| `tilelang-build-matrix.yml` | 固定 commit、全矩阵成功才发布、中性目录 import、真机 smoke | 移除内部发布绑定和临时触发；补 prepare-matrix 测试、sdist/wheel 内容检查、失败不发布验证 |
| `ppu-perf-regression-bot.yml` | 权限检查、冻结 base/head SHA、artifact 校验、独立 publisher，安全设计值得保留 | 去除内部硬编码和临时触发；保持不可信 PR 代码与评论权限隔离；补 NEW-only benchmark 等集成测试 |

性能脚本 `maint/scripts/ppu_run_regression.py`、`ppu_compare_regression.py` 和 allowlist 没有内部 NAS/镜像绑定，适合保留并通用化。性能回退当前是 report-only，正确性失败才阻塞，PR 描述中应明确该策略。

### 6.4 自定义 pytest runner：优先回到标准 pytest

`.github/scripts/test_tilelang.py` 当前存在：

- 静态忽略 `test_tilelang_transform_reorder_aiu_loads.py` 等测试。
- 只扫描 `testing/python` 子目录，不执行根目录的 `test_version_provider.py`、`test_ci_timeout_reporting.py`、`test_ppu_perf_regression.py`。
- 零测试时仍可成功，绕过主线零测试保护。
- 合并 JUnit 时删除 skipped testcase 并把 `skipped` 置零。
- 直接使用 runner 时，缺 skip 文件可 fail-open。
- CLI help 的默认 timeout 与实际值不一致。

优先使用主线已有的 pytest、xdist、pytest-timeout 和 `testing/conftest.py`。如果 PPU 确实需要“每 node 独立进程”来隔离设备崩溃，可以保留 runner，但必须让零收集/零执行失败、保留 skip、fail-closed、明确根目录收集契约，并让 runner 自测在 host PR CI 中真正执行。

### 6.5 用动态能力 gate 替代大规模静态 skip

两个板级 skip JSON 合计数千条，混有 backend 未编译、无设备、arch 不支持、陈旧断言和真实崩溃。改造为：

- `Feature("ppu", ...)` 分离 compile-time 与 run-time 检查，直接参考 `requires_ascend`；PPU 可进一步区分 native backend compiled、source-only codegen、vendor compiler 可用、device 可用四种能力。
- 注册 `ppu` pytest marker，支持 `-m ppu` / `-m "not ppu"`。
- 参考 `testing/ascend/conftest.py` 增加 collection 级 backend gate，避免 import-scope 错误。
- source-only lowering/codegen 在无设备环境运行；设备数值测试才要求硬件。
- 真实未修复问题使用带 issue、arch 条件和严格 xfail 的最小 quarantine，定期清理。
- 删除已经修复的 dialect skip 和其他陈旧条目，不再永久隐藏测试。

## 7. 测试整理与验证矩阵

### 7.1 现有测试的保留和清理

| 类别 | 处置 |
| --- | --- |
| `testing/python/ppu/` 下约 78 个新增文件 | 主体保留，覆盖 cache/codegen/JIT/GEMM/layout/language/math/transform；统一 host/device gate |
| PPU 目录外的 AIU/LDSM/PPU kernel 和 transform 测试 | 移入 `testing/python/ppu/kernel/` 或 `ppu/transform/`，避免普通全量 pytest 误执行 |
| 共享与 PPU atomic-scope 测试 | 参数化 dialect，删除 300 多行近乎复制的测试，保留 PPU 特有断言 |
| 共享与 PPU dialect 测试 | 共享文件已有相同断言时删除重复副本 |
| `test_tilelang_issue_1734.py` | 回退纯注释噪声 |
| `test_tilelang_issue_2554.py`、reduce 中 CUDA-gated PPU 分支 | 恢复原 target 语义；PPU 覆盖使用独立显式 PPU 测试 |
| atomic dtype-mismatch helper | 增加真正的 `test_*` 入口，否则删除死覆盖 |
| warp reduce 新输入 | 通用覆盖可保留，但评估参数扩大带来的 CI 时间 |
| layout output shape、Cython subbyte、IterMap、scalar stride 等通用测试 | 保留并与对应公共修复放在同一提交 |
| `test_ci_timeout_reporting.py`、`test_ppu_perf_regression.py` | 加入每个 PR 的 host CI；修正陈旧 trigger 断言和开发者本机 Qoder 路径 fallback |
| `test_version_provider.py` | 修正当前 `+ppu.1.0.0` 与旧断言的失配；环境清理覆盖 `USE_PPU`、`NO_TOOLCHAIN_VERSION` 等变量 |

### 7.2 必跑验证矩阵

| 环境 | 必跑内容 | 目的 |
| --- | --- | --- |
| 无 PPU SDK、无 PPU 设备 | fresh import、target normalization、manifest、 dialect IR、PPU source-only lowering/codegen、非 PPU backend 注册测试 | 证明新增后端不破坏普通用户，并尽可能提供硬件无关覆盖 |
| 默认构建 / `USE_PPU=OFF` | 现有默认 backend configure/build、无 PPU SDK 链接、公共 host 测试 | 防止 PPU-only 默认和 SDK 依赖泄漏 |
| PPU ON + fake/真实 SDK | source 选择、include/lib、运行时链接、缺依赖诊断、重复 configure | 验证 backend-local CMake 和可选依赖策略 |
| 公共通用回归 | Layout、StorageRewrite、reduce、pipeline、Cython、TVM-FFI cache/export、CUDA RNG | 证明公共行为变化有独立证据 |
| PPU 单设备 | `tvm_ffi`、Cython、HGRTC 的 Build/load/launch、current stream、数值正确性、cache fresh/hit | 验证所有声明的 execution backend，而不只是 source codegen |
| PPU 多设备/多线程 | device index、primary context、Torch stream、autotune worker | 覆盖 HGRTC 和 multi-device 风险 |
| ZW-M890P、OAM-810E | 至少各一条 wheel smoke 和核心数值测试；长测试可 nightly | 验证板型差异和安装后的 wheel，而非源码树 shadow |
| 其他 target | 主线 CUDA/ROCm/Metal/CuTeDSL/Ascend 相关 CI | 防止公共 atomic、reduce、sync、JIT、codegen guard 回归 |
| CI/发布自测 | runner、report、matrix、performance、artifact 校验、失败不发布 | 确保 CI 自身可信 |

### 7.3 提交前检查

以下为实施阶段的最低检查，具体命令以目标主线当时版本为准：

```bash
git diff --check
bash format.sh --files <changed-file>...
python -m pytest testing/python/backend/test_tilelang_backend_module.py -x
python -m pytest testing/python/target/ -x
python -m pytest testing/python/test_version_provider.py -x
python -m pytest testing/python/test_ci_timeout_reporting.py -x
python -m pytest testing/python/test_ppu_perf_regression.py -x
python -m pytest testing/python/ppu/ -x
```

还需按改动范围运行公共 JIT/Cython、layout、transform、CUDA/ROCm 测试和 PPU wheel smoke。不能将“focused test 通过”写成“全套测试通过”；未运行的硬件和 toolchain 必须在 PR 中明确标注。

## 8. 打包、文档和 PR 描述

### 8.1 打包

- 恢复默认 backend 和版本策略；PPU wheel 通过专用构建 profile 显式设置 `USE_PPU`、`PPU_SDK` 等。
- 检查 cibuildwheel 的环境传递，不依赖本机环境意外继承。
- sdist/wheel 内容检查覆盖 ACTLIZE、PPU native library、templates、runtime 和 HGRTC companion 文件。
- 在中性目录 import 安装后的 wheel，并断言 `tilelang.__file__` 不指向源码树。
- 不再于 CI 运行时 `sed testing/conftest.py` 来修正 import 顺序。

Ascend 主线采用单一 fat wheel：Python backend/templates 随 wheel 发布，ACL 通过 stub 懒加载，不强制依赖 `torch_npu`，也不使用默认 `+ascend` 版本后缀。PPU 在 stub 成熟后可参考这一分发方式；在此之前保留显式 PPU 构建 profile 更安全。Ascend 的安装后 NPU wheel smoke 也不是每个普通 PR 都运行，PPU 应区分普通 PR host gate、受控硬件 smoke 和发布前完整矩阵。

### 8.2 需要同步更新的主线文档

- `tilelang/backend/README.md`：registered backend 表。
- `docs/get_started/targets.md`：`ppu` target、arch、alias、auto 行为。
- `docs/get_started/Installation.md`：`USE_PPU`、SDK、无硬件/source-only 构建和运行依赖。
- `README.md`：支持级别和平台矩阵，初版建议明确标为 Experimental，而非默认 Supported。
- 建议新增 `tilelang/ppu/README.md`：dialect import、执行后端、HGCC/HGRTC、板型、支持和不支持能力、示例。
- ACTLIZE/TVM/DLPack 的许可证、NOTICE 和公开依赖说明。

### 8.3 单 PR 描述必须说明

1. **Problem**：为什么增加 PPU target，以及为什么需要公共 ABI/atomic/execution 改动。
2. **Approach**：四个 target-backend 层、复用的公共组件、执行后端与设备 ABI。
3. **Scope / tradeoffs**：单 PR 包含的公共修复、默认行为不变保证、内部 CI 不进入公共门禁的边界。
4. **Support matrix**：板型、arch、dtype、tile ops、execution backend、source-only 和明确不支持项。
5. **Validation**：逐项列出实际通过的 host、build、其他 target、PPU 硬件、cache/export/autotune 和 CI 自测。
6. **Known limitations**：未验证环境、report-only 性能门禁、SDK/ACTLIZE 限制和后续工作。

## 9. 优先级检查表

### P0：开始主线 rebase 前或合入前必须完成

- [ ] 确定 `kDLPPU`、Torch device 和 stream 的正式 ABI 合约。
- [ ] 将 configure-time TVM/DLPack 改写收敛为固定依赖上的受控 pre-patch，验证幂等、sdist 和预期 diff 审计。
- [ ] 恢复默认构建、默认 target 探测和版本行为。
- [ ] 回退 CUDA RNG 默认值和公共 Z3 硬编码。
- [ ] 修复或裁剪 HGRTC 的 stream/device/context/availability/arch 问题。
- [ ] 确认 ACTLIZE 公开依赖、许可证和 wheel 策略。
- [ ] 恢复主线共享 CI，移除内部资源对公共必需 job 的硬依赖。

### P1：完整 PPU PR 必需

- [ ] 所有公共 bugfix 有独立回归，且与 PPU 注册逻辑分提交。
- [ ] Atomic scope、host-mapped、output ABI 和 Cython subbyte 有跨 backend 合约与测试。
- [ ] PPU pipeline 同步 `DisablePipelineForIrregularLoop` 等主线后续修复。
- [ ] 三条 execution 路径均验证，或裁剪未验证声明。
- [ ] PPU 测试完成迁移、去重、动态能力 gate；runner 不再隐藏测试或 skip。
- [ ] 无 SDK import/build/source-only 测试进入公共 host CI。
- [ ] 文档、支持矩阵、打包内容和 wheel smoke 完整。

### P2：同一 PR 中应完成的低风险清理

- [ ] 删除空行、无关注释、临时触发器、dead early-stop 状态和调试代码。
- [ ] 统一 arch 名称、错误信息、capability helper 和 support 文档。
- [ ] 避免 PPU-only API 泄漏到公共 facade，减少 magic number 和无集中契约的散落 target 特判；保留必要的 Ascend 式公共并列接入点。
- [ ] 清理重复/陈旧 skip、无效 helper 和本机路径 fallback。

## 10. 仍需维护者或 PPU owner 决策的问题

1. `19` 是否是可公开、稳定的 DLPack PPU device type，归属哪个上游版本？
2. Torch PPU tensor 以 `kDLCUDA` 暴露是长期 ABI 还是过渡兼容？stream/device 映射的唯一 owner 是哪一层？
3. ACTLIZE 应作为 submodule、外部 SDK 还是可选依赖发布，许可证和再分发要求是什么？
4. 初版是否声明 `tvm_ffi`、`hgrtc`、`cython` 全部可用；每条路径的支持级别和验证证据是什么？
5. tile-ai 是否有可公开调用的 PPU runner；没有时，哪些 PPU 硬件检查由 fork/nightly 承担？
6. 自定义进程隔离 runner 是否仍有必要；若保留，谁维护其 pytest/JUnit 兼容语义？
7. 初版支持矩阵是否包含所有高级 GEMM/AIU/sparse/block-scaled 能力；不支持项如何在 lowering 早期报错？
8. PPU 达到 Ascend 同等的无 SDK build/import 和 stub 能力后，仍保持默认 OFF，还是采用 Linux 默认 ON/fat-wheel；由谁在何时重新评估？

## 11. 本次审计边界

本文基于上述两个本地 commit 的静态 Git/源码审计，并额外核对了目标主线 `58ebb24c` 中 Ascend 与 CUDA 的 target、pipeline、wrapper/libgen、DLPack/stream、cache、CMake 和测试集成。审计阶段未运行构建、测试或 PPU/Ascend 硬件，也未展开审查 TVM 和 ACTLIZE 的全部内部实现；实施后的构建与验证结果见第 12 节。文中的行级现状以 `ebb3daff` 和上述目标主线 commit 为准；实际实施时需要对最新目标主线重新运行 `git diff --check`、构建和验证矩阵。

## 12. 实施进展（2026-12-08 至 2026-12-09）

- 前期曾在 `/ppuswhome/daniu.ld/open-source/tilelang` 创建 `ppu-target-upstream` 验证公共修复，基线为 `origin/main@577fa8be`。用户再次明确后，已切回并继续基于本仓库 `upstream/ppu-target` 实施；另一个分支仅作验证参考，不再继续修改。2026-12-10 经用户授权创建本地 checkpoint，并 rebase 到最新 `origin/dev`；未由助手执行 push。
- M1 已完成 Layout OutputShape 与 StorageRewrite 修复，均获得真实修复前失败；修复后及相关回归为 `109 passed, 9 skipped`。
- 受控 pre-patch 已接入 `cmake/load_tvm.cmake`：checked-in patch、manifest、固定依赖 pin、逐文件前后 SHA256、preflight、重复 configure no-op、unexpected/partial fail-fast。
- 当前保留 IterMap 非正 divisor、int_set parametric bounds 和 PPU ABI/stream 补丁。loop-analysis backport 在对照主线暂未构造出可信修复前失败，但它是 PPU 分支原有行为，已在当前分支转换为独立受控 patch 保留，后续用 PPU 实际场景继续评估。
- int_set 与 IterMap 均有真实修复前失败；最终 M1/M2 聚焦组合为 `186 passed, 8 skipped`，hash 版 patch helper 另有 `5 passed`。
- PPU-only 会启用 stream redirect compile definition；PPU OFF 和 PPU+CUDA 均不启用。真实无 `.git` 文件树已验证 fresh apply 和第二次 no-op，文件内容与预期 post hash 一致。
- 完整 Layout 套件存在无可用 target 的环境失败，backend 套件存在无 CUDA arch/device 的环境失败；这些不计为修复通过或回归证据。当前未运行 PPU/CUDA/ROCm/Ascend 硬件测试。
- `upstream/ppu-target` 已完成受控 pre-patch 接入和 native 构建，6 个 patch（含原有 loop backport）均可重复 configure no-op；patch helper 为 `5 passed`。
- 当前分支 Cython 完整文件为 `29 passed, 3 skipped`，int_set/IterMap 为 `76 passed`；PPU backend 注册与 callback 为 `3 passed`。裸 `target="ppu"` 的注册测试已改为显式 `ppu_15`，不再依赖硬件探测。
- PPU 工具链 dispatch/cache-stamp 为 `7 passed`，dialect host 测试为 `3 passed`，GEMM source-only codegen 为 `1 passed`。pipeline unroll 的候选测试因新旧实现都直接展开语句、没有可检查 loop，已判为无效并移除，未将其计为验证证据。
- 已补入主线的 `DisablePipelineForIrregularLoop`，放在 PPU `PipelinePlanning` 前；公共 irregular-loop host 回归为 `5 passed`，PPU prologue 的 break-loop source-only 检查也已通过。
- 已找到并验证 reduce batch buffer 的非 PPU 复现：自定义分段 layout + `float16 batch=4` 在旧实现中因 `dst_pack` 未定义而失败于 `MakePackedAPI`；PPU 分支新实现会生成两个独立 pack buffer。对应 compile-only 回归为 `1 passed`，并显式断言多个 `run_batch` 和至少两个 pack buffer。
- TVM-FFI cache-hit 的 `runtime.Executable(...)` 包装未找到必要调用方，已恢复为主线 `runtime.load_module(...)`，避免无证据地改变公共 cache/export 行为；raw-stream device type 也改为从 target 获取，不再硬编码 19。现有 executable/cache 测试为 `14 passed`。
- CUDA 默认 RNG 已恢复为 `curandStatePhilox4_32_10_t`，并移除 CUDA dialect 中的 `acrand` 默认/允许项；新增 source-only codegen 回归为 `1 passed`，PPU 自己的 `acrand` 实现不变。
- ThreadSync 两处 `SetRLimit(30000)` 已删除，恢复公共 `arith.z3_rlimit` 配置优先级；ThreadSync 回归为 `48 passed, 50 skipped`，PPU GEMM source-only 复测仍通过。
- 公共 auto-detect 已删除 PPU-first 特判，恢复注册顺序；新增“先注册非 PPU detector 时不得被 PPU 抢占”的回归，3 个 detector 测试均通过。
- PPU arch 已集中规范化，dict 和 `Target` 均支持 `ppu_10`、`ppu001`、`ppu_15`、`ppu0015` 及现有后缀形式；HGCC compute-version 同步复用。`have_mbarrier()` 已按 arch 返回真实能力，相关 8 个测试全部通过。
- 已清理无 PPU 依据的 Ascend `Var()` 初始化、公共 pipeline 空行和 autotuner 无读取者的 `_early_stop_*` 状态；profiler 公共回归为 `29 passed, 2 skipped`。
- 默认构建已恢复平台规则，`USE_PPU` 默认 OFF；删除 pip 全局 `USE_PPU=ON`、`cython<3.3` 和默认 `+ppu` 版本后缀。版本提供器为 `3 passed`，默认 configure 已确认 CUDA/ROCm/Ascend 按平台开启、PPU 关闭。
- 非 PPU import 不再因缺少 ACTLIZE 收到 warning；PPU 路径查找行为不变。
- PPU source-only codegen 已与 HGGC runtime 拆分：`USE_PPU=ON` 且无 SDK 时不再编译/链接 runtime，source-only 构建和 GEMM codegen 均通过；显式无效 SDK 路径会给出明确 configure 错误。
- HGRTC availability 现在同时要求 hgcc 和 `libhggc.so`；adapter 使用 current device/stream，device 变化时卸载并重新加载对应 module/kernel handles，生成的 launcher 按设备加锁管理 primary context。availability/device/stream/module-reload 和 launcher 语法测试为 `4 passed`，真实多设备/多线程硬件验证尚未运行。
- Atomic scope 已新增 `tilelang.ppu.language.atomic` typed wrappers，PPU dtype/order 限制从 common 下沉；common 只保留通用 scope/memory-order 语义。完整 scoped-atomic 套件为 `387 passed, 48 skipped`，覆盖其他 backend 的一致拒绝、dtype/order、vectorization 和 `use_tma` 错误契约。
- PPU 测试能力判断已迁移到 `Feature`：compile-time 检查 source-only codegen，run-time 检查真实设备，并加入 `ppu` marker 和 collection gate。compile-only 无设备测试已实际执行，dialect 相关共 `4 passed`。
- 共享 CI 已恢复为开源主线版本，并新增 `ppu-source-only` job：无 SDK 构建、target/backend/dialect/atomic/codegen 测试，其他 backend 过滤规则排除 PPU-only 路径。CI YAML 和结构自测为 `7 passed`，公共必需路径不再依赖内部 runner/NAS。
- 完整 PPU 性能 CI 自测为 `127 passed, 25 skipped`，timeout/JUnit 自测为 `5 passed`；已同步当前触发器和 `ppu-source-only` job 断言，不再要求旧的内部 `ppu-tests` job。
- 已删除重复的 PPU dialect 文件，并将 PPU atomic 文件裁剪为仅保留独有的 runtime min/max、addx4 用例；共享 atomic/dialect 断言不再双份维护。
- 自定义 runner 已移除 AIU 静态 collect-ignore，纳入根目录 CI/version 自测，零收集返回失败，缺 skip 文件在 CI 中 fail-closed，JUnit 保留 skipped testcase/count 和 partial skip 列表；新增回归后 `test_ci_timeout_reporting.py` 为 `11 passed`。
- 已删除 build matrix 的临时 push 分支触发；perf bot 移除 `push`/`workflow_dispatch` 触发器，仅保留 `@ppu-regression` 评论触发，避免在默认分支 cache 可写上下文执行 PR head 代码；内部 `cluster-run` 和 publish reusable workflow 固定到 `40165c945cba33ac7b16b41c4485fe53b68f581f`，远程 Git 认证不再把 token 拼进 URL。性能 CI 全套自测仍为 `127 passed, 25 skipped`，build matrix 安全自测为 `3 passed`。
- 已补齐 PPU backend registry、target/arch、安装/source-only 构建和 PPU 指南文档，README 与 CONTRIBUTING 恢复主线版本，支持级别标为 Experimental；ACTLIZE 的 BSD-3/MIT 完整许可文本已加入 `THIRDPARTYNOTICES.txt`。
- 2026-12-09 完成 sdist gitlink 收尾：patch helper 在 apply 子进程中使用临时 `GIT_DIR` 和显式 `GIT_WORK_TREE`，避免文本形式但失效的 submodule `.git` 文件重定向仓库发现；不会删除或改写该文件。覆盖 fresh apply、幂等、preflight、partial/unexpected content 和 gitlink 的回归为 `6 passed`。
- pre-commit 的 trailing-whitespace/EOF fixer 已排除 `cmake/patches/**/*.patch`，防止统一 diff 被自动改写；所有变更及新增文件的 pre-commit 检查通过。sdist exclude 增加 `build/**`，最终归档不再混入本地构建或验证目录。
- 最终 sdist 的必需文件已与工作区逐字节核对，干净解压后的 source-only configure 成功，6 个 patch 均识别为已应用；另一份相同 native 源码的解压树完成 `724/724` 编译和链接，生成 `libtilelang.so`、TVM/TVM-FFI 库，实际 import 与 PPU dialect/codegen smoke 为 `9 passed`。
- 收尾验证中，CI/performance/version 自测为 `144 passed, 25 skipped`；按公共 `ppu-source-only` job 原始命令执行的三组测试合计 `412 passed, 48 skipped`；`git diff --check` 通过。完整 backend 文件另有 2 个既有裸 CUDA target 用例因无 GPU、无法探测 arch 而失败，不计为 PPU 回归。
- 2026-12-09 完成 common 二次总账：按 fork 基点隔离出 63 个已跟踪生产文件，并区分通用修复、必要并列接入、PPU-only facade 和主线漂移。复核新发现 TVM-FFI callee-output stream/device 恢复缺口、HGRTC HGBIN 状态检查缺失、两处 device-19 fallback 及若干可删减公共差异；这些已列入第 5.8 节，尚未计为修复完成。
- 2026-12-10 本地 checkpoint `bcc02f25` 已 rebase 到 `origin/dev@e114a917`，新提交为 `65ca3399`。CI 冲突保留 dev 的 PPU 硬件 job 与 NAS 只读修复，并叠加公共 source-only job；合并回归为 `141 passed, 25 skipped`，native 增量重建通过。线上更新需要后续显式授权的 `push --force-with-lease`。
- 2026-12-10 修复第 5.8 节问题 1–3：TVM-FFI 两条 PPU 输出路径统一 current-stream/device 恢复，HGRTC 完整检查 log/HGBIN 提取状态并独立 binary size，设备探测复用 native Target device type。新增执行合约共 `13 passed`；与现有 executable/完整 target 文件组合为 `49 passed`；最终公共 source-only CI 为 `421 passed, 48 skipped`。
- 2026-12-10 完成 PPU-only 公共 facade 收敛：swizzle 与五组 pass config 移入 `tilelang.ppu`，公共 `ppu_aiu_load` stub 删除，三个 NVRTC 文件恢复 fork 基线。PPU namespace/SWZL/N8 回归为 `206 passed, 8 skipped`，NVRTC 为 `9 passed, 24 skipped`；新增 min-width、async-copy、reduce projection 聚焦回归为 `7 passed`，autotune 文件为 `6 passed`，新增 CI 选择命令实测 `9 passed`。最终公共 source-only CI 为 `434 passed, 48 skipped`，CI 自测为 `141 passed, 25 skipped`。本轮未 commit 或 push。
- 仍未执行真实 PPU 单/多设备、多线程、cache/export/autotune、wheel smoke 或内部 runner/NAS 验证；当前 HGRTC device/stream/context 结论仅由 mock 和 source-only 测试支持，不能在 PR 中声明为硬件验证通过。
