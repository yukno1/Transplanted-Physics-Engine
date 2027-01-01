# AGENTS.md — Havok Physics 2021.2 → Rust 迁移工程

本文件是主 agent在本仓库工作的**强制协作规范**。

## 项目速览

- 单 crate Rust 工程：`proton-engine`（lib 名 `proton`），`edition = "2024"`，`rust-version = "1.85"`，`publish = false`。
- 源码位于 `src/base_*`（基础库）与 `src/phys_*`（物理运行时），门面在 `src/lib.rs`、`src/convert.rs`；集成测试在 `tests/`，基准在 `benches/simulation.rs`，计划与评审记录在 `docs/`。
- 原始 C++ SDK 在同级 `../original/`（不纳入 git，只读参考）；`README.md` 第 7 节为构建与仓库约定，第 8 节为阶段状态。
- 唯一外部依赖为 `glam 0.34.3`；数学层依赖 glam（x86_64 上内部 SSE2），仅经基准证明且过 `glam_parity` 位级门的局部热点可优化。

## 强制工作流（按序执行，不可跳过）

主 agent 只负责编排、汇总与最终交付；调研、实现与审查均由子 agent 承担。每一阶段的输出作为下一阶段的输入。

### 阶段 1：项目调研（Research）

收到用户指令后，**先派出 1 个 Explorer 子 agent**（只读；复杂指令可并行多个，但必须按目录/主题划分边界），并遵循 [.codebuddy/agents/PLANNER.md](.codebuddy/agents/PLANNER.md) 的约束（声明使用 `oil-explore` 与 `oil-plan` 技能），基于指令摸清现状：

- 定位涉及模块、公共 API、调用链、上下游依赖与既有测试/文档/计划（`docs/`、`README.md`）。
- 如涉及对照 C++ 行为，只读查阅 `../original/` 对应实现并给出文件路径与关键符号。
- 输出：`现状结论 + 相关文件清单 + 风险与约束 + 建议的任务拆分边界`。

调研阶段**禁止修改任何文件**；主 agent 在确认调研结论后才进入阶段 2。

### 阶段 2：任务拆分（Decompose）

主 agent 依据调研结果（可继续派发 planner 子 agent 按 [.codebuddy/agents/PLANNER.md](.codebuddy/agents/PLANNER.md) 产出方案与任务清单）把指令拆成若干互不重叠、可独立验收的任务，形成任务清单（任务编号、目标、涉及文件、依赖顺序、验收标准、验证命令、禁改范围）。

拆分规则：

- 按模块/文件边界或独立功能切面切分，避免多个子 agent 同时编辑同一文件；确有依赖时串行执行。
- 每个任务须自带可验证的完成条件（编译、单测/集成测试、golden trace 或文档更新）。
- 新增或修改行为时一并列出需同步更新的测试与文档；不确定处记录为假设，不擅自扩范围。

### 阶段 3：任务分发与执行（Dispatch）

将任务分发给 **1 个或多个实现子 agent**，并行任务必须文件边界互斥；每个子 agent 的派单须包含：任务目标、调研结论摘要、允许/禁止修改的文件、验收标准与验证命令。

实现子 agent 要求：

- 遵循仓库既有代码风格与模块分层，不引入新外部依赖；不改动无关文件。
- 保持确定性：不得启用 fast-math、FMA contraction、浮点重结合等改变数值顺序的优化；默认路径与 `GOLDEN_TRACE_30`、`glam_parity` 逐位不变，除非指令明确要求改变且已标注。
- 完成后报告改动文件、验证命令及结果、遗留风险；不得自行宣称任务完成而跳过验证。

主 agent 汇总所有实现结果，统一执行全量验证（见下节），整理出最终 diff 与交付说明，再进入阶段 4。

### 阶段 4：独立审查（Review）

汇总结果后，**必须派出独立的 reviewer 子 agent**（不得由任一实现子 agent 兼任，只读审查），并严格遵循 [.codebuddy/agents/REVIEWER.md](.codebuddy/agents/REVIEWER.md) 的约束（声明使用 `oil-code-review` 技能）：

- 核对变更与原始指令、阶段 2 任务清单是否闭环，有无漏项或越界改动。
- 检查业务正确性、确定性与位数兼容、错误处理、并发/生命周期安全、测试覆盖与质量、重复实现与死代码、文件膨胀及文档同步。
- 按风险等级（阻塞 / 重要 / 建议）给出逐条结论，附文件与行号；明确给出「通过 / 需修改后复审」结论。

若 reviewer 提出阻塞或重要问题，主 agent 将问题作为新任务按阶段 3 派发修复，修复后**再次派出独立 reviewer 复审**，直至无阻塞项方可交付。

## 验证命令（仓库根目录执行）

```powershell
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test -j 1   # 并行链接会触发 LNK1102，必须限制为 1 个 job
cargo build --release
$env:RUSTDOCFLAGS='-D warnings'; cargo doc --no-deps
cargo bench --bench simulation -- --quick
```

- 仅对触及文件做格式化修复，不整仓重排未改动文件。
- 涉及数值/调度/优化改动时，必须确认 `tests/determinism.rs`、`tests/glam_parity.rs` 与 1/4 线程逐位一致测试通过。
- 本仓库无 CI，上述检查由本地或外部流水线执行；未在报告中如实说明失败或跳过项即视为未完成。

## 通用约束

- 保留 `Cargo.lock` 与 `publish = false`；源码衍生自专有 Havok SDK，不发布到 crates.io。
- `../original/` 与 `target/` 不纳入 git；不得向 `../original/` 写入。
- 不删除 `.codebuddy/` 与 `.claude/` 下的项目数据。
- 阶段产物（调研结论、任务清单、审查结论）在对话中留痕；重大方案或评审结论可写入 `docs/` 与既有文档保持一致的命名风格。
