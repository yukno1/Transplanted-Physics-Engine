# P4b 代码审查报告

## 结论：NEEDS_CHANGES

**审查对象**：提交 `adbf2f1`（P4b）对比 `HEAD~1`，11 个文件，+3307 / -35 行。
**审查方式**：独立只读深审；5 个干净上下文 agent 分片审查（internal 数学 / linear+angular / stable+iterate / 跟踪文件+方案范围 / 跨文件测试+鲁棒性），主线程逐条回读核验 Must Fix。审查过程未修改任何文件。

**亲测快测**：`cargo test -j 1 --lib constraint_atom`（仅 lib 的 `constraint_atom` 范围，未跑全量）

```text
test result: ok. 477 passed; 0 failed; 0 ignored; 0 measured; 763 filtered out; finished in 0.12s
EXIT=0
```

---

## 阻塞问题（Must Fix）

### 1. flip 语义错误：交换了物理 body 引用

- **位置**：`src/phys_solver/constraint_atom/solver/iterate.rs:10-17, 128-139`
- **依据**：SDK 中 `bodyASolverIndex` 是 motion A 在其 cell 内的局部 solver id；flip 只选择 velocity stream 基址（`solverVel[flipped] + index`），物理 body 身份不变（`hknpConstraintAtomSolver.cpp:205-211`、`hknpConstraintAtomSolverSetup.cpp:550-558`、`hknpMotionManager.cpp:147`）。
- **问题**：Rust 的 `instance.body_a/body_b` 已是全局索引且 header 索引等于它；单缓冲模型下 flip 应为 no-op。当前代码在 `header.is_link_flipped()` 时交换 `(body_b, body_a)`，会把 schema 的 A 侧（jacobian、SetMass、SetCenterOfMass、arms/error、store）施加到物理 body B。
- **触发条件**：任何调用方置 `ConstraintInstance.is_link_flipped`。目前 setup 固定 false，本提交内不可达；P5 空间切分接入即触发，且静默产生错误动力学、无 panic。
- **修复建议**：删除交换与错误文档，保持 `(body_a, body_b)`；后续若实现 per-cell stream，应在索引层加偏移而非交换引用。补一条 flipped header 回归测试，断言 A 侧仍作用于 `body_a`。

---

## 重要改进（Should Fix，不阻塞本提交）

1. **`SchemaType::from_stored` release 下 UB 风险** — `src/phys_solver/constraint_atom/schema/mod.rs:83-90`
   - 既有代码，但新 walker 是唯一读取方：仅 `debug_assert!` + `transmute`，畸形 schema 类型字节（>=34）在 release 下构成非法枚举 UB，违背“未知 schema 显式失败”承诺。
   - 建议 walker/映射改为带边界校验的 match 或返回 `Option`。

2. **旋转 helper 的 w lane 与 SDK 不符且重复** — `src/phys_solver/constraint_atom/solver/internal.rs:305-310`、`solver/angular.rs:44-49`
   - `rotate_vec` 注释宣称 `_setRotatedDir`，但 w 直接透传；SDK 实际公式见 `hkVector4f.inl:95-112`，`angular.rs` 为此单独打补丁 `rotated_dir_w`。
   - P4b 数值暂不受影响（调用处 w 被覆写/丢弃），P4c 依赖 w 时会静默取错。建议单一 helper 实现完整公式，angular 复用。

3. **重复实现（SSOT）**
   - `solver/internal.rs:577-597` `one_lin_two_ang_diag`（dead）vs `solver/stable.rs:18-38` `compute_diag`（live），数值等价两份；
   - `solver/stable.rs:43-57` `normalized_ensure_unit_length_3` 与 `build/stable.rs:262-281`、`schema/stable.rs:29` 第三份重复（本提交需三处同步修回退值的原因）；
   - `solver/internal.rs:34/39/307` 的 `dot3`/`cross3`/`rotate_vec` 与既有 `base_math::Vec4Ext`/`QuatExt::rotate_sdk` 重复，可复用。

4. **测试覆盖缺口**
   - `solver/iterate.rs` 测试仅跑 BallSocket 与 PointToPlane（BilateralUserTau1D）；Friction1D（+2 results）、LinearLimits1D、BilateralWithImpulseLimit、Angular1D/UserTau/Limits/Friction（+2）、StableStiffSpring 均未经过 `iterate_constraint`；`temps_cursor > 0` 重基从未执行。P4b 验收“accum/结果游标推进”未闭环。
   - linear/angular limits 测试全部 `tau = 1.0`，无法分辨 `ruReal` 误用 schema tau/damping；建议补 `tau != 1` 且跨门槛用例。
   - internal/stable 测试全为 identity 旋转/轴对齐对角 K，`rotate_inv_vec` 共轭方向写反或 `compute_angular_inverse_mass` 非对角项转置错误不会失败；建议补非单位旋转与非对角 K 手算用例。

5. **结构与冗余**
   - `iterate.rs` 结果游标 `+= 1/2/3` 为裸字面量（:209-269），无 `SCHEMA_NUM_SOLVER_RESULTS` 单源表（P4c 继续手加易错）；
   - `iterate.rs:27` 模块级 `#![allow(dead_code)]` 范围过大，建议逐项标注；
   - `internal.rs:267` `apply_local_angular_impulse`、`:447` `estimate_future_orientations` 仅测试调用，属 P4c 预置死代码，建议 P4c 再落地或 release note 注明。

6. **低优先级**
   - `internal.rs:570-572` `solve_linear_3d` 直接索引 `temps[0..3]`；唯一调用方 `iterate.rs:151-160` 已有预算断言，建议入口补长度断言；
   - `linear.rs:78` `.max(min).min(max)` 在 NaN 输入时与 SDK `_mm_max_ps/_mm_min_ps` 语义不同（仅输入已含 NaN 时触发）。

---

## 核验通过项

- `_setRotatedDir` 的 w RHS 公式（`-17/13` 手算）正确。
- SDK `SetCenterOfMass` B 侧写 `sumAngularVel` 的非对称行为照抄正确。
- limits 预读 applied 语义与 SDK 一致。
- `HK_QUADREAL_1000 = (1,0,0,0)` 回退修复正确，`schema/stable.rs`、`build/stable.rs`、`build/mod.rs` 三处同步，全仓无残留 `1000` 期望。
- P4c schema 与 schema 31 显式 `unimplemented!`；范围未触碰 `phys_world` 与既有行求解器；release note 18 与 60 条测试计数一致（17+11+10+10+12）。
- 60 条新测试均为手算断言，容差 1e-5/1e-6，对符号翻转、上下界调换、w lane 丢项、applied 预读、摩擦符号/因子错误敏感。

---

## 规则沉淀评估

仓库无 `AGENTS.md` / `REVIEW.md`；本次问题为单次实现缺陷与局部重复，未达到 2–3 次高频跨模块条件，不建议新增规则。

## 后续与风险

- **后续**：修复 Must Fix #1（并补 flipped header 测试）后，重跑 `cargo test -j 1 --lib constraint_atom` 并做增量复审即可转 PASS；Should Fix 可随 P4c 首批提交清理。
- **跳过/未查**：本轮未跑全量测试与五道门禁（仅局部 lib 快测）；风险是 flip 缺陷当前 CI 不可达，P5 置位后才会暴露，需在接入前修复。