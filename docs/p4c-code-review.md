# P4c 代码审查报告

## 结论：PASS

**审查对象**：提交 `268b35f`（P4c）对比 `4586b6e`，8 个文件，+2534 / -84 行（7 个 `constraint_atom/solver/*` 文件 + 1 个计划文档）。
**审查方式**：独立只读深审；5 个干净上下文 agent 分片审查（iterate 分派+方案范围 / internal+angular 数学 / limits 数学 / linear+stable 数学 / 测试覆盖+集成），主线程逐条回读核验问题位置。审查过程未修改任何代码文件。

**亲测快测**：`cargo test -j 1 --lib -- phys_solver::constraint_atom`（仅 lib 的 `constraint_atom` 范围，未跑全量）

```text
test result: ok. 534 passed; 0 failed; 0 ignored; 0 measured; 763 filtered out; finished in 0.02s
EXIT_CODE=0
```

另跑 `cargo test -j 1 --lib constraint_atom::solver`：

```text
test result: ok. 130 passed; 0 failed; 0 ignored; 0 measured; 1167 filtered out; finished in 0.03s
EXIT_CODE=0
```

---

## 阻塞问题（Must Fix）

无。

---

## 重要改进（Should Fix，不阻塞本提交）

1. **冒烟测试的预算断言过于宽泛，无法发现单个 schema 漏推进游标或错误分派** — `src/phys_solver/constraint_atom/solver/iterate.rs:1237-1252`
   - 仅断言 `temps_used > 0`、`results_advanced > 0` 及总上限；而 `Ragdoll`、`Fixed`、`DeformableFixed`、`Prismatic` 等流里混有多个其他行，其他行也会消耗 temps 和推进 results。
   - 具体反例：删掉 `AngularMotor3D` 或 `ConeLimit` 分支里的 `results_advanced += ...`，Ragdoll 冒烟仍会通过（总数仍 `>0` 且 `<=18`）；`temps_used` 也保持 `>0`。
   - 组合测试 `iterate.rs:1281-1291`（AngularMotor3D + ConeLimit）与 `:1304-1311`（DeformableLin3D + DeformableAng3D）同理，无法分辨其中某个 schema 行是否被错误分派或未执行。
   - 建议：对每个夹具断言精确的 results/temps 总数（如 Ragdoll `18/12`、Fixed `6/6`、Deformable `6/6`、Pulley `1/1`），或从独立 `SCHEMA_NUM_SOLVER_RESULTS` 表/`info.rs` 常量交叉核对；组合测试再检查该 schema 产生的速度或冲量变化。

2. **四个“无 SDK iterate 行”的显式 panic 分支没有回归测试** — `src/phys_solver/constraint_atom/solver/iterate.rs:388-394`
   - `Friction2D` / `Friction3D` / `WheelFriction` / `Pulley1D` 当前显式 panic 行为正确，但只有 Goto 和 schema 31 有 `should_panic` 测试；若日后改成静默跳过，测试套件不会失败。
   - 建议：仿照现有 Goto 测试模式补 4 个 `craft`-based `should_panic` 测试。

3. **StablePulley 有效质量项的结合顺序与 SDK 不一致（1 ULP 级差异）** — `src/phys_solver/constraint_atom/solver/stable.rs:298`
   - Rust：`m_b.inverse_inertia_mass.w * leverage * leverage` 按 `(invB * L) * L` 求值；SDK 先算 `leverageRatio2 = L * L`，再乘 `invMassB.w`，即 `invB * (L * L)`。
   - 当前 pulley 测试只使用 leverage `1.0` / `2.0`，无法暴露该差异；非 2 的幂 leverage 下部分输入相差 1 ULP，并会传播到 `eff_mass`、`impulse` 和速度。
   - 若以逐位对齐 SDK 为目标，改为 `m_b.inverse_inertia_mass.w * (leverage * leverage)`。

4. **次要注释与命名不准确**
   - `src/phys_solver/constraint_atom/solver/limits.rs:743`：注释写 `K = diag(0.25, 0.5, 0.5)`，按当前 `pAB = (s,0,0,s)` 推导实际为 `0.25·I`；测试断言值本身正确。
   - `src/phys_solver/constraint_atom/solver/limits.rs:835`：注释引用“the P4c report”，仓库中并无该报告文件；建议去掉引用或内联推导。
   - `src/phys_solver/constraint_atom/solver/iterate.rs:1233`：把 `instance.info.info.num_solver_results` 写作 `runtime reserves`，实际是 info 侧数量；当前内建夹具两者一致，但被 wrapper 等复用时可能不等，建议改名或改读 `runtime_info`。

5. **残余低风险数值差异（非缺陷）** — `src/phys_solver/constraint_atom/solver/internal.rs:898`
   - 奇异矩阵判定使用 `f32::EPSILON`，SDK 使用 `HK_QUADREAL_EPS`；仓库内未找到该常量数值表，极近奇异输入下的行为可能不同，影响限于病态数值边界。

---

## 核验通过项

- 9 个 P4c schema（`LinearMotor1D`、`AngularMotor1D`、`AngularMotor3D`、`Angular3D`、`DeformableLin3D`、`DeformableAng3D`、`EllipticalLimit`、`ConeLimit`、`StablePulley`）的分派类型、结果数（2/2/6/3/3/3/2/1/1）、temps 数量和游标预算与 `info.rs` / SDK 表一致。
- 7 个冒烟测试覆盖全部 9 个 schema；`schema_types` 从 `HEADER_BLOCK_SIZE=48` 起按实际 schema 大小遍历至流尾，无 padding/对齐遗漏。
- deformation / elliptical / cone 的 SDK 数学、quaternion 约定（`constraintQcoreA` 的逆存储与求解一致）、LCP 迭代、impulse 符号、Lambert 投影与 cone 早退逻辑与 `original/` 下 Havok 参考源码一致。
- internal/angular 数学与 SDK 一致：NaN min/max/clamp、SIMD lane 顺序、`quadReciprocalApprox4Bit` 魔数、`generate_jacobian_matrices` 的平移/缩放分支、`solveQuatAngular3D` 的缩放和奇异回退、三个 angular motor/limit 求解器及 `apply_local_angular_impulse` 的 link flip 均无行为偏差。
- 手算断言经子审查独立复核（elliptical 梯度、cone 常量、angular/linear/stable 手算值）成立，不是实现自洽式测试。
- schema 31 保持 P7 显式 `unimplemented!`，无运行时 direct solver；未支持 schema 与 Goto 均显式 panic，不静默跳过。
- 范围：仅改 `constraint_atom/solver/*` 与计划文档；未触碰 `phys_world` 与既有行求解器。
- `[文件膨胀告警]` 命中 6 个代码文件；核对 `docs/constraint-atom-plan.md:131` 已明确“仓库无 500 行硬规则，按职责拆分即可”，且新增 `limits.rs` 按 limit family 拆分，不构成阻塞。
- 计划文档表行与第 19 条完成记录与实际代码/测试一致。

---

## 规则沉淀评估

仓库无 `AGENTS.md` / `REVIEW.md` 相关约束条目；本次问题为局部测试强度与实现细节，未达到 2–3 次高频跨模块条件，不建议新增规则。

## 后续与风险

- **后续**：Should Fix 1–3 建议在后续提交中补齐（精确游标断言、未支持行 panic 单测、pulley leverage 结合顺序）。
- **跳过/未查**：本轮未重跑全量测试与 fmt/clippy/doc 门禁；未做运行期与 SDK C++ 的数值交叉执行比对（仅静态对照）。
- **风险**：组合冒烟测试仍可能漏掉单个 dispatch 分支的错接或结果游标少推进；pulley 在非 2 的幂 leverage 下存在 1 ULP 级偏差；近似奇异对称矩阵阈值可能与 SDK 不同。以上均不影响当前正常夹具的验收结论。