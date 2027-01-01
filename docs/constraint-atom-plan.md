# 规格：约束原子（Constraint Atom）与 Jacobian 管线移植

> 状态：**草案 v2，待批准**（2026-12-10）
> 目标：把原版 `hknpConstraintAtom` 全量 atom、21 种约束数据、Jacobian schema 构建与求解管线移植为 Rust 模块，并通过 `WorldCinfo` 开关以 opt-in 方式接入；默认路径（世界空间行求解器）保持逐位不变。
> 依据：本轮只读探索 + 独立挑刺后的双向核对。总量约 **35.3k 行 C++**（不含 `Visualize/`）。

### 修订记录（v1 → v2，来自独立挑刺）

已采纳的必须修正：atom 实数口径（27 种 + 2 个哨兵）、runtime 独立存储、岛/缓冲改造、solver info 时间因子、LimitedHinge 映射、motor 家族补齐、wheel-friction 无 build 路径、Breakable 事件、PointToPath 曲线、阶段依赖顺序、32 schema 的 26+6 拆分、单约束 direct 判定、可执行验收、工期重估。未采纳：不改变“全量 atom + 全量类型”的总范围；P7 仍保留但拆为独立里程碑。

---

## 1. 现状与规模

### 1.1 当前 Rust 约束系统

- `src/phys_solver/constraint/` 16 文件，**世界空间关节行 + 顺序脉冲**，无 atom、无持久 Jacobian。
- 每步 `World::build_solver_joints`（`src/phys_world/world/constraints.rs:472`）生成世界空间 `JointConstraint`；`solve.rs` 按 enum 分派。
- 已支持 9 类关节：ball-socket、hinge/limited-hinge、fixed、ragdoll、6DOF、prismatic、spring、point-to-plane、wheel。
- 持久状态仅 `JointImpulse { rows: [f32; 8] }`（`src/phys_solver/constraint/types.rs:482`），**装不下 atom runtime**（Ragdoll 18 results、Clearance 14、LimitedHinge/Prismatic 10）。
- 模块与 README 明确记录“不做 1:1 constraint-atom 直译”（`src/phys_solver/constraint/mod.rs:9-46`、`README.md:386`）。本次正式修订该决策，需同步更新文档（见 §10）。

### 1.2 原版体量（已核对）

| 部分 | 文件数 | 行数 | 关键内容 |
|---|---:|---:|---|
| `Constraint/Atom/hknpConstraintAtom.h` | 1 | 1,568 | 26 个 atom struct、`AtomType` 枚举（真实 atom 1–29 去掉哨兵 8/27，共 **27 种**） |
| `Constraint/Atom/Bridge/` | 2 | 178 | bridge base/derived（`numSolverResults()` 特判返回 100000） |
| `Constraint/Data/` | 70 | 14,384 | 21 个约束类型、`ConstraintInfo`/`RuntimeInfo`、functions 注册表、clone |
| `Solver/ConstraintAtom/` | 49 | 16,141 | 32 个 schema、atom→Jacobian 构建（`.hxx` 1,761 行）、atom solver、单约束/组直接求解 |
| Constraint 顶层（Instance/Manager/Group） | 9 | 2,241 | runtime、分配/替换/克隆、组链表 |
| `Constraint/Motor/` | 11 | 764 | Position/Velocity/SpringDamper/Callback + LimitedForce |
| `Solver/hknpConstraintSolver.*` | 3 | 507 | solver 基类与 range 调度 |
| **合计（不含 Visualize）** | — | **≈35.3k** | `Visualize/` 2,918 行不计入 |

### 1.3 与 Blocked 测试的关系

- `#10 NpConstraintDataMemoryMapTest` 依赖 hkx writer + 只读原地加载；**本次不解锁 #10**。
- `#11 NpConstraintDeepCopyTest` 只验证 BallAndSocket 构造的 `hknpConstraint` runtime 深拷贝，还包含 VDB immediate 类。VDB 被本次排除，因此 **#11 最多转 Partial**，不能标 Ported；P6 另加 motor/bridge/wrapper 克隆测试。

---

## 2. 范围

### 2.1 本期做

1. **27 种 atom**（1–29 去掉哨兵 8、27）+ bridge base/derived；枚举值固定，新增类型从 27 起（含 27）。
2. **21 种约束类型**（`CONSTRAINT_TYPE_BALLANDSOCKET` … `MALLEABLE`）；`USER_0..15` 明确不支持。
3. **32 个 schema** = 26 个约束 schema + 6 个兼容/占位（接触 2D/3D friction、SetMass、SetCenterOfMass、Timer×2）；占位项保留类型/尺寸与空实现，不计入“已实现”。
4. atom → schema 构建全分派（含 stable、motor、limit、friction、pulley/rack-pinion/cogwheel、bridge、椭圆/可变形/3D angular）。
5. atom solver：setup → iterate → export；runtime/result/temps。
6. 约束实例、深拷贝（含 clone map）、单约束 direct solver 的启用判定。
7. `WorldCinfo` opt-in 接入；新增约束族 API（分批）。
8. 组直接求解器单独里程碑（P7）。

### 2.2 明确不做

- hkx writer、只读原地加载、序列化 aid；#10 保持 Blocked。
- 接触求解器改造与接触 schema 的实际构建（原版接触也不走 schema）。
- 删除/替换现有行求解器；关闭开关时行为逐位不变。
- `Visualize/`、VDB、timer 渲染、C++ 函数指针语义（Rust 用枚举/`Arc<dyn Fn>` 等价）。
- `USER_0..15` 自定义约束类型。
- 真实资产 golden 与 C++ 逐位等价声明。

---

## 3. 外部可见变化

| 阶段 | 用户可见变化 |
|---|---|
| P0–P4 | 无。纯新增模块与内部测试；现有 API 与轨迹不变。 |
| P5 | 新增 `WorldCinfo::enable_constraint_atoms`（默认 `false`）与 `with_constraint_atoms(bool)`；新增 `WorldCinfo::solver_microsteps`（默认 1，供 atom 子步）；新增约束族创建 API：`try_create_pulley_constraint` 等，返回 `Result<ConstraintId, ConstraintError>`。**仅开关开启时可用**；关闭时返回 `ConstraintError::Unsupported`（稳定枚举，非文本匹配）。 |
| P5 | 关节按家族**分批切换**（P5a 基础族 → P5b ragdoll/6dof/prismatic/wheel → P5c 新族），不一次性切全部。 |
| P6 | `ConstraintInstance` 深拷贝可用；World 无 `Clone`，`snapshot()` 仍不含约束。 |
| P7 | 组直接求解为独立 opt-in 里程碑，默认关闭。 |

开启开关后的轨迹是新的确定性基线，不与行求解器逐位对齐；两者只在固定场景做容差比较（§8）。关闭开关由现有 `determinism` / `GOLDEN_TRACE_30` 锁定。

---

## 4. 架构

### 4.1 新模块

```text
src/phys_solver/constraint_atom/
├── mod.rs                 # 文档、开关、re-export
├── atom.rs                # 27 种 atom + 基类 + 枚举 + next()/align16
├── bridge.rs              # bridge base/derived（num_results=100000 特判）
├── info.rs                # SchemaInfo 常量、ConstraintInfo/RuntimeInfo
├── runtime.rs             # AtomRuntime：results/temps/external，独立于 JointImpulse
├── solver_info.rs         # 时间步/刚度因子（见 §4.4）
├── schema/
│   ├── mod.rs             # SchemaType 0–32、schema 流、header
│   ├── element.rs         # Jacobian 元素与 diag/non-diag 数学
│   ├── header.rs          # header / goto / shift 控制 schema
│   ├── bilateral.rs       # 1D bilateral / user-tau / impulse-limit
│   ├── linear.rs          # linear limits / friction / motor / pulley
│   ├── angular.rs         # 1D angular / 3D angular / ragdoll motor
│   ├── stable.rs          # stable ball-socket / stiff-spring / pulley
│   ├── motor_solver_info.rs # 1D/3D motor solver info
│   └── stubs.rs           # 6 个兼容/占位 schema + cone-limit 占位
├── build/
│   ├── mod.rs             # 顶层分派 switch
│   ├── dispatch.rs        # atom 遍历 + HANDLE_* 等价宏
│   ├── linear.rs          # LIN / LIN_LIMIT / LIN_FRICTION / 2D_ANG / ANG / ANG_FRICTION
│   ├── angular.rs         # cone / twist / elliptical / 3D angular / deformable
│   ├── motors.rs          # lin/ang/ragdoll motor
│   ├── stable.rs          # ball-socket / stiff-spring / pulley
│   ├── special.rs         # rack-and-pinion / cog-wheel / bridge
│   └── single.rs          # 单约束直接求解回退 + 支持判定
├── data/
│   ├── mod.rs             # ConstraintData 基类 + 21 类型注册表
│   ├── ball_socket.rs / hinge.rs / limited_hinge.rs / fixed.rs / stiff_spring.rs
│   ├── ragdoll.rs / six_dof.rs / prismatic.rs / wheel.rs / wheel_friction.rs
│   ├── pulley.rs / rack_and_pinion.rs / rotational.rs
│   ├── point_to_path.rs   # + parametric curve
│   ├── angular_friction.rs / clearance.rs / deformable_fixed.rs
│   └── wrapper.rs         # breakable / malleable + clone map
├── motor.rs               # 4 concrete motor + LimitedForce + MaxSize
├── instance.rs            # ConstraintInstance：atoms/schema/runtime/深拷贝
├── solver/
│   ├── mod.rs             # AtomSolver 入口与设置
│   ├── body.rs            # AtomSolverBody/velocity accumulator（P1 起）
│   ├── setup.rs           # header、accumulator、schema 预分配、岛内阶段
│   ├── iterate.rs         # schema switch 迭代
│   └── export.rs          # 结果写回
└── group_direct.rs        # P7（独立里程碑）
```

**文件规模**：仓库无 500 行硬规则（`query.rs` 1,882、`solver.rs` 1,810 已超）。按职责拆分即可；`atom.rs` 若超 ~800 行按 atom 族拆为 `atom/linear.rs`、`atom/angular.rs` 等。

### 4.2 复用

- 数学：`glam` re-export 与 `Vec4Ext`/`Mat3Ext`（`src/base_math/`）。
- 容器：`Array`、`BlockStream`、`CompressedIntArray`（`src/base_container/`）。
- `SolverBody`（`src/phys_solver/solver.rs:78`）保持布局不变；atom 侧用独立 `AtomSolverBody`。
- 岛/任务：`src/phys_world/island.rs`、`tasks.rs` 的顺序与合并语义。
- 确定性哈希与 bench harness 沿用现状。

### 4.3 世界接缝（修正 v1 的遗漏）

- **`AtomRuntime` 独立存储**：每个约束实例一份 `{ results: Vec<f32>, temps: Vec<f32>, external: Vec<u8> }`，由 `World` 的侧表（`Vec<Option<AtomRuntime>>` 或 slot 外挂）持有，**不塞进 `JointSlot`/`JointImpulse`**。`enable_warm_starting == false` 时每步清空/忽略 atom runtime，与现有接触/关节语义一致。P5 拍板用与 `joints` 同槽索引的 `atom_constraints` 侧表（`JointSlot` 保持 `Copy`）。
- **岛内显式阶段（P5 修订）**：原设计扩展 `IslandSolveBuffers` 与 `IslandSolveResult`，携带 `transform/orientation/COM/COM 差` 与双速度流；因 `ConstraintData` 非 `Send + Sync`、`AtomRuntime` 使用 `Cell<u8>`（`!Sync`），P5 改为在 contacts→row joints 结果合并后、速度写回前插入**串行 world 级 atom 阶段**，不扩展岛缓冲（详见 §6 P5 切片与 §9 #25）；1/2/4 线程与调度后端仍逐位一致。
- **shifted coordinates**：遵循原版“相对 body A COM 的平移坐标”；大世界路径使用 f64 COM（`PreciseTransform` 已有实现）。
- **solver info**：新增 `AtomSolverSettings`，包含 `sub_step_delta_time`、`inv_num_steps`、`inv_num_micro_steps`、`tau`、`damping`、`tau_div_damp`、`friction_tau_div_damp`、`rhs_factor`、`friction_rhs_factor`。**不拿现有 `baumgarte` 近似**。`WorldCinfo.solver_tau/solver_damp` 此前未传入求解器，本次在 atom 开关开启时显式传入。P5 按 C++ `setStepInfo` 把 `solver_iterations` 视为 `num_steps`、新增 `solver_microsteps`，循环 `num_steps × micro_steps`，沿用步末一次 `motion.integrate(delta_time)` 与步首一次重力施加（不做子步间 `subIntegrate`，见 §9 #26）。

### 4.4 布局与 ABI

- atom 用 `#[repr(C)]` + 显式 `u16/u8/f32` + `align(16)`；`AtomType` 固定 `u16`，`BodySpaceIndex` 固定 `u8`。
- `next()` = `HK_NEXT_MULTIPLE_OF(16, size_of::<T>())`；逐类型 size/align/next 测试。
- header 固定 32 字节**仅限 x86_64**（32 位为 16 字节）；字段按 `hknpConstraintAtomSolverSetup.h:31-100` 列全：solverResultStriding、flags、bodyASolverIndex/B、cellIndexA/B、schemaSizeDiv16、numTemps、constraintIndex、solverResult*、group 标志。
- `SchemaType` 是 **schema 首 word 的最低字节**（LE offset 0），不是独立字段；`JointSchemaType` 为 `i8`。
- `hknpSolverResults` = 2×f32；`hknpSolverElemTemp` = 1×f32；runtime 以 results 数组开头。
- 以“字段顺序/宽度/对齐/尺寸常量一致”为目标；**不承诺可直接 blit**。

### 4.5 克隆契约

- `CloneMode { DeepCopyMotors, ShallowCopyMotors }` + `CloneMap`（Data→Data、object→object）保证共享与去重；wrapper 的被包裹 Data 不得复制两次。
- 纯值 Data = 字段复制；motor 型递归/共享；bridge/wrapper 重绑 self/回调/子数据；6DOF 重编译 atoms 与偏移表；WheelFriction 的 axle 只浅引用。
- `ConstraintInstance.runtime` 始终独立分配并复制内容（但 **wheel-friction 结果存 atom 内**，不适用该契约，见 §4.6）。
- Breakable 的 force-exceeded 事件纳入 P6：比较结果冲量平方和与阈值，通过显式事件 sink 回调；不做 manager 命令队列。
- Malleable 仅对 StiffSpring 有效，按原版 `scaleStrength` 改写后走 bridge build。

### 4.6 边界与特例（修正）

- 接触使用独立 `hknpStreamContactJacobian`，不引用 schema；本次不触碰接触路径。
- Bridge `numSolverResults()` 返回 100000，P0 特判且保证不参与尺寸汇总；bridge 必须最后处理。
- **WheelFriction 在原版主分派与单约束 switch 都没有 build 路径**，结果存 atom 自身且一个 atom 只能对应一个实例。本次只移植 Data/atom/clone 与“单实例+共享 axle”约束，**不接入通用 solver 路径**；测试矩阵保持 Blocked，并在文档标注原因。
- PointToPath 为 bridge + `hkLinearParametricCurve`（389 行）+ 自定义 `build_jacobian`，单独文件与用例。
- 单约束 direct solver 默认关闭，需 `enable_direct_solver` + `is_supported_by_direct_solver` 判定（含跳过 `TYPE_WHEEL_FRICTION`）。

---

## 5. Cinfo → atom 映射（现有 9 关节）

| 关节 | 原版 Data/atoms（顺序） | Cinfo 映射要点 |
|---|---|---|
| BallAndSocket | SetLocalTranslations → SetupStabilization → BallSocket | pivot 平移；stabilization 上限取默认（Cinfo 无字段） |
| Hinge（无 limits/motor） | SetLocalTransforms → SetupStabilization → 2dAng → BallSocket | 由 `reference_axis_a/b` 推 `m_freeRotationAxis/bodySpaceIndex`；tau/damping 用 1 |
| Hinge（有 limits/motor） | 同上，或 LimitedHinge 的 7 atom 组合 | **决策**：保持 `LimitedHingeCinfo = HingeCinfo` 别名；atom 路径按“是否设置 limits/motor”选择 `LimitedHingeData`，否则 `HingeData` |
| Fixed | SetLocalTransforms → SetupStabilization → BallSocket → 3dAng | 相对朝向误差 → 3d angular 轴 |
| Ragdoll | SetLocalTransforms → SetupStabilization → RagdollMotor → AngFriction → TwistLimit → ConeLimit(×2) → BallSocket | cone/twist/plane 角与 `ragdoll_limits` 对应；motor 默认关闭 |
| 6DOF | 动态编译（Blueprints → compiled atoms） | 由 `SixDofLimitsCinfo`/`AxisMode` 决定 atom 集合；需专门子阶段 |
| Prismatic | SetLocalTransforms → LinMotor → LinFriction → Ang(3) → Lin → Lin → LinLimit | slider 轴映射；motor 字段映射 |
| Spring | SetLocalTranslations → SetupStabilization → StiffSpring | rest length/spring/damping |
| PointToPlane | SetLocalTransforms → Lin | 平面法线映射 |
| Wheel | SetLocalTransforms → LinLimit → Lin(soft) → Lin → Lin → SetLocalRotations → 2dAng | 悬挂/转向/驱动映射 |

新增族（pulley、rack-pinion、cog-wheel、rotational、point-to-path、angular-friction、linear-slack、deformable-fixed、wheel-friction、breakable、malleable）各自补 Cinfo→atoms 表与默认值；SDK 枚举名为 `CONSTRAINT_TYPE_LINEAR_SLACK`（目录 `Clearance/`）。

---

## 6. 分阶段计划（工期已按挑刺重估）

> 每阶段独立可验收；P0–P4 不改外部行为。估算为单人全职。

### P0 原子基座（约 3–4 天）

- `atom.rs`、`bridge.rs`、`info.rs`；27 种 atom + 2 哨兵；`next()`、`num_solver_results`/`add_to_constraint_info`。
- 验收：逐类型 size/align/next；哨兵 8/27 不产生结构；bridge 100000 特判且不参与汇总。

### P1 SolverBody/accumulator + schema 框架（约 6–8 天）

> 挑刺修正：accumulator 必须早于 builder，不能留到 P4。

- `solver/body.rs`（AtomSolverBody、velocity accumulator、shifted coords）、`solver_info.rs`、`schema/*`（含 6 个 stub）。
- 验收：schema 初始化/读写回环；32 项表 = 26 实现 + 6 stub；header 字段/32B（x86_64）；类型首字节存储。

### P2 Data 家族（约 15–25 天）

- `data/*` 21 类型、`ConstraintInfo`/`RuntimeInfo`、functions 等价分派、Cinfo→atoms、clone map、motor。
- 6DOF 动态编译作为 **P2 末显式子阶段**（Blueprints → compiled atoms、偏移表、dirty 重建）。
- 验收：21 类型逐一枚举的 atoms 顺序、schema/results/temps 常量；clone 独立性（纯值/motor/bridge/wrapper/6DOF）；6DOF 重编译回环。

### P3 atom → schema 构建（约 10–15 天）

- `build/*` 全分派；linear/angular/friction/limits/stable/motor/special/single。
- 验收：**每个现有 Data 家族至少 1 个构建用例**（补齐 v1 只测 7 类的缺口）；lin/lin-limit/lin-friction/ang-limit/ang-friction/3D angular/elliptical/motor/pulley/rack-pinion/cogwheel/bridge/single 全覆盖；schema 流长度与 ConstraintInfo 预测一致。

#### P3 切片（2026-12-17 拍板，按 schema 类别）

P3 分 7 片独立交付；每片 = 一个 `build/*` 文件 + 它需要的 `schema/*` 数学。片内只跑原子级构建单测与流长度累加，家族级验收（§8.3）集中在 P3g。

| 片 | schema 类别 | 解锁的家族级构建 |
|---|---|---|
| P3a 基座 ✅ | `element.rs` diag/non-diag 与 SDK 加序；共享 builder（`buildLinearJacobianTwoPivots`/`buildAngularJacobian`/screw）；atom↔`base_math` 转换；schema 流容器 | 无（后续片地基） |
| P3b linear + 稳定基础 ✅ | `build/dispatch.rs` 原子遍历 + `build/lin.rs`（4/5/6） + `build/stable.rs`（17/18）；schema 7 LinearLimits1D / 8 Friction1D 的 *builder* 待 P3c/P3f 随家族落地（schema 本体已在 P1b） | PointToPlane、StiffSpring、BallSocket |
| P3c angular ✅ | 11/12/13/14/23 | Hinge（无 limit/motor）、Fixed、Rotational、AngularFriction |
| P3d limits + deformable ✅ | 30 ConeLimit（补 `stubs.rs` 的 `initConeLimit`）、26 EllipticalLimit、24/25 Deformable*3D | DeformableFixed |
| P3e motors ✅ | 9/15/16 + RagdollMotor SLERP 分支 + 补 `hknp3dAngularMotorSolverInfo`（P2 漏项）；顺带补 Prismatic 需要的 7/8（LinearLimits1D / Friction1D） | LimitedHinge、Prismatic、powered Ragdoll |
| P3f pulley + special + bridge ✅ | 32（10 Pulley1D 无 SDK builder，仅保留 layout/init）+ rack/pinion/cog（复用 6 的自定义矩阵）+ PointToPath（自定义 info 公式与行序列）+ wrapper（Breakable/Malleable 委托 + strength 缩放） | Pulley、RackAndPinion、CogWheel、PointToPath、Breakable/Malleable |
| P3g 收尾 ✅ | 21 族矩阵；SingleConstraintDirectSolver(31) 只定布局 | 全覆盖 |

依赖顺序硬约束：17/18 必须早于 P3c（Hinge/Fixed/Ragdoll/LimitedHinge/6DOF 都含 BallSocket 原子）；Ragdoll 整族跨 P3c–P3f，不单独成片；PointToPath 的长度校验用其自定义 info 公式，不走 `get_constraint_info_util`。

### P4 Atom Solver + 实例骨架（约 12–16 天 + P4e 2–3 天）

> 挑刺修正：instance runtime 骨架提前到 P4，不等 P6。
> 2026-12-26 细分片修订：原估 8–12 天偏紧，按实际 C++ 体量（iterate/export/setup 约 4.5k 行）重估。

- `solver/setup|iterate|export`、`runtime.rs`、`instance.rs` 骨架、单约束 direct 判定。
- 验收：每家族固定场景与行求解器容差比较；runtime/结果数/temps 断言；同输入逐位确定；岛内阶段与串行一致。
- 自检补洞：
  1. 现有 `schema/header.rs:17` 是 32B deprecated header；solver 实际读写的 `hknpJacobianHeaderSchema` 为 48B（u32 solver 索引、u8 cell 索引、`schemaSizeDiv16`、`numTemps`、`constraintIndex`、header flags、group/union 布局）。P4 新增真实 header；stream 容量按 `ConstraintInfo.size_of_schemas + extra_schema_size + (实际 header - 32)` 分配，不修改 P3 预测表与既有测试。
  2. `solver_info.rs` 现有字段不足 iterate/export 使用；用派生 `SolverStepInfo` 补 `invIntegrateVelocityFactor`、`numSteps`、`rhsFactorInv`、子步/帧 dt，保持 `AtomSolverSettings` 既有字段不变。
  3. 运行期 runtime 分配严格按 `get_runtime_info(want_runtime)`：LimitedHinge/6DOF 总是需要，BallSocket 受 exportable 控制。
  4. header 的 `m_solverResult` 指针在 Rust 仅保留布局占位（`shortcut: 不追踪裸指针，结果通过实例 runtime 解析，P5 world 接入时替换`）；iterate/export 通过实例拥有的结果区读写。

#### P4 切片（2026-12-26 拍板）

| 片 | 内容 | 关键文件 | 局部验收 |
|---|---|---|---|
| P4a 求解基座与 setup ✅ | 真实 48B `JacobianHeaderSchema`；`AtomRuntime` 所有权缓冲 + `InstanceRuntime` 视图；`ConstraintInstance` 骨架；`SolverStepInfo` 派生；`setup_constraint(s)` 生成 header+body schema、分配 runtime/temps、写 `schemaSizeDiv16` | `schema/header.rs`、`schema/stream.rs`、`runtime.rs`、`instance.rs`、`solver_info.rs`、`solver/setup.rs` | header 48B 字段偏移；各族 runtime/结果槽/numTemps 断言；setup 流长 ≤ `info + extra + 16`；重复 setup/reset 稳定 |
| P4b 迭代数学 + 1D/稳定行 ✅ | 移植 `hknpSolverInternal.h` 投影速度/RHS/apply impulse 数学；iterate 循环（header/load/store/flip/shift/SetMass/SetCenterOfMass/timer/End）；双边/极限/摩擦、1D 角行、稳定 ball-socket/stiff-spring | `solver/internal.rs`、`solver/iterate.rs`（可拆 `iterate/*`）、`solver/linear.rs`、`solver/angular.rs`、`solver/stable.rs` | 每 schema 一条手算断言：冲量方向、单侧夹紧、摩擦夹紧、accum/结果游标推进 |
| P4c 剩余族 iterate ✅ | motors（1D/3D/ragdoll）、3D angular、deformable、elliptical、cone limit、stable pulley 等剩余已实现 schema；模板/游标全覆盖 | 同上按类别文件 | 每个已实现 schema 至少 1 个 setup→iterate 冒烟；temps/results 消耗不超过 header 预留 |
| P4d Export + 5 场景验收 ✅ | `exportImpl` 结果写入（限位 `lastAngle`、motor `usedImpulseFactor`、shift、无结果区跳过）；内部固定 5 场景与不变量测试 | `solver/export.rs`、`solver/tests.rs` | 见下方验收标准 |
| P4e Direct 判定 + build ✅ | `ConstraintData` 暴露 atoms；按 `isSupportedByDirectSolver` 审计 21 族（初筛通过：BallAndSocket、Hinge、LimitedHinge、Fixed、Prismatic、Ragdoll、Rotational、Clearance、部分 SixDof 配置；Wheel/PointToPlane/StiffSpring/WheelFriction 等不通过）；`build/single.rs` 移植 schema 31 构建；dispatch 按 non-direct 原子数截断并追加 direct tail | `data/mod.rs`、相关 `data/*.rs`、`build/single.rs`、`build/dispatch.rs` | 支持族 enable 成功/不支持族失败；schema 31 类型/流长/temps 6 槽断言；**iterate 遇到 schema 31 显式 `unimplemented!`（不静默跳过）；运行时求解归 P7** |

**P4d 验收标准：**
- 固定 5 场景（ball-socket、hinge+limit、prismatic、ragdoll、6DOF）：在内部夹具中用同一初始 body/枢轴/轴构造 atom 与行求解器输入；比较求解后速度及同一欧拉积分 `x += v·dt` 后的位置；绝对误差 ≤1e-4、相对误差 ≤1e-3。若模型差异超阈值，记录偏差数据交回拍板，不放宽断言掩盖。
- 同输入重复运行逐位一致（速度、runtime 字节、结果 impulse）；两个无共享 body 的独立约束逐约束求解与合批串行逐位一致。
- 6DOF 固定场景闭环 `ConstraintInfo` 预留的 0x100 字节 / 4 temps：实际流长与消耗 temps ≤ 预测；所有场景断言 runtime 结果槽数、temps 用量与 `header.num_temps` 匹配。
- 本期不做：P5 `WorldCinfo` 开关/世界接入/新族 API、P6 深拷贝/生命周期/breakable 事件、P7 group direct solver 与 header group/microstep 行为、WheelFriction/接触 2D/3D stub 求解、packed `hknpHalf` 速度流（P4 内部用已解码 `Vec4` 累加器，P5 接世界桥）。

### P5 World opt-in（分批，约 18–26 天；2027-01-02 切片拍板）

> 原估 12–18 天偏紧；按 11 个新族世界侧 Cinfo/API + 侧表 + 跨族测试重估。外部行为见 §3；开关关闭时 `phys_world` 既有路径逐位不变。

#### P5 切片（2027-01-02 拍板）

| 片 | 批次 | 内容 | 关键文件 | 局部验收 |
|---|---|---|---|---|
| P5a 接缝基座 | 5a | `WorldCinfo.enable_constraint_atoms`（默认 false）+ `with_constraint_atoms`；新增 `solver_microsteps`（默认 1）；`ConstraintError`（至少 `Unsupported/InvalidBody/InvalidData`）并导出；与 `joints` 同槽索引的 `atom_constraints` 侧表及 `push_joint/destroy_constraint/remove_joints_of/set_constraint_enabled` 生命周期镜像；`SolverBody/Motion ↔ AtomSolverBody/SolverBodyState` 转换；`AtomSolverInfo/AtomSolverSettings` 从 `WorldCinfo + dt` 组装（照 SDK `setTauAndDamping/setStepInfo` 算术序） | `src/phys_world/cinfo.rs`、`constraint.rs`、`phys_world/mod.rs`、`world/mod.rs`、`world/constraints.rs`、新增 `world/constraint_atoms.rs` | 默认/构建器测试；错误枚举导出；旋转体+非零角速度/静态/质心转换单测；settings 与 SDK 公式逐项一致；开关关闭全部既有测试与 `GOLDEN_TRACE_30` 逐位不变 |
| P5b 世界 atom 阶段 + 平移/稳定基础族 | 5a | contacts→row joints 合并后、速度写回前插入世界级串行 atom 阶段（setup → `num_steps × micro_steps` iterate → export → 速度回写）；接入 BallAndSocket / StiffSpring / PointToPlane 的 Cinfo→Data 映射；关闭族从 `build_solver_joints` 排除但纳入岛连通/唤醒；`enable_warm_starting=false` 每步 `reset_state()` | `world/constraint_atoms.rs`、`world/step.rs`、`world/constraints.rs`、`constraint_atom/solver/{setup,iterate,export}.rs`（去 `dead_code`，不改算术）、新增 `tests/constraint_atoms_world.rs` | 三族固定场景 N 步独立 `hvk-trace` 基线；重复运行逐位一致；1/2/4 线程与调度后端逐位一致；warm-off 清空 runtime；disable/destroy 清理；关闭开关 golden 不变 |
| P5c 旋转/限位基础族 | 5a | Hinge / LimitedHinge / Fixed：`HingeCinfo` 无 limits/motor→`HingeData`，有则→`LimitedHingeData`（含 `reference_axis` 正交化）；motor Cinfo→`ConstraintMotor` 转换（供后续 Prismatic/Ragdoll 复用）；补齐该族 `data/*.rs` 中 P5 标注的 `set_in_world_space/set_in_body_space` | 同上 + `constraint_atom/data/{hinge,limited_hinge,fixed}.rs`、`motor` 映射 | 三族独立基线；limits/motor 生效与 setter 同步测试；固定帧/非退化旋转轴用例；默认路径不变 |
| P5d 多状态族 Ragdoll + Prismatic | 5b | Ragdoll（cone/twist/plane limits、damp/tau、friction、motor 默认关闭）；Prismatic（slider 轴、limits/friction、三型 motor Cinfo 映射）；runtime 结果槽容量断言（Ragdoll 18 / motor 10） | 同上 + 对应 `data/*.rs`、`world` setter 同步 | 两族独立基线；runtime 结果槽/字节容量断言；motor 三型映射测试；setter（limits/motor）修改后基线确定；默认路径不变 |
| P5e 动态/复合族 SixDof + Wheel | 5b | SixDof：`SixDofCinfo`→`SixDofConstraintData`、`update_dirty_atoms()`、0x100 字节/4 temps 预留闭环、多配置（Fixed/Elliptical 等）；Wheel：悬挂/驱动/转向映射与 `set_steering_angle/set_wheel_suspension/set_wheel_drive` 变更同步 | 同上 + `data/{six_dof,wheel}.rs` 及 world setter | 两族独立基线；6DOF 多配置基线、0x100/4 temps 断言；wheel setter 修改后轨迹变化且确定；direct 默认关闭（schema 31 保持 P7 显式 panic 不被吞）；默认路径不变 |
| P5f 新族通用批一 | 5c | Pulley / Rotational / AngularFriction / DeformableFixed：世界侧 Cinfo（默认值/`isValid`）、`try_create_* -> Result<ConstraintId, ConstraintError>`；开关关闭返回 `Unsupported` 且不建任何状态；runtime 可选/强制规则（AngularFriction 强制） | 新增公开 `constraint_atoms.rs`（Cinfo+错误）、`phys_world/mod.rs`、`world/constraint_atoms.rs`、对应 `data/*.rs` | 关闭时全部 `try_create_* == Err(Unsupported)` 且无状态；开启逐族创建/独立基线；runtime 槽/字节断言；默认路径不变 |
| P5g 新族通用批二 | 5c | RackAndPinion / CogWheel / LinearSlack（Clearance）：强制 runtime、`initialized/prevAngle/revolutionCounter` 跨步持久、LinearSlack motor 偏移与 3×LinLimit/3×LinFriction 组合 | 同上 | 三族独立基线；强制 runtime 与跨步状态断言；关闭 `Unsupported`；默认路径不变 |
| P5h Bridge/wrapper 族 | 5c | PointToPath（曲线公开类型、自定义 info/build、`parametricPosition` 热启动、闭合/开放曲线）；Breakable/Malleable（world 侧 wrapper Cinfo + `ConstraintCinfo` 组合枚举，Malleable 仅 StiffSpring、strength 缩放；Breakable 事件留 P6） | 同上 + `data/point_to_path.rs`、`data/wrapper.rs`、`ConstraintCinfo`、曲线 re-export | 曲线各分支与最近点/切线测试；wrapper 与直接构建等价/按 strength 缩放；非 StiffSpring Malleable 返回明确错误；Breakable 不发事件（P6）；独立基线 |
| P5i WheelFriction 特例 + 收尾 | 5c | `WheelFrictionCinfo` + `try_create_wheel_friction_constraint`：开关关→`Unsupported`，开→可创建 Data/API 但显式不进通用 solver 阶段、不 panic、不改速度；21 族世界矩阵；清理全部 “P5/`dead_code`” 注释；同步文档与基准 | 同上 + `README.md`、`docs/constraint-atom-plan.md`、`docs/phase9-test-matrix.md`、`docs/performance-baseline.md`、`constraint_atom/mod.rs` | WheelFriction 创建成功且步进无效果、矩阵标 Blocked；全量门禁 + `determinism`/`glam_parity` 全绿；文档同步 |

依赖顺序：P5a → P5b → P5c → P5d/P5e（可 P5c 后按文件边界并行）→ P5f/P5g → P5h → P5i。P5b 为关键架构验证点，建议独立 review 后再铺开。

关键口径（拍板见 §9 #24–#28）：
- **阶段位置与并行（#25）**：atom 阶段放在 island 求解合并之后、速度写回之前，串行 world 级执行；不改 `IslandSolveBuffers`、不把 `ConstraintInstance` 送入 pooled 闭包（避免 `Send + Sync` 重构）；1/2/4 线程与调度后端结果仍逐位一致。
- **子步与积分（#26）**：`solver_iterations` 作 `num_steps`、新增 `solver_microsteps`；循环 `num_steps × micro_steps`，最后一次 iterate 后 export 一次；沿用步末一次 `motion.integrate(delta_time)` 与步首一次重力，不做子步间 `subIntegrate`/atom 侧重力注入（记录为与 C++ 的已知偏差、新基线）。
- **存储与 API（#27）**：保留 `joints: Vec<Option<JointSlot>>`（10 个旧族，`Copy` 不变）；新增同索引 `atom_constraints` 侧表（旧族开开关挂实例，新族槽位 `joints[slot]=None`）；旧 `create_*` 签名不变，新族 `try_create_* -> Result<_, ConstraintError>`；wrapper 用 `ConstraintCinfo` 组合枚举。
- **runtime / warm-start（#28）**：新族默认 `exportable = true`；`enable_warm_starting=false` 每步 setup 前 `reset_state()` 清整段 runtime；disable/destroy 清空侧表；Cinfo setter 变更走脏标记，setup 前重建 Data 并断言 runtime 大小不变（6DOF 调 `update_dirty_atoms()`）。
- **门禁（#28）**：新族基线进 `tests/constraint_atoms_world.rs`；不接 `enable_direct_solver` 运行时路径（schema 31 保持 P7 显式 `unimplemented!`）；每片合并前执行 §8.4 五道门禁与 §8.3 P5 验收。

### P6 克隆/生命周期/事件（约 5–8 天）

- DEEP/SHALLOW motor、wrapper/bridge、6DOF 重编译、breakable force-exceeded 事件、#11 等价的 runtime 深拷贝。
- 验收：#11 转 **Partial**（VDB 未移植，注明）；自建 motor/bridge/wrapper clone 测试。

### P7 组直接求解器（独立里程碑，约 14–20 天）

- 依赖 group API、microstep multiplier、direct solver 设置；约 5.9k 行（cpp 4,809 + 头文件）。
- 承接 P4e 的 `SingleConstraintDirectSolver` 运行时求解（`hknpDirectSolver.cpp` 约 1.3k 行，含 active-set/MLCP）：P4e 只做判定与 build；P7 实现 `solveDirectlySingleConstraint` 与 schema 31 的 export（预计 +4–6 天）。
- 验收：简单组与逐约束容差一致；默认关闭；不影响主线。可与 P5/P6 并行或后置。

**总估**：约 **65–93 个工作日**（按 P4 细分片 + P4e 修正；P7 另计约 14–20 天并入）。

---

## 7. 风险与对策

| 风险 | 对策 |
|---|---|
| 35k 行规模、漂移 | 小包交付、每包独立测试与回滚点；禁止扩范围。 |
| 两套求解器并存 | atom 路径 opt-in；默认冻结；共享面仅速度缓冲/岛调度。 |
| 默认位级红线 | P0–P4 不触 `phys_world`；P5 仅新增分支；每包跑 determinism/`GOLDEN_TRACE_30`。 |
| runtime 装不进 8 行 | 独立 `AtomRuntime` 侧表；不与 `JointImpulse` 混用。 |
| 时间/刚度因子误用 | 独立 `AtomSolverSettings`；禁止用 `baumgarte` 顶替 tau/damping。 |
| 6DOF 动态 atom | P2 末显式子阶段 + 专门测试。 |
| motor/bridge 指针 | `Arc<dyn Motor>`/枚举 + 显式重绑；clone map 去重。 |
| wheel-friction 无 build 路径 | 只做 Data/clone，标 Blocked，不排 solver 工期。 |
| 组直接求解器依赖被排除项 | P7 独立里程碑，先补 group/microstep API。 |
| 验收口号化 | 全部改为表驱动/固定场景/明确阈值（§8）。 |

---

## 8. 验证标准（可执行）

### 8.1 每阶段局部快测

```bash
cargo test -j 1 constraint_atom
cargo test --test constraints_and_queries
cargo test --test determinism
cargo test --test islands_and_warm_starting
cargo bench --bench simulation -- --quick
```

### 8.2 默认路径不变量（每次合并前）

- `tests/determinism.rs` 位级断言与 `GOLDEN_TRACE_30` 不变。
- 49 个集成测试文件 + 763 个源码 `#[test]` 通过。
- 开关关闭时新增族创建返回 `ConstraintError::Unsupported`，无任何求解状态生成。

### 8.3 atom 路径验收（去掉口号）

- P0/P1：逐类型 size/align/next 断言；32 schema 表逐项断言（26 实现 + 6 stub）。
- P2：21 类型表驱动枚举，断言 atoms 顺序与 `ConstraintInfo` 三元组；clone map 去重测试。
- P3：每片断言原子级类型序列、字节长度、results/temps 计数与流长度累加；P3g 补 21 族矩阵（每族 ≥1 例）。两处例外：WheelFriction 无 build 路径（§4.6），矩阵中标注而非计入；6DOF 断言 `实际流长 ≤ ConstraintInfo 预测`，差额 0x100 字节 / 4 temps 登记为 6DOF 预留（`data/six_dof.rs` 的 `get_constraint_info` 额外项），P4 固定场景再闭环。
- P4：固定 5 个场景（ball-socket、hinge+limit、prismatic、ragdoll、6DOF），在内部夹具中与行求解器比较速度及同一欧拉积分后的位置，绝对误差 ≤1e-4、相对误差 ≤1e-3；重复运行逐位一致；两个无共享 body 的约束逐约束与合批串行逐位一致；runtime/结果槽/temps 与 `header.num_temps` 匹配；6DOF 0x100 字节 / 4 temps 预留闭环；P4e 断言 direct 判定与 schema 31 构建，运行时求解显式留 P7。
- P5：开关关闭 `GOLDEN_TRACE_30` 不变；开启按族在 `tests/constraint_atoms_world.rs` 建立独立 `hvk-trace` 基线；重复运行逐位一致；1/2/4 线程与调度后端逐位一致；`enable_warm_starting=false` 清空 atom runtime；Ragdoll 18 / Clearance 14 / motor 10 results 的 runtime 容量断言；WheelFriction 创建成功且步进无效果（矩阵标 Blocked）；不接 `enable_direct_solver` 运行时路径（schema 31 保持 P7 显式 `unimplemented!`）。
- P6：#11 等价 runtime 独立性测试转 Partial；motor/bridge/wrapper clone 测试。
- P7：组求解与逐约束求解容差一致。

### 8.4 合并门禁

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test -j 1
cargo build --release
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps
```

CI 未配置，全部本地执行；失败先在主干复跑归因。

---

## 9. 已拍板与剩余默认

已拍板（2026-12-10）：

1. **布局目标**：结构对齐——保证字段顺序、宽度、对齐与尺寸常量一致，**不承诺 byte 级 blit**；不引入 hkx writer，#10 不解锁。
2. **P7**：作为**独立后续里程碑**，不阻塞 P0–P6 验收。

剩余默认（如无异议按此执行）：

3. **P5 暴露节奏**：按 5a/5b/5c 分批。
4. **Breakable 事件**：P6 做最小 force-exceeded sink；不做 manager 命令队列。

已拍板（2026-12-12，P1 开工前）：

5. **P1 分片**：两片切——P1a（`solver_info.rs` + `solver/body.rs` 累加器与 shifted coords）先行独立验收；P1b（32 schema 框架 = 26 实现 + 6 stub）随后。
6. **README 同步时机**：随 P1 顺手同步 `README.md:326`、`:386` 为「默认行求解器 + opt-in atom 管线」，不再推迟到 P5。

已拍板（2026-12-17，P3 开工前）：

7. **P3 按 schema 类别切 7 片**：P3a 基座 → P3b linear+稳定 → P3c angular → P3d limits+deformable → P3e motors → P3f pulley/special/bridge → P3g 收尾；片内跑原子级单测，家族级验收集中在 P3g。
8. **6DOF 流长判据**：`实际 ≤ 预测` + 差额登记，不要求等长。
9. **SingleConstraintDirectSolver**：P3 只定 schema 布局，判定与 build 归 P4。

已拍板（2026-12-26，P4 开工前）：

17. **P4 切 5 片**：P4a 求解基座与 setup → P4b 迭代数学 + 1D/稳定行 → P4c 剩余族 iterate → P4d Export + 5 场景验收 → P4e Direct 判定 + build；P4 不改 `phys_world` 与现有行求解器。
18. **SingleConstraintDirectSolver 运行时求解归 P7**：P4e 只做判定与 `build/single.rs`（schema 31 构建）；`solveDirectlySingleConstraint` 与 schema 31 export 留 P7；P4 阶段 enable 后 iterate 必须显式失败，不能静默跳过。
19. **P4 固定 5 场景口径**：P4 不改世界，不依赖世界集成阶段；在 `constraint_atom` 内部夹具中用同一初始 body/枢轴/轴构造 atom 与行求解器输入，比较求解后速度，以及同一欧拉积分 `x += v·dt` 后的位置（目标绝对误差 ≤1e-4、相对误差 ≤1e-3；超阈值记录数据交回，不放宽断言）。
20. **真实 header 与预算**：P4a 新增 48B `JacobianHeaderSchema`；stream 容量按 `ConstraintInfo.size_of_schemas + extra_schema_size + (实际 header - 32)` 分配；不改 P3 32B 预测表和既有测试。
21. **P4 工期重估**：原 8–12 天偏紧；P4a–P4d 预计 12–16 天，P4e 2–3 天，单约束 direct 运行时求解并入 P7（+4–6 天）。

已落地（2026-12-17）：

10. **P3a 完成**：`schema/element.rs` 的 diag/non-diag 乘积、`schema/builder.rs` 共享 builder、`schema/stream.rs` 16 对齐流容器，照抄 `hknpJacobianElement.inl` / `hknpJacobianBuilder.h`；`build/` 顶层分派随 P3b 落地（P3a 没有可构建的家族）。`cargo test -j 1 constraint_atom` 299 绿，`cargo test -j 1` 全绿，`GOLDEN_TRACE_30` 与既有轨迹不变。
11. **P3b 完成**：`build/mod.rs`（`BuildInput` + 顶层入口）、`build/dispatch.rs`（27 atom 分派 + 三个 pivot atom + 稳定态）、`build/lin.rs`（PointToPlane）、`build/stable.rs`（BallSocket / StiffSpring + `computeInertiaScaleFactors`）；补齐 `StableBallSocketSchema`/`StableStiffSpringSchema` 的 `setArms`/`setRestLenghts`/`setCurrentError`/`setDamping`/`computeNewPivotAandVectorIfAxisGiven`、`AtomStiffness::convertedTauDampingValues`、`AtomSolverBody::coreQworld`、`rotateQuat`；`ConstraintData` 新增 `buildJacobian`（默认 `unimplemented!`，3 族已覆写）。原子级断言：PointToPlane → `[BilateralUserTau1D]` 64B、BallSocket → `[StableBallSocket]` 128B、StiffSpring → `[StableStiffSpring]` 128B、disabled → `[ShiftSolverResultsPointer]` 16B，均满足 `实际 ≤ ConstraintInfo 预测`（BallSocket 128 ≤ 144）。`cargo test -j 1` 1073 绿，五道门禁全绿。
12. **P3c 完成**：`build/angular.rs` 落地 2dAng / Ang / 3dAng / AngLimit / TwistLimit / AngFriction → schema 11/12/13/14/23（含 `computeScrewAngle`、`calcRelativeAngle`、`normalizeRelativeAngle`）；`BuildInput` 新增 `runtime: Option<&[SolverResults]>`，dispatch 按 `atom.numSolverResults()` 推进 runtime 游标；`StableAngular3DSchema::set_pivots` 落地并移除 `set_data` 里重复的 `set_type`；Hinge / Fixed / Rotational / AngularFriction 四族覆写 `buildJacobian`。复审修复 `SetLocalTransforms` 组合顺序（`input.rotation · atom.rotation`），并把移位平移统一取自 `body.com`（与 `SetLocalTranslations`/`setupStabilization` 同源）；补非单位旋转 / 2dAng BodyA / Ang 单轴 / AngLimit runtime / 跨 atom 游标 / TwistLimit 相对角与回绕用例；删除未使用的 `tauMax` 返回，抽取共享 `skip_solver_results`。原子级断言：Hinge 224B（硬因子 192B）、Fixed 224B、Rotational 144B、AngularFriction 0 扭矩 16B / 有扭矩 144B、AngLimit/TwistLimit 48B（disabled 16B），均满足 `实际 ≤ ConstraintInfo 预测`。`cargo test -j 1 constraint_atom` 328 绿，`cargo test -j 1` 1091 绿，五道门禁全绿。
13. **P3d 完成**：`build/limits.rs` 落地 Lin/Ang Deformable、EllipticalLimit、ConeLimit → schema 24/25/26/30（含 `setInverseMul` 语义的 `qOffsetB = qOffsetAB⁻¹·qOffsetA`、椭圆 `coreQconstraint = coreQworld · baseWfromC`、`ConeLimit::calculateError` 与 spring/damper 有效质量换算）；`schema/stubs.rs` 补 `ConeLimitSchema::init_cone_limit` / `calculate_error`；`schema/stable.rs` 补 `DeformableLin3DSchema` / `DeformableAng3DSchema` 的 `set_strength` / `set_pivots` / `set_offsets` / `set_data`；`data/deformable_fixed.rs` 覆写 `build_jacobian`。复审修复：共享转换/向量 helper 收进 `build/mod.rs`，`DeformableFixed` 流长改用 `assert_stream`，去掉 builder 侧重复归一化（`set_pivots` 已 `setAndNormalize`），补非退化 nlerp / COM+旋转 pivot / 椭圆旋转基 / ConeLimit stiffness 用例。原子级断言：DeformableLin3D 176B、DeformableAng3D 192B、DeformableFixed 368B、EllipticalLimit 112B、ConeLimit 80B（disabled 16B），均满足 `实际 ≤ ConstraintInfo 预测`。`cargo test -j 1 constraint_atom` 340 绿，`cargo test -j 1` 1103 绿，五道门禁全绿。
14. **P3e 完成**：`build/motors.rs` 落地 LinMotor / AngMotor / RagdollMotor（正交集 + SLERP 分支）→ schema 9/15/16，含 `hknpCalcMotorData`（4 种 motor + callback 默认 `targetVelocityFactor=tau`）、`hknp1d{Linear,Angular}VelocityMotorBegin/CommitJacobian`（1D/3D 的 `abs` 与 `data` 字段）；`build/lin.rs` 补 7/8（LinearLimits1D / Friction1D）解锁 Prismatic；`schema/motor_solver_info.rs` 补 `ThreeDAngularMotorSolverInfo`（76B/align4，broken 位域）；`BuildInput` 新增 `motors: BoundMotors`（`Arc<dyn ConstraintMotor>` 由家族 `build_jacobian` 绑定，atom `PtrSlot` 仍仅布局）与 `runtime: Option<InstanceRuntime>`（结果 + motor cache 同一字节缓冲，原子偏移按 SDK 读写，Cells 支持 `&BuildInput` 下更新）；LimitedHinge / Prismatic / Ragdoll 覆写 `build_jacobian`。原子级断言：LinearMotor1D 80B、AngularMotor1D 64B、AngularMotor3D 128B，disabled/unbound 走 `ShiftSolverResultsPointer`；家族流：LimitedHinge 304B（带电机 352B）、Prismatic 368B（带电机 432B）、Ragdoll 368B（SLERP 带电机 480B），均满足 `实际 ≤ ConstraintInfo 预测`。`cargo test -j 1 constraint_atom` 365 绿，`cargo test -j 1` 1128 绿，五道门禁全绿。
15. **P3f 完成**：`build/pulley.rs` 落地 `buildStableSchemaFromPulleyAtom` → schema 32 StablePulley（128B；SDK 无 Pulley1D 的 builder，type 10 仅保留 layout/init）；`build/special.rs` 落地 RackAndPinion（含 screw 分支）与 CogWheel → schema 6 BilateralUserTau1D（各 64B，复用 `build_linear_and_rhs` / `build_linear_and_rhs_for_screw`），`InstanceRuntime` 补 `read_i32`/`write_i32`，运行期角度偏移/prevAngle/revolutionCounter 按 atom 偏移读写（同 `hknpConstraintQueryIn` 的零角度哨兵与 ±π 圈数回绕）；`build/point_to_path.rs` 按 C++ 手写行序列落地 PointToPath（可选 Friction1D → 2×Bilateral1D → 2/3×Angular1D → 开曲线 LinearLimits1D，默认 160B / AllowSpin 224B / ToPath 256B，带摩擦 +64B，均 ≤ 400B 预测；runtime `parametric_position` 偏移 64 回写；`calculate_perpendicular_vector` 提为 `pub(crate)`）；`data/wrapper.rs` 落 Breakable/Malleable 的 `build_jacobian`（Breakable 原样委托；Malleable 按 `strength` 缩放 tau/damping 后委托，对应 `hknpConstraintQueryIn::scaleStrength`）。家族覆写：Pulley / RackAndPinion / CogWheel / PointToPath / Breakable / Malleable。原子/家族断言：Pulley 128B（info 96 + extra 64）、Rack/Cog 64B、PointToPath 各分支流长与 seeded runtime 摩擦 rhs、wrapper 与直接构建等价/按 strength 缩放。`cargo test -j 1 constraint_atom` 387 绿，`cargo test -j 1` 1150 绿（加集成全绿），五道门禁全绿。复审修复：`BuildInput` 新增 `com_a_in_world`（绝对 COM A）供 Pulley 固定支点减（不再误用 shifted `body_a.com`）、`bridge` 绑定并实现 `Atom::Bridge` 委托（未绑定明确 panic）；special 测试改用 `offset_of!`；退化归一化注明安全分叉；补 PointToPath 旋转帧用例；共享 `dispatch` 的 `add`/`matmul`/`rotate` 并改用 `Vec3::length`；`cargo test -j 1 --lib constraint_atom` 390 绿、lib 1153 绿、五道门禁全绿。
16. **P3g 完成**：补齐剩余三族 `build_jacobian`——Clearance（`atom_stream` + `LinMotor` 绑定）、Wheel（`atom_stream` 直通）、SixDof（walk `compiled_atoms` 并绑定 `linear_motors` / `angular_motors`；带电机用例覆盖 LinearMotor1D/AngularMotor1D 与 runtime 初始化字节）；`build/mod.rs` 加 21 族矩阵（20 族逐族断言 schema 类型序列、字节长度、results/temps 计数与含正 `extra_schema_size` 的预测上界；6DOF 断言 `实际 ≤ 预测` 且 info 预留 0x100 字节 / 4 temps；WheelFriction 按 §4.6 标注 Blocked 不计入并加 `should_panic` 锁定无 build 路径）；`data` 默认 `build_jacobian` 的未实现提示与 trait 文档同步；`schema/stubs.rs` 补 `SingleConstraintDirectSolver(31)` 字段偏移（LambdaInfo tau/压缩位域/type/rhs 与 schema 关键偏移）及 `init_single_constraint_solver` 类型断言；复审修复：6DOF `build_jacobian` 补 dirty 断言、矩阵预测上界改为有符号 `extra_schema_size`、`dispatch` 与 trait 未实现提示统一、P3g 表行标 ✅。`cargo test -j 1 --lib constraint_atom` 395 绿、lib 1158 绿、全量测试 0 败，五道门禁全绿。
17. **P4a 完成**：`schema/header.rs` 落地真实 48B `JacobianHeaderSchema`（字段偏移对齐 SDK，含 flag/union/翻转访问器）；`schema/stream.rs` 暴露 `HEADER_BLOCK_SIZE` 与类型读取；`runtime.rs` 的 `AtomRuntime` 按 `allocateRuntime`/`resetRuntime` 语义管理字节，`instance.rs` 完成 `ConstraintInstance` 骨架与 21 族 runtime/结果槽/numTemps 矩阵，`solver_info.rs` 派生 `SolverStepInfo`；`solver/setup.rs` 完成 `setup_constraint(s)`（真实 header、shifted body/base transform、容量与 `div16` 校验、`schemaSizeDiv16` 回写、重复 setup 稳定），`solver/body.rs` 补 `SolverBodyState`。`cargo test -j 1 --lib constraint_atom` 417 绿、lib 1180 绿、全量测试 0 败；`cargo fmt --all -- --check` 与 `cargo clippy --all-targets -- -D warnings` 通过。
18. **P4b 完成**：`solver/internal.rs` 移植并核验 `hknpSolverInternal.h` 投影速度/RHS/apply impulse 数学（修草稿 `clamp_to_max_length`/`clamp_scalar_bounds`、`one_lin_two_ang_diag` 的 `w` lane 覆写与 add 序、`compute_angular_inverse_mass` 求和顺序、`solve_linear_3d` 的 `inverse_sdk`/`armLen` 缩放）；`solver/linear.rs` 落地 1D bilateral / impulse-limit / user-tau / linear limits / friction（保留 SDK 两个极限块共用预读 applied 的语义）；`solver/angular.rs` 落地 1D angular / user-tau / limits / friction（修正 `_setRotatedDir` 的 `.w` RHS lane 公式为 `2*(dir.w*(qw²-1/2)+qw*(q.xyz·dir.xyz))`）；`solver/stable.rs` 落地 stable ball-socket 与 stiff-spring（`computeNewPivotAandVectorIfAxisGiven`、soft limits、`normalizedEnsureUnitLength` 退化回退 `(1,0,0)`）；`solver/iterate.rs` 完成 header/load/store/flip/Shift/SetMass/SetCenterOfMass/Timer/End 遍历、temps/results 游标校验与 1D/stable 分派，P4c 与 schema 31 显式 `unimplemented!`。顺带修正 P3 `setArms`/`normalized_ensure_unit_length` 的 `HK_QUADREAL_1000` 回退方向（`schema/stable.rs`、`build/stable.rs` 及 `build/mod.rs` 断言）与 `runtime.rs` 两处 rustdoc 链接。`cargo test -j 1 --lib constraint_atom` 477 绿（solver 新增 60 条）、lib 1240 绿、全量测试 0 败；`cargo fmt --all -- --check` 与 `cargo clippy --all-targets -- -D warnings` 通过。
19. **P4c 完成**：`solver/linear.rs` 补 `solve_1d_linear_motor`；`solver/angular.rs` 补 `solve_1d_angular_motor` / `solve_stable_angular_3d` / `solve_3d_angular_motor`；`solver/stable.rs` 补 `solve_stable_pulley`；新增 `solver/limits.rs` 落地 deformable lin/ang、elliptical limit、cone limit；`solver/internal.rs` 补 3D angular 公共数学（`generate_jacobian_matrices`、`solve_quat_angular_3d`、`SymmetricMatrix3` LCP、`compute_inverse_virtual_mass_3d_2`）与 SDK clamp/NaN/`DIV_SET_ZERO`/4-bit reciprocal helpers；`solver/iterate.rs` 接通 9 个 schema 分派（9/15/16/23/24/25/26/30/32），schema 31 保持 P7 显式 `unimplemented!`，无 SDK iterate 行的 10/19/20/29 与 Goto 仍显式 panic；7 个家族 setup→iterate 冒烟覆盖全部 9 个 schema，断言 temps/results 消耗不超过 header/runtime 预留。`cargo test -j 1 --lib constraint_atom` 534 绿、lib 1297 绿、全量测试 0 败（含 1 条既有 ignored）；五道门禁全绿。
22. **P4d 完成**：`solver/export.rs` 移植 `hknpConstraintAtomSolver::exportImpl` 与 `hknpSolverExport::{integrateRhs,integrateAngularRhs}`、`ExportAccumulators::use(simpleLastIntegrate)`：export1/2/3、限位 `lastAngle`、motor/摩擦 `usedImpulseFactor`、3D angular motor 3 槽+6 槽跨步、schema 31 已初始化 lambda（含 `hkHalf16` 解码与 AngLimit 角度积分）、`ShiftSolverResultsPointer`、无结果区跳过；无 export 实现的 schema 显式 panic。`solver/tests.rs` 内部夹具用同一初始 body/枢轴/轴构造 atom 与行求解器输入，固定 5 场景（ball-socket、hinge+limit、prismatic、ragdoll、6DOF）在 tau=damping=1 的纯速度投影口径下比较速度与 `x += v·dt` 位置，abs ≤1e-4 + rel ≤1e-3（atom 侧单帧 1 个子步 `dt = DT/8`、`inv_num_steps = 0.125`、32 次迭代的纯速度投影口径收敛到阈值内；6DOF 全轴 Fixed 配置对应行求解器 `FixedJoint`）；并验证重复运行逐位一致、无共享 body 的逐约束与合批串行逐位一致、6DOF `ConstraintInfo` 0x100 字节 / 4 temps 预留闭环、runtime 结果槽/temps 与 `header.num_temps` 匹配。`cargo test -j 1 --lib constraint_atom` 554 绿，五道门禁全绿（一次默认并行 libtest 挂起，重启后复跑全绿，未复现，根因待查）。
23. **P4e 完成**（拍板：R2 tail 结果槽容量冲突推迟 P7、授权修正 P4d `export.rs` half 编码、atoms 暴露用 `atom_vec() -> Vec<Atom>`）：`data/direct.rs` 移植 `isSupportedByDirectSolver`（`hknpConstraintDataUtils.cpp:743-830`：11 种跳过 atom 前缀规则、DOF 表、`dofs∈(1,7) && skip>0` 终判、不看 `is_enabled`），trait 新增 `atom_vec`/`set_num_non_directly_solved_atoms`/`enable_direct_solver`（镜像 `enableDirectSolverImpl`，wrapper 转发+复制计数，`Arc::get_mut` 唯一所有权下共享/null 返回 Err）；21 族各加 `pub num_non_directly_solved_atoms: u8`（pub 为禁改文件 FRU 字面量所迫，doc 警示写入走 setter）。21 族审计矩阵：8 支持族精确 `(skip,dofs)`（BallAndSocket(2,3)/Hinge(2,5)/LimitedHinge(4,6)/Fixed(2,6)/Prismatic(3,6)/Ragdoll(4,6)/Rotational(1,3)/Clearance(5,6)）、10 失败族 Err 且计数保 0、SixDof 4 配置（全 Fixed 通过/Elliptical/中段 Transform/DOF=7 失败）。`schema/stubs.rs` 补 bfloat16 位级工具（`hkBaseTypes.h:256-290` 截断/舍入/解码）与 schema 31 全套 setter（`initialize_lambdas` 6λ tau=damping=0xBF80、`set_arms`、`set_pivot_orientations` .w 打包、`set_angular_lambda` 位域保留 hasSecondRHS、per-lambda tau/damp/rhs 截断编码）；`solver/export.rs` 的 `half_to_f32` 由 IEEE binary16 修正为 bfloat16（P4d 既有缺陷，授权修正，4 处测试常量 0x3c00→0x3f80）。新建 `build/single.rs` 移植 `hknpSingleConstraintDirectSolverSchemaSetup`（`hknpBuildSingleConstraintJacobian.cpp:22-541`）全部 9 case（BALL_SOCKET 误差 `armB−armA+comB`、LIN bodySpaceIndex、LIN_LIMIT 双限 second RHS、2D_ANG 首行取反、ANG 1/2/3 轴、3D_ANG pivot .w、ANG_LIMIT `runtime[cursor+λ]` 解缠+rhs+clamp±2π、TWIST/CONE_LIMIT）+ `setTauAndDamping` 两分支 + 收尾（assert λ≤6、+320B、最后写 type、游标 +6 槽不写内存；R2 越界/None 走 C++ null-runtime 分支不解缠不 panic）。截断限制挂 `InstanceRuntime`（新字段默认 255 sentinel，`data/wrapper.rs` 等禁改文件的 `BuildInput` 完整字面量零破坏）；`build/dispatch.rs` 循环按限制截断+tail 追加；`instance.rs` 新增 `direct_solver_atoms_to_skip` 镜像 `_initCommon` 含 **skip<8 硬断言**（C++ bits5..7 打包限制，release 下拒绝 C++ 会静默溢出的配置）；`solver/setup.rs` 接线。9 支持族端到端断言（类型序列末尾 31、流长 prefix+320、`schema_size_div16`、≤容量、temps+6；Prismatic LinLimit ±REAL_MAX 跳过只生 5λ）、逐 λ 字段断言、R8 seeded 游标验证、小 runtime 族 build 不 panic、direct 开启 setup→iterate 端到端 `should_panic`（锁定拍板 #18）、SixDof skip=9 实例断言。独立 reviewer PASS（0 阻塞/1 重要/3 建议）：重要项为 `data/mod.rs` re-enable「Known divergence」注释失实（C++ `getConstraintInfoUtil` 无条件暴露全流 atoms，二次 enable 同样幂等），已修正为一致行为记载；建议项（instance 硬断言理由注释、`f32::clamp` NaN 语义复核、`debug_assert` release 测试口径）留 P7。direct 关闭路径逐位不变（skip=0→sentinel 255→全量循环）。`cargo test -j 1 --lib constraint_atom` 620 绿、lib 1383 绿、全量测试 0 败，五道门禁 + determinism(6)/glam_parity(6) 全绿。审查报告：`docs/p4e-code-review.md`。

已拍板（2027-01-02，P5 开工前）：

24. **P5 切 9 片**：P5a 接缝基座 → P5b 世界 atom 阶段 + 平移/稳定基础族（BallAndSocket/StiffSpring/PointToPlane）→ P5c Hinge/LimitedHinge/Fixed → P5d Ragdoll+Prismatic → P5e SixDof+Wheel → P5f 新族一（Pulley/Rotational/AngularFriction/DeformableFixed）→ P5g 新族二（RackAndPinion/CogWheel/LinearSlack）→ P5h PointToPath/Breakable/Malleable → P5i WheelFriction 特例 + 收尾；批次映射 5a=P5b–P5c、5b=P5d–P5e、5c=P5f–P5i；工期重估 18–26 天。
25. **阶段位置与并行口径**：atom 阶段放在 contacts→row joints 结果合并后、速度写回前，串行 world 级执行；不改 `IslandSolveBuffers`、不把 `ConstraintInstance` 送入 pooled 闭包（避免 `ConstraintData`/`AtomRuntime` 的 `Send+Sync` 重构）；1/2/4 线程与调度后端仍逐位一致；与 §4.3 原“岛内阶段”的差异已在该节标注修订。
26. **子步/积分口径**：新增 `WorldCinfo.solver_microsteps`（默认 1）；atom 路径按 C++ `setStepInfo` 把 `solver_iterations` 视为 `num_steps`、`sub_step_delta_time = delta_time / num_steps`；循环 `num_steps × micro_steps`，最后一次 iterate 后 export 一次；沿用步末一次 `motion.integrate(delta_time)` 与步首一次重力施加，不做子步间 `subIntegrate`、atom 侧不再注入重力；作为与 C++ 的已知偏差记入新基线。
27. **存储与 API 形态**：保留 `joints: Vec<Option<JointSlot>>`（10 个旧族，`Copy` 不变）；新增同槽索引 `atom_constraints` 侧表（旧族开开关时挂 `ConstraintInstance`，新族槽位 `joints[slot]=None`）；旧 `create_*` 签名不变，新族用 `try_create_* -> Result<_, ConstraintError>`；`ConstraintError` 至少 `{ Unsupported, InvalidBody, InvalidData }`（`Unsupported` 为稳定变体）；wrapper 通过新增 `ConstraintCinfo` 组合枚举（含旧族与新族 Cinfo）支持。
28. **runtime/warm-start 与门禁**：新族默认 `exportable = true`；开关开启且 `enable_warm_starting=false` 时每步 setup 前 `reset_state()` 清整段 runtime；disable/destroy 清空侧表；Cinfo setter 变更经脏标记在 setup 前重建 Data 并断言 runtime 大小不变（6DOF 调 `update_dirty_atoms()`）；新族基线进 `tests/constraint_atoms_world.rs`；不接 `enable_direct_solver` 运行时路径（schema 31 保持 P7 显式 `unimplemented!`）；每片完成执行 §8.4 五道门禁与 §8.3 P5 验收。

---

## 10. 需同步的文档

- `README.md:386`、`README.md:602`、`README.md:986`：从“不做/未移植”改为“默认行求解器 + opt-in atom 管线”。
- `src/phys_solver/mod.rs:8`、`src/phys_solver/constraint/mod.rs:9-46`、`src/phys_solver/constraint/types.rs:195`、`src/phys_world/mod.rs:99`。
- `docs/phase9-test-matrix.md`：P6 后 #11 → Partial（注明 VDB 未移植）；#10 维持 Blocked（hkx writer）。
- `docs/performance-baseline.md`：新增 atom 路径章节，记录开关开/关两组数据。
- 实现完成后本规格归档或并入架构文档。