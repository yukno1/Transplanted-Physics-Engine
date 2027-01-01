# P4e 代码审查报告

## 结论：PASS

**审查对象**：git 工作区未提交改动，基准 commit `93279a4`（P4d 完成），28 个修改文件 + 2 个新文件（`build/single.rs`、`data/direct.rs`），+1373 / −71 行，全部位于 `src/phys_solver/constraint_atom/**`。交付内容：`docs/constraint-atom-plan.md` 的 **P4e：Direct 判定 + build**。
**审查方式**：独立 reviewer 子 agent（`oil-code-review` 独立深审档位：核心数值逻辑 + 跨模块改动），只读；所有 C++ 母本亲自打开比对（`hknpConstraintDataUtils.cpp:743-830`、`hknpBuildSingleConstraintJacobian.cpp:22-541`、`hknpBuildJacobiansFromAtoms.cpp:74-135`、`hkBaseTypes.h:256-345`、`hknpStableSchemas.inl:84-165/540-563`、`hknpStableSchemas.h:52-168`、`hknpConstraint.cpp:14-36/105-120`、`hknpConstraint.h:141-150`、`hknpConstraintData.cpp:14-36/59-73`、`hknpWrappedConstraintData.cpp:97-111`）。

**reviewer 亲测**：

| 命令 | 退出码 | 结果 |
|---|---|---|
| `cargo fmt --all -- --check` | 0 | 无差异 |
| `cargo clippy --all-targets -- -D warnings` | 0 | 无警告 |
| `cargo test -j 1 --lib constraint_atom` | 0 | 620 passed / 0 failed（763 filtered out） |
| `cargo test -j 1 --lib` | 0 | 1383 passed / 0 failed |
| `cargo test -j 1 --test determinism --test glam_parity` | 0 | 6 + 6 passed / 0 failed |

reviewer 未复跑 `cargo build --release` / `cargo doc -D warnings` / bench（按局部快测口径）；主 agent 已另行复跑五道门禁全绿（fmt / clippy / `cargo test -j 1` 全量 0 败 / release build / `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`）。

---

## 阻塞问题（Must Fix）

无。

---

## 重要改进（Should Fix）

1. **S1：`data/mod.rs` 的「Known divergence」记载与 C++ 事实不符（纯文档错误，代码行为正确）** — `src/phys_solver/constraint_atom/data/mod.rs:347-351`
   - 原注释声称：C++ 经已被 skip 计数截断的 `getConstraintInfo` 判定，故 re-enable 已启用的 data 会 FAILURE；本 port 重判全流故幂等。
   - 实证：C++ `getConstraintInfoUtil`（`hknpConstraintData.cpp:60-61`）**无条件**设 `infoOut.m_atoms = atoms`、`m_sizeOfAllAtoms = sizeOfAllAtoms`（全流）；skip 截断只作用于其后的 schema 累积 `for` 循环（`hknpConstraintData.cpp:68-73`）。`isSupportedByDirectSolver` 只消费 `m_atoms`/`m_sizeOfAllAtoms`（`hknpConstraintDataUtils.cpp:761-770`），因此 **C++ 二次 enable 同样走全流判定、同样幂等成功**——所述背离不存在。
   - 处置：主 agent 已按 reviewer 建议修正该段注释（改为「re-enable 在 C++ 与本 port 中均幂等」），并亲自核对 `hknpConstraintData.cpp:59-73` 与引证相符；纯注释改动，不触发新一轮复审。

---

## 建议（Nice to Have，留 P7）

1. **N1**：skip<8 断言在两处镜像强度不一——数据层 `pack_num_non_directly_solved_atoms`（`data/mod.rs:541-548`）用 `debug_assert!`，实例层（`instance.rs`）用硬 `assert!`。硬断言是有意加严且更安全（C++ release 下 `9<<5` 会溢出 `hkUint8` 静默污染 temps 位域，Rust 拒绝），但理由目前只写在测试注释里，建议在断言旁补一句注释，防止后人「统一」成 `debug_assert`。
2. **N2**：`build/single.rs` ANG_LIMIT 的 `error.clamp(-TWO_PI, TWO_PI)`——`f32::clamp` 与 `hkMath::clamp`（SSE min/max）在 NaN 输入下的传播语义可能不同。仅退化 NaN 输入可触发、仅 opt-in direct 路径触及，风险极低；P7 实现 direct 运行时求解时一并复核。
3. **N3**：setter 的 `should_panic` 测试依赖 `debug_assert!`，`cargo test --release` 下将不 panic 而失败。属仓库既有镜像约定（HK_ASSERT→debug_assert），仅提示 release 测试场景。

---

## 逐项核验结论

1. **闭环**：✅ P4e 验收项全部落地。21 族审计矩阵（8 支持族精确 `(skip,dofs)` + 10 失败族 + SixDof 4 配置 + 2 wrapper，`every_family_is_covered_by_the_matrix` 锁计数）；schema 31 断言完备（类型序列末尾 31、流长 prefix+320、`header.schema_size_div16`、容量守卫、temps+6）；iterate 显式失败为既有 `unimplemented!("runtime direct solver solve is P7")`（`iterate.rs:377-378`）+ 新增端到端 `should_panic`；**无 solveDirectly 本体**，运行时求解未越界提前实现（符合拍板 #18）。
2. **C++ 忠实度**：✅ 抽查超出要求。判定函数的跳过表（11 种）/DOF 表（含 Ang 动态轴数）/前缀规则/`(1,7)` 开区间/`skip>0`/空流早退/忽略 `is_enabled` 与母本逐条一致；`build/single.rs` 全部 9 个 case 比对无误——含 BALL_SOCKET 误差 `armB−armA+comB` 与写序、LIN_LIMIT 的 C++ `for`-`ii++` 惯用法到 `generated` 标志的等价改写（三种 break/无 break 情形逐一代入验证）、ANG_LIMIT 的 `runtime[cursor+lambdaIndex]` 解缠 + `setCurrentRHS` + clamp±2π + second RHS 的 `<twoPi` 附加检查（TWIST/CONE 无此检查，与 C++ 一致）、CONE_LIMIT 的 `<=PI && (ii==1||limits[ii]>=0)` 门与 `cross(ref,twist)` 轴向、setTauAndDamping 两分支、收尾（assert≤6 → type 最后落盘 → 游标 +6 槽；C++ 先推流指针再写 type，字节结果相同）。bf16 三转换与 `hkBaseTypes.h` 位级一致（截断 `>>16`；舍入 `×(1+2⁻⁸)` 单次乘法后截断，`-1.0→0xBF80` 手算验证；解码 `<<16`）；`initialize_lambdas`/`setArms`/`setPivotOrientations`/`setAngularLambda`（1/1/2/2/2 位域且保留 hasSecondRHS）均与母本一致；wrapper 转发+计数复制、`_initCommon` 镜像、skip<8、0→255 sentinel（`hknpConstraint.h:146-150`）全部对上。两处 C++ 死计算省略有注释，属实。
3. **确定性/位数兼容**：✅ direct 关闭时 `skip=0 → sentinel 255 → min(255,len)=len`，dispatch 循环逐位等价旧行为；`InstanceRuntime` 新字段经 `new()` 默认 255，既有调用点（含禁改文件的 BuildInput 字面量路径）不受影响；setup.rs 仅链式加参；export.rs 改动严格限于 half 解码（拍板授权），schema 31 行在默认路径不可达；无数学重排。实测 determinism 6/6、glam_parity 6/6 绿。
4. **设计背离**：✅ 基本合理。截断限制挂 `InstanceRuntime` 而非 `BuildInput` 的理由经核实成立（`InstanceRuntime` 只经 `new()` 构造，对既有字面量调用点零破坏），未泄漏到接触路径与行求解器；pub 字段风险受控（u8 天然 <256，instance 层硬断言兜底，doc 警示到位）；acos/atan2 用 f32 标准函数与仓库既有约定一致且有注释；wrapper 对 null/共享 Arc 返回 Err（C++ 为 UB）是已文档化的安全背离。唯一问题是 re-enable 背离的记载本身失实（S1，已修正）。
5. **测试质量**：✅ 断言锁精确值而非 tautology（(skip,dofs) 对、lambda 类型全序列、bf16 位模式、流长、header 字段、R8 用 cursor=2 区分 slot 0/2 真验证偏移、tail 不写 runtime 的逐字节前后对比）；全部 `should_panic` 带 `expected` 精确子串；9 支持族端到端矩阵无遗漏（含 Prismatic LinLimit 因 ±REAL_MAX 被跳过只生 5λ 的行为锁定）；无重复实现（bf16 单源于 stubs.rs 由 export 复用；`calc_relative_angle`/`compute_screw_angle` 复用既有 parity 代码）；文件规模合理。
6. **越界改动**：✅ 无。全部改动在 `src/phys_solver/constraint_atom/**`；未触 phys_world、行求解器、接触路径；未向 `../original` 写入；`Cargo.toml`/`Cargo.lock` 未动；无新依赖。

---

## 与 C++ 的已知背离（实现方申报 + reviewer 核实）

1. 截断限制载体为 `InstanceRuntime` 而非 `BuildInput`（禁改文件边界所迫，已文档化）。
2. CONE_LIMIT 角用 clamp 后的 `f32::acos`、ANG_LIMIT/twist 用 `f32::atan2`，非 Havok `quadAcos/quadAtan2` 多项式；确定性，仅 direct 开启路径触及，与仓库既有约定一致。
3. R2 回退：ANG_LIMIT 读 runtime 槽越界或 runtime 为 None 时走 C++ null-`m_constraintRuntime` 分支（不解缠、不 panic、不扩 runtime），推迟 P7（拍板 #18）。
4. lambda 溢出：C++ `HK_ASSERT(lambdaIndex≤6)` 保留为循环后断言；safe Rust 下第 7 个 lambda 写入先触发 `lambda_infos[6]` 越界 panic（有效守卫），断言为文档化后备。
5. C++ 死计算（ANG nrAxis==1 与 processAngularHolonomics 的未用 `constrainedAxisBinW`、CONE_LIMIT 未用 `refPerpAxisBinW`）省略并注释。
6. 实例级 skip<8 用硬 `assert!`（C++ release 下 `HK_ASSERT` 不生效会静默溢出位域），有意加严。

## 规则沉淀评估

无需新增规则。S1（对母本行为的文档化断言失实）属个案；若后续再出现「Known divergence 记载未经母本逐行验证」的情况（≥2 次），可考虑在 REVIEWER.md 增补「背离声明必须附母本 file:line 反证」条目。
