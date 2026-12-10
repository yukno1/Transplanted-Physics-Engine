# 性能基线与 SIMD 优化记录

> 本文件是 SIMD/性能阶段的可复现基线。基准只用于同一环境下的相对比较，不承诺绝对耗时；C++ 黄金轨迹仍因原版 SDK 无可构建链而阻塞，本阶段只与 Rust 标量路径做逐位对照。

## 1. 测试环境

| 项 | 值 |
|---|---|
| 日期 | 2026-11-24 |
| 仓库状态 | `84421d0` 之后的优化工作区；基线采集时未改动 `src/base_math` |
| OS | Microsoft Windows NT 10.0.26300.0 |
| CPU | 12th Gen Intel(R) Core(TM) i9-12900H |
| Rust | `rustc 1.102.0-nightly (3ef0c22cd 2026-11-11)` |
| Cargo | `cargo 1.102.0-nightly (c07ac2c4d 2026-11-06)` |
| 工程布局 | 单 crate；`edition = "2024"`，`rust-version = "1.85"`，零外部依赖 |
| 命令 | `cargo bench --bench simulation -- --quick` / `cargo bench --bench simulation` |

## 2. 基准参数

| 参数 | quick | full |
|---|---:|---:|
| `broadphase_count` | 64 | 512 |
| `broadphase_iterations` | 3 | 10 |
| `gjk_iterations` | 200 | 2000 |
| `narrowphase_iterations` | 200 | 2000 |
| `solver_iterations` | 5 | 20 |
| `fall_bodies` / `fall_steps` | 16 / 10 | 64 / 60 |
| `stack_steps` | 30 | 120 |
| `query_iterations` | 200 | 2000 |
| `joint_bodies` / `joint_steps` | 8 / 10 | 24 / 60 |
| `math_iterations`（新增） | 100,000 | 2,000,000 |

基准输出格式保持 `# hvk-bench v1` 与 `name\tvalue\tunit\tdetail` 四列。场景类指标沿用 `ms/iter`、`ms/step`，新增数学微基准使用 `us/iter` 以显示亚微秒差异。

## 3. 原始基线：优化前场景基准

在加入微基准前采集，用于确认新增微基准没有改变既有场景指标的可比性。

### quick

```text
# hvk-bench v1 quick=true
# name	value	unit	detail
broadphase_grid	0.027	ms/iter	bodies=64 pairs=156
gjk_sphere_pair	0.000	ms/iter	separated
gjk_box_pair	0.000	ms/iter	separated
narrowphase_box_pairs	0.001	ms/iter	overlapping
solver_contact_pair	0.000	ms/iter	2 bodies, 1 contact, 4 iterations
world_fall_n	0.055	ms/step	bodies=16 contacts=15
world_fall_n_parallel	0.026	ms/step	bodies=16 contacts=15
world_stack_10	0.012	ms/step	bodies=10 contacts=3
raycast_world	0.004	ms/iter	bodies=17 hits=201
shape_cast_world	0.001	ms/iter	bodies=1 hits=201
joint_chain_ragdoll	0.027	ms/step	bodies=9 joints=8
```

### full

```text
# hvk-bench v1 quick=false
# name	value	unit	detail
broadphase_grid	0.244	ms/iter	bodies=512 pairs=1906
gjk_sphere_pair	0.000	ms/iter	separated
gjk_box_pair	0.000	ms/iter	separated
narrowphase_box_pairs	0.001	ms/iter	overlapping
solver_contact_pair	0.000	ms/iter	2 bodies, 1 contact, 4 iterations
world_fall_n	0.064	ms/step	bodies=64 contacts=24
world_fall_n_parallel	0.172	ms/step	bodies=64 contacts=24
world_stack_10	0.016	ms/step	bodies=10 contacts=8
raycast_world	0.004	ms/iter	bodies=17 hits=2001
shape_cast_world	0.002	ms/iter	bodies=1 hits=2001
joint_chain_ragdoll	0.051	ms/step	bodies=25 joints=24
```

## 4. 原始基线：加入微基准后

微基准使用逐次变化的输入，避免 LLVM 把常量运算提升出循环。以下数据作为 SIMD 改造的直接比较对象。

### quick

```text
# hvk-bench v1 quick=true
# name	value	unit	detail
math_vector4_add	0.0013	us/iter	iterations=100000
math_vector4_mul	0.0012	us/iter	iterations=100000
math_vector4_dot3	0.0018	us/iter	iterations=100000
math_vector4_normalize3	0.0016	us/iter	iterations=100000
math_quaternion_mul	0.0083	us/iter	iterations=100000
math_matrix3_mul_vec	0.0015	us/iter	iterations=100000
math_aabb_include_point	0.0027	us/iter	iterations=100000
broadphase_grid	0.028	ms/iter	bodies=64 pairs=156
gjk_sphere_pair	0.000	ms/iter	separated
gjk_box_pair	0.000	ms/iter	separated
narrowphase_box_pairs	0.001	ms/iter	overlapping
solver_contact_pair	0.000	ms/iter	2 bodies, 1 contact, 4 iterations
world_fall_n	0.033	ms/step	bodies=16 contacts=15
world_fall_n_parallel	0.025	ms/step	bodies=16 contacts=15
world_stack_10	0.012	ms/step	bodies=10 contacts=3
raycast_world	0.003	ms/iter	bodies=17 hits=201
shape_cast_world	0.001	ms/iter	bodies=1 hits=201
joint_chain_ragdoll	0.023	ms/step	bodies=9 joints=8
```

### full

```text
# hvk-bench v1 quick=false
# name	value	unit	detail
math_vector4_add	0.0012	us/iter	iterations=2000000
math_vector4_mul	0.0014	us/iter	iterations=2000000
math_vector4_dot3	0.0014	us/iter	iterations=2000000
math_vector4_normalize3	0.0016	us/iter	iterations=2000000
math_quaternion_mul	0.0085	us/iter	iterations=2000000
math_matrix3_mul_vec	0.0024	us/iter	iterations=2000000
math_aabb_include_point	0.0044	us/iter	iterations=2000000
broadphase_grid	0.387	ms/iter	bodies=512 pairs=1906
gjk_sphere_pair	0.000	ms/iter	separated
gjk_box_pair	0.000	ms/iter	separated
narrowphase_box_pairs	0.001	ms/iter	overlapping
solver_contact_pair	0.000	ms/iter	2 bodies, 1 contact, 4 iterations
world_fall_n	0.088	ms/step	bodies=64 contacts=24
world_fall_n_parallel	0.283	ms/step	bodies=64 contacts=24
world_stack_10	0.017	ms/step	bodies=10 contacts=8
raycast_world	0.004	ms/iter	bodies=17 hits=2001
shape_cast_world	0.001	ms/iter	bodies=1 hits=2001
joint_chain_ragdoll	0.054	ms/step	bodies=25 joints=24
```

## 5. 热点判断

- `math_quaternion_mul` 是微基准中明显最贵的单项（约 8.3–8.5 ns/iter），由 16 次标量乘加与交叉项组成，是首要观察对象。
- `math_aabb_include_point` 与 `math_matrix3_mul_vec` 次之，但它们分别包含分支/方法与 3 次点乘；是否向量化取决于逐位对照结果。
- `math_vector4_add` / `math_vector4_mul` 已接近单次函数调用量级；SSE2 版本只有在编译器未自动标量展开时才可能体现收益。
- 整场景指标噪声较大（同一环境下 `broadphase_grid` 从 0.244 到 0.387 ms/iter），因此优化验收以“微基准趋势 + 世界 trace 逐位不变”为主，不以单次绝对耗时作结论。

## 6. 后续更新约定

每完成一个 SIMD 阶段，在本文件追加一节，记录：

1. 改动范围（只改了哪些数学方法）；
2. quick/full 原始输出；
3. 与本章 §4 基线的相对变化；
4. 逐位对照测试与 `hvk-trace v1` 结果；
5. 未达成收益时的结论（保留代码或回退）。

## 7. SIMD 阶段结果（2026-11-24）

### 7.1 落地范围

- `src/base_math/simd.rs`：零依赖内部 helper。`x86_64` 上用 SSE2 实现 `add/sub/mul/div/neg/add_mul/sub_mul/abs/flip_sign`；非 `x86_64` 与全部 `f64` 走标量参考路径。
- `src/base_math/vector.rs`：`Vector4`/`Vector4d` 的公开 API 不变，分量算术改走 helper。
- 明确**不**向量化的部分：
  - 点积、叉积、水平求和、归一化：水平归约会改变加法顺序，破坏 `hvk-trace v1` 位级基线；
  - `min`/`max`：Rust 的 NaN/带符号零规则与 `_mm_min_ps` 不同；
  - 比较掩码与 `select`：实测令 `math_aabb_include_point` 从约 0.0027 退化到 0.0086 us/iter（约 3 倍），已回退为标量；
  - 四元数乘法、矩阵乘向量、AABB：微基准未显示稳定收益，保持原运算顺序并在源码中注明原因。
- AVX2、NEON、运行时特性检测、FMA 与本轮无关，未启用。`sin`/`cos`/`sqrt` 仍来自 `std`，只做容差断言。

### 7.2 最终 quick 输出

```text
# hvk-bench v1 quick=true
# name	value	unit	detail
math_vector4_add	0.0012	us/iter	iterations=100000
math_vector4_mul	0.0012	us/iter	iterations=100000
math_vector4_dot3	0.0012	us/iter	iterations=100000
math_vector4_normalize3	0.0013	us/iter	iterations=100000
math_quaternion_mul	0.0076	us/iter	iterations=100000
math_matrix3_mul_vec	0.0013	us/iter	iterations=100000
math_aabb_include_point	0.0025	us/iter	iterations=100000
broadphase_grid	0.019	ms/iter	bodies=64 pairs=156
gjk_sphere_pair	0.000	ms/iter	separated
gjk_box_pair	0.000	ms/iter	separated
narrowphase_box_pairs	0.001	ms/iter	overlapping
solver_contact_pair	0.000	ms/iter	2 bodies, 1 contact, 4 iterations
world_fall_n	0.026	ms/step	bodies=16 contacts=15
world_fall_n_parallel	0.019	ms/step	bodies=16 contacts=15
world_stack_10	0.009	ms/step	bodies=10 contacts=3
raycast_world	0.003	ms/iter	bodies=17 hits=201
shape_cast_world	0.001	ms/iter	bodies=1 hits=201
joint_chain_ragdoll	0.016	ms/step	bodies=9 joints=8
```

### 7.3 最终 full 输出

```text
# hvk-bench v1 quick=false
# name	value	unit	detail
math_vector4_add	0.0012	us/iter	iterations=2000000
math_vector4_mul	0.0012	us/iter	iterations=2000000
math_vector4_dot3	0.0015	us/iter	iterations=2000000
math_vector4_normalize3	0.0015	us/iter	iterations=2000000
math_quaternion_mul	0.0076	us/iter	iterations=2000000
math_matrix3_mul_vec	0.0013	us/iter	iterations=2000000
math_aabb_include_point	0.0026	us/iter	iterations=2000000
broadphase_grid	0.243	ms/iter	bodies=512 pairs=1906
gjk_sphere_pair	0.000	ms/iter	separated
gjk_box_pair	0.000	ms/iter	separated
narrowphase_box_pairs	0.001	ms/iter	overlapping
solver_contact_pair	0.000	ms/iter	2 bodies, 1 contact, 4 iterations
world_fall_n	0.052	ms/step	bodies=64 contacts=24
world_fall_n_parallel	0.182	ms/step	bodies=64 contacts=24
world_stack_10	0.016	ms/step	bodies=10 contacts=8
raycast_world	0.003	ms/iter	bodies=17 hits=2001
shape_cast_world	0.001	ms/iter	bodies=1 hits=2001
joint_chain_ragdoll	0.041	ms/step	bodies=25 joints=24
```

### 7.4 与 §4 基线的对比和结论

- `math_vector4_add` / `math_vector4_mul`：0.0012–0.0013 → 0.0011–0.0012 us/iter，处在噪声范围内；SSE2 路径不劣化，但也没有显著收益。
- `math_quaternion_mul`：0.0083/0.0085 → 0.0076/0.0076 us/iter，小幅波动，不足以证明 SIMD 重写四元数有稳定收益；保持标量。
- `math_aabb_include_point`：0.0027/0.0044 → 0.0025/0.0026 us/iter；中间曾因比较掩码向量化退化到 0.0086，回退后恢复。
- 整场景指标在噪声范围内波动（`broadphase_grid` 0.387 → 0.243 ms/iter 与早期 0.244 基线同量级），不把单次差值归因为 SIMD。
- 确定性门禁：`src/base_math/tests/simd_parity.rs` 6 个测试逐位比较特殊浮点值、比较掩码、归约与 AABB；`tests/determinism.rs` 的 `GOLDEN_TRACE_30` 固定 trace 未漂移；`cargo clippy --all-targets -- -D warnings` 通过。
- 结论：保留 x86_64 SSE2 分量算术路径作为后端骨架；本阶段只宣称“与 Rust 标量路径逐位一致”，不宣称与 C++ 或真实 `.hkx` 资产逐位等价。

## 8. 持久池 + 确定性任务图阶段（2026-11-24）

### 8.1 落地范围

- `World` 持有可选 `Arc<ThreadPool>`：`set_thread_pool` / `clear_thread_pool` / `thread_pool`；`step_with_threads(dt, n)` 在 `n > 1` 时惰性创建（或按需扩容到至少 `n` 个 worker）并复用同一池，`step(dt)` 不创建也不使用池。
- `src/phys_world/tasks.rs` 用 `TaskGraph` 表达两个计算阶段：窄相候选分块、按岛求解分块。每个 chunk 写入带索引的结果槽，依赖的 merge task 按候选/岛索引排序后回写；同阶段任务只读取不可变快照，结果归并始终在调用线程完成。
- 保持串行：重力、trigger/post-collide/post-solve 事件派发、接触行构建与修改器、warm-start 回写、速度回写、休眠计时、积分。共享 motion 的积分仍只执行一次，避免借用与顺序变化。
- 保留小场景阈值：候选 `<32` 走串行窄相，岛数 `<2` 走串行岛求解；`collect_contacts_parallel` 公共 API 仍使用 scoped 分块，便于对比。
- `benches/simulation.rs` 新增 `world_fall_n_persistent_pool`（显式预建 4 线程池），输出格式仍为 `# hvk-bench v1`。

### 8.2 最终 quick 输出

```text
# hvk-bench v1 quick=true
# name	value	unit	detail
math_vector4_add	0.0012	us/iter	iterations=100000
math_vector4_mul	0.0011	us/iter	iterations=100000
math_vector4_dot3	0.0013	us/iter	iterations=100000
math_vector4_normalize3	0.0015	us/iter	iterations=100000
math_quaternion_mul	0.0084	us/iter	iterations=100000
math_matrix3_mul_vec	0.0013	us/iter	iterations=100000
math_aabb_include_point	0.0025	us/iter	iterations=100000
broadphase_grid	0.020	ms/iter	bodies=64 pairs=156
gjk_sphere_pair	0.000	ms/iter	separated
gjk_box_pair	0.000	ms/iter	separated
narrowphase_box_pairs	0.001	ms/iter	overlapping
solver_contact_pair	0.000	ms/iter	2 bodies, 1 contact, 4 iterations
world_fall_n	0.030	ms/step	bodies=16 contacts=15
world_fall_n_parallel	0.038	ms/step	bodies=16 contacts=15
world_fall_n_persistent_pool	0.025	ms/step	bodies=16 contacts=15 threads=4 task-graph
world_stack_10	0.010	ms/step	bodies=10 contacts=3
raycast_world	0.003	ms/iter	bodies=17 hits=201
shape_cast_world	0.001	ms/iter	bodies=1 hits=201
joint_chain_ragdoll	0.017	ms/step	bodies=9 joints=8
```

### 8.3 最终 full 输出

```text
# hvk-bench v1 quick=false
# name	value	unit	detail
math_vector4_add	0.0011	us/iter	iterations=2000000
math_vector4_mul	0.0010	us/iter	iterations=2000000
math_vector4_dot3	0.0013	us/iter	iterations=2000000
math_vector4_normalize3	0.0014	us/iter	iterations=2000000
math_quaternion_mul	0.0077	us/iter	iterations=2000000
math_matrix3_mul_vec	0.0014	us/iter	iterations=2000000
math_aabb_include_point	0.0027	us/iter	iterations=2000000
broadphase_grid	0.219	ms/iter	bodies=512 pairs=1906
gjk_sphere_pair	0.000	ms/iter	separated
gjk_box_pair	0.000	ms/iter	separated
narrowphase_box_pairs	0.001	ms/iter	overlapping
solver_contact_pair	0.000	ms/iter	2 bodies, 1 contact, 4 iterations
world_fall_n	0.076	ms/step	bodies=64 contacts=24
world_fall_n_parallel	0.104	ms/step	bodies=64 contacts=24
world_fall_n_persistent_pool	0.082	ms/step	bodies=64 contacts=24 threads=4 task-graph
world_stack_10	0.016	ms/step	bodies=10 contacts=8
raycast_world	0.003	ms/iter	bodies=17 hits=2001
shape_cast_world	0.001	ms/iter	bodies=1 hits=2001
joint_chain_ragdoll	0.039	ms/step	bodies=25 joints=24
```

### 8.4 对比与结论

- 与 §7.3 的 `world_fall_n_parallel` 相比，full 从 0.182 降到 0.104（惰性池） / 0.082 ms/step（显式预建池）；quick 从 0.019 升到 0.038 / 0.025 ms/step。整场景计时噪声较大，不把单次差值单独归因于任务图；可确认的是每步不再创建 scoped worker。
- 任务图本身有提交和两次 barrier 的开销，小场景（`world_stack_10`、`joint_chain_ragdoll`）不追求加速；保留 `<32` 候选与 `<2` 岛的串行阈值。
- 确定性门禁：`tests/sleeping_and_parallel_solving.rs` 的 `explicit_persistent_pool_matches_single_threaded` 在 36 球场景比较 120 步 `hvk-trace v1`；`thread_pool_is_lazy_and_grows_with_requested_threads` 覆盖池生命周期；`tests/determinism.rs::pooled_task_graph_trace_matches_scalar_golden` 断言 30 步输出等于 `GOLDEN_TRACE_30`。原 `parallel_island_solving_matches_single_threaded` / `parallel_solving_with_warm_starting_and_joints_is_bitwise_identical` 与 `phys-world` 单元 `step_with_threads_matches_single_threaded` 仍全绿。
- 结论：保留持久池 + 确定性任务图作为后续完整物理任务图的调度骨架；本阶段只宣称“与 Rust 单线程路径逐位一致”，不宣称与 C++、真实 `.hkx` 资产或真实 VDB 轨迹逐位等价。

## 9. 优先级与 work-stealing 后端阶段（2026-11-25）

### 9.1 落地范围

- `TaskExecutor` 提供对象安全提交接口；`ThreadPool` 实现 FIFO 后端，新增 `WorkStealingPool` 使用每 worker 本地 deque、固定轮转投递和固定顺序窃取，worker panic 被捕获以保持工作线程可用，并通过 `JobHandle` 传播失败。
- `TaskGraph::execute_layered_with_priority` 保持拓扑层与 barrier 不变；开启优先级时仅在同一层内按优先级降序、任务 id 升序提交。世界层 compute chunk 使用 `High`、merge 使用 `Medium`，保证启用/禁用优先级时同层顺序都确定。
- `World` 新增 `SchedulerConfig` / `ExecutorKind` 与 `set_scheduler_config` / `set_executor` / `clear_executor` / `step_with_scheduler`；默认 `step` / `step_with_threads` 仍走原 FIFO 非优先级路径。
- `benches/simulation.rs` 新增 `world_fall_n_priority_pool`、`world_fall_n_work_stealing`、`world_fall_n_priority_work_stealing`。

### 9.2 最终 quick 输出

```text
# hvk-bench v1 quick=true
# name	value	unit	detail
math_vector4_add	0.0012	us/iter	iterations=100000
math_vector4_mul	0.0011	us/iter	iterations=100000
math_vector4_dot3	0.0014	us/iter	iterations=100000
math_vector4_normalize3	0.0015	us/iter	iterations=100000
math_quaternion_mul	0.0078	us/iter	iterations=100000
math_matrix3_mul_vec	0.0012	us/iter	iterations=100000
math_aabb_include_point	0.0025	us/iter	iterations=100000
broadphase_grid	0.024	ms/iter	bodies=64 pairs=156
gjk_sphere_pair	0.000	ms/iter	separated
gjk_box_pair	0.000	ms/iter	separated
narrowphase_box_pairs	0.001	ms/iter	overlapping
solver_contact_pair	0.000	ms/iter	2 bodies, 1 contact, 4 iterations
world_fall_n	0.032	ms/step	bodies=16 contacts=15
world_fall_n_parallel	0.059	ms/step	bodies=16 contacts=15
world_fall_n_persistent_pool	0.031	ms/step	bodies=16 contacts=15 threads=4 task-graph
world_fall_n_priority_pool	0.031	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: Pool, respect_priority: true }
world_fall_n_work_stealing	0.042	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: false }
world_fall_n_priority_work_stealing	0.033	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: true }
world_stack_10	0.011	ms/step	bodies=10 contacts=3
raycast_world	0.003	ms/iter	bodies=17 hits=201
shape_cast_world	0.001	ms/iter	bodies=1 hits=201
joint_chain_ragdoll	0.022	ms/step	bodies=9 joints=8
```

### 9.3 最终 full 输出

```text
# hvk-bench v1 quick=false
# name	value	unit	detail
math_vector4_add	0.0011	us/iter	iterations=2000000
math_vector4_mul	0.0012	us/iter	iterations=2000000
math_vector4_dot3	0.0013	us/iter	iterations=2000000
math_vector4_normalize3	0.0014	us/iter	iterations=2000000
math_quaternion_mul	0.0084	us/iter	iterations=2000000
math_matrix3_mul_vec	0.0012	us/iter	iterations=2000000
math_aabb_include_point	0.0027	us/iter	iterations=2000000
broadphase_grid	0.257	ms/iter	bodies=512 pairs=1906
gjk_sphere_pair	0.000	ms/iter	separated
gjk_box_pair	0.000	ms/iter	separated
narrowphase_box_pairs	0.001	ms/iter	overlapping
solver_contact_pair	0.000	ms/iter	2 bodies, 1 contact, 4 iterations
world_fall_n	0.084	ms/step	bodies=64 contacts=24
world_fall_n_parallel	0.128	ms/step	bodies=64 contacts=24
world_fall_n_persistent_pool	0.093	ms/step	bodies=64 contacts=24 threads=4 task-graph
world_fall_n_priority_pool	0.126	ms/step	bodies=64 contacts=24 threads=4 SchedulerConfig { executor: Pool, respect_priority: true }
world_fall_n_work_stealing	0.088	ms/step	bodies=64 contacts=24 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: false }
world_fall_n_priority_work_stealing	0.091	ms/step	bodies=64 contacts=24 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: true }
world_stack_10	0.018	ms/step	bodies=10 contacts=8
raycast_world	0.004	ms/iter	bodies=17 hits=2001
shape_cast_world	0.001	ms/iter	bodies=1 hits=2001
joint_chain_ragdoll	0.042	ms/step	bodies=25 joints=24
```

### 9.4 对比与结论

- full 场景中 work-stealing（0.088 / 0.091 ms/step）与持久 FIFO 池（0.093）同量级，priority FIFO（0.126）明显更慢；quick 场景各后端在 0.031–0.042 ms/step 间波动。没有稳定到足以改变默认后端的可归因加速。
- 优先级在本阶段仅影响同层提交顺序，且世界层 compute chunk 共享同一优先级，因此 priority FIFO 的额外开销未换来收益；保留为显式可选项，不设为默认。
- 确定性门禁：`tests/sleeping_and_parallel_solving.rs::scheduler_backends_match_single_threaded` 比较四种配置在 36 球场景的 120 步 trace，`explicit_executor_overrides_scheduler_backend` 验证显式执行器优先级；`tests/determinism.rs::scheduler_backends_match_scalar_golden` 断言四种配置 30 步 trace 等于 `GOLDEN_TRACE_30`；`src/base_thread` 新增优先级提交顺序与 work-stealing 队列/panic 单元测试。
- 结论：保留 `TaskExecutor` 抽象与两个可互换后端作为后续完整物理任务图的执行层；本阶段仍只宣称“与 Rust 单线程路径逐位一致”，不宣称与 C++、真实 `.hkx` 资产或真实 VDB 轨迹逐位等价。

## 10. 阶段级并行扩展（2026-11-25）

### 10.1 落地范围

- `SchedulerConfig` 新增 `parallel_contact_rows` / `parallel_writeback`，默认均为 `false`；`step` / `step_with_threads` 不受影响，仅 `step_with_scheduler` 按配置启用。
- 接触行阶段先由调用线程按注册顺序执行 modifier / hook，生成 `PreparedContactRowGroup` 不可变快照；分块任务只做归一化、切向基、warm-start 冲量钳制与约束/事件构造，并按流形顺序归并。post-collide 事件仍由调用线程按原序派发。
- 回写阶段按 body 索引计算速度写入与休眠计时候选，调用线程按槽序应用；共享 motion 的 last-write 语义、warm-start 行序、休眠判定与积分保持不变。
- `benches/simulation.rs` 新增 `world_fall_n_parallel_contact_rows`、`world_fall_n_parallel_writeback`、`world_fall_n_parallel_stages`。

### 10.2 最终 quick 输出

```text
# hvk-bench v1 quick=true
# name	value	unit	detail
math_vector4_add	0.0013	us/iter	iterations=100000
math_vector4_mul	0.0012	us/iter	iterations=100000
math_vector4_dot3	0.0017	us/iter	iterations=100000
math_vector4_normalize3	0.0016	us/iter	iterations=100000
math_quaternion_mul	0.0083	us/iter	iterations=100000
math_matrix3_mul_vec	0.0012	us/iter	iterations=100000
math_aabb_include_point	0.0027	us/iter	iterations=100000
broadphase_grid	0.021	ms/iter	bodies=64 pairs=156
gjk_sphere_pair	0.001	ms/iter	separated
gjk_box_pair	0.000	ms/iter	separated
narrowphase_box_pairs	0.001	ms/iter	overlapping
solver_contact_pair	0.000	ms/iter	2 bodies, 1 contact, 4 iterations
world_fall_n	0.039	ms/step	bodies=16 contacts=15
world_fall_n_parallel	0.043	ms/step	bodies=16 contacts=15
world_fall_n_persistent_pool	0.025	ms/step	bodies=16 contacts=15 threads=4 task-graph
world_fall_n_priority_pool	0.036	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: Pool, respect_priority: true, parallel_contact_rows: false, parallel_writeback: false }
world_fall_n_work_stealing	0.037	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: false, parallel_contact_rows: false, parallel_writeback: false }
world_fall_n_priority_work_stealing	0.042	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: true, parallel_contact_rows: false, parallel_writeback: false }
world_fall_n_parallel_contact_rows	0.033	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: Pool, respect_priority: false, parallel_contact_rows: true, parallel_writeback: false }
world_fall_n_parallel_writeback	0.040	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: Pool, respect_priority: false, parallel_contact_rows: false, parallel_writeback: true }
world_fall_n_parallel_stages	0.035	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: false, parallel_contact_rows: true, parallel_writeback: true }
world_stack_10	0.011	ms/step	bodies=10 contacts=3
raycast_world	0.003	ms/iter	bodies=17 hits=201
shape_cast_world	0.001	ms/iter	bodies=1 hits=201
joint_chain_ragdoll	0.021	ms/step	bodies=9 joints=8
```

### 10.3 最终 full 输出

```text
# hvk-bench v1 quick=false
# name	value	unit	detail
math_vector4_add	0.0011	us/iter	iterations=2000000
math_vector4_mul	0.0011	us/iter	iterations=2000000
math_vector4_dot3	0.0013	us/iter	iterations=2000000
math_vector4_normalize3	0.0015	us/iter	iterations=2000000
math_quaternion_mul	0.0074	us/iter	iterations=2000000
math_matrix3_mul_vec	0.0013	us/iter	iterations=2000000
math_aabb_include_point	0.0027	us/iter	iterations=2000000
broadphase_grid	0.237	ms/iter	bodies=512 pairs=1906
gjk_sphere_pair	0.000	ms/iter	separated
gjk_box_pair	0.000	ms/iter	separated
narrowphase_box_pairs	0.001	ms/iter	overlapping
solver_contact_pair	0.000	ms/iter	2 bodies, 1 contact, 4 iterations
world_fall_n	0.074	ms/step	bodies=64 contacts=24
world_fall_n_parallel	0.127	ms/step	bodies=64 contacts=24
world_fall_n_persistent_pool	0.092	ms/step	bodies=64 contacts=24 threads=4 task-graph
world_fall_n_priority_pool	0.103	ms/step	bodies=64 contacts=24 threads=4 SchedulerConfig { executor: Pool, respect_priority: true, parallel_contact_rows: false, parallel_writeback: false }
world_fall_n_work_stealing	0.094	ms/step	bodies=64 contacts=24 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: false, parallel_contact_rows: false, parallel_writeback: false }
world_fall_n_priority_work_stealing	0.085	ms/step	bodies=64 contacts=24 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: true, parallel_contact_rows: false, parallel_writeback: false }
world_fall_n_parallel_contact_rows	0.110	ms/step	bodies=64 contacts=24 threads=4 SchedulerConfig { executor: Pool, respect_priority: false, parallel_contact_rows: true, parallel_writeback: false }
world_fall_n_parallel_writeback	0.114	ms/step	bodies=64 contacts=24 threads=4 SchedulerConfig { executor: Pool, respect_priority: false, parallel_contact_rows: false, parallel_writeback: true }
world_fall_n_parallel_stages	0.099	ms/step	bodies=64 contacts=24 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: false, parallel_contact_rows: true, parallel_writeback: true }
world_stack_10	0.018	ms/step	bodies=10 contacts=8
raycast_world	0.003	ms/iter	bodies=17 hits=2001
shape_cast_world	0.001	ms/iter	bodies=1 hits=2001
joint_chain_ragdoll	0.043	ms/step	bodies=25 joints=24
```

### 10.4 对比与结论

- full 场景中单独开启接触行或回写阶段分别约 0.110 / 0.114 ms/step，组合 work-stealing 后约 0.099 ms/step，与既有持久 FIFO 池 0.092 ms/step 同量级但未见稳定收益；quick 场景同样在噪声范围内波动。
- 阶段拆分的价值在于把“回调顺序敏感”和“纯计算”明确分离，为后续更大场景/更多阶段提供安全的调度边界；新阶段保持默认关闭，不因为它们改变默认性能基线。
- 确定性门禁：`tests/sleeping_and_parallel_solving.rs::staged_parallelism_matches_single_threaded_with_sleeping` 在 36 球休眠场景比较 FIFO 与 priority-work-stealing 的 180 步 trace 与休眠体数；`tests/determinism.rs::staged_parallelism_matches_scalar_golden` 断言 30 步 trace 等于 `GOLDEN_TRACE_30`；既有 modifier / hook / post-collide / warm-start / 共享 motion 测试仍全绿。
- 结论：保留两个新阶段为显式可选项；本阶段仍只宣称“与 Rust 单线程路径逐位一致”，不宣称与 C++、真实 `.hkx` 资产或真实 VDB 轨迹逐位等价。

## 11. SIMD 后端路线评估（2026-11-30）：不采用自研后端

glam 迁移（Phase 0–5，2026-11-29 完成）后评估：是否仍有必要自研 SIMD 后端（含旧计划中的 AVX2/NEON 扩展）。结论：**不采用**。

依据：

1. 自研 SSE2 后端（`simd.rs`/`simd_parity.rs`）已在 glam 迁移 Phase 2 整删，`base_math` 现仅剩 glam re-export + 三个扩展 trait + `Transform`/`Aabb`/`PreciseTransform`。
2. glam 0.34 在 x86_64 上内部即走 SSE2 intrinsic（`__m128`），迁移后的热点（GJK/EPA、窄相、查询遍历、求解器 `dot3`/`length3`/`cross3`、AABB）已在 glam 内部向量化。
3. §7.4 实测显示自研 SSE2 相对标量收益处于噪声范围（`math_vector4_add/mul` 0.0012 → 0.0011 us/iter；四元数/矩阵/AABB 无稳定收益），自研路线 ROI 已被证伪。
4. 工程的 bit-exact 确定性约束要求 `dot3`/`cross3`/`normalize_or_zero3` 等 Ext 辅助保持 SDK 标量加法顺序（`src/base_math/vec4.rs`），顺序敏感操作本就是手写 SIMD 最易破坏位级一致性的部分。
5. glam 的 AVX2/AVX-512 位于 `simd-alpha` 特性且需 nightly 工具链；NEON 仅在 aarch64 目标下有意义；自研需重走"逐位对照 + golden trace + 基准"整条验证链，成本高、预期收益低。

后续约定：

- 不再规划"自研 SIMD 后端"；如个别 Ext 辅助被基准证明成为热点，再做局部 SIMD 化，且必须通过 `tests/glam_parity.rs` 位级回归门与 `GOLDEN_TRACE_30`。
- 性能优化优先方向：宽相/BVH 数据布局、内存布局（SoA）、并行调度参数调优（Phase 18–20 基础设施已就绪）。

## 12. glam 时代 quick 基线（2026-11-30）

### 12.1 环境

| 项 | 值 |
|---|---|
| 日期 | 2026-11-30 |
| 仓库状态 | `e2ff714` + §11 文档改动工作区（glam 迁移已完成，`base_math` 为 glam re-export + 扩展 trait） |
| OS | Microsoft Windows NT 10.0.26300.0（同 §1 机器） |
| CPU | 12th Gen Intel(R) Core(TM) i9-12900H |
| 命令 | `cargo bench --bench simulation -- --quick` |

### 12.2 原始输出

```text
# hvk-bench v1 quick=true
# name	value	unit	detail
math_vector4_add	0.0009	us/iter	iterations=100000
math_vector4_mul	0.0009	us/iter	iterations=100000
math_vector4_dot3	0.0011	us/iter	iterations=100000
math_vector4_normalize3	0.0022	us/iter	iterations=100000
math_quaternion_mul	0.0023	us/iter	iterations=100000
math_matrix3_mul_vec	0.0014	us/iter	iterations=100000
math_aabb_include_point	0.0028	us/iter	iterations=100000
broadphase_grid	0.020	ms/iter	bodies=64 pairs=156
gjk_sphere_pair	0.000	ms/iter	separated
gjk_box_pair	0.000	ms/iter	separated
narrowphase_box_pairs	0.001	ms/iter	overlapping
solver_contact_pair	0.000	ms/iter	2 bodies, 1 contact, 4 iterations
world_fall_n	0.035	ms/step	bodies=16 contacts=15
world_fall_n_parallel	0.042	ms/step	bodies=16 contacts=15
world_fall_n_persistent_pool	0.026	ms/step	bodies=16 contacts=15 threads=4 task-graph
world_fall_n_priority_pool	0.029	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: Pool, respect_priority: true, parallel_contact_rows: false, parallel_writeback: false }
world_fall_n_work_stealing	0.034	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: false, parallel_contact_rows: false, parallel_writeback: false }
world_fall_n_priority_work_stealing	0.030	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: true, parallel_contact_rows: false, parallel_writeback: false }
world_fall_n_parallel_contact_rows	0.032	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: Pool, respect_priority: false, parallel_contact_rows: true, parallel_writeback: false }
world_fall_n_parallel_writeback	0.035	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: Pool, respect_priority: false, parallel_contact_rows: false, parallel_writeback: true }
world_fall_n_parallel_stages	0.032	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: false, parallel_contact_rows: true, parallel_writeback: true }
world_stack_10	0.011	ms/step	bodies=10 contacts=3
raycast_world	0.003	ms/iter	bodies=17 hits=201
shape_cast_world	0.001	ms/iter	bodies=1 hits=201
joint_chain_ragdoll	0.019	ms/step	bodies=9 joints=8
```

### 12.3 与 §7.2（迁移前标量+自研 SSE2，同为 quick 模式）的对比与结论

- 数学微基准（实现路径不同，仅作量级参考）：`math_vector4_add/mul` 0.0012 → 0.0009 us/iter；`math_vector4_dot3` 0.0012 → 0.0011 us/iter；`math_quaternion_mul` 0.0076 → 0.0023 us/iter；`math_matrix3_mul_vec` 0.0013 → 0.0014 us/iter；`math_aabb_include_point` 0.0025 → 0.0028 us/iter；`math_vector4_normalize3` 0.0013 → 0.0022 us/iter（`normalize3` 保持 SDK 标量顺序路径，属预期差异）。
- 整场景 quick：`broadphase_grid` 0.019 → 0.020 ms/iter；`world_fall_n` 0.026 → 0.035 ms/step；`world_stack_10` 0.009 → 0.011 ms/step；`joint_chain_ragdoll` 0.016 → 0.019 ms/step；`raycast_world`/`shape_cast_world` 持平。调度器系列指标落在既有 §8–§10 记录的噪声带内（持久池 0.026 ms/step 与 §8/§9 同量级）。
- 结论：数学热点未现回归，四元数乘法明显受益于 glam SIMD 路径；整场景 quick 指标较 §7.2 略高（0.3–0.9 ms/千步量级内的差异），但按 §5 与 §10 观测，场景指标单次采集噪声较大，不宜以单次差值断言回归。后续性能回归以本次 §12.2 作为 glam 时代 quick 基线参照；如需确认，可复跑 full 模式与多次采样取中位数。优化验收仍以"微基准趋势 + 世界 trace 逐位不变"为主。

## 13. 宽相数据布局阶段（2026-11-30）：BTreeMap 网格 → 平铺排序式网格

### 13.1 落地范围

- `src/phys_collide/broadphase.rs`：`find_pairs` 删除每步新建的 `BTreeMap<(i32,i32,i32), Vec<u32>>`（每 cell 一次节点分配 + 一次 `Vec` 分配），改为平铺条目 `entries: Vec<((i32,i32,i32), u32)>`（每 body × cell 一条）+ `sort_unstable_by_key` + 等值 run 内两两配对；新增 `BroadPhaseScratch`（entries/large/pairs 三缓冲）与 `find_pairs_scratch`（返回借用 scratch 的切片），`find_pairs` 保持原签名委托临时 scratch。大物体 O(n) 回退与末尾 `(a,b)` 规范排序 + dedup 原样保留——输出集合与旧实现逐位一致。
- `src/phys_world/world.rs`：`World` 新增 `broad_phase_scratch` 字段；step 主路径 `contact_candidates` 拆为 `contact_candidates_scratch`（`&mut self`，复用 scratch）与 `contact_candidates_from_pairs`（公共 `collect_contacts`/`collect_contacts_parallel` 的 `&self` 签名不变，走分配路径）；`update_trigger_events` 改用 scratch。不引入 `RefCell`，`World` 保持 `Sync`。
- 每次宽相运行的分配从 O(cells) 降为 O(1)（step 路径进一步为 0），网格条目为连续内存，缓存局部性提升。

### 13.2 基线（改动前，同日同机）

full：`broadphase_grid` 0.273 ms/iter（历史噪声带 §3–§10 为 0.219–0.387）；`world_fall_n` 0.069、`world_fall_n_persistent_pool` 0.095、`world_stack_10` 0.016、`joint_chain_ragdoll` 0.043 ms/step。`cargo test --all-targets` 全绿（lib 604 + 集成）。

### 13.3 最终输出（改动后）

quick：

```text
# hvk-bench v1 quick=true
# name	value	unit	detail
math_vector4_add	0.0009	us/iter	iterations=100000
math_vector4_mul	0.0009	us/iter	iterations=100000
math_vector4_dot3	0.0011	us/iter	iterations=100000
math_vector4_normalize3	0.0023	us/iter	iterations=100000
math_quaternion_mul	0.0021	us/iter	iterations=100000
math_matrix3_mul_vec	0.0012	us/iter	iterations=100000
math_aabb_include_point	0.0024	us/iter	iterations=100000
broadphase_grid	0.014	ms/iter	bodies=64 pairs=156
world_fall_n	0.025	ms/step	bodies=16 contacts=15
world_fall_n_parallel	0.040	ms/step	bodies=16 contacts=15
world_fall_n_persistent_pool	0.018	ms/step	bodies=16 contacts=15 threads=4 task-graph
world_fall_n_priority_pool	0.025	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: Pool, respect_priority: true, parallel_contact_rows: false, parallel_writeback: false }
world_fall_n_work_stealing	0.023	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: false, parallel_contact_rows: false, parallel_writeback: false }
world_fall_n_priority_work_stealing	0.021	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: true, parallel_contact_rows: false, parallel_writeback: false }
world_fall_n_parallel_contact_rows	0.028	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: Pool, respect_priority: false, parallel_contact_rows: true, parallel_writeback: false }
world_fall_n_parallel_writeback	0.027	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: Pool, respect_priority: false, parallel_contact_rows: false, parallel_writeback: true }
world_fall_n_parallel_stages	0.027	ms/step	bodies=16 contacts=15 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: false, parallel_contact_rows: true, parallel_writeback: true }
world_stack_10	0.007	ms/step	bodies=10 contacts=3
raycast_world	0.003	ms/iter	bodies=17 hits=201
shape_cast_world	0.001	ms/iter	bodies=1 hits=201
joint_chain_ragdoll	0.018	ms/step	bodies=9 joints=8
```

full（两次采样）：

```text
# hvk-bench v1 quick=false（采样 1 / 采样 2）
broadphase_grid	0.232 / 0.220	ms/iter	bodies=512 pairs=1906
world_fall_n	0.062 / 0.060	ms/step	bodies=64 contacts=24
world_fall_n_parallel	0.084 / 0.075	ms/step	bodies=64 contacts=24
world_fall_n_persistent_pool	0.073 / 0.072	ms/step	bodies=64 contacts=24 threads=4 task-graph
world_fall_n_priority_pool	0.067 / 0.072	ms/step	bodies=64 contacts=24 threads=4 SchedulerConfig { executor: Pool, respect_priority: true, parallel_contact_rows: false, parallel_writeback: false }
world_fall_n_work_stealing	0.067 / 0.076	ms/step	bodies=64 contacts=24 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: false, parallel_contact_rows: false, parallel_writeback: false }
world_fall_n_priority_work_stealing	0.069 / 0.069	ms/step	bodies=64 contacts=24 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: true, parallel_contact_rows: false, parallel_writeback: false }
world_fall_n_parallel_contact_rows	0.082 / 0.113	ms/step	bodies=64 contacts=24 threads=4 SchedulerConfig { executor: Pool, respect_priority: false, parallel_contact_rows: true, parallel_writeback: false }
world_fall_n_parallel_writeback	0.100 / 0.118	ms/step	bodies=64 contacts=24 threads=4 SchedulerConfig { executor: Pool, respect_priority: false, parallel_contact_rows: false, parallel_writeback: true }
world_fall_n_parallel_stages	0.090 / 0.102	ms/step	bodies=64 contacts=24 threads=4 SchedulerConfig { executor: WorkStealing, respect_priority: false, parallel_contact_rows: true, parallel_writeback: true }
world_stack_10	0.011 / 0.013	ms/step	bodies=10 contacts=8
raycast_world	0.003 / 0.003	ms/iter	bodies=17 hits=2001
shape_cast_world	0.001 / 0.001	ms/iter	bodies=1 hits=2001
joint_chain_ragdoll	0.040 / 0.044	ms/step	bodies=25 joints=24
```

（两次 full 采样的其余数学微基准与 §12.2 同量级：`math_quaternion_mul` 0.0022/0.0021、`math_matrix3_mul_vec` 0.0012、`math_aabb_include_point` 0.0025/0.0024 us/iter。）

### 13.4 对比与结论

- `broadphase_grid` full：0.273 → 0.232/0.220 ms/iter；quick：§12.2 的 0.020 → 0.014 ms/iter。两次采样均落在历史噪声带低端（0.219–0.387）附近偏下位置，方向一致向好，但按 §5 约定不把单次/少次差值单独归因于本次改动。
- `world_fall_n` 系列、`world_stack_10`、`joint_chain_ragdoll` 与既有噪声带同量级，未见回归。
- 确定性门禁：`broadphase.rs` 单元测试（含新增 `scratch_path_matches_allocating_path_and_is_reusable` 复用一致性用例）、S8 宽相确定性、`tests/determinism.rs::GOLDEN_TRACE_30`、S25–S27 并行调度 trace 一致性全绿；`cargo clippy --all-targets -- -D warnings` 零警告。pair 集合逐位不变 → 窄相输入与 `hvk-trace v1` 输出不变。
- 结论：保留平铺排序式网格与 scratch 复用（结构性收益：每步分配从 O(cells) 降为 O(1) 甚至 0，条目连续内存利于缓存）；性能宣称仍限于"与旧实现输出逐位一致 + 基准趋势无回归偏正"。后续可再评估 cell key 位压缩 + radix sort 与增量式宽相（仅重算 AABB 变化 body）。

## 14. 宽相 cell key radix sort 阶段（2026-11-30）

### 14.1 落地范围

- `src/phys_collide/broadphase.rs`：`BroadPhaseScratch.entries` 改为 `Vec<([u32; 3], u32)>`，cell 分量经符号偏置（`i32 as u32 ^ 0x8000_0000`，i32→u32 单调保序）；新增 `radix_sort_entries`（LSD：z' → y' → x'，每分量 4 次 8 位 256 桶稳定计数排序，共 12 pass）替换 `sort_unstable_by_key`。不做 u64 位压缩——3×32 位无法无损压入 u64，且改 clamp 范围会改变极端坐标分组语义。run 检测改 `[u32; 3]` 相等（与 i32 元组相等双射）→ 输出逐位不变。
- `src/phys_world/world.rs`：`World` 新增 `broad_phase_entries: Vec<BodyAabb>` 缓冲，`contact_candidates_scratch` 与 `update_trigger_events` 复用（clear + extend），step 路径 entries 构建零分配；`contact_candidates(&self)` 公共路径不变。
- 新增单元测试 `radix_sort_matches_tuple_order_and_is_stable`（LCG 确定性键，含 `i32::MIN`/`i32::MAX` 极值，radix 结果与比较排序逐位一致且稳定）。

### 14.2 基线（改动前，同日同机）

`broadphase_grid` full 0.241 ms/iter（§13 采样 0.232/0.220）；quick 0.014（§13 单次）/ §12.2 的 0.020。

### 14.3 最终输出（改动后）

quick `broadphase_grid`（4 次采样）：0.030（离群）/ 0.022 / 0.018 / 0.020 ms/iter，中位数 0.020。
full `broadphase_grid`（2 次采样）：0.254 / 0.247 ms/iter。其余场景指标（`world_fall_n` 0.063/0.058、`world_fall_n_persistent_pool` 0.067/0.067、`world_stack_10` 0.013/0.014、`joint_chain_ragdoll` 0.044/0.039 ms/step）与 §13 噪声带同量级。

### 14.4 对比与结论

- `broadphase_grid` full：0.241（基线）→ 0.254/0.247 ms/iter，quick 中位数 0.020（§12.2 同值）。所有采样均在历史噪声带（full 0.219–0.387、quick 0.019–0.028）内，**未观察到稳定加速，也无回归**。当前基准规模（quick ~500 条目、full ~4k 条目）下，12 次 O(n+256) 稳定计数 pass 与比较式排序的差异不可分辨。
- 确定性门禁：`cargo test --all-targets` 全绿（781 通过，含新增 radix 等价/稳定性用例与既有 6 个宽相测试）、S8 宽相确定性、`GOLDEN_TRACE_30`、S25–S27 全部通过 → pair 集合与 `hvk-trace v1` 输出逐位不变；`cargo clippy --all-targets -- -D warnings` 零警告。
- 结论：**保留** radix sort 与 entries 缓冲复用。理由：输出逐位一致已由门禁锁定；排序 pass 数固定，条目规模增长时复杂度线性可预期；step 路径分配进一步降为 0（仅剩 pairs `to_vec` 的借用约束分配）。收益宣称如实记录为"噪声带内无可分辨差异"；若后续条目规模显著增大（更大宽相场景）可重新评估，必要时以比较式排序回退（改动局限在 `radix_sort_entries` 单个函数）。

## 15. 增量式宽相第一步：无变化快路径（2026-11-30）

### 15.1 落地范围

- `src/phys_collide/broadphase.rs`：`BroadPhaseScratch` 新增持久缓存（`cached_cell_size` + 逐槽位 `cached_inputs: Vec<(BodyId, Aabb)>` 快照）。`find_pairs_scratch` 前置快路径：同 cell size 且全部槽位 `(BodyId, Aabb)` 逐位相等时直接返回上一步已排序去重的 pairs，仅付 O(n) 输入比较，跳过 entries 构建/radix sort/run 配对；任一差异走既有全量重建并在结束时更新快照（`clear + extend`，稳态零分配）。快路径只影响成本不影响输出（pair 集合是输入的纯函数，输出经规范排序 + dedup）。
- 语义边界：浮点逐位相等作缓存有效性判断（确定性模拟下安全）；同槽位换 `BodyId`（槽位复用）与换 cell size 共用 scratch 均正确失效。`find_pairs` 无状态公共 API 不变。
- 新增单元测试 `incremental_fast_path_matches_rebuild_on_every_invalidation`（重复调用快路径一致性、AABB 变化/换 id/换 cell_size/空非空转换全部与全新重建逐位一致）。
- World 侧无需改动：step 内 `contact_candidates_scratch`（world.rs:2688）与 `update_trigger_events`（2694）共享持久 scratch，第二次调用在同一步 AABB 未变时命中快路径。

### 15.2 基线（改动前，同日同机）

`broadphase_grid` full 0.300 ms/iter（§14 采样 0.254/0.247，历史带 0.219–0.387）；`world_fall_n_persistent_pool` 0.089 ms/step；quick `broadphase_grid` §14 中位数 0.020。

### 15.3 最终输出（改动后）

full 两次采样：`broadphase_grid` 0.293/0.281 ms/iter；`world_fall_n_persistent_pool` 0.072/0.080 ms/step；其余 `world_fall_n` 调度变体 0.064–0.122 ms/step，与既有噪声带同量级。quick：`broadphase_grid` 0.022 ms/iter。

### 15.4 对比与结论

- `broadphase_grid` full：0.300（基线）→ 0.293/0.281 ms/iter，quick 0.022——均在历史噪声带内，无回归。现有基准场景（下落/堆叠）body 每步 AABB 变化，主路径不触发快路径；`world_fall_n_persistent_pool` 0.089 → 0.072/0.080 趋势偏正，但快路径在该场景的实际触发点（step 内第二次宽相调用）收益无法与调度噪声分离，不作单独归因。
- 确定性门禁：`cargo test --all-targets` 全绿（782 通过，含新增快路径失效用例与既有 7 个宽相测试）、S8 宽相确定性、`GOLDEN_TRACE_30`、S25–S27 全部通过 → pair 集合与 `hvk-trace v1` 输出逐位不变；`cargo clippy --all-targets -- -D warnings` 零警告；改动文件无 fmt diff。
- 结论：**保留**。结构性收益：睡眠/静止场景每步宽相成本从全量重建降为 O(n) 值比较（真实引擎场景的主要形态）；step 内第二次宽相调用（trigger 路径）在同步稳定时免费。收益宣称如实限于"门禁锁定的逐位一致 + 基准噪声带内无回归"。后续项（按需小步）：部分重建（仅变化 body 的 entries 增量插入有序数组）、持久 cell 哈希 + 逐 cell pair 缓存（完整 SDK `hknpBroadPhase` 语义）。
- 过程备注：直接调用裸 `rustfmt`（不带 edition 参数）会按 2015 edition 默认格式化，与项目格式冲突；格式化改动文件应通过 `cargo fmt`（限定范围）或携带正确 edition 参数完成。

## 16. 增量式宽相第二步：可测量基准与部分重建（2026-12-01）

### 16.1 落地范围

- `benches/simulation.rs`：新增 `benchmark_broadphase_scratch`，与 `broadphase_grid` 同规模（full 512 body / 10 iter，quick 64 / 3 iter），复用同一个 `BroadPhaseScratch`。`broadphase_grid_scratch_static` 输入逐次不变（命中 §15 快路径）；`broadphase_grid_scratch_partial` 每步确定性地只移动 body 0 的 AABB（触发部分重建）。此前 `broadphase_grid` 调用无状态 `find_pairs`，每轮新建 scratch，增量路径在基准中从未被触发——这是 §15 收益无法测量的根因。
- `src/phys_collide/broadphase.rs`：scratch 新增 `changed_slots: Vec<u32>` 与 `partial_entries: Vec<([u32;3], u32)>`。`find_pairs_scratch` 在 cell size/len 不变且变化槽位数 ≤ `max(8, n/8)` 时走部分重建：从既有有序 `entries` 剔除变化 body 条目、只为变化 body 计算 cell key、用小数组排序 + 归并到 radix 交换缓冲；否则全量重建。配对与规范排序逻辑两条路径共用，输出恒等。快照只更新变化槽位，稳态零分配。
- 新增单元测试 `partial_rebuild_matches_fresh_rebuild`：跨 cell 移动、空↔非空、大物体回退、末尾新增、换 id、阈值回退（9/32 槽变化）、中间删除加末尾补位，逐次与全新 `find_pairs` 逐位比对，并断言部分路径/阈值回退确实走到。
- World 与公共 API 均无改动。

### 16.2 基线（改动前，同日同机）

full 两次采样：`broadphase_grid` 0.279 / 0.267 ms/iter，`broadphase_grid_scratch_static` 0.000 / 0.000，`broadphase_grid_scratch_partial` 0.204 / 0.211 ms/iter；quick：`broadphase_grid` 0.022、`broadphase_grid_scratch_static` 0.000、`broadphase_grid_scratch_partial` 0.021 ms/iter。

### 16.3 最终输出（改动后）

full 两次采样：`broadphase_grid` 0.267 / 0.281 ms/iter，`broadphase_grid_scratch_static` 0.000 / 0.000，`broadphase_grid_scratch_partial` 0.112 / 0.121 ms/iter；quick：`broadphase_grid` 0.018、`broadphase_grid_scratch_static` 0.000、`broadphase_grid_scratch_partial` 0.008 ms/iter。pairs 数量不变（full 1906/1909、quick 156/159）。

### 16.4 对比与结论

- `broadphase_grid_scratch_partial`：full 0.204/0.211（基线）→ 0.112/0.121 ms/iter（约 1.8×），quick 0.021 → 0.008（约 2.6×）。这是本轮可归因的稳定收益：基准只改变一个 body，部分路径每步只重建该 body 的 cell 条目；`broadphase_grid`（每轮新建 scratch）与 `scratch_static` 无变化，说明收益来自部分重建而非环境波动。
- 确定性门禁：`cargo test --all-targets` 全绿（783 通过，含新增部分重建用例与既有 9 个宽相测试）、S8 宽相确定性、`GOLDEN_TRACE_30`、S25–S27 全部通过 → pair 集合与 `hvk-trace v1` 输出逐位不变；`cargo clippy --all-targets -- -D warnings` 零警告；改动文件无 fmt diff（按 `rustfmt --edition 2024` 修复，见 §15 备注）。
- 结论：**保留**。后续项（按需小步）：持久 cell 哈希 + 逐 cell pair 缓存（完整 SDK `hknpBroadPhase` 语义）；若继续做增量，应沿用本节新增的 scratch 持久基准验证，不要用每轮新建 scratch 的 `broadphase_grid`。

## 17. 增量式宽相第三步：逐 cell pair 缓存第一步（2026-12-01）

### 17.1 落地范围

- `src/phys_collide/broadphase.rs`：`BroadPhaseScratch` 新增 `cell_pairs: Vec<([u32;3], Vec<BodyPair>)>`（按 cell key 升序的逐 cell pair 列表）、`affected_cells` 暂存缓冲与 `cell_pairs_built` 懒建立标记；抽取 `generate_run_pairs` helper 供全量、逐 cell 重算与无缓存直接路径共用。
- 部分重建时，在剔除旧 entries 前收集变化 body 的旧 cell key，与新 entries 的 key 合并去重，只重算这些 cell 的 pair 列表（原位复用每项 Vec 的分配）；其余 cell 直接复用上一步结果。全局 pairs 仍由所有 cell 列表 + 大物体回退拼接后规范排序去重。
- 缓存延迟到持久 scratch 的第二次运行才建立：首次运行与每次新建 scratch 的 `find_pairs` 仍直接生成全局 pairs，不承担每 cell 的分配开销。
- 新增 `cell_pair_cache_matches_fresh_rebuild`：验证首次/第二次运行、跨 cell 边界（旧+新 cell 均重算）、同 cell 内重叠关系变化、cell 消失、大物体回退、换 `BodyId`、阈值回退全量后再增量，逐步与全新 `find_pairs` 逐位比对，并断言单 body 变化时受影响 cell 数 ≤ 4。
- World 与公共 API 均无改动。

### 17.2 基线（改动前，同日同机）

full 两次采样：`broadphase_grid` 0.319 / 0.335 ms/iter，`broadphase_grid_scratch_static` 0.000 / 0.000，`broadphase_grid_scratch_partial` 0.113 / 0.104 ms/iter；quick：`broadphase_grid` 0.022、`broadphase_grid_scratch_static` 0.000、`broadphase_grid_scratch_partial` 0.014 ms/iter。

### 17.3 最终输出（改动后）

full 两次采样：`broadphase_grid` 0.335 / 0.264 ms/iter，`broadphase_grid_scratch_static` 0.000 / 0.000，`broadphase_grid_scratch_partial` 0.096 / 0.082 ms/iter；quick：`broadphase_grid` 0.020、`broadphase_grid_scratch_static` 0.000、`broadphase_grid_scratch_partial` 0.010 ms/iter。pairs 数量不变（full 1906/1909、quick 156/159）。

### 17.4 对比与结论

- `broadphase_grid_scratch_partial`：full 0.113/0.104（基线）→ 0.096/0.082 ms/iter（约 1.2×），quick 0.014 → 0.010。收益小于 §16 的 entries 增量（本次仅省去未受影响 cell 的 AABB 重叠判断，全局拼接 + sort/dedup 仍为 O(P log P)），但方向与实现一致；`broadphase_grid`（新建 scratch）0.319/0.335 → 0.335/0.264，处于噪声带，未出现缓存首次建立开销外溢。
- 确定性门禁：`cargo test --all-targets` 全绿（784 通过，含新增 cell 缓存用例与既有 9 个宽相测试）、S8 宽相确定性、`GOLDEN_TRACE_30`、S25–S27 全部通过 → pair 集合与 `hvk-trace v1` 输出逐位不变；`cargo clippy --all-targets -- -D warnings` 零警告；改动文件无 fmt diff（`rustfmt --edition 2024`）。
- 结论：**保留**。后续项（按需小步）：① 全局 pair 列表的增量维护（按变化 body 的 `BodyId` 移除旧 pair + 合并受影响 cell 的新 pair，避免每步全量 sort/dedup）；② 更大变化阈值下的部分重建策略调优；③ 完整 SDK `hknpBroadPhase` 的持久哈希布局。验证一律沿用 scratch 持久基准。

## 18. 增量式宽相第四步：全局 pair 列表增量维护（2026-12-01）

### 18.1 落地范围

- `src/phys_collide/broadphase.rs`：`BroadPhaseScratch` 新增 `changed_ids` / `kept_pairs` / `new_pairs` 三个复用缓冲。仅在 `use_cell_cache`（partial 且逐 cell 缓存已建立）路径：从变化槽位的**旧** `BodyId` 构造过滤集合，把上一步 `pairs` 中不含这些 ID 的项拷入 `kept_pairs`（保持有序），受影响 cell 与全部大物体回退新生成的 pair 写入 `new_pairs`；后者按 `(a,b)` 排序去重后与 `kept_pairs` 线性归并回 `pairs`，跳过跨列表重复项。全量路径（新建 scratch、首次/第二次运行、超阈值回退）保持原全量 sort/dedup，不承担增量成本。
- 只按旧 ID 过滤：新 ID 此前不在全局列表中，无需过滤；同时避免在非法重复 ID 输入下误删未变化槽位的 pair。变化 body 的旧/新 cell 都进入 `affected_cells`，故未受影响 cell 不会残留该 ID 的 pair。
- 新增 `incremental_pair_assembly_matches_fresh_rebuild`：持久 scratch 建立缓存后逐步覆盖 cell 内移动、同 cell 冗余 pair 去重、跨 cell、空 AABB、大物体回退、槽位换 ID、超阈值全量回退后再增量，每步与全新 `find_pairs` 逐位比对并断言进入增量路径的前置条件。
- World 与公共 API 均无改动。

### 18.2 基线（改动前，同日同机）

full 两次采样：`broadphase_grid` 0.286 / 0.289 ms/iter，`broadphase_grid_scratch_static` 0.000 / 0.000，`broadphase_grid_scratch_partial` 0.093 / 0.097 ms/iter；quick：`broadphase_grid` 0.022、`broadphase_grid_scratch_static` 0.000、`broadphase_grid_scratch_partial` 0.011 ms/iter。

### 18.3 最终输出（改动后）

full 两次采样：`broadphase_grid` 0.306 / 0.308 ms/iter，`broadphase_grid_scratch_static` 0.000 / 0.000，`broadphase_grid_scratch_partial` 0.015 / 0.016 ms/iter；quick：`broadphase_grid` 0.020、`broadphase_grid_scratch_static` 0.000、`broadphase_grid_scratch_partial` 0.007 ms/iter。pairs 数量不变（full 1906/1909、quick 156/159）。

### 18.4 对比与结论

- `broadphase_grid_scratch_partial`：full 0.093/0.097（基线）→ 0.015/0.016 ms/iter（约 6×），quick 0.011 → 0.007。这是本轮明确可归因的收益：每步不再对全部 ~1900 个 pair 做 O(P log P) 排序，只剩 O(P) 旧 ID 过滤与受影响 cell 的小规模排序/归并；`broadphase_grid`（新建 scratch）0.286/0.289 → 0.306/0.308 处于历史噪声带，`scratch_static` 不变，排除环境波动。
- 确定性门禁：`cargo test --all-targets` 全绿（785 通过，含新增增量组装用例与既有 10 个宽相测试）、S8 宽相确定性、`GOLDEN_TRACE_30`、S25–S27 全部通过 → pair 集合与 `hvk-trace v1` 输出逐位不变；`cargo clippy --all-targets -- -D warnings` 零警告；改动文件无 fmt diff（`rustfmt --edition 2024`）。
- 结论：**保留**。后续项（按需小步）：① 更大变化阈值下的部分重建策略调优；② 完整 SDK `hknpBroadPhase` 的持久哈希布局（cell key 哈希 + 逐 cell 生命周期管理）；③ 将增量宽相接入 step 主路径的真实收益复测（当前 world trace 每步大量 body 移动，主要落在全量路径）。验证一律沿用 scratch 持久基准。

## 19. 宽相路径命中率可观测化与 world step 复测（2026-12-01）

### 19.1 落地范围

- `src/phys_collide/broadphase.rs`：新增 `BroadPhaseRunStats`（`runs` / `unchanged_runs` / `partial_runs` / `full_runs` / `last_changed_slots` / `max_changed_slots`）与 `BroadPhaseScratch::stats()`；`find_pairs_scratch` 的三条路径各计一次数。统计是纯附加只读状态，不参与 pair 生成、排序或去重，也不进入 trace/快照。
- `src/phys_collide/mod.rs` 导出该类型；`src/phys_world/world.rs` 新增 `World::broad_phase_stats()`，未扩展 `WorldStats`（避免破坏 `world.rs` 中 `WorldStats` 全字段字面量断言）。
- `benches/simulation.rs` 仅在 `scratch_static` / `scratch_partial` / `world_fall_n` / `world_fall_n_persistent_pool` 的详情串追加统计，不改场景与计时区间。
- 新增 `run_stats_track_fast_partial_and_full_paths`：逐步断言首次 full、输入不变 unchanged、单槽位 partial、10/16 超阈值 full 的精确计数，并同步比对输出与 `find_pairs` 一致。

### 19.2 基线（改动前，同日同机）

full 两次采样：`broadphase_grid` 0.304 / 0.282 ms/iter，`scratch_static` 0.000 / 0.000，`scratch_partial` 0.018 / 0.016，`world_fall_n` 0.067 / 0.070 ms/step；quick：`broadphase_grid` 0.022，`scratch_static` 0.000，`scratch_partial` 0.007，`world_fall_n` 0.028。

### 19.3 最终输出与命中率（改动后）

full 两次采样：`broadphase_grid` 0.300 / 0.295，`scratch_static` 0.000 / 0.000，`scratch_partial` 0.016 / 0.014，`world_fall_n` 0.077 / 0.066，`world_fall_n_persistent_pool` 0.088 / 0.062（改动前未单独采集该项，仅作参考）。quick：`broadphase_grid` 0.020，`scratch_static` 0.000，`scratch_partial` 0.007，`world_fall_n` 0.023。pairs/contacts 数量不变（full 1906/1909、contacts 24）。

同一运行的路径计数（full，10 次迭代 / 60 步）：

- `scratch_static`：`runs=11, unchanged=10, full=1` —— 首次建立后全部命中快路径。
- `scratch_partial`：`runs=22, unchanged=10, partial=11, full=1` —— 静态段与单 body 移动段各走预期路径。
- `world_fall_n` / `world_fall_n_persistent_pool`：`runs=60, unchanged=0, partial=0, full=60`，`last_changed_slots=64`（首次 65 = 含静态地面），`max_changed_slots=65`。

### 19.4 结论与后续

- 修正此前推断：每步只有 **1 次**宽相调用。`update_trigger_events` 在 `trigger_bodies` 为空时直接早退（`world.rs:3195`），不调用宽相；不存在「第二次调用命中快路径」的抵消效应。
- `world_fall_n` 每步 64 个动态 body 的 AABB 全部变化，阈值仅 `max(8, 64/8)=8`，因此 60/60 步全部走全量路径，§16–§18 的增量优化在真实 world step 中**从未生效**。基准数值前后均在噪声带内，与此一致；本步只增加诊断，不宣称性能收益。
- **否决单纯调大阈值**：把所有 body 变化都纳入 partial 只是让「全量重建」变成「所有 cell 都受影响 + 所有 pair 都要重新过滤/排序」的增量路径，理论上不省工作且多一层维护成本。下一步应转向能真正减少命中集合的方案（例如基于 cell 归属/AABB 裕度的变化判定，需先论证对逐位输出的影响），或完整 SDK 持久哈希布局；验证仍沿用 scratch 持久基准，并以本节的 world step 命中率作为接入判据。
- 确定性门禁：`cargo test --all-targets` 全绿（786 通过，含新增统计用例）、S8 宽相确定性、`GOLDEN_TRACE_30`、S25–S27 全部通过；`cargo clippy --all-targets -- -D warnings` 零警告；改动文件无 fmt diff。

## 20. 增量式宽相第五步：AABB 裕度包络命中（2026-12-02）

### 20.1 落地范围

- `src/phys_collide/broadphase.rs`：`BroadPhaseConfig` 新增 opt-in 字段 `envelope_margin_cells: Option<f32>`（默认 `None` 保持既有路径）与 builder `with_envelope_margin_cells`。`BroadPhaseScratch` 新增 widened AABB、cell-sharing 候选对（槽位索引对，按 `BodyId` 规范排序 + 去重）、包络网格 entries/temp/counts 缓冲；候选构建集中在 `build_envelope_cache`（缓冲由 `EnvelopeBuffers` 聚合）。`BroadPhaseRunStats` 新增 `envelope_runs` / `last_envelope_hit`，纯诊断。
- 判定顺序：精确输入命中 → 包络命中 → 全量重建。启用包络时 **partial 路径关闭**：包络命中每步推进精确快照但不重建网格，若再走 partial 会把较新的输入快照与较旧的 entry 布局混用；因此包络失效只能由全量重建兜底。
- 包络命中不重建网格、不逐 cell 生成 pair、不对全量 pair 排序，只用当前 AABB 重过滤缓存的候选对；候选对已按 `(a, b)` 规范排序去重，过滤保序。
- `src/phys_world/world.rs`：`World::new` 采用 `with_envelope_margin_cells(8.0)`（默认 cell_size 2.0，即每轴外扩 16 世界单位）。`benches/simulation.rs` 新增 `broadphase_grid_envelope`（512/64 body 全体小幅漂移），Detail 串经 `Debug` 自动带出命中率。
- 新增 3 个单元测试：连续 20 步漂移逐位一致 + 计数、移出包络/换 `BodyId` 回落、large body / 空 AABB / NaN 回落。

### 20.2 基线（改动前，同日同机）

full 两次采样：`broadphase_grid` 0.392 / 0.394 ms/iter，`scratch_static` 0.001 / 0.001，`scratch_partial` 0.025 / 0.020，`world_fall_n` 0.092 / 0.093 ms/step，`world_fall_n_persistent_pool` 0.141 / 0.111。quick：`broadphase_grid` 0.030，`scratch_static` 0.000，`scratch_partial` 0.012，`world_fall_n` 0.033，`persistent_pool` 0.029。

路径计数（改动前，full）：`world_fall_n` 60 步 `runs=60, unchanged=0, partial=0, full=60`（§19 的结论）。

### 20.3 最终输出与命中率（改动后）

full（8 cell 裕度，三次采样）：`broadphase_grid_envelope` 0.075 / 0.071 / 0.068 ms/iter；`world_fall_n` 0.079 / 0.086 / 0.076 ms/step；`world_fall_n_persistent_pool` 0.096 / 0.104 / 0.094。作为环境噪声参照，同三次运行的 `broadphase_grid` 0.442 / 0.404 / 0.353、`scratch_partial` 0.033 / 0.031 / 0.019。pairs/contacts 数量不变（full 1906 / 1909、contacts 24）。

quick：`broadphase_grid_envelope` 0.003 ms/iter，`world_fall_n` 0.032 ms/step（基线 0.033），`persistent_pool` 0.022（基线 0.029）。

路径计数（改动后，full）：

- `world_fall_n` / `world_fall_n_persistent_pool`：`runs=60, unchanged=0, partial=0, full=1, envelope=59`，`last_changed_slots=64`，`max_changed_slots=65`。§19 中 60/60 全量路径的问题已消除。
- `broadphase_grid_envelope`：`runs=12, full=1, envelope=11`，`pairs=1906`，与 `broadphase_grid` 输出一致。
- `scratch_static` / `scratch_partial`（默认 `None`）：命中率与 §19 完全相同，未受 opt-in 改动影响。

### 20.4 逐位等价论证

- 包络 = 快照 AABB 每轴外扩 `margin_cells × cell_size`；当前 AABB 被包络包含 ⟹ 当前网格 cell 集合是包络 cell 集合的子集。若 A、B 当前重叠，则必有公共点落在二者的公共 cell 中，其 pair 必在包络候选集合内。
- 包络命中时对候选逐个用当前 AABB 做 `Aabb::overlaps`，与全量路径 `add_pair` 的判定相同；候选本身已按 `(a, b)` 规范排序去重，过滤保序，因此输出与 `find_pairs` 全量路径逐位一致。
- large body、空/无效 AABB、NaN、`BodyId` 变化、slot 数变化、cell_size 变化均使包络失效并回落全量路径，不累积近似；测试逐项覆盖。

### 20.5 结论与后续

- **保留**，但如实限定收益：`world_fall_n` 的全量路径从 60 次降到 1 次，full 场景耗时从 0.092 / 0.093 降到 0.076–0.086 ms/step（约 7–17%，采样噪声较大，不承诺固定百分比）；隔离的宽相基准从 0.353–0.442 降到 0.068–0.075 ms/iter，结构性收益明确。
- 否决 1 cell 裕度：初次接入用 `1.0` cell（2 世界单位），包络不随 body 滑动，累积漂移导致 60 步中 6 次冲出包络，`world_fall_n` 反而涨到 0.169 / 0.201 ms/step；已回退为 8 cell（覆盖当前基准约 9 世界单位的 60 步漂移）。更长仿真或更大速度场景需要重新调裕度，命中率用 `BroadPhaseRunStats` 观测。
- 包络随 body 滑动但保持 cell 集合不变的增量维护已在 §21 完成；当前未做项仅为真实 `.hkx` 资产上的裕度标定（外部资产阻塞）。
- 确定性门禁：`cargo test` 全绿（含 `GOLDEN_TRACE_30`、S8 宽相确定性、S25–S27、`tests/glam_parity.rs`）；`cargo clippy --all-targets -- -D warnings` 零警告；改动文件 fmt diff 为零（仓库中其他文件存在改动前既有 fmt diff，未触碰）。

### 20.6 world 模块拆分回归确认（2026-12-02）

- 提交 `133c9c3` 把 `src/phys_world/world.rs` 拆为 `src/phys_world/world/{mod,body,constraints,contacts,events,mass,step,tests}.rs`；本次收尾只做静态核对与文档修复：3 处拆分时错位的 doc comment 归位到 `mass.rs` / `constraints.rs` / `events.rs`，2 处跨模块链接改为完全限定路径，未改代码逻辑、遍历顺序或数值表达式。
- 门禁：`cargo test` 817 通过 / 1 忽略（含 `GOLDEN_TRACE_30`、S8/S25–S27、`glam_parity`）、`cargo clippy --all-targets -- -D warnings` 零警告、`cargo build --release`、`RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、`cargo bench --bench simulation -- --quick` 均成功；本次触及的 8 个文件 `rustfmt --edition 2024 --check` 无 diff。
- `cargo fmt --all -- --check` 仍报出既有未触及文件的格式差异（`src/base_geometry/weld.rs`、`src/phys_body/body_manager.rs`、`src/phys_extensions/world_hash.rs`、`src/phys_solver/{constraint,solver}.rs`、`src/phys_world/cache.rs`、`tests/` 下 4 个文件），本次未做全仓库重排。
- 本次为纯结构拆分与文档修复，不新增性能结论；§20.3–§20.5 的宽相包络数据与结论不变。quick 基准仅作冒烟，不用于性能对比。

## 21. 增量式宽相第六步：包络滑动增量维护（2026-12-02）

### 21.1 落地范围

- `src/phys_collide/broadphase.rs`：
  - `BroadPhaseRunStats` 新增 `slide_runs`（纯诊断，不影响 pair 集与顺序）。
  - 覆盖探测从 `envelope_changed_count -> Option<usize>` 改为三态 `envelope_coverage -> EnvelopeCoverage`：`Hit(changed)` / `Escaped`（冲出包络的槽位收集于 `BroadPhaseScratch::missed_slots`）/ `Invalid`（envelope 失效、cell_size、槽位数、`BodyId` 变化或空/无效当前 AABB，与滑动前回落语义一致）。
  - 新增滑动路径 `BroadPhaseScratch::slide_envelopes`：对每个冲出槽位把包络重新外扩到当前 AABB（`env_new = aabb + margin`），只把 `cellrange(env_new) \ cellrange(env_old)` 的新增 cell 生成 entries（复用 partial 路径的 `partial_entries` / `affected_cells` / `temp` 缓冲），按 `(key, slot)` 排序后与 `envelope_entries` 做一次**跳重复的线性归并**（陈旧 cell 与旧 slide 遗留的重复项在归并中丢弃）；对每个新增 cell 用 `partition_point` 取共置槽位，滑动槽与其余槽生成候选对，批量按当前 `BodyId` 排序、`dedup_by_key` 去重后与 `candidate_pairs` 线性归并去重（`candidate_merge` 换冲缓冲）。命中路径、输出重过滤与 `cached_inputs` 推进逻辑与原 envelope hit 完全一致。
  - 滑动拒绝（返回 `false` → 全量重建）仅两种情形：新包络跨越大体阈值（small→large），或新包络回到 small 而槽位原为 large（large→small）。保持 large 的槽位滑动只更新包络 AABB（其候选集天然是"与所有人成对"超集）。
  - **取消槽数量阈值**：与 partial 的 `max(8, n/8)` 不同，滑动成本是 O(entries) 归并 + 新增 shell，与滑动槽位数无关；均匀漂移场景（如全体同速下落）所有槽位同时冲出，数量阈值会让滑动被拒而退化回全量重建，故 `Escaped` 一律尝试滑动。
- `benches/simulation.rs`：新增 `broadphase_grid_envelope_slide`（512/64 body、0.5 单位/步单向漂移、full 120 步 / quick 40 步，Drift 总量远超 8 cell 包络），Detail 串带 `BroadPhaseRunStats`（含 `slide_runs`）。
- 单元测试：更新 `envelope_falls_back_when_inputs_leave_the_envelope` → `envelope_slides_when_inputs_leave_the_envelope`（移出包络改为滑动命中、仅 `BodyId` 变化回落）；新增长漂移（40 步 × 0.1，`full_runs==1`、6 次滑动/34 次命中）、往复抖动（24 步双向跳变，练习跳重复归并）、large body 保持 large 的滑动与 small→large 拒绝回落共 3 个测试。

### 21.2 基线（改动前，同日同机）

- `broadphase_grid_envelope_slide`（无滑动实现，escape → 带包络构建的全量重建）：0.505 ms/iter，`full_runs=4`（漂移每 ~32 步冲出 16 单位包络一次）。
- 参照：`broadphase_grid` 0.309–0.326 ms/iter（无包络全量路径，不含包络构建）、`broadphase_grid_envelope` 0.063–0.071 ms/iter、`world_fall_n` 0.059 ms/step（包络覆盖全程漂移，无 escape）。

### 21.3 最终输出（改动后）

- `broadphase_grid_envelope_slide` 0.208 ms/iter（约 2.4×），`full_runs=1`、`slide_runs=3`、`envelope_runs=118`；pairs=1906 与基线及 `broadphase_grid` 一致。escape 步从"全量重建 + 包络重建"（radix 12 遍 + 候选全量重生成）降为"O(entries) 归并 + shell 生成 + 候选增量归并"。
- quick 冒烟：`broadphase_grid_envelope_slide` 0.004 ms/iter，`full_runs=1`、`slide_runs=1`。
- `world_fall_n` / `world_fall_n_persistent_pool` 0.060 / 0.068 ms/step，`full_runs=1`、`slide_runs=0`（8 cell 包络覆盖 `world_fall_n` 全程漂移，§20.3 结论不变）。

### 21.4 逐位等价论证

- 不变量：对每个槽位，**当前包络的 cell 集合 ⊆ `envelope_entries` 已记录的 cell 集合**。全量构建与每次滑动都维持它：滑动把包络改为 `env_new` 并把 `cellrange(env_new) \ cellrange(env_old)` 的 entries 插入。若两个当前 AABB 重叠，公共点 p 的 cell 同时属于两个包络的 cell 集合，因而两个槽位在 `envelope_entries` 中都有该 cell 的 entry，pair 已在候选集中（构建时生成，或滑动时对新增 cell 全量配对生成）。
- 陈旧 entry / 候选是无害超集：输出恒为"全候选按当前 AABB 重过滤"，候选列表按当前 `BodyId` 排序去重（`BodyId` 变化在探测阶段即 `Invalid` 回落全量，故 snapshot 序 = 当前序），与全量路径的排序去重结果逐位一致。
- 滑动批内同一 pair 可在多个共享 cell 各生成一次，`sort + dedup_by_key` 折叠；归并跳过与现有列表相等的项，列表保持严格去重。
- large body 滑动不改候选集（pair-with-everyone 与槽位位置无关）；类别互转、`BodyId`/槽位数/cell_size 变化、空/无效 AABB、NaN 一律 `Invalid` 或拒绝滑动回落全量重建，不累积近似。

### 21.5 结论与后续

- **保留**：escape 场景结构性收益明确（0.505 → 0.208 ms/iter，全量重建 4 → 1 次），`world_fall_n` 等包络命中场景不受影响。
- 已知代价：`envelope_entries` 与候选列表只加不减，随漂移累积陈旧项（上限为曾共享 cell 的不同 id 对数），全量重建（结构变化、large 类别互转）时重置；本步用 `slide_runs` / 重过滤耗时观测，暂不做启发式压缩。
- 未做：命中路径的主动 recenter（包络在未冲出时提前跟随 body，可进一步减少 escape 频率，但增加常步成本）；真实 `.hkx` 资产上的裕度标定仍受外部阻塞。
- 确定性门禁：`cargo test` 全绿（含 `GOLDEN_TRACE_30`、S8 宽相确定性、S25–S27、`glam_parity`）；`cargo clippy --all-targets -- -D warnings` 零警告；触及文件 fmt 无 diff（仓库既有 fmt diff 未触碰）；release build、严格 `cargo doc`、`bench --quick` 通过。

## 22. 多点接触流形：face-clip 生成器与 capsule-capsule 特化（2026-12-03）

### 22.1 落地范围

- `phys_shape` 新增凸体名义面枚举：`ShapeFace`（单位外法线 + 逆时针顶点环）与 `polytope_faces`（Box 6 面 / Cylinder 2 端盖 + 16 侧四边形 / Triangle 单面 / 带面 ConvexHull），`has_polytope_faces` 提供零分配预检。
- `phys_collide/face_clip.rs`（新增）：参考面/入射面选取（对齐阈值 0.995 / 0.98，edge-edge 类接触回落单点）、Sutherland-Hodgman 侧平面裁剪、凸半径沿流形法线的圆角修正（`distance -= rA + rB`、`position += normal·rB`）、确定性 ≤4 点缩减（最深点 + 两切向极值，低索引 tie-break）。
- `narrowphase.rs` 分派对齐 SDK 生成器表：sphere-sphere 解析不变；capsule-capsule 走 `hkLineSegmentUtil::capsuleCapsuleManifold` 逐式直译（最多 3 点，含 `closestLineSegLineSeg` 内核、平行分支与端点投影循环、`calculatePerpendicularVector` 移植）；其余凸-凸走 face-clip，无面/裁剪退化/edge-edge 回落既有 GJK/EPA 单点。
- 下游（建行/缓存/事件/modifier/hook）本就逐点迭代，零改动复用；warm-start 按 `(body pair, B 局部点, 法线)` 逐点匹配保持确定性。

### 22.2 逐位一致性说明

- 多点流形改变全部面接触场景的数值结果（每流形 1 → 最多 4 行），这是本阶段的**故意变更**：既有确定性测试绝大多数为 run-vs-run 逐位比较，不受影响；`GOLDEN_TRACE_30` 场景 30 步内物体尚在自由落体（未接触），黄金轨迹逐位不变、无需重录。世界层 `hvk-trace v1` 约定不变。
- capsule-capsule 严格照抄 C++ 运算顺序（含 exactly-parallel 时 `denom=0` 的标志位流动：端点投影被掩码跳过，等长并排对产出 2 个端点接触——忠实于 C++ 行为，见 narrowphase 单元测试）。

### 22.3 基线对比（同机同日 full 模式，改动前 = `050b518`，两次采集）

| 基准 | 改动前 | 改动后 | 说明 |
|---|---|---|---|
| `narrowphase_box_pairs`（2 对重叠盒） | 0.001 ms/iter | 0.002 ms/iter | 单点 GJK/EPA → face-clip 多点（约 2×，微基准） |
| `world_stack_10` | 0.008 / 0.010 ms/step，contacts=8 | 0.017 ms/step，contacts=32 | 接触行 8 → 32（4×），step 成本约 1.9×，换堆叠稳定性（新集成测试锁定） |
| `world_fall_n`（纯球体） | 0.044 / 0.050 ms/step，contacts=24 | 0.048 / 0.050 ms/step，contacts=24 | 球体路径不变；首测 0.050→0.048 后加 `has_polytope_faces` 预检消除球-地(box)对的盒面枚举分配，两次采集差异在噪声带内，无可分辨回归 |
| `broadphase_grid` | 0.264 ms/iter | 0.256 ms/iter | 未触及路径，噪声带内 |

### 22.4 结论与后续

- **保留**：面接触的多点流形显著提升堆叠/支撑质量（单点流形下堆叠盒靠摩擦偶然稳定，多点流形由集成测试 S11/S12 锁定位置与速度收敛）；窄相微基准成本约 2× 但世界级基准显示接触行数增长才是主要成本来源，与接触数成正比。
- 已知代价：面枚举每查询即时分配（box 6 面 24 顶点）；scratch 复用已由 §24 完成，形状级面缓存已由 §34 opt-in 完成，验收均以逐位输出不变为准。
- 未做：GSK 的 SDK 顶点 ID/dimAb/linear cast 续跑仍未移植（局部 witness 缓存已由 §28 opt-in 完成）；welding modifier 与材质库已由 §27/§23 完成。
- 确定性门禁：`cargo test` 33 个二进制 838 通过 / 1 忽略 / 0 失败（含 `GOLDEN_TRACE_30`、S8/S25–S27、`glam_parity` 与新增 face-clip/capsule/面枚举/S11–S12 测试）；`cargo clippy --all-targets -- -D warnings` 零警告；触及文件 `rustfmt --check` 无 diff（仓库既有 fmt diff 未触碰）；release build、严格 `cargo doc` 通过。

## 23. 材质库 + restitution：hknpMaterial 子集与 RestitutionModifier 判据（2026-12-03）

### 23.1 落地范围

- `phys_body/material.rs`（新增）：`CombinePolicy`（5 种，枚举值与 SDK 一致，默认优先级表全零、tie-break 取枚举值大者）、`Material`（dynamic/static friction、restitution、两个 combine policy，默认值照抄 `hknpMaterial()`）、`MaterialLibrary`（4 个 `PRESET_*` 预置，INVALID/越界 id 回退默认预设）；`combine_values`/`combined_dynamic_friction`/`combined_static_friction`/`combined_restitution` 按 `hknpMaterial.inl` 直译（`(priority<<16)|policy` 取 max + sqrt/min/max/mean/mul）。
- `World` 新增 `material_library: MaterialLibrary` 与 `set_material_library`/`material_library()`；`prepare_contact_rows` 按 body pair 解析材质并合成 dynamic friction 替换固定 0.5（每 manifold 一次，对齐 SDK 碰撞缓存层合成），ContactModifier/SolverDataHook 仍在其后生效。
- restitution（`hknpRestitutionModifier::checkContactsForRestitution` 逐式子集）：
  - `Motion` 新增 `previous_linear_velocity`/`previous_angular_velocity`（`setPreviousStepVelocity` 子集，积分时捕获）；pair 级 `RestitutionCache`（`Property` 子集：上一步 relative linear + angular A/B，仅合成 restitution > 0 的 pair 存取与更新，随流形消失 prune）；`World::restitution_applied_bodies`（`APPLIED_RESTITUTION` 子集，逐步重建）。
  - `ContactConstraint` 新增 `restitution_velocity`（≤ 0，`JacModNormalVel::m_deltaNormalVel` 子集）与 `friction_scale`；求解器法向行改为 `velocity = measured + offset`、`rhs = max(rhs + offset·baumgarte, 0)`（rhsFactor·dt → baumgarte 的单位映射），摩擦有效质量乘 `friction_scale`（`scaleFriction(jac, 0.25, 0)` 子集，rhsFactor 部分在本求解器中本为零，无操作）。
  - 行构建逐点判据（合成为 0 时整块跳过，与 SDK 早退一致）：旧法向速度 < −1.0·重力模长·dt；新速度 > 旧 × 0.9；距离 < −旧速度·dt；`applied_last_step` 时走 TOI 回退（上一步积分速度、`toi = min(oldDist/−oldMov, 1)`、有效性与 `< negResting` 复查）；命中点 `restitutionVelocity = (impact − negResting) × e`；任一点命中则整 manifold 摩擦缩放 0.25。
- 新增集成测试 `tests/material_library.rs` 6 个（预设解析、MIN/MAX 策略滑行距离对比、INVALID 回退逐位一致、modifier 覆盖、run-vs-run 逐位）、`tests/restitution.rs` 5 个（0.8 弹跳与能量不增、0 restitution 无弹跳（Baumgarte 上限内）、静止不抖动、run-vs-run 与 1/4 线程逐位一致）。

### 23.2 逐位一致性说明

- 默认材质库下合成摩擦 = min(0.5, 0.5) = 0.5、合成 restitution = 0 → 行构建的 `friction` 值与改动前逐位相同，restitution 块整体跳过（无缓存读写、无速度计算）；`GOLDEN_TRACE_30` 场景 30 步内无接触，黄金轨迹不变。
- 合成 restitution > 0 的 pair 才进入判据并改变数值，这是本阶段的**故意变更**（与 §22 同理）；世界层 `hvk-trace v1` 约定不变。
- 单位映射偏差：SDK `rhs = max(rhs + restitutionVelocity·rhsFactor·dt, 0)` 中 `rhsFactor = tauDivDamp·invDt`，本移植 rhs 与速度同单位，映射为 `+ offset·baumgarte`；无子步/`JH_ACCURATE_DISTANCE`/积分速度导出机制，`normalVelOffset` 的积分因子取 1。

### 23.3 基线对比（quick 模式，同机，改动后单次采集）

| 基准 | §12 quick 基线 | 本次 quick | 说明 |
|---|---|---|---|
| `world_fall_n` | 0.035 ms/step | 0.030 ms/step | 纯球体，restitution 块跳过，噪声带内 |
| `world_stack_10` | 0.011 ms/step | 0.008 ms/step | 噪声带内 |
| `broadphase_grid` | 0.020 ms/iter | 0.027 ms/iter | 未触及路径，单次采集噪声较大（§12.3 已注明） |
| `narrowphase_box_pairs` | 0.001 ms/iter | 0.003 ms/iter | §22 face-clip 多点流形的既有差异，与本阶段无关 |

- 单次 quick 采集噪声较大，不做逐项归因；可确认的是默认路径未新增每步开销（材质查表仅在行构建每 manifold 一次，restitution 块在合成 restitution = 0 时零成本跳过）。

### 23.4 偏差记录

- 静摩擦：`Material.static_friction` 按 MAX 合成；后续 §25 把 `max(static − dynamic, 0)` 经接触缓存反馈并入求解器摩擦系数，§26 又把 0/1 反馈细化为连续比例。仍无速度级静/动切换，也不含 SDK 的角摩擦乘子。
- `APPLIED_RESTITUTION` 存于 `World::restitution_applied_bodies`（BTreeSet，逐步重建）而非 `hknpBody::m_collisionControl` 位；语义等价（逐步清除并按本步命中重置），无积分速度导出（`getExportIntegrationVelocity`）机制。
- pair 失去接触即失去 `Property`（缓存逐步重建），SDK 的碰撞缓存可在流形短暂消失后保留属性；`prevStepIntegrationDeltaTime` 取 `World::last_delta_time`。
- 距离判据用原始流形点距离（modifier 修改位置/穿透后的最终几何仅用于速度测量），分离距离在行构建处已丢失符号（`penetration = (−distance).max(0)`）；穿透为主、容差内分离点极少的现役流形生成器下影响可忽略。
- 材质变更无需 `rebuildBodyCollisionCaches` 失效机制：本移植每步重生成流形，材质库替换在下一步立即生效。

### 23.5 确定性门禁

- `cargo test` 全绿（640 lib + 集成，含 `GOLDEN_TRACE_30`、S8/S25–S27、`glam_parity` 与新增 11 个集成测试）；`cargo clippy --all-targets -- -D warnings` 零警告；触及文件 `rustfmt --check` 无 diff（仓库既有 fmt diff 未触碰）；release build、严格 `cargo doc`、`bench --quick` 通过。

## 24. face-clip 中间缓冲 scratch 化（2026-12-03）

### 24.1 落地范围

- `src/phys_shape/mod.rs` 新增 `polytope_faces_into(shape, &mut Vec<ShapeFace>)`；`polytope_faces` 改为“新建 Vec + into”的薄包装。Box/Cylinder/Triangle/ConvexHull 各新增 `write_*_faces_into`，复用外层面槽与每个面的 `vertices` 容量；Cylinder 在写入时按需计算 ring 点，不构造临时 ring Vec。面序、法线、顶点值与改动前逐式一致。
- `src/phys_collide/face_clip.rs` 新增 `FaceClipScratch`（两侧局部面、两侧世界面、裁剪 ping-pong + dedup、点列表与缩减索引）并用 `thread_local!` 持有；`face_clip_manifold` 签名不变，内部委托带 scratch 的实现。世界面变换、Sutherland-Hodgman 裁剪、环形去重与 ≤4 点缩减均改为 `clear + extend` 复用缓冲；早退条件、阈值、push 顺序与 tie-break 未改。并行窄相每个 worker 使用独立 scratch，`World` 与窄相公共 API 零改动。
- `benches/simulation.rs` 新增 `narrowphase_face_clip_scratch`（16 边柱体压盒地面，面数远多于 box-box），迭代数与 `narrowphase_box_pairs` 一致。
- 边界：热路径预热后**中间**缓冲不再分配；`Manifold.points` 仍按现有 API owning 一次分配，本节不宣称整个窄相零分配。

### 24.2 基线对比（同机同日，quick/full 各两次采样）

| 基准 | 改动前 quick | 改动后 quick | 改动前 full | 改动后 full |
|---|---:|---:|---:|---:|
| `narrowphase_box_pairs` (ms/iter) | 0.003 / 0.003 | 0.001 / 0.002 | 0.003 / 0.002 | 0.002 / 0.002 |
| `narrowphase_face_clip_scratch` (ms/iter) | 0.011 / 0.009 | 0.005 / 0.006 | 0.007 / 0.006 | 0.006 / 0.006 |
| `world_fall_n` (ms/step) | 0.046 / 0.022 | 0.019 / 0.020 | 0.064 / 0.061 | 0.058 / 0.056 |
| `world_stack_10` (ms/step) | 0.007 / 0.007 | 0.005 / 0.006 | 0.021 / 0.019 | 0.014 / 0.015 |

接触数不变（`world_fall_n` quick 15 / full 24；`world_stack_10` quick 12 / full 32），宽相路径计数保持 `full=1, envelope=59/9`。隔离场景 quick 从 0.011/0.009 降到 0.005/0.006、full 两次均为 0.006，方向与"每查询不再枚举/分配面与裁剪缓冲"一致；`world_stack_10` full 从 0.021/0.019 降到 0.014/0.015。`world_fall_n` quick 基线含 0.046 离群值，整场景指标按 §5 约定不作固定百分比承诺。

### 24.3 逐位一致性与门禁

- `phys_shape` 新增 `polytope_faces_into_matches_allocating_path_and_reuses_slots`：Box/Cylinder（含退化）/Triangle（含退化）/Hull（含无面）/Sphere 的 into 路径与预填充缓冲二次复用均与 facade 完全相同。
- `face_clip` 新增 `scratch_path_matches_fresh_path_bitwise`：box-box、倾斜盒、圆角盒、cylinder-box、容差分离、edge-edge 回落、sphere 回落、零方向共 8 类场景，连续两轮比较法线、点数和每点 position/distance 的 `to_bits()`；`reduce_points` 的 >4 点缩减单独断言复用索引缓冲前后一致。
- `cargo test` 全绿（含 `GOLDEN_TRACE_30`、S1–S27、`glam_parity`）；`cargo clippy --all-targets -- -D warnings` 零警告；触及文件 `rustfmt --edition 2024 --check` 无 diff（仓库既有未触及文件 fmt diff 未改动）；release build 与严格 `cargo doc` 通过。

### 24.4 结论与后续

- **保留**：结构性收益明确（中间分配稳态归零 + 面较多场景的基准同向改善），数值输出由逐位门禁锁定。仍只宣称"与 Rust 旧实现逐位一致"，不宣称与 C++ 或真实资产逐位等价。
- 未做：输出 `Manifold.points` 的 inline 存储（会改变公共数据结构，需单独评估）；GSK 局部 witness 缓存与形状级面缓存已分别由 §28/§34 opt-in 完成。真实 `.hkx` 资产上的标定仍受外部转换器阻塞。

## 25. 静摩擦接入（2026-12-04）

### 25.1 落地范围

- `src/phys_body/material.rs` 新增 `static_friction_extra(a, b) = max(combined_static − combined_dynamic, 0)`，逐式对应 `hknpManifoldCollisionCache::initMaterialAndShapeSettings`；模块文档去掉“static friction 未被消费”的旧表述。
- `src/phys_world/cache.rs` 的 `CachedContact` 增加 `friction_fraction`，`match_state` 与 `replace` 同时携带上一步的摩擦反馈；匹配规则（pair + normal dot + 最近点 + 先入优先）未变，`match_impulse` 仅作为测试包装保留。
- `src/phys_world/world/step.rs` 每 manifold 计算一次 `extra_friction`，与缓存反馈一起写入 `PreparedContactPoint`；求解后按最终冲量是否触及 box cone 生成下一步反馈：未饱和为 `1.0`，饱和或零摩擦为 `0.0`。关闭 warm starting 时缓存清空，反馈恒为 `0.0`。该 0/1 判据在 §26 中被求解器导出的连续比例取代。
- `src/phys_world/tasks.rs` 用 `effective_friction = dynamic + extra * feedback` 构造 `ContactConstraint`、钳制 warm-start 切向冲量，并作为 `PostCollideContactPoint.friction` 暴露；`Solver` / `ContactConstraint` 公共 API 与并行调度路径无改动。
- 边界：这是 `m_frictionRhsMultiplier` 的确定性 **0/1 子集**，§26 将其扩展为连续比例但仍是线性盒式锥子集；`EditableContact.friction` 仍是动摩擦，材质派生的 static extra 不受 modifier 编辑；无速度级静/动切换。

### 25.2 行为与逐位一致性

- 默认材质 `dynamic = static = 0.5` → `extra = 0`，`effective_friction` 与原 `point.friction` 完全相同；`GOLDEN_TRACE_30`、S1–S27、`glam_parity` 与既有 material/restitution 测试未变。
- 新增 `tests/material_library.rs` 3 个集成测试：静置两帧建立反馈后注入 `0.05 m/s` 横向速度，`static=0.9` 材质停住而 `static=dynamic=0.05` 材质仍有可测滑移；关闭 warm starting 时高静摩擦材质退化为动摩擦滑移；同场景 1/4 线程 `hvk-trace v1` 逐位一致。
- 新增 2 个单元测试：`static_friction_extra` 的正值/零值/默认路径；缓存默认反馈为 0、最近点匹配带回对应反馈。

### 25.3 基线对比（quick 模式，同机，改动后三次采样）

| 基准 | §24 改动后 quick | 本次 quick | 说明 |
|---|---|---:|---|
| `narrowphase_box_pairs` (ms/iter) | 0.001 / 0.002 | 0.002 / 0.002 / 0.002 | 无接触材质变化，噪声带内 |
| `narrowphase_face_clip_scratch` (ms/iter) | 0.005 / 0.006 | 0.008 / 0.006 / 0.006 | 未触及路径，噪声带内 |
| `world_fall_n` (ms/step) | 0.019 / 0.020 | 0.040 / 0.027 / 0.024 | quick 噪声较大；接触数 15、包络 `full=1, envelope=9` 不变 |
| `world_stack_10` (ms/step) | 0.005 / 0.006 | 0.010 / 0.007 / 0.006 | 接触数 12 不变 |

- 默认材质路径未新增每步工作；非默认静摩擦场景的行为变化是有意结果，不承诺固定性能百分比。若需稳定归因应跑 full 基准并多次采样。

### 25.4 门禁

- `cargo test` 全绿（644 lib 测试 + 全部集成测试，28 doctest 通过 / 1 忽略，含 `GOLDEN_TRACE_30`、S1–S27、`glam_parity`）；`cargo clippy --all-targets -- -D warnings` 零警告；触及文件 `rustfmt --edition 2024 --check` 无 diff；`cargo build --release`、严格 `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、三轮 `bench --quick` 通过。

## 26. 连续摩擦 multiplier（2026-12-04）

### 26.1 落地范围

- `src/phys_solver/solver.rs` 把 `solve_contacts_subset` 的内部实现抽成带 `fractions: Option<&mut [f32]>` 的私有函数；`solve` / `solve_with_impulses` / `solve_contacts_subset` 的公共签名与冲量数值顺序不变，新增 `pub(crate) solve_contacts_subset_with_fractions` 作为世界层旁路输出。
- 切向行在 `.clamp(-max_friction, max_friction)` 前保存原始冲量 `raw_1` / `raw_2`，最后一轮迭代写回 `fraction = min(1, max_friction / max(|raw_1|, |raw_2|))`；无有效摩擦/法向冲量为 `0`，未饱和为 `1`，非有限值回退 `0`。对应原版 `hknpStreamContactSolver::solve3dFriction` 的 `m_frictionFraction`，但仅是线性盒式锥子集，不含角摩擦乘子。
- `src/phys_world/tasks.rs` 的 `IslandSolveResult` 增加 `friction_fractions`，串行、scoped、pooled 三条调度路径共用 `solve_island_chunk` 的按索引收集；`src/phys_world/world/step.rs` 按 contact 索引合并后直接写入 `contact_cache.replace`，删除旧的 `friction_fraction_after_solve` 与 `FRICTION_SATURATION_EPSILON`。
- `effective_friction = dynamic + extra * fraction` 公式不变；`EditableContact.friction` 仍只暴露动摩擦，material 派生的 extra 不受 modifier 编辑；关闭 warm starting 仍清空缓存并令反馈恒为 `0`。

### 26.2 行为与逐位一致性

- 默认材质 `dynamic = static = 0.5` → `extra = 0`，比例不参与求解；`GOLDEN_TRACE_30`、S1–S27、`glam_parity`、既有 material/restitution 与 1/4 线程逐位测试未变。
- 新增 2 个求解器单测：未饱和 `1.0`、饱和时 `0 < fraction < 1`、零摩擦 `0.0`、关闭 warm starting 仍产出比例，且最终切向冲量仍在盒式锥内。
- 新增 1 个 world 单测：静置反馈为 `1.0`，持续滑移时缓存反馈落在 `(0, 1)`，消除滑移后回到 `1.0`。
- `tests/material_library.rs` 新增中间静摩擦档 `static = 0.2`：30 步滑移距离严格介于 `static = 0.05` 与 `static = 0.9` 之间，确认比例连续而非二元开关；原 3 个静摩擦集成测试仍通过。

### 26.3 基线对比（quick 模式，同机，各两次采样）

| 基准 | 改动前 quick | 本次 quick | 说明 |
|---|---|---:|---|
| `narrowphase_box_pairs` (ms/iter) | 0.002 / 0.001 | 0.002 / 0.001 | 未触及路径，噪声带内 |
| `narrowphase_face_clip_scratch` (ms/iter) | 0.006 / 0.006 | 0.006 / 0.005 | 未触及路径，噪声带内 |
| `world_fall_n` (ms/step) | 0.024 / 0.023 | 0.027 / 0.018 | 默认材质场景，噪声较大；接触数 15、包络 `full=1, envelope=9` 不变 |
| `world_stack_10` (ms/step) | 0.006 / 0.006 | 0.006 / 0.005 | 接触数 12 不变 |

- 默认路径不依赖非默认静摩擦反馈，不承诺固定性能百分比；非默认材质的行为变化是有意结果。

### 26.4 门禁

- `cargo test` 全绿（647 lib 测试 + 全部集成测试，28 doctest 通过 / 1 忽略，含 `GOLDEN_TRACE_30`、S1–S27、`glam_parity`）；`cargo clippy --all-targets -- -D warnings` 零警告；触及文件 `rustfmt --edition 2024 --check` 无 diff（`solver.rs` 有仓库既有 fmt diff，因本阶段必须改其代码而一并格式化）；`cargo build --release`、严格 `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、两轮 `bench --quick` 与 `git diff --check` 通过。
- 仍不宣称与 C++ 或真实 `.hkx` 资产逐位等价；SDK 的两切向圆形摩擦锥已由 §35 opt-in 提供，角摩擦乘子与速度级静/动切换仍未移植。


## 27. 接触焊接（neighbor welding 降维子集，opt-in）

### 27.1 落地范围

- `src/phys_body/material.rs` 新增 `Material::welding_tolerance`（`m_weldingTolerance`，默认 `0.05`）与 `with_welding_tolerance`；`combined_welding_tolerance` 按 `hknpMaterial::getCombinedWeldingTolerance` 取 `MAX`，与摩擦/restitution 组合策略无关。
- 新增 crate-private `src/phys_collide/welding.rs`：`WeldCandidate` + `weld_group` 按 `body_a`/锚点位级排序，`i<j` 配对；锚点高于主平面超过容差则跳过，避免焊接未受主面遮蔽的点；三法线选择（候选法线 / 面法线 / 主法线）对应 `hknpNeighborWeldingUtil::neighborWeld`。`apply_modified_normal` 直译 `_applyModifiedNormal` 的 `offsetDistance=false`、`radiusB=0` 分支，逐点从旧平面回退到主表面再落回新平面，法线 XYZ 逐位相等时早退。
- `src/phys_world/cinfo.rs` 新增 `enable_contact_welding`（默认 false）与 `with_contact_welding`；`src/phys_world/world/step.rs` 在窄相之后、modifier/hook 之前按 `body_a` 分组调用焊接，结果写回流形。`World::last_welded_manifold_count()` 报告上一步被焊接的流形数（关闭时恒 0）。
- 降维边界：窄相只有凸-凸、每对一个 `Manifold`，因此没有 mesh 三角形叶子、shape key 与 GSK 缓存；主面法线用组内最深接触法线近似，锚点用最深接触点近似，`maximumPenetration` 用 `collision_tolerance` 作上界。不做 motion welding、三角形/边特化与 TOI ghost plane；`Manifold`/`ContactPoint` 公共字段类型不变。

### 27.2 行为与逐位一致性

- 默认关闭时完全跳过焊接分支，新增材质字段也不参与建行；`GOLDEN_TRACE_30`、S1–S27、`glam_parity` 与既有材质/restitution/摩擦测试未变。
- 新增 5 个集成测试 `tests/contact_welding.rs`：默认关闭、`0.01 m` 小台阶焊接 `≥1` 个邻流形而 `0.5 m` 大台阶不焊接、零容差不焊接、1/4 线程焊接轨迹逐位一致、默认世界 snapshot 逐位稳定。
- 新增 6 个焊接模块单测与 1 个材质单测：法线相等早退、`_applyModifiedNormal` 逐式对照、主表面保持、容差边界、输入顺序无关的确定性、非有限法线与负容差防护。

### 27.3 基线对比（quick 模式，同机，改动前后各两次采样）

| 基准 | 改动前 quick | 本次 quick | 说明 |
|---|---|---:|---|
| `narrowphase_box_pairs` (ms/iter) | 0.002 / 0.001 | 0.002 / 0.002 | 未触及路径，噪声带内 |
| `narrowphase_face_clip_scratch` (ms/iter) | 0.006 / 0.006 | 0.006 / 0.005 | 未触及路径，噪声带内 |
| `world_fall_n` (ms/step) | 0.024 / 0.021 | 0.027 / 0.020 | 默认关闭，噪声较大；接触数 15、包络 `full=1, envelope=9` 不变 |
| `world_stack_10` (ms/step) | 0.006 / 0.006 | 0.007 / 0.006 | 接触数 12 不变 |

- 默认关闭路径不新增每步工作，不承诺固定性能百分比；开启焊接时的行为变化是有意结果。

### 27.4 门禁

- `cargo test` 全绿（654 lib 测试 + 全部集成测试，28 doctest 通过 / 1 忽略，含 `GOLDEN_TRACE_30`、S1–S27、`glam_parity`）；`cargo clippy --all-targets -- -D warnings` 零警告；触及文件 `rustfmt --edition 2024 --check` 无 diff；`cargo build --release`、严格 `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、两轮 `bench --quick` 与 `git diff --check` 通过。
- 仍不宣称与 C++ 或真实 `.hkx` 资产逐位等价；SDK 的 mesh 内部边焊接、motion/triangle welding 与 block-stream Jacobian 缓存焊接均未移植。

## 28. GSK 局部 witness 缓存（opt-in）

### 28.1 落地范围

- `src/phys_collide/support.rs` 新增 `LocalWitness` / `GskFeatures`，把 GJK 最终单纯形的世界 witness 逆变换到两侧形状局部空间；缓存还原时过滤非有限值、重复点和超过 4 个的条目，不依赖 C++ 顶点 ID。
- `src/phys_collide/gjk.rs` 新增 crate-private `closest_points_with_seed`：有 seed 时先用当前变换还原为 Minkowski 单纯形，再完全复用原有 support 查询、progress/duplicate 终止判据与结果构造；`closest_points` 以 `None` 委托，冷启动数值路径不变。
- `src/phys_collide/narrowphase.rs` 新增 crate-private `collide_with_tolerance_seeded`，返回 `(Option<Manifold>, Option<GskFeatures>)`；sphere-sphere、capsule-capsule 与非凸对不消费也不产出 seed。
- `src/phys_world/cache.rs` 新增 `GskCache`；键由规范化 body pair、两侧 shape `Arc` 指针与 body 版本组成，shape 替换或 body id 变化不会命中旧 witness。缓存每步按实际 GJK 结果重建，消失的 pair 自然淘汰。
- `src/phys_world/cinfo.rs` 新增 `enable_gsk_warm_start`（默认 false）与 `with_gsk_warm_start`；`World::step` 在窄相前传只读 snapshot，串行/并行窄相均按 candidate 索引归并，`World::last_gsk_cache_hit_count()` 报告上一步消费的 seed 数。`World::clear_contact_cache` 同时清空该缓存。
- 并行窄相的新路径只在 opt-in 时启用；默认路径仍调用原 `collect_contacts_with_dispatch`，并把 GSK 命中计数与缓存状态清零。

### 28.2 行为与逐位一致性

- 关闭时 `GOLDEN_TRACE_30`、S1–S27、`glam_parity`、默认 world snapshot 与既有摩擦/焊接测试不变；命中计数恒 0。
- 开启后 1/4 线程 `hvk-trace v1` 逐位一致；稳定落盒场景在第 9 步后开始命中，换 shape 后命中归零，下一步重建后再命中。
- 新增 6 个集成测试 `tests/gsk_cache.rs`：默认关闭、稳定接触命中、shape 替换失效、1/4 线程逐位、热启动轨迹接近冷启动（几何误差 ≤ 1e-4）、默认 snapshot 不变。
- 新增 GJK/窄相/缓存单测：局部 witness 往返、非有限 seed 回退冷启动、seeded manifold 与冷启动一致、缓存键规范化与版本失效。

### 28.3 基线对比（quick 模式，同机，改动前后各两次采样）

| 基准 | 改动前 quick | 本次 quick | 说明 |
|---|---:|---:|---|
| `narrowphase_box_pairs` (ms/iter) | 0.001 / 0.002 | 0.002 / 0.002 | 未触及默认路径，噪声带内 |
| `narrowphase_face_clip_scratch` (ms/iter) | 0.005 / 0.005 | 0.005 / 0.006 | 未触及默认路径，噪声带内 |
| `world_fall_n` (ms/step) | 0.024 / 0.021 | 0.023 / 0.024 | 默认关闭；接触数 15、包络 `full=1, envelope=9` 不变 |
| `world_stack_10` (ms/step) | 0.005 / 0.005 | 0.007 / 0.006 | 噪声带内 |
| `world_gsk_cold` (ms/step) | — | 0.004 / 0.004 | 新增 ground-box 关闭对照 |
| `world_gsk_warm` (ms/step) | — | 0.004 / 0.004 | 新增 ground-box 开启对照，未观察到可分辨收益 |

- 默认路径不新增每步工作；opt-in 路径在当前小规模 quick 场景中与冷启动同处噪声带，不宣称固定性能百分比。若后续更大 face 数或更慢 support 函数的场景出现稳定收益，再据此调整是否默认启用。
- 缓存 seed 只是起点，完整 GJK/EPA/face-clip 仍每步执行；`hvk-trace v1` 输出格式与 solver 公共签名不变。

### 28.4 偏差记录与门禁

- 原版 `hkcdGsk::Cache` 存 `dimA/dimB` 与形状顶点 ID；Rust `Shape::support` 只返回点，故本子集存局部 witness，不移植顶点 ID、`dimAb` 字节布局、linear cast 续跑或 GSK 内部随机化/数值备份逻辑。
- 缓存有效性由 shape 身份/版本、非有限/重复条目过滤和 GJK 原有收敛判据保证，不做逐点 support-plane 复验；该复验会在边/曲面委托点上误杀合法 seed，也抵消本子集的收益。
- 仍不宣称与 C++ 或真实 `.hkx` 资产逐位等价；不处理 SDK 的 GSK 特征 ID 缓存、motion welding 与 block-stream Jacobian 缓存。
- 门禁：`cargo test` 全绿（658 lib 测试 + 全部集成测试，28 doctest 通过 / 1 忽略，含 `GOLDEN_TRACE_30`、S1–S27、`glam_parity` 与新增 6 个 `gsk_cache` 测试）；`cargo clippy --all-targets -- -D warnings` 零警告；`cargo build --release`、严格 `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、触及文件 `rustfmt --check`、`git diff --check` 与 `cargo bench --bench simulation -- --quick` 通过。

## 29. SDK 风格 ShapeKey 位布局（opt-in）

### 29.1 落地范围

- `src/phys_types/handles.rs` 新增 `ShapeKeyPath`，直译 SDK `hknpTypes.h:187` / `hknpTypes.inl:27` 的左对齐 key path：`makeKey(child, bits)` 用 `((child + 1) << (32 - size)) - 1`，未用低位为 `1`；`setUnusedBits`、高位掩码、`calcLocalShapeKey` 与 size=32/溢出安全回退一并移植。`src/phys_types/mod.rs` 导出该类型。
- `src/phys_collide/query.rs` 新增 `ShapeKeyLayout::{Portable, SdkBits}`；旧 `raycast` / `leaf_key_at_local_point` 与 `shape_cast` 签名不变并委托 `Portable`，新增 `raycast_with_layout` / `leaf_key_at_local_point_with_layout` / `shape_cast_with_layout`。内部 leaf resolver 返回 `(ShapeKey, bit_size)`，compound 递归保留完整内层路径，不再截断到 16 位。
- `src/phys_world/cinfo.rs` 新增 `shape_key_layout`（默认 `Portable`）与 `with_sdk_shape_keys()`；`World::raycast_filtered` / `cast_shape` 与自动 trigger pair key 读取当前布局。`record_trigger_transition_with_keys` 仍按调用方传入的 key 原样记录。
- 布局只改变 query/trigger 输出的 leaf key；窄相几何、命中选择、排序、碰撞与求解数值路径不参与分派。

### 29.2 SDK 风格位宽

| Leaf | 位数 | 本地 key 规则 |
|---|---:|---|
| Mesh triangle | 25 | 24 位三角形索引 + 1 sentinel 位，避免 `0xffffffff` 与 `INVALID` 冲突 |
| Height field | `bits_x + bits_z + 2` | SDK `shapeKeyFromCoordinates`：`(z << (1 + bits_x)) \| (x << 1) \| tri`；`bits_x = bit_width(edges_x)`，`bits_z = bit_width(edges_z)` |
| Compound child | `max(1, bit_width(children.len()))` | 从空 path 起 `extend_key(child_index, child_bits)`，再按内层实际位数追加内层 local key |
| Convex hull face | 9 | 本仓库诊断扩展：8 位 face index + 1 sentinel 位；其他直接凸形状仍 `ShapeKey::INVALID` |

### 29.3 行为与一致性

- 默认 `Portable` 时 `GOLDEN_TRACE_30`、S1–S27、`glam_parity`、默认 world snapshot、既有 trigger/raycast/shape-cast 测试与所有 leaf key 位值逐位不变。
- `SdkBits` 下 mesh/heightfield/compound/hull face 的 key 左对齐且未用低位全 1；geometry、hit fraction、position、normal 与 portable 路径完全相同；仅 shape key 改变。
- 1/4 线程的 opt-in trigger 事件逐位一致；新增 `tests/sdk_shape_keys.rs` 4 个集成测试覆盖默认键不变、四类 leaf 的 SDK 编码、几何不变与跨线程确定性。
- 新增 `ShapeKeyPath` 单测（左对齐、高位掩码、低位补 1、size=32/溢出安全）与 `phys_collide::query` 单测（portable 键不变、heightfield 坐标公式、nested compound 完整路径、raycast 仅改 key）。

### 29.4 边界与门禁

- 移植 SDK key path 构建算法与 heightfield/compound 位推导；不移植 mesh section/material/LOD 分段、shape key mask、SDK 形状 key 的资产级字节布局，也不宣称与 C++ 或真实 `.hkx` 资产逐位等价。
- convex hull face key 是本仓库查询诊断扩展，按 SDK 风格左对齐但不是 SDK 原生 leaf key。
- 不处理 block-stream Jacobian、真实 VDB、C++ 黄金轨迹；本阶段不提交。
- 门禁：`cargo test` 全绿（664 lib 测试 + 全部集成测试，28 doctest 通过 / 1 忽略，含 `GOLDEN_TRACE_30`、S1–S27、`glam_parity` 与新增 4 个 `sdk_shape_keys` 测试）；`cargo clippy --all-targets -- -D warnings` 零警告；`cargo build --release`、严格 `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、触及文件 `rustfmt --check`、`git diff --check` 与 `cargo bench --bench simulation -- --quick` 通过。
- quick 基准同机对照 §28：`narrowphase_box_pairs 0.002`、`narrowphase_face_clip_scratch 0.006`、`world_fall_n 0.022`、`world_stack_10 0.006 ms/step`；默认路径无新增每步工作，数值处于既有噪声带，不宣称性能收益。

## 30. SolverData block-stream 行视图（opt-in）

### 30.1 落地范围

- `src/phys_world/solver_data.rs` 新增 `SOLVER_BLOCK_ROWS = 16`、`SolverBlockRow`、`SolverBlockStream`、`SolverRowFlags`、`SolverRowBinding`、`SolverBlockContext`、`ImmediateContactDesc` / `ImmediateContactPoint`。行缓冲按固定 16 行分块，记录 manifold group offset 与每行回写绑定；这是确定性 Rust 行视图，不是 `hkBlockStream` 字节布局。
- `SolverDataHook` 新增默认空实现 `modify_block(&mut SolverBlockStream, &SolverBlockContext)`；旧 `modify(&mut SolverDataView)` 与 `SolverDataHookRegistry` 的注册顺序/快照语义不变，既有 hook 无需改动。
- `WorldCinfo::with_solver_block_stream(bool)` 默认关闭；关闭时 `World::step` 不构建行缓冲、不调用新回调，两个新计数器恒 0。开启时在 `prepare_contact_rows` 完成、进入 `build_contact_rows_stage` 之前按 hook 注册序执行块回调，再把行编辑写回 `PreparedContactRowGroup` 并追加 immediate 行。
- `SolverBlockContext` 提供 `solver_index`、`transform`、`friction_for_pair`、`step_number`、`delta_time`，hook 不需要访问 `World` 内部结构。`add_immediate_contact` 过滤空点集、缺失 body、非有限点/法线/标量；非法输入整体忽略，不改变已有行。
- `World::last_solver_block_row_count()` 与 `World::last_immediate_contact_row_count()` 报告最近一步的行数和 immediate 行数；与 `last_gsk_cache_hit_count()` 一样在步开始和关闭时清零。

### 30.2 字段映射（语义子集）

| SDK `hknpStreamContactJacobian` | Rust 行视图 | 说明 |
|---|---|---|
| `m_bodyA` / `m_bodyB` | `body_a` / `body_b` | 使用 `BodyId`，不是原始 `hknpBodyIndex` |
| solver velocity id | `solver_a` / `solver_b` | 来自当前步 `index_map` |
| `m_normal.xyz` | `normal` | 世界空间 B → A；最终建行仍做防御性归一化 |
| `m_normal.w`（clip max impulse） | `max_contact_impulse` / `fraction_of_clipped_impulse_to_apply` | §36 opt-in：求解器裁剪每次迭代的法向增量；行视图与 hook 可编辑 |
| manifold point | `position` / `penetration` | 复用 prepared point 的世界位置与穿透 |
| `m_friction` / static friction | `friction` / `static_friction_extra` / `friction_fraction` | 保留现有材质与连续摩擦反馈，hook 可改三者 |
| warm-start impulses | `normal_impulse` / `tangent_impulse_1` / `tangent_impulse_2` | 写回后由既有盒式摩擦锥钳制 |
| modifier 输出 | `restitution_velocity` / `friction_scale` | restitution 判据在块回调前完成，回调不再触发判据 |
| flags / `dimB` / `m_manifoldType` | `SolverRowFlags` | 仅 `IMMEDIATE`、`STATIC_A`、`STATIC_B` 语义位 |
| `m_manifoldCache` / `m_solverVelId*` / `m_normalLocalA` / `m_normalDotArm` | 未移植 | 不暴露指针、局部法线或半精度臂长 |

### 30.3 行为与逐位一致性

- 默认关闭时 `GOLDEN_TRACE_30`、S1–S29、`glam_parity`、既有 trigger/raycast/`character_solver_data` 测试与默认 world snapshot 不变；`modify_block` 不被调用。
- opt-in 时 hook 可修改最终 solver 行字段；post-collide 事件与接触数在最终建行后观察到修改值。immediate contact 当步进入约束列表，`last_contact_count()` 增加；非法 immediate 输入被忽略且不产生行。
- 1/4 线程 opt-in 轨迹逐位一致；块回调仍按注册序执行，且并行接触行构建消费的是同一份写回后的 prepared 数据。
- 新增 5 个核心单测（16 行分块/group offset、行写回、immediate 追加与非法输入、hook 默认空实现与注册序）与 6 个 `tests/solver_block_stream.rs` 集成测试（默认关闭、行编辑、注册序、跨线程逐位、immediate 集成、非法输入）。

### 30.4 基线对比（quick 模式，同机，改动前后各两次采样）

| 基准 | 改动前 quick | 本次 quick | 说明 |
|---|---:|---:|---|
| `narrowphase_box_pairs` (ms/iter) | 0.002 / 0.001 | 0.001 / 0.001 | 未触及路径，噪声带内 |
| `narrowphase_face_clip_scratch` (ms/iter) | 0.005 / 0.005 | 0.005 / 0.005 | 未触及路径，噪声带内 |
| `world_fall_n` (ms/step) | 0.021 / 0.021 | 0.022 / 0.021 | 默认关闭；接触数 15、包络 `full=1, envelope=9` 不变 |
| `world_stack_10` (ms/step) | 0.006 / 0.006 | 0.006 / 0.006 | 接触数 12 不变 |
| `world_solver_block_stream_off` (ms/step) | — | 0.004 / 0.003 | 新增 ground-box 关闭对照 |
| `world_solver_block_stream_on` (ms/step) | — | 0.004 / 0.004 | 新增 ground-box 开启对照，未观察到可分辨收益 |

- 默认路径不新增每步工作；opt-in 构建/写回行缓冲的额外成本在本小规模场景中处于噪声带，不宣称固定性能百分比。该子集的收益是 SDK 风格的可编辑行视图与 immediate contact 入口，而不是加速。
- 格式化与文档更新后的最终复核：`narrowphase_box_pairs 0.002`、`narrowphase_face_clip_scratch 0.005`、`world_fall_n 0.024`、`world_stack_10 0.006`、`world_solver_block_stream_off 0.003`、`world_solver_block_stream_on 0.003 ms/step`；数值仍落在改动前后噪声带内，不改变结论。

### 30.5 边界与门禁

- 不移植 `hkBlockStream` 分配器、`hkInPlaceArray`/指针语义、`hkBlockStreamWriter`、64 字节 Jacobian 布局、live welding、clip mode、circular symmetry、solver temp 或 `addImmediateConstraint`。`m_normal.w` 的语义子集由 §36 opt-in 提供。immediate contact 只生成单帧接触行，不生成持久约束。
- 不重新触发接触 modifier、restitution 检查或 warm-start 匹配；hook 修改的是最终求解行字段。非有限行索引、缺失 body 与非法 immediate 输入均安全忽略。
- 不宣称与 C++ 或真实 `.hkx` 资产逐位等价；本阶段不提交。
- 门禁：`cargo test` 全绿（668 lib 测试 + 全部集成测试，28 doctest 通过 / 1 忽略，含 `GOLDEN_TRACE_30`、S1–S29、`glam_parity` 与新增 6 个 `solver_block_stream` 测试）；`cargo clippy --all-targets -- -D warnings` 零警告；`cargo build --release`、严格 `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、触及文件 `rustfmt --check`、`git diff --check` 与 `cargo bench --bench simulation -- --quick` 通过。

## 31. ConvexHull 确定性简化子集（显式调用）

### 31.1 落地范围

- 本阶段未改动求解世界；在 `src/base_geometry/convex_hull.rs` 新增 `HullSimplifyConfig`、`merge_coplanar_planes` 与 `simplify_convex_hull`，并新增 `HullError::InvalidConfig`。
- 近共面合并：按面索引顺序遍历相邻三角面，用共享反向边、法线点积 `>= min_cos_angle` 与平面距离 `<= tolerance` 做并查集合并；每组用组内首个外法线和原 hull 在该法线上的最大支持距离生成支撑平面，因此合并半空间不会切掉原顶点。
- 重建：对合并后的平面枚举三平面组合，用 Cramer 行列式求交，剔除行列式过小、非有限或落在任一半空间外部的点，再复用 `build_convex_hull_with_tolerance` 生成三角面 hull；超过 128 个候选平面或不足 4 个互不平行的平面返回 `HullError::Degenerate`。
- 顶点缩减：`max_vertices` 生效时逐个尝试移除顶点并重建 hull，按 `(体积损失, 原顶点索引)` 取最小候选；候选必须保持 3D、正体积，且单次损失不超过 `tolerance * surface_area + f32::EPSILON`。无合法候选时提前停止。
- `src/phys_shape/convex_hull.rs` 新增 `ConvexHullShape::try_from_points_simplified(points, convex_radius, config)`；默认 `try_from_points` / `from_points` 与所有 `WorldCinfo` 路径不变，不引入新开关。

### 31.2 SDK 映射

| SDK `hkgpConvexHull` | 本子集 | 说明 |
|---|---|---|
| `mergePlanes(tolerance)` | `merge_coplanar_planes` | 用支撑平面与三平面求交重建；三角面表示不保留多边形分组 |
| `collapseEdges(tolerance, maxVertices)` | `max_vertices` 保守缩减 | 顶点子集重建，无 QEM 边折叠或随机顺序 |
| `SimplifyConfig::m_minArea` / `m_minEdgeLength` | 未移植 | 由体积损失守卫近似限制 |
| `SimplifyConfig::m_ensureContainment` / `m_forceRebuild` | 未移植 | 顶点缩减不保证包住原输入；合并阶段不切掉原顶点 |
| `volumeSimplify` / `booleanIntersection` / `booleanSubtraction` | 未移植 | 本阶段不做布尔运算或体积阈值简化 |
| `buildIndices` / face connectivity / mass properties | 未移植 | 仅保留现有 `ConvexHull3D` 顶点与三角面 |

### 31.3 行为与逐位一致性

- 默认 `ConvexHullShape::from_points(cube)` 仍为 8 顶点、12 三角面、体积 8；`GOLDEN_TRACE_30`、S1–S29、`glam_parity` 与既有凸包/世界测试无漂移。
- 显式简化构造的 hull 支持 `support`、体积与质量属性查询；重复简化结果逐位一致；简化 hull 放进世界后 120 步 `hash_world` 逐位一致。
- 低维 hull 简化返回原值；非法 tolerance / `min_cos_angle` / `max_vertices < 4` 返回 `InvalidConfig`；过度合并导致平面不足时返回 `Degenerate`。
- 新增 5 个核心单测（近共面合并、顶点缩减、重复一致、低维不变、非法配置/退化）与 4 个 `tests/convex_hull_simplification.rs` 集成测试。

### 31.4 基线对比（quick 模式，同机）

| 基准 | 改动前 | 本次 | 说明 |
|---|---:|---:|---|
| `narrowphase_box_pairs` (ms/iter) | 0.001 / 0.001 | 0.001 | 未触及路径 |
| `narrowphase_face_clip_scratch` (ms/iter) | 0.005 / 0.005 | 0.005 | 未触及路径 |
| `world_fall_n` (ms/step) | 0.020 / 0.017 | 0.022 | 默认路径无新增工作，噪声带内 |
| `world_stack_10` (ms/step) | 0.005 / 0.005 | 0.005 | 默认路径无新增工作 |
| `convex_hull_simplify_octagonal_prism` (ms/iter) | — | 1.196 | 新增显式简化基准，16→8 顶点 |

- 默认路径没有新增每步工作；显式简化基准记录 greedy 重建成本，不宣称性能收益。

### 31.5 边界与门禁

- 不宣称与 C++ 或真实 `.hkx` 资产逐位等价；原版 `hkgpConvexHull.cpp` 未在源码分发中提供，本子集只保留可验证的确定性语义。
- 不移植 QEM/随机边折叠、`ensureContainment`、`volumeSimplify`、布尔运算、face connectivity、运行时质量属性与网格抽取；顶点缩减不保证包住原输入。
- 门禁：`cargo test` 全绿（673 lib 测试 + 全部集成测试，28 doctest 通过 / 1 忽略，含 `GOLDEN_TRACE_30`、S1–S29、`glam_parity` 与新增 4 个 `convex_hull_simplification` 测试）；`cargo clippy --all-targets -- -D warnings` 零警告；`cargo build --release`、严格 `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、触及文件 `rustfmt --check`、`git diff --check` 与 `cargo bench --bench simulation -- --quick` 通过。

## 32. 缩放凸形状（`hknpScaledConvexShape` 显式子集）

### 32.1 落地范围

- 新增 `src/phys_shape/scaled.rs`：`ScaleMode::{ScaleSurface, ScaleVertices}`、`ScaledConvexShape`、`ScaledShapeError` 与 `calc_scaling_parameters`。构造器只接受 convex dispatch 子形状，按 `hknpShapeUtil.cpp:1758-1854` 推导有效 scale/offset/radius；球/胶囊按 X 分量均匀缩放，scale 绝对值下限 0.001；缓存 uniform-positive 与 mirroring 标志。
- `Shape` 实现覆盖 `shape_type`/`dispatch_type`/`flags`/`aabb`/`calc_aabb`/`support`/`bounding_radius`/`volume`/`mass_properties`。`calc_aabb` 覆写默认路径：按 `hkTransformUtil::_mulTransformWithScale` 缩放旋转列并旋转 offset，再作用于子形状去半径 AABB，最后扩展新半径。
- `mass_properties` 按 `hknpScaledConvexShape.cpp:815-887` 从子形状质量属性与两侧 AABB 联立 `massScale`/`massTranslation`，并按 `hkInertiaTensorComputer.cpp:1733-1795` 实现均匀/非均匀惯量缩放与 `HK_DIV_SET_ZERO` 回退；不重新积分缩放后几何。
- `src/phys_shape/mod.rs` 新增 `convex_vertices_into`，并在 `polytope_faces_into`/`has_polytope_faces`/`convex_radius_of` 中识别包装器：面顶点按 `scale*v + translation` 变换，非均匀缩放以逆尺度法线归一化，镜像反转绕序。
- `src/convert.rs` 新增 `hknpScaledConvexShape` generic record 分支：嵌套子形状 record + `m_scale` + 可选 `m_scaleMode`（默认 0 = `ScaleSurface`）；只支持嵌套 record，不支持外部 ref 解析。

### 32.2 SDK 映射与边界

| SDK | 本子集 | 说明 |
|---|---|---|
| `hknpShape::SCALE_SURFACE` / `SCALE_VERTICES` | `ScaleMode::{ScaleSurface, ScaleVertices}` | 默认 `ScaleSurface`，与 SDK 一致 |
| `hknpShapeUtil::calcScalingParameters` | `calc_scaling_parameters` | 含 0.001 钳制、球/胶囊均匀化、表面缩放 offset |
| `getScale` / `getTranslation` / `getConvexRadius` | `scale()` / `translation()` / `convex_radius()` | 返回推导后的有效值 |
| `isScaleUniformPositive` / `isScaleMirroring` | 同名访问器 | 构造时缓存，非 mutable |
| `calcAabb` / `calcBoundingRadius` / `getSupportingVertex` | `aabb` / `calc_aabb` / `bounding_radius` / `support` | `bounding_radius` 无 pivot 参数，固定绕原点 |
| `buildMassProperties` + `hkMassProperties::applyScale` | `mass_properties` | AABB 推导的近似缩放，不按新几何积分 |
| `getFaceVertices` / `getFaceInfo` | `polytope_faces_into` | 逆尺度法线 + 镜像绕序；无 plane `m_minAngle` 字段 |
| mutable scale / mutation signals / `makeClone` | 未移植 | 需要新构造包装器；无运行时变更信号 |
| transformed/masked/LOD/breakable 装饰器、shape key mask | 未移植 | 本轮只覆盖 scaled convex |
| 真实 `.hkx` 资产字节布局 | 未验证 | record 桥接仅支持嵌套 record；外部 DLL 转换仍阻塞 |

### 32.3 行为与逐位一致性

- 默认形状与 `WorldCinfo` 路径零改动；`GOLDEN_TRACE_30`、S1–S29、`glam_parity`、既有 trigger/raycast/shape-cast/材质/流形测试全部通过。
- 新增 12 个核心单测：两种 scale 模式、0.001 钳制、镜像/uniform 标志、球/胶囊均匀缩放、非凸子形状与非有限输入、AABB/support/包围半径/体积、质量属性对照与缩放面。
- 新增 `tests/scaled_convex_shapes.rs` 5 个集成测试：旋转世界 AABB、落体静止与接触、1/4 线程 `hvk-trace v1` 逐位一致、面枚举参与 face-clip、hkx record 桥接。
- `tests/original_unit_tests.rs` #3 扩展到 scaled convex（按缩放顶点公式断言包围半径，非 AABB 角点包含——非均匀缩放下 SDK 公式本身不保证角点包含）；新增 #6 `NpCalcAabbWithScaleTest`；测试矩阵 #3/#6 转为 Ported，后续 Phase 11 与凸包/质量精度项继续调整；当前计数以 `docs/phase9-test-matrix.md` §2 为准（2026-12-09：8 Ported / 10 Partial / 23 Blocked）。

### 32.4 基线对比（quick 模式，同机）

| 基准 | §31 quick | 本次 quick | 说明 |
|---|---:|---:|---|
| `narrowphase_box_pairs` (ms/iter) | 0.001 | 0.002 | 未触及默认路径 |
| `narrowphase_face_clip_scratch` (ms/iter) | 0.005 | 0.005 | 缩放面走同一 face-clip，未改默认路径 |
| `world_fall_n` (ms/step) | 0.022 | 0.022 | 默认场景无缩放形状，噪声带内 |
| `world_stack_10` (ms/step) | 0.005 | 0.006 | 默认场景无缩放形状 |
| `convex_hull_simplify_octagonal_prism` (ms/iter) | 1.196 | 1.205 | 未触及该路径，噪声带内 |

- 改动后另一次 quick 采样为 `0.001 / 0.005 / 0.023 / 0.005 / 1.138`，与表中数值的差异均在既有噪声带内。默认路径没有新增每步工作；缩放形状的开销只出现在显式构造和显式使用该形状的场景，不宣称性能收益或回归。

### 32.5 边界与门禁

- 不宣称与 C++ 或真实 `.hkx` 资产逐位等价；`hknpScaledConvexShape` 的 C++ 源码在分发中可直接参照，但真实资产加载仍受外部转换器限制。
- 不移植 mutable scale、mutation signals、transformed/masked/LOD/breakable 装饰器、shape key mask、GSK 缓存内部、真实资产 byte-level 布局。
- 门禁：`cargo test -j 1` 全绿（685 lib 测试 + 全部集成测试，28 doctest 通过 / 1 忽略，含 `GOLDEN_TRACE_30`、S1–S29、`glam_parity` 与新增 19 个测试）；`cargo clippy --all-targets -- -D warnings` 零警告；`cargo build --release`、严格 `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、触及文件 `rustfmt --check`、`git diff --check` 与 `cargo bench --bench simulation -- --quick` 通过。本阶段已提交为 `95cdf63`。

## 33. 多点接触逐点 warm-start 匹配（2026-12-07）

### 33.1 落地范围

- `src/phys_world/cache.rs` 新增 `ContactImpulseCache::match_session(&[ContactKey]) -> Vec<CachedContactState>`：一次会话解析整步接触行，按输入顺序为每行选取 body 对相同、法线点积 ≥ 0.9、局部点距离 ≤ 0.05 m 的**最近且未被消费**的缓存条目；命中即标记消费，平局保留插入最早项；未命中返回零冲量 + 零静摩擦反馈。`match_state` 退化为 `#[cfg(test)]` 单行包装。
- `src/phys_world/world/step.rs::prepare_contact_rows` 改为三趟：① 运行 `ContactModifier`、按修正后位姿建 `ContactKey` 并暂存原始 signed distance（点数据先写零冲量）；② 批量 `match_session`（`enable_warm_starting=false` 时全零）；③ 按同序回填冲量与静摩擦反馈 → 运行 `SolverDataHook`（仍能看到回放冲量）→ restitution 逐点判定 → 整流形 `scaleFriction(0.25)`。hook 的切向基保留为 hook 局部临时量，最终仍由法线重建，与改动前一致。
- 缓存仍在求解与岛回并之后按实际求解行 `replace`，点数收缩/消失自动剪枝；block-stream immediate contact 依旧由 hook 自带冲量，不参与回放，但照常进入下一步缓存。

### 33.2 SDK 映射与边界

| SDK | 本子集 | 说明 |
|---|---|---|
| `hknpContactCache` 的跨步冲量匹配 | `match_session` 一对一几何匹配 | 按 body 对 + B 局部点 + 法线，非顶点 ID / `dimAb` |
| face-clip 多点的逐点缓存 | 每个缓存行最多被一个当前行消费 | 避免同一冲量重复注入多个点 |
| `m_frictionRhsMultiplier` 反馈 | 随命中行一起回放 | 未命中为 0，静摩擦冷启动 |
| 顶点 ID / dimAb / linear cast 续跑 | 未移植 | 与 GSK witness 子集的口径一致 |

### 33.3 行为与逐位一致性

- 默认行为零变化：`GOLDEN_TRACE_30`、S1–S27、run-vs-run、1/4 线程 trace、材质/restitution/静摩擦/焊接/GSK/block-stream 全部既有测试通过。lib 690 通过（原 685 + 5 个新缓存单测），doctest 28 通过 / 1 忽略。
- 新增 `tests/multipoint_warm_starting.rs` 5 个集成测试：小盒 4 点流形回放上界、warm/cold 堆叠残余穿透、run-vs-run 逐位一致、1/4 线程逐位一致、传送离开接触后陈旧缓存剪枝。
- 修复目标：旧逐行独立匹配在局部点间距小于 0.05 m 时可能把同一缓存冲量注入多行；一对一匹配消除该路径。该几何场景的确定性回归由 `cache.rs` 单测（重复 key 只回放一次、点序交换各自命中、平局按插入序）直接锁定。
- 未命中行为：小形状上点多于缓存行时，多出的行冷启动；这是一种保守降级，不注入陈旧冲量。

### 33.4 基线对比（quick 模式，同机）

| 基准 | §32 quick | 本次 quick | 说明 |
|---|---:|---:|---|
| `narrowphase_box_pairs` (ms/iter) | 0.002 | 0.002 | 未触及窄相 |
| `narrowphase_face_clip_scratch` (ms/iter) | 0.005 | 0.008 | 未触及 face-clip；同机噪声 |
| `solver_contact_pair` (ms/iter) | 0.001 | 0.001 | 求解器签名不变 |
| `world_fall_n` (ms/step) | 0.022 | 0.041 | 未触及默认场景路径，采样负载不同 |
| `world_stack_10` (ms/step) | 0.006 | 0.009 | 同上 |
| `convex_hull_simplify_octagonal_prism` (ms/iter) | 1.205 | 2.028 | 未触及该路径 |

- 会话匹配增加的是每步 O(rows × cached-rows-per-pair) 的线性扫描；每对最多 4 点，开销可忽略。不宣称性能收益或回归，表中差异均为同机采样噪声。

### 33.5 边界与门禁

- 不宣称与 C++ 或真实 `.hkx` 资产逐位等价；不移植 SDK 顶点 ID / `dimAb` 缓存、linear cast 续跑与 block-stream Jacobian 原始指针。
- 本机 `cargo test` 默认并行链接会触发 `LNK1102` 内存不足，验证统一使用 `cargo test -j 1`。
- 门禁：`cargo fmt --all -- --check`（仅触及文件无 diff，仓库既有未触及文件 fmt diff 未改动）、`cargo clippy --all-targets -- -D warnings`、`cargo test -j 1`、严格 `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、`cargo build --release`、`git diff --check`、`cargo bench --bench simulation -- --quick` 全绿。

## 34. 形状级面缓存（opt-in，2026-12-08）

### 34.1 落地范围

- 新增 `src/phys_collide/face_cache.rs`：`ShapeFaceCacheSnapshot::from_shapes` 按 `(Arc::as_ptr(shape), body version)` 去重，对每个有多边形面的形状调用一次 `polytope_faces_into`；快照持有 `Arc<dyn Shape>`，查询时再以 `Arc::as_ptr` 校验身份，避免指针复用误命中。非多面形状（sphere/capsule/退化 hull）直接跳过。
- `src/phys_collide/face_clip.rs` 新增 `face_clip_manifold_cached`：命中快照时把 cached `&[ShapeFace]` 直接交给 `fill_world_faces`；未命中（含 version 不匹配、只有一侧命中）走原有 scratch 枚举。裁剪、去重、≤4 点缩减、早退与 tie-break 代码零改动；`FaceClipScratch` 仍复用世界面/裁剪/points/keep 缓冲。
- `src/phys_collide/narrowphase.rs` 新增 `collide_with_tolerance_cached`，同时接收 GSK seed 与 face snapshot；`collide_with_tolerance_seeded` 委托时传 `None`，原公共签名与数值路径不变。
- `src/phys_world/`：`WorldCinfo::with_shape_face_cache`（默认 false）、`World::last_shape_face_cache_entry_count()`；`World::step_with_dispatch` 在候选对生成后构建快照，串行/并行窄相共用，未开启时走原 `collect_contacts_with_dispatch` 分支。

### 34.2 SDK 映射与边界

| 关注点 | 本子集 | 说明 |
|---|---|---|
| 形状面枚举 | 每步按候选对中的独立形状枚举一次 | SDK 的 shape face cache / `hknpShapeKey` 内部不可用，只复用 Rust 侧 `ShapeFace` |
| 失效 | `(Arc 指针, body version)` | 形状替换或 body 版本变化即不命中；与 `GskCache` 口径一致 |
| 生命周期 | 仅单步快照，不跨步持久 | 避免步间指针失效/复用，也无需改动 GSK 回传链路；单个持续接触对不跨步复用面数据 |
| 公共结构 | `Manifold` / `ContactPoint` 不变 | 不做 `Manifold.points` inline 存储（§24.4 的剩余未做项） |
| 等价性 | 不宣称与 C++ 或真实资产逐位等价 | hkx 转换、C++ 黄金轨迹仍为外部阻塞 |

### 34.3 行为与逐位一致性

- 默认关闭时 `GOLDEN_TRACE_30`、S1–S28、`glam_parity`、1/4 线程 trace 与既有材质/流形/warm-start 测试全部通过；统计恒 0。
- 新增 `tests/shape_face_cache.rs` 5 个集成测试：默认关闭、共享形状单步去重（8 接触场景中统计为 2）、启用/关闭 30 步 trace 逐位相等、1/4 线程逐位相等、形状替换后与关闭路径仍逐位相等。
- 新增 4 个缓存单测（去重、version 失效、顺序确定、非多面跳过）与 1 个 `face_clip` 逐位对照单测（box-box、倾斜盒、cylinder-box、sphere 回退、version 不匹配回退；法线/点数/每点 position 与 distance 均按 `to_bits()` 比较）。
- 缓存只跳过局部面枚举：面序、法线、顶点值与世界变换完全相同；裁剪阶段仍使用 `FaceClipScratch`，因此默认路径的分配行为不变。

### 34.4 基线对比（quick 模式，同机两次采样）

| 基准 | 本次采样 1 | 本次采样 2 | 说明 |
|---|---:|---:|---|
| `narrowphase_box_pairs` (ms/iter) | 0.002 | 0.002 | 未走世界窄相缓存路径 |
| `narrowphase_face_clip_scratch` (ms/iter) | 0.006 | 0.006 | 单对隔离基准，缓存不参与 |
| `world_face_cache_off` (ms/step) | 0.022 | 0.021 | 8 个共享圆柱压同一地面 |
| `world_face_cache_on` (ms/step) | 0.017 | 0.017 | 每个形状每步只枚举一次面 |
| `world_stack_10` (ms/step) | 0.007 | 0.006 | 默认关闭路径，噪声带内 |

- 新增隔离基准 `world_face_cache_off/on`；两次采样方向一致（off 0.022/0.021 → on 0.017/0.017 ms/step），说明共享形状场景确实省去重复面枚举。仍只记录本机数值，不承诺跨机器固定百分比；默认路径不开销。

### 34.5 边界与门禁

- 不跨步持久、不移植 SDK 面缓存内部、不处理 `Manifold.points` inline 存储、GSK 顶点 ID/dimAb 或真实资产 byte-level 布局。
- 不宣称与 C++ 或真实 `.hkx` 资产逐位等价；本阶段只宣称与 Rust 旧实现逐位一致。
- 门禁：`cargo test -j 1`（695 lib 测试 + 全部集成测试，28 doctest 通过 / 1 忽略）、`cargo clippy --all-targets -- -D warnings` 零警告、触及文件 `rustfmt --edition 2024 --check` 无 diff（仓库既有未触及文件 fmt diff 未改动）、严格 `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、`cargo build --release`、`git diff --check`、`cargo bench --bench simulation -- --quick` 全绿。

## 35. 圆形摩擦锥（两切向 opt-in，2026-12-08）

### 35.1 落地范围

- `WorldCinfo::with_circular_friction_cone`（默认 `false`）开启后，行构建与求解都改用两切向耦合钳制；关闭时仍调用原 `solve_contacts_subset_with_fractions` 与原逐轴 clamp，运算顺序不变。
- `clamp_tangent_pair_circular(limit, t1, t2)` 按 `t1² + t2²` 与 `limit²` 比较，超限时统一缩放两轴，返回连续饱和比例 `min(1, limit / norm)`；非有限输入与非正上限归零。
- `solve_contacts_subset_with_fractions_and_cone` 是 crate-private 旁路入口；开启分支在施加切向冲量前同时采样两切向速度，对应 SDK `solve3dFriction` 的线性部分，不引入角向 Jacobian。
- warm-start 行构建用同一助手把缓存切向冲量钳制到圆盘；并行 scoped/pooled 建行与三条 island 求解路径均透传同一开关。
- `SolverDataView::clamp_impulses`（block-stream hook 的显式盒式钳制）保持不变；若两个 opt-in 同时启用，求解器会在圆锥分支内再次投影。

### 35.2 行为与逐位一致性

- 默认关闭时 `GOLDEN_TRACE_30`、S1–S29、`glam_parity`、1/4 线程快照与既有材质/静摩擦行为测试全部不变。
- 求解器新增 3 个单测：组合范数钳制、对角切向冲量落在圆盘内、关闭入口与旧盒式路径逐位相等。
- `tests/material_library.rs` 新增 2 个集成测试：斜向滑移下圆锥比盒锥滑得更远（有意行为变化）、开启后 1/4 线程 `hvk-trace v1` 逐位相等。
- fraction 保持 `[0, 1]` 与静摩擦反馈语义：未饱和为 1、饱和为裁剪比例、零摩擦/非有限为 0；不复制 SDK 的近似除法与 `m_frictionFraction ×15` half 存储。

### 35.3 同机基准

| 基准 | 采样 1 | 采样 2 | 场景 |
|---|---:|---:|---|
| `world_friction_cone_off` (ms/step) | 0.038 | 0.041 | 8 个斜向滑块压同一地面 |
| `world_friction_cone_on` (ms/step) | 0.034 | 0.028 | 两切向统一范数钳制 |
| `world_stack_10` (ms/step) | 0.006 | 0.006 | 默认关闭路径，噪声带内 |

- 新增隔离基准 `world_friction_cone_off/on`；两次采样方向一致，但只记录本机数值，不承诺跨机器固定百分比。

### 35.4 边界与门禁

- 不移植角摩擦乘子、速度级静/动切换、`contactRadius` 与线/角重要性分割、`HK_ACC_5_BIT` / `HK_ACC_10_BIT` 近似除法、`sqrtInverse` 与 `m_frictionFraction ×15` half 导出；不修改公共求解器签名或摩擦数据结构。
- 不宣称与 C++ 或真实 `.hkx` 资产逐位等价；本阶段只宣称与 Rust 旧实现逐位一致，C++ 黄金轨迹与真实资产仍为外部阻塞。
- 门禁：`cargo test -j 1`（698 lib 测试 + 全部集成测试，28 doctest 通过 / 1 忽略）、`cargo clippy --all-targets -- -D warnings` 零警告、触及文件 `rustfmt --edition 2024 --check` 无 diff（仓库既有未触及文件 fmt diff 未改动）、严格 `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、`cargo build --release`、`git diff --check`、`cargo bench --bench simulation -- --quick` 全绿。

## 36. 法向冲量裁剪 opt-in（材质库联动，2026-12-08）

### 36.1 落地范围

- `src/phys_body/material.rs`：`Material` 增加 `max_contact_impulse`（默认 `f32::MAX`）与 `fraction_of_clipped_impulse_to_apply`（默认 `1.0`），组合规则均为双边 `min`；fraction 额外钳到 `[0, 1]`，非有限值归零。
- `src/phys_world/cinfo.rs`：`WorldCinfo::with_impulse_clipping` opt-in，默认关闭。关闭时 prepared 行写哨兵值 `f32::MAX / 1.0`，求解器完全走旧表达式。
- `src/phys_world/world/step.rs` / `tasks.rs` / `solver_data.rs`：组合值经 `PreparedContactPoint` → `ContactConstraint` 贯通；`SolverBlockRow` 与 `SolverDataView` 暴露同名字段，hook 可在最终建行前编辑。
- `src/phys_solver/solver.rs`：内部 `SolveOptions { circular_cone, impulse_clipping }` 统一承载 opt-in 分支，公共求解器签名不变；`clip_normal_delta` 复刻 SDK `ImpulseClipper::clipAbove` 的 select 语义。

### 36.2 行为与逐位一致性

- SDK 裁剪的是**每次迭代的增量冲量**：`lambda > max` 时把增量替换为 `max * fraction`，不是把累积法向冲量夹到 `max`。默认材质 `f32::MAX / 1.0` 不触发分支。
- 默认关闭时 `GOLDEN_TRACE_30`、S1–S30、`glam_parity`、材质库与 block-stream 既有测试、1/4 线程轨迹逐位不变；自定义材质设置有限 cap 但开关关闭时仍逐位不变。
- 开启后行为可区分：落地盒在低 cap 下支撑不足、y 位置低于未裁剪路径；1/4 线程 `hvk-trace v1` 逐位相等；block hook 修改行字段后行为随修改值变化。
- 新增 3 个求解器单测、1 个材质组合单测、1 个 block hook 行字段单测，以及 `tests/impulse_clipping.rs` 4 个集成测试。

### 36.3 基线对比（quick 模式，同机，改动前后各两次采样）

| 基准 | 改动前 quick | 本次 quick | 说明 |
|---|---:|---:|---|
| `world_fall_n` (ms/step) | 0.021 / 0.021 | 0.020 / 0.022 | 默认关闭，噪声带内 |
| `world_stack_10` (ms/step) | 0.006 / 0.006 | 0.006 / 0.008 | 默认关闭，噪声带内 |
| `world_impulse_clipping_off` (ms/step) | — | 0.036 / 0.041 | 8 盒压地面关闭对照 |
| `world_impulse_clipping_on` (ms/step) | — | 0.039 / 0.045 | 开启后接触状态改变，数值不做跨机器百分比承诺 |

### 36.4 边界与门禁

- 不移植 `hknpContactImpulseExceededEvents`、`m_clipMode` / `CLIP_ONE`、sticky `clipBelow`、64 字节 Jacobian 字节布局、原始指针直写、`×15` 量化或 SDK 近似除法；immediate contact 使用默认哨兵值。
- 不宣称与 C++ 或真实 `.hkx` 资产逐位等价；本阶段只宣称与 Rust 旧实现逐位一致，C++ 黄金轨迹与真实资产仍为外部阻塞。
- 门禁：`cargo test -j 1`、触及文件 `rustfmt --edition 2024 --check --config skip_children=true`、`cargo clippy --all-targets -- -D warnings`、严格 `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、`cargo build --release`、`git diff --check`、`cargo bench --bench simulation -- --quick` 全绿。具体测试计数以最终门禁输出为准。

## 37. 角摩擦乘子 opt-in（3D 摩擦圆，2026-12-09）

### 37.1 落地范围

- `WorldCinfo::with_angular_friction`（默认 `false`）开启后，行构建从流形锚点（首个接触点）到当前接触点求确定性 `contactRadius`（平方距离加 `1e-12` 后精确 `sqrt`）；默认仍写 `ContactConstraint::contact_radius = 0`，求解器不进入角分支。
- `src/phys_solver/solver.rs` 按 SDK `calcAngularJac` 计算法线角轴有效质量（`damping = 1`，`effMassFactor / Σ(n·I⁻¹n)`），按 `solve3dFriction` 的线/角重要性分割（`[1/15, 1]`，精确除法）共享一个摩擦圆；只有超限分支写回 `fraction = min(linMultiplier, angMultiplier)`，未裁剪保持 `1`。
- `SolveOptions` 增加 `angular_friction` 字段；公共 `Solver` 入口签名不变，串行/并行/island 求解路径复用同一 `SolveOptions`。`SolverDataView` 首版不暴露 `contact_radius`。
- `finalize_contact_rows_chunk` 对同一 manifold 的所有点共用确定性锚点；单点流形回退到 epsilon 半径。block-stream immediate contact 保持 `contact_radius = 0`。

### 37.2 行为与逐位一致性

- 默认关闭时 `GOLDEN_TRACE_30`、S1–S31、`glam_parity`、圆形摩擦锥/冲量裁剪既有测试与 1/4 线程轨迹全部不变；自定义 `contactRadius` 但开关关闭时同样逐位不变。
- 新增 4 个求解器单测：超限重要性分割、未超限 fraction 为 1、关闭路径与旧实现逐位相等、开启后自旋与切向滑移被抑制。
- `tests/angular_friction.rs` 3 个集成测试：关闭与默认世界逐位相等、旋转盒在开启后角速度更低、开启后 1/4 线程 `hvk-trace v1` 逐位相等。
- `cargo test -j 1` 全绿：707 lib 测试 + 全部集成测试，28 doctest 通过 / 1 忽略。

### 37.3 同机基准

| 基准 | 采样 1 | 采样 2 | 场景 |
|---|---:|---:|---|
| `world_angular_friction_off` (ms/step) | 0.041 | 0.041 | 8 个旋转盒压同一地面 |
| `world_angular_friction_on` (ms/step) | 0.047 | 0.051 | 角分支增加角轴质量与裁剪计算 |
| `world_fall_n` (ms/step) | 0.014 | 0.017 | 默认关闭路径，噪声带内 |

- 新增隔离基准 off/on；只记录本机数值，不承诺跨机器固定百分比。

### 37.4 边界与门禁

- 不移植 `FEAT_FRICT_BLOCK` 2×2 耦合、`FEAT_FRICT_ESTIMATE`、`HK_ACC_5_BIT/10_BIT` 近似除法、`sqrtInverse`、`m_frictionFraction ×15` half 导出、`m_extraStaticSolveSpeedThreshold`，也不暴露角摩擦字段给 block-stream hook。
- 不宣称与 C++ 或真实 `.hkx` 资产逐位等价；本阶段只宣称与 Rust 旧实现逐位一致，C++ 黄金轨迹与真实资产仍为外部阻塞。
- 门禁：`cargo fmt --all -- --check`（触及文件另做 `rustfmt --edition 2024 --check --config skip_children=true`）、`cargo clippy --all-targets -- -D warnings`、`cargo test -j 1`、`cargo build --release`、严格 `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、`git diff --check`、`cargo bench --bench simulation -- --quick` 全绿。

## 38. 速度级静/动摩擦切换 opt-in（跨步 RHS，2026-12-09）

### 38.1 落地范围

- `WorldCinfo::with_velocity_friction_switch`（默认 `false`）开启后，`ContactImpulseCache` 为每个匹配行持久化上一步的切向/角向速度 RHS；关闭时缓存写零，公共求解器签名不变。
- 求解器新增 crate-private `FrictionFeedback` 与 `solve_contacts_subset_with_feedback`；`SolveOptions::velocity_friction_switch` 控制两件事：从摩擦速度投影中扣减缓存 RHS，以及把最后一步速度按 `delta_time × friction_fraction` 导出为下一步 RHS。导出值取负以对应 SDK 的负 `m_frictionRhsFactor`，精确运算替代 `HK_ACC_*` 与 `×15` half 量化。
- `PreparedContactPoint` / `ContactConstraint` / `IslandSolveResult` 透传反馈，串行/scoped/pooled/island 四条路径按稳定索引归并；`SolverDataView` 不暴露 RHS，不扩大 hook 可编辑面。
- 该语义不是 `m_extraStaticSolveSpeedThreshold`（法向 extra static solve 的速度判据）；后者仍不明确排除。

### 38.2 行为与逐位一致性

- 默认关闭时 `GOLDEN_TRACE_30`、S1–S32、`glam_parity`、角摩擦/圆形锥/冲量裁剪既有测试与 1/4 线程轨迹全部不变；即使材质或缓存带有非零 RHS 字段，关闭开关仍逐位不变。
- 新增 3 个求解器单测（RHS 导出、开启后行为改变、关闭时字段无效）、1 个缓存单测（跨步携带与 `replace` 清零）、`tests/material_library.rs` 2 个集成测试（低速滑移减小、1/4 线程逐位相等）。
- `cargo test -j 1` 全绿：711 lib 测试 + 全部集成测试，28 doctest 通过 / 1 忽略。

### 38.3 同机基准

| 基准 | 采样 1 | 采样 2 | 场景 |
|---|---:|---:|---|
| `world_velocity_friction_switch_off` (ms/step) | 0.054 | 0.044 | 8 个低速滑块压同一地面 |
| `world_velocity_friction_switch_on` (ms/step) | 0.054 | 0.045 | 跨步 RHS 读写，噪声带内 |
| `world_fall_n` (ms/step) | 0.023 | 0.019 | 默认关闭路径，噪声带内 |

- 新增隔离基准 off/on；只记录本机数值，不承诺跨机器固定百分比。

### 38.4 边界与门禁

- 不移植 `m_extraStaticSolveSpeedThreshold`、`HK_ACC_5_BIT/10_BIT`、`sqrtInverse`、`×15` half 导出、`FEAT_FRICT_ESTIMATE`、`FEAT_FRICT_BLOCK` 或真实资产布局；不宣称与 C++ / 真实 `.hkx` 资产逐位等价。
- 同一接触行跨步匹配仍基于几何 local point + normal，而非 SDK 顶点 ID；warm-start 关闭时按既有语义清空缓存，RHS 一并归零。
- 门禁：`cargo fmt --all -- --check`（触及文件另做 `rustfmt --edition 2024 --check --config skip_children=true`）、`cargo clippy --all-targets -- -D warnings`、`cargo test -j 1`、`cargo build --release`、严格 `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、`git diff --check`、`cargo bench --bench simulation -- --quick` 全绿。

## 39. 运动速度上限 opt-in（运动属性模板，2026-12-09）

### 39.1 落地范围

- `WorldCinfo::with_motion_speed_limit`（默认 `false`）开启后，`MotionProperties` / `MotionPropertiesLibrary` 只承载 `m_maxLinearSpeed` / `m_maxAngularSpeed`；库预置 SDK 五个预设（STATIC 0/0、DYNAMIC 200/100、NO_GRAVITY 200/100、ANIMATED 200/100、DEBRIS 100/10），并提供 `add_entry` / `update_entry` / `get`。
- `Motion` 把两个上限存在速度向量的 `w` 语义位置（`f32::MAX` 对应 SDK `HK_REAL_HIGH`），`set_linear_velocity_limited` / `set_angular_velocity_limited` 按 `setLinearVelocity` 直译：ordered `speedSq ≤ max²` 直接赋值，超限用 `max × (1/sqrt(speedSq)) × (1−2·eps)` 裁剪以保证幂等（HNP-4050），NaN 分量按 SDK 的 `hkResult` 失败处理（拒绝写入）。
- 三处接入：建体时用 `cinfo.motion_properties_id` 做 `syncSpeedLimits`；`World::set_body_motion_properties` 记录 ID（共享体走组的单一 motion）；步入口对所有 live motion 重同步模板（SDK 警告模板改动下一步才传播），积分回写经裁剪 setter（SDK 的 `hknpSolverIntegrator` 同样调用 `setLinearVelocity`）。
- 关闭时仍走原直接赋值路径，不读模板、不增加每步工作；公共求解器签名、缓存结构与 `SolverDataView` 均不变。

### 39.2 行为与逐位一致性

- 默认关闭时 `GOLDEN_TRACE_30`、S1–S33、`glam_parity`、既有摩擦 opt-in 测试与 1/4 线程轨迹全部不变。
- 新增 6 个核心单测（轴/斜向裁剪、幂等、NaN 拒绝、模板回放 + 库校验）与 `tests/motion_speed_limit.rs` 9 个集成测试：关闭逐位、轴/斜向裁剪、角速度裁剪、NaN 拒绝、重复赋值逐位幂等、模板更新下一步传播、模板指派与 ID 校验、求解回写限速、1/4 线程逐位。
- `cargo test -j 1` 全绿：717 lib 测试 + 全部集成测试，28 doctest 通过 / 1 忽略；`docs/phase9-test-matrix.md` #25 → Ported，新增 S34。

### 39.3 同机基准

| 基准 | 采样 1 | 采样 2 | 场景 |
|---|---:|---:|---|
| `world_motion_speed_limit_off` (ms/step) | 0.006 | 0.005 | 8 个高速球带模板但不启用 |
| `world_motion_speed_limit_on` (ms/step) | 0.007 | 0.009 | 建体同步 + 每步回写裁剪 |
| `world_fall_n` (ms/step) | 0.090 | 0.065 | 默认关闭路径，噪声带内 |

- 新增隔离基准 off/on；只记录本机数值，不承诺跨机器固定百分比。

### 39.4 边界与门禁

- 不移植 damping、gravity factor、solver stabilization、deactivation/full-cast 设置、`hknpMotionPropertiesLibrary` 的槽重用事件或 16 字节对齐布局；不宣称与 C++ 或真实 `.hkx` 资产逐位等价。
- 角速度在 Rust 侧存世界空间、SDK 存运动空间；幅值上限等价，但不提供局部角速度上限切换。SDK 的 `sqrtInverse<HK_ACC_FULL>` 用精确 `sqrt` + 倒数替代，断言用 `3·eps` 容差而非逐位相等。
- 门禁：`cargo fmt --all -- --check`（触及文件另做 `rustfmt --edition 2024 --check --config skip_children=true`）、`cargo clippy --all-targets -- -D warnings`、`cargo test -j 1`、`cargo build --release`、严格 `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、`git diff --check`、`cargo bench --bench simulation -- --quick` 全绿。

## 40. SDK 测试矩阵移植：高度场扩展 + 约束映射校验 + 内接球（2026-12-09）

### 40.1 落地范围

- **#18 高度场**（`src/phys_shape/height_field.rs`、`src/phys_collide/query.rs`）：新增 `QuadType`（`FOLD_VERTICES_0_3` 默认 / `FOLD_VERTICES_1_2` opt-in）、`cell_triangle_indices`（SDK 固定索引表 0-2-3/3-1-0 vs 0-2-1/3-1-2）、`cell_triangle_vertices`、`get_min_max_in_region_inclusive`（子矩形扫描，结果与 SDK min-max tree 对外等价）；`leaf_key::height_field_shape_keys` 按升序枚举全部 leaf key（`hknpShapeKeyIterator` 子集）。raycast 与 leaf-key 遍历接入 `quad_type`：默认折叠保持本仓库原顶点序（逐位不变），1-2 折叠走 SDK 角点索引。`testHeights`（min-max tree `invMultiplier` 编码）未移植。
- **#2 约束映射**（`src/phys_world/world/constraints.rs`、`tests/body_to_constraints_map.rs`）：新增公共 `World::constraints()`（`getConstraints` 全量槽序迭代器）；移植 `_st` 子测试：100 静态 body、4950 个 ball-socket 约束（body i 挂 i 个，目标 `(i+c+1) % n`），分批（每批 100、倒序）销毁后逐批做 `validate_body_to_constraints`（逐 body 断言 per-body 视图 == 全量扫描视图）。`_mt` 并发分配子测试不可表达，如实记录。
- **#19 内接球**（`src/base_geometry/inner_sphere.rs`、`src/phys_shape/mod.rs`、`tests/inner_sphere.rs`）：逐式移植 `hkGeometryUtils::calculateInnerSphere`（`calculateResultingVelocity` 1/2/3 速度归约、`findNextPlane`/`findNextTouchingPlane` 四速度丢一重试、`shrinkPlanes`、最终半径取原始平面最小距离）；`phys_shape::inner_sphere_planes` 从 `polytope_faces` 推导平面集（`(normal, -dot3(normal, v0))`）；测试本地移植 `PseudoRandomGenerator`（LCG）与 `fineTuneInnerSphere`（12 方向 0.001 步长爬山）。

### 40.2 行为与一致性

- 默认查询/求解路径零变化：高度场默认折叠的 raycast 三角形顶点序与改动前完全相同（角点索引表 `([0,1,3],0),([0,3,2],1)` 等价旧 `[p00,p10,p11],[p00,p11,p01]` 列表）；`World::constraints()`/`inner_sphere_planes`/`calculate_inner_sphere` 均为纯新增。`GOLDEN_TRACE_30`、S1–S34、`glam_parity` 不变。
- 新增集成测试：`original_unit_tests.rs` 3 个（testShapeKeys/testGetMinMaxInRange/testCellTriangleIndices 移植，含区域 min/max 位相等与 SDK 索引表断言）、`body_to_constraints_map.rs` 1 个、`inner_sphere.rs` 5 个（basic 1% / random 2% 微调界 / invalid 失败 / 逐位确定性 / 无面形状无平面集）。
- 已知偏差：#18 默认折叠 raycast 顶点序按仓库惯例而非 SDK 绕序（模块文档注明）；#19 随机凸体走确定性 QuickHull 子集，不宣称与 C++ 逐位一致；#2 不移植增量映射对象与 `_mt` 并发路径。

### 40.3 矩阵与门禁

- `docs/phase9-test-matrix.md`：#2 → Ported（结构）、#19 → Ported、#18 保持 Partial（备注扩展），计数 10 Ported / 9 Partial / 22 Blocked；新增场景行 S35–S37。
- 门禁：`cargo fmt`（触及文件另做 `rustfmt --edition 2024 --check --config skip_children=true`）、`cargo clippy --all-targets -- -D warnings`、`cargo test -j 1`、`cargo build --release`、严格 `cargo doc --no-deps`、`git diff --check`、`cargo bench --bench simulation -- --quick` 全绿（本阶段不触及热路径，bench 冒烟仅作回归确认）。

## 41. 凸包简化的内接球上限（#12 `NpConvexHullSimplificationLimitTest`，2026-12-10）

### 41.1 落地范围

- **`HullSimplifyConfig` 新字段**（`src/base_geometry/convex_hull.rs`）：`limit_simplifications_based_on_inner_sphere_radius: f32`，默认 `-1.0` 关闭，任何非负有限值开启；新常量 `INNER_SPHERE_SIMPLIFICATION_PERCENTAGE = 0.05`。忠实 SDK：config 值本身**只作开启标志**，百分比硬编码 5%；NaN/Inf 被 `validate_simplify_config` 拒绝为 `InvalidConfig`。
- **`base_geometry::inner_sphere_radius`**（`src/base_geometry/convex_hull.rs`）：按 SDK `getInnerSphereRadius`（`hknpConvexShape.cpp:1223-1258`）复用 §40 的 `calculate_inner_sphere`——`planes_from_hull` 提供平面，顶点质心作初始中心；失败/低维回退为顶点 AABB 最小半边长（对应 `calcInnerSphereAabb`）。
- **两处裁剪**：`simplify_convex_hull` 用 `min(config.tolerance, inner_radius × 0.05)` 作为实际简化容差；`ConvexHullShape::try_from_points_simplified`（`src/phys_shape/convex_hull.rs`）对正的 `convex_radius` 做同样裁剪（`hknpConvexShape.cpp:1451-1460`）。默认关闭时完全走旧代码路径。

### 41.2 行为与一致性

- opt-in 字段默认 -1，所有既有 hull 构造/简化/世界轨迹逐位不变；不触及宽相与求解器。`GOLDEN_TRACE_30`、S1–S37、`glam_parity` 不变。
- 新增测试：`tests/convex_hull_simplification.rs` 2 个 `testBox` 移植断言（关闭时凸半径 ≈0.01、0.1% 容差；开启时 ≤0.0005）+ NaN config 拒绝；`base_geometry::convex_hull.rs` 4 个单测（立方体内接球半径、低维回退、显式裁剪容差等价、NaN 拒绝）。既有 4 个集成测试与 11 个原 `base_geometry::convex_hull` 单测保持不动。
- 已知偏差：低维/退化 hull 走 AABB 回退，不宣称与 C++ 逐位一致；`m_minArea`/`m_minEdgeLength`/`ensureContainment` 与布尔运算未移植（原 `testBox` 不覆盖，继续列为后续项）。

### 41.3 矩阵与门禁

- `docs/phase9-test-matrix.md`：#12 → Ported（上限配置），计数 11 Ported / 8 Partial / 22 Blocked；新增场景行 S38。`README.md` 模块表/计数与本报告同步。
- 门禁：触及文件 `rustfmt --edition 2024 --check --config skip_children=true`、`cargo clippy --all-targets -- -D warnings`、`cargo test -j 1`、`cargo build --release`、严格 `cargo doc --no-deps`、`git diff --check`、`cargo bench --bench simulation -- --quick` 全绿。

## 42. 网格 leaf shape 查询（#24 `NpMeshShapeUnitTest`，2026-12-10）

### 42.1 落地范围

- **`MeshShape::leaf_triangle_vertices`**（`src/phys_shape/mesh.rs`）：按存储三角形索引顺序返回 leaf 三角形三个世界顶点（`hknpMeshShape::getLeafShapes` 三角形子集），越界返回 `None`；形状层不解析 `ShapeKey`，维持 `phys_shape → phys_collide` 零反向依赖。
- **`leaf_key::{mesh_shape_keys, mesh_triangle_index}`**（`src/phys_collide/query.rs`）：仿 `height_field_shape_keys` 按索引升序列出网格三角形的 portable key；`mesh_triangle_index` 校验 key 类型与索引范围后解码回三角形索引，与既有 `mesh_leaf_key`（Portable 布局）逐位一致；在 `phys_collide/mod.rs` 重新导出。

### 42.2 行为与一致性

- 全部为查询侧新增 API，不修改 `ShapeKeyLayout` 默认值、`WorldCinfo::with_sdk_shape_keys`、宽相或求解器；默认查询/世界轨迹逐位不变，`GOLDEN_TRACE_30`、S1–S38、`glam_parity` 不变。
- 新增测试：`tests/original_unit_tests.rs` 的 `np_mesh_shape_leaf_shape_query`（key 枚举/解码、leaf 顶点与 SDK helper xyz 几何、baked-vs-collector 缩放等价、compound 嵌套 key 编码）；`src/phys_shape/mesh.rs` 1 个单测（顶点顺序、越界）。既有 `np_mesh_shape_unit_test_structural` 与 mesh 单测保持不动。
- 已知偏差：`hknpCompressedMeshShape`/`hknpExternMeshShape` 属 #22（Blocked），本测试以 `MeshShape` + `CompoundShape` 结构替代；key 为 Portable 编码，不宣称与 SDK `hknpShapeKey` 逐位相同；无 material/connectivity 解码（shape tag codec 属 #38）。

### 42.3 矩阵与门禁

- `docs/phase9-test-matrix.md`：#24 → Ported（结构/行为等价），计数 12 Ported / 7 Partial / 22 Blocked；新增场景行 S39。`README.md` 模块表/计数同步。
- 门禁：触及文件 `rustfmt --edition 2024 --check --config skip_children=true`、`cargo clippy --all-targets -- -D warnings`、`cargo test -j 1`、`cargo build --release`、严格 `cargo doc --no-deps`、`git diff --check`、`cargo bench --bench simulation -- --quick` 全绿（不触热路径，bench 冒烟仅作回归确认）。

## 43. 高度场 min-max 树与 HNP-1300（#18 `NpHeightFieldShapeUnitTest`，2026-12-10）

### 43.1 落地范围

- **`MinMaxQuadTree`**（新建 `src/phys_shape/height_field_min_max_tree.rs`）：逐式移植 `hknpMinMaxQuadTree.{h,cpp,inl}` 的 `init`（金字塔层数、`m_offset`/`m_multiplier`/`m_invMultiplier`）、`setMinMax`（`(h-offset)*invMultiplier ± 1` 饱和到 `u16`、按 `(x&1)+2*(z&1)` 打包）、`getMinMax`、`updateRegion`/`buildTree`（越界 min→`0xffff`、max→0），并在 `phys_shape/mod.rs` 导出 `MinMaxQuadTree`/`MinMaxLevel`。
- **`HeightFieldShape::with_min_max_tree`**（`src/phys_shape/height_field.rs`）：opt-in 构造器，逐样本 `set_min_max` 后 `build_tree`，`min_max_tree()` 访问器对应 SDK `m_boundingVolumeData`；默认构造器与 `with_quad_type` 保持 `None`，奇数尺寸返回 `InvalidDimensions`（SDK `init` 要求偶数）。
- **`invMultiplier` 守卫**（`hknpMinMaxQuadTree.cpp:42`）：`max <= min` 时取 `0.0`，复现 HNP-1300「平坦高度场不能产生 INF」回归。`tests/original_unit_tests.rs::np_height_field_shape_test_heights` 复刻 C++ `testHeights` 的 10 个平坦高度用例 + 非平坦有限正值断言。

### 43.2 行为与一致性

- 树为纯新增 opt-in 表示，不替换默认扫描版 `get_min_max_in_region_inclusive`；`ShapeKeyLayout` 默认值、raycast/leaf-key、宽相与求解器均未改动，`GOLDEN_TRACE_30`、S1–S39、`glam_parity` 逐位不变。
- 新增测试：`tests/original_unit_tests.rs` 1 个 `testHeights` 移植；`height_field_min_max_tree.rs` 6 个单测（flat 守卫、非 flat 倒数、量化往返、两层聚合、非方形层分辨率、重复构造逐位相等）。既有 4 个高度场集成测试与 19 个 `height_field`/`height_field_min_max_tree` 单测全绿。
- 已知偏差：树的 `u16` 量化含 ±1 保护与饱和，不宣称与扫描版 min/max 逐位等价；padding 格（SDK 构建器的 `HK_REAL_MAX` 填充）不在本项；Rust `round` 与 SDK `storeSaturateUint16` 在极端值上可能差 1 LSB（单测按 `4×multiplier` 容差）；不宣称与 C++ 量化逐位一致。

### 43.3 矩阵与门禁

- `docs/phase9-test-matrix.md`：#18 → Ported（opt-in 树 + HNP-1300 回归），计数 13 Ported / 6 Partial / 22 Blocked；新增场景行 S40。`README.md` 模块表/计数同步。
- 门禁：触及文件 `rustfmt --edition 2024 --check --config skip_children=true`、`cargo clippy --all-targets -- -D warnings`、`cargo test -j 1`、`cargo build --release`、严格 `cargo doc --no-deps`、`git diff --check`、`cargo bench --bench simulation -- --quick` 全绿（不触热路径，bench 冒烟仅作回归确认）。

## 44. 凸形状构建配置与 radius 收缩（#14 `NpConvexShapeConstructionTest`，2026-12-10）

### 44.1 落地范围

- **核验口径修正**：原矩阵备注「缺完整 face connectivity 与 mutable shape」与 C++ 测试不符——`NpConvexShapeConstructionTest.cpp:39-40` 的 volume/COM 断言已被 SDK 注释，测试也不含 connectivity/mutable 断言，`m_buildFaces` 仅是构造开关。真实缺口是 `hknpConvexShape::BuildConfig` 的开关与 radius 收缩语义。
- **构建配置**（`src/phys_shape/convex_hull.rs`）：新增 `ConvexBuildConfig`（`build_faces`/`shrink_by_radius`/`extra_transform`/`mass_config`，默认同 SDK `BuildConfig`）与 `try_from_points_with_config`/`try_from_half_extents_with_config`。正 radius 且 `shrink_by_radius` 时复用 `base_geometry::shrink_hull`（平移面平面 + 三平面求交重建顶点）实现内缩保持 nominal AABB；关闭收缩则膨胀 AABB。`extra_transform` 烘焙进顶点；`build_faces=false` 清 faces 走 AABB 质量回退。
- **shrink helper**（`src/base_geometry/convex_hull.rs`）：`shrink_hull` 复用私有 `planes_from_hull`/`intersect_planes`，平面约定 `normal·p + offset <= 0` 内缩即 `offset + distance`；低维/零距离 no-op，退化返回 `Degenerate`（调用方保留原 hull）。2 个单测覆盖 box 内缩 0.25 → ±0.75、零距离/低维/NaN。
- **质量属性**：收缩后顶点内缩，但 SDK 的 mass 从 nominal（shrink 前）hull 推导；`ConvexHullShape` 新增可选 `mass_geometry`（shrink 前顶点+面），仅 config 构造设置，默认构造器为 `None`，`mass_properties` 优先用它。

### 44.2 行为与一致性

- 既有构造器（`try_from_points`/`from_points`/`from_vertices`/`try_from_points_simplified`）签名与几何完全未动；World/场景加载路径不变。`GOLDEN_TRACE_30`、S1–S40、`glam_parity` 逐位不变（determinism 6/6 通过）。
- 新增集成测试 `np_convex_shape_construction_test`：13 个 SDK 活跃子测试等价——half-extents 与 8 顶点各 6 组 AABB/flags（eps 0.001）、固定 seed extra-transform 旋转+平移 AABB（eps 0.13）、变换后惯性张量逆旋回局部与 box 解析公式 3×3 全分量 < 0.01、原构造器几何与 `shrink_by_radius=false` 逐位相等。
- 已知偏差：半径收缩对一般凸体为平面内缩近似（box 精确），不宣称 SDK `absoluteScale` clamped-planes/feature-preservation 逐位一致；`extra_transform` 用固定 seed LCG 且旋转角限幅（SDK 随机旋转 + 0.13 eps）；face connectivity/mutable 仍属 #26/#27 Blocked。

### 44.3 矩阵与门禁

- `docs/phase9-test-matrix.md`：#14 → Ported 并修正备注口径，计数 14 Ported / 5 Partial / 22 Blocked；新增场景行 S41。`README.md` 模块表新增 ConvexHull 构建配置行、计数同步。
- 门禁：触及文件 `rustfmt --edition 2024 --check --config skip_children=true`、`cargo clippy --all-targets -- -D warnings`、`cargo test -j 1`、`cargo build --release`、严格 `cargo doc --no-deps`、`git diff --check`、`cargo bench --bench simulation -- --quick` 全绿（不触热路径，bench 冒烟仅作回归确认）。

## 45. 偏转球投射与压缩整数数组（#15 + #8，2026-12-10）

### 45.1 落地范围

- **偏转球投射**（`src/base_geometry/deflected_cast.rs`，新模块）：逐式移植 `hkGeometryUtils::deflectedSphereCast`（`original/Common/Source/Common/GeometryUtilities/Misc/hkGeometryUtils.cpp:2360-2447`）——`c_planeConvexRadius = 0.0001` 的平面内缩、逐平面沿线求交取最近命中、按命中平面反射方向、刷新剩余直线距离，最多 `maxIterations` 次；同时移植 `hkGeometryProcessing::intersectLineWithPlane`（`hkGeometryProcessing.inl:365-375`）。`squaredDistanceFromPointToInfLine` 的 SDK 实现未随源码发布，按点到直线投影公式重写（返回平方距离并写出投影长度，语义即 C++ 调用点的 `toi` 出参）。
- **凸包面平面**（`src/base_geometry/convex_hull.rs`）：把 `merge_coplanar_planes` 的邻接并查集+支撑平面合并主体抽为私有 `merged_hull_planes`，新增 `hull_face_planes(hull, tolerance, min_cos_angle) -> Result<Vec<Vec4>, HullError>` 返回合并后的多边形支撑平面（`Vec4(normal, -support)`，`normal·p + w <= 0` 为内部）；`merge_coplanar_planes` 改为复用同一主体再走三平面求交重建，行为不变。
- **压缩整数数组**（`src/base_container/compressed_int_array.rs`，新模块）：移植 `hknpConnectivityGraph::CompressedIntArray`（`hknpConnectivityGraph.h:127-184`、`.inl:127-175`、`.cpp:533-541`）——`IntSize`（`UNINITIALIZED/UINT8/UINT16/UINT32`，判别值 0/4/2/1）、`getIntSizeFromValue`、`setBitsAndSize`（`((size-1) >> (intSize>>1)) + 1` 个 u32 字）、`clear`、`get/set` 小端打包；越界 panic，debug 构建校验值宽度。`hknpConnectivityGraph` 本体（按边表选择宽度、遍历消费方）不在本阶段。
- **测试**：`tests/deflected_sphere_cast.rs`（7 个测试：6 组手工平面场景 + 16 个确定性随机凸包）与 `tests/compressed_int_array.rs`（宽度阈值 + 三宽度 20 元素读写并整组回读）；模块内另有 3 + 4 个单测与 doc 示例。随机顶点用固定种子本地 LCG（`0x12345678`）替代 `hkUnitTest::PseudoRandomGenerator`。

### 45.2 行为与一致性

- 两个模块均为独立新增：`deflected_sphere_cast`/`hull_face_planes` 是纯函数，`CompressedIntArray` 是独立容器，均不被 `World::step`/加载路径调用；默认热路径与既有基准场景零改动。
- `GOLDEN_TRACE_30`、S1–S41 与既有集成测试逐位不变（本次改动不触 world/shape 构造路径）；`merge_coplanar_planes` 的公开签名、简化结果与既有测试输出不变（仅内部改为复用 `merged_hull_planes`）。
- 已知偏差：#15 只覆盖 `hkGeometryUtils::deflectedSphereCast` 的平面集形式，`hknpDeflectedLinearCast`（世界/形状层偏转投射）仍未移植；随机凸包用例的顶点流与 C++ 不同，且 C++ `squaredDistanceFromPointToInfLine` 无源码可对照，故不宣称与 C++ 逐位一致（几何断言按原测试 1e-3 容差）。#8 只移植独立容器，`hknpConnectivityGraph` 依赖的连通图/边表语义未移植。

### 45.3 矩阵与门禁

- `docs/phase9-test-matrix.md`：#15、#8 → Ported 并补备注口径（原 #15 备注「基础 shape_cast 已实现」与测试实际调用的 `deflectedSphereCast` 不符，已修正），计数 16 Ported / 5 Partial / 20 Blocked；新增场景行 S42（偏转球投射）与 S43（压缩整数数组）。`README.md` 模块表新增「偏转球投射」「压缩整数数组」两行、§8 新增补口条目、两处计数同步。
- 基准（本机 quick 采集，不触热路径，仅冒烟记录；宿主负载敏感、不同运行波动较大）：`deflected_sphere_cast_hull_planes` 约 0.33–0.61 µs/iter（51 个合并面平面）；`compressed_int_array_U8`/`U16`/`U32` 约 1.4–2.6 µs/iter（每 iter 512 次 set + 512 次 get）。既有 `world_fall_n`、`convex_hull_simplify_octagonal_prism` 等场景与 §44 基线同量级。
- 门禁：触及文件 `rustfmt --edition 2024 --check --config skip_children=true`、`cargo clippy --all-targets -- -D warnings`、`cargo test -j 1`、`cargo build --release`、`RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、`git diff --check`、`cargo bench --bench simulation -- --quick` 全绿；全仓 `cargo fmt --all -- --check` 仍会在若干未触及的既有文件上报差异（这些文件内容与 HEAD 逐字节相同，属工具链既有差异，非本阶段引入）。

## 46. 连通图与连通掩码（#9 `NpConnectivityGraphTest`，2026-12-10）

### 46.1 落地范围

- **连通图**（`src/phys_collide/connectivity_graph.rs`，新模块）：移植 `hknpConnectivityGraph`（`original/Physics/Source/Physics/Physics/Base/ConnectivityGraph/hknpConnectivityGraph.{h,inl,cpp}`）与 `hknpConnectivityGraphMask.{h,cpp}`。`initialize` 按 `(node_a,node_b)` 稳定排序边表、生成按 `(node_b,node_a)` 排序的 `edge_ids_b`，并以 `first+1`/`0=invalid` 编码写入每节点两个 `CompressedIntArray` 起点索引；宽度选择保持 C++ 口径（边 id 用 `from_value(E)`，节点索引用 `from_value(E+1)`）。查询侧移植 `findEdge`（下界二分，重复边取第一条）、`forEachNodeEdge`/`findNodeEdges`（先 nodeA 表后 nodeB 表）、`findBoundaryEdges`（节点集异或）、`getOppositeNode`。
- **不交集合**：`findDisjointSets` 使用 `node_count + 1` 的并查集，索引 `node_count` 是内部锚点节点；有掩码时先加启用边再加 `anchor—anchored_node`，无掩码加全部边。`assign_groups` → 最大组前置 → 按节点升序展开组内节点 → 去掉末尾锚点 → 映射集合；仅经锚点相连的集合保持空启用边。全禁用边且无锚点时走 C++ 特例，直接输出单点集合。
- **通用复用件**（`src/base_container/`）：`bit_field.rs` 移植 `hkBitField`/`hkRelOffsetBitField` 所需子集（范围偏移、`get/set/clear`、`bit_count`、升序 `for_each_set_bit`、`assign_all`、`or_with`、padding 清零）；`union_find.rs` 移植 `hkUnionFind` 的 `addEdge`/`collapseTree`/`assignGroups`/`moveBiggestGroupToIndexZero`/`sortByGroupId`（有符号父数组、小根合并）。`CompressedIntArray` 复用 #8 的既有实现。
- **测试**：新增 `tests/connectivity_graph.rs`，逐条移植 `NpConnectivityGraphTest.cpp:116-569` 的 15 个子测试，并补“越界输入返回 `Err` 且图不变”“重复边/自环容忍”两个测试；模块内另有 6 + 5 + 6 个单测（位图边界/扩缩容、并查集分组/最大组平局/组内升序、压缩索引 `+1` 哨兵与宽度阈值）。

### 46.2 行为与一致性

- 三个模块均为独立新增数据层，不被 `World::step`、形状构建或查询路径调用；默认热路径零改动。
- `GOLDEN_TRACE_30`、S1–S43 与既有集成/doctest 逐位不变；全量 `cargo test -j 1` 通过（763 个 lib 测试、全部集成测试、31 doctest 通过 / 1 忽略）。
- 集合内节点按升序输出、最大集合在索引 0、锚点集合索引与 `makeMask` 往返均按 C++ 顺序；所有排序为稳定排序，位图遍历按位升序，未使用 `HashMap` 迭代。
- 重复边与自环无需特判即可参与并查集；`findEdge` 以 `partition_point` 返回第一个重复项。C++ 在单点集合含自环时不推进启用边游标的怪癖被保留并有注释说明。

### 46.3 已知偏差

- `DisjointResult` 为 owned 结果（`Vec<DisjointSet>` + 节点→集合表），未移植调用方托管的 `Buffer`/`LocalBuffer`；`findSetContainingNode` 返回 `Option<usize>`，`initialize` 先校验后修改并返回 `ConnectivityGraphError`（C++ 用断言）。
- `PackedManifold` 仅保留不透明空类型：`pack`/`unpack`、`m_manifolds` 载荷与真实资产 manifold 未移植；`has_edge_manifolds()` 恒为 `false`。
- `hknpConnectivityGraphBuilder`、`hknpShapeConnectivityGraph` 形状属性挂接、`hkUnionFind` 的 `merge`/`reindex`/`isOneGroup` 未移植；`phys_world::island` 的 islands union-find 未改为复用新 `UnionFind`（其 `usize` 父数组与岛顺序承载行为，改动留待单独验证）。
- 重复边的 edgeId 映射使用稳定排序，不宣称与 C++ `explicitStackQuickSort` 的非稳定次序逐位一致；不宣称与 C++ 或真实资产整体逐位等价。

### 46.4 矩阵与门禁

- `docs/phase9-test-matrix.md`：#9 → Ported（图/掩码子集）并写入偏差口径；计数由 16 Ported / 5 Partial / 20 Blocked 更新为 17 / 5 / 19；新增场景行 S44（连通图与连通掩码）。`README.md` §3 的 `phys_collide`/`base_container` 行补充条目，§8 新增完成项，两处计数同步。
- 基准（本机 quick 采集，仅冒烟记录；宿主负载敏感）：`connectivity_graph_find_disjoint_small` 约 1.21 µs/iter（10 节点/10 边，含掩码）；`connectivity_graph_build_very_large` 约 7.21 ms/iter（4000 节点/120000 边重建）；`connectivity_graph_find_disjoint_very_large` 约 1.57 ms/iter（同规模一次分组）。既有 `world_fall_n` 等场景与 §45 基线同量级。
- 门禁：`rustfmt --edition 2024 --check --config skip_children=true`（触及文件）、`cargo clippy --all-targets -- -D warnings`、`cargo test -j 1`、`cargo build --release`、`RUSTDOCFLAGS='-D warnings' cargo doc --no-deps`、`cargo bench --bench simulation -- --quick`、`git diff --check` 全绿；全仓 `cargo fmt --all -- --check` 的既有未触及文件差异未改动。
