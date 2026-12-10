# Phase 9 测试矩阵与基准场景

> 状态：Rust 侧测试/基准实施计划（2026-12-09）。原版 C++ 黄金基准运行受外部构建条件阻塞，详见 §5。

## 1. 目标与原则

Phase 9 的目标不是“补几个测试”，而是给迁移建立可重复的验证层次：

- **L0 单元层**：`base-types` / `base-math` / `base-memory` / `base-container` / `base-thread` 已有 165 个单元测试（另含文档测试）。
- **L1 形状层**：AABB、support、bounding radius、体积、Mesh BVH、HeightField 采样。
- **L2 生命周期层**：BodyId/BodyIndex 分配/销毁/槽复用、serial 失效、Motion 生命周期。
- **L3 碰撞层**：宽相确定性、GJK 距离/相交、EPA 穿透、流形约定。
- **L4 求解层**：法向冲量停止接近速度、摩擦削减切向速度、静态/动态响应。
- **L5 集成层**：`World::step` 的 gravity→collide→solve→integrate 闭环（自由落体、落地、堆叠、滑动、胶囊/圆柱）。
- **L6 确定性与基准**：同场景两次运行逐位一致；`hvk-trace v1` 可记录、可外部对齐；性能场景可复现。
- **L7 回归**：固定值断言（解析解/容差/不变量），避免“只跑不崩”。

所有新增测试必须满足：

1. 无外部依赖、无网络、无 C++ 运行时；
2. 失败信息包含实际值（便于定位 f32 误差）；
3. 不依赖 wall-clock；只有 benchmark 使用计时；
4. 浮点比较用解析容差或位相等（确定性用 `to_bits`），禁止 `approx` 依赖。

## 2. 原版 41 个 UnitTest 映射

原版位于 `original/Physics/Test/UnitTest/Physics/Physics/`。状态含义：

- **Ported**：Rust 侧有同名/同语义测试，且当前 API 能表达。
- **Partial**：覆盖原测试的结构性子集（查询/序列化等部分缺失）。
- **Blocked**：依赖尚未迁移的系统（原因列在最后一列）。

| # | 原版测试 | 覆盖点 | Rust 状态 | 说明/阻塞原因 |
|---|---|---|---|---|
| 1 | `NpBodyAllocationTest` | body 分配/销毁/索引复用 | Ported | `BodyManager` + serial；显式 desired `BodyIndex` 预留未实现 |
| 2 | `NpBodyToConstraintsMapTest` | body↔constraint 映射 | Ported（结构，2026-12-09） | `World::constraints_of_body` 槽序遍历 + `World::constraints` 全量扫描；`tests/body_to_constraints_map.rs` 移植 `_st` 的 5050→4950 约束分批建/销与逐批校验；`_mt` 并发分配子测试不可表达（`create_*_constraint` 为 `&mut self`），SDK 增量映射对象（`hknpBodyToConstraintsMap`）未移植 |
| 3 | `NpBoundingSphereTest` | 形状包围球 | Ported（凸体 + scaled 凸体） | sphere/box/capsule/hull 与 `ScaledConvexShape` 的 `bounding_radius`（按缩放顶点最远距离 + 半径）；compound 依赖未移植 |
| 4 | `NpBoxShapeUnitTest` | box AABB/凸半径 | Ported（基础） | AABB/support/volume；`shrinkByRadius`/makeFromVertices 未实现 |
| 5 | `NpBreakableCompoundShapeTest` | 可破坏复合体 | Blocked | `hknpBreakableCompoundShape` 未移植 |
| 6 | `NpCalcAabbWithScaleTest` | 缩放形状 AABB | Ported（scaled convex） | `ScaledConvexShape` 支持 `ScaleSurface`/`ScaleVertices` 与旋转世界 AABB；compound/mesh 的缩放仍未移植 |
| 7 | `NpCollisionCachePropertiesTest` | 碰撞缓存属性 | Blocked | collision cache 未移植 |
| 8 | `NpCompressedIntArrayTest` | 压缩整数数组 | Ported（2026-12-10） | `base_container::CompressedIntArray`/`IntSize` 移植 `hknpConnectivityGraph::CompressedIntArray`（8/16/32 位小端打包、`getIntSizeFromValue`、`setBitsAndSize`/`clear`/`get`/`set`）；`tests/compressed_int_array.rs` 移植 `testGetBitsFromValue` 与三宽度 `testSetGet`，并在写入后整组回读以捕获跨元素打包破坏；`hknpConnectivityGraph` 本体（按边表选择宽度、遍历消费方）未移植 |
| 9 | `NpConnectivityGraphTest` | 凸体连接图 | Ported（2026-12-10，图/掩码子集） | `phys_collide::ConnectivityGraph`/`ConnectivityGraphMask`/`DisjointInput`/`DisjointResult` 移植 `hknpConnectivityGraph` + `hknpConnectivityGraphMask`：边按 `(nodeA,nodeB)` 排序、`edgeIdsB` 与 node→edge 索引的 8/16/32 位压缩（`first+1` 哨兵）、`findEdge`/`forEachNodeEdge`/`findNodeEdges`/`findBoundaryEdges`/`getOppositeNode`、并查集分组 + 外部锚点节点 + 最大集合前置、禁用边/锚点掩码与 `Set::makeMask`；`base_container::{BitSet, UnionFind, CompressedIntArray}` 为通用复用件；`tests/connectivity_graph.rs` 移植全部 15 个子测试并加越界输入、重复边/自环两个补充测试。偏差：owned `DisjointResult` 取代 `Buffer`/`LocalBuffer`，查询返回 `Option`、`initialize` 返回 `Result`；`PackedManifold` pack/unpack 与 `m_manifolds` 载荷、`hknpConnectivityGraphBuilder`、`hknpShapeConnectivityGraph` 未移植；重复边的 edgeId 映射不宣称与 C++ 快速排序逐位一致 |
| 10 | `NpConstraintDataMemoryMapTest` | 约束内存布局 | Blocked | 约束系统未移植 |
| 11 | `NpConstraintDeepCopyTest` | 约束深拷贝 | Blocked | 约束系统未移植 |
| 12 | `NpConvexHullSimplificationLimitTest` | 凸包简化上限 | Ported（2026-12-10，上限配置） | `HullSimplifyConfig::limit_simplifications_based_on_inner_sphere_radius`（默认 -1 关闭，非负值开启；SDK 百分比硬编码 0.05）+ `base_geometry::inner_sphere_radius`（平面/质心 + AABB 回退）；`simplify_convex_hull` 裁剪 tolerance、`try_from_points_simplified` 裁剪凸半径；`tests/convex_hull_simplification.rs` 移植 `testBox` 的关闭/开启两断言；`m_minArea`/`m_minEdgeLength`/`ensureContainment` 与布尔运算未移植（不在原 `testBox` 断言内） |
| 13 | `NpConvexHullUtilTest` | 点云→凸包 | Partial（2026-11-23） | `ConvexHullShape::try_from_points`/`from_points` + `base_geometry` 确定性 QuickHull 子集已实现；`hknpConvexHullUtil` 的 face connectivity/质量属性未移植 |
| 14 | `NpConvexShapeConstructionTest` | 凸形状构建/面信息 | Ported（2026-12-10） | 点云凸包 + `ShapeFace`/`polytope_faces` + 确定性简化已实现；`ConvexBuildConfig`（`build_faces`/`shrink_by_radius`/`extra_transform`/`mass_config`）与 `try_from_half_extents_with_config`/`try_from_points_with_config` 复刻 SDK `BuildConfig` 开关与 radius 收缩语义（nominal 质量属性独立于收缩顶点）；`original_unit_tests.rs::np_convex_shape_construction_test` 移植 13 个 SDK 活跃子测试的 AABB/flags/惯性断言。偏差：原测试 volume/COM 断言在 SDK 已注释、face connectivity/mutable shape 不在该测试断言内（仍属 #26/#27）；半径收缩对一般凸体为平面内缩近似，`extra_transform` 用固定 seed，不宣称与 C++ 逐位一致 |
| 15 | `NpDeflectedSphereCastTest` | 偏转球投射 | Ported（2026-12-10） | `base_geometry::deflected_sphere_cast` 逐式移植 `hkGeometryUtils::deflectedSphereCast`（`c_planeConvexRadius=0.0001`、逐平面内缩、沿方向求交、反射与剩余距离刷新、20 次迭代上限）；新增 `intersect_line_with_plane`（`hkGeometryProcessing.inl:365-375`）与 `hull_face_planes`（共面三角形合并为多边形平面，供随机凸体用例）；`tests/deflected_sphere_cast.rs` 移植单平面/双平面/双平面棱边/两平面间滑动/第三平面阻挡/角落阻挡 6 组手工场景 + 16 个确定性随机凸包（质心内接球半半径、目标 `(1,1,1)`、最大平面距离 + 投射半径 ≈ 0，容差 1e-3）；偏差：随机顶点用本地 LCG、`squaredDistanceFromPointToInfLine` 按投影公式重写（SDK 未发布该实现）、不宣称与 C++ 逐位一致；`hknpDeflectedLinearCast`（世界/形状层）仍未移植 |
| 16 | `NpEstimateNumShapeKeysTest` | shape key 数量估计 | Blocked | shape key 迭代器未移植 |
| 17 | `NpEventsAfterWorldCopyTest` | world 拷贝后事件 | Blocked | world copy/事件未移植 |
| 18 | `NpHeightFieldShapeUnitTest` | 高度场采样/AABB/单元 | Ported（2026-12-10） | 网格/scale/AABB + shape key 迭代（`leaf_key::height_field_shape_keys`）、`get_min_max_in_region_inclusive`（扫描版）、`QuadType`/`cell_triangle_indices`/`cell_triangle_vertices` 已覆盖；`MinMaxQuadTree`（`hknpMinMaxQuadTree` u16 量化/±1 保护带/金字塔层）通过 `HeightFieldShape::with_min_max_tree` opt-in 提供，`np_height_field_shape_test_heights` 移植 HNP-1300 flat `invMultiplier==0` 回归；偏差：默认仍走扫描版（树查询不逐位等价）、奇数尺寸返回错误（不实现 padding 格）、默认折叠 raycast 顶点序为仓库原序（见 `height_field.rs` 模块文档） |
| 19 | `NpInnerSphereTest` | 内接球 | Ported（2026-12-09） | `base_geometry::calculate_inner_sphere` 逐式移植 `hkGeometryUtils::calculateInnerSphere`（滚动点/平面收缩，平面集由 `phys_shape::inner_sphere_planes` 从多边形面推导）；`tests/inner_sphere.rs` 移植 basic/random/invalid 三个子测试（1%/2% 容差与原测试一致）；偏差：随机凸体用确定性 QuickHull 子集而非 `makeFromVertices`、RNG 为测试本地 LCG、不宣称与 C++ 逐位一致 |
| 20 | `NpManyBodiesTest` | 大量 body 创建/销毁 | Ported（结构） | body 数量/生命周期；原测试的 capacity/碰撞统计语义有差异 |
| 21 | `NpMassPropertiesTreeTest` | 质量属性树 | Partial（2026-11-22） | `MassPropertiesTree`/`CompressedMassProperties` 四子成组压缩聚合已实现；真实资产 golden 未验证 |
| 22 | `NpMeshShapeCompressionTests` | 压缩网格 | Blocked | `hknpCompressedMeshShape` 未移植 |
| 23 | `NpMeshShapeInteriorPrimitivesTest` | 网格内部图元 | Blocked | 复合窄相/内部三角形未移植 |
| 24 | `NpMeshShapeUnitTest` | 网格 BVH/三角形 | Ported（2026-12-10） | 顶点/三角形/BVH 叶子覆盖 + `leaf_key::mesh_shape_keys`/`mesh_triangle_index`（`hknpShapeKeyIterator` 子集）、`MeshShape::leaf_triangle_vertices`（`getLeafShapes` 三角形子集）+ `original_unit_tests.rs` 的 `np_mesh_shape_leaf_shape_query`（key 枚举/顶点收集/缩放等价/compound 嵌套 key）；偏差：compressed/extern 网格属 #22、key 为 Portable 编码不宣称与 SDK 逐位一致、无 material/connectivity |
| 25 | `NpMotionSpeedLimitTest` | 速度上限 | Ported（2026-12-09） | `MotionProperties` 速度模板 + 幂等裁剪 + 下一步同步 + 求解回写限速；仅线/角速度上限，damping/gravity factor 与 C++ 资产精度未移植 |
| 26 | `NpMutableConvexShapeTest` | 可变凸形状 | Blocked | mutability/signals 未移植 |
| 27 | `NpMutablePrimitiveConvexShapeTest` | 可变基础凸体 | Blocked | 同上 |
| 28 | `NpRayCastTest` | 射线查询 | Ported（Phase 11） | 凸体 raycast + mesh/height field/compound 遍历、范围/内部命中、确定性排序；`hkcdRayQueryFlags`/shape tag 解码未移植 |
| 29 | `NpRebuildConvexShapeMassPropertiesAccuracyTest` | 重建质量属性精度 | Partial（2026-11-21） | `MassConfig`/`MassProperties` 含各形状解析与复合聚合、`set_body_mass_distribution` 已实现；真实 C++ 资产精度逐位对齐未验证 |
| 30 | `NpSerializeConvexTest` | 凸体序列化 | Blocked | hkx 序列化未移植 |
| 31 | `NpShapeCastTest` | 形状投射 | Ported（Phase 11） | 凸-凸 conservative advancement + 复合目标叶子遍历、容差、起始穿透；旋转 cast 未移植 |
| 32 | `NpShapeManagerUnitTest` | shape manager | Blocked | shape manager 未移植 |
| 33 | `NpShapeMemoryMapTest` | shape 内存布局 | Blocked | in-place shape buffer 未移植 |
| 34 | `NpShapeSerializeTest` | shape 序列化 | Blocked | hkx 序列化未移植 |
| 35 | `NpSpatialQueryUnitTest` | 空间查询 | Partial（Phase 11） | raycast / shape cast / closest point(s) / AABB 查询与 `QueryFilter` 已实现；broad-phase layer、shape tag codec、query determinism 检查未移植 |
| 36 | `NpThreadSafeObjectPoolTest` | 线程安全对象池 | Blocked | object pool 未移植（BodyManager 是索引池，不是同一设施） |
| 37 | `NpThreadSafeQueueTest` | 线程安全队列 | Blocked | `hknpThreadSafeQueue` 未移植 |
| 38 | `NpUFMShapeTagCodecTest` | UFM shape tag codec | Blocked | shape tag codec 未移植 |
| 39 | `NpWorldInspectorTest` | world inspector | Blocked | inspector 未移植 |
| 40 | `NpWorldSnapshotTest` | world 快照/拷贝 | Partial | 已新增 `World::snapshot`/`hvk-trace`；完整 world copy 未移植 |
| 41 | `TimeStampHash` | 时间戳哈希（辅助） | Blocked | 原版 determinism util 未移植 |

**结论**：41 个中当前可落地 17 个 Ported + 5 个 Partial（2026-12-10：连通图 #9、偏转球投射 #15、压缩整数数组 #8、凸形状构建配置 #14、高度场 min-max 树与 HNP-1300 #18、网格 leaf shape 查询 #24、凸包简化上限 #12 转为 Ported；2026-12-09：约束映射 #2、内接球 #19 转为 Ported；此前缩放凸形状将 #3/#6 转为 Ported、速度上限将 #25 转为 Ported、Phase 11 将 #28/#31 转为 Ported、凸包算法族与质量属性树/重建精度为 #13/#21/#29 Partial），其余 19 个有明确前置系统。Phase 9 不假装"41 个全部通过"，而是把可测部分测透、把不可测部分记录为依赖阻塞。

## 3. Rust 测试矩阵（新增）

| ID | 场景 | 层 | 主要断言 | 文件 |
|---|---|---|---|---|
| S1 | 自由落体解析解 | L5 | `y(n) = y0 - g·dt²·n(n+1)/2`，速度 `-g·dt·n`，容差 1e-4 | `tests/simulation_scenarios.rs` |
| S2 | 球落静态盒并静止 | L5 | 最终 y∈[0.35,0.75]、`|vy|<0.2`、最后一步 manifold/contact>0 | 同上 |
| S3 | 三盒堆叠 | L5 | 三盒垂直顺序保持、无穿透地面、速度收敛 | 同上 |
| S4 | 摩擦滑动 | L5 | 水平速度衰减、位移小于无摩擦上界 | 同上 |
| S5 | 胶囊落地 | L5 | 胶囊在盒地面上稳定、不穿地 | 同上 |
| S6 | 圆柱落地 | L5 | 圆柱稳定、不穿地 | 同上 |
| S7 | 流形约定 | L3 | normal 单位化、`position+normal*distance=point_on_a`、负距离=穿透 | 同上 |
| S8 | 宽相确定性 | L3 | 输入乱序 → 输出 `(a,b)` 排序去重一致；空 AABB 忽略 | 同上 |
| S9 | 双 world 逐位一致 | L6 | 同场景 180 步，每个 body 的 pos/orientation/vel 的 `to_bits` 完全相同 | `tests/determinism.rs` |
| S10 | snapshot/trace 稳定 | L6 | 重复运行 trace 文本相同、头部 `# hvk-trace v1`、含 step/body 行 | 同上 |
| S11 | body 生命周期 | L2 | 复用槽后旧 BodyId 失效、新 id serial 不同 | `tests/original_unit_tests.rs` |
| S12 | 原版结构性映射 | L1/L2 | 6 个 Ported + 5 个 Partial 的最小断言 | `tests/original_unit_tests.rs` |
| S13 | ball-socket 摆锤 | L4/L5 | 世界 pivot 与锚点始终接近（<0.4）、约束随 body 销毁 | `constraints_and_queries.rs` |
| S14 | hinge 角度 limits | L4/L5 | 越过上限后角度被拉回窗口内；初始越界 −0.1 rad 以上 | 同上 |
| S15 | hinge 速度 motor | L4/L5 | 60 步后绕轴角速度追踪目标（±0.2）、关闭后不制动 | 同上 |
| S16 | fixed 刚性对 | L4/L5 | 双体下落间距保持（±0.3）、整体下落 | 同上 |
| S17 | ragdoll cone/twist | L4/L5 | cone 外的摆动回到 cone 内（<0.35 rad）、twist 越界回复 | 同上 + `phys-world` 单元 |
| S18 | prismatic 滑块 | L4/L5 | 仅沿轴移动（垂直漂移 <0.15）、越界停在 limit 附近 | 同上 |
| S19 | spring / point-to-plane | L4/L5 | 距离收敛到 rest length（±0.35）、pivot 保持在平面（±0.25） | 同上 |
| S20 | 约束碰撞屏蔽 + body↔constraint 映射 | L4 | `set_constraint_collisions_enabled(false)` → 接触为空；`constraints_of_body` 槽序 | 同上 |
| S21 | world raycast（复合体） | L3/L5 | mesh/height field/compound 命中距离与法线、过滤忽略 body、确定性 | `phys-world` 单元 |
| S22 | shape cast（复合体） | L3/L5 | mesh 地面分数 4.5、起始穿透 `start_penetrating`、忽略 caster | `phys-collide` 单元 + 集成 |
| S23 | 查询 filter / closest points / AABB | L3 | ignore body、motion-type 开关、重叠负距离、槽序 AABB 结果 | `phys-world` 单元 + 集成 |
| S24 | 关节场景逐位一致 | L6 | 含 ball-socket/hinge/prismatic 的 180 步双 world snapshot 逐位相等 | `constraints_and_queries.rs` |
| S25 | 持久池任务图逐位一致 | L6 | 显式 `ThreadPool` 与惰性池在窄相/岛求解场景和 `step` 的 `hvk-trace v1` 相等；30 步 trace 等于 `GOLDEN_TRACE_30`；池创建/扩容/清理行为确定 | `sleeping_and_parallel_solving.rs`、`determinism.rs` |
| S26 | 多执行器调度逐位一致 | L6 | FIFO / priority FIFO / work-stealing / priority work-stealing 四后端与显式执行器均与单线程 `hvk-trace v1` 相等；30 步 trace 等于 `GOLDEN_TRACE_30`；优先级仅改变同层提交顺序 | `sleeping_and_parallel_solving.rs`、`determinism.rs`、`base_thread` 单元 |
| S27 | 阶段级并行逐位一致 | L6 | 开启 `parallel_contact_rows` / `parallel_writeback` 后，36 球休眠场景的 180 步 trace、休眠体数与单线程一致；30 步 trace 等于 `GOLDEN_TRACE_30`；modifier/hook 回调仍按注册序执行 | `sleeping_and_parallel_solving.rs`、`determinism.rs` |
| S28 | 多点接触逐点 warm-start | L4/L6 | 4 点流形的回放冲量不重复注入（上界）、传送后陈旧缓存剪枝、run-vs-run 与 1/4 线程 `hvk-trace v1` 逐位一致 | `tests/multipoint_warm_starting.rs`、`src/phys_world/cache.rs` |
| S29 | 形状级面缓存 opt-in | L4/L6 | 共享形状在单步内只枚举一次；启用/关闭与 1/4 线程的 `hvk-trace v1` 逐位相等；形状替换后轨迹仍与关闭路径一致 | `tests/shape_face_cache.rs`、`src/phys_collide/face_cache.rs`、`src/phys_collide/face_clip.rs` |
| S30 | 圆形摩擦锥 opt-in（两切向） | L4/L6 | 切向冲量模长 ≤ `friction × normal`；斜向滑移与盒锥行为可区分；默认关闭时 `GOLDEN_TRACE_30` 与 S1–S29 不变；开启后 1/4 线程 `hvk-trace v1` 逐位相等 | `tests/material_library.rs`、`src/phys_solver/solver.rs`、`src/phys_world/tasks.rs` |
| S31 | 法向冲量裁剪 opt-in | L4/L6 | 每次迭代法向增量超限时按 `max × fraction` 施加；关闭或默认材质时 `GOLDEN_TRACE_30` 与 S1–S30 不变；开启后行为可区分且 1/4 线程 `hvk-trace v1` 逐位相等；block hook 可编辑行字段 | `tests/impulse_clipping.rs`、`src/phys_solver/solver.rs`、`src/phys_body/material.rs`、`src/phys_world/solver_data.rs` |
| S32 | 角摩擦乘子 opt-in | L4/L6 | 从流形锚点求确定性 `contactRadius`；摩擦圆同时约束两切向与法线角轴冲量，`[1/15,1]` 重要性分割后仅超限分支写回 fraction；关闭时 `GOLDEN_TRACE_30` 与 S1–S31 不变；开启后自旋衰减可区分且 1/4 线程 `hvk-trace v1` 逐位相等 | `tests/angular_friction.rs`、`src/phys_solver/solver.rs`、`src/phys_world/tasks.rs` |
| S33 | 速度级静/动摩擦切换 opt-in | L4/L6 | 上一步切向/角向相对速度按 `delta_time × fraction` 写回接触缓存，下一步从摩擦速度投影中扣减；低速滑移比关闭路径更小；关闭时 `GOLDEN_TRACE_30` 与 S1–S32 不变；开启后 1/4 线程 `hvk-trace v1` 逐位相等；warm-start 关闭时缓存清空 | `tests/material_library.rs`、`src/phys_solver/solver.rs`、`src/phys_world/cache.rs`、`src/phys_world/tasks.rs`、`src/phys_world/world/step.rs` |
| S34 | 运动速度上限 opt-in | L2/L6 | 建体时按模板同步线/角速度上限；超限速度按 `max × (1−2·eps)` 裁剪且重复赋值逐位幂等；NaN 写入被拒绝；模板更新仅在下一步传播、按 body 指派模板即时回放并校验 ID；求解回写仍受上限约束；关闭时 `GOLDEN_TRACE_30` 与 S1–S33 不变；开启后 1/4 线程 `hvk-trace v1` 逐位相等 | `tests/motion_speed_limit.rs`、`src/phys_body/motion_properties.rs`、`src/phys_body/motion.rs`、`src/phys_world/world/{body,mod,step}.rs` |
| S35 | 高度场 shape key / 区域 min-max / cell 三角形 | L1/L3 | 分辨率 2..19 的 key 总数 == `(i−1)² × 2` 且逐 key 有效；全部子矩形的区域 min/max 与几何扫描乘 `scale.y` 位相等；`QuadType` 两种折叠的固定索引表与叶子三角形顶点一致（0.01 容差）；默认折叠下查询结果逐位不变 | `tests/original_unit_tests.rs`、`src/phys_shape/height_field.rs`、`src/phys_collide/query.rs` |
| S36 | body↔约束映射一致性 | L2 | 每个 live body 的 `constraints_of_body` 与全量 `constraints` 扫描交集完全一致；4950 个 ball-socket 约束分批（每批 100、倒序）销毁后逐批校验；端点总数 == 2×约束数 | `tests/body_to_constraints_map.rs`、`src/phys_world/world/constraints.rs` |
| S37 | 凸体内接球 | L1 | 盒 (5,2.5,3.5) 内接球半径 ≈ 最小半长（1% 容差）；随机点云凸体（8/16/32/64 顶点 × 10）的计算半径在爬山微调半径的 2% 内；初值在体外返回失败；同输入重复调用逐位一致 | `tests/inner_sphere.rs`、`src/base_geometry/inner_sphere.rs`、`src/phys_shape/mod.rs::inner_sphere_planes` |
| S38 | 凸包内接球简化上限 | L1/L2 | 立方体半边长 0.01：关闭上限时凸半径 ≈ 0.01（0.1% 容差）；开启后 ≤ 0.0005；开启时的简化结果 == 用显式裁剪 tolerance 运行的结果；默认配置下既有简化与 world 轨迹逐位不变 | `tests/convex_hull_simplification.rs`、`src/base_geometry/convex_hull.rs`、`src/phys_shape/convex_hull.rs` |
| S39 | 网格 leaf shape 枚举与收集 | L1/L2 | 4 三角形两四边形网格：`mesh_shape_keys` 产出 4 个升序 portable key 且逐 key 解码回索引；每个 key 的 `leaf_triangle_vertices` 与 SDK helper 的 xyz 几何一致（1e-6）；scale (1,2,3) 烘焙进顶点与 collector 缩放逐分量相等；compound 嵌套 key 保留 child index 与 inner triangle 位；越界 key/index 返回失败 | `tests/original_unit_tests.rs::np_mesh_shape_leaf_shape_query`、`src/phys_shape/mesh.rs::leaf_triangle_vertices`、`src/phys_collide/query.rs::leaf_key` |
| S40 | 高度场 min-max 树与 HNP-1300 | L1 | 平坦 2×2 高度场（高度 `i+4·eps`，i=0..10）：`with_min_max_tree` 的 `invMultiplier == 0.0` 且有限；非平坦场 `invMultiplier > 0` 且有限；`u16` 量化往返误差 ≤ `4·multiplier`；两层树全局 min/max 聚合正确；非方形 6×4 层分辨率序列为 (3,2)/(2,1)/(1,1)；重复构造逐位相等；默认构造器无树、既有扫描 min/max 位相等 | `tests/original_unit_tests.rs::np_height_field_shape_test_heights`、`src/phys_shape/height_field_min_max_tree.rs`、`src/phys_shape/height_field.rs` |
| S41 | 凸形状构建配置与 radius 收缩 | L1/L2 | 半边长 (1,2,3)、radius 0.25：half-extents/8 顶点的 zero/shrink/expand × faces on/off 六组 AABB（nominal ±(1,2,3)、expanded ±(1.25,2.25,3.25)，eps 0.001）与 flags/volume 一致；`build_faces=false` 走无面回退；固定 seed extra-transform 的旋转+平移盒 AABB（eps 0.13）；变换后惯性张量逆旋回局部与 box 解析公式 3×3 全分量误差 < 0.01；原构造器几何与 `shrink_by_radius=false` 配置逐位相等；shrink 平面内缩 0.25 后 box 顶点 ±0.75、退化走原 hull、零距离/低维 no-op | `tests/original_unit_tests.rs::np_convex_shape_construction_test`、`src/phys_shape/convex_hull.rs`、`src/base_geometry/convex_hull.rs::shrink_hull` |
| S42 | 偏转球投射（#15） | L1 | 单平面 `z=-1` 从 `(0,0,8)` 到 `(0,0,-8)`：结果 `(0,0,0)`（容差 1e-3，含 0.0001 凸半径留隙）；双平面、双平面棱边、两平面间滑动至 `(-8,0,0)`、第三平面 `(-1,0,0,w=-7)` 停在 `(-6,0,0)`、角落平面 `(0,-1,0,w=-1)` 停在 `(-8,0,0)`；16 个确定性随机凸包（64 点 LCG，1/4 缩放）：质心内接球半半径投射到 `(1,1,1)` 后 `max(plane·out+w) + castRadius ∈ (-0.001, 0.001)`；同输入重复调用逐位一致 | `tests/deflected_sphere_cast.rs`、`src/base_geometry/deflected_cast.rs`、`src/base_geometry/convex_hull.rs::hull_face_planes` |
| S43 | 压缩整数数组（#8） | L1 | `getIntSizeFromValue`：`0/0xff→U8`、`0x100/0xffff→U16`、`0x10000/0xffffffff→U32`；三宽度各 20 元素：`storage` 字数 == 20/每字值数，`set` 后立即 `get` 相等，`set(0,N)` 后 `get(0)==N`，写入循环后整组回读相等；越界 `get` 触发 panic；同输入重复运行逐位一致 | `tests/compressed_int_array.rs`、`src/base_container/compressed_int_array.rs` |
| S44 | 连通图与连通掩码（#9） | L1 | 15 个原版子测试：空图/无掩码空图、50 节点无边（节点边集与边界边为空）、边按 `(nodeA,nodeB)` 排序、`findNodeEdges`（节点 7 为空）、无掩码 3 集合（最大集合在索引 0）、禁用 (1,3) 与节点 0 全部邻边后的分裂、禁用全部边 → 10 个单点集合、锚点 1/2/7 经外部锚点合并为单集合及 unanchor/禁边后的分裂、1000 节点正/反序逐个追加锚点、空锚点输入、`makeMask` 递归逐边禁用的集合/边往返、4000 节点/120000 边单集合；补充：越界节点返回 `Err` 且图不变、重复边/自环容忍且禁一条后仍连通 | `tests/connectivity_graph.rs`、`src/phys_collide/connectivity_graph.rs`、`src/base_container/bit_field.rs`、`src/base_container/union_find.rs` |

## 4. 基准场景（`cargo bench -p proton-engine --bench simulation`）

无 criterion（crates.io 不可达）；使用 `harness = false` + `std::time::Instant` 的自研 harness。参数：

- `--quick`：小规模冒烟（CI/本地验证）；
- 输出 `name<TAB>value<TAB>unit<TAB>detail`，便于脚本解析；
- 场景类指标用 `ms/iter` / `ms/step`，数学微基准用 `us/iter`（见 `docs/performance-baseline.md`）。

| 基准 | 规模（默认） | 指标 | 目的 |
|---|---|---|---|
| `math_vector4_add` / `math_vector4_mul` | 2,000,000 次 | us/iter | 分量算术 SIMD 微基准 |
| `math_vector4_dot3` / `math_vector4_normalize3` | 2,000,000 次 | us/iter | 归约与归一化顺序基线 |
| `math_quaternion_mul` / `math_matrix3_mul_vec` / `math_aabb_include_point` | 2,000,000 次 | us/iter | 四元数/矩阵/AABB 热点判定 |
| `broadphase_grid` | 512 个 AABB | ms/iter + pair 数 | 网格宽相扩展性 |
| `gjk_sphere_pair` / `gjk_box_pair` | 2000 次 | ms/iter | GJK 距离开销 |
| `narrowphase_box_pairs` | 2000 次 | ms/iter | GJK+EPA+流形整链 |
| `solver_contact_pair` | 2 body/1 contact | ms/iter | 求解器单接触成本 |
| `world_fall_n` / `world_fall_n_parallel` / `world_fall_n_persistent_pool` / `world_fall_n_priority_pool` / `world_fall_n_work_stealing` / `world_fall_n_priority_work_stealing` / `world_fall_n_parallel_contact_rows` / `world_fall_n_parallel_writeback` / `world_fall_n_parallel_stages` | 64 动态球，60 步 | ms/step + contacts | 单线程/FIFO/持久池/优先级/工作窃取/阶段级并行 step 管线对比 |
| `world_stack_10` | 10 个盒子，120 步 | ms/step + contacts | 堆叠稳定性/成本 |
| `world_face_cache_off` / `world_face_cache_on` | 8 个共享圆柱压地面，10/60 步 | ms/step | 形状级面缓存 opt-in 对照 |
| `world_friction_cone_off` / `world_friction_cone_on` | 8 个斜向滑块压地面，10/60 步 | ms/step + contacts | 圆形摩擦锥 opt-in 对照 |
| `world_impulse_clipping_off` / `world_impulse_clipping_on` | 8 个盒子压地面，10/60 步 | ms/step + contacts | 法向冲量裁剪 opt-in 对照 |
| `world_angular_friction_off` / `world_angular_friction_on` | 8 个旋转盒压地面，10/60 步 | ms/step | 角摩擦乘子 opt-in 对照 |
| `world_velocity_friction_switch_off` / `world_velocity_friction_switch_on` | 8 个低速滑块压地面，10/60 步 | ms/step + contacts | 速度级摩擦切换 opt-in 对照 |
| `world_motion_speed_limit_off` / `world_motion_speed_limit_on` | 8 个高速球，10/60 步 | ms/step + contacts | 运动速度上限 opt-in 对照 |
| `raycast_world` / `shape_cast_world` | 2000 次 | ms/iter | 世界查询 |
| `joint_chain_ragdoll` | 24 个链接，60 步 | ms/step | 关节求解/重建成本 |

基准只记录本机数值，不设置跨机器硬阈值；README 记录运行命令，Phase 9 验收以“harness 能稳定运行并输出指标”为准。

## 5. 黄金基准方案与当前阻塞

原版 `original/Physics/` 是**源码分发**：没有生成好的 `.sln`、没有可直接运行的 Physics 测试可执行文件/库；`configureHavok.exe` 只是配置工具，完整构建还依赖原版 MSBuild/编译器链。当前环境无法直接跑 C++ 场景，因此：

1. 已实现 `World::snapshot()`：按 body 槽位顺序输出去重后的位置/朝向/线速度/角速度；
2. 定义 `hvk-trace v1` 文本格式（浮点用 `to_bits()` 十六进制，避免文本格式化漂移）；
3. Rust 侧先做**同场景两次运行逐位一致**（S9）和 trace 稳定性（S10）；
4. C++ 黄金基准需要：生成/配置原版解决方案 → 构建 Physics + UnitTest → 跑固定场景导出 `hvk-trace v1` → 与 Rust 输出逐行比较。该步骤在 `../original` 当前状态下不可执行，列为外部阻塞项，不做“已逐位对齐”的虚假声明。
5. 2026-11-24 起，任何数学后端改动还须通过 `tests/glam_parity.rs`（`-0.0`、denormal、NaN/Inf、比较掩码、归约、AABB）和 `tests/determinism.rs::GOLDEN_TRACE_30`；性能验收见 `docs/performance-baseline.md`，只宣称与 Rust 标量路径逐位一致。

### `hvk-trace v1` 格式

```text
# hvk-trace v1
step <u64>
body <BodyId hex u64> p <f32 bits> <f32 bits> <f32 bits> q <f32 bits> <f32 bits> <f32 bits> <f32 bits> v <f32 bits> <f32 bits> <f32 bits> w <f32 bits> <f32 bits> <f32 bits>
```

- `BodyId` 用 `value()` 的 16 位十六进制；
- 每个向量/四元数按分量 `to_bits()` 输出 `%08x`；
- 行顺序 = body manager 槽位顺序（确定性）。

## 6. 验收标准

- `cargo test` 全绿，新增集成测试 ≥ 10 个；
- `cargo bench --bench simulation -- --quick` 正常退出并打印全部指标；
- `tests/glam_parity.rs` 与固定 `GOLDEN_TRACE_30` 全绿（数学后端改动必需）；
- 多线程调度改动还须通过 S25：显式/惰性池路径与单线程 `hvk-trace v1` 逐位相等，且池生命周期不改变结果；
- 执行器后端改动还须通过 S26：四种调度配置与显式执行器均与单线程 trace 逐位相等；
- 阶段级并行改动还须通过 S27：接触行与回写阶段开启后仍与单线程 trace、休眠状态和 golden trace 一致；
- `cargo fmt/clippy/doc/release` 全绿；
- README Phase 9 段如实记录 Ported/Partial/Blocked 数量与 C++ 基准阻塞项；
- 不新增外部依赖。
