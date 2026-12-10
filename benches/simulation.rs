//! Phase 9 benchmark harness (no `criterion`; crates.io is unreachable for this
//! workspace). Run:
//!
//! ```text
//! cargo bench -p proton-engine --bench simulation -- --quick
//! cargo bench -p proton-engine --bench simulation
//! ```

use std::env;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use proton::body::material::{Material, MaterialLibrary};
use proton::body::{BodyCinfo, MotionProperties};
use proton::collide::{
    BodyAabb, BroadPhase, BroadPhaseConfig, BroadPhaseScratch, ConnectivityGraph,
    ConnectivityGraphMask, DisjointInput, Edge, NodeId, closest_points, collide,
};
use proton::container::{CompressedIntArray, IntSize};
use proton::geometry::{
    HullSimplifyConfig, build_convex_hull, calculate_inner_sphere, deflected_sphere_cast,
    hull_face_planes,
};
use proton::math::Vec4Ext;
use proton::math::{Aabb, Mat3, Quat, Transform, Vec4};
use proton::np_types::{BodyId, MaterialId, MotionType};
use proton::shape::{BoxShape, ConvexHullShape, CylinderShape, Shape, SphereShape};
use proton::solver::{ContactConstraint, Solver, SolverBody};
use proton::thread::ThreadPool;
use proton::world::{ExecutorKind, SchedulerConfig, World, WorldCinfo};

use proton::math::Mat3Ext;
fn main() {
    let quick = env::args().any(|argument| argument == "--quick");

    let broadphase_count = if quick { 64 } else { 512 };
    let broadphase_iterations = if quick { 3 } else { 10 };
    let gjk_iterations = if quick { 200 } else { 2000 };
    let narrowphase_iterations = if quick { 200 } else { 2000 };
    let solver_iterations = if quick { 5 } else { 20 };
    let fall_bodies = if quick { 16 } else { 64 };
    let fall_steps = if quick { 10 } else { 60 };
    let stack_steps = if quick { 30 } else { 120 };
    let query_iterations = if quick { 200 } else { 2000 };
    let joint_bodies = if quick { 8 } else { 24 };
    let joint_steps = if quick { 10 } else { 60 };
    let math_iterations = if quick { 100_000 } else { 2_000_000 };

    println!("# hvk-bench v1 quick={quick}");
    println!("# name\tvalue\tunit\tdetail");

    benchmark_math_micro(math_iterations);
    benchmark_broadphase(broadphase_count, broadphase_iterations);
    benchmark_broadphase_scratch(broadphase_count, broadphase_iterations);
    benchmark_broadphase_envelope(broadphase_count, broadphase_iterations);
    let slide_iterations = if quick { 40 } else { 120 };
    benchmark_broadphase_envelope_slide(broadphase_count, slide_iterations);
    benchmark_gjk(gjk_iterations);
    benchmark_narrowphase(narrowphase_iterations);
    benchmark_face_clip_scratch(narrowphase_iterations);
    benchmark_world_face_cache(fall_steps);
    benchmark_friction_cone(fall_steps);
    benchmark_angular_friction(fall_steps);
    benchmark_velocity_friction_switch(fall_steps);
    benchmark_impulse_clipping(fall_steps);
    benchmark_motion_speed_limit(fall_steps);
    benchmark_solver(solver_iterations);
    benchmark_world_fall(fall_bodies, fall_steps, 1, "world_fall_n");
    benchmark_world_fall(fall_bodies, fall_steps, 4, "world_fall_n_parallel");
    benchmark_world_fall_persistent_pool(fall_bodies, fall_steps, 4);
    benchmark_world_fall_scheduler(
        fall_bodies,
        fall_steps,
        4,
        SchedulerConfig::new(ExecutorKind::Pool, true),
        "world_fall_n_priority_pool",
    );
    benchmark_world_fall_scheduler(
        fall_bodies,
        fall_steps,
        4,
        SchedulerConfig::new(ExecutorKind::WorkStealing, false),
        "world_fall_n_work_stealing",
    );
    benchmark_world_fall_scheduler(
        fall_bodies,
        fall_steps,
        4,
        SchedulerConfig::new(ExecutorKind::WorkStealing, true),
        "world_fall_n_priority_work_stealing",
    );
    benchmark_world_fall_scheduler(
        fall_bodies,
        fall_steps,
        4,
        SchedulerConfig::new(ExecutorKind::Pool, false).with_parallel_contact_rows(true),
        "world_fall_n_parallel_contact_rows",
    );
    benchmark_world_fall_scheduler(
        fall_bodies,
        fall_steps,
        4,
        SchedulerConfig::new(ExecutorKind::Pool, false).with_parallel_writeback(true),
        "world_fall_n_parallel_writeback",
    );
    benchmark_world_fall_scheduler(
        fall_bodies,
        fall_steps,
        4,
        SchedulerConfig::new(ExecutorKind::WorkStealing, false).with_stage_parallelism(true, true),
        "world_fall_n_parallel_stages",
    );
    benchmark_world_stack(stack_steps);
    benchmark_gsk_warm_start(stack_steps as u32);
    benchmark_solver_block_stream(stack_steps as u32);
    benchmark_convex_hull_simplification(narrowphase_iterations);
    benchmark_deflected_cast(query_iterations);
    benchmark_compressed_int_array(query_iterations);
    let graph_large_iterations = if quick { 2 } else { 5 };
    benchmark_connectivity_graph(query_iterations, graph_large_iterations);
    benchmark_raycast_world(query_iterations);
    benchmark_shape_cast_world(query_iterations);
    benchmark_joint_chain(joint_bodies, joint_steps);
}

fn benchmark_math_micro(iterations: u32) {
    let mut counter = 0u32;
    macro_rules! inputs {
        () => {{
            counter = counter.wrapping_add(1);
            let jitter = (counter & 0xff) as f32 * 1e-4;
            (
                black_box(Vec4::from_xyz(1.25 + jitter, -2.5, 0.75)),
                black_box(Vec4::from_xyz(3.5 - jitter, 0.125, -4.0)),
            )
        }};
    }

    let elapsed = measure(iterations, || {
        let (lhs, rhs) = inputs!();
        let result = lhs + rhs;
        black_box(result.x.to_bits() as usize)
    });
    report_us(
        "math_vector4_add",
        elapsed,
        iterations,
        format!("iterations={iterations}"),
    );

    let elapsed = measure(iterations, || {
        let (lhs, rhs) = inputs!();
        let result = lhs * rhs;
        black_box(result.z.to_bits() as usize)
    });
    report_us(
        "math_vector4_mul",
        elapsed,
        iterations,
        format!("iterations={iterations}"),
    );

    let elapsed = measure(iterations, || {
        let (lhs, rhs) = inputs!();
        black_box(lhs.dot3(rhs).to_bits() as usize)
    });
    report_us(
        "math_vector4_dot3",
        elapsed,
        iterations,
        format!("iterations={iterations}"),
    );

    let elapsed = measure(iterations, || {
        let (lhs, _) = inputs!();
        let result = lhs.normalized3();
        black_box(result.x.to_bits() as usize)
    });
    report_us(
        "math_vector4_normalize3",
        elapsed,
        iterations,
        format!("iterations={iterations}"),
    );

    let matrix = black_box(Mat3::from_cols_sdk(
        Vec4::from_xyz(1.0, 0.25, -0.5),
        Vec4::from_xyz(-0.25, 1.0, 0.125),
        Vec4::from_xyz(0.5, -0.125, 1.0),
    ));
    let elapsed = measure(iterations, || {
        let (lhs, _) = inputs!();
        let q0 = Quat::from_xyzw(lhs.x * 0.1, lhs.y * 0.1, lhs.z * 0.1, 0.9);
        let q1 = Quat::from_xyzw(-0.4, 0.5, 0.2, 0.8);
        let result = q0 * black_box(q1);
        black_box(result.w.to_bits() as usize)
    });
    report_us(
        "math_quaternion_mul",
        elapsed,
        iterations,
        format!("iterations={iterations}"),
    );

    let elapsed = measure(iterations, || {
        let (lhs, _) = inputs!();
        let result = matrix.mul_vec4_sdk(lhs);
        black_box(result.y.to_bits() as usize)
    });
    report_us(
        "math_matrix3_mul_vec",
        elapsed,
        iterations,
        format!("iterations={iterations}"),
    );

    let elapsed = measure(iterations, || {
        let (lhs, rhs) = inputs!();
        let mut aabb = Aabb::new(Vec4::splat(-1.0), Vec4::splat(1.0));
        aabb.include_point(lhs);
        black_box(aabb.contains_point(rhs) as usize)
    });
    report_us(
        "math_aabb_include_point",
        elapsed,
        iterations,
        format!("iterations={iterations}"),
    );
}

fn benchmark_broadphase(count: usize, iterations: u32) {
    let bodies: Vec<BodyAabb> = (0..count)
        .map(|index| {
            let x = (index % 32) as f32 * 0.9;
            let z = (index / 32) as f32 * 0.9;
            BodyAabb::new(
                BodyId::new(index as u64 + 1),
                Aabb::new(
                    Vec4::from_xyz(x - 0.5, -0.5, z - 0.5),
                    Vec4::from_xyz(x + 0.5, 0.5, z + 0.5),
                ),
            )
        })
        .collect();
    let broadphase = BroadPhase::new(BroadPhaseConfig::default());
    let mut pairs = 0;
    let elapsed = measure(iterations, || {
        let result = broadphase.find_pairs(black_box(&bodies));
        pairs = result.len();
        pairs
    });
    report(
        "broadphase_grid",
        elapsed,
        iterations,
        "ms/iter",
        format!("bodies={count} pairs={pairs}"),
    );
}

fn benchmark_broadphase_scratch(count: usize, iterations: u32) {
    let base: Vec<BodyAabb> = (0..count)
        .map(|index| {
            let x = (index % 32) as f32 * 0.9;
            let z = (index / 32) as f32 * 0.9;
            BodyAabb::new(
                BodyId::new(index as u64 + 1),
                Aabb::new(
                    Vec4::from_xyz(x - 0.5, -0.5, z - 0.5),
                    Vec4::from_xyz(x + 0.5, 0.5, z + 0.5),
                ),
            )
        })
        .collect();
    let broadphase = BroadPhase::new(BroadPhaseConfig::default());
    let mut scratch = BroadPhaseScratch::default();
    let mut pairs = 0;

    let elapsed = measure(iterations, || {
        let result = broadphase.find_pairs_scratch(black_box(&base), &mut scratch);
        pairs = result.len();
        pairs
    });
    report(
        "broadphase_grid_scratch_static",
        elapsed,
        iterations,
        "ms/iter",
        format!("bodies={count} pairs={pairs} bp={:?}", scratch.stats()),
    );

    let mut mutable = base.clone();
    let mut step = 0u32;
    let elapsed = measure(iterations, || {
        step += 1;
        let offset = (step % 16) as f32 * 0.9;
        mutable[0] = BodyAabb::new(
            BodyId::new(1),
            Aabb::new(
                Vec4::from_xyz(offset - 0.5, -0.5, -0.5),
                Vec4::from_xyz(offset + 0.5, 0.5, 0.5),
            ),
        );
        let result = broadphase.find_pairs_scratch(black_box(&mutable), &mut scratch);
        pairs = result.len();
        pairs
    });
    report(
        "broadphase_grid_scratch_partial",
        elapsed,
        iterations,
        "ms/iter",
        format!("bodies={count} pairs={pairs} bp={:?}", scratch.stats()),
    );
}

/// All bodies drift a little every iteration: without the envelope this is
/// the full path; with it, every iteration re-filters the cached candidates.
fn benchmark_broadphase_envelope(count: usize, iterations: u32) {
    let base: Vec<BodyAabb> = (0..count)
        .map(|index| {
            let x = (index % 32) as f32 * 0.9;
            let z = (index / 32) as f32 * 0.9;
            BodyAabb::new(
                BodyId::new(index as u64 + 1),
                Aabb::new(
                    Vec4::from_xyz(x - 0.5, -0.5, z - 0.5),
                    Vec4::from_xyz(x + 0.5, 0.5, z + 0.5),
                ),
            )
        })
        .collect();
    let broadphase = BroadPhase::new(BroadPhaseConfig::default().with_envelope_margin_cells(1.0));
    let mut scratch = BroadPhaseScratch::default();
    let mut bodies = base.clone();
    broadphase.find_pairs_scratch(black_box(&bodies), &mut scratch);
    let mut pairs = 0;
    let mut step = 0u32;

    let elapsed = measure(iterations, || {
        step += 1;
        let drift = (step % 8) as f32 * 0.02;
        for (index, body) in bodies.iter_mut().enumerate() {
            let x = (index % 32) as f32 * 0.9 + drift;
            let z = (index / 32) as f32 * 0.9;
            *body = BodyAabb::new(
                BodyId::new(index as u64 + 1),
                Aabb::new(
                    Vec4::from_xyz(x - 0.5, -0.5, z - 0.5),
                    Vec4::from_xyz(x + 0.5, 0.5, z + 0.5),
                ),
            );
        }
        let result = broadphase.find_pairs_scratch(black_box(&bodies), &mut scratch);
        pairs = result.len();
        pairs
    });
    report(
        "broadphase_grid_envelope",
        elapsed,
        iterations,
        "ms/iter",
        format!("bodies={count} pairs={pairs} bp={:?}", scratch.stats()),
    );
}

/// All bodies drift far past their envelopes over a long unidirectional run:
/// each escape is either a full rebuild (pre-slide behavior) or an envelope
/// slide that re-centers the widened box and adds the newly covered cells.
fn benchmark_broadphase_envelope_slide(count: usize, iterations: u32) {
    let base: Vec<BodyAabb> = (0..count)
        .map(|index| {
            let x = (index % 32) as f32 * 0.9;
            let z = (index / 32) as f32 * 0.9;
            BodyAabb::new(
                BodyId::new(index as u64 + 1),
                Aabb::new(
                    Vec4::from_xyz(x - 0.5, -0.5, z - 0.5),
                    Vec4::from_xyz(x + 0.5, 0.5, z + 0.5),
                ),
            )
        })
        .collect();
    let broadphase = BroadPhase::new(BroadPhaseConfig::default().with_envelope_margin_cells(8.0));
    let mut scratch = BroadPhaseScratch::default();
    let mut bodies = base.clone();
    broadphase.find_pairs_scratch(black_box(&bodies), &mut scratch);
    let mut pairs = 0;
    let mut step = 0u32;

    let elapsed = measure(iterations, || {
        step += 1;
        let drift = step as f32 * 0.5;
        for (index, body) in bodies.iter_mut().enumerate() {
            let x = (index % 32) as f32 * 0.9 + drift;
            let z = (index / 32) as f32 * 0.9;
            *body = BodyAabb::new(
                BodyId::new(index as u64 + 1),
                Aabb::new(
                    Vec4::from_xyz(x - 0.5, -0.5, z - 0.5),
                    Vec4::from_xyz(x + 0.5, 0.5, z + 0.5),
                ),
            );
        }
        let result = broadphase.find_pairs_scratch(black_box(&bodies), &mut scratch);
        pairs = result.len();
        pairs
    });
    report(
        "broadphase_grid_envelope_slide",
        elapsed,
        iterations,
        "ms/iter",
        format!("bodies={count} pairs={pairs} bp={:?}", scratch.stats()),
    );
}

fn benchmark_gjk(iterations: u32) {
    let shape = Arc::new(SphereShape::new(Vec4::ZERO, 1.0)) as Arc<dyn Shape>;
    let left = Transform::IDENTITY;
    let right = Transform::from_quat(Quat::IDENTITY, Vec4::from_xyz(5.0, 0.0, 0.0));
    let elapsed = measure(iterations, || {
        let result = closest_points(shape.as_ref(), &left, shape.as_ref(), &right).unwrap();
        black_box(result.distance);
        1
    });
    report(
        "gjk_sphere_pair",
        elapsed,
        iterations,
        "ms/iter",
        String::from("separated"),
    );

    let box_shape = Arc::new(BoxShape::with_convex_radius(Vec4::splat(1.0), 0.0)) as Arc<dyn Shape>;
    let elapsed = measure(iterations, || {
        let result = closest_points(box_shape.as_ref(), &left, box_shape.as_ref(), &right).unwrap();
        black_box(result.distance);
        1
    });
    report(
        "gjk_box_pair",
        elapsed,
        iterations,
        "ms/iter",
        String::from("separated"),
    );
}

fn benchmark_narrowphase(iterations: u32) {
    let shape = Arc::new(BoxShape::with_convex_radius(Vec4::splat(1.0), 0.0)) as Arc<dyn Shape>;
    let left = Transform::IDENTITY;
    let right = Transform::from_quat(Quat::IDENTITY, Vec4::from_xyz(1.5, 0.0, 0.0));
    let elapsed = measure(iterations, || {
        let manifold = collide(shape.as_ref(), &left, shape.as_ref(), &right).unwrap();
        black_box(manifold.points[0].distance);
        manifold.num_points()
    });
    report(
        "narrowphase_box_pairs",
        elapsed,
        iterations,
        "ms/iter",
        String::from("overlapping"),
    );
}

fn benchmark_gsk_warm_start(steps: u32) {
    let build = |warm: bool| {
        let mut world = World::new(WorldCinfo::new().with_gsk_warm_start(warm));
        world.create_body(
            &BodyCinfo::new(Arc::new(BoxShape::with_convex_radius(
                Vec4::from_xyz(10.0, 0.5, 10.0),
                0.0,
            )) as Arc<dyn Shape>)
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
        );
        world.create_body(
            &BodyCinfo::new(
                Arc::new(BoxShape::with_convex_radius(Vec4::splat(0.5), 0.0)) as Arc<dyn Shape>,
            )
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(0.0, 0.6, 0.0)),
        );
        world
    };

    let mut cold = build(false);
    let elapsed = measure(steps, || {
        cold.step(1.0 / 60.0);
        black_box(cold.last_contact_count())
    });
    report(
        "world_gsk_cold",
        elapsed,
        steps,
        "ms/step",
        String::from("ground-box"),
    );

    let mut warm = build(true);
    let elapsed = measure(steps, || {
        warm.step(1.0 / 60.0);
        black_box(warm.last_gsk_cache_hit_count())
    });
    report(
        "world_gsk_warm",
        elapsed,
        steps,
        "ms/step",
        String::from("ground-box"),
    );
}

fn benchmark_solver_block_stream(steps: u32) {
    let build = |enabled: bool| {
        let mut world = World::new(WorldCinfo::new().with_solver_block_stream(enabled));
        world.create_body(
            &BodyCinfo::new(Arc::new(BoxShape::with_convex_radius(
                Vec4::from_xyz(10.0, 0.5, 10.0),
                0.0,
            )) as Arc<dyn Shape>)
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
        );
        world.create_body(
            &BodyCinfo::new(
                Arc::new(BoxShape::with_convex_radius(Vec4::splat(0.5), 0.0)) as Arc<dyn Shape>,
            )
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(0.0, 0.6, 0.0)),
        );
        world
    };

    let mut off = build(false);
    let elapsed = measure(steps, || {
        off.step(1.0 / 60.0);
        black_box(off.last_solver_block_row_count())
    });
    report(
        "world_solver_block_stream_off",
        elapsed,
        steps,
        "ms/step",
        String::from("ground-box"),
    );

    let mut on = build(true);
    let elapsed = measure(steps, || {
        on.step(1.0 / 60.0);
        black_box(on.last_solver_block_row_count())
    });
    report(
        "world_solver_block_stream_on",
        elapsed,
        steps,
        "ms/step",
        String::from("ground-box"),
    );
}

fn benchmark_convex_hull_simplification(iterations: u32) {
    let mut points = Vec::new();
    for index in 0..8 {
        let angle = index as f32 * core::f32::consts::TAU / 8.0;
        let x = angle.cos();
        let y = angle.sin();
        points.push(Vec4::from_xyz(x, y, -1.0));
        points.push(Vec4::from_xyz(x, y, 1.0));
    }
    let config = HullSimplifyConfig {
        tolerance: 0.1,
        max_vertices: Some(8),
        ..HullSimplifyConfig::default()
    };

    let elapsed = measure(iterations, || {
        let shape = ConvexHullShape::try_from_points_simplified(points.clone(), 0.0, config)
            .expect("octagonal prism simplification");
        black_box(shape.vertices().len())
    });
    report(
        "convex_hull_simplify_octagonal_prism",
        elapsed,
        iterations,
        "ms/iter",
        String::from("16-to-8"),
    );
}

fn benchmark_deflected_cast(iterations: u32) {
    // Base-geometry-only scenario: 64 deterministic random points build a hull
    // once, its merged polygon planes and inner sphere are precomputed, then the
    // measured loop is the 20-iteration deflected sphere cast alone.
    let mut points = Vec::new();
    let mut state = 0x1234_5678u32;
    let mut random = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    };
    for _ in 0..64 {
        points.push(Vec4::from_xyz(
            random() * 0.25,
            random() * 0.25,
            random() * 0.25,
        ));
    }
    let hull = build_convex_hull(&points).expect("64 random points build a hull");
    let planes = hull_face_planes(&hull, 1.0e-4, 0.999).expect("merged hull planes");
    let mut center = Vec4::ZERO;
    center.w = 1.0;
    for vertex in hull.vertices() {
        center.x += vertex.x;
        center.y += vertex.y;
        center.z += vertex.z;
    }
    let count = hull.vertices().len() as f32;
    center.x /= count;
    center.y /= count;
    center.z /= count;
    let (center, radius) = calculate_inner_sphere(&planes, center).expect("inner sphere");
    let cast_radius = 0.5 * radius;
    let target = Vec4::new(1.0, 1.0, 1.0, 0.0);

    let elapsed = measure(iterations, || {
        black_box(deflected_sphere_cast(
            &planes,
            center,
            cast_radius,
            target,
            20,
        ));
        0
    });
    report_us(
        "deflected_sphere_cast_hull_planes",
        elapsed,
        iterations,
        format!("planes={}", planes.len()),
    );
}

fn benchmark_compressed_int_array(iterations: u32) {
    // `setBitsAndSize` runs once; each measured iteration does 512 packed
    // writes followed by 512 packed reads, for each of the three widths.
    for int_size in [IntSize::U8, IntSize::U16, IntSize::U32] {
        let mut ints = CompressedIntArray::new();
        ints.set_bits_and_size(int_size, 512);
        // Stay inside the packed width: `set` debug-asserts the value fits.
        let mask = if int_size.bits() >= 32 {
            u32::MAX
        } else {
            (1u32 << int_size.bits()) - 1
        };
        let elapsed = measure(iterations, || {
            for index in 0..512usize {
                ints.set(index, (index as u32).wrapping_mul(0x9e37_79b9) & mask);
            }
            let mut checksum = 0u32;
            for index in 0..512usize {
                checksum = checksum.wrapping_add(ints.get(index));
            }
            black_box(checksum as usize)
        });
        report_us(
            &format!("compressed_int_array_{int_size:?}"),
            elapsed,
            iterations,
            String::from("512 set + 512 get"),
        );
    }
}

fn benchmark_connectivity_graph(small_iterations: u32, large_iterations: u32) {
    // Small graph: the 10-node / 10-edge fixture from the unit test.
    let edges = [
        Edge::new(NodeId::new(1), NodeId::new(3)),
        Edge::new(NodeId::new(9), NodeId::new(5)),
        Edge::new(NodeId::new(5), NodeId::new(0)),
        Edge::new(NodeId::new(9), NodeId::new(6)),
        Edge::new(NodeId::new(5), NodeId::new(6)),
        Edge::new(NodeId::new(0), NodeId::new(6)),
        Edge::new(NodeId::new(4), NodeId::new(0)),
        Edge::new(NodeId::new(4), NodeId::new(8)),
        Edge::new(NodeId::new(8), NodeId::new(0)),
        Edge::new(NodeId::new(8), NodeId::new(2)),
    ];
    let mut graph = ConnectivityGraph::new();
    graph
        .initialize(10, &edges)
        .expect("small connectivity graph");
    let mask = ConnectivityGraphMask::new(&graph);
    let input = DisjointInput::with_mask(&mask);
    let elapsed = measure(small_iterations, || {
        black_box(graph.find_disjoint_sets(&input).sets.len())
    });
    report_us(
        "connectivity_graph_find_disjoint_small",
        elapsed,
        small_iterations,
        format!("nodes={} edges={}", graph.node_count(), graph.edge_count()),
    );

    // Very large graph: 4000 nodes / 120000 edges, mirrored from the C++ test.
    const N: u32 = 4000;
    const E: u32 = 120_000;
    const EDGES_PER_NODE: u32 = E / N;
    let large_edges: Vec<Edge> = (0..E)
        .map(|i| {
            Edge::new(
                NodeId::new((i / EDGES_PER_NODE) as u16),
                NodeId::new((i % N) as u16),
            )
        })
        .collect();
    let mut large = ConnectivityGraph::new();
    let elapsed = measure(large_iterations, || {
        large
            .initialize(N as usize, &large_edges)
            .expect("very large connectivity graph");
        0
    });
    report_us(
        "connectivity_graph_build_very_large",
        elapsed,
        large_iterations,
        format!("nodes={N} edges={E}"),
    );

    let large_mask = ConnectivityGraphMask::new(&large);
    let large_input = DisjointInput::with_mask(&large_mask);
    let elapsed = measure(large_iterations, || {
        black_box(large.find_disjoint_sets(&large_input).sets.len())
    });
    report_us(
        "connectivity_graph_find_disjoint_very_large",
        elapsed,
        large_iterations,
        format!("nodes={N} edges={E}"),
    );
}

fn benchmark_face_clip_scratch(iterations: u32) {
    // Face-heavy variant of `narrowphase_box_pairs`: a tessellated cylinder
    // resting on a box ground exercises 18 nominal faces per query instead of
    // the box pair's six.
    let ground = Arc::new(BoxShape::with_convex_radius(
        Vec4::from_xyz(10.0, 0.5, 10.0),
        0.0,
    )) as Arc<dyn Shape>;
    let cylinder = Arc::new(CylinderShape::with_params(
        Vec4::from_xyz(0.0, 0.45, -0.5),
        Vec4::from_xyz(0.0, 0.45, 0.5),
        0.5,
        16,
        0.0,
    )) as Arc<dyn Shape>;
    let ground_transform = Transform::from_quat(Quat::IDENTITY, Vec4::from_xyz(0.0, -0.5, 0.0));
    let elapsed = measure(iterations, || {
        let manifold = collide(
            ground.as_ref(),
            &ground_transform,
            cylinder.as_ref(),
            &Transform::IDENTITY,
        )
        .unwrap();
        black_box(manifold.points[0].distance);
        manifold.num_points()
    });
    report(
        "narrowphase_face_clip_scratch",
        elapsed,
        iterations,
        "ms/iter",
        String::from("cylinder-box"),
    );
}

fn benchmark_world_face_cache(steps: usize) {
    let steps = steps as u32;
    // Face-heavy world step: eight tessellated cylinders share one shape and
    // rest on a single box ground, so the opt-in cache enumerates each shape's
    // faces once per step instead of once per candidate pair.
    let build_world = |cached: bool| {
        let mut world = World::new(WorldCinfo::new().with_shape_face_cache(cached));
        world.create_body(
            &BodyCinfo::new(Arc::new(BoxShape::with_convex_radius(
                Vec4::from_xyz(10.0, 0.5, 10.0),
                0.0,
            )) as Arc<dyn Shape>)
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
        );
        let cylinder = Arc::new(CylinderShape::with_params(
            Vec4::from_xyz(0.0, 0.45, -0.5),
            Vec4::from_xyz(0.0, 0.45, 0.5),
            0.5,
            16,
            0.0,
        )) as Arc<dyn Shape>;
        for index in 0..8 {
            world.create_body(
                &BodyCinfo::new(Arc::clone(&cylinder))
                    .with_motion_type(MotionType::Dynamic)
                    .with_mass(1.0)
                    .with_position(Vec4::from_xyz(-4.2 + index as f32 * 1.2, 0.15, 0.0)),
            );
        }
        world
    };

    let mut plain = build_world(false);
    let plain_elapsed = measure(steps, || {
        plain.step(1.0 / 60.0);
        plain.last_manifold_count()
    });
    report(
        "world_face_cache_off",
        plain_elapsed,
        steps,
        "ms/step",
        String::from("8 cylinders on ground"),
    );

    let mut cached = build_world(true);
    let cached_elapsed = measure(steps, || {
        cached.step(1.0 / 60.0);
        cached.last_shape_face_cache_entry_count()
    });
    report(
        "world_face_cache_on",
        cached_elapsed,
        steps,
        "ms/step",
        String::from("8 cylinders on ground"),
    );
}

fn benchmark_friction_cone(steps: usize) {
    let steps = steps as u32;
    // Eight diagonal sliders on one ground plate: tangential impulses demand
    // both tangents, so the opt-in circle changes clipping from per-axis to a
    // combined-norm projection.
    let build_world = |circular_cone: bool| {
        let mut world = World::new(WorldCinfo::new().with_circular_friction_cone(circular_cone));
        world.create_body(
            &BodyCinfo::new(Arc::new(BoxShape::with_convex_radius(
                Vec4::from_xyz(10.0, 0.5, 10.0),
                0.0,
            )) as Arc<dyn Shape>)
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
        );
        for index in 0..8 {
            world.create_body(
                &BodyCinfo::new(Arc::new(BoxShape::with_convex_radius(
                    Vec4::from_xyz(0.25, 0.25, 0.25),
                    0.0,
                )) as Arc<dyn Shape>)
                .with_motion_type(MotionType::Dynamic)
                .with_mass(1.0)
                .with_position(Vec4::from_xyz(-4.2 + index as f32 * 1.2, 0.26, 0.0))
                .with_linear_velocity(Vec4::from_xyz(1.0, 0.0, 1.0)),
            );
        }
        world
    };

    let mut box_world = build_world(false);
    let box_elapsed = measure(steps, || {
        box_world.step(1.0 / 60.0);
        box_world.last_contact_count()
    });
    report(
        "world_friction_cone_off",
        box_elapsed,
        steps,
        "ms/step",
        String::from("8 diagonal sliders on ground"),
    );

    let mut cone_world = build_world(true);
    let cone_elapsed = measure(steps, || {
        cone_world.step(1.0 / 60.0);
        cone_world.last_contact_count()
    });
    report(
        "world_friction_cone_on",
        cone_elapsed,
        steps,
        "ms/step",
        String::from("8 diagonal sliders on ground"),
    );
}

fn benchmark_angular_friction(steps: usize) {
    let steps = steps as u32;
    // Eight spinning boxes on one ground plate: each manifold has a nonzero
    // contactRadius and the angular branch shares the friction circle with
    // the two tangential impulses.
    let build_world = |angular_friction: bool| {
        let mut world = World::new(WorldCinfo::new().with_angular_friction(angular_friction));
        world.create_body(
            &BodyCinfo::new(Arc::new(BoxShape::with_convex_radius(
                Vec4::from_xyz(10.0, 0.5, 10.0),
                0.0,
            )) as Arc<dyn Shape>)
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
        );
        for index in 0..8 {
            world.create_body(
                &BodyCinfo::new(Arc::new(BoxShape::with_convex_radius(
                    Vec4::from_xyz(0.25, 0.25, 0.25),
                    0.0,
                )) as Arc<dyn Shape>)
                .with_motion_type(MotionType::Dynamic)
                .with_position(Vec4::from_xyz(-4.2 + index as f32 * 1.2, 0.25, 0.0))
                .with_angular_velocity(Vec4::from_xyz(0.0, 8.0, 0.0)),
            );
        }
        world
    };

    let mut off = build_world(false);
    let off_elapsed = measure(steps, || {
        off.step(1.0 / 60.0);
        black_box(off.last_contact_count())
    });
    report(
        "world_angular_friction_off",
        off_elapsed,
        steps,
        "ms/step",
        String::from("8 spinning boxes on ground"),
    );

    let mut on = build_world(true);
    let on_elapsed = measure(steps, || {
        on.step(1.0 / 60.0);
        black_box(on.last_contact_count())
    });
    report(
        "world_angular_friction_on",
        on_elapsed,
        steps,
        "ms/step",
        String::from("8 spinning boxes on ground"),
    );
}

fn benchmark_velocity_friction_switch(steps: usize) {
    let steps = steps as u32;
    const SLIDER_MATERIAL: MaterialId = MaterialId::new(43);

    let build_world = |enabled: bool| {
        let mut world = World::new(WorldCinfo::new().with_velocity_friction_switch(enabled));
        let mut library = MaterialLibrary::new();
        let low_dynamic = Material::DEFAULT
            .with_dynamic_friction(0.05)
            .with_static_friction(0.05);
        library.set(MaterialId::PRESET_DEFAULT, low_dynamic);
        library.set(SLIDER_MATERIAL, low_dynamic.with_static_friction(0.2));
        world.set_material_library(library);
        world.create_body(
            &BodyCinfo::new(Arc::new(BoxShape::with_convex_radius(
                Vec4::from_xyz(10.0, 0.5, 10.0),
                0.0,
            )) as Arc<dyn Shape>)
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
        );
        for index in 0..8 {
            world.create_body(
                &BodyCinfo::new(Arc::new(BoxShape::with_convex_radius(
                    Vec4::from_xyz(0.25, 0.25, 0.25),
                    0.0,
                )) as Arc<dyn Shape>)
                .with_motion_type(MotionType::Dynamic)
                .with_mass(1.0)
                .with_position(Vec4::from_xyz(-4.2 + index as f32 * 1.2, 0.25, 0.0))
                .with_linear_velocity(Vec4::from_xyz(0.05, 0.0, 0.0))
                .with_material(SLIDER_MATERIAL),
            );
        }
        world
    };

    let mut off = build_world(false);
    let off_elapsed = measure(steps, || {
        off.step(1.0 / 60.0);
        black_box(off.last_contact_count())
    });
    report(
        "world_velocity_friction_switch_off",
        off_elapsed,
        steps,
        "ms/step",
        String::from("8 slow sliders on ground"),
    );

    let mut on = build_world(true);
    let on_elapsed = measure(steps, || {
        on.step(1.0 / 60.0);
        black_box(on.last_contact_count())
    });
    report(
        "world_velocity_friction_switch_on",
        on_elapsed,
        steps,
        "ms/step",
        String::from("8 slow sliders on ground"),
    );
}

fn benchmark_impulse_clipping(steps: usize) {
    let steps = steps as u32;
    const CLIPPED_MATERIAL: MaterialId = MaterialId::new(41);

    let build_world = |clipping: bool| {
        let mut world = World::new(WorldCinfo::new().with_impulse_clipping(clipping));
        let mut library = MaterialLibrary::new();
        library.set(
            CLIPPED_MATERIAL,
            Material::DEFAULT
                .with_max_contact_impulse(0.001)
                .with_fraction_of_clipped_impulse_to_apply(1.0),
        );
        world.set_material_library(library);
        world.create_body(
            &BodyCinfo::new(Arc::new(BoxShape::with_convex_radius(
                Vec4::from_xyz(10.0, 0.5, 10.0),
                0.0,
            )) as Arc<dyn Shape>)
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
        );
        for index in 0..8 {
            world.create_body(
                &BodyCinfo::new(Arc::new(BoxShape::with_convex_radius(
                    Vec4::from_xyz(0.25, 0.25, 0.25),
                    0.0,
                )) as Arc<dyn Shape>)
                .with_motion_type(MotionType::Dynamic)
                .with_mass(1.0)
                .with_position(Vec4::from_xyz(-4.2 + index as f32 * 1.2, 0.26, 0.0))
                .with_material(CLIPPED_MATERIAL),
            );
        }
        world
    };

    let mut off = build_world(false);
    let off_elapsed = measure(steps, || {
        off.step(1.0 / 60.0);
        black_box(off.last_contact_count())
    });
    report(
        "world_impulse_clipping_off",
        off_elapsed,
        steps,
        "ms/step",
        String::from("8 boxes on ground"),
    );

    let mut on = build_world(true);
    let on_elapsed = measure(steps, || {
        on.step(1.0 / 60.0);
        black_box(on.last_contact_count())
    });
    report(
        "world_impulse_clipping_on",
        on_elapsed,
        steps,
        "ms/step",
        String::from("8 boxes on ground"),
    );
}

fn benchmark_motion_speed_limit(steps: usize) {
    let steps = steps as u32;

    let build_world = |enabled: bool| {
        let mut world = World::new(WorldCinfo::new().with_motion_speed_limit(enabled));
        let id = world
            .add_motion_properties(MotionProperties::new(6.0, 4.0).unwrap())
            .unwrap();
        for index in 0..8 {
            let mut cinfo = BodyCinfo::new(Arc::new(SphereShape::new(
                Vec4::from_xyz(0.0, 4.0 + index as f32 * 0.5, 0.0),
                0.25,
            )) as Arc<dyn Shape>)
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_linear_velocity(Vec4::from_xyz(0.0, -12.0, 0.0))
            .with_angular_velocity(Vec4::from_xyz(0.0, 12.0, 0.0));
            cinfo.motion_properties_id = id;
            world.create_body(&cinfo);
        }
        world
    };

    let mut off = build_world(false);
    let off_elapsed = measure(steps, || {
        off.step(1.0 / 60.0);
        black_box(off.last_contact_count())
    });
    report(
        "world_motion_speed_limit_off",
        off_elapsed,
        steps,
        "ms/step",
        String::from("8 fast spheres with speed-limit template"),
    );

    let mut on = build_world(true);
    let on_elapsed = measure(steps, || {
        on.step(1.0 / 60.0);
        black_box(on.last_contact_count())
    });
    report(
        "world_motion_speed_limit_on",
        on_elapsed,
        steps,
        "ms/step",
        String::from("8 fast spheres with speed-limit template"),
    );
}

fn benchmark_solver(iterations: u32) {
    let bodies = vec![
        SolverBody::new(
            1.0,
            Vec4::ZERO,
            Vec4::from_xyz(0.0, 1.0, 0.0),
            Vec4::from_xyz(0.0, -1.0, 0.0),
            Vec4::ZERO,
        ),
        SolverBody::static_body(Vec4::ZERO),
    ];
    let contacts = vec![ContactConstraint::new(
        0,
        1,
        Vec4::Y,
        Vec4::from_xyz(0.0, 0.5, 0.0),
        0.1,
        0.5,
    )];
    let solver = Solver::default();
    let elapsed = measure(iterations, || {
        let mut working = bodies.clone();
        let stats = solver.solve(&mut working, &contacts, 1.0 / 60.0);
        black_box(working[0].linear_velocity.y);
        stats.contacts
    });
    report(
        "solver_contact_pair",
        elapsed,
        iterations,
        "ms/iter",
        String::from("2 bodies, 1 contact, 4 iterations"),
    );
}

fn build_fall_world(body_count: usize) -> World {
    let mut world = World::new(WorldCinfo::new());
    let ground_shape = Arc::new(BoxShape::with_convex_radius(
        Vec4::from_xyz(6.0, 0.5, 6.0),
        0.0,
    )) as Arc<dyn Shape>;
    world.create_body(&BodyCinfo::new(ground_shape).with_position(Vec4::from_xyz(0.0, -0.5, 0.0)));
    let sphere = Arc::new(SphereShape::new(Vec4::ZERO, 0.5)) as Arc<dyn Shape>;
    for index in 0..body_count {
        let x = (index % 16) as f32 * 0.7 - 5.0;
        let z = (index / 16) as f32 * 0.7 - 2.0;
        world.create_body(
            &BodyCinfo::new(Arc::clone(&sphere))
                .with_motion_type(MotionType::Dynamic)
                .with_mass(1.0)
                .with_position(Vec4::from_xyz(x, 5.0, z)),
        );
    }
    world
}

fn benchmark_world_fall(body_count: usize, steps: usize, threads: usize, name: &str) {
    let mut world = build_fall_world(body_count);
    let start = Instant::now();
    for _ in 0..steps {
        if threads > 1 {
            world.step_with_threads(1.0 / 60.0, threads);
        } else {
            world.step(1.0 / 60.0);
        }
    }
    let elapsed = start.elapsed();
    let contacts = world.last_contact_count();
    report(
        name,
        elapsed,
        steps as u32,
        "ms/step",
        format!(
            "bodies={body_count} contacts={contacts} bp={:?}",
            world.broad_phase_stats()
        ),
    );
}

fn benchmark_world_fall_persistent_pool(body_count: usize, steps: usize, threads: usize) {
    let mut world = build_fall_world(body_count);
    world.set_thread_pool(Arc::new(ThreadPool::with_name("hk-bench", threads)));
    let start = Instant::now();
    for _ in 0..steps {
        world.step_with_threads(1.0 / 60.0, threads);
    }
    let elapsed = start.elapsed();
    let contacts = world.last_contact_count();
    report(
        "world_fall_n_persistent_pool",
        elapsed,
        steps as u32,
        "ms/step",
        format!(
            "bodies={body_count} contacts={contacts} threads={threads} task-graph bp={:?}",
            world.broad_phase_stats()
        ),
    );
}

fn benchmark_world_fall_scheduler(
    body_count: usize,
    steps: usize,
    threads: usize,
    config: SchedulerConfig,
    name: &str,
) {
    let mut world = build_fall_world(body_count);
    world.set_scheduler_config(config);
    let start = Instant::now();
    for _ in 0..steps {
        world.step_with_scheduler(1.0 / 60.0, threads);
    }
    let elapsed = start.elapsed();
    let contacts = world.last_contact_count();
    report(
        name,
        elapsed,
        steps as u32,
        "ms/step",
        format!("bodies={body_count} contacts={contacts} threads={threads} {config:?}"),
    );
}

fn benchmark_world_stack(steps: usize) {
    let mut world = World::new(WorldCinfo::new());
    let ground_shape = Arc::new(BoxShape::with_convex_radius(
        Vec4::from_xyz(4.0, 0.5, 4.0),
        0.0,
    )) as Arc<dyn Shape>;
    world.create_body(&BodyCinfo::new(ground_shape).with_position(Vec4::from_xyz(0.0, -0.5, 0.0)));
    let box_shape = Arc::new(BoxShape::with_convex_radius(Vec4::splat(0.5), 0.0)) as Arc<dyn Shape>;
    for index in 0..10 {
        world.create_body(
            &BodyCinfo::new(Arc::clone(&box_shape))
                .with_motion_type(MotionType::Dynamic)
                .with_mass(1.0)
                .with_position(Vec4::from_xyz(0.0, 1.0 + index as f32 * 1.2, 0.0)),
        );
    }
    let start = Instant::now();
    for _ in 0..steps {
        world.step(1.0 / 60.0);
    }
    let elapsed = start.elapsed();
    let contacts = world.last_contact_count();
    report(
        "world_stack_10",
        elapsed,
        steps as u32,
        "ms/step",
        format!("bodies=10 contacts={contacts}"),
    );
}

fn benchmark_raycast_world(iterations: u32) {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let ground_shape = Arc::new(BoxShape::with_convex_radius(
        Vec4::from_xyz(6.0, 0.5, 6.0),
        0.0,
    )) as Arc<dyn Shape>;
    world.create_body(&BodyCinfo::new(ground_shape).with_position(Vec4::from_xyz(0.0, -0.5, 0.0)));
    let sphere = Arc::new(SphereShape::new(Vec4::ZERO, 0.5)) as Arc<dyn Shape>;
    for index in 0..16 {
        let x = (index % 4) as f32 * 1.5 - 2.5;
        let z = (index / 4) as f32 * 1.5 - 2.5;
        world.create_body(
            &BodyCinfo::new(Arc::clone(&sphere))
                .with_motion_type(MotionType::Dynamic)
                .with_mass(1.0)
                .with_position(Vec4::from_xyz(x, 3.0, z)),
        );
    }
    let mut hits = 0;
    let elapsed = measure(iterations, || {
        let hit = world.raycast(Vec4::from_xyz(0.0, 20.0, 0.0), -Vec4::Y, 30.0);
        if hit.is_some() {
            hits += 1;
        }
        hits
    });
    report(
        "raycast_world",
        elapsed,
        iterations,
        "ms/iter",
        format!("bodies=17 hits={hits}"),
    );
}

fn benchmark_shape_cast_world(iterations: u32) {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let ground_shape = Arc::new(BoxShape::with_convex_radius(
        Vec4::from_xyz(6.0, 0.5, 6.0),
        0.0,
    )) as Arc<dyn Shape>;
    world.create_body(&BodyCinfo::new(ground_shape).with_position(Vec4::from_xyz(0.0, -0.5, 0.0)));
    let query = Arc::new(SphereShape::new(Vec4::ZERO, 0.5)) as Arc<dyn Shape>;
    let start = Transform::from_quat(Quat::IDENTITY, proton::math::Vec4::from_xyz(0.0, 5.0, 0.0));
    let filter = proton::world::QueryFilter::default();
    let mut hits = 0;
    let elapsed = measure(iterations, || {
        let hit = world.cast_shape(query.as_ref(), &start, -Vec4::Y, 10.0, &filter);
        if hit.is_some() {
            hits += 1;
        }
        hits
    });
    report(
        "shape_cast_world",
        elapsed,
        iterations,
        "ms/iter",
        format!("bodies=1 hits={hits}"),
    );
}

fn benchmark_joint_chain(body_count: usize, steps: usize) {
    let mut world = World::new(WorldCinfo::new());
    let sphere = Arc::new(SphereShape::new(Vec4::ZERO, 0.5)) as Arc<dyn Shape>;
    let anchor = world.create_body(
        &BodyCinfo::new(Arc::clone(&sphere)).with_position(Vec4::from_xyz(0.0, 10.0, 0.0)),
    );
    let mut previous = anchor;
    for index in 1..=body_count {
        let body = world.create_body(
            &BodyCinfo::new(Arc::clone(&sphere))
                .with_motion_type(MotionType::Dynamic)
                .with_mass(1.0)
                .with_position(Vec4::from_xyz(0.0, 10.0, index as f32)),
        );
        let motion = world.body(body).expect("live body").motion_id;
        world
            .motion_mut(motion)
            .expect("live motion")
            .inverse_inertia = Vec4::splat(0.5);
        world.create_ragdoll_constraint(
            &proton::world::RagdollCinfo::new(
                body,
                previous,
                Vec4::ZERO,
                Vec4::ZERO,
                Vec4::X,
                Vec4::X,
                Vec4::Z,
                Vec4::Z,
            )
            .with_limits(0.6, -0.3, 0.3),
        );
        previous = body;
    }
    let start = Instant::now();
    for _ in 0..steps {
        world.step(1.0 / 60.0);
    }
    let elapsed = start.elapsed();
    report(
        "joint_chain_ragdoll",
        elapsed,
        steps as u32,
        "ms/step",
        format!("bodies={} joints={body_count}", body_count + 1),
    );
}

fn measure(iterations: u32, mut function: impl FnMut() -> usize) -> std::time::Duration {
    // Warm up once to keep allocator/page faults out of the measured loop.
    black_box(function());
    let start = Instant::now();
    for _ in 0..iterations {
        black_box(function());
    }
    start.elapsed()
}
fn report(name: &str, elapsed: std::time::Duration, units: u32, unit: &str, detail: String) {
    let per_unit = elapsed.as_secs_f64() * 1000.0 / f64::from(units.max(1));
    println!("{name}\t{per_unit:.3}\t{unit}\t{detail}");
}

fn report_us(name: &str, elapsed: std::time::Duration, units: u32, detail: String) {
    let per_unit = elapsed.as_secs_f64() * 1_000_000.0 / f64::from(units.max(1));
    println!("{name}\t{per_unit:.4}\tus/iter\t{detail}");
}
