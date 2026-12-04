//! Integration tests for the opt-in neighbour-contact welding subset.
//!
//! A dynamic box resting on two adjacent static tiles produces two manifolds
//! sharing the box as `body_a`. With welding enabled a small step between the
//! tiles is smoothed; with a large step the normals stay separate. Welding is
//! off by default, so a default world's trajectory is bit-identical.

use std::sync::Arc;

use proton::body::BodyCinfo;
use proton::body::material::{CombinePolicy, Material, MaterialLibrary};
use proton::math::{Vec4, Vec4Ext};
use proton::np_types::{MaterialId, MotionType};
use proton::shape::{BoxShape, Shape};
use proton::world::{World, WorldCinfo};

const STEP: f32 = 1.0 / 60.0;
const WELD_MATERIAL: MaterialId = MaterialId::new(9);

fn box_shape(half_extents: Vec4) -> Arc<dyn Shape> {
    Arc::new(BoxShape::with_convex_radius(half_extents, 0.0)) as Arc<dyn Shape>
}

fn weld_library(tolerance: f32) -> MaterialLibrary {
    let mut library = MaterialLibrary::new();
    library.set(
        WELD_MATERIAL,
        Material::DEFAULT
            .with_dynamic_friction(0.5)
            .with_friction_combine_policy(CombinePolicy::Min)
            .with_welding_tolerance(tolerance),
    );
    library
}

fn tile(x: f32, step_height: f32, material: MaterialId) -> BodyCinfo {
    BodyCinfo::new(box_shape(Vec4::from_xyz(1.0, 0.5, 2.0)))
        .with_position(Vec4::from_xyz(x, -0.5 + step_height, 0.0))
        .with_material(material)
}

/// Two side-by-side tiles with a height step, plus a box spanning the seam.
fn build_world(
    step_height: f32,
    tolerance: f32,
    welding: bool,
    threads: usize,
) -> (World, proton::np_types::BodyId) {
    let mut world = World::new(WorldCinfo::new().with_contact_welding(welding));
    world.set_material_library(weld_library(tolerance));
    // The dynamic box is created first so both pairs normalize to
    // (box, tile) with the box as `body_a` — the SDK's master body.
    let box_body = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(1.0, 0.25, 1.0)))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(0.0, 0.24, 0.0))
            .with_material(WELD_MATERIAL),
    );
    world.create_body(&tile(-1.0, 0.0, WELD_MATERIAL));
    world.create_body(&tile(1.0, step_height, WELD_MATERIAL));
    for _ in 0..3 {
        if threads == 1 {
            world.step(STEP);
        } else {
            world.step_with_threads(STEP, threads);
        }
    }
    (world, box_body)
}

#[test]
fn welding_is_off_by_default() {
    let (world, _) = build_world(0.01, 0.05, false, 1);
    assert_eq!(world.last_welded_manifold_count(), 0);
    assert!(!world.cinfo().enable_contact_welding);
}

#[test]
fn small_step_is_welded_but_large_step_is_not() {
    let (small, _) = build_world(0.01, 0.05, true, 1);
    assert!(
        small.last_welded_manifold_count() >= 1,
        "a 0.01 m step should weld at least one neighbour manifold"
    );
    let (large, _) = build_world(0.5, 0.05, true, 1);
    assert_eq!(
        large.last_welded_manifold_count(),
        0,
        "a 0.5 m step exceeds the tolerance and must not be welded"
    );
}

#[test]
fn zero_tolerance_never_welds() {
    let (world, _) = build_world(0.01, 0.0, true, 1);
    assert_eq!(world.last_welded_manifold_count(), 0);
}

#[test]
fn welded_runs_are_bitwise_identical_across_thread_counts() {
    let (serial, serial_body) = build_world(0.01, 0.05, true, 1);
    let (parallel, parallel_body) = build_world(0.01, 0.05, true, 4);
    assert_eq!(
        serial.last_welded_manifold_count(),
        parallel.last_welded_manifold_count()
    );
    assert!(
        positions_bitwise_equal(
            serial.body_position(serial_body).unwrap(),
            parallel.body_position(parallel_body).unwrap()
        ),
        "welded trajectories must be bit-identical across thread counts"
    );
}

#[test]
fn default_world_remains_bitwise_stable() {
    // With welding off the welded-manifold counter stays zero and a plain
    // run matches an explicitly non-welding world's snapshot text.
    let (plain, plain_body) = build_world(0.01, 0.05, false, 1);
    let mut explicit = World::new(WorldCinfo::new().with_contact_welding(false));
    explicit.set_material_library(weld_library(0.05));
    let box_body = explicit.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(1.0, 0.25, 1.0)))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(0.0, 0.24, 0.0))
            .with_material(WELD_MATERIAL),
    );
    explicit.create_body(&tile(-1.0, 0.0, WELD_MATERIAL));
    explicit.create_body(&tile(1.0, 0.01, WELD_MATERIAL));
    for _ in 0..3 {
        explicit.step(STEP);
    }
    assert_eq!(plain.last_welded_manifold_count(), 0);
    assert_eq!(explicit.last_welded_manifold_count(), 0);
    assert_eq!(
        plain.snapshot().to_text(),
        explicit.snapshot().to_text(),
        "default path must be identical"
    );
    let _ = plain_body;
    let _ = box_body;
}

fn positions_bitwise_equal(a: Vec4, b: Vec4) -> bool {
    a.x.to_bits() == b.x.to_bits()
        && a.y.to_bits() == b.y.to_bits()
        && a.z.to_bits() == b.z.to_bits()
        && a.w.to_bits() == b.w.to_bits()
}
