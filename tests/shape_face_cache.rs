//! Integration tests for the opt-in per-step shape face cache.
//!
//! The cache only skips repeated face enumeration. The default world skips it
//! entirely; with the switch enabled, a scene with several bodies sharing a
//! shape must produce the same manifolds and the same `hvk-trace v1` text.

use std::sync::Arc;

use proton::body::BodyCinfo;
use proton::math::{Vec4, Vec4Ext};
use proton::np_types::{BodyId, MotionType};
use proton::shape::{BoxShape, CylinderShape, Shape};
use proton::world::{World, WorldCinfo};

const STEP: f32 = 1.0 / 60.0;

fn ground_shape() -> Arc<dyn Shape> {
    Arc::new(BoxShape::with_convex_radius(
        Vec4::from_xyz(10.0, 0.5, 10.0),
        0.0,
    )) as Arc<dyn Shape>
}

fn cylinder_shape() -> Arc<dyn Shape> {
    Arc::new(CylinderShape::with_params(
        Vec4::from_xyz(0.0, 0.45, -0.5),
        Vec4::from_xyz(0.0, 0.45, 0.5),
        0.5,
        16,
        0.0,
    )) as Arc<dyn Shape>
}

fn build_world(cached: bool, threads: usize, steps: usize) -> (World, Vec<BodyId>) {
    let mut world = World::new(WorldCinfo::new().with_shape_face_cache(cached));
    world
        .create_body(&BodyCinfo::new(ground_shape()).with_position(Vec4::from_xyz(0.0, -0.5, 0.0)));
    let cylinder = cylinder_shape();
    let mut bodies = Vec::new();
    for index in 0..5 {
        bodies.push(
            world.create_body(
                &BodyCinfo::new(Arc::clone(&cylinder))
                    .with_motion_type(MotionType::Dynamic)
                    .with_mass(1.0)
                    .with_position(Vec4::from_xyz(-2.4 + index as f32 * 1.2, 0.15, 0.0)),
            ),
        );
    }
    for _ in 0..steps {
        if threads == 1 {
            world.step(STEP);
        } else {
            world.step_with_threads(STEP, threads);
        }
    }
    (world, bodies)
}

#[test]
fn face_cache_is_off_by_default() {
    let (world, _) = build_world(false, 1, 4);
    assert!(!world.cinfo().enable_shape_face_cache);
    assert_eq!(world.last_shape_face_cache_entry_count(), 0);
}

#[test]
fn shared_shapes_are_enumerated_once_per_step() {
    let (world, _) = build_world(true, 1, 20);
    assert!(world.last_shape_face_cache_entry_count() > 0);
    // One ground box plus one shared cylinder shape across five bodies.
    assert_eq!(world.last_shape_face_cache_entry_count(), 2);
}

#[test]
fn cached_and_plain_trajectories_are_bitwise_equal() {
    let (plain, _) = build_world(false, 1, 30);
    let (cached, _) = build_world(true, 1, 30);
    assert_eq!(plain.snapshot().to_text(), cached.snapshot().to_text());
}

#[test]
fn cached_runs_are_bitwise_equal_across_thread_counts() {
    let (serial, _) = build_world(true, 1, 30);
    let (parallel, _) = build_world(true, 4, 30);
    assert_eq!(serial.snapshot().to_text(), parallel.snapshot().to_text());
}

#[test]
fn replacing_a_cached_shape_keeps_the_trajectory_unchanged() {
    let (mut cached, bodies) = build_world(true, 1, 10);
    let (mut plain, plain_bodies) = build_world(false, 1, 10);
    let replacement = BoxShape::with_convex_radius(Vec4::splat(0.5), 0.0);
    assert!(cached.set_body_shape(bodies[2], Arc::new(replacement) as Arc<dyn Shape>));
    assert!(plain.set_body_shape(plain_bodies[2], Arc::new(replacement) as Arc<dyn Shape>));
    for _ in 0..20 {
        cached.step(STEP);
        plain.step(STEP);
    }
    assert_eq!(cached.snapshot().to_text(), plain.snapshot().to_text());
}
