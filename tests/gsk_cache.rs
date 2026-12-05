//! Integration tests for the opt-in GSK witness cache.
//!
//! The cache only supplies a GJK starting simplex. The default world skips it
//! entirely; with the switch enabled, stable box/ground contacts should hit the
//! persisted witnesses and remain deterministic across thread counts.

use std::sync::Arc;

use proton::body::BodyCinfo;
use proton::math::{Vec4, Vec4Ext};
use proton::np_types::{BodyId, MotionType};
use proton::shape::{BoxShape, Shape};
use proton::world::{World, WorldCinfo};

const STEP: f32 = 1.0 / 60.0;

fn box_shape(half_extents: Vec4) -> Arc<dyn Shape> {
    Arc::new(BoxShape::with_convex_radius(half_extents, 0.0)) as Arc<dyn Shape>
}

fn build_world(warm: bool, threads: usize, steps: usize) -> (World, BodyId) {
    let mut world = World::new(WorldCinfo::new().with_gsk_warm_start(warm));
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(10.0, 0.5, 10.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    let box_body = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(0.5, 0.5, 0.5)))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(0.0, 0.6, 0.0)),
    );
    for _ in 0..steps {
        if threads == 1 {
            world.step(STEP);
        } else {
            world.step_with_threads(STEP, threads);
        }
    }
    (world, box_body)
}

#[test]
fn warm_start_is_off_by_default() {
    let (world, _) = build_world(false, 1, 4);
    assert!(!world.cinfo().enable_gsk_warm_start);
    assert_eq!(world.last_gsk_cache_hit_count(), 0);
}

#[test]
fn stable_contacts_reuse_cached_witnesses() {
    let (world, _) = build_world(true, 1, 20);
    assert!(
        world.last_gsk_cache_hit_count() > 0,
        "a resting box should reuse persisted GJK witnesses"
    );
}

#[test]
fn shape_change_invalidates_cached_witnesses() {
    let (mut world, body) = build_world(true, 1, 20);
    assert!(world.last_gsk_cache_hit_count() > 0);
    assert!(world.set_body_shape(body, box_shape(Vec4::from_xyz(0.5, 0.5, 0.5))));
    world.step(STEP);
    assert_eq!(
        world.last_gsk_cache_hit_count(),
        0,
        "a new shape Arc must not reuse the old GSK witnesses"
    );
    world.step(STEP);
    assert!(world.last_gsk_cache_hit_count() > 0);
}

#[test]
fn warm_started_runs_are_bitwise_identical_across_thread_counts() {
    let (serial, serial_body) = build_world(true, 1, 30);
    let (parallel, parallel_body) = build_world(true, 4, 30);
    assert_eq!(
        serial.last_gsk_cache_hit_count(),
        parallel.last_gsk_cache_hit_count()
    );
    assert_eq!(
        serial.snapshot().to_text(),
        parallel.snapshot().to_text(),
        "warm-started trajectories must be bitwise identical across thread counts"
    );
    let _ = (serial_body, parallel_body);
}

#[test]
fn warm_started_trajectory_stays_close_to_cold_start() {
    let (cold, cold_body) = build_world(false, 1, 30);
    let (warm, warm_body) = build_world(true, 1, 30);
    let cold_position = cold.body_position(cold_body).unwrap();
    let warm_position = warm.body_position(warm_body).unwrap();
    assert!((cold_position - warm_position).length3() <= 1e-4);
}

#[test]
fn default_world_snapshot_is_unchanged() {
    let (plain, _) = build_world(false, 1, 12);
    let mut default_world = World::new(WorldCinfo::new());
    default_world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(10.0, 0.5, 10.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    default_world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(0.5, 0.5, 0.5)))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(0.0, 0.6, 0.0)),
    );
    for _ in 0..12 {
        default_world.step(STEP);
    }
    assert_eq!(
        plain.snapshot().to_text(),
        default_world.snapshot().to_text()
    );
}
