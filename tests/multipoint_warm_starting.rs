//! Multi-point contact warm starting: one-to-one cache replay.
//!
//! A face-clip manifold can contribute up to four solver rows. The warm-start
//! cache must replay each cached row once; otherwise a single impulse is
//! injected into several points and the stack gains energy.

use std::sync::{Arc, Mutex};

use proton::body::BodyCinfo;
use proton::math::{Quat, Transform, Vec4, Vec4Ext};
use proton::np_types::{BodyId, MotionType};
use proton::shape::{BoxShape, Shape};
use proton::world::{SolverDataHook, SolverDataView, World, WorldCinfo};

const STEP: f32 = 1.0 / 60.0;

fn box_shape(half_extents: Vec4) -> Arc<dyn Shape> {
    Arc::new(BoxShape::with_convex_radius(half_extents, 0.0)) as Arc<dyn Shape>
}

fn box_on_ground(warm_starting: bool, half: f32) -> (World, BodyId) {
    let mut world = World::new(WorldCinfo::new().with_warm_starting(warm_starting));
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(10.0, 0.5, 10.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    let body = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::splat(half)))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(0.0, half + 0.1, 0.0)),
    );
    (world, body)
}

/// Record the impulses a hook sees, i.e. the state replayed by the cache
/// before the solver runs for that step.
struct RecordImpulses(Arc<Mutex<Vec<f32>>>);

impl SolverDataHook for RecordImpulses {
    fn modify(&self, view: &mut SolverDataView<'_>) {
        self.0.lock().unwrap().push(*view.normal_impulse);
    }
}

/// Sum the positive contact penetration depths reported by a world.
fn total_penetration(world: &World) -> f32 {
    world
        .collect_contacts()
        .iter()
        .flat_map(|contact| contact.manifold.points.iter())
        .map(|point| (-point.distance).max(0.0))
        .sum()
}

fn two_box_stacks() -> World {
    let mut world = World::new(WorldCinfo::new());
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(10.0, 0.5, 10.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    for x in [-2.0, 2.0] {
        for index in 0..2 {
            world.create_body(
                &BodyCinfo::new(box_shape(Vec4::splat(0.5)))
                    .with_motion_type(MotionType::Dynamic)
                    .with_mass(1.0)
                    .with_position(Vec4::from_xyz(x, 0.6 + index as f32 * 1.1, 0.0)),
            );
        }
    }
    world
}

#[test]
fn four_point_manifold_replays_each_cached_row_once() {
    // A tiny box puts its four face points 0.04 m apart, inside the 0.05 m
    // cache match radius, which is the duplicate-replay failure mode.
    let (mut world, _) = box_on_ground(true, 0.02);
    let log = Arc::new(Mutex::new(Vec::new()));
    world.register_solver_data_hook(Arc::new(RecordImpulses(Arc::clone(&log))));

    for _ in 0..60 {
        world.step(STEP);
    }
    assert!(
        world.last_contact_count() >= 4,
        "expected a multi-point manifold, got {} rows",
        world.last_contact_count()
    );

    log.lock().unwrap().clear();
    world.step(STEP);
    let replayed = log.lock().unwrap().clone();
    assert_eq!(replayed.len(), world.last_contact_count());
    let sum: f32 = replayed.iter().sum();
    let gravitational_impulse = 9.81 * STEP;
    assert!(sum > 0.0, "warm start should replay a settled contact");
    assert!(
        sum <= gravitational_impulse * 2.0,
        "duplicate replay: {replayed:?} sums to {sum}, expected at most {}",
        gravitational_impulse * 2.0
    );
}

#[test]
fn warm_starting_stabilizes_a_multi_point_stack() {
    let (mut warm, _) = box_on_ground(true, 0.5);
    let (mut cold, _) = box_on_ground(false, 0.5);
    for _ in 0..480 {
        warm.step(STEP);
        cold.step(STEP);
    }
    let warm_penetration = total_penetration(&warm);
    let cold_penetration = total_penetration(&cold);
    assert!(
        warm_penetration <= cold_penetration + 1e-3,
        "warm {warm_penetration} vs cold {cold_penetration}"
    );
}

#[test]
fn multi_point_warm_start_is_bitwise_stable_run_to_run() {
    let mut first = two_box_stacks();
    let mut second = two_box_stacks();
    for _ in 0..180 {
        first.step(STEP);
        second.step(STEP);
    }
    assert_eq!(first.snapshot().to_text(), second.snapshot().to_text());
}

#[test]
fn multi_point_warm_start_matches_across_thread_counts() {
    let mut serial = two_box_stacks();
    let mut parallel = two_box_stacks();
    for _ in 0..180 {
        serial.step_with_threads(STEP, 1);
        parallel.step_with_threads(STEP, 4);
    }
    assert_eq!(serial.snapshot().to_text(), parallel.snapshot().to_text());
}

#[test]
fn teleport_prunes_stale_multi_point_warm_start_rows() {
    let (mut world, body) = box_on_ground(true, 0.02);
    let log = Arc::new(Mutex::new(Vec::new()));
    world.register_solver_data_hook(Arc::new(RecordImpulses(Arc::clone(&log))));
    for _ in 0..60 {
        world.step(STEP);
    }

    // Lift the box out of contact: the next steps have no rows, so every
    // cached entry is pruned. Landing again must cold-start its four points.
    assert!(world.set_body_transform(
        body,
        Transform::from_quat(Quat::IDENTITY, Vec4::from_xyz(0.0, 5.0, 0.0)),
    ));
    for _ in 0..3 {
        world.step(STEP);
    }
    assert_eq!(world.last_contact_count(), 0);

    for _ in 0..120 {
        log.lock().unwrap().clear();
        world.step(STEP);
        if world.last_contact_count() > 0 {
            let replayed = log.lock().unwrap().clone();
            let sum: f32 = replayed.iter().sum();
            assert!(sum < 0.05, "stale impulses survived the lift: {replayed:?}");
            return;
        }
    }
    panic!("box never landed again");
}
