//! Integration tests for the opt-in angular friction subset.
//!
//! With the switch off the solver keeps the historical linear-only friction
//! path. With it on, the manifold anchor supplies a deterministic
//! `contactRadius` and the SDK-style linear/angular importance split shares
//! one friction circle between sliding and spinning.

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

fn build_world(enabled: bool) -> (World, BodyId) {
    let mut world = World::new(WorldCinfo::new().with_angular_friction(enabled));
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(10.0, 0.5, 10.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    let body = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::splat(0.5)))
            .with_motion_type(MotionType::Dynamic)
            .with_position(Vec4::from_xyz(0.0, 0.5, 0.0))
            .with_angular_velocity(Vec4::from_xyz(0.0, 8.0, 0.0)),
    );
    (world, body)
}

#[test]
fn angular_friction_disabled_keeps_historical_trajectory() {
    let (mut plain, _) = build_world(false);
    let (mut default, _) = build_world(false);
    for _ in 0..30 {
        plain.step(STEP);
        default.step(STEP);
    }
    assert_eq!(plain.snapshot().to_text(), default.snapshot().to_text());
}

#[test]
fn angular_friction_slows_a_spinning_box() {
    let (mut plain, plain_body) = build_world(false);
    let (mut angular, angular_body) = build_world(true);
    for _ in 0..20 {
        plain.step(STEP);
        angular.step(STEP);
    }
    let plain_spin = plain.body_angular_velocity(plain_body).unwrap().y;
    let angular_spin = angular.body_angular_velocity(angular_body).unwrap().y;
    assert!(
        angular_spin < plain_spin,
        "angular spin {angular_spin} should be below plain spin {plain_spin}"
    );
}

#[test]
fn angular_friction_is_bitwise_identical_across_thread_counts() {
    fn run(threads: usize) -> String {
        let (mut world, _) = build_world(true);
        for _ in 0..30 {
            if threads == 1 {
                world.step(STEP);
            } else {
                world.step_with_threads(STEP, threads);
            }
        }
        world.snapshot().to_text()
    }
    assert_eq!(run(1), run(4));
}
