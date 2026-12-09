//! Integration tests for the opt-in motion speed limit subset.
//!
//! The switch is off by default so the historical unlimited-velocity path is
//! unchanged. When on, `hknpMotionProperties` speed limits are synced at body
//! creation, on template updates (next step) and through the integrator's
//! velocity write-back. Clipping uses the SDK's `1 - 2*eps` idempotency margin.

use std::sync::Arc;

use proton::body::{BodyCinfo, MotionProperties};
use proton::math::{Vec4, Vec4Ext};
use proton::np_types::{BodyId, MotionPropertiesId, MotionType};
use proton::shape::{Shape, SphereShape};
use proton::world::{World, WorldCinfo};

const STEP: f32 = 1.0 / 60.0;
const LINEAR_LIMIT: f32 = 4.0;
const ANGULAR_LIMIT: f32 = 3.0;

fn sphere() -> Arc<dyn Shape> {
    Arc::new(SphereShape::new(Vec4::ZERO, 1.0)) as Arc<dyn Shape>
}

fn build_world(enabled: bool) -> (World, BodyId) {
    let mut world = World::new(
        WorldCinfo::new()
            .with_gravity(Vec4::ZERO)
            .with_motion_speed_limit(enabled),
    );
    let id = world
        .add_motion_properties(MotionProperties::new(LINEAR_LIMIT, ANGULAR_LIMIT).unwrap())
        .unwrap();
    let mut cinfo = BodyCinfo::new(sphere()).with_motion_type(MotionType::Dynamic);
    cinfo.motion_properties_id = id;
    let body = world.create_body(&cinfo);
    (world, body)
}

#[test]
fn disabled_world_keeps_unlimited_velocities_and_trajectory() {
    let (mut plain, body) = build_world(false);
    assert!(plain.set_body_linear_velocity(body, Vec4::from_xyz(1000.0, 0.0, 0.0)));
    assert_eq!(
        plain.body_linear_velocity(body).unwrap(),
        Vec4::from_xyz(1000.0, 0.0, 0.0)
    );

    let (mut plain2, body2) = build_world(false);
    assert!(plain2.set_body_linear_velocity(body2, Vec4::from_xyz(1000.0, 0.0, 0.0)));
    for _ in 0..20 {
        plain.step(STEP);
        plain2.step(STEP);
    }
    assert_eq!(plain.snapshot().to_text(), plain2.snapshot().to_text());
}

#[test]
fn linear_velocity_is_clipped_to_the_template_limit() {
    let (mut world, body) = build_world(true);
    assert!(world.set_body_linear_velocity(body, Vec4::from_xyz(8.0, 0.0, 0.0)));
    let axis = world.body_linear_velocity(body).unwrap();
    assert!(
        (axis.length3() - LINEAR_LIMIT).abs() <= 3.0 * f32::EPSILON * LINEAR_LIMIT,
        "axis speed {}",
        axis.length3()
    );

    let diagonal = Vec4::splat(LINEAR_LIMIT);
    assert!(world.set_body_linear_velocity(body, diagonal));
    let clipped = world.body_linear_velocity(body).unwrap();
    assert!(
        clipped.length3() <= LINEAR_LIMIT,
        "diagonal speed {}",
        clipped.length3()
    );
    assert!((clipped.length3() - LINEAR_LIMIT).abs() <= 3.0 * f32::EPSILON * LINEAR_LIMIT);
}

#[test]
fn angular_velocity_is_clipped_to_the_template_limit() {
    let (mut world, body) = build_world(true);
    assert!(world.set_body_angular_velocity(body, Vec4::from_xyz(0.0, 9.0, 0.0)));
    let clipped = world.body_angular_velocity(body).unwrap();
    assert!((clipped.length3() - ANGULAR_LIMIT).abs() <= 3.0 * f32::EPSILON * ANGULAR_LIMIT);
}

#[test]
fn nan_velocity_is_rejected_and_leaves_the_old_velocity() {
    let (mut world, body) = build_world(true);
    assert!(world.set_body_linear_velocity(body, Vec4::from_xyz(1.0, 2.0, 3.0)));
    let before = world.body_linear_velocity(body).unwrap();
    assert!(!world.set_body_linear_velocity(body, Vec4::from_xyz(f32::NAN, 0.0, 0.0)));
    assert_eq!(world.body_linear_velocity(body).unwrap(), before);
    assert!(!world.set_body_angular_velocity(body, Vec4::from_xyz(0.0, f32::NAN, 0.0)));
}

#[test]
fn clipping_is_idempotent_across_repeated_assignment() {
    let (mut world, body) = build_world(true);
    let mut initial = Vec4::from_xyz(3.0, -7.0, 2.0);
    initial *= LINEAR_LIMIT / initial.length3();
    assert!(world.set_body_linear_velocity(body, initial));
    let clipped = world.body_linear_velocity(body).unwrap();
    assert!(world.set_body_linear_velocity(body, Vec4::ZERO));
    assert!(world.set_body_linear_velocity(body, clipped));
    assert_eq!(world.body_linear_velocity(body).unwrap(), clipped);
}

#[test]
fn template_update_is_applied_at_the_next_step() {
    let (mut world, body) = build_world(true);
    let id = world.body_motion_properties_id(body).unwrap();
    assert!(world.set_body_linear_velocity(body, Vec4::from_xyz(0.0, LINEAR_LIMIT, 0.0)));

    assert!(world.update_motion_properties(
        id,
        MotionProperties::new(LINEAR_LIMIT * 0.5, ANGULAR_LIMIT).unwrap()
    ));
    // SDK warning 0x6201f572: changes are not propagated until the next step.
    assert_eq!(
        world.body_linear_velocity(body).unwrap().length3(),
        LINEAR_LIMIT
    );
    world.step(STEP);
    let after = world.body_linear_velocity(body).unwrap().length3();
    assert!(
        (after - LINEAR_LIMIT * 0.5).abs() <= 3.0 * f32::EPSILON * LINEAR_LIMIT,
        "speed after update {after}"
    );
}

#[test]
fn solver_writeback_respects_the_limit() {
    let mut world = World::new(
        WorldCinfo::new()
            .with_gravity(Vec4::from_xyz(0.0, -9.81, 0.0))
            .with_motion_speed_limit(true),
    );
    let id = world
        .add_motion_properties(MotionProperties::new(LINEAR_LIMIT, ANGULAR_LIMIT).unwrap())
        .unwrap();
    let mut cinfo = BodyCinfo::new(sphere())
        .with_motion_type(MotionType::Dynamic)
        .with_linear_velocity(Vec4::from_xyz(0.0, -1000.0, 0.0));
    cinfo.motion_properties_id = id;
    let body = world.create_body(&cinfo);
    for _ in 0..30 {
        world.step(STEP);
        assert!(world.body_linear_velocity(body).unwrap().length3() <= LINEAR_LIMIT);
    }
}

#[test]
fn assigning_a_template_to_a_body_reclips_and_validates_ids() {
    let mut world = World::new(
        WorldCinfo::new()
            .with_gravity(Vec4::ZERO)
            .with_motion_speed_limit(true),
    );
    let body = world.create_body(&BodyCinfo::new(sphere()).with_motion_type(MotionType::Dynamic));
    // The default template is the SDK's DYNAMIC preset (200 / 100).
    assert!(world.set_body_linear_velocity(body, Vec4::from_xyz(1000.0, 0.0, 0.0)));
    assert!(world.body_linear_velocity(body).unwrap().length3() <= 200.0);

    let id = world
        .add_motion_properties(MotionProperties::new(2.0, 1.0).unwrap())
        .unwrap();
    assert!(world.set_body_motion_properties(body, id));
    assert_eq!(world.body_motion_properties_id(body), Some(id));
    assert!(world.body_linear_velocity(body).unwrap().length3() <= 2.0);

    assert!(!world.set_body_motion_properties(body, MotionPropertiesId::INVALID));
    assert!(!world.set_body_motion_properties(body, MotionPropertiesId::new(60_000)));
}

#[test]
fn enabled_world_is_bitwise_identical_with_one_and_four_threads() {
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
