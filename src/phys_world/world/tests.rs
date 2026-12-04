use super::constraints::hinge_angle;
use super::*;
use crate::base_math::{Quat, QuatExt, Transform, Vec4, Vec4Ext};
use crate::phys_body::BodyCinfo;
use crate::phys_body::material::{CombinePolicy, Material};
use crate::phys_shape::{BoxShape, Shape, SphereShape};
use crate::phys_types::{
    BodyId, BodyQualityId, CollisionFlags, ConstraintId, MaterialId, MotionId, MotionType,
    ShapeType,
};
use crate::phys_world::cache::{CachedContactState, ContactKey};
use crate::phys_world::constraint::{
    BallAndSocketCinfo, FixedCinfo, HingeCinfo, HingeLimitsCinfo, HingeMotorCinfo,
    HingePositionMotorCinfo, HingeSpringMotorCinfo, HingeVelocityMotorCinfo, PointToPlaneCinfo,
    PrismaticCinfo, PrismaticMotorCinfo, PrismaticPositionMotorCinfo, PrismaticSpringMotorCinfo,
    RagdollCinfo, SpringCinfo, WheelCinfo, WheelDriveCinfo, WheelSuspensionCinfo, WorldJoint,
};
use crate::phys_world::contact_modifier::{ContactEditAction, ContactModifier, EditableContact};
use crate::phys_world::{WorldCinfo, WorldStats};
use glam::Vec3A;
use std::f32::consts::FRAC_PI_2;
use std::sync::{Arc, Mutex};

fn sphere_shape(radius: f32) -> Arc<dyn Shape> {
    Arc::new(SphereShape::new(Vec4::ZERO, radius)) as Arc<dyn Shape>
}

fn box_shape(half_extents: Vec4) -> Arc<dyn Shape> {
    Arc::new(BoxShape::with_convex_radius(half_extents, 0.0)) as Arc<dyn Shape>
}

fn parallel_scene() -> World {
    let mut world = World::new(WorldCinfo::new());
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(3.0, 0.5, 3.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    world.create_body(&dynamic_cinfo(0.5).with_position(Vec4::from_xyz(0.0, 2.0, 0.0)));
    world.create_body(&dynamic_cinfo(0.5).with_position(Vec4::from_xyz(1.0, 0.5, 0.0)));
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::splat(0.5)))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(-1.0, 0.5, 0.0)),
    );
    world
}

fn dynamic_cinfo(radius: f32) -> BodyCinfo {
    BodyCinfo::new(sphere_shape(radius))
        .with_motion_type(MotionType::Dynamic)
        .with_mass(1.0)
}

#[test]
fn create_static_and_dynamic_bodies() {
    let mut world = World::new(WorldCinfo::new());
    let static_id = world.create_body(&BodyCinfo::new(sphere_shape(1.0)));
    let dynamic_id = world.create_body(&dynamic_cinfo(1.0));

    assert_eq!(world.body_count(), 2);
    let static_body = world.body(static_id).unwrap();
    assert!(static_body.is_static());
    assert_eq!(static_body.motion_id, MotionId::PRESET_STATIC);
    assert_eq!(static_body.shape.shape_type(), ShapeType::Sphere);

    let dynamic_body = world.body(dynamic_id).unwrap();
    assert!(dynamic_body.is_dynamic());
    assert_ne!(dynamic_body.motion_id, MotionId::PRESET_STATIC);
    assert_eq!(world.motion(dynamic_body.motion_id).unwrap().mass, 1.0);
}

#[test]
fn body_cinfo_fields_are_copied() {
    let cinfo = BodyCinfo::new(sphere_shape(1.0))
        .with_motion_type(MotionType::Dynamic)
        .with_material(MaterialId::new(3))
        .with_quality(BodyQualityId::new(2))
        .with_collision_filter_info(0x42)
        .with_user_data(99)
        .with_name("test body")
        .with_flags(CollisionFlags::DONT_COLLIDE);
    let mut world = World::new(WorldCinfo::new());
    let id = world.create_body(&cinfo);
    let body = world.body(id).unwrap();
    assert_eq!(body.material_id, MaterialId::new(3));
    assert_eq!(body.quality_id, BodyQualityId::new(2));
    assert_eq!(body.collision_filter_info, 0x42);
    assert_eq!(body.user_data, 99);
    assert_eq!(body.name.as_deref(), Some("test body"));
    assert!(body.flags.contains(CollisionFlags::DONT_COLLIDE));
}

#[test]
fn step_integrates_dynamic_bodies_only() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let static_id = world.create_body(
        &BodyCinfo::new(sphere_shape(1.0)).with_position(Vec4::from_xyz(100.0, 0.0, 0.0)),
    );
    let keyframed_id = world.create_body(
        &BodyCinfo::new(sphere_shape(1.0))
            .with_motion_type(MotionType::Keyframed)
            .with_position(Vec4::from_xyz(0.0, 100.0, 0.0))
            .with_linear_velocity(Vec4::from_xyz(1.0, 0.0, 0.0)),
    );
    let dynamic_id =
        world.create_body(&dynamic_cinfo(1.0).with_linear_velocity(Vec4::from_xyz(1.0, 0.0, 0.0)));

    world.step(0.5);
    assert_eq!(world.step_count(), 1);
    assert!((world.last_delta_time() - 0.5).abs() < 1e-6);

    let static_body = world.body(static_id).unwrap();
    assert!(
        static_body
            .transform
            .translation
            .all_equal3(Vec4::from_xyz(100.0, 0.0, 0.0), 1e-6)
    );

    let keyframed_body = world.body(keyframed_id).unwrap();
    assert!(
        keyframed_body
            .transform
            .translation
            .all_equal3(Vec4::from_xyz(0.0, 100.0, 0.0), 1e-6)
    );

    let dynamic_body = world.body(dynamic_id).unwrap();
    assert!(
        dynamic_body
            .transform
            .translation
            .all_equal3(Vec4::from_xyz(0.5, 0.0, 0.0), 1e-6)
    );
    assert!(
        world
            .body_aabb(dynamic_id)
            .unwrap()
            .min
            .abs_diff_eq(Vec3A::new(-0.5, -1.0, -1.0), 1e-6)
    );
}

#[test]
fn step_integrates_angular_velocity() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let id = world.create_body(
        &dynamic_cinfo(1.0).with_angular_velocity(Vec4::from_xyz(0.0, 0.0, FRAC_PI_2)),
    );
    world.step(1.0);
    let body = world.body(id).unwrap();
    let mapped = body.transform.transform_point(Vec4::X);
    assert!(mapped.all_equal3(Vec4::Y, 1e-5));
    assert!((body.transform.rotation_quaternion().length() - 1.0).abs() < 1e-5);
}

#[test]
fn gravity_accelerates_dynamic_body() {
    let mut world = World::new(WorldCinfo::new());
    let id = world.create_body(&dynamic_cinfo(1.0).with_position(Vec4::from_xyz(0.0, 100.0, 0.0)));
    world.step(0.5);
    let velocity = world.body_linear_velocity(id).unwrap();
    assert!((velocity.y + 9.81 * 0.5).abs() < 1e-4, "vy {}", velocity.y);
    let position = world.body_position(id).unwrap();
    assert!(position.y < 100.0);
}

#[test]
fn falling_sphere_settles_on_static_ground() {
    let mut world = World::new(WorldCinfo::new());
    let ground = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(3.0, 0.5, 3.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    let sphere =
        world.create_body(&dynamic_cinfo(0.5).with_position(Vec4::from_xyz(0.0, 2.0, 0.0)));

    for _ in 0..240 {
        world.step(1.0 / 60.0);
    }

    assert!(world.last_manifold_count() > 0);
    assert!(world.last_contact_count() > 0);
    let sphere_position = world.body_position(sphere).unwrap();
    assert!(
        sphere_position.y > 0.35 && sphere_position.y < 0.75,
        "sphere y {}",
        sphere_position.y
    );
    let velocity = world.body_linear_velocity(sphere).unwrap();
    assert!(velocity.y.abs() < 0.2, "sphere vy {}", velocity.y);
    let ground_position = world.body_position(ground).unwrap();
    assert!(ground_position.all_equal3(Vec4::from_xyz(0.0, -0.5, 0.0), 1e-6));
}

#[test]
fn collect_contacts_finds_overlapping_pair() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let a = world.create_body(
        &BodyCinfo::new(sphere_shape(1.0))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0),
    );
    let b = world.create_body(
        &BodyCinfo::new(sphere_shape(1.0))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(1.5, 0.0, 0.0)),
    );
    let contacts = world.collect_contacts();
    assert_eq!(contacts.len(), 1);
    assert_eq!(contacts[0].body_a, a.min(b));
    assert_eq!(contacts[0].body_b, a.max(b));
    assert!(!contacts[0].manifold.points.is_empty());
}

#[test]
fn velocity_and_transform_accessors() {
    let mut world = World::new(WorldCinfo::new());
    let static_id = world.create_body(&BodyCinfo::new(sphere_shape(1.0)));
    let dynamic_id = world.create_body(&dynamic_cinfo(1.0));

    assert!(world.set_body_linear_velocity(dynamic_id, Vec4::Y));
    assert_eq!(world.body_linear_velocity(dynamic_id), Some(Vec4::Y));
    assert!(!world.set_body_linear_velocity(static_id, Vec4::Y));
    assert_eq!(world.body_linear_velocity(static_id), Some(Vec4::ZERO));

    assert!(world.set_body_transform(
        dynamic_id,
        Transform::from_quat(Quat::IDENTITY, Vec4::from_xyz(3.0, 0.0, 0.0))
    ));
    assert!(
        world
            .body_position(dynamic_id)
            .unwrap()
            .all_equal3(Vec4::from_xyz(3.0, 0.0, 0.0), 1e-6)
    );
}

#[test]
fn set_body_motion_type_switches_dynamic_and_keyframed() {
    let mut world = World::new(WorldCinfo::new());
    let body = world.create_body(&dynamic_cinfo(0.5));
    let motion_id = world.body(body).unwrap().motion_id;
    assert!(world.set_body_motion_type(body, MotionType::Keyframed));
    assert!(world.body(body).unwrap().is_keyframed());
    assert!(!world.body(body).unwrap().is_dynamic());
    assert_eq!(
        world.motion(motion_id).unwrap().motion_type,
        MotionType::Keyframed
    );
    assert!(world.set_body_motion_type(body, MotionType::Dynamic));
    assert!(world.body(body).unwrap().is_dynamic());
    assert_eq!(world.body(body).unwrap().motion_id, motion_id);

    let static_body = world.create_body(&BodyCinfo::new(sphere_shape(0.5)));
    assert!(!world.set_body_motion_type(static_body, MotionType::Dynamic));
    assert!(!world.set_body_motion_type(body, MotionType::Static));
    assert!(!world.set_body_motion_type(BodyId::invalid(), MotionType::Keyframed));
}

#[test]
fn destroy_body_releases_motion_slot() {
    let mut world = World::new(WorldCinfo::new());
    let dynamic_id = world.create_body(&dynamic_cinfo(1.0));
    let motion_id = world.body(dynamic_id).unwrap().motion_id;
    assert!(world.destroy_body(dynamic_id));
    assert!(world.body(dynamic_id).is_none());
    assert!(world.motion(motion_id).is_none());
    assert_eq!(world.body_count(), 0);

    assert!(!world.destroy_body(dynamic_id), "double destroy fails");
    assert!(!world.destroy_body(BodyId::invalid()));
}

#[test]
fn gravity_can_be_changed() {
    let mut world = World::new(WorldCinfo::new());
    assert_eq!(world.gravity(), Vec4::from_xyz(0.0, -9.81, 0.0));
    world.set_gravity(Vec4::from_xyz(0.0, 1.0, 0.0));
    assert_eq!(world.gravity(), Vec4::from_xyz(0.0, 1.0, 0.0));
}

#[test]
fn stats_track_bodies_and_motions() {
    let world = World::new(WorldCinfo::new());
    assert_eq!(
        world.stats(),
        WorldStats {
            body_count: 0,
            motion_count: 0,
            step_count: 0,
            last_manifold_count: 0,
            last_contact_count: 0,
            last_island_count: 0,
            sleeping_body_count: 0,
        }
    );
}

#[test]
fn world_is_send_sync_with_pool() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<World>();
}

#[test]
fn parallel_contact_collection_matches_single_threaded() {
    let world = parallel_scene();
    let single = world.collect_contacts();
    assert!(!single.is_empty(), "scene must generate contacts");
    for threads in [1, 2, 4, 8] {
        assert_eq!(
            world.collect_contacts_parallel(threads),
            single,
            "parallel narrow phase differs at {threads} threads"
        );
    }
}

#[test]
fn step_with_threads_matches_single_threaded() {
    let mut single = parallel_scene();
    let mut parallel = parallel_scene();
    for step in 0..120 {
        single.step(1.0 / 60.0);
        parallel.step_with_threads(1.0 / 60.0, 4);
        assert_eq!(
            single.last_manifold_count(),
            parallel.last_manifold_count(),
            "manifold count differs at step {step}"
        );
        assert_eq!(
            single.last_contact_count(),
            parallel.last_contact_count(),
            "contact count differs at step {step}"
        );
    }
    assert_eq!(single.snapshot(), parallel.snapshot());
}

// Joint constraint tests.

#[test]
fn ball_socket_pendulum_hangs_under_gravity() {
    let mut world = World::new(WorldCinfo::new().with_solver_settings(0.2, 0.0, 16));
    let anchor = Vec4::from_xyz(0.0, 10.0, 0.0);
    let anchor_body = world.create_body(&BodyCinfo::new(sphere_shape(0.1)).with_position(anchor));
    let bob = world.create_body(
        &BodyCinfo::new(sphere_shape(0.5))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(anchor + Vec4::from_xyz(2.0, 0.0, 0.0)),
    );
    // Spheres carry no inverse inertia by default (Phase 8 decision); give
    // the bob rotational response so the pendulum can swing.
    let bob_motion = world.body(bob).unwrap().motion_id;
    world.motion_mut(bob_motion).unwrap().inverse_inertia = Vec4::splat(0.5);
    let id = world.create_ball_socket_constraint(&BallAndSocketCinfo::new(
        anchor_body,
        bob,
        Vec4::X,
        -Vec4::X,
    ));
    assert!(id.is_valid());
    assert_eq!(world.constraint_count(), 1);

    // The joint is frictionless, so the pendulum keeps swinging; the test
    // verifies the constraint holds the world pivots coincident and that
    // the bob swings below the anchor.
    let pivot_a_world = Vec4::from_xyz(anchor.x, anchor.y, anchor.z) + Vec4::X;
    let mut max_pivot_error = 0.0f32;
    let mut min_height_below_anchor = 0.0f32;
    for _ in 0..240 {
        world.step(1.0 / 60.0);
        let pivot_b_world = world.body_transform(bob).unwrap().transform_point(-Vec4::X);
        max_pivot_error = max_pivot_error.max((pivot_b_world - pivot_a_world).length3());
        let delta = world.body_position(bob).unwrap() - anchor;
        min_height_below_anchor = min_height_below_anchor.min(delta.y);
    }
    assert!(
        max_pivot_error < 0.4,
        "pivots drifted apart by {}",
        max_pivot_error
    );
    assert!(
        min_height_below_anchor < -0.8,
        "bob never swung below the anchor (min dy {})",
        min_height_below_anchor
    );
}

#[test]
fn invalid_bodies_reject_constraints() {
    let mut world = World::new(WorldCinfo::new());
    let body = world.create_body(&dynamic_cinfo(0.5));
    let id = world.create_ball_socket_constraint(&BallAndSocketCinfo::new(
        BodyId::invalid(),
        body,
        Vec4::ZERO,
        Vec4::ZERO,
    ));
    assert_eq!(id, ConstraintId::INVALID);
    assert_eq!(world.constraint_count(), 0);
}

#[test]
fn destroy_constraint_and_body_cleanup() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let a = world.create_body(&dynamic_cinfo(0.5));
    let b = world.create_body(&dynamic_cinfo(0.5));
    let id =
        world.create_ball_socket_constraint(&BallAndSocketCinfo::new(a, b, Vec4::ZERO, Vec4::ZERO));
    assert!(id.is_valid());
    assert!(world.set_constraint_enabled(id, false));
    assert!(world.set_constraint_enabled(id, true));
    assert!(world.constraint(id).is_some());

    assert!(world.destroy_constraint(id));
    assert!(!world.destroy_constraint(id), "double destroy fails");
    assert!(world.constraint(id).is_none());
    assert_eq!(world.constraint_count(), 0);

    let id =
        world.create_ball_socket_constraint(&BallAndSocketCinfo::new(a, b, Vec4::ZERO, Vec4::ZERO));
    assert!(id.is_valid());
    assert!(world.destroy_body(b));
    assert!(world.constraint(id).is_none(), "joint dies with its body");
    assert_eq!(world.constraint_count(), 0);
}

#[test]
fn fixed_joint_rigid_pair_moves_together() {
    let mut world = World::new(WorldCinfo::new());
    let a = world.create_body(
        &BodyCinfo::new(sphere_shape(0.5))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(0.0, 5.0, 0.0)),
    );
    let b = world.create_body(
        &BodyCinfo::new(sphere_shape(0.5))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(2.0, 5.0, 0.0)),
    );
    world.create_fixed_constraint(&FixedCinfo::between_bodies(
        a,
        b,
        Vec4::from_xyz(1.0, 5.0, 0.0),
        &world.body_transform(a).unwrap(),
        &world.body_transform(b).unwrap(),
    ));

    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }

    let position_a = world.body_position(a).unwrap();
    let position_b = world.body_position(b).unwrap();
    let separation = (position_b - position_a).length3();
    assert!(
        (separation - 2.0).abs() < 0.3,
        "fixed pair separation {}",
        separation
    );
    // Both fall together under gravity.
    assert!(position_a.y < 5.0 - 1.0);
}

#[test]
fn hinge_joint_spins_about_the_axis() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let hub = world.create_body(&BodyCinfo::new(sphere_shape(0.5)).with_position(Vec4::ZERO));
    let arm = world.create_body(
        &BodyCinfo::new(sphere_shape(0.5))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(2.0, 0.0, 0.0)),
    );
    let arm_motion = world.body(arm).unwrap().motion_id;
    world.motion_mut(arm_motion).unwrap().inverse_inertia = Vec4::splat(0.5);
    // Hinge about Z at the hub center: the arm can only rotate in-plane.
    world.create_hinge_constraint(&HingeCinfo::new(
        hub,
        arm,
        Vec4::X,
        -Vec4::X,
        Vec4::Z,
        Vec4::Z,
    ));
    world.set_body_angular_velocity(arm, Vec4::from_xyz(0.0, 5.0, 0.0));

    // The hinge removes rotation about Y, so after several steps the arm
    // stays near the hub instead of flying away as a free body would.
    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }
    let arm_position = world.body_position(arm).unwrap();
    let distance = (arm_position - Vec4::ZERO).length3();
    assert!(distance < 4.0, "arm distance {}", distance);
}

fn hinged_arm(world: &mut World) -> (BodyId, BodyId, ConstraintId) {
    let hub = world.create_body(&BodyCinfo::new(sphere_shape(0.5)).with_position(Vec4::ZERO));
    let arm = world.create_body(
        &BodyCinfo::new(sphere_shape(0.5))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(2.0, 0.0, 0.0)),
    );
    let arm_motion = world.body(arm).unwrap().motion_id;
    world.motion_mut(arm_motion).unwrap().inverse_inertia = Vec4::splat(0.5);
    let id = world.create_hinge_constraint(&HingeCinfo::new(
        hub,
        arm,
        Vec4::ZERO,
        Vec4::from_xyz(-2.0, 0.0, 0.0),
        Vec4::Z,
        Vec4::Z,
    ));
    assert!(id.is_valid());
    (hub, arm, id)
}

/// World-space hinge angle between the identity-frame twist axis `+X`
/// mapped through both body rotations, about `+Z`.
fn current_hinge_angle(world: &World, hub: BodyId, arm: BodyId) -> f32 {
    let transform_a = world.body_transform(hub).unwrap();
    let transform_b = world.body_transform(arm).unwrap();
    hinge_angle(
        Vec4::Z,
        Vec4::Z,
        rotate_glam(&transform_a.rotation, Vec4::X),
        rotate_glam(&transform_b.rotation, Vec4::X),
    )
}

#[test]
fn hinge_limits_drive_the_angle_back_into_range() {
    let mut world = World::new(
        WorldCinfo::new()
            .with_gravity(Vec4::ZERO)
            .with_solver_settings(0.2, 0.0, 16),
    );
    let (_, arm, id) = hinged_arm(&mut world);
    // Start the arm 0.4 rad past the upper bound of ±0.2.
    world.set_body_transform(
        arm,
        Transform::from_quat(
            Quat::from_axis_angle_sdk(Vec4::Z, 0.6),
            Vec4::from_xyz(2.0, 0.0, 0.0),
        ),
    );
    let limits = HingeLimitsCinfo::new(-0.2, 0.2);
    assert!(world.set_hinge_limits(id, Some(limits)));

    let hub = hinged_arm_hub(&world);
    let initial = current_hinge_angle(&world, hub, arm);
    let mut min_angle = initial;
    for _ in 0..60 {
        world.step(1.0 / 60.0);
        let angle = current_hinge_angle(&world, hub, arm);
        min_angle = min_angle.min(angle);
    }
    let final_angle = current_hinge_angle(&world, hub, arm);
    assert!(
        final_angle < initial - 0.1,
        "angle did not return toward the bound: {} -> {}",
        initial,
        final_angle
    );
    assert!(
        min_angle >= limits.min_angle - 0.05,
        "limit pushed far through the lower bound: {}",
        min_angle
    );
}

fn hinged_arm_hub(world: &World) -> BodyId {
    world.bodies().next().unwrap().id
}

#[test]
fn hinge_motor_drives_constant_spin() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let (_, arm, id) = hinged_arm(&mut world);
    assert!(world.set_hinge_motor(
        id,
        Some(HingeMotorCinfo::Velocity(HingeVelocityMotorCinfo::new(
            2.0, 10.0
        )))
    ));

    for _ in 0..60 {
        world.step(1.0 / 60.0);
    }
    let angular = world.body_angular_velocity(arm).unwrap();
    assert!(
        (angular.z - 2.0).abs() < 0.2,
        "wz {} must track the motor target",
        angular.z
    );
    // The arm pivots about the hinge point, so it must stay near the hub.
    let distance = (world.body_position(arm).unwrap() - Vec4::ZERO).length3();
    assert!(distance < 4.0, "arm distance {}", distance);
}

#[test]
fn set_hinge_limits_and_motor_validate_ids() {
    let mut world = World::new(WorldCinfo::new());
    let (hub, arm, id) = hinged_arm(&mut world);
    let ball_socket = world.create_ball_socket_constraint(&BallAndSocketCinfo::new(
        hub,
        arm,
        Vec4::ZERO,
        Vec4::ZERO,
    ));

    let limits = HingeLimitsCinfo::new(-0.2, 0.2);
    assert!(world.set_hinge_limits(id, Some(limits)));
    assert!(world.set_hinge_motor(
        id,
        Some(HingeMotorCinfo::Velocity(HingeVelocityMotorCinfo::new(
            1.0, 5.0
        )))
    ));
    assert!(world.set_hinge_limits(id, None));
    assert!(world.set_hinge_motor(id, None));

    // Non-hinge and invalid IDs are rejected.
    assert!(!world.set_hinge_limits(ball_socket, Some(limits)));
    assert!(!world.set_hinge_motor(ball_socket, None));
    assert!(!world.set_hinge_limits(ConstraintId::INVALID, None));
}

/// World-space twist axis of a body for ragdoll tests (`+X` local).
fn world_twist_axis(world: &World, body: BodyId) -> Vec4 {
    world
        .body_transform(body)
        .expect("live body")
        .rotation
        .rotate_sdk(Vec4::X)
}

#[test]
fn ragdoll_cone_limit_holds_the_swing_angle() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let parent = world.create_body(&BodyCinfo::new(sphere_shape(0.5)));
    let child = world.create_body(
        &BodyCinfo::new(sphere_shape(0.5))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0),
    );
    // Give the child real angular inertia so the cone row can act.
    let motion_id = world.body(child).unwrap().motion_id;
    world.motion_mut(motion_id).unwrap().inverse_inertia = Vec4::splat(0.5);

    let id = world.create_ragdoll_constraint(
        &RagdollCinfo::new(
            child,
            parent,
            Vec4::ZERO,
            Vec4::ZERO,
            Vec4::X,
            Vec4::X,
            Vec4::Z,
            Vec4::Z,
        )
        .with_limits(0.2, -0.1, 0.1),
    );
    assert!(id.is_valid());

    // Start the child outside the cone: 0.5 rad vs a 0.2 rad limit.
    world.set_body_transform(
        child,
        Transform::from_quat(Quat::from_axis_angle_sdk(Vec4::Z, 0.5), Vec4::ZERO),
    );

    let initial = world_twist_axis(&world, child).dot3(world_twist_axis(&world, parent));
    for _ in 0..180 {
        world.step(1.0 / 60.0);
    }
    let final_angle = world_twist_axis(&world, child)
        .dot3(world_twist_axis(&world, parent))
        .clamp(-1.0, 1.0)
        .acos();
    assert!(
        final_angle < 0.35,
        "swing must come back into the cone: initial cos {initial}, final {final_angle}"
    );
}

#[test]
fn ragdoll_chain_is_deterministic() {
    let build = || {
        let mut world = World::new(WorldCinfo::new());
        let root = world.create_body(
            &BodyCinfo::new(sphere_shape(0.5)).with_position(Vec4::from_xyz(0.0, 10.0, 0.0)),
        );
        let mut previous = root;
        for index in 1..4 {
            let body = world.create_body(
                &BodyCinfo::new(sphere_shape(0.5))
                    .with_motion_type(MotionType::Dynamic)
                    .with_mass(1.0)
                    .with_position(Vec4::from_xyz(0.0, 10.0, index as f32)),
            );
            let motion_id = world.body(body).unwrap().motion_id;
            world.motion_mut(motion_id).unwrap().inverse_inertia = Vec4::splat(0.5);
            world.create_ragdoll_constraint(
                &RagdollCinfo::new(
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
        world
    };
    let mut first = build();
    let mut second = build();
    for _ in 0..180 {
        first.step(1.0 / 60.0);
        second.step(1.0 / 60.0);
    }
    assert_eq!(first.snapshot(), second.snapshot());
}

#[test]
fn prismatic_joint_allows_only_slider_travel() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let parent = world.create_body(&BodyCinfo::new(sphere_shape(0.5)));
    let slider = world.create_body(
        &BodyCinfo::new(sphere_shape(0.5))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0),
    );
    let transform_a = world.body_transform(slider).unwrap();
    let transform_b = world.body_transform(parent).unwrap();
    let id = world.create_prismatic_constraint(
        &PrismaticCinfo::between_bodies(
            slider,
            parent,
            Vec4::ZERO,
            &transform_a,
            &transform_b,
            Vec4::X,
        )
        .with_limits(-5.0, 5.0),
    );
    assert!(id.is_valid());
    // Keep the overlapping bodies out of the contact pipeline so the test
    // isolates the slider rows.
    assert!(world.set_constraint_collisions_enabled(id, false));
    world.set_body_linear_velocity(slider, Vec4::from_xyz(2.0, 1.0, 0.0));

    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }
    let position = world.body_position(slider).unwrap();
    assert!(position.x > 1.0, "slider must travel: {position:?}");
    assert!(
        position.y.abs() < 0.15,
        "slider must not drift in y: {position:?}"
    );
    assert!(
        position.z.abs() < 0.15,
        "slider must not drift in z: {position:?}"
    );
}

#[test]
fn prismatic_limits_stop_the_travel() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let parent = world.create_body(&BodyCinfo::new(sphere_shape(0.5)));
    let slider = world.create_body(
        &BodyCinfo::new(sphere_shape(0.5))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0),
    );
    let transform_a = world.body_transform(slider).unwrap();
    let transform_b = world.body_transform(parent).unwrap();
    let id = world.create_prismatic_constraint(
        &PrismaticCinfo::between_bodies(
            slider,
            parent,
            Vec4::ZERO,
            &transform_a,
            &transform_b,
            Vec4::X,
        )
        .with_limits(-0.5, 0.5),
    );
    assert!(id.is_valid());
    assert!(world.set_constraint_collisions_enabled(id, false));
    world.set_body_linear_velocity(slider, Vec4::X * 5.0);
    for _ in 0..180 {
        world.step(1.0 / 60.0);
    }
    let x = world.body_position(slider).unwrap().x;
    assert!(x <= 0.8, "slider must stop at the limit: x {x}");
    assert!(
        world.body_linear_velocity(slider).unwrap().x.abs() < 0.2,
        "slider must stop: {:?}",
        world.body_linear_velocity(slider)
    );
}

#[test]
fn spring_holds_the_pivot_distance() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let anchor = world.create_body(
        &BodyCinfo::new(sphere_shape(0.5)).with_position(Vec4::from_xyz(0.0, 2.0, 0.0)),
    );
    let bob = world.create_body(
        &BodyCinfo::new(sphere_shape(0.5))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0),
    );
    let id =
        world.create_spring_constraint(&SpringCinfo::new(bob, anchor, Vec4::ZERO, Vec4::ZERO, 1.0));
    assert!(id.is_valid());
    for _ in 0..240 {
        world.step(1.0 / 60.0);
    }
    let distance = (world.body_position(bob).unwrap() - Vec4::from_xyz(0.0, 2.0, 0.0)).length3();
    assert!(
        (distance - 1.0).abs() < 0.35,
        "spring distance {distance} must stay near 1.0"
    );
}

#[test]
fn point_to_plane_keeps_the_pivot_on_the_plane() {
    let mut world = World::new(WorldCinfo::new());
    let plane_body = world.create_body(&BodyCinfo::new(sphere_shape(0.5)));
    let body = world.create_body(
        &BodyCinfo::new(sphere_shape(0.5))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(0.0, 1.0, 0.0)),
    );
    let id = world.create_point_to_plane_constraint(&PointToPlaneCinfo::new(
        body,
        plane_body,
        Vec4::from_xyz(0.0, -1.0, 0.0),
        Vec4::ZERO,
        Vec4::Y,
    ));
    assert!(id.is_valid());
    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }
    let y = world.body_position(body).unwrap().y;
    assert!(
        (y - 1.0).abs() < 0.25,
        "pivoted body must hang at y≈1 (pivot on the plane): y {y}"
    );
}

#[test]
fn joint_collision_suppression_filters_contacts() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let a = world.create_body(
        &BodyCinfo::new(sphere_shape(1.0))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0),
    );
    let b = world.create_body(
        &BodyCinfo::new(sphere_shape(1.0))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(1.5, 0.0, 0.0)),
    );
    let id =
        world.create_ball_socket_constraint(&BallAndSocketCinfo::new(a, b, Vec4::ZERO, Vec4::ZERO));
    assert!(
        !world.collect_contacts().is_empty(),
        "the overlapping bodies generate contacts by default"
    );

    assert!(world.set_constraint_collisions_enabled(id, false));
    assert!(!world.constraint_collisions_enabled(id).unwrap());
    assert!(
        world.collect_contacts().is_empty(),
        "overlapping jointed bodies must not generate contacts"
    );

    assert!(world.set_constraint_collisions_enabled(id, true));
    assert!(
        !world.collect_contacts().is_empty(),
        "re-enabling collisions must restore the contact"
    );
}

#[test]
fn constraints_of_body_lists_attached_joints() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let a = world.create_body(&BodyCinfo::new(sphere_shape(0.5)));
    let b = world.create_body(
        &BodyCinfo::new(sphere_shape(0.5))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0),
    );
    let c = world.create_body(
        &BodyCinfo::new(sphere_shape(0.5))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(2.0, 0.0, 0.0)),
    );
    let first =
        world.create_ball_socket_constraint(&BallAndSocketCinfo::new(a, b, Vec4::ZERO, Vec4::ZERO));
    let second =
        world.create_spring_constraint(&SpringCinfo::new(b, c, Vec4::ZERO, Vec4::ZERO, 1.0));
    let attached: Vec<_> = world.constraints_of_body(b).map(|(id, _)| id).collect();
    assert_eq!(attached, vec![first, second]);
    assert_eq!(world.constraints_of_body(a).count(), 1);
    assert_eq!(world.constraints_of_body(c).count(), 1);
    assert!(!world.set_ragdoll_limits(first, 0.3, -0.1, 0.1));
    assert!(!world.set_prismatic_limits(first, -1.0, 1.0));
}

#[test]
fn islands_split_bodies_on_a_shared_ground() {
    let mut world = World::new(WorldCinfo::new());
    let ground = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(10.0, 0.5, 10.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    let left = world.create_body(&dynamic_cinfo(0.5).with_position(Vec4::from_xyz(-3.0, 0.5, 0.0)));
    let right = world.create_body(&dynamic_cinfo(0.5).with_position(Vec4::from_xyz(3.0, 0.5, 0.0)));

    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }

    assert_eq!(world.last_island_count(), 2);
    assert_eq!(world.stats().last_island_count, 2);
    let islands = world.islands();
    for island in islands {
        assert_eq!(island.dynamic_bodies, 1);
        assert!(island.contacts >= 1, "island without contacts");
        assert_eq!(island.joints, 0);
        assert!(
            island.bodies.contains(&ground),
            "the shared ground is listed in every island it touches"
        );
    }
    // Island order is by lowest dynamic body, so the negative-X sphere's
    // island comes first and body lists are ascending.
    assert_eq!(islands[0].bodies, vec![ground, left]);
    assert_eq!(islands[1].bodies, vec![ground, right]);
}

#[test]
fn contact_chain_forms_one_island() {
    let mut world = World::new(WorldCinfo::new());
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(4.0, 0.5, 4.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::splat(0.5)))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(0.0, 0.6, 0.0)),
    );
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::splat(0.5)))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(0.0, 1.7, 0.0)),
    );

    for _ in 0..180 {
        world.step(1.0 / 60.0);
    }
    assert_eq!(world.last_island_count(), 1);
    let island = &world.islands()[0];
    assert_eq!(island.dynamic_bodies, 2);
    assert!(island.contacts >= 2);
}

#[test]
fn contact_cache_is_pruned_when_bodies_disappear() {
    let mut world = World::new(WorldCinfo::new());
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(3.0, 0.5, 3.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    let sphere =
        world.create_body(&dynamic_cinfo(0.5).with_position(Vec4::from_xyz(0.0, 2.0, 0.0)));

    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }
    assert!(world.contact_cache.len() > 0, "no warm-start rows cached");

    assert!(world.destroy_body(sphere));
    world.step(1.0 / 60.0);
    assert_eq!(world.contact_cache.len(), 0);
    assert_eq!(world.last_island_count(), 0);

    world.clear_contact_cache();
    assert_eq!(world.contact_cache.len(), 0);
}

#[test]
fn warm_starting_can_be_disabled() {
    let mut world = World::new(WorldCinfo::new().with_warm_starting(false));
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(3.0, 0.5, 3.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    world.create_body(&dynamic_cinfo(0.5).with_position(Vec4::from_xyz(0.0, 2.0, 0.0)));
    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }
    assert!(world.last_contact_count() > 0);
    assert!(world.last_island_count() > 0);
    assert_eq!(world.contact_cache.len(), 0);
}

// Joint warm starting and hinge/prismatic motors.

#[test]
fn joint_warm_start_impulses_persist_in_slots() {
    let mut world = World::new(WorldCinfo::new());
    let a = world.create_body(&dynamic_cinfo(0.5));
    let b = world.create_body(&dynamic_cinfo(0.5));
    let id =
        world.create_ball_socket_constraint(&BallAndSocketCinfo::new(a, b, Vec4::ZERO, Vec4::ZERO));
    let slot = id.as_constraint_index().value() as usize;

    // The overlapping pair is pushed apart by the joint rows, so rows
    // accumulate impulses.
    world.step(1.0 / 60.0);
    world.step(1.0 / 60.0);
    assert!(
        world.joints[slot]
            .as_ref()
            .unwrap()
            .impulses
            .rows
            .iter()
            .any(|&row| row != 0.0),
        "joint rows must keep their accumulated impulses in the slot"
    );

    // Destroying the constraint drops the slot with its impulse cache.
    assert!(world.destroy_constraint(id));
    assert!(world.joints[slot].is_none());
}

#[test]
fn disabling_a_constraint_clears_its_warm_start_impulses() {
    let mut world = World::new(WorldCinfo::new());
    let a = world.create_body(&dynamic_cinfo(0.5));
    let b = world.create_body(&dynamic_cinfo(0.5));
    let id =
        world.create_ball_socket_constraint(&BallAndSocketCinfo::new(a, b, Vec4::ZERO, Vec4::ZERO));
    let slot = id.as_constraint_index().value() as usize;
    world.step(1.0 / 60.0);
    world.step(1.0 / 60.0);

    assert!(world.set_constraint_enabled(id, false));
    assert_eq!(
        world.joints[slot].as_ref().unwrap().impulses,
        crate::phys_solver::JointImpulse::default(),
        "disabling must clear the warm-start impulses"
    );
    assert!(world.set_constraint_enabled(id, true));
}

#[test]
fn hinge_position_motor_drives_the_arm_to_the_target_angle() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let (_, arm, id) = hinged_arm(&mut world);
    assert!(world.set_hinge_motor(
        id,
        Some(HingeMotorCinfo::Position(HingePositionMotorCinfo::new(
            1.0, 0.15, 20.0
        )))
    ));

    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }
    let angle = current_hinge_angle(&world, hinged_arm_hub(&world), arm);
    assert!(
        (angle - 1.0).abs() < 0.25,
        "angle {angle} must converge to the motor target 1.0"
    );
}

#[test]
fn hinge_spring_motor_oscillates_and_settles() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let (_, arm, id) = hinged_arm(&mut world);
    assert!(world.set_hinge_motor(
        id,
        Some(HingeMotorCinfo::Spring(HingeSpringMotorCinfo::new(
            0.5, 8.0, 2.0, 50.0
        )))
    ));

    let mut max_deviation = 0.0f32;
    for _ in 0..240 {
        world.step(1.0 / 60.0);
        let angle = current_hinge_angle(&world, hinged_arm_hub(&world), arm);
        max_deviation = max_deviation.max((angle - 0.5).abs());
    }
    let angle = current_hinge_angle(&world, hinged_arm_hub(&world), arm);
    assert!(
        (angle - 0.5).abs() < 0.25,
        "spring must settle near the rest angle: {angle}"
    );
    assert!(
        max_deviation <= 0.5 + 1e-3,
        "spring motion must stay bounded: {max_deviation}"
    );
}

#[test]
fn prismatic_position_motor_drives_the_slider_to_the_target() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let parent = world.create_body(&BodyCinfo::new(sphere_shape(0.5)));
    let slider = world.create_body(
        &BodyCinfo::new(sphere_shape(0.5))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::ZERO),
    );
    let id = world.create_prismatic_constraint(&PrismaticCinfo::between_bodies(
        slider,
        parent,
        Vec4::ZERO,
        &world.body_transform(slider).unwrap(),
        &world.body_transform(parent).unwrap(),
        Vec4::X,
    ));
    assert!(world.set_constraint_collisions_enabled(id, false));
    assert!(world.set_prismatic_motor(
        id,
        Some(PrismaticMotorCinfo::Position(
            PrismaticPositionMotorCinfo::new(2.0, 0.2, 20.0)
        ))
    ));

    for _ in 0..180 {
        world.step(1.0 / 60.0);
    }
    let x = world.body_position(slider).unwrap().x;
    assert!(
        (x - 2.0).abs() < 0.35,
        "slider x {x} must converge to the motor target 2.0"
    );
    assert!(
        world.body_position(slider).unwrap().y.abs() < 0.15,
        "slider must not drift off the axis"
    );
}

#[test]
fn prismatic_spring_motor_pulls_the_slider_to_the_rest_length() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let parent = world.create_body(&BodyCinfo::new(sphere_shape(0.5)));
    let slider = world.create_body(
        &BodyCinfo::new(sphere_shape(0.5))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::ZERO),
    );
    let id = world.create_prismatic_constraint(&PrismaticCinfo::between_bodies(
        slider,
        parent,
        Vec4::ZERO,
        &world.body_transform(slider).unwrap(),
        &world.body_transform(parent).unwrap(),
        Vec4::X,
    ));
    assert!(world.set_constraint_collisions_enabled(id, false));
    assert!(world.set_prismatic_motor(
        id,
        Some(PrismaticMotorCinfo::Spring(PrismaticSpringMotorCinfo::new(
            0.0, 20.0, 4.0, 50.0
        )))
    ));

    // `between_bodies` binds the current pose (translation 0), so the
    // slider must be offset after creation to give the spring a
    // compressed start.
    world.set_body_transform(
        slider,
        Transform::from_quat(Quat::IDENTITY, Vec4::from_xyz(-2.0, 0.0, 0.0)),
    );

    for _ in 0..300 {
        world.step(1.0 / 60.0);
    }
    let x = world.body_position(slider).unwrap().x;
    assert!(
        x.abs() < 0.35,
        "spring must settle near the rest translation: x {x}"
    );
}

#[test]
fn joint_motors_are_bitwise_deterministic() {
    let run = || {
        let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
        let (_, arm, id) = hinged_arm(&mut world);
        world.set_hinge_motor(
            id,
            Some(HingeMotorCinfo::Spring(HingeSpringMotorCinfo::new(
                0.5, 8.0, 2.0, 50.0,
            ))),
        );
        world.set_body_transform(
            arm,
            Transform::from_quat(
                Quat::from_axis_angle_sdk(Vec4::Z, 0.3),
                Vec4::from_xyz(2.0, 0.0, 0.0),
            ),
        );
        for _ in 0..120 {
            world.step(1.0 / 60.0);
        }
        world.snapshot()
    };
    assert_eq!(run(), run());
}

#[test]
fn joint_warm_starting_is_bitwise_deterministic() {
    let run = || {
        let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
        let a = world.create_body(
            &BodyCinfo::new(sphere_shape(0.5))
                .with_motion_type(MotionType::Dynamic)
                .with_mass(1.0)
                .with_position(Vec4::from_xyz(0.0, 4.0, 0.0))
                .with_linear_velocity(Vec4::from_xyz(1.0, 0.0, 0.0)),
        );
        let b = world.create_body(
            &BodyCinfo::new(sphere_shape(0.5))
                .with_motion_type(MotionType::Dynamic)
                .with_mass(1.0)
                .with_position(Vec4::from_xyz(1.0, 4.0, 0.0)),
        );
        world.create_fixed_constraint(&FixedCinfo::between_bodies(
            a,
            b,
            Vec4::from_xyz(0.5, 4.0, 0.0),
            &world.body_transform(a).unwrap(),
            &world.body_transform(b).unwrap(),
        ));
        for _ in 0..120 {
            world.step(1.0 / 60.0);
        }
        world.snapshot()
    };
    assert_eq!(run(), run());
}

// Island sleeping (deactivation subset).

fn sleeping_world() -> World {
    World::new(
        WorldCinfo::new()
            .with_sleeping(true)
            .with_sleeping_settings(0.2, 0.1, 0.1),
    )
}

#[test]
fn quiet_island_falls_asleep_and_skips_narrow_phase() {
    let mut world = sleeping_world();
    let ground = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(3.0, 0.5, 3.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    let ball = world.create_body(&dynamic_cinfo(0.5).with_position(Vec4::from_xyz(0.0, 0.5, 0.0)));

    for _ in 0..30 {
        world.step(1.0 / 60.0);
    }

    assert_eq!(world.body_is_sleeping(ball), Some(true));
    assert_eq!(world.body_is_sleeping(ground), Some(false));
    assert_eq!(world.stats().sleeping_body_count, 1);
    // Frozen state: zero velocity, no narrow phase against the ground.
    assert_eq!(
        world.body_linear_velocity(ball),
        Some(Vec4::ZERO),
        "sleeping motions must be zeroed"
    );
    assert_eq!(world.last_contact_count(), 0);
    assert!(world.collect_contacts().is_empty());
    assert_eq!(world.last_island_count(), 0);
    // The pose is frozen (no integration), so body states are stable.
    let before = world.snapshot();
    world.step(1.0 / 60.0);
    assert_eq!(world.snapshot().bodies, before.bodies);
}

#[test]
fn falling_body_wakes_a_sleeping_island() {
    let mut world = sleeping_world();
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(3.0, 0.5, 3.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    let resting =
        world.create_body(&dynamic_cinfo(0.5).with_position(Vec4::from_xyz(0.0, 0.5, 0.0)));
    for _ in 0..30 {
        world.step(1.0 / 60.0);
    }
    assert_eq!(world.body_is_sleeping(resting), Some(true));

    // Drop an active ball onto the sleeping island: the contact with an
    // awake body must wake it.
    world.create_body(&dynamic_cinfo(0.5).with_position(Vec4::from_xyz(0.0, 2.5, 0.0)));
    for _ in 0..30 {
        world.step(1.0 / 60.0);
        if !world.body_is_sleeping(resting).unwrap() {
            break;
        }
    }
    assert_eq!(world.body_is_sleeping(resting), Some(false));
    assert!(world.last_contact_count() > 0);
    // The woken island is solveable again, so both balls rest on the ground.
    let x = world.body_position(resting).unwrap();
    assert!(
        x.y > 0.0 && x.y < 0.75,
        "woken ball must stay on ground: {x:?}"
    );
}

#[test]
fn wake_body_covers_the_joint_graph() {
    let mut world = World::new(
        WorldCinfo::new()
            .with_gravity(Vec4::ZERO)
            .with_sleeping(true)
            .with_sleeping_settings(0.1, 0.1, 0.1),
    );
    let a = world.create_body(&dynamic_cinfo(0.5));
    let b = world.create_body(&dynamic_cinfo(0.5));
    world.create_ball_socket_constraint(&BallAndSocketCinfo::new(a, b, Vec4::ZERO, Vec4::ZERO));
    for _ in 0..12 {
        world.step(1.0 / 60.0);
    }
    assert_eq!(world.body_is_sleeping(a), Some(true));
    assert_eq!(world.body_is_sleeping(b), Some(true));

    assert!(world.wake_body(a));
    assert_eq!(world.body_is_sleeping(a), Some(false));
    assert_eq!(
        world.body_is_sleeping(b),
        Some(false),
        "jointed partner wakes too"
    );
    assert!(!world.wake_body(BodyId::invalid()));
}

#[test]
fn setting_velocity_or_transform_wakes_the_body() {
    let mut world = sleeping_world();
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(3.0, 0.5, 3.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    let ball = world.create_body(&dynamic_cinfo(0.5).with_position(Vec4::from_xyz(0.0, 0.5, 0.0)));
    for _ in 0..30 {
        world.step(1.0 / 60.0);
    }
    assert_eq!(world.body_is_sleeping(ball), Some(true));

    assert!(world.set_body_linear_velocity(ball, Vec4::X));
    assert_eq!(world.body_is_sleeping(ball), Some(false));

    // Sleep again, then teleport.
    for _ in 0..30 {
        world.step(1.0 / 60.0);
    }
    assert_eq!(world.body_is_sleeping(ball), Some(true));
    assert!(world.set_body_position(ball, Vec4::from_xyz(0.0, 3.0, 0.0)));
    assert_eq!(world.body_is_sleeping(ball), Some(false));
}

#[test]
fn keyframed_partner_keeps_an_island_awake() {
    let mut world = World::new(
        WorldCinfo::new()
            .with_gravity(Vec4::ZERO)
            .with_sleeping(true)
            .with_sleeping_settings(0.1, 0.1, 0.1),
    );
    let anchor = world.create_body(&BodyCinfo::new(sphere_shape(0.5)));
    let pendulum =
        world.create_body(&dynamic_cinfo(0.5).with_position(Vec4::from_xyz(0.0, 2.0, 0.0)));
    world.create_ball_socket_constraint(&BallAndSocketCinfo::new(
        pendulum,
        anchor,
        Vec4::ZERO,
        Vec4::ZERO,
    ));
    for _ in 0..60 {
        world.step(1.0 / 60.0);
    }
    assert_eq!(
        world.body_is_sleeping(pendulum),
        Some(false),
        "a joint to a keyframed body must keep the island awake"
    );
}

// Wheel joints (suspension + driven axle).

/// A chassis box resting on two sphere wheels via wheel joints.
///
/// Returns `(chassis, [front, rear], [front_id, rear_id])`.
fn wheeled_cart(world: &mut World) -> (BodyId, [BodyId; 2], [ConstraintId; 2]) {
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(10.0, 0.5, 10.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    let chassis = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(1.0, 0.25, 0.5)))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(2.0)
            .with_position(Vec4::from_xyz(0.0, 1.0, 0.0)),
    );
    let mut wheels = [BodyId::invalid(); 2];
    let mut ids = [ConstraintId::INVALID; 2];
    for (index, x) in [0.7, -0.7].into_iter().enumerate() {
        let wheel = world.create_body(
            &BodyCinfo::new(sphere_shape(0.3))
                .with_motion_type(MotionType::Dynamic)
                .with_mass(0.2)
                .with_position(Vec4::from_xyz(x, 0.3, 0.0)),
        );
        let motion_id = world.body(wheel).unwrap().motion_id;
        world.motion_mut(motion_id).unwrap().inverse_inertia = Vec4::splat(0.05);
        // Hardpoint under the chassis bottom (y = 0.75 in chassis-local
        // space: 1.0 - 0.25), suspension axis down, wheel center 0.45
        // below the hardpoint at setup.
        let mut info = WheelCinfo::new(
            wheel,
            chassis,
            Vec4::ZERO,
            Vec4::from_xyz(x, -0.25, 0.0),
            Vec4::from_xyz(0.0, -1.0, 0.0),
            Vec4::X,
            Vec4::Z,
        )
        .with_suspension(WheelSuspensionCinfo::new(0.45, 120.0, 8.0, 50.0))
        .with_travel(0.25, 0.65);
        info.axle_b = Vec4::X;
        ids[index] = world.create_wheel_constraint(&info);
        wheels[index] = wheel;
    }
    (chassis, wheels, ids)
}

#[test]
fn wheel_suspension_supports_the_chassis_on_the_ground() {
    let mut world = World::new(WorldCinfo::new());
    let (chassis, wheels, ids) = wheeled_cart(&mut world);
    for id in ids {
        assert!(id.is_valid());
        assert!(matches!(world.constraint(id), Some(WorldJoint::Wheel(_))));
    }
    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }
    let chassis_y = world.body_position(chassis).unwrap().y;
    assert!(
        chassis_y > 0.5 && chassis_y < 1.5,
        "chassis must settle on its suspension: y {chassis_y}"
    );
    for wheel in wheels {
        let position = world.body_position(wheel).unwrap();
        assert!(
            position.y > 0.0 && position.y < 0.9,
            "wheel must stay under the hardpoint: {position:?}"
        );
    }
}

#[test]
fn wheel_drive_propels_the_chassis_forward() {
    let mut world = World::new(WorldCinfo::new());
    let (chassis, _, ids) = wheeled_cart(&mut world);
    for id in ids {
        assert!(world.set_wheel_drive(id, Some(WheelDriveCinfo::new(20.0, 2.0))));
    }
    for _ in 0..120 {
        world.step(1.0 / 60.0);
    }
    let position = world.body_position(chassis).unwrap();
    // The axles point along X, so the cart drives along +Z for a positive
    // spin velocity (contact-point friction pushes it forward).
    assert!(
        position.z > 0.5,
        "driven wheels must move the chassis forward: {position:?}"
    );
    assert!(
        position.y > 0.0 && position.y < 1.6,
        "chassis must stay above the ground: {position:?}"
    );
}

#[test]
fn wheel_api_validates_ids_and_clears_suspension() {
    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let (chassis, _, ids) = wheeled_cart(&mut world);
    let id = ids[0];
    assert!(world.set_steering_angle(id, 0.2));
    assert!(world.set_wheel_suspension(id, None));
    assert!(world.set_wheel_drive(id, None));
    assert!(!world.set_steering_angle(ConstraintId::INVALID, 0.2));
    assert!(world.body_position(chassis).is_some());

    // Joint type lookups stay in sync.
    assert_eq!(world.constraints_of_body(chassis).count(), 2);
    assert!(matches!(world.constraint(id), Some(WorldJoint::Wheel(_))));
}

#[test]
fn trigger_bodies_emit_enter_and_exit_from_aabb_overlaps() {
    use crate::phys_world::events::TriggerStatus;

    let mut world = World::new(WorldCinfo::new().with_gravity(Vec4::ZERO));
    let trigger =
        world.create_body(&BodyCinfo::new(box_shape(Vec4::splat(1.0))).with_position(Vec4::ZERO));
    let other = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::splat(0.5))).with_position(Vec4::from_xyz(0.5, 0.0, 0.0)),
    );
    assert!(world.set_body_trigger(trigger, true));
    assert!(world.is_body_trigger(trigger));
    assert!(!world.is_body_trigger(other));

    let log = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&log);
    let connection = world.subscribe_trigger_events(move |event| {
        sink.lock().unwrap().push(event.status);
    });

    world.step(0.0);
    assert_eq!(*log.lock().unwrap(), vec![TriggerStatus::Entered]);
    world.set_body_position(other, Vec4::from_xyz(8.0, 0.0, 0.0));
    world.step(0.0);
    assert_eq!(
        *log.lock().unwrap(),
        vec![TriggerStatus::Entered, TriggerStatus::Exited]
    );
    assert!(world.unsubscribe_trigger_event(connection));
    world.set_body_position(other, Vec4::from_xyz(0.5, 0.0, 0.0));
    world.step(0.0);
    assert_eq!(log.lock().unwrap().len(), 2);
}

struct DropContacts;
impl ContactModifier for DropContacts {
    fn modify(&self, _: &mut EditableContact) -> ContactEditAction {
        ContactEditAction::Drop
    }
}

struct SetFriction(f32);
impl ContactModifier for SetFriction {
    fn modify(&self, contact: &mut EditableContact) -> ContactEditAction {
        contact.friction = self.0;
        ContactEditAction::Keep
    }
}

#[test]
fn contact_modifier_drops_points_and_post_collide_reports_them() {
    let mut world = World::new(WorldCinfo::new());
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(10.0, 0.5, 10.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    world.create_body(&dynamic_cinfo(0.5).with_position(Vec4::from_xyz(0.0, 0.5, 0.0)));

    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    world.subscribe_post_collide(move |event| {
        sink.lock()
            .unwrap()
            .push((event.points.len(), event.dropped_point_count));
    });
    let id = world.register_contact_modifier(Arc::new(DropContacts));
    for _ in 0..20 {
        world.step(1.0 / 60.0);
    }
    assert_eq!(world.stats().last_contact_count, 0);
    assert!(
        seen.lock()
            .unwrap()
            .iter()
            .any(|&(retained, dropped)| retained == 0 && dropped > 0)
    );
    assert!(world.unregister_contact_modifier(id));
    assert_eq!(world.contact_modifier_count(), 0);
}

#[test]
fn contact_modifier_edits_friction_seen_by_post_collide() {
    let mut world = World::new(WorldCinfo::new());
    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(10.0, 0.5, 10.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    world.create_body(&dynamic_cinfo(0.5).with_position(Vec4::from_xyz(0.0, 0.5, 0.0)));

    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    world.subscribe_post_collide(move |event| {
        for point in &event.points {
            sink.lock().unwrap().push(point.friction);
        }
    });
    let id = world.register_contact_modifier(Arc::new(SetFriction(0.9)));
    for _ in 0..8 {
        world.step(1.0 / 60.0);
    }
    assert!(seen.lock().unwrap().contains(&0.9));
    world.clear_contact_modifiers();
    assert!(!world.contact_modifiers.unregister(id));
}

#[test]
fn explicit_trigger_transitions_merge_into_updated_only_when_enabled() {
    use crate::phys_world::events::TriggerStatus;

    let mut world = World::new(WorldCinfo::new().with_raise_trigger_updated_events(true));
    let a = world.create_body(&BodyCinfo::new(box_shape(Vec4::splat(0.5))));
    let b = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::splat(0.5))).with_position(Vec4::from_xyz(8.0, 0.0, 0.0)),
    );
    let log = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&log);
    world.subscribe_trigger_events(move |event| {
        sink.lock().unwrap().push(event.status);
    });

    assert!(world.record_trigger_transition(a, b, true));
    assert!(world.record_trigger_transition(b, a, false));
    world.step(0.0);
    assert_eq!(*log.lock().unwrap(), vec![TriggerStatus::Updated]);
    assert!(!world.record_trigger_transition(BodyId::INVALID, b, true));
}

fn cached_contact_state_for_pair(world: &World, a: BodyId, b: BodyId) -> CachedContactState {
    for (body_a, body_b) in [(a, b), (b, a)] {
        for local_point_b in [
            Vec4::from_xyz(-0.25, 0.5, -0.25),
            Vec4::from_xyz(0.25, 0.5, -0.25),
            Vec4::from_xyz(-0.25, 0.5, 0.25),
            Vec4::from_xyz(0.25, 0.5, 0.25),
            Vec4::from_xyz(-0.25, -0.25, -0.25),
            Vec4::from_xyz(0.25, -0.25, -0.25),
            Vec4::from_xyz(-0.25, -0.25, 0.25),
            Vec4::from_xyz(0.25, -0.25, 0.25),
        ] {
            for normal in [Vec4::Y, -Vec4::Y] {
                let state = world.contact_cache.match_state(ContactKey {
                    body_a,
                    body_b,
                    local_point_b,
                    normal,
                });
                if state.impulse.normal > 0.0 {
                    return state;
                }
            }
        }
    }
    panic!("no cached contact found for pair ({a:?}, {b:?})");
}

#[test]
fn cached_friction_fraction_is_continuous_and_recovers() {
    let mut library = MaterialLibrary::new();
    let low_dynamic = Material::DEFAULT
        .with_dynamic_friction(0.05)
        .with_static_friction(0.05)
        .with_friction_combine_policy(CombinePolicy::Min);
    library.set(MaterialId::PRESET_DEFAULT, low_dynamic);
    library.set(MaterialId::new(5), low_dynamic.with_static_friction(0.9));

    let mut world = World::new(WorldCinfo::new());
    world.set_material_library(library);
    let ground = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(3.0, 0.5, 3.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    let slider = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::splat(0.25)))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(0.0, 0.25, 0.0))
            .with_material(MaterialId::new(5)),
    );

    let step = 1.0 / 60.0;
    for _ in 0..2 {
        world.step(step);
    }
    assert_eq!(
        cached_contact_state_for_pair(&world, ground, slider).friction_fraction,
        1.0
    );

    // A sustained slide saturates the box cone, so only part of the static
    // extra friction is carried into the next step.
    world.set_body_linear_velocity(slider, Vec4::from_xyz(1.0, 0.0, 0.0));
    world.step(step);
    let sliding = cached_contact_state_for_pair(&world, ground, slider).friction_fraction;
    assert!(
        sliding > 0.0 && sliding < 1.0,
        "continuous fraction {sliding}"
    );

    world.set_body_linear_velocity(slider, Vec4::ZERO);
    world.step(step);
    assert_eq!(
        cached_contact_state_for_pair(&world, ground, slider).friction_fraction,
        1.0
    );
}
