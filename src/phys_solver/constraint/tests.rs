use super::*;
use crate::base_math::{quat_mul, Quat, QuatExt, Vec4, Vec4Ext};
use crate::phys_solver::solver::{Solver, SolverBody, SolverSettings};

fn dynamic_body(position: Vec4, velocity: Vec4) -> SolverBody {
    SolverBody::new(1.0, Vec4::splat(0.5), position, velocity, Vec4::ZERO)
}

fn static_body(position: Vec4) -> SolverBody {
    SolverBody::static_body(position)
}

#[test]
fn ball_socket_pulls_pivots_together() {
    let mut bodies = vec![
        dynamic_body(Vec4::ZERO, Vec4::ZERO),
        static_body(Vec4::from_xyz(0.0, 2.0, 0.0)),
    ];
    let joint = JointConstraint::BallAndSocket(BallAndSocketJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::from_xyz(0.0, 1.0, 0.0),
        pivot_b: Vec4::from_xyz(0.0, 3.0, 0.0),
    });
    let stats = Solver::default().solve_joints(&mut bodies, &[joint], 1.0 / 60.0);
    assert_eq!(stats.joints, 1);
    assert_eq!(stats.iterations, 4);
    // A's pivot (0,1,0) lies below B's pivot (0,3,0), and B is static, so
    // A must gain upward velocity to close the gap.
    assert!(
        bodies[0].linear_velocity.y > 0.9,
        "vy {}",
        bodies[0].linear_velocity.y
    );
    assert_eq!(bodies[1].linear_velocity, Vec4::ZERO);
}

#[test]
fn ball_socket_equalizes_pivot_velocities() {
    let mut bodies = vec![
        dynamic_body(Vec4::ZERO, Vec4::from_xyz(0.0, 0.0, 0.0)),
        dynamic_body(Vec4::from_xyz(4.0, 0.0, 0.0), Vec4::from_xyz(2.0, 0.0, 0.0)),
    ];
    let pivot = Vec4::from_xyz(2.0, 0.0, 0.0);
    let joint = JointConstraint::BallAndSocket(BallAndSocketJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: pivot,
        pivot_b: pivot,
    });
    Solver::default().solve_joints(&mut bodies, &[joint], 1.0 / 60.0);
    let relative = bodies[0].velocity_at(pivot) - bodies[1].velocity_at(pivot);
    assert!(
        relative.length3() < 1e-2,
        "relative velocity {}",
        relative.length3()
    );
}

#[test]
fn hinge_zeroes_perpendicular_spin_when_aligned() {
    let mut bodies = vec![
        SolverBody::new(
            1.0,
            Vec4::splat(0.5),
            Vec4::ZERO,
            Vec4::ZERO,
            Vec4::from_xyz(0.0, 0.0, 1.0),
        ),
        SolverBody::static_body(Vec4::ZERO),
    ];
    let joint = JointConstraint::Hinge(HingeJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::ZERO,
        axis_a: Vec4::X,
        axis_b: Vec4::X,
        angle: 0.0,
        limits: None,
        motor: None,
    });
    Solver::default().solve_joints(&mut bodies, &[joint], 1.0 / 60.0);
    // With aligned axes there is no drift, so the out-of-plane spin about
    // Z must be driven to zero.
    assert!(
        bodies[0].angular_velocity.z.abs() < 1e-2,
        "wz {}",
        bodies[0].angular_velocity.z
    );
}

#[test]
fn hinge_bias_rotates_axis_toward_the_target() {
    let mut bodies = vec![
        SolverBody::new(1.0, Vec4::splat(0.5), Vec4::ZERO, Vec4::ZERO, Vec4::ZERO),
        SolverBody::static_body(Vec4::ZERO),
    ];
    // axis_a = +X, axis_b points towards -Y: rotating A about -Z aligns
    // the axes, so the drift bias must produce negative wz.
    let joint = JointConstraint::Hinge(HingeJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::ZERO,
        axis_a: Vec4::X,
        axis_b: Vec4::from_xyz(
            core::f32::consts::FRAC_1_SQRT_2,
            -core::f32::consts::FRAC_1_SQRT_2,
            0.0,
        ),
        angle: 0.0,
        limits: None,
        motor: None,
    });
    Solver::default().solve_joints(&mut bodies, &[joint], 1.0 / 60.0);
    assert!(
        bodies[0].angular_velocity.z < 0.0,
        "wz {}",
        bodies[0].angular_velocity.z
    );
}

#[test]
fn fixed_joint_zeroes_relative_angular_velocity() {
    let mut bodies = vec![
        SolverBody::new(
            1.0,
            Vec4::splat(0.5),
            Vec4::ZERO,
            Vec4::ZERO,
            Vec4::from_xyz(1.0, 2.0, 3.0),
        ),
        SolverBody::new(
            1.0,
            Vec4::splat(0.5),
            Vec4::ZERO,
            Vec4::ZERO,
            Vec4::from_xyz(-1.0, 1.0, 0.0),
        ),
    ];
    let joint = JointConstraint::Fixed(FixedJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::ZERO,
        orientation_error: Vec4::ZERO,
    });
    Solver::default().solve_joints(&mut bodies, &[joint], 1.0 / 60.0);
    let relative = bodies[0].angular_velocity - bodies[1].angular_velocity;
    assert!(
        relative.length3() < 1e-2,
        "relative angular velocity {}",
        relative.length3()
    );
}

#[test]
fn fixed_joint_bias_drives_toward_bound_orientation() {
    let mut bodies = vec![
        SolverBody::new(1.0, Vec4::splat(0.5), Vec4::ZERO, Vec4::ZERO, Vec4::ZERO),
        SolverBody::static_body(Vec4::ZERO),
    ];
    let joint = JointConstraint::Fixed(FixedJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::ZERO,
        orientation_error: Vec4::from_xyz(0.0, 0.1, 0.0),
    });
    Solver::default().solve_joints(&mut bodies, &[joint], 1.0 / 60.0);
    assert!(
        bodies[0].angular_velocity.y > 0.0,
        "wy {}",
        bodies[0].angular_velocity.y
    );
}

#[test]
fn invalid_body_indices_are_skipped() {
    let mut bodies = vec![dynamic_body(Vec4::ZERO, Vec4::X)];
    let joint = JointConstraint::BallAndSocket(BallAndSocketJoint {
        body_a: 0,
        body_b: 99,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::ZERO,
    });
    Solver::default().solve_joints(&mut bodies, &[joint], 1.0 / 60.0);
    assert_eq!(bodies[0].linear_velocity, Vec4::X);
}

#[test]
fn joints_are_processed_in_slice_order() {
    // Two identical joints on the same bodies must give the same result
    // regardless of how many times they repeat (idempotent converged state).
    let mut bodies = vec![
        dynamic_body(Vec4::ZERO, Vec4::from_xyz(0.0, 0.0, 0.0)),
        dynamic_body(Vec4::from_xyz(0.0, 1.0, 0.0), Vec4::ZERO),
    ];
    let joint = JointConstraint::BallAndSocket(BallAndSocketJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::ZERO,
    });
    Solver::default().solve_joints(&mut bodies, &[joint, joint], 1.0 / 60.0);
    let relative = bodies[0].velocity_at(Vec4::ZERO) - bodies[1].velocity_at(Vec4::ZERO);
    assert!(relative.length3() < 1e-2);
}

#[test]
fn joint_subset_only_solves_listed_joints() {
    let mut bodies = vec![
        dynamic_body(Vec4::ZERO, Vec4::X),
        dynamic_body(Vec4::ZERO, Vec4::ZERO),
        dynamic_body(Vec4::from_xyz(5.0, 0.0, 0.0), Vec4::X),
        dynamic_body(Vec4::from_xyz(5.0, 0.0, 0.0), Vec4::ZERO),
    ];
    let joint = |body_a, body_b| {
        JointConstraint::BallAndSocket(BallAndSocketJoint {
            body_a,
            body_b,
            pivot_a: Vec4::ZERO,
            pivot_b: Vec4::ZERO,
        })
    };
    let joints = [joint(0, 1), joint(2, 3)];
    Solver::default().solve_joints_subset(&mut bodies, &joints, &[1], 1.0 / 60.0);

    // Island 0 is not in the subset and stays untouched.
    assert_eq!(bodies[0].linear_velocity, Vec4::X);
    assert_eq!(bodies[1].linear_velocity, Vec4::ZERO);
    // Island 1 had its relative velocity removed.
    let relative = (bodies[2].linear_velocity - bodies[3].linear_velocity).length3();
    assert!(relative < 1e-2, "relative velocity {relative}");
}

#[test]
fn quaternion_composes_for_error_mapping() {
    // Sanity check used by the world: rotating A by q_e restores R0.
    let q_a = Quat::from_axis_angle(glam::Vec3::Z, 0.2);
    let r0 = Quat::from_axis_angle(glam::Vec3::X, 0.1);
    let q_b = quat_mul(q_a, r0);
    let r_rel = quat_mul(q_a.inverse(), q_b);
    let q_e = quat_mul(r_rel, r0.inverse());
    assert!(
        q_e.x.abs() <= 1e-5
            && q_e.y.abs() <= 1e-5
            && q_e.z.abs() <= 1e-5
            && (q_e.w - 1.0).abs() <= 1e-5,
        "q_e {q_e:?}"
    );
}

fn hinge_joint() -> HingeJoint {
    HingeJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::ZERO,
        axis_a: Vec4::X,
        axis_b: Vec4::X,
        angle: 0.0,
        limits: None,
        motor: None,
    }
}

fn hinge_pair(spun: Vec4) -> Vec<SolverBody> {
    vec![
        SolverBody::new(1.0, Vec4::splat(0.5), Vec4::ZERO, Vec4::ZERO, spun),
        SolverBody::static_body(Vec4::ZERO),
    ]
}

#[test]
fn hinge_limit_upper_bound_pushes_velocity_back() {
    // Angle 0.5 rad is past max 0.2. B is static, so the restoring
    // relative velocity of B w.r.t. A (negative) requires body A to spin
    // positively about the axis.
    let mut bodies = hinge_pair(Vec4::ZERO);
    let mut joint = hinge_joint();
    joint.angle = 0.5;
    joint.limits = Some(HingeLimits {
        min_angle: -0.2,
        max_angle: 0.2,
    });
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Hinge(joint)], 1.0 / 60.0);
    assert!(
        bodies[0].angular_velocity.x > 0.0,
        "wx {}",
        bodies[0].angular_velocity.x
    );
}

#[test]
fn hinge_limit_lower_bound_pushes_velocity_forward() {
    let mut bodies = hinge_pair(Vec4::ZERO);
    let mut joint = hinge_joint();
    joint.angle = -0.5;
    joint.limits = Some(HingeLimits {
        min_angle: -0.2,
        max_angle: 0.2,
    });
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Hinge(joint)], 1.0 / 60.0);
    assert!(
        bodies[0].angular_velocity.x < 0.0,
        "wx {}",
        bodies[0].angular_velocity.x
    );
}

#[test]
fn hinge_limit_inside_range_applies_nothing() {
    let mut bodies = hinge_pair(Vec4::X);
    let mut joint = hinge_joint();
    joint.angle = 0.1;
    joint.limits = Some(HingeLimits {
        min_angle: -0.2,
        max_angle: 0.2,
    });
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Hinge(joint)], 1.0 / 60.0);
    assert_eq!(bodies[0].angular_velocity, Vec4::X);
}

#[test]
fn hinge_limit_does_not_push_past_the_bound() {
    // Already returning fast (relative velocity of B w.r.t. A well below
    // the bias target): the unilateral limit must not slow it down or
    // accelerate it outward.
    let mut bodies = hinge_pair(Vec4::from_xyz(6.0, 0.0, 0.0));
    let mut joint = hinge_joint();
    joint.angle = 0.5;
    joint.limits = Some(HingeLimits {
        min_angle: -0.2,
        max_angle: 0.2,
    });
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Hinge(joint)], 1.0 / 60.0);
    assert!(
        bodies[0].angular_velocity.x >= 6.0,
        "wx {}",
        bodies[0].angular_velocity.x
    );
}

#[test]
fn hinge_motor_drives_toward_target_velocity() {
    // B is static, so driving B relative to A toward +2 spins A at -2.
    let mut bodies = hinge_pair(Vec4::ZERO);
    let mut joint = hinge_joint();
    joint.motor = Some(HingeMotor::Velocity {
        target_velocity: 2.0,
        max_impulse: 10.0,
    });
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Hinge(joint)], 1.0 / 60.0);
    assert!(
        bodies[0].angular_velocity.x < -1.0,
        "wx {}",
        bodies[0].angular_velocity.x
    );
}

#[test]
fn hinge_motor_impulse_is_clamped() {
    // Huge target but a tiny max impulse: the applied velocity change is
    // bounded by max_impulse * inverse_inertia (x component: 0.5).
    let mut bodies = hinge_pair(Vec4::ZERO);
    let mut joint = hinge_joint();
    joint.motor = Some(HingeMotor::Velocity {
        target_velocity: 1000.0,
        max_impulse: 0.1,
    });
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Hinge(joint)], 1.0 / 60.0);
    let wx = bodies[0].angular_velocity.x;
    assert!(
        (wx + 0.05).abs() < 1e-4,
        "wx {} must equal impulse*inverse_inertia",
        wx
    );
}

#[test]
fn hinge_motor_zero_when_at_target() {
    // A spinning at -2 makes the relative velocity of B w.r.t. A equal
    // the target, so the motor must not apply anything.
    let mut bodies = hinge_pair(Vec4::from_xyz(-2.0, 0.0, 0.0));
    let mut joint = hinge_joint();
    joint.motor = Some(HingeMotor::Velocity {
        target_velocity: 2.0,
        max_impulse: 10.0,
    });
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Hinge(joint)], 1.0 / 60.0);
    assert_eq!(bodies[0].angular_velocity, Vec4::from_xyz(-2.0, 0.0, 0.0));
}

#[test]
fn hinge_limit_and_motor_cooperate_deterministically() {
    let build = || {
        let bodies = hinge_pair(Vec4::ZERO);
        let mut joint = hinge_joint();
        joint.angle = 0.5;
        joint.limits = Some(HingeLimits {
            min_angle: -0.2,
            max_angle: 0.2,
        });
        joint.motor = Some(HingeMotor::Velocity {
            target_velocity: 10.0,
            max_impulse: 1.0,
        });
        (bodies, joint)
    };
    let (mut a, joint) = build();
    let (mut b, joint2) = build();
    Solver::default().solve_joints(&mut a, &[JointConstraint::Hinge(joint)], 1.0 / 60.0);
    Solver::default().solve_joints(&mut b, &[JointConstraint::Hinge(joint2)], 1.0 / 60.0);
    assert_eq!(a, b);
}

fn ragdoll_joint() -> RagdollJoint {
    RagdollJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::ZERO,
        twist_axis_a: Vec4::X,
        twist_axis_b: Vec4::X,
        plane_axis_b: Vec4::Y,
        swing_angle: 0.0,
        cone_angle: core::f32::consts::FRAC_PI_4,
        twist_angle: 0.0,
        twist_min: -0.2,
        twist_max: 0.2,
        plane_enabled: false,
        plane_angle: 0.0,
        plane_min: -0.025,
        plane_max: 0.025,
    }
}

#[test]
fn ragdoll_cone_limit_pushes_the_swing_back() {
    // twist_b is rotated +0.6 rad about Z from twist_a (+X), past the
    // 0.3 rad cone; rotating A about +Z reduces the swing angle.
    let mut bodies = vec![
        SolverBody::new(1.0, Vec4::splat(0.5), Vec4::ZERO, Vec4::ZERO, Vec4::ZERO),
        SolverBody::static_body(Vec4::ZERO),
    ];
    let mut joint = ragdoll_joint();
    joint.swing_angle = 0.6;
    joint.cone_angle = 0.3;
    joint.twist_axis_b = Vec4::from_xyz(0.6f32.cos(), 0.6f32.sin(), 0.0);
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Ragdoll(joint)], 1.0 / 60.0);
    assert!(
        bodies[0].angular_velocity.z > 0.0,
        "wz {}",
        bodies[0].angular_velocity.z
    );
}

#[test]
fn ragdoll_cone_limit_does_nothing_inside_the_cone() {
    let mut bodies = vec![
        SolverBody::new(1.0, Vec4::splat(0.5), Vec4::ZERO, Vec4::ZERO, Vec4::Z),
        SolverBody::static_body(Vec4::ZERO),
    ];
    let mut joint = ragdoll_joint();
    joint.swing_angle = 0.1;
    joint.cone_angle = 0.3;
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Ragdoll(joint)], 1.0 / 60.0);
    assert!(
        (bodies[0].angular_velocity.z - 1.0).abs() < 1e-6,
        "wz {}",
        bodies[0].angular_velocity.z
    );
}

#[test]
fn ragdoll_twist_limit_pushes_the_twist_back() {
    let mut bodies = vec![
        SolverBody::new(1.0, Vec4::splat(0.5), Vec4::ZERO, Vec4::ZERO, Vec4::ZERO),
        SolverBody::static_body(Vec4::ZERO),
    ];
    let mut joint = ragdoll_joint();
    joint.twist_angle = 0.5;
    joint.twist_max = 0.2;
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Ragdoll(joint)], 1.0 / 60.0);
    assert!(
        bodies[0].angular_velocity.x > 0.0,
        "wx {}",
        bodies[0].angular_velocity.x
    );
}

#[test]
fn prismatic_blocks_perpendicular_translation_only() {
    let mut bodies = vec![
        SolverBody::new(
            1.0,
            Vec4::splat(0.5),
            Vec4::ZERO,
            Vec4::from_xyz(2.0, 2.0, 3.0),
            Vec4::ZERO,
        ),
        SolverBody::static_body(Vec4::ZERO),
    ];
    let joint = PrismaticJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::ZERO,
        axis_a: Vec4::X,
        axis_b: Vec4::X,
        orientation_error: Vec4::ZERO,
        translation: 0.0,
        min_translation: -1.0,
        max_translation: 1.0,
        motor: None,
    };
    Solver::default().solve_joints(
        &mut bodies,
        &[JointConstraint::Prismatic(joint)],
        1.0 / 60.0,
    );
    assert!(
        (bodies[0].linear_velocity.x - 2.0).abs() < 1e-3,
        "vx {}",
        bodies[0].linear_velocity.x
    );
    assert!(bodies[0].linear_velocity.y.abs() < 1e-3);
    assert!(bodies[0].linear_velocity.z.abs() < 1e-3);
}

#[test]
fn prismatic_limit_stops_outward_translation() {
    // Past the upper bound while still moving outward: the limit row must
    // reverse the slider velocity.
    let mut bodies = vec![
        SolverBody::new(1.0, Vec4::splat(0.5), Vec4::ZERO, Vec4::X * 3.0, Vec4::ZERO),
        SolverBody::static_body(Vec4::ZERO),
    ];
    let joint = PrismaticJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::ZERO,
        axis_a: Vec4::X,
        axis_b: Vec4::X,
        orientation_error: Vec4::ZERO,
        translation: 0.5,
        min_translation: -0.2,
        max_translation: 0.2,
        motor: None,
    };
    Solver::default().solve_joints(
        &mut bodies,
        &[JointConstraint::Prismatic(joint)],
        1.0 / 60.0,
    );
    assert!(
        bodies[0].linear_velocity.x < 0.0,
        "vx {}",
        bodies[0].linear_velocity.x
    );
}

#[test]
fn prismatic_locks_relative_rotation() {
    let mut bodies = vec![
        SolverBody::new(
            1.0,
            Vec4::splat(0.5),
            Vec4::ZERO,
            Vec4::ZERO,
            Vec4::from_xyz(1.0, 2.0, 3.0),
        ),
        SolverBody::new(
            1.0,
            Vec4::splat(0.5),
            Vec4::ZERO,
            Vec4::ZERO,
            Vec4::from_xyz(-1.0, 1.0, 0.0),
        ),
    ];
    let joint = PrismaticJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::ZERO,
        axis_a: Vec4::X,
        axis_b: Vec4::X,
        orientation_error: Vec4::ZERO,
        translation: 0.0,
        min_translation: -1.0,
        max_translation: 1.0,
        motor: None,
    };
    Solver::default().solve_joints(
        &mut bodies,
        &[JointConstraint::Prismatic(joint)],
        1.0 / 60.0,
    );
    let relative = bodies[0].angular_velocity - bodies[1].angular_velocity;
    assert!(
        relative.length3() < 1e-2,
        "relative angular velocity {}",
        relative.length3()
    );
}

#[test]
fn spring_pulls_stretched_pivots_together() {
    let mut bodies = vec![
        SolverBody::new(1.0, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO),
        SolverBody::static_body(Vec4::from_xyz(0.0, 2.0, 0.0)),
    ];
    let joint = SpringJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::from_xyz(0.0, 2.0, 0.0),
        rest_length: 1.0,
    };
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Spring(joint)], 1.0 / 60.0);
    assert!(
        bodies[0].linear_velocity.y > 0.0,
        "vy {}",
        bodies[0].linear_velocity.y
    );
}

#[test]
fn spring_pushes_compressed_pivots_apart() {
    let mut bodies = vec![
        SolverBody::new(1.0, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO),
        SolverBody::static_body(Vec4::from_xyz(0.0, 0.5, 0.0)),
    ];
    let joint = SpringJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::from_xyz(0.0, 0.5, 0.0),
        rest_length: 1.0,
    };
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Spring(joint)], 1.0 / 60.0);
    assert!(
        bodies[0].linear_velocity.y < 0.0,
        "vy {}",
        bodies[0].linear_velocity.y
    );
}

#[test]
fn point_to_plane_equality_drives_the_pivot_onto_the_plane() {
    let mut bodies = vec![
        SolverBody::new(1.0, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO),
        SolverBody::static_body(Vec4::ZERO),
    ];
    let joint = PointToPlaneJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::from_xyz(0.0, 1.0, 0.0),
        pivot_b: Vec4::ZERO,
        plane_normal: Vec4::Y,
        min_distance: 0.0,
        max_distance: 0.0,
    };
    Solver::default().solve_joints(
        &mut bodies,
        &[JointConstraint::PointToPlane(joint)],
        1.0 / 60.0,
    );
    assert!(
        bodies[0].linear_velocity.y < 0.0,
        "vy {}",
        bodies[0].linear_velocity.y
    );
}

#[test]
fn point_to_plane_limits_leave_the_range_alone() {
    let mut bodies = vec![
        SolverBody::new(1.0, Vec4::ZERO, Vec4::ZERO, Vec4::X, Vec4::ZERO),
        SolverBody::static_body(Vec4::ZERO),
    ];
    let joint = PointToPlaneJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::from_xyz(0.0, 0.1, 0.0),
        pivot_b: Vec4::ZERO,
        plane_normal: Vec4::Y,
        min_distance: 0.0,
        max_distance: 0.3,
    };
    Solver::default().solve_joints(
        &mut bodies,
        &[JointConstraint::PointToPlane(joint)],
        1.0 / 60.0,
    );
    assert_eq!(bodies[0].linear_velocity, Vec4::X);
}

#[test]
fn point_to_plane_unilateral_pushes_back_outside_the_range() {
    let mut bodies = vec![
        SolverBody::new(1.0, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO),
        SolverBody::static_body(Vec4::ZERO),
    ];
    let joint = PointToPlaneJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::from_xyz(0.0, -0.5, 0.0),
        pivot_b: Vec4::ZERO,
        plane_normal: Vec4::Y,
        min_distance: 0.0,
        max_distance: 0.3,
    };
    Solver::default().solve_joints(
        &mut bodies,
        &[JointConstraint::PointToPlane(joint)],
        1.0 / 60.0,
    );
    assert!(
        bodies[0].linear_velocity.y > 0.0,
        "vy {}",
        bodies[0].linear_velocity.y
    );
}

#[test]
fn new_joint_variants_are_deterministic_and_skip_bad_indices() {
    fn body_pair() -> Vec<SolverBody> {
        vec![
            SolverBody::new(1.0, Vec4::splat(0.5), Vec4::ZERO, Vec4::X, Vec4::Z),
            SolverBody::new(
                1.0,
                Vec4::splat(0.5),
                Vec4::from_xyz(1.0, 0.0, 0.0),
                -Vec4::X,
                Vec4::ZERO,
            ),
        ]
    }
    fn joint_set() -> Vec<JointConstraint> {
        vec![
            JointConstraint::Ragdoll(ragdoll_joint()),
            JointConstraint::Prismatic(PrismaticJoint {
                body_a: 0,
                body_b: 1,
                pivot_a: Vec4::ZERO,
                pivot_b: Vec4::ZERO,
                axis_a: Vec4::X,
                axis_b: Vec4::X,
                orientation_error: Vec4::ZERO,
                translation: 0.1,
                min_translation: -0.2,
                max_translation: 0.2,
                motor: None,
            }),
            JointConstraint::Spring(SpringJoint {
                body_a: 0,
                body_b: 1,
                pivot_a: Vec4::ZERO,
                pivot_b: Vec4::from_xyz(1.0, 0.0, 0.0),
                rest_length: 0.5,
            }),
            JointConstraint::PointToPlane(PointToPlaneJoint {
                body_a: 0,
                body_b: 1,
                pivot_a: Vec4::ZERO,
                pivot_b: Vec4::ZERO,
                plane_normal: Vec4::Y,
                min_distance: 0.0,
                max_distance: 0.0,
            }),
        ]
    }
    let mut first = body_pair();
    let mut second = body_pair();
    Solver::default().solve_joints(&mut first, &joint_set(), 1.0 / 60.0);
    Solver::default().solve_joints(&mut second, &joint_set(), 1.0 / 60.0);
    assert_eq!(first, second);

    // Out-of-range body indices are skipped, leaving the input untouched.
    let mut single = vec![SolverBody::new(
        1.0,
        Vec4::ZERO,
        Vec4::ZERO,
        Vec4::X,
        Vec4::ZERO,
    )];
    let joint = JointConstraint::Spring(SpringJoint {
        body_a: 0,
        body_b: 99,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::ZERO,
        rest_length: 1.0,
    });
    Solver::default().solve_joints(&mut single, &[joint], 1.0 / 60.0);
    assert_eq!(single[0].linear_velocity, Vec4::X);
}

// Position / spring motors and joint warm starting.

#[test]
fn hinge_position_motor_drives_the_angle_toward_the_target() {
    // Angle 0.5 with target 0 and tau 0.1: the desired relative velocity is
    // -5 rad/s; B is static, so A must spin positively about the axis.
    let mut bodies = hinge_pair(Vec4::ZERO);
    let mut joint = hinge_joint();
    joint.angle = 0.5;
    joint.motor = Some(HingeMotor::Position {
        target_angle: 0.0,
        tau: 0.1,
        max_impulse: 10.0,
    });
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Hinge(joint)], 1.0 / 60.0);
    assert!(
        bodies[0].angular_velocity.x > 1.0,
        "wx {}",
        bodies[0].angular_velocity.x
    );
}

#[test]
fn hinge_position_motor_with_zero_tau_is_inert() {
    let mut bodies = hinge_pair(Vec4::ZERO);
    let mut joint = hinge_joint();
    joint.angle = 0.5;
    joint.motor = Some(HingeMotor::Position {
        target_angle: 0.0,
        tau: 0.0,
        max_impulse: 10.0,
    });
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Hinge(joint)], 1.0 / 60.0);
    assert_eq!(bodies[0].angular_velocity, Vec4::ZERO);
}

#[test]
fn hinge_spring_motor_pulls_the_angle_back() {
    let mut bodies = hinge_pair(Vec4::ZERO);
    let mut joint = hinge_joint();
    joint.angle = 0.5;
    joint.motor = Some(HingeMotor::Spring {
        target_angle: 0.0,
        stiffness: 10.0,
        damping: 2.0,
        max_impulse: 100.0,
    });
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Hinge(joint)], 1.0 / 60.0);
    let wx = bodies[0].angular_velocity.x;
    assert!(
        wx > 0.01 && wx < 0.1,
        "wx {wx} must be a small restoring kick"
    );
}

#[test]
fn hinge_spring_motor_impulse_is_clamped() {
    // Huge stiffness but a tiny impulse clamp: the velocity change is
    // bounded by max_impulse * inverse_inertia (0.01 * 0.5).
    let mut bodies = hinge_pair(Vec4::ZERO);
    let mut joint = hinge_joint();
    joint.angle = 0.5;
    joint.motor = Some(HingeMotor::Spring {
        target_angle: 0.0,
        stiffness: 1.0e6,
        damping: 0.0,
        max_impulse: 0.01,
    });
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Hinge(joint)], 1.0 / 60.0);
    let wx = bodies[0].angular_velocity.x;
    assert!((wx - 0.005).abs() < 1e-5, "wx {wx} must equal the clamp");
}

#[test]
fn prismatic_position_motor_drives_the_slider() {
    let mut bodies = vec![
        SolverBody::new(1.0, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO),
        SolverBody::static_body(Vec4::ZERO),
    ];
    let joint = PrismaticJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::ZERO,
        axis_a: Vec4::X,
        axis_b: Vec4::X,
        orientation_error: Vec4::ZERO,
        translation: 0.0,
        min_translation: f32::NEG_INFINITY,
        max_translation: f32::INFINITY,
        motor: Some(PrismaticMotor::Position {
            target_translation: 1.0,
            tau: 0.1,
            max_impulse: 100.0,
        }),
    };
    Solver::default().solve_joints(
        &mut bodies,
        &[JointConstraint::Prismatic(joint)],
        1.0 / 60.0,
    );
    assert!(
        bodies[0].linear_velocity.x > 5.0,
        "vx {}",
        bodies[0].linear_velocity.x
    );
    assert!(bodies[0].linear_velocity.y.abs() < 1e-9);
    assert!(bodies[0].linear_velocity.z.abs() < 1e-9);
}

#[test]
fn prismatic_spring_motor_pushes_a_compressed_slider_back() {
    let mut bodies = vec![
        SolverBody::new(1.0, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO),
        SolverBody::static_body(Vec4::ZERO),
    ];
    let joint = PrismaticJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::ZERO,
        pivot_b: Vec4::ZERO,
        axis_a: Vec4::X,
        axis_b: Vec4::X,
        orientation_error: Vec4::ZERO,
        translation: -0.5,
        min_translation: f32::NEG_INFINITY,
        max_translation: f32::INFINITY,
        motor: Some(PrismaticMotor::Spring {
            target_translation: 0.0,
            stiffness: 50.0,
            damping: 0.0,
            max_impulse: 100.0,
        }),
    };
    Solver::default().solve_joints(
        &mut bodies,
        &[JointConstraint::Prismatic(joint)],
        1.0 / 60.0,
    );
    assert!(
        bodies[0].linear_velocity.x > 0.2,
        "vx {}",
        bodies[0].linear_velocity.x
    );
}

fn separated_ball_socket() -> (Vec<SolverBody>, JointConstraint) {
    let bodies = vec![
        dynamic_body(Vec4::ZERO, Vec4::ZERO),
        static_body(Vec4::from_xyz(0.0, 2.0, 0.0)),
    ];
    let joint = JointConstraint::BallAndSocket(BallAndSocketJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: Vec4::from_xyz(0.0, 1.0, 0.0),
        pivot_b: Vec4::from_xyz(0.0, 3.0, 0.0),
    });
    (bodies, joint)
}

#[test]
fn joint_impulses_accumulate_for_warm_starting() {
    let (mut bodies, joint) = separated_ball_socket();
    let mut impulses = vec![JointImpulse::default(); 1];
    Solver::default().solve_joints_with_impulses(&mut bodies, &[joint], &mut impulses, 1.0 / 60.0);
    assert!(
        impulses[0].rows[0..3].iter().any(|&row| row != 0.0),
        "the linear rows must accumulate impulses"
    );
}

#[test]
fn joint_warm_starting_disabled_discards_impulses() {
    let (mut preloaded, joint) = separated_ball_socket();
    let (mut fresh, _joint2) = separated_ball_socket();
    let solver = Solver::new(SolverSettings {
        warm_starting: false,
        ..SolverSettings::default()
    });
    // Bogus incoming impulses must be discarded, so both runs produce the
    // same bodies and the same freshly accumulated impulses.
    let mut impulses = vec![JointImpulse {
        rows: [5.0; MAX_JOINT_ROWS],
    }];
    solver.solve_joints_with_impulses(&mut preloaded, &[joint], &mut impulses, 1.0 / 60.0);
    solver.solve_joints(&mut fresh, &[joint], 1.0 / 60.0);
    assert_eq!(preloaded, fresh);
    assert!(
        impulses[0].rows[0..3].iter().any(|&row| row != 0.0),
        "the cold solve still accumulates fresh impulses"
    );
}

#[test]
fn joint_warm_start_is_absorbed_by_exact_rows_and_stays_deterministic() {
    // The rows in this subset solve each row exactly, so replaying cached
    // impulses must be fully absorbed: identical final velocities and the
    // same converged row totals as a cold start, bit-exact across runs.
    let build = || {
        let bodies = vec![
            SolverBody::new(
                1.0,
                Vec4::splat(0.5),
                Vec4::ZERO,
                Vec4::from_xyz(0.0, 1.0, 0.0),
                Vec4::ZERO,
            ),
            SolverBody::new(
                1.0,
                Vec4::splat(0.5),
                Vec4::from_xyz(1.0, 2.0, 0.0),
                Vec4::from_xyz(1.0, 3.0, 0.0),
                Vec4::X,
            ),
        ];
        let joint = JointConstraint::BallAndSocket(BallAndSocketJoint {
            body_a: 0,
            body_b: 1,
            pivot_a: Vec4::from_xyz(0.0, 2.0, 0.0),
            pivot_b: Vec4::from_xyz(1.0, 3.0, 0.0),
        });
        (bodies, joint)
    };
    let solver = Solver::new(SolverSettings {
        iterations: 1,
        ..SolverSettings::default()
    });
    let (mut warm_a, joint) = build();
    let (mut warm_b, joint2) = build();
    let (mut cold, joint3) = build();

    // First solve accumulates rows into `impulses`.
    let mut impulses = vec![JointImpulse::default(); 1];
    solver.solve_joints_with_impulses(&mut warm_a, &[joint], &mut impulses, 1.0 / 60.0);
    let warm_rows = impulses[0];
    assert!(!warm_rows.is_zero());

    // Second run replays them; a cold run starts from zero rows.
    let mut impulses_b = vec![warm_rows; 1];
    solver.solve_joints_with_impulses(&mut warm_b, &[joint2], &mut impulses_b, 1.0 / 60.0);
    let mut cold_impulses = vec![JointImpulse::default(); 1];
    solver.solve_joints_with_impulses(&mut cold, &[joint3], &mut cold_impulses, 1.0 / 60.0);

    assert_eq!(warm_a, warm_b, "identical warm runs must be bit-exact");
    assert_eq!(warm_a, cold, "exact rows absorb the replayed impulses");
    assert_eq!(impulses_b[0], cold_impulses[0]);
}

#[test]
fn inactive_unilateral_rows_are_zeroed_and_not_warm_started() {
    // Hinge inside its limits with a bogus cached limit impulse: the row
    // must neither be replayed nor keep its stale value.
    let (mut bodies, joint) = {
        let bodies = hinge_pair(Vec4::X);
        let mut joint = hinge_joint();
        joint.angle = 0.1;
        joint.limits = Some(HingeLimits {
            min_angle: -0.2,
            max_angle: 0.2,
        });
        (bodies, JointConstraint::Hinge(joint))
    };
    let mut impulses = vec![JointImpulse::default(); 1];
    impulses[0].rows[5] = 3.0;
    Solver::default().solve_joints_with_impulses(&mut bodies, &[joint], &mut impulses, 1.0 / 60.0);
    assert_eq!(impulses[0].rows[5], 0.0);
    assert_eq!(bodies[0].angular_velocity, Vec4::X);
}

#[test]
fn wrapped_angle_targets_are_reached_by_the_position_motor() {
    // angle near +pi, target just past -pi: the wrapped error is small and
    // positive, so the motor drives B relative to A positively.
    let mut bodies = hinge_pair(Vec4::ZERO);
    let mut joint = hinge_joint();
    joint.angle = core::f32::consts::PI - 0.1;
    joint.motor = Some(HingeMotor::Position {
        target_angle: -core::f32::consts::PI + 0.1,
        tau: 0.1,
        max_impulse: 10.0,
    });
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Hinge(joint)], 1.0 / 60.0);
    // desired = wrap(target - angle)/tau = (+0.2)/0.1 = +2 → A spins -2.
    assert!(
        bodies[0].angular_velocity.x < -1.0,
        "wx {}",
        bodies[0].angular_velocity.x
    );
}

fn wheel_pair(wheel_position: Vec4, wheel_velocity: Vec4) -> Vec<SolverBody> {
    vec![
        SolverBody::new(
            1.0,
            Vec4::splat(0.5),
            wheel_position,
            wheel_velocity,
            Vec4::ZERO,
        ),
        static_body(Vec4::ZERO),
    ]
}

fn wheel_joint(wheel_position: Vec4) -> WheelJoint {
    // Chassis hardpoint at the origin, suspension axis pointing down
    // (-Y), wheel center below it.
    WheelJoint {
        body_a: 0,
        body_b: 1,
        pivot_a: wheel_position,
        pivot_b: Vec4::ZERO,
        suspension_axis: Vec4::from_xyz(0.0, -1.0, 0.0),
        suspension_length: wheel_position.y.abs(),
        rest_length: 1.0,
        min_length: f32::NEG_INFINITY,
        max_length: f32::INFINITY,
        suspension: None,
        axle_a: Vec4::X,
        axle_b: Vec4::X,
        drive: None,
    }
}

#[test]
fn wheel_locks_lateral_translation() {
    let mut bodies = wheel_pair(
        Vec4::from_xyz(0.0, -1.0, 0.0),
        Vec4::from_xyz(3.0, 0.0, 0.0),
    );
    Solver::default().solve_joints(
        &mut bodies,
        &[JointConstraint::Wheel(wheel_joint(Vec4::from_xyz(
            0.0, -1.0, 0.0,
        )))],
        1.0 / 60.0,
    );
    // Lateral velocity (perpendicular to the suspension axis) is zeroed.
    assert!(bodies[0].linear_velocity.x.abs() < 1e-6);
    assert!(bodies[0].linear_velocity.z.abs() < 1e-6);
}

#[test]
fn wheel_suspension_pushes_a_compressed_wheel_to_rest_length() {
    // Wheel center at length 0.6 < rest 1.0: the spring pushes it outward
    // (down along the suspension axis).
    let position = Vec4::from_xyz(0.0, -0.6, 0.0);
    let mut bodies = wheel_pair(position, Vec4::ZERO);
    let mut joint = wheel_joint(position);
    joint.suspension = Some(WheelSuspension {
        stiffness: 10.0,
        damping: 0.0,
        max_impulse: 100.0,
    });
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Wheel(joint)], 1.0 / 60.0);
    // impulse = -k * error * dt = 10 * 0.4 / 60 ≈ 0.0667 downward.
    let velocity_along_axis = -bodies[0].linear_velocity.y;
    assert!(
        (velocity_along_axis - 10.0 * 0.4 / 60.0).abs() < 1e-5,
        "v_axis {}",
        velocity_along_axis
    );
}

#[test]
fn wheel_travel_limit_stops_extension() {
    // Wheel beyond max_length moving outward: the unilateral limit row
    // removes the outward velocity.
    let position = Vec4::from_xyz(0.0, -0.8, 0.0);
    let mut bodies = wheel_pair(position, Vec4::from_xyz(0.0, -0.5, 0.0));
    let mut joint = wheel_joint(position);
    joint.max_length = 0.5;
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Wheel(joint)], 1.0 / 60.0);
    let outward = -bodies[0].linear_velocity.y;
    assert!(outward <= 1e-6, "outward {}", outward);
}

#[test]
fn wheel_drive_spins_the_wheel_about_the_axle() {
    let position = Vec4::from_xyz(0.0, -1.0, 0.0);
    let mut bodies = wheel_pair(position, Vec4::ZERO);
    let mut joint = wheel_joint(position);
    joint.drive = Some(WheelDrive {
        target_spin_velocity: 10.0,
        max_impulse: 100.0,
    });
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Wheel(joint)], 1.0 / 60.0);
    // Angular mass = inverse inertia along X (0.5); the impulse reaches
    // the target exactly.
    let spin = bodies[0].angular_velocity.dot3(Vec4::X);
    assert!((spin - 10.0).abs() < 1e-5, "spin {}", spin);
}

#[test]
fn wheel_alignment_rows_steer_the_wheel_toward_the_commanded_axle() {
    let position = Vec4::from_xyz(0.0, -1.0, 0.0);
    let mut bodies = wheel_pair(position, Vec4::ZERO);
    let mut joint = wheel_joint(position);
    // The chassis commands an axle rotated about Z; the wheel must start
    // rotating toward it.
    joint.axle_b = Quat::from_axis_angle(glam::Vec3::Z, 0.1).rotate_sdk(Vec4::X);
    Solver::default().solve_joints(&mut bodies, &[JointConstraint::Wheel(joint)], 1.0 / 60.0);
    assert!(
        bodies[0].angular_velocity.dot3(Vec4::Z).abs() > 1e-4,
        "wz {}",
        bodies[0].angular_velocity.dot3(Vec4::Z)
    );
}
