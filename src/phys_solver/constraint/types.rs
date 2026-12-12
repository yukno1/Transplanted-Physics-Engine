//! Joint data types shared by the row builders and the [`Solver`](crate::phys_solver::solver::Solver)
//! entry points.
//!
//! Every struct here carries world-space pivots/axes and the scalar state the
//! solver rows need; row orders are documented on the struct and on
//! [`JointConstraint`].

use crate::base_math::Vec4;

/// Solver-level ball-and-socket joint (`hknpBallAndSocketConstraintData`).
///
/// The two world-space pivots must coincide. Linear DOF are removed; relative
/// rotation about the pivot is free.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BallAndSocketJoint {
    /// Solver index of body A.
    pub body_a: usize,
    /// Solver index of body B.
    pub body_b: usize,
    /// Pivot on body A in world space (center-of-mass relative).
    pub pivot_a: Vec4,
    /// Pivot on body B in world space.
    pub pivot_b: Vec4,
}

/// Solver-level hinge joint (`hknpHingeConstraintData` linear + axis alignment).
///
/// The pivots must coincide and the two unit axes stay parallel; rotation
/// about the hinge axis is free apart from [`HingeJoint::limits`] and driven
/// by [`HingeJoint::motor`].
///
/// Row order: `[X, Y, Z]` linear pull, `[u, v]` axis alignment (`u`/`v` are
/// the deterministic perpendicular basis of `axis_a`), row 5 the angle limit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HingeJoint {
    /// Solver index of body A.
    pub body_a: usize,
    /// Solver index of body B.
    pub body_b: usize,
    /// Pivot on body A in world space.
    pub pivot_a: Vec4,
    /// Pivot on body B in world space.
    pub pivot_b: Vec4,
    /// Hinge axis on body A in world space (unit).
    pub axis_a: Vec4,
    /// Hinge axis on body B in world space (unit).
    pub axis_b: Vec4,
    /// Current signed hinge angle in radians (B relative to A about the hinge
    /// axis, `(-pi, pi]`); consumed by [`HingeJoint::limits`] and
    /// [`HingeJoint::motor`].
    pub angle: f32,
    /// Optional angle limits (`None` keeps rotation about the hinge
    /// completely free).
    pub limits: Option<HingeLimits>,
    /// Optional motor about the hinge axis (`None` is frictionless).
    pub motor: Option<HingeMotor>,
}

/// Hinge angle limits (`hknpHingeConstraintData` limits subset, solver level).
///
/// `angle` lives on [`HingeJoint`]; the solver applies a restoring unilateral
/// impulse only while it is outside `[min_angle, max_angle]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HingeLimits {
    /// Lower bound in radians (`min_angle <= max_angle`).
    pub min_angle: f32,
    /// Upper bound in radians.
    pub max_angle: f32,
}

/// Motor about the hinge axis (`hknpAngularConstraintMotor` subset).
///
/// Every motor is applied once per solve as a single impulse clamped to
/// `±max_impulse` (before the constraint sweeps), which keeps the result
/// deterministic and iteration-count independent. The SDK's motors are
/// force-based and integrated over the step; the spring variant multiplies
/// its force by `delta_time` here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HingeMotor {
    /// Drive the relative angular velocity of B relative to A about the hinge
    /// axis toward a target (positive spins B in the sense of the hinge axes).
    Velocity {
        /// Desired relative angular velocity (rad/s).
        target_velocity: f32,
        /// Maximum impulse magnitude applied per solve.
        max_impulse: f32,
    },
    /// Drive the hinge angle toward a target
    /// (`hknpPositionConstraintMotor` subset): the motor drives the relative
    /// angular velocity toward `angle_error / tau`.
    Position {
        /// Desired hinge angle in radians (signed like [`HingeJoint::angle`]).
        target_angle: f32,
        /// Time constant of the position error in seconds (values `<= 1e-4`
        /// disable the motor).
        tau: f32,
        /// Maximum impulse magnitude applied per solve.
        max_impulse: f32,
    },
    /// Spring-damper pulling the hinge angle toward a rest angle
    /// (`hknpSpringConstraintMotor` subset): impulse
    /// `(stiffness * angle_error - damping * relative_velocity) * delta_time`,
    /// clamped to `±max_impulse`.
    Spring {
        /// Rest angle in radians.
        target_angle: f32,
        /// Spring stiffness (torque per radian).
        stiffness: f32,
        /// Damping coefficient (torque per rad/s).
        damping: f32,
        /// Maximum impulse magnitude applied per solve.
        max_impulse: f32,
    },
}

impl HingeMotor {
    /// The impulse clamp of this motor.
    pub fn max_impulse(&self) -> f32 {
        match self {
            Self::Velocity { max_impulse, .. }
            | Self::Position { max_impulse, .. }
            | Self::Spring { max_impulse, .. } => *max_impulse,
        }
    }
}

/// Solver-level fixed joint (`hknpFixedConstraintData`, velocity level).
///
/// The pivots must coincide and the relative angular velocity is zeroed about
/// the world axes. `orientation_error` is the world-space rotation error
/// (axis * angle) that rotating body A by would restore the bound relative
/// orientation; it feeds the Baumgarte drift correction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedJoint {
    /// Solver index of body A.
    pub body_a: usize,
    /// Solver index of body B.
    pub body_b: usize,
    /// Pivot on body A in world space.
    pub pivot_a: Vec4,
    /// Pivot on body B in world space.
    pub pivot_b: Vec4,
    /// World-space orientation error (axis * angle), zero when aligned.
    pub orientation_error: Vec4,
}

/// Solver-level ragdoll joint (`hknpRagdollConstraintData` cone/twist subset).
///
/// The pivots must coincide; the swing angle between the two twist axes is
/// capped at `cone_angle` and the twist angle about the twist axis is limited
/// to `[twist_min, twist_max]`. Optional plane-angle rows constrain A's twist
/// axis against B's plane axis; they are inactive unless configured.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RagdollJoint {
    /// Solver index of body A.
    pub body_a: usize,
    /// Solver index of body B.
    pub body_b: usize,
    /// Pivot on body A in world space.
    pub pivot_a: Vec4,
    /// Pivot on body B in world space.
    pub pivot_b: Vec4,
    /// Twist axis of body A in world space (unit).
    pub twist_axis_a: Vec4,
    /// Twist axis of body B in world space (unit).
    pub twist_axis_b: Vec4,
    /// Plane axis of body B in world space (unit), used by the plane rows.
    pub plane_axis_b: Vec4,
    /// Current swing angle between the twist axes, in radians.
    pub swing_angle: f32,
    /// Maximum swing angle (cone half-angle), in radians.
    pub cone_angle: f32,
    /// Current signed twist angle about the twist axis, in radians.
    pub twist_angle: f32,
    /// Lower twist bound in radians.
    pub twist_min: f32,
    /// Upper twist bound in radians.
    pub twist_max: f32,
    /// Whether the two plane rows are active.
    pub plane_enabled: bool,
    /// Current plane angle `φ - π/2` where `φ` is the angle between A's
    /// twist axis and B's plane axis.
    pub plane_angle: f32,
    /// Lower bound of `plane_angle` (negated SDK plane maximum).
    pub plane_min: f32,
    /// Upper bound of `plane_angle` (negated SDK plane minimum).
    pub plane_max: f32,
}

/// Solver-level 6DOF joint (`hknp6DofConstraintData` limits subset).
///
/// Body pivots are linked by a single maximum-distance row and the relative
/// orientation is limited by twist and two swing bounds. Three optional
/// per-axis translation rows mirror the SDK's `UNLIMITED`/`LIMITED`/`FIXED`
/// axis modes. This joint is solved directly (the SDK constraint-atom pipeline
/// is opt-in; see `crate::phys_solver::constraint_atom`).
///
/// Row order: row 0 distance, row 1 twist, rows 2/3 swing0/swing1,
/// rows 4/5/6 translations along the twist axis and its two perpendiculars
/// (all unilateral).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SixDofJoint {
    /// Solver index of body A.
    pub body_a: usize,
    /// Solver index of body B.
    pub body_b: usize,
    /// Pivot on body A in world space.
    pub pivot_a: Vec4,
    /// Pivot on body B in world space.
    pub pivot_b: Vec4,
    /// Twist axis of body A in world space (unit).
    pub twist_axis_a: Vec4,
    /// Twist axis of body B in world space (unit).
    pub twist_axis_b: Vec4,
    /// Current signed twist angle in radians.
    pub twist_angle: f32,
    /// Lower twist bound.
    pub twist_min: f32,
    /// Upper twist bound.
    pub twist_max: f32,
    /// Current swing0 angle about the first perpendicular axis.
    pub swing0_angle: f32,
    /// Maximum absolute swing0 angle.
    pub swing0_max: f32,
    /// Current swing1 angle about the second perpendicular axis.
    pub swing1_angle: f32,
    /// Maximum absolute swing1 angle.
    pub swing1_max: f32,
    /// Current distance between the two world pivots.
    pub distance: f32,
    /// Maximum allowed pivot distance.
    pub max_distance: f32,
    /// Whether each per-axis translation row is active.
    pub linear_axis_enabled: [bool; 3],
    /// Current translation along the twist and its two perpendicular axes.
    pub linear_axis_translation: [f32; 3],
    /// Lower per-axis translations.
    pub linear_axis_min: [f32; 3],
    /// Upper per-axis translations.
    pub linear_axis_max: [f32; 3],
    /// World-space constraint-frame axes `[twist, plane, twist × plane]` used
    /// by swing and per-axis translation rows.
    pub linear_axes: [Vec4; 3],
}

/// Solver-level prismatic joint (`hknpPrismaticConstraintData` subset).
///
/// Translation along the slider axis is free between `min_translation` and
/// `max_translation`; the other two translation directions and all three
/// rotation directions are locked.
///
/// Row order: `[u, v]` linear lock (`u`/`v` are the deterministic
/// perpendicular basis of `axis_a`), `[X, Y, Z]` angular lock, row 5 the
/// travel limit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrismaticJoint {
    /// Solver index of body A.
    pub body_a: usize,
    /// Solver index of body B.
    pub body_b: usize,
    /// Pivot on body A in world space.
    pub pivot_a: Vec4,
    /// Pivot on body B in world space.
    pub pivot_b: Vec4,
    /// Slider axis of body A in world space (unit).
    pub axis_a: Vec4,
    /// Slider axis of body B in world space (unit).
    pub axis_b: Vec4,
    /// World-space orientation error (axis * angle), zero when aligned.
    pub orientation_error: Vec4,
    /// Current translation of A's pivot along the slider axis relative to B.
    pub translation: f32,
    /// Lower translation bound.
    pub min_translation: f32,
    /// Upper translation bound.
    pub max_translation: f32,
    /// Optional position/spring motor along the slider axis.
    pub motor: Option<PrismaticMotor>,
}

/// Motor along the slider axis (`hknpLinearConstraintMotor` subset).
///
/// Applied once per solve as a clamped impulse; the translation grows with
/// the relative velocity of A's pivot with respect to B's pivot along the
/// slider axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PrismaticMotor {
    /// Drive the slider translation toward a target: the motor drives the
    /// relative translation velocity toward `translation_error / tau`.
    Position {
        /// Desired slider translation.
        target_translation: f32,
        /// Time constant of the position error in seconds (values `<= 1e-4`
        /// disable the motor).
        tau: f32,
        /// Maximum impulse magnitude applied per solve.
        max_impulse: f32,
    },
    /// Spring-damper pulling the slider translation toward a rest value:
    /// impulse `-(stiffness * error + damping * relative_velocity) *
    /// delta_time`, clamped to `±max_impulse`.
    Spring {
        /// Rest translation.
        target_translation: f32,
        /// Spring stiffness (force per meter).
        stiffness: f32,
        /// Damping coefficient (force per m/s).
        damping: f32,
        /// Maximum impulse magnitude applied per solve.
        max_impulse: f32,
    },
}

impl PrismaticMotor {
    /// The impulse clamp of this motor.
    pub fn max_impulse(&self) -> f32 {
        match self {
            Self::Position { max_impulse, .. } | Self::Spring { max_impulse, .. } => *max_impulse,
        }
    }
}

/// Solver-level stiff spring (`hknpStiffSpringConstraintData`).
///
/// The pivot distance is driven toward `rest_length`; the pivots may still
/// rotate/slide freely about each other (a single distance row).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringJoint {
    /// Solver index of body A.
    pub body_a: usize,
    /// Solver index of body B.
    pub body_b: usize,
    /// Pivot on body A in world space.
    pub pivot_a: Vec4,
    /// Pivot on body B in world space.
    pub pivot_b: Vec4,
    /// Target distance between the pivots.
    pub rest_length: f32,
}

/// Solver-level point-to-plane joint (`hknpPointToPlaneConstraintData`).
///
/// A's pivot is kept at the signed distance range `[min_distance,
/// max_distance]` along the plane normal from B's pivot. A single linear row.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointToPlaneJoint {
    /// Solver index of body A.
    pub body_a: usize,
    /// Solver index of body B.
    pub body_b: usize,
    /// Pivot on body A in world space.
    pub pivot_a: Vec4,
    /// Pivot on body B in world space.
    pub pivot_b: Vec4,
    /// Plane normal in world space (unit).
    pub plane_normal: Vec4,
    /// Minimum signed distance along the plane normal.
    pub min_distance: f32,
    /// Maximum signed distance along the plane normal.
    pub max_distance: f32,
}

/// Suspension spring-damper of a wheel joint (`hknpWheelConstraintData`
/// `m_lin0Soft` subset, physical force form).
///
/// Applied once per solve as a clamped impulse along the suspension axis:
/// impulse `-(stiffness * (length - rest_length) + damping * relative_velocity)
/// * delta_time`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelSuspension {
    /// Spring stiffness (force per meter of compression).
    pub stiffness: f32,
    /// Damping coefficient (force per m/s of closing speed).
    pub damping: f32,
    /// Maximum impulse magnitude applied per solve.
    pub max_impulse: f32,
}

/// Drive motor of a wheel joint (spin about the axle; the SDK resolves drive
/// through the vehicle friction solver, this subset uses a velocity motor).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelDrive {
    /// Target spin velocity of the wheel relative to the chassis, in rad/s
    /// about the axle (signed by the axle direction).
    pub target_spin_velocity: f32,
    /// Maximum impulse magnitude applied per solve.
    pub max_impulse: f32,
}

/// Solver-level wheel joint (`hknpWheelConstraintData` subset).
///
/// Body A is the wheel, body B the chassis. Translation is locked in the plane
/// perpendicular to the suspension axis, the travel along that axis is limited
/// and optionally sprung toward [`WheelJoint::rest_length`]. Rotation is free
/// about the axle (the drive DOF) and locked about the two axes perpendicular
/// to it; because the chassis side commands its own axle direction, steering
/// is expressed by rotating [`WheelJoint::axle_b`], and the alignment rows
/// pull the wheel axle onto it.
///
/// Row order: `[u, v]` lateral lock (deterministic perpendicular basis of the
/// suspension axis), row 2 the suspension travel limit (unilateral), `[u', v']`
/// axle alignment (perpendicular basis of the wheel axle). The suspension
/// spring-damper ([`WheelJoint::suspension`]) and the drive motor
/// ([`WheelJoint::drive`]) are applied once per solve and are not cached.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelJoint {
    /// Solver index of body A (the wheel).
    pub body_a: usize,
    /// Solver index of body B (the chassis).
    pub body_b: usize,
    /// Wheel center in world space.
    pub pivot_a: Vec4,
    /// Suspension hardpoint on the chassis in world space.
    pub pivot_b: Vec4,
    /// Suspension axis in world space (unit; points from the hardpoint toward
    /// the ground).
    pub suspension_axis: Vec4,
    /// Current suspension length: signed distance of the wheel center
    /// relative to the hardpoint along the suspension axis.
    pub suspension_length: f32,
    /// Suspension length the spring-damper pulls toward.
    pub rest_length: f32,
    /// Lower suspension travel bound (fully compressed).
    pub min_length: f32,
    /// Upper suspension travel bound (fully extended).
    pub max_length: f32,
    /// Optional spring-damper along the suspension axis (`None` leaves the
    /// suspension as a plain limited slider).
    pub suspension: Option<WheelSuspension>,
    /// Wheel spin axle in world space (unit).
    pub axle_a: Vec4,
    /// Chassis-commanded axle in world space (unit; steering already applied).
    pub axle_b: Vec4,
    /// Optional spin motor about the axle (`None` is frictionless).
    pub drive: Option<WheelDrive>,
}

/// Any solver-level joint constraint, dispatched to a specialized solve path.
///
/// Each variant owns a fixed set of solver rows (maximum
/// [`MAX_JOINT_ROWS`]) whose accumulated impulses are stored in
/// [`JointImpulse`] in the row order documented on the variant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JointConstraint {
    /// Point-to-point. Rows: `[X, Y, Z]` linear pull.
    BallAndSocket(BallAndSocketJoint),
    /// Point-to-point plus hinge-axis alignment. Rows: `[X, Y, Z]` linear,
    /// `[u, v]` axis alignment, row 5 the angle limit.
    Hinge(HingeJoint),
    /// Point-to-point plus locked relative angular velocity. Rows:
    /// `[X, Y, Z]` linear, `[X, Y, Z]` angular lock.
    Fixed(FixedJoint),
    /// Cone and twist limited ragdoll joint. Rows: `[X, Y, Z]` linear,
    /// row 3 cone, row 4 twist, rows 5/6 the optional plane upper/lower bounds.
    Ragdoll(RagdollJoint),
    /// Limited 6DOF joint. Rows: distance, twist, two swing limits and up to
    /// three optional per-axis translation limits.
    SixDof(SixDofJoint),
    /// Slider with limited travel. Rows: `[u, v]` linear lock, `[X, Y, Z]`
    /// angular lock, row 5 the travel limit.
    Prismatic(PrismaticJoint),
    /// Distance-maintaining spring. Rows: row 0 the distance row.
    Spring(SpringJoint),
    /// Point constrained to a plane. Rows: row 0 the plane-normal row.
    PointToPlane(PointToPlaneJoint),
    /// Wheel: suspension slider with spring-damper and drive motor. Rows:
    /// `[u, v]` lateral lock, row 2 the travel limit, `[u', v']` axle
    /// alignment.
    Wheel(WheelJoint),
}

/// Maximum number of accumulated solver rows of one joint.
pub const MAX_JOINT_ROWS: usize = 8;

/// Accumulated impulses of one joint's rows (joint warm starting).
///
/// Row order is documented per [`JointConstraint`] variant; unused trailing
/// entries stay zero. [`crate::phys_solver::solver::Solver::solve_joints_with_impulses`] replays these
/// impulses before the first sweep (bilateral rows unconditionally, unilateral
/// rows only while violated) and stores the new accumulation back. Motors are
/// applied once per solve and never cached.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointImpulse {
    /// Accumulated row impulses in the joint's fixed row order.
    pub rows: [f32; MAX_JOINT_ROWS],
}

impl Default for JointImpulse {
    fn default() -> Self {
        Self {
            rows: [0.0; MAX_JOINT_ROWS],
        }
    }
}

impl JointImpulse {
    /// Whether no impulse has been accumulated yet.
    pub fn is_zero(&self) -> bool {
        self.rows == [0.0; MAX_JOINT_ROWS]
    }
}

impl JointConstraint {
    /// The two body indices.
    pub fn bodies(&self) -> (usize, usize) {
        match self {
            Self::BallAndSocket(joint) => (joint.body_a, joint.body_b),
            Self::Hinge(joint) => (joint.body_a, joint.body_b),
            Self::Fixed(joint) => (joint.body_a, joint.body_b),
            Self::Ragdoll(joint) => (joint.body_a, joint.body_b),
            Self::SixDof(joint) => (joint.body_a, joint.body_b),
            Self::Prismatic(joint) => (joint.body_a, joint.body_b),
            Self::Spring(joint) => (joint.body_a, joint.body_b),
            Self::PointToPlane(joint) => (joint.body_a, joint.body_b),
            Self::Wheel(joint) => (joint.body_a, joint.body_b),
        }
    }
}

/// Statistics returned by a joint solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JointSolverStats {
    /// Number of joint constraints processed.
    pub joints: usize,
    /// Number of sweeps executed.
    pub iterations: u32,
}
