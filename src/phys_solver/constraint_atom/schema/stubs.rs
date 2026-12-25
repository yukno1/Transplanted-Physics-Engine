//! Compatible/placeholder schemas, control schemas, the cone-limit schema and
//! the not-yet-wired wheel-friction / single-constraint-direct-solver schemas.
//!
//! The 6 plan-designated placeholders (contact 2D/3D friction, `SetMass`,
//! `SetCenterOfMass`, timer begin/end) keep their real type/size so the
//! `SCHEMA_SIZE` table stays faithful, with init methods that write the type
//! and (where the SDK does) their payload — but no build/solve path exists
//! (matches "占位项保留类型/尺寸与空实现" in the plan §2.1). Control schemas
//! ([`ShiftSolverResultsPointerSchema`], [`SingleConstraintDirectSolverSchema`])
//! and the wheel-friction layout are structural only. `ConeLimitSchema` gained
//! its builder math (`init_cone_limit` / `calculate_error`) in P3d; the solve
//! semantics still land in P4/P7.

use super::element::{Double2BilJacobian, Triple2Bil1AngJacobian};
use super::{Float3, JacobianSchema, SchemaType};
use crate::base_math::{Mat3, Quat, quat_normalize};
use crate::phys_solver::constraint_atom::atom::{
    ConeLimitAtom, PtrSlot, Quaternion, REAL_PI, RotationMatrix3, Transform, Vector4,
};

/// `hknpJacobian2dFrictionSchema` — contact friction (2 directions), 112 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Friction2DSchema {
    pub jac: Double2BilJacobian,
    /// `m_invJac01` (= `m_invJac10`).
    pub inv_jac01: f32,
    pub max_impulse: f32,
    /// Points at the owning contact data (opaque handle until P4).
    pub solver_results: PtrSlot,
}

impl Friction2DSchema {
    pub fn init_2d_friction(
        &mut self,
        jac: Double2BilJacobian,
        max_impulse: f32,
        inv_jac01: f32,
        sr: PtrSlot,
    ) {
        self.jac = jac;
        self.inv_jac01 = inv_jac01;
        self.max_impulse = max_impulse;
        self.solver_results = sr;
        self.set_type(SchemaType::Friction2D);
    }
}

impl JacobianSchema for Friction2DSchema {
    const TYPE: SchemaType = SchemaType::Friction2D;
}

impl Default for Friction2DSchema {
    fn default() -> Self {
        Self {
            jac: Double2BilJacobian::default(),
            inv_jac01: 0.0,
            max_impulse: 0.0,
            solver_results: PtrSlot::default(),
        }
    }
}

/// `hknpJacobian3dFrictionSchema` — contact friction (3 directions), 160 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Friction3DSchema {
    pub jac: Triple2Bil1AngJacobian,
    pub inv_jac01: f32,
    pub max_impulse: f32,
    pub contact_radius: f32,
    pub padding3: u32,
    pub solver_results: PtrSlot,
    pub padding2: [u32; 2],
}

impl Friction3DSchema {
    pub fn init_3d_friction(
        &mut self,
        jac: Triple2Bil1AngJacobian,
        max_impulse: f32,
        inv_jac01: f32,
        contact_radius: f32,
        sr: PtrSlot,
    ) {
        self.jac = jac;
        self.inv_jac01 = inv_jac01;
        self.max_impulse = max_impulse;
        self.contact_radius = contact_radius;
        self.solver_results = sr;
        self.set_type(SchemaType::Friction3D);
    }
}

impl JacobianSchema for Friction3DSchema {
    const TYPE: SchemaType = SchemaType::Friction3D;
}

impl Default for Friction3DSchema {
    fn default() -> Self {
        Self {
            jac: Triple2Bil1AngJacobian::default(),
            inv_jac01: 0.0,
            max_impulse: 0.0,
            contact_radius: 0.0,
            padding3: 0,
            solver_results: PtrSlot::default(),
            padding2: [0; 2],
        }
    }
}

/// `hknpJacobianSetMassSchema` — modifier: overrides both bodies' inverse mass, 32 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SetMassSchema {
    pub inv_mass0: Vector4,
    pub inv_mass1: Vector4,
}

impl SetMassSchema {
    pub fn init_set_mass(&mut self, inv_mass0: Vector4, inv_mass1: Vector4) {
        self.inv_mass0 = inv_mass0;
        self.inv_mass1 = inv_mass1;
        // SDK uses HK_SET_SCHEMA_TYPE_ACCURATE (dedicated padding).
        self.set_type_accurate(SchemaType::SetMass);
    }
}

impl JacobianSchema for SetMassSchema {
    const TYPE: SchemaType = SchemaType::SetMass;
}

impl Default for SetMassSchema {
    fn default() -> Self {
        Self {
            inv_mass0: Vector4::ZERO,
            inv_mass1: Vector4::ZERO,
        }
    }
}

/// `hknpJacobianSetCenterOfMassSchema` — modifier: angular velocity toward the
/// center of mass, 96 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SetCenterOfMassSchema {
    pub ang_to_lin_vel_a: RotationMatrix3,
    pub ang_to_lin_vel_b: RotationMatrix3,
}

impl SetCenterOfMassSchema {
    pub fn init_add_angular_velocity(
        &mut self,
        ang_to_lin_vel_a: RotationMatrix3,
        ang_to_lin_vel_b: RotationMatrix3,
    ) {
        self.ang_to_lin_vel_a = ang_to_lin_vel_a;
        self.ang_to_lin_vel_b = ang_to_lin_vel_b;
        self.set_type(SchemaType::SetCenterOfMass);
    }
}

impl JacobianSchema for SetCenterOfMassSchema {
    const TYPE: SchemaType = SchemaType::SetCenterOfMass;
}

impl Default for SetCenterOfMassSchema {
    fn default() -> Self {
        Self {
            ang_to_lin_vel_a: RotationMatrix3::IDENTITY,
            ang_to_lin_vel_b: RotationMatrix3::IDENTITY,
        }
    }
}

/// `hknpTimerVolumeBeginSchema` — monitor block open, 32 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimerVolumeBeginSchema {
    pub type_buffer: f32,
    pub aabb_min: Float3,
    pub aabb_max: Float3,
}

impl TimerVolumeBeginSchema {
    pub fn init_timer_volume_begin(&mut self) {
        self.set_type(SchemaType::TimerVolumeBegin);
    }
}

impl JacobianSchema for TimerVolumeBeginSchema {
    const TYPE: SchemaType = SchemaType::TimerVolumeBegin;
}

impl Default for TimerVolumeBeginSchema {
    fn default() -> Self {
        Self {
            type_buffer: 0.0,
            aabb_min: Float3::default(),
            aabb_max: Float3::default(),
        }
    }
}

/// `hknpTimerVolumeEndSchema` — monitor block close, 16 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimerVolumeEndSchema {
    pub type_buffer: f32,
}

impl TimerVolumeEndSchema {
    pub fn init_timer_volume_end(&mut self) {
        self.set_type(SchemaType::TimerVolumeEnd);
    }
}

impl JacobianSchema for TimerVolumeEndSchema {
    const TYPE: SchemaType = SchemaType::TimerVolumeEnd;
}

impl Default for TimerVolumeEndSchema {
    fn default() -> Self {
        Self { type_buffer: 0.0 }
    }
}

/// `hknpJacobianShiftSolverResultsPointerSchema` — export-time results pointer
/// shift, 16 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct ShiftSolverResultsPointerSchema {
    pub padding_1: u32,
    pub num_solver_results_to_skip: u8,
    pub _pad0: [u8; 3],
    pub padding2: [u32; 2],
}

impl ShiftSolverResultsPointerSchema {
    pub fn init_shift_solver_results_pointer(&mut self, num_solver_results_to_skip: u8) {
        self.num_solver_results_to_skip = num_solver_results_to_skip;
        self.set_type(SchemaType::ShiftSolverResultsPointer);
    }
}

impl JacobianSchema for ShiftSolverResultsPointerSchema {
    const TYPE: SchemaType = SchemaType::ShiftSolverResultsPointer;
}

/// `hknpJacobianWheelFrictionSchema` — 112 bytes. Results live inside the
/// wheel-friction *atom*, so this schema has no build path in the SDK (plan
/// §4.6); the layout is ported for structural fidelity only.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelFrictionSchema {
    pub jac: Double2BilJacobian,
    pub inv_jac01: f32,
    pub max_impulse: f32,
    /// Points at the owning wheel-friction atom (opaque handle until P4).
    pub solver_results: PtrSlot,
}

impl WheelFrictionSchema {
    pub fn init_wheel_friction(
        &mut self,
        jac: Double2BilJacobian,
        max_impulse: f32,
        inv_jac01: f32,
        sr: PtrSlot,
    ) {
        self.jac = jac;
        self.inv_jac01 = inv_jac01;
        self.max_impulse = max_impulse;
        self.solver_results = sr;
        self.set_type(SchemaType::WheelFriction);
    }
}

impl JacobianSchema for WheelFrictionSchema {
    const TYPE: SchemaType = SchemaType::WheelFriction;
}

impl Default for WheelFrictionSchema {
    fn default() -> Self {
        Self {
            jac: Double2BilJacobian::default(),
            inv_jac01: 0.0,
            max_impulse: 0.0,
            solver_results: PtrSlot::default(),
        }
    }
}

/// `hknpJacobianConeLimitSchema` — 2D angular cone limit, 80 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConeLimitSchema {
    pub a_from_b: Quaternion,
    /// `tau` stored in `.w`.
    pub axis_a_in_a: Vector4,
    /// `damping` stored in `.w`.
    pub axis_b_in_b: Vector4,
    pub estimate_coefficients: Vector4,
    pub initial_min_error: f32,
    pub initial_max_error: f32,
    pub padding: [f32; 2],
}

impl ConeLimitSchema {
    /// `hknpJacobianConeLimitSchema::initConeLimit`.
    #[allow(clippy::too_many_arguments)]
    pub fn init_cone_limit(
        &mut self,
        a_from_world: Mat3,
        b_from_world: Mat3,
        axis_a_in_a: Vector4,
        axis_b_in_b: Vector4,
        estimate_coefficients: Vector4,
        cos_angle: f32,
        tau: f32,
        damping: f32,
    ) {
        let a_from_b = a_from_world * b_from_world.transpose();
        let q = quat_normalize(Quat::from_mat3(&a_from_b));
        self.a_from_b = Quaternion {
            x: q.x,
            y: q.y,
            z: q.z,
            w: q.w,
        };
        self.axis_a_in_a = Vector4 {
            x: axis_a_in_a.x,
            y: axis_a_in_a.y,
            z: axis_a_in_a.z,
            w: tau,
        };
        self.axis_b_in_b = Vector4 {
            x: axis_b_in_b.x,
            y: axis_b_in_b.y,
            z: axis_b_in_b.z,
            w: damping,
        };
        self.estimate_coefficients = estimate_coefficients;
        let sin_angle = (1.0 - cos_angle * cos_angle).max(0.0).sqrt();
        let error = self.calculate_error(sin_angle, cos_angle);
        self.initial_min_error = error.x;
        self.initial_max_error = error.y;
        self.padding = [error.z, error.w];
        self.set_type(SchemaType::ConeLimit);
    }

    /// `hknpJacobianConeLimitSchema::calculateError` — min error in `.x`,
    /// max error in `.y` (positive means the limit is exceeded).
    pub fn calculate_error(&self, sin_angle: f32, cos_angle: f32) -> Vector4 {
        let inv_cos = self.estimate_coefficients;
        let inv_cos_lanes = [inv_cos.x, inv_cos.y, inv_cos.z, inv_cos.w];
        let tan_limits = [inv_cos.z, inv_cos.w, inv_cos.x, inv_cos.y];

        let mut root = [0.0; 4];
        for (root_lane, inv_cos_lane) in root.iter_mut().zip(inv_cos_lanes) {
            let raw = (1.0 + inv_cos_lane * (inv_cos_lane - 2.0 * cos_angle)).max(0.0);
            *root_lane = flip_sign(raw.sqrt(), inv_cos_lane);
        }

        let mut error = [0.0; 4];
        for (i, inv_cos_lane) in inv_cos_lanes.into_iter().enumerate() {
            let mut alt_error = sin_angle * inv_cos_lane - tan_limits[i];
            let sign = flip_sign(cos_angle, inv_cos_lane);
            if sign < 0.0 {
                alt_error = flip_sign(REAL_PI, inv_cos_lane) - alt_error;
            }
            error[i] = if inv_cos_lane.abs() < ConeLimitAtom::INV_COS_ANGLE_THRESHOLD {
                alt_error
            } else {
                root[i] - tan_limits[i]
            };
        }

        Vector4 {
            x: -error[0],
            y: error[1],
            z: error[2],
            w: error[3],
        }
    }
}

fn flip_sign(value: f32, sign_mask: f32) -> f32 {
    if sign_mask < 0.0 { -value } else { value }
}

impl JacobianSchema for ConeLimitSchema {
    const TYPE: SchemaType = SchemaType::ConeLimit;
}

impl Default for ConeLimitSchema {
    fn default() -> Self {
        Self {
            a_from_b: Quaternion::IDENTITY,
            axis_a_in_a: Vector4::ZERO,
            axis_b_in_b: Vector4::ZERO,
            estimate_coefficients: Vector4::ZERO,
            initial_min_error: 0.0,
            initial_max_error: 0.0,
            padding: [0.0; 2],
        }
    }
}

/// `hknpSingleConstraintSolverSchema::LambdaType` — the per-lambda constraint kind.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LambdaType {
    NotInitialized = 0,
    BallAndSocket = 1,
    LinHolonomic = 2,
    Ang3DHolonomic = 3,
    AngHolonomic = 4,
    LinLimit = 5,
    AngLimit = 6,
    TwistLimit = 7,
    ConeLimit = 8,
}

/// `hknpSingleConstraintSolverSchema::LambdaInfo` — per-unknown data, 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LambdaInfo {
    pub current_error: f32,
    /// For a limit, the second (opposite) error.
    pub current_error_second: f32,
    /// `hkHalf16` storage of `m_tau`.
    pub tau: u16,
    /// `hkHalf16` storage of `m_damping`.
    pub damping: u16,
    /// Packed bit-fields (`m_lambdaCompressedInfo`):
    /// isSignFlipped:1, hasSecondRHS:1, axisIndex:2, axisIndexP1:2, axisIndexP2:2.
    pub lambda_compressed_info: u8,
    pub lambda_type: LambdaType,
    /// `hkHalf16` storage of `m_currentRHS`.
    pub current_rhs: u16,
}

impl Default for LambdaInfo {
    fn default() -> Self {
        Self {
            current_error: 0.0,
            current_error_second: 0.0,
            tau: 0,
            damping: 0,
            lambda_compressed_info: 0,
            lambda_type: LambdaType::NotInitialized,
            current_rhs: 0,
        }
    }
}

/// `hknpSingleConstraintSolverSchema` — single-constraint direct solver, 320 bytes.
///
/// Laid out fully for the structural contract; the multiply-solve logic is the
/// P4/P7 direct-solver milestone.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SingleConstraintDirectSolverSchema {
    pub type_buffer: f32,
    pub max_linear_impulse: f32,
    pub max_angular_impulse: f32,
    pub last_successful_combination: u16,
    pub unused_padding1: u16,
    pub arm_vec_a: Vector4,
    pub arm_vec_b: Vector4,
    pub com_b_diff_a_in_world: Vector4,
    pub core_q_world_a: Quaternion,
    pub core_q_world_b: Quaternion,
    pub base_a_diff_com_a: Transform,
    pub base_b_diff_com_a: Transform,
    pub lambda_infos: [LambdaInfo; 6],
}

impl SingleConstraintDirectSolverSchema {
    pub fn init_single_constraint_solver(&mut self) {
        self.set_type(SchemaType::SingleConstraintDirectSolver);
    }
}

impl JacobianSchema for SingleConstraintDirectSolverSchema {
    const TYPE: SchemaType = SchemaType::SingleConstraintDirectSolver;
}

impl Default for SingleConstraintDirectSolverSchema {
    fn default() -> Self {
        Self {
            type_buffer: 0.0,
            max_linear_impulse: 0.0,
            max_angular_impulse: 0.0,
            last_successful_combination: 0,
            unused_padding1: 0,
            arm_vec_a: Vector4::ZERO,
            arm_vec_b: Vector4::ZERO,
            com_b_diff_a_in_world: Vector4::ZERO,
            core_q_world_a: Quaternion::IDENTITY,
            core_q_world_b: Quaternion::IDENTITY,
            base_a_diff_com_a: Transform::IDENTITY,
            base_b_diff_com_a: Transform::IDENTITY,
            lambda_infos: [LambdaInfo::default(); 6],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn stub_layouts_match_sdk() {
        assert_eq!(
            (
                size_of::<Friction2DSchema>(),
                align_of::<Friction2DSchema>()
            ),
            (112, 16)
        );
        assert_eq!(
            (
                size_of::<Friction3DSchema>(),
                align_of::<Friction3DSchema>()
            ),
            (160, 16)
        );
        assert_eq!(
            (size_of::<SetMassSchema>(), align_of::<SetMassSchema>()),
            (32, 16)
        );
        assert_eq!(
            (
                size_of::<SetCenterOfMassSchema>(),
                align_of::<SetCenterOfMassSchema>()
            ),
            (96, 16)
        );
        assert_eq!(
            (
                size_of::<TimerVolumeBeginSchema>(),
                align_of::<TimerVolumeBeginSchema>()
            ),
            (32, 16)
        );
        assert_eq!(
            (
                size_of::<TimerVolumeEndSchema>(),
                align_of::<TimerVolumeEndSchema>()
            ),
            (16, 16)
        );
        assert_eq!(
            (
                size_of::<ShiftSolverResultsPointerSchema>(),
                align_of::<ShiftSolverResultsPointerSchema>()
            ),
            (16, 16)
        );
        assert_eq!(
            (
                size_of::<WheelFrictionSchema>(),
                align_of::<WheelFrictionSchema>()
            ),
            (112, 16)
        );
        assert_eq!(
            (size_of::<ConeLimitSchema>(), align_of::<ConeLimitSchema>()),
            (80, 16)
        );
        assert_eq!((size_of::<LambdaInfo>(), align_of::<LambdaInfo>()), (16, 4));
        assert_eq!(
            (
                size_of::<SingleConstraintDirectSolverSchema>(),
                align_of::<SingleConstraintDirectSolverSchema>()
            ),
            (320, 16)
        );
    }

    #[test]
    fn single_constraint_direct_solver_field_offsets_match_sdk() {
        use core::mem::offset_of;
        assert_eq!(
            offset_of!(SingleConstraintDirectSolverSchema, arm_vec_a),
            16
        );
        assert_eq!(
            offset_of!(SingleConstraintDirectSolverSchema, com_b_diff_a_in_world),
            48
        );
        assert_eq!(
            offset_of!(SingleConstraintDirectSolverSchema, core_q_world_a),
            64
        );
        assert_eq!(
            offset_of!(SingleConstraintDirectSolverSchema, base_a_diff_com_a),
            96
        );
        assert_eq!(
            offset_of!(SingleConstraintDirectSolverSchema, base_b_diff_com_a),
            160
        );
        assert_eq!(
            offset_of!(SingleConstraintDirectSolverSchema, lambda_infos),
            224
        );
        assert_eq!(offset_of!(LambdaInfo, tau), 8);
        assert_eq!(offset_of!(LambdaInfo, lambda_compressed_info), 12);
        assert_eq!(offset_of!(LambdaInfo, lambda_type), 13);
        assert_eq!(offset_of!(LambdaInfo, current_rhs), 14);

        let mut schema = SingleConstraintDirectSolverSchema::default();
        schema.init_single_constraint_solver();
        assert_eq!(schema.get_type(), SchemaType::SingleConstraintDirectSolver);
    }

    #[test]
    fn placeholder_inits_set_types() {
        let mut f2 = Friction2DSchema::default();
        f2.init_2d_friction(Double2BilJacobian::default(), 1.0, 0.5, PtrSlot(7));
        assert_eq!(f2.get_type(), SchemaType::Friction2D);
        assert_eq!(f2.solver_results, PtrSlot(7));

        let mut m = SetMassSchema::default();
        m.init_set_mass(Vector4::ZERO, Vector4::ZERO);
        assert_eq!(m.get_type(), SchemaType::SetMass);

        let mut t = TimerVolumeBeginSchema::default();
        t.init_timer_volume_begin();
        assert_eq!(t.get_type(), SchemaType::TimerVolumeBegin);

        let mut s = ShiftSolverResultsPointerSchema::default();
        s.init_shift_solver_results_pointer(3);
        assert_eq!(s.get_type(), SchemaType::ShiftSolverResultsPointer);
        assert_eq!(s.num_solver_results_to_skip, 3);
    }
}
