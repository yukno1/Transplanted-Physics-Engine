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
use super::stable::normalized_ensure_unit_length;
use super::{Float3, JacobianSchema, SchemaType};
use crate::base_math::{Mat3, Quat, quat_normalize};
use crate::phys_solver::constraint_atom::atom::{
    ConeLimitAtom, PtrSlot, Quaternion, REAL_PI, RotationMatrix3, Transform, Vector4,
};

/// `hkHalf16` storage conversion (bfloat16).
///
/// Havok's `hkHalf16` is **bfloat16** — 1 sign, 8 exponent, 7 mantissa bits,
/// i.e. the top half of an IEEE-754 binary32 — *not* IEEE binary16 (5/10). See
/// `Common/Source/Common/Base/Types/hkBaseTypes.h:256-345`. These three helpers
/// reproduce the SDK bit-exactly and are shared by every schema that stores a
/// half (`SingleConstraintDirectSolverSchema`, the solver export path and the
/// forthcoming `build/single.rs`).
///
/// `hkHalf16::set<false>(r)` — truncating store: keep the top 16 bits of the
/// `f32` bit pattern (`hkInt16(hkBitCast<int>(r) >> 16)`). The arithmetic
/// shift's sign extension is irrelevant because only the low 16 bits survive.
#[inline]
pub(crate) fn f32_to_bf16_truncate(r: f32) -> u16 {
    (r.to_bits() >> 16) as u16
}

/// `hkHalf16::set<true>(r)` — approximating round-to-nearest store: scale by
/// `1 + 2^-8` then truncate (`hkInt16(hkBitCast<int>(r * (1.0f + 1.0f/256.f)) >> 16)`).
/// The magic factor and the single multiplication are kept in the SDK's exact
/// order (one rounding, no FMA contraction or reassociation) so the result is
/// deterministic and bit-identical to the C++.
#[inline]
pub(crate) fn f32_to_bf16_round(r: f32) -> u16 {
    let factor = 1.0f32 + 1.0f32 / 256.0f32;
    ((r * factor).to_bits() >> 16) as u16
}

/// `hkHalf16::getFloat32()` — decode bfloat16 storage back to `f32`
/// (`hkBitCast<float>(m_value << 16)`).
#[inline]
pub(crate) fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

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

    /// `hknpSingleConstraintSolverSchema::initializeLambdas`
    /// (`hknpStableSchemas.inl:540`). Marks every lambda unused and clears the
    /// combination bookkeeping. `tau`/`damping` are the rounded `hkHalf16(-1.)`
    /// (`set<true>`, bit pattern `0xBF80`); `currentRHS` is `hkHalf16(0.)`.
    pub fn initialize_lambdas(&mut self) {
        // `m_typeBuffer = 0.f` — "make this part deterministic" in the SDK.
        self.type_buffer = 0.0;
        self.last_successful_combination = 0;
        self.max_linear_impulse = 0.0;
        self.max_angular_impulse = 0.0;
        let neg_one = f32_to_bf16_round(-1.0);
        let zero = f32_to_bf16_round(0.0);
        for info in self.lambda_infos.iter_mut() {
            info.current_error = 0.0;
            info.current_error_second = 0.0;
            info.tau = neg_one;
            info.damping = neg_one;
            info.lambda_type = LambdaType::NotInitialized;
            info.lambda_compressed_info = 0;
            info.current_rhs = zero;
        }
    }

    /// `hknpSingleConstraintSolverSchema::setArms` (`hknpStableSchemas.inl:135`)
    /// — same shape as the stable ball-socket `setArms`: normalize each arm and
    /// store its length in `.w`, falling back to the unit-X direction (zero
    /// length) when `len²` is not above `EPS_SQRD`.
    pub fn set_arms(&mut self, v_arm_a: Vector4, v_arm_b: Vector4) {
        let (len_a, dir_a) = normalized_ensure_unit_length(v_arm_a);
        let (len_b, dir_b) = normalized_ensure_unit_length(v_arm_b);
        self.arm_vec_a = Vector4 {
            x: dir_a.x,
            y: dir_a.y,
            z: dir_a.z,
            w: len_a,
        };
        self.arm_vec_b = Vector4 {
            x: dir_b.x,
            y: dir_b.y,
            z: dir_b.z,
            w: len_b,
        };
    }

    /// `getArmLengthA` — the length encoded in `m_armVecA.w`.
    pub fn get_arm_length_a(&self) -> f32 {
        self.arm_vec_a.w
    }

    /// `getArmLengthB` — the length encoded in `m_armVecB.w`.
    pub fn get_arm_length_b(&self) -> f32 {
        self.arm_vec_b.w
    }

    /// `setPivotOrientations(pivotArot, pivotBrot)` (`hknpStableSchemas.h:111`)
    /// — pack each pivot quaternion into the `.w` (component 3) of the three
    /// rotation columns and the translation of the matching base transform.
    pub fn set_pivot_orientations(&mut self, pivot_a_rot: Quaternion, pivot_b_rot: Quaternion) {
        Self::write_pivot_w(&mut self.base_a_diff_com_a, pivot_a_rot);
        Self::write_pivot_w(&mut self.base_b_diff_com_a, pivot_b_rot);
    }

    /// `getPivotOrientations(pivotArot, pivotBrot)` (`hknpStableSchemas.h:124`)
    /// — read the two pivot quaternions back out of the `.w` components.
    pub fn get_pivot_orientations(&self) -> (Quaternion, Quaternion) {
        (
            Self::read_pivot_w(&self.base_a_diff_com_a),
            Self::read_pivot_w(&self.base_b_diff_com_a),
        )
    }

    fn write_pivot_w(t: &mut Transform, q: Quaternion) {
        t.rotation.col0.w = q.x;
        t.rotation.col1.w = q.y;
        t.rotation.col2.w = q.z;
        t.translation.w = q.w;
    }

    fn read_pivot_w(t: &Transform) -> Quaternion {
        Quaternion {
            x: t.rotation.col0.w,
            y: t.rotation.col1.w,
            z: t.rotation.col2.w,
            w: t.translation.w,
        }
    }

    /// `setAngularLambda` (`hknpStableSchemas.h:59`) — pack the axis indices and
    /// sign-flip flag into `m_lambdaCompressedInfo`, leaving `hasSecondRHS`
    /// (bit 1) untouched. Bit layout: `isSignFlipped:1`, `hasSecondRHS:1`,
    /// `axisIndex:2`, `axisIndexP1:2`, `axisIndexP2:2`.
    pub fn set_angular_lambda(
        &mut self,
        lambda_index: usize,
        axis_constrained: u8,
        axis_p1: u8,
        axis_p2: u8,
        flip_sign: u8,
    ) {
        assert!(flip_sign < 2, "fliSign must be either zero or one");
        assert!(axis_constrained < 4, "axisConstrained must be below 4");
        assert!(axis_p1 < 4, "axisP1 must be below 4");
        assert!(axis_p2 < 4, "axisP2 must be below 4");
        let info = &mut self.lambda_infos[lambda_index].lambda_compressed_info;
        *info = (*info & COMPRESSED_HAS_SECOND_RHS)
            | (flip_sign & COMPRESSED_IS_SIGN_FLIPPED)
            | ((axis_constrained & 0x03) << COMPRESSED_AXIS_INDEX_SHIFT)
            | ((axis_p1 & 0x03) << COMPRESSED_AXIS_INDEX_P1_SHIFT)
            | ((axis_p2 & 0x03) << COMPRESSED_AXIS_INDEX_P2_SHIFT);
    }

    /// `getHasSecondRHS` (`hknpStableSchemas.h:51`).
    pub fn get_has_second_rhs(&self, lambda_index: usize) -> u8 {
        (self.lambda_infos[lambda_index].lambda_compressed_info & COMPRESSED_HAS_SECOND_RHS) >> 1
    }

    /// `setHasSecondRHS` (`hknpStableSchemas.h:53`) — sets bit 1.
    pub fn set_has_second_rhs(&mut self, lambda_index: usize) {
        self.lambda_infos[lambda_index].lambda_compressed_info |= COMPRESSED_HAS_SECOND_RHS;
    }

    /// `getAngularIsSignFlipped` (`hknpStableSchemas.h:71`).
    pub fn get_angular_is_sign_flipped(&self, lambda_index: usize) -> u8 {
        self.lambda_infos[lambda_index].lambda_compressed_info & COMPRESSED_IS_SIGN_FLIPPED
    }

    /// `getAngularAxisIndex` (`hknpStableSchemas.h:72`).
    pub fn get_angular_axis_index(&self, lambda_index: usize) -> u8 {
        (self.lambda_infos[lambda_index].lambda_compressed_info >> COMPRESSED_AXIS_INDEX_SHIFT)
            & 0x03
    }

    /// `getAngularAxisP1Index` (`hknpStableSchemas.h:73`).
    pub fn get_angular_axis_p1_index(&self, lambda_index: usize) -> u8 {
        (self.lambda_infos[lambda_index].lambda_compressed_info >> COMPRESSED_AXIS_INDEX_P1_SHIFT)
            & 0x03
    }

    /// `getAngularAxisP2Index` (`hknpStableSchemas.h:74`).
    pub fn get_angular_axis_p2_index(&self, lambda_index: usize) -> u8 {
        (self.lambda_infos[lambda_index].lambda_compressed_info >> COMPRESSED_AXIS_INDEX_P2_SHIFT)
            & 0x03
    }

    /// `setTau` (`hknpStableSchemas.h:77`) — truncating half store (`set<false>`).
    pub fn set_tau(&mut self, lambda_index: usize, tau: f32) {
        self.lambda_infos[lambda_index].tau = f32_to_bf16_truncate(tau);
    }

    /// `getTau` (`hknpStableSchemas.h:79`).
    pub fn get_tau(&self, lambda_index: usize) -> f32 {
        bf16_to_f32(self.lambda_infos[lambda_index].tau)
    }

    /// `setDamp` (`hknpStableSchemas.h:78`) — truncating half store (`set<false>`).
    pub fn set_damp(&mut self, lambda_index: usize, damp: f32) {
        self.lambda_infos[lambda_index].damping = f32_to_bf16_truncate(damp);
    }

    /// `getDamp` (`hknpStableSchemas.h:80`).
    pub fn get_damp(&self, lambda_index: usize) -> f32 {
        bf16_to_f32(self.lambda_infos[lambda_index].damping)
    }

    /// `getError` (`hknpStableSchemas.h:83`).
    pub fn get_error(&self, lambda_index: usize) -> f32 {
        self.lambda_infos[lambda_index].current_error
    }

    /// `setError` (`hknpStableSchemas.h:84`).
    pub fn set_error(&mut self, lambda_index: usize, error: f32) {
        self.lambda_infos[lambda_index].current_error = error;
    }

    /// `getSecondError` (`hknpStableSchemas.h:87`).
    pub fn get_second_error(&self, lambda_index: usize) -> f32 {
        self.lambda_infos[lambda_index].current_error_second
    }

    /// `setSecondError` (`hknpStableSchemas.h:88`).
    pub fn set_second_error(&mut self, lambda_index: usize, error: f32) {
        self.lambda_infos[lambda_index].current_error_second = error;
    }

    /// `getCurrentRHS` (`hknpStableSchemas.h:91`) — decodes the half storage.
    pub fn get_current_rhs(&self, lambda_index: usize) -> f32 {
        bf16_to_f32(self.lambda_infos[lambda_index].current_rhs)
    }

    /// `setCurrentRHS` (`hknpStableSchemas.h:96`) — truncating half store
    /// (`set<false>`).
    pub fn set_current_rhs(&mut self, lambda_index: usize, rhs: f32) {
        self.lambda_infos[lambda_index].current_rhs = f32_to_bf16_truncate(rhs);
    }

    /// `getType` (`hknpStableSchemas.h:100`).
    pub fn get_lambda_type(&self, lambda_index: usize) -> LambdaType {
        self.lambda_infos[lambda_index].lambda_type
    }

    /// `setType` (`hknpStableSchemas.h:101`).
    pub fn set_lambda_type(&mut self, lambda_index: usize, t: LambdaType) {
        self.lambda_infos[lambda_index].lambda_type = t;
    }

    /// `isLimitLambda` (`hknpStableSchemas.h:104`) — true for the four limit
    /// kinds (`ANG_LIMIT`, `LIN_LIMIT`, `TWIST_LIMIT`, `CONE_LIMIT`).
    pub fn is_limit_lambda(&self, lambda_index: usize) -> bool {
        matches!(
            self.lambda_infos[lambda_index].lambda_type,
            LambdaType::AngLimit
                | LambdaType::LinLimit
                | LambdaType::TwistLimit
                | LambdaType::ConeLimit
        )
    }
}

/// `m_lambdaCompressedInfo` bit layout (`hknpStableSchemas.h:161-168`).
const COMPRESSED_IS_SIGN_FLIPPED: u8 = 0x01; // bit 0
const COMPRESSED_HAS_SECOND_RHS: u8 = 0x02; // bit 1
const COMPRESSED_AXIS_INDEX_SHIFT: u8 = 2; // bits 2..3
const COMPRESSED_AXIS_INDEX_P1_SHIFT: u8 = 4; // bits 4..5
const COMPRESSED_AXIS_INDEX_P2_SHIFT: u8 = 6; // bits 6..7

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

    // ---- bfloat16 (`hkHalf16`) bit-level conversions ----

    #[test]
    fn bf16_truncate_matches_bitcast_shift() {
        // `set<false>(r) = hkInt16(hkBitCast<int>(r) >> 16)`: the top 16 bits.
        assert_eq!(f32_to_bf16_truncate(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_truncate(-1.0), 0xBF80);
        assert_eq!(f32_to_bf16_truncate(0.0), 0x0000);
        assert_eq!(f32_to_bf16_truncate(2.0), 0x4000);
        assert_eq!(f32_to_bf16_truncate(0.5), 0x3F00);
        // Cross-check against the raw f32 bit pattern.
        assert_eq!(f32_to_bf16_truncate(1.5), (1.5f32.to_bits() >> 16) as u16);
    }

    #[test]
    fn bf16_round_uses_the_sdk_magic_factor() {
        // `set<true>(r) = hkInt16(hkBitCast<int>(r * (1 + 1/256)) >> 16)`.
        assert_eq!(f32_to_bf16_round(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_round(-1.0), 0xBF80); // initializeLambdas' tau/damping
        assert_eq!(f32_to_bf16_round(0.0), 0x0000);
        // 1.0 and -1.0 round to the same storage as truncation (exact powers).
        assert_eq!(f32_to_bf16_round(1.0), f32_to_bf16_truncate(1.0));
        assert_eq!(f32_to_bf16_round(-1.0), f32_to_bf16_truncate(-1.0));
        // The factor is exactly `1.0f32 + 1.0f32 / 256.0f32` applied once.
        let factor = 1.0f32 + 1.0f32 / 256.0f32;
        for x in [0.3f32, -0.7, 12.5, -12.5, 1e-3] {
            assert_eq!(
                f32_to_bf16_round(x),
                ((x * factor).to_bits() >> 16) as u16,
                "round mismatch at {x}"
            );
        }
    }

    #[test]
    fn bf16_truncate_and_round_differ_near_a_ulp_boundary() {
        // x = 1 + 2^-8: truncation drops the extra mantissa, rounding carries it.
        let x = 1.0f32 + 2.0f32.powi(-8);
        assert_eq!(f32_to_bf16_truncate(x), 0x3F80);
        assert_eq!(f32_to_bf16_round(x), 0x3F81);
        assert_ne!(f32_to_bf16_truncate(x), f32_to_bf16_round(x));
    }

    #[test]
    fn bf16_decode_is_a_pure_widening() {
        // `getFloat32() = hkBitCast<float>(m_value << 16)`.
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xBF80), -1.0);
        assert_eq!(bf16_to_f32(0x0000), 0.0);
        assert_eq!(bf16_to_f32(0x4000), 2.0);
        assert!(bf16_to_f32(0x7F80).is_infinite());
        assert!(bf16_to_f32(0x7FC0).is_nan());
        for bits in [0x0000u16, 0x3F80, 0xBF80, 0x4000, 0x3FC0, 0x1234, 0x8000] {
            assert_eq!(bf16_to_f32(bits), f32::from_bits((bits as u32) << 16));
        }
    }

    #[test]
    fn bf16_truncate_decode_roundtrip() {
        // A value already representable in bfloat16 survives truncate→decode.
        for x in [0.0f32, 1.0, -1.0, 2.0, 0.5, -0.5, 1.5, 1024.0] {
            assert_eq!(bf16_to_f32(f32_to_bf16_truncate(x)), x);
        }
    }

    // ---- schema 31 setters ----

    #[test]
    fn initialize_lambdas_clears_every_field() {
        let mut schema = SingleConstraintDirectSolverSchema::default();
        schema.init_single_constraint_solver();
        // Dirty the fields so the reset is observable.
        schema.type_buffer = 123.0;
        schema.last_successful_combination = 9;
        schema.max_linear_impulse = 5.0;
        schema.max_angular_impulse = 7.0;
        for info in schema.lambda_infos.iter_mut() {
            info.current_error = 1.0;
            info.current_error_second = 2.0;
            info.tau = 0x1111;
            info.damping = 0x2222;
            info.current_rhs = 0x3333;
            info.lambda_compressed_info = 0xFF;
            info.lambda_type = LambdaType::ConeLimit;
        }

        schema.initialize_lambdas();

        assert_eq!(schema.type_buffer, 0.0);
        assert_eq!(schema.last_successful_combination, 0);
        assert_eq!(schema.max_linear_impulse, 0.0);
        assert_eq!(schema.max_angular_impulse, 0.0);
        let neg_one = f32_to_bf16_round(-1.0);
        assert_eq!(neg_one, 0xBF80);
        for info in schema.lambda_infos.iter() {
            assert_eq!(info.current_error, 0.0);
            assert_eq!(info.current_error_second, 0.0);
            assert_eq!(info.tau, 0xBF80);
            assert_eq!(info.damping, 0xBF80);
            assert_eq!(info.tau, neg_one);
            assert_eq!(info.current_rhs, 0x0000);
            assert_eq!(info.lambda_compressed_info, 0);
            assert_eq!(info.lambda_type, LambdaType::NotInitialized);
        }
    }

    #[test]
    fn set_arms_normalizes_and_stores_length_in_w() {
        let mut schema = SingleConstraintDirectSolverSchema::default();
        schema.set_arms(
            Vector4 {
                x: 3.0,
                y: 4.0,
                z: 0.0,
                w: 99.0,
            },
            Vector4 {
                x: 0.0,
                y: 0.0,
                z: 2.0,
                w: 99.0,
            },
        );
        close(schema.arm_vec_a.x, 0.6);
        close(schema.arm_vec_a.y, 0.8);
        close(schema.arm_vec_a.z, 0.0);
        close(schema.get_arm_length_a(), 5.0);
        close(schema.arm_vec_b.z, 1.0);
        close(schema.get_arm_length_b(), 2.0);
    }

    #[test]
    fn set_arms_falls_back_for_zero_length() {
        let mut schema = SingleConstraintDirectSolverSchema::default();
        schema.set_arms(Vector4::ZERO, Vector4::ZERO);
        // `HK_QUADREAL_1000` backup direction is unit +X with a zero length.
        close(schema.arm_vec_a.x, 1.0);
        close(schema.arm_vec_a.y, 0.0);
        close(schema.arm_vec_a.z, 0.0);
        close(schema.get_arm_length_a(), 0.0);
        close(schema.arm_vec_b.x, 1.0);
        close(schema.get_arm_length_b(), 0.0);
    }

    #[test]
    fn set_pivot_orientations_writes_w_components() {
        let mut schema = SingleConstraintDirectSolverSchema::default();
        let qa = Quaternion {
            x: 0.1,
            y: 0.2,
            z: 0.3,
            w: 0.9,
        };
        let qb = Quaternion {
            x: -0.4,
            y: 0.5,
            z: -0.6,
            w: 0.7,
        };
        schema.set_pivot_orientations(qa, qb);
        close(schema.base_a_diff_com_a.rotation.col0.w, 0.1);
        close(schema.base_a_diff_com_a.rotation.col1.w, 0.2);
        close(schema.base_a_diff_com_a.rotation.col2.w, 0.3);
        close(schema.base_a_diff_com_a.translation.w, 0.9);
        close(schema.base_b_diff_com_a.rotation.col0.w, -0.4);
        close(schema.base_b_diff_com_a.rotation.col1.w, 0.5);
        close(schema.base_b_diff_com_a.rotation.col2.w, -0.6);
        close(schema.base_b_diff_com_a.translation.w, 0.7);

        let (ra, rb) = schema.get_pivot_orientations();
        assert_eq!(ra, qa);
        assert_eq!(rb, qb);
    }

    #[test]
    fn tau_damp_rhs_setters_use_half_encoding() {
        let mut schema = SingleConstraintDirectSolverSchema::default();
        schema.set_tau(2, 0.5);
        schema.set_damp(2, 0.25);
        schema.set_current_rhs(2, 1.0);
        assert_eq!(schema.lambda_infos[2].tau, f32_to_bf16_truncate(0.5));
        assert_eq!(schema.lambda_infos[2].damping, f32_to_bf16_truncate(0.25));
        assert_eq!(
            schema.lambda_infos[2].current_rhs,
            f32_to_bf16_truncate(1.0)
        );
        assert_eq!(schema.lambda_infos[2].tau, 0x3F00);
        assert_eq!(schema.lambda_infos[2].current_rhs, 0x3F80);
        close(schema.get_tau(2), 0.5);
        close(schema.get_damp(2), 0.25);
        close(schema.get_current_rhs(2), 1.0);
    }

    #[test]
    fn error_and_type_setters_roundtrip() {
        let mut schema = SingleConstraintDirectSolverSchema::default();
        schema.set_error(1, 1.5);
        schema.set_second_error(1, -2.0);
        schema.set_lambda_type(1, LambdaType::AngLimit);
        close(schema.get_error(1), 1.5);
        close(schema.get_second_error(1), -2.0);
        assert_eq!(schema.get_lambda_type(1), LambdaType::AngLimit);
        assert!(schema.is_limit_lambda(1));
        schema.set_lambda_type(0, LambdaType::BallAndSocket);
        assert!(!schema.is_limit_lambda(0));
        for t in [
            LambdaType::LinLimit,
            LambdaType::TwistLimit,
            LambdaType::ConeLimit,
        ] {
            schema.set_lambda_type(3, t);
            assert!(schema.is_limit_lambda(3));
        }
    }

    #[test]
    fn angular_lambda_packs_compressed_bit_fields() {
        let mut schema = SingleConstraintDirectSolverSchema::default();
        schema.set_angular_lambda(
            0, /*axis*/ 2, /*p1*/ 1, /*p2*/ 3, /*flip*/ 1,
        );
        // bit0 flip=1, bits2..3 axis=2, bits4..5 p1=1, bits6..7 p2=3.
        assert_eq!(schema.lambda_infos[0].lambda_compressed_info, 0xD9);
        assert_eq!(schema.get_angular_is_sign_flipped(0), 1);
        assert_eq!(schema.get_angular_axis_index(0), 2);
        assert_eq!(schema.get_angular_axis_p1_index(0), 1);
        assert_eq!(schema.get_angular_axis_p2_index(0), 3);
        assert_eq!(schema.get_has_second_rhs(0), 0);

        schema.set_has_second_rhs(0);
        assert_eq!(schema.get_has_second_rhs(0), 1);
        // `setAngularLambda` must leave `hasSecondRHS` (bit 1) intact.
        schema.set_angular_lambda(0, 0, 0, 0, 0);
        assert_eq!(schema.get_has_second_rhs(0), 1);
        assert_eq!(schema.get_angular_is_sign_flipped(0), 0);
        assert_eq!(schema.get_angular_axis_index(0), 0);
    }

    #[should_panic]
    #[test]
    fn set_angular_lambda_rejects_out_of_range_axis() {
        let mut schema = SingleConstraintDirectSolverSchema::default();
        schema.set_angular_lambda(0, 4, 0, 0, 0);
    }

    fn close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-6,
            "expected {expected}, got {actual}"
        );
    }
}
