//! "Stable" (in-place solver) schemas and the deformable/elliptical schemas.
//!
//! Ports the struct layouts from `hknpStableSchemas.h` and the arm/error
//! helpers from `hknpStableSchemas.inl`. The per-family `build…` entry points
//! that fill these live in [`crate::phys_solver::constraint_atom::build`];
//! the deformable/elliptical *solve* math (matrix products, error estimates)
//! still belongs to P4. See [`crate::phys_solver::constraint_atom::schema`].

use crate::base_math::{Quat, quat_normalize};

use super::{JacobianSchema, SchemaType};
use crate::phys_solver::constraint_atom::atom::{Quaternion, Vector4};

/// `HK_QUADREAL_EPS_SQRD` (2⁻⁴⁶).
const EPS_SQRD: f32 = f32::EPSILON * f32::EPSILON;
/// `HK_QUADREAL_1000` — the identity-column fallback direction `(1, 0, 0)` for
/// a zero-length arm.
const BACKUP: Vector4 = Vector4 {
    x: 1.0,
    y: 0.0,
    z: 0.0,
    w: 0.0,
};

/// `hkVector4::setNormalizedEnsureUnitLength<3>` — the single source for the
/// degenerate-length fallback and its threshold.
///
/// Returns the original 3-length and `v / length` (all four lanes scaled), or
/// `(0, BACKUP)` when `len²` is not greater than `EPS_SQRD`. Edge choice: the
/// former build/solver copies tested `len² < EPS_SQRD` and normalized at exact
/// equality; this shared helper normalizes only above it, so `len² == EPS_SQRD`
/// now takes the fallback branch at every call site.
pub(crate) fn normalized_ensure_unit_length(v: Vector4) -> (f32, Vector4) {
    let len_sq = v.x * v.x + v.y * v.y + v.z * v.z;
    if len_sq > EPS_SQRD {
        let inv_len = 1.0 / len_sq.sqrt();
        (len_sq * inv_len, scale4(v, inv_len))
    } else {
        (0.0, BACKUP)
    }
}

/// `setArms` shared tail: the unit direction with the length in `w`, or
/// `BACKUP` (and a zero length) when the squared length is not above
/// `EPS_SQRD`.
fn normalized_arm(v: Vector4) -> Vector4 {
    let (length, dir) = normalized_ensure_unit_length(v);
    with_xyz_w(dir, length)
}

fn scale4(v: Vector4, scale: f32) -> Vector4 {
    Vector4 {
        x: v.x * scale,
        y: v.y * scale,
        z: v.z * scale,
        w: v.w * scale,
    }
}

fn xyz_length(v: Vector4) -> f32 {
    (v.x * v.x + v.y * v.y + v.z * v.z).sqrt()
}

fn with_xyz_w(v: Vector4, w: f32) -> Vector4 {
    Vector4 {
        x: v.x,
        y: v.y,
        z: v.z,
        w,
    }
}

fn normalize_quat(q: Quaternion) -> Quaternion {
    let q = quat_normalize(Quat::from_xyzw(q.x, q.y, q.z, q.w));
    Quaternion {
        x: q.x,
        y: q.y,
        z: q.z,
        w: q.w,
    }
}

/// `hknpStableBallSocketSchema` — in-place ball-and-socket, 128 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StableBallSocketSchema {
    /// `[typeBuffer]` — type stored in the least-significant byte.
    pub type_buffer: f32,
    pub max_linear_impulse: f32,
    pub flags: u32,
    /// Normalized arm A (arm length in `.w`), local space of A.
    pub arm_vec_a: Vector4,
    /// Normalized arm B (arm length in `.w`), local space of B.
    pub arm_vec_b: Vector4,
    /// `[erp, maxAngularImpulse, inertiaScaleA, inertiaScaleB]`.
    pub data1: Vector4,
    pub com_b_diff_a_in_world: Vector4,
    pub core_q_world_a: Quaternion,
    pub core_q_world_b: Quaternion,
    /// Current distance error (`.w` carries the damping used during solve).
    pub current_error: Vector4,
}

impl StableBallSocketSchema {
    pub fn init_stable_ball_socket(&mut self) {
        self.set_type(SchemaType::StableBallSocket);
    }

    /// `setData(erp, maxLinImpulse, maxAngImpulse, fA, fB)`.
    pub fn set_data(
        &mut self,
        erp: f32,
        max_lin_impulse: f32,
        max_ang_impulse: f32,
        inertia_scale_a: f32,
        inertia_scale_b: f32,
    ) {
        self.data1 = Vector4 {
            x: erp,
            y: max_ang_impulse,
            z: inertia_scale_a,
            w: inertia_scale_b,
        };
        self.max_linear_impulse = max_lin_impulse;
    }

    /// `setArms(vArmA, vArmB)` — normalizes both arms and keeps their lengths
    /// in the `w` lane. An arm whose squared length is not `> EPS_SQRD` falls
    /// back to `(1, 0, 0)` with a zero length (`HK_QUADREAL_1000`).
    pub fn set_arms(&mut self, arm_a: Vector4, arm_b: Vector4) {
        self.arm_vec_a = normalized_arm(arm_a);
        self.arm_vec_b = normalized_arm(arm_b);
    }

    /// `getArmLengthA()` — the `w` lane of the normalized arm.
    pub fn arm_length_a(&self) -> f32 {
        self.arm_vec_a.w
    }

    /// `getArmLengthB()`.
    pub fn arm_length_b(&self) -> f32 {
        self.arm_vec_b.w
    }

    /// `setCurrentError(newError)` — xyz only; the `w` lane keeps the damping.
    pub fn set_current_error(&mut self, new_error: Vector4) {
        self.current_error.x = new_error.x;
        self.current_error.y = new_error.y;
        self.current_error.z = new_error.z;
    }

    /// `setDamping(damping)` — the `w` lane of `current_error`.
    pub fn set_damping(&mut self, damping: f32) {
        self.current_error.w = damping;
    }
}

impl JacobianSchema for StableBallSocketSchema {
    const TYPE: SchemaType = SchemaType::StableBallSocket;
}

impl Default for StableBallSocketSchema {
    fn default() -> Self {
        Self {
            type_buffer: 0.0,
            max_linear_impulse: 0.0,
            flags: 0,
            arm_vec_a: Vector4::ZERO,
            arm_vec_b: Vector4::ZERO,
            data1: Vector4::ZERO,
            com_b_diff_a_in_world: Vector4::ZERO,
            core_q_world_a: Quaternion::IDENTITY,
            core_q_world_b: Quaternion::IDENTITY,
            current_error: Vector4::ZERO,
        }
    }
}

/// `hknpStableAngularSchema3d` — in-place 3D angular, 96 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StableAngular3DSchema {
    /// `[bufferForType, erp, maxAngImpulse, *]`.
    pub data: Vector4,
    pub pivot_a: Quaternion,
    pub pivot_b: Quaternion,
    pub core_from_world_a: Quaternion,
    pub core_from_world_b: Quaternion,
    pub initial_ang_error: Vector4,
}

impl StableAngular3DSchema {
    pub fn init_stable_angular_3d(&mut self) {
        self.set_type(SchemaType::Angular3D);
    }

    pub fn set_data(&mut self, erp: f32, max_ang_impulse: f32, damping: f32) {
        self.data = Vector4 {
            x: 0.0, // type buffer
            y: erp,
            z: max_ang_impulse,
            w: damping,
        };
    }

    pub fn set_pivots(&mut self, pivot_a: Quaternion, pivot_b: Quaternion) {
        self.pivot_a = pivot_a;
        self.pivot_b = pivot_b;
    }
}

impl JacobianSchema for StableAngular3DSchema {
    const TYPE: SchemaType = SchemaType::Angular3D;
}

impl Default for StableAngular3DSchema {
    fn default() -> Self {
        Self {
            data: Vector4::ZERO,
            pivot_a: Quaternion::IDENTITY,
            pivot_b: Quaternion::IDENTITY,
            core_from_world_a: Quaternion::IDENTITY,
            core_from_world_b: Quaternion::IDENTITY,
            initial_ang_error: Vector4::ZERO,
        }
    }
}

/// `hknpStableStiffSpringSchema` — in-place stiff spring, 128 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StableStiffSpringSchema {
    /// `[bufferForType, minRestLength, maxRestLength, erp]`.
    pub data0: Vector4,
    pub spring_constant: f32,
    pub spring_damping: f32,
    pub damping: f32,
    pub soft_limits_enabled: u8,
    pub valid_pivot_axis_for_cylinder_in_a: u8,
    pub _pad0: [u8; 2],
    pub arm_vec_a: Vector4,
    pub arm_vec_b: Vector4,
    pub core_q_world_a: Quaternion,
    pub com_b_diff_a_in_world: Vector4,
    pub core_q_world_b: Quaternion,
    pub pivot_axis_in_a_for_cylinder_limit: Vector4,
}

impl StableStiffSpringSchema {
    pub fn init_stable_stiff_spring(&mut self) {
        self.set_type(SchemaType::StableStiffSpring);
    }

    /// `setArms(vArmA, vArmB)` — as the ball-socket variant: the length (not
    /// its square) is the `w` lane and the zero test uses `EPS_SQRD`.
    pub fn set_arms(&mut self, arm_a: Vector4, arm_b: Vector4) {
        self.arm_vec_a = normalized_arm(arm_a);
        self.arm_vec_b = normalized_arm(arm_b);
    }

    /// `getArmLengthA()` — the `w` lane of the normalized arm.
    pub fn arm_length_a(&self) -> f32 {
        self.arm_vec_a.w
    }

    /// `getArmLengthB()`.
    pub fn arm_length_b(&self) -> f32 {
        self.arm_vec_b.w
    }

    /// `setErp(erp)` — stored in `data0.w`.
    pub fn set_erp(&mut self, erp: f32) {
        self.data0.w = erp;
    }

    /// `setRestLenghts(minLength, maxLength)` — `data0.yz`.
    pub fn set_rest_lengths(&mut self, min_length: f32, max_length: f32) {
        self.data0.y = min_length;
        self.data0.z = max_length;
    }

    /// `computeNewPivotAandVectorIfAxisGiven` — projects `future_pivot_a` onto
    /// the plane through the origin normal to the cylinder axis, then returns
    /// the corrected `(distance_vec_ab, future_arm_a_in_w)`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_new_pivot_a_and_vector_if_axis_given(
        &self,
        core_q_world_a: Quaternion,
        com_a: Vector4,
        future_pivot_a: Vector4,
        future_pivot_b: Vector4,
        pivot_axis_in_a_for_cylinder_limit: Vector4,
        distance_vec_ab: Vector4,
    ) -> (Vector4, Vector4) {
        let axis_in_world =
            super::builder::rotate_quat(core_q_world_a, pivot_axis_in_a_for_cylinder_limit);
        let length_bpa = distance_vec_ab.x * axis_in_world.x
            + distance_vec_ab.y * axis_in_world.y
            + distance_vec_ab.z * axis_in_world.z;

        let new_pivot_a = Vector4 {
            x: future_pivot_a.x - length_bpa * axis_in_world.x,
            y: future_pivot_a.y - length_bpa * axis_in_world.y,
            z: future_pivot_a.z - length_bpa * axis_in_world.z,
            w: future_pivot_a.w,
        };
        let arm_a_in_w = Vector4 {
            x: new_pivot_a.x - com_a.x,
            y: new_pivot_a.y - com_a.y,
            z: new_pivot_a.z - com_a.z,
            w: new_pivot_a.w,
        };
        let new_distance = Vector4 {
            x: new_pivot_a.x - future_pivot_b.x,
            y: new_pivot_a.y - future_pivot_b.y,
            z: new_pivot_a.z - future_pivot_b.z,
            w: distance_vec_ab.w,
        };
        (new_distance, arm_a_in_w)
    }
}

impl JacobianSchema for StableStiffSpringSchema {
    const TYPE: SchemaType = SchemaType::StableStiffSpring;
}

impl Default for StableStiffSpringSchema {
    fn default() -> Self {
        Self {
            data0: Vector4::ZERO,
            spring_constant: 0.0,
            spring_damping: 0.0,
            damping: 0.0,
            soft_limits_enabled: 0,
            valid_pivot_axis_for_cylinder_in_a: 0,
            _pad0: [0; 2],
            arm_vec_a: Vector4::ZERO,
            arm_vec_b: Vector4::ZERO,
            core_q_world_a: Quaternion::IDENTITY,
            com_b_diff_a_in_world: Vector4::ZERO,
            core_q_world_b: Quaternion::IDENTITY,
            pivot_axis_in_a_for_cylinder_limit: Vector4::ZERO,
        }
    }
}

/// `hknpStablePulleySchema` — in-place pulley, 128 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StablePulleySchema {
    pub buffer_type: Vector4,
    /// `.w` = leverage on body B.
    pub com_b_diff_a_in_world: Vector4,
    /// `.w` = erp × initial position error.
    pub fixed_pivot_a_diff_a_in_world: Vector4,
    /// `.w` = damping.
    pub fixed_pivot_b_diff_a_in_world: Vector4,
    /// `.w` = rope length.
    pub local_arm_a: Vector4,
    /// `.w` = initial position error.
    pub local_arm_b: Vector4,
    pub core_q_world_a: Quaternion,
    pub core_q_world_b: Quaternion,
}

impl StablePulleySchema {
    pub fn init_stable_pulley(&mut self) {
        self.set_type(SchemaType::StablePulley);
    }

    /// `setScalarData` — packs the five scalars into `.w` slots.
    pub fn set_scalar_data(
        &mut self,
        leverage_on_body_b: f32,
        erp_mul_initial_error: f32,
        damping: f32,
        rope_length: f32,
        initial_error: f32,
    ) {
        self.com_b_diff_a_in_world.w = leverage_on_body_b;
        self.fixed_pivot_a_diff_a_in_world.w = erp_mul_initial_error;
        self.fixed_pivot_b_diff_a_in_world.w = damping;
        self.local_arm_a.w = rope_length;
        self.local_arm_b.w = initial_error;
    }
}

impl JacobianSchema for StablePulleySchema {
    const TYPE: SchemaType = SchemaType::StablePulley;
}

impl Default for StablePulleySchema {
    fn default() -> Self {
        Self {
            buffer_type: Vector4::ZERO,
            com_b_diff_a_in_world: Vector4::ZERO,
            fixed_pivot_a_diff_a_in_world: Vector4::ZERO,
            fixed_pivot_b_diff_a_in_world: Vector4::ZERO,
            local_arm_a: Vector4::ZERO,
            local_arm_b: Vector4::ZERO,
            core_q_world_a: Quaternion::IDENTITY,
            core_q_world_b: Quaternion::IDENTITY,
        }
    }
}

/// `hknpDeformableLinSchema` — deformable 3D linear, 176 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeformableLin3DSchema {
    pub yield_strength_diag: Vector4,
    pub yield_strength_off_diag: Vector4,
    /// `.w` = tau.
    pub ultimate_strength_diag: Vector4,
    /// `.w` = erp.
    pub ultimate_strength_off_diag: Vector4,
    pub pivot_a: Vector4,
    pub pivot_b: Vector4,
    /// `.w` = initial distance.
    pub offset_a: Vector4,
    /// `.w` = maximum distance.
    pub offset_b: Vector4,
    pub world_com_b_diff_a: Vector4,
    pub core_from_world_a: Quaternion,
    pub core_from_world_b: Quaternion,
}

impl DeformableLin3DSchema {
    pub fn init_deformable_lin(&mut self) {
        self.set_type(SchemaType::DeformableLin3D);
    }

    pub fn set_strength(
        &mut self,
        time_step: f32,
        yield_diag: Vector4,
        yield_off_diag: Vector4,
        ultimate_diag: Vector4,
        ultimate_off_diag: Vector4,
    ) {
        self.yield_strength_diag = scale4(yield_diag, time_step);
        self.yield_strength_off_diag = scale4(yield_off_diag, time_step);
        self.ultimate_strength_diag = scale4(ultimate_diag, time_step);
        self.ultimate_strength_off_diag = scale4(ultimate_off_diag, time_step);
    }

    pub fn set_pivots(&mut self, arm_a: Vector4, arm_b: Vector4) {
        self.pivot_a = with_xyz_w(arm_a, xyz_length(arm_a));
        self.pivot_b = with_xyz_w(arm_b, xyz_length(arm_b));
    }

    pub fn set_offsets(&mut self, offset_a: Vector4, offset_b: Vector4) {
        self.offset_a = offset_a;
        self.offset_b = offset_b;
    }

    pub fn set_data(&mut self, erp: f32, tau: f32, initial_distance: f32, max_distance: f32) {
        self.ultimate_strength_diag.w = tau;
        self.ultimate_strength_off_diag.w = erp;
        self.offset_a.w = initial_distance;
        self.offset_b.w = max_distance;
    }
}

impl JacobianSchema for DeformableLin3DSchema {
    const TYPE: SchemaType = SchemaType::DeformableLin3D;
}

impl Default for DeformableLin3DSchema {
    fn default() -> Self {
        Self {
            yield_strength_diag: Vector4::ZERO,
            yield_strength_off_diag: Vector4::ZERO,
            ultimate_strength_diag: Vector4::ZERO,
            ultimate_strength_off_diag: Vector4::ZERO,
            pivot_a: Vector4::ZERO,
            pivot_b: Vector4::ZERO,
            offset_a: Vector4::ZERO,
            offset_b: Vector4::ZERO,
            world_com_b_diff_a: Vector4::ZERO,
            core_from_world_a: Quaternion::IDENTITY,
            core_from_world_b: Quaternion::IDENTITY,
        }
    }
}

/// `hknpDeformableAngSchema` — deformable 3D angular, 192 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeformableAng3DSchema {
    /// `.w` = tau.
    pub yield_strength_diag: Vector4,
    /// `.w` = erp.
    pub yield_strength_off_diag: Vector4,
    /// `.w` = cos(initial angle).
    pub ultimate_strength_diag: Vector4,
    /// `.w` = cos(max angle).
    pub ultimate_strength_off_diag: Vector4,
    pub core_from_pivot_a: Quaternion,
    pub core_from_pivot_b: Quaternion,
    pub pivot_from_offset_a: Quaternion,
    pub pivot_from_offset_b: Quaternion,
    pub world_com_a: Vector4,
    pub world_com_b: Vector4,
    pub core_from_world_a: Quaternion,
    pub core_from_world_b: Quaternion,
}

impl DeformableAng3DSchema {
    pub fn init_deformable_ang(&mut self) {
        self.set_type(SchemaType::DeformableAng3D);
    }

    pub fn set_strength(
        &mut self,
        time_step: f32,
        yield_diag: Vector4,
        yield_off_diag: Vector4,
        ultimate_diag: Vector4,
        ultimate_off_diag: Vector4,
    ) {
        self.yield_strength_diag = scale4(yield_diag, time_step);
        self.yield_strength_off_diag = scale4(yield_off_diag, time_step);
        self.ultimate_strength_diag = scale4(ultimate_diag, time_step);
        self.ultimate_strength_off_diag = scale4(ultimate_off_diag, time_step);
    }

    pub fn set_pivots(&mut self, core_from_pivot_a: Quaternion, core_from_pivot_b: Quaternion) {
        self.core_from_pivot_a = normalize_quat(core_from_pivot_a);
        self.core_from_pivot_b = normalize_quat(core_from_pivot_b);
    }

    pub fn set_offsets(
        &mut self,
        pivot_from_offset_a: Quaternion,
        pivot_from_offset_b: Quaternion,
    ) {
        self.pivot_from_offset_a = pivot_from_offset_a;
        self.pivot_from_offset_b = pivot_from_offset_b;
    }

    pub fn set_data(&mut self, erp: f32, tau: f32, cos_initial: f32, cos_max: f32) {
        self.yield_strength_diag.w = tau;
        self.yield_strength_off_diag.w = erp;
        self.ultimate_strength_diag.w = cos_initial;
        self.ultimate_strength_off_diag.w = cos_max;
    }
}

impl JacobianSchema for DeformableAng3DSchema {
    const TYPE: SchemaType = SchemaType::DeformableAng3D;
}

impl Default for DeformableAng3DSchema {
    fn default() -> Self {
        Self {
            yield_strength_diag: Vector4::ZERO,
            yield_strength_off_diag: Vector4::ZERO,
            ultimate_strength_diag: Vector4::ZERO,
            ultimate_strength_off_diag: Vector4::ZERO,
            core_from_pivot_a: Quaternion::IDENTITY,
            core_from_pivot_b: Quaternion::IDENTITY,
            pivot_from_offset_a: Quaternion::IDENTITY,
            pivot_from_offset_b: Quaternion::IDENTITY,
            world_com_a: Vector4::ZERO,
            world_com_b: Vector4::ZERO,
            core_from_world_a: Quaternion::IDENTITY,
            core_from_world_b: Quaternion::IDENTITY,
        }
    }
}

/// `hknpEllipticalLimitSchema` — elliptical/conical swing limit, 112 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EllipticalLimitSchema {
    pub type_buffer: f32,
    /// SDK spelling `m_elipticalLimitEnabled` (sic).
    pub elliptical_limit_enabled: u8,
    pub cone_limit_enabled: u8,
    pub _pad0: [u8; 2],
    pub swing0: f32,
    pub swing1: f32,
    pub swing0_inv: f32,
    pub swing1_inv: f32,
    pub cone_angle_corrected: f32,
    pub erp: f32,
    pub damp: f32,
    pub _pad1: [u32; 3],
    pub constraint_q_core_a: Quaternion,
    pub constraint_q_core_b: Quaternion,
    pub core_q_world_a: Quaternion,
    pub core_q_world_b: Quaternion,
}

impl EllipticalLimitSchema {
    pub fn init_elliptical_limit(&mut self) {
        self.set_type(SchemaType::EllipticalLimit);
    }
}

impl JacobianSchema for EllipticalLimitSchema {
    const TYPE: SchemaType = SchemaType::EllipticalLimit;
}

impl Default for EllipticalLimitSchema {
    fn default() -> Self {
        Self {
            type_buffer: 0.0,
            elliptical_limit_enabled: 0,
            cone_limit_enabled: 0,
            _pad0: [0; 2],
            swing0: 0.0,
            swing1: 0.0,
            swing0_inv: 0.0,
            swing1_inv: 0.0,
            cone_angle_corrected: 0.0,
            erp: 0.0,
            damp: 0.0,
            _pad1: [0; 3],
            constraint_q_core_a: Quaternion::IDENTITY,
            constraint_q_core_b: Quaternion::IDENTITY,
            core_q_world_a: Quaternion::IDENTITY,
            core_q_world_b: Quaternion::IDENTITY,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn stable_layouts_match_sdk() {
        assert_eq!(
            (
                size_of::<StableBallSocketSchema>(),
                align_of::<StableBallSocketSchema>()
            ),
            (128, 16)
        );
        assert_eq!(
            (
                size_of::<StableAngular3DSchema>(),
                align_of::<StableAngular3DSchema>()
            ),
            (96, 16)
        );
        assert_eq!(
            (
                size_of::<StableStiffSpringSchema>(),
                align_of::<StableStiffSpringSchema>()
            ),
            (128, 16)
        );
        assert_eq!(
            (
                size_of::<StablePulleySchema>(),
                align_of::<StablePulleySchema>()
            ),
            (128, 16)
        );
        assert_eq!(
            (
                size_of::<DeformableLin3DSchema>(),
                align_of::<DeformableLin3DSchema>()
            ),
            (176, 16)
        );
        assert_eq!(
            (
                size_of::<DeformableAng3DSchema>(),
                align_of::<DeformableAng3DSchema>()
            ),
            (192, 16)
        );
        assert_eq!(
            (
                size_of::<EllipticalLimitSchema>(),
                align_of::<EllipticalLimitSchema>()
            ),
            (112, 16)
        );
    }

    #[test]
    fn stable_inits_set_types() {
        let mut s = StableBallSocketSchema::default();
        s.init_stable_ball_socket();
        assert_eq!(s.get_type(), SchemaType::StableBallSocket);

        let mut a = StableAngular3DSchema::default();
        a.init_stable_angular_3d();
        assert_eq!(a.get_type(), SchemaType::Angular3D);

        let mut p = StablePulleySchema::default();
        p.init_stable_pulley();
        assert_eq!(p.get_type(), SchemaType::StablePulley);

        let mut e = EllipticalLimitSchema::default();
        e.init_elliptical_limit();
        assert_eq!(e.get_type(), SchemaType::EllipticalLimit);
    }

    #[test]
    fn stable_pulley_scalar_data_roundtrip() {
        let mut p = StablePulleySchema::default();
        p.init_stable_pulley();
        p.set_scalar_data(0.5, 0.02, 0.9, 3.0, -0.1);
        assert_eq!(p.com_b_diff_a_in_world.w, 0.5);
        assert_eq!(p.fixed_pivot_a_diff_a_in_world.w, 0.02);
        assert_eq!(p.fixed_pivot_b_diff_a_in_world.w, 0.9);
        assert_eq!(p.local_arm_a.w, 3.0);
        assert_eq!(p.local_arm_b.w, -0.1);
    }

    #[test]
    fn ball_socket_arms_normalize_and_keep_their_lengths() {
        let mut s = StableBallSocketSchema::default();
        s.set_arms(
            Vector4 {
                x: 0.0,
                y: 3.0,
                z: 0.0,
                w: 9.0,
            },
            Vector4 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                w: 0.0,
            },
        );
        assert_eq!(s.arm_length_a(), 3.0);
        assert_eq!(s.arm_vec_a.y, 1.0);
        // A zero arm falls back to HK_QUADREAL_1000 = (1, 0, 0) with a zero length.
        assert_eq!(s.arm_length_b(), 0.0);
        assert_eq!(s.arm_vec_b, BACKUP);

        // The error setter keeps the damping in `w`.
        s.set_current_error(Vector4 {
            x: 1.0,
            y: 2.0,
            z: 3.0,
            w: 7.0,
        });
        s.set_damping(0.5);
        assert_eq!(s.current_error.w, 0.5);
        assert_eq!(
            (s.current_error.x, s.current_error.y, s.current_error.z),
            (1.0, 2.0, 3.0)
        );
    }

    #[test]
    fn cylinder_axis_projection_flattens_the_pivot() {
        let mut s = StableStiffSpringSchema::default();
        s.set_rest_lengths(1.0, 4.0);
        assert_eq!((s.data0.y, s.data0.z), (1.0, 4.0));
        s.set_erp(0.25);
        assert_eq!(s.data0.w, 0.25);

        // A 90° rotation about Z maps the local +x axis to world +y.
        let q = Quaternion {
            x: 0.0,
            y: 0.0,
            z: core::f32::consts::FRAC_1_SQRT_2,
            w: core::f32::consts::FRAC_1_SQRT_2,
        };
        let axis_in_a = Vector4 {
            x: 1.0,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        };
        let pivot_b = Vector4 {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        };
        let pivot_a = Vector4 {
            x: 1.0,
            y: 1.0,
            z: 0.0,
            w: 0.0,
        };
        let (distance, arm_a) = s.compute_new_pivot_a_and_vector_if_axis_given(
            q,
            Vector4::ZERO,
            pivot_a,
            pivot_b,
            axis_in_a,
            Vector4 {
                x: 1.0,
                y: 1.0,
                z: 0.0,
                w: 0.0,
            },
        );
        // The axis is world +y, so one unit of y is removed: pivot (1,1,0)
        // becomes (1,0,0), and the arm (comA = 0) is the same vector.
        assert!((distance.x - 1.0).abs() < 1e-6 && distance.y.abs() < 1e-6);
        assert!((arm_a.x - 1.0).abs() < 1e-6 && arm_a.y.abs() < 1e-6);
    }
}
