//! "Stable" (in-place solver) schemas and the deformable/elliptical schemas.
//!
//! Ports the struct layouts from `hknpStableSchemas.h`. The `.inl` init/solve
//! math (matrix products, quaternion pivots, error estimates) belongs to **P3**
//! (`atom → schema` build); this phase ships layout, type encoding and the
//! trivial field setters. See [`crate::phys_solver::constraint_atom::schema`].

use super::{JacobianSchema, SchemaType};
use crate::phys_solver::constraint_atom::atom::{Quaternion, Vector4};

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

    /// `setArms(vArmA, vArmB)`.
    pub fn set_arms(&mut self, arm_a: Vector4, arm_b: Vector4) {
        self.arm_vec_a = arm_a;
        self.arm_vec_b = arm_b;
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
        self.set_type(SchemaType::Angular3D);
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

    pub fn set_arms(&mut self, arm_a: Vector4, arm_b: Vector4) {
        self.arm_vec_a = arm_a;
        self.arm_vec_b = arm_b;
    }

    /// `setErp(erp)` — stored in `data0.w`.
    pub fn set_erp(&mut self, erp: f32) {
        self.data0.w = erp;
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
}
