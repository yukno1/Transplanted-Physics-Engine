//! The shared Jacobian builders (`hknpJacobianBuilder.h`).
//!
//! Every `build/*.rs` file in P3b onward calls these; they own the
//! `J·(M⁻¹·J)` diag, the `damping / diag` effective mass and the
//! `positionBDiffComA − positionADiffComA` error term, so the per-family
//! builders only pick pivots and directions.
//!
//! Vectors are converted at the boundary: the atoms/schema use
//! [`Vector4`] (4×`f32`), the bodies use `base_math` (`glam`). The `w` lane of
//! a direction is ignored, matching the SDK's `hkVector4Parameter` xyz usage.

use crate::base_math::{Mat3, Vec3, Vec4};
use crate::phys_solver::constraint_atom::atom::{Quaternion, Vector4};
use crate::phys_solver::constraint_atom::solver::body::AtomSolverBody;

use super::element::{OneLinTwoAngJacobian, TwoAngJacobian};

fn to_vec3(v: &Vector4) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

/// `base_math::Vec4` (body COM) as a `Vec3`.
fn base_to_vec3(v: &Vec4) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

fn from_vec3(v: Vec3, w: f32) -> Vector4 {
    Vector4 {
        x: v.x,
        y: v.y,
        z: v.z,
        w,
    }
}

/// `hkVector4::_setRotatedDir(coreFromWorld, v)` — rotate a world vector into
/// the body's principle-axis space. The SDK fills all four lanes; callers only
/// read xyz (the `w` lane is overwritten by the effective mass).
fn rotated(core_from_world: &Mat3, v: Vec3) -> Vector4 {
    from_vec3(core_from_world * v, 0.0)
}

/// `hkVector4::_setRotatedDir(quat, v)` — rotate `v` by `quat` (`q·v·q⁻¹`),
/// written out in the SDK's `2·(q²−½)·v + 2·(q·v)·q + 2q·(q×v)` form.
pub fn rotate_quat(quat: Quaternion, v: Vector4) -> Vector4 {
    let imag = Vec3::new(quat.x, quat.y, quat.z);
    let dir = to_vec3(&v);
    let q2_minus_1 = quat.w * quat.w - 0.5;
    let out = dir * q2_minus_1 + imag * imag.dot(dir) + imag.cross(dir) * quat.w;
    from_vec3(out + out, v.w)
}

/// `hknpJacobianBuilder::buildLinearJacobianTwoPivots`.
///
/// `positionADiffComA` / `positionBDiffComA` are the pivot offsets from body A's
/// centre of mass (body A's is therefore usually zero).
#[allow(clippy::too_many_arguments)]
pub fn build_linear_jacobian_two_pivots(
    opa_a: &AtomSolverBody,
    opa_b: &AtomSolverBody,
    position_a_diff_com_a: Vector4,
    position_b_diff_com_a: Vector4,
    direction: Vector4,
    damping: f32,
    jac: &mut OneLinTwoAngJacobian,
) {
    jac.linear = direction;

    let mass_center_relative0 = to_vec3(&position_a_diff_com_a);
    let mass_center_relative1 = to_vec3(&position_b_diff_com_a) - base_to_vec3(&opa_b.com);

    let cross0 = mass_center_relative0.cross(to_vec3(&direction));
    let cross1 = to_vec3(&direction).cross(mass_center_relative1);

    jac.angular[0] = rotated(&opa_a.core_from_world, cross0);
    jac.angular[1] = rotated(&opa_b.core_from_world, cross1);

    let a = jac.diag(opa_a, opa_b);
    jac.set_user_value(a);
    jac.set_eff_mass(damping / a);
}

/// `hknpJacobianBuilder::buildLinearJacobian` — both pivots at body A's COM.
pub fn build_linear_jacobian(
    opa_a: &AtomSolverBody,
    opa_b: &AtomSolverBody,
    position_diff_com_a: Vector4,
    direction: Vector4,
    damping: f32,
    jac: &mut OneLinTwoAngJacobian,
) {
    build_linear_jacobian_two_pivots(
        opa_a,
        opa_b,
        position_diff_com_a,
        position_diff_com_a,
        direction,
        damping,
        jac,
    );
}

/// `hknpJacobianBuilder::buildLinearAndRhs`.
#[allow(clippy::too_many_arguments)]
pub fn build_linear_and_rhs(
    opa_a: &AtomSolverBody,
    opa_b: &AtomSolverBody,
    position_a_diff_com_a: Vector4,
    position_b_diff_com_a: Vector4,
    direction: Vector4,
    rhs_factor: f32,
    damping: f32,
    jac: &mut OneLinTwoAngJacobian,
) {
    build_linear_jacobian_two_pivots(
        opa_a,
        opa_b,
        position_a_diff_com_a,
        position_b_diff_com_a,
        direction,
        damping,
        jac,
    );

    let diff = to_vec3(&position_b_diff_com_a) - to_vec3(&position_a_diff_com_a);
    let rhs = diff.dot(to_vec3(&direction)) * rhs_factor;
    jac.set_rhs(rhs);
}

/// `hknpJacobianBuilder::buildAngularJacobian`.
pub fn build_angular_jacobian(
    opa_a: &AtomSolverBody,
    opa_b: &AtomSolverBody,
    direction: Vector4,
    damping: f32,
    jac: &mut TwoAngJacobian,
) {
    let dir = to_vec3(&direction);
    let neg_dir = -dir;

    jac.angular[0] = rotated(&opa_a.core_from_world, dir);
    jac.angular[1] = rotated(&opa_b.core_from_world, neg_dir);

    let diag = jac.angular_diag(opa_a, opa_b);
    jac.set_eff_mass(damping / diag);
}

/// `hknpJacobianBuilder::buildLinearAndRhsForScrew` — a linear Jacobian whose
/// angular parts pick up `±screwPitch · direction` (Coulomb's screw, used by
/// rack-and-pinion and cog-wheel).
#[allow(clippy::too_many_arguments)]
pub fn build_linear_and_rhs_for_screw(
    opa_a: &AtomSolverBody,
    opa_b: &AtomSolverBody,
    position_a_diff_com_a: Vector4,
    position_b_diff_com_a: Vector4,
    direction: Vector4,
    rhs_factor: f32,
    damping: f32,
    screw_pitch: f32,
    jac: &mut OneLinTwoAngJacobian,
) {
    jac.linear = direction;

    let mass_center_relative0 = to_vec3(&position_a_diff_com_a);
    let mass_center_relative1 = to_vec3(&position_b_diff_com_a) - base_to_vec3(&opa_b.com);

    let dir = to_vec3(&direction);
    let cross0 = mass_center_relative0.cross(dir) + dir * screw_pitch;
    let cross1 = dir.cross(mass_center_relative1) - dir * screw_pitch;

    jac.angular[0] = rotated(&opa_a.core_from_world, cross0);
    jac.angular[1] = rotated(&opa_b.core_from_world, cross1);

    let a = jac.diag(opa_a, opa_b);
    jac.set_user_value(a);
    jac.set_eff_mass(damping / a);

    let diff = to_vec3(&position_b_diff_com_a) - to_vec3(&position_a_diff_com_a);
    jac.set_rhs(diff.dot(dir) * rhs_factor);
}

/// `hknpJacobianBuilder::getInvJac01` — closes the 2×2 inverse-mass matrix for
/// a pair of bilateral rows and returns the shared `invJac01`.
///
/// `jac[0].userValue` and `jac[1].userValue` are overwritten with the
/// inverted diagonal; the caller keeps the returned off-diagonal factor.
pub fn get_inv_jac01(
    opa_a: &AtomSolverBody,
    opa_b: &AtomSolverBody,
    jac: &mut [OneLinTwoAngJacobian; 2],
    damping: f32,
    non_diag_factor: f32,
) -> f32 {
    let non_diag = jac[1].non_diag(opa_a, opa_b, &jac[0]) * non_diag_factor;
    let a = jac[0].user_value();
    let b = jac[1].user_value();

    let denom = a * b - non_diag * non_diag;
    let inv_det = damping / denom;

    jac[0].set_user_value(b * inv_det);
    jac[1].set_user_value(a * inv_det);

    -non_diag * inv_det
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_solver::constraint_atom::solver::body::AtomSolverBodyType;

    fn body(inv: [f32; 4], com: [f32; 3]) -> AtomSolverBody {
        AtomSolverBody {
            body_type: AtomSolverBodyType::RigidBody,
            gravity_factor: 1.0,
            inverse_inertia_mass: Vec4::new(inv[0], inv[1], inv[2], inv[3]),
            linear_velocity: Vec4::ZERO,
            angular_velocity: Vec4::ZERO,
            com: Vec4::new(com[0], com[1], com[2], 0.0),
            core_from_world: Mat3::IDENTITY,
            core_q_world: Quaternion::IDENTITY,
        }
    }

    fn v(x: f32, y: f32, z: f32, w: f32) -> Vector4 {
        Vector4 { x, y, z, w }
    }

    /// The xyz lanes only — the w lane holds the effective mass.
    fn xyz(v: &Vector4) -> [f32; 3] {
        [v.x, v.y, v.z]
    }

    #[test]
    fn linear_jacobian_matches_sdk_pivots() {
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([0.5, 0.5, 0.5, 4.0], [0.0, 0.0, 0.0]);
        let mut jac = OneLinTwoAngJacobian::ZERO;
        build_linear_jacobian(
            &a,
            &b,
            v(0.0, 0.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0, 0.0),
            0.5,
            &mut jac,
        );

        assert_eq!(jac.linear, v(1.0, 0.0, 0.0, 0.0));
        // Zero pivots => no angular direction (the w lane holds the eff mass).
        assert_eq!(xyz(&jac.angular[0]), [0.0, 0.0, 0.0]);
        assert_eq!(xyz(&jac.angular[1]), [0.0, 0.0, 0.0]);
        // diag = 2 + 4 (w lane) and effMass = damping / diag.
        assert!((jac.user_value() - 6.0).abs() < 1e-6);
        assert!((jac.eff_mass() - 0.5 / 6.0).abs() < 1e-6);
    }

    #[test]
    fn linear_and_rhs_uses_b_minus_a() {
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let mut jac = OneLinTwoAngJacobian::ZERO;
        build_linear_and_rhs(
            &a,
            &b,
            v(0.0, 0.0, 0.0, 0.0),
            v(0.0, 3.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0, 0.0),
            0.25,
            1.0,
            &mut jac,
        );
        // diff·direction = 0, so the rhs is 0 even though the offset is 3.
        assert_eq!(jac.rhs(), 0.0);

        build_linear_and_rhs(
            &a,
            &b,
            v(0.0, 0.0, 0.0, 0.0),
            v(2.0, 0.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0, 0.0),
            0.25,
            1.0,
            &mut jac,
        );
        assert!((jac.rhs() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn angular_jacobian_uses_opposite_directions() {
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([0.5, 0.5, 0.5, 4.0], [0.0, 0.0, 0.0]);
        let mut jac = TwoAngJacobian::ZERO;
        build_angular_jacobian(&a, &b, v(0.0, 1.0, 0.0, 0.0), 0.5, &mut jac);

        assert_eq!(xyz(&jac.angular[0]), [0.0, 1.0, 0.0]);
        assert_eq!(xyz(&jac.angular[1]), [0.0, -1.0, 0.0]);
        // diag = 1·1 + 1·0.5
        assert!((jac.eff_mass() - 0.5 / 1.5).abs() < 1e-6);
    }

    #[test]
    fn screw_adds_pitch_to_angular_parts() {
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let mut jac = OneLinTwoAngJacobian::ZERO;
        build_linear_and_rhs_for_screw(
            &a,
            &b,
            v(0.0, 0.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0, 0.0),
            1.0,
            1.0,
            0.5,
            &mut jac,
        );
        // cross0 = 0 + 0.5·x̂, cross1 = x̂×(1,0,0) − 0.5·x̂ = −0.5·x̂
        assert_eq!(xyz(&jac.angular[0]), [0.5, 0.0, 0.0]);
        assert_eq!(xyz(&jac.angular[1]), [-0.5, 0.0, 0.0]);
        assert!((jac.rhs() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn inv_jac01_inverts_the_diagonal() {
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let mut jac = [OneLinTwoAngJacobian::ZERO, OneLinTwoAngJacobian::ZERO];
        for j in jac.iter_mut() {
            j.linear = v(1.0, 0.0, 0.0, 0.0);
            j.set_user_value(6.0);
        }
        // Same direction => nonDiag = 6, denom = 6·6 − 6·6 = 0 → guard needed.
        // Orthogonal rows instead: nonDiag = 0, invDet = damping / 36.
        jac[1].linear = v(0.0, 1.0, 0.0, 0.0);
        let off = get_inv_jac01(&a, &b, &mut jac, 1.0, 1.0);
        assert!(off.abs() < 1e-6);
        assert!((jac[0].user_value() - 6.0 / 36.0).abs() < 1e-6);
        assert!((jac[1].user_value() - 6.0 / 36.0).abs() < 1e-6);
    }

    #[test]
    fn inv_jac01_inverts_a_nonzero_off_diagonal() {
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 4.0], [0.0, 0.0, 0.0]);
        let mut jac = [OneLinTwoAngJacobian::ZERO, OneLinTwoAngJacobian::ZERO];
        for j in jac.iter_mut() {
            // Same direction => nonDiag = 2 + 4 = 6.
            j.linear = v(1.0, 0.0, 0.0, 0.0);
        }
        jac[0].set_user_value(6.0);
        jac[1].set_user_value(12.0);

        // denom = 6·12 − 6·6 = 36, invDet = 1/36
        let off = get_inv_jac01(&a, &b, &mut jac, 1.0, 1.0);
        assert!((off + 6.0 / 36.0).abs() < 1e-6);
        assert!((jac[0].user_value() - 12.0 / 36.0).abs() < 1e-6);
        assert!((jac[1].user_value() - 6.0 / 36.0).abs() < 1e-6);
    }

    #[test]
    fn rotate_quat_matches_a_90_degree_z_rotation() {
        use crate::phys_solver::constraint_atom::atom::Quaternion;
        let q = Quaternion {
            x: 0.0,
            y: 0.0,
            z: core::f32::consts::FRAC_1_SQRT_2,
            w: core::f32::consts::FRAC_1_SQRT_2,
        };
        let got = rotate_quat(q, v(1.0, 0.0, 0.0, 0.0));
        assert!((xyz(&got)[0] - 0.0).abs() < 1e-6);
        assert!((xyz(&got)[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rotation_uses_core_from_world() {
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        // 90° about Z maps +x to +y: a transposed matrix would leave x alone.
        let mut a_rot = a;
        a_rot.core_from_world =
            Mat3::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), core::f32::consts::FRAC_PI_2);
        let mut jac = TwoAngJacobian::ZERO;
        build_angular_jacobian(&a_rot, &b, v(1.0, 0.0, 0.0, 0.0), 1.0, &mut jac);
        let got = xyz(&jac.angular[0]);
        assert!((got[0] - 0.0).abs() < 1e-6 && (got[1] - 1.0).abs() < 1e-6);
        // Body B is unrotated, so its direction stays +x (negated).
        let got_b = xyz(&jac.angular[1]);
        assert!((got_b[0] + 1.0).abs() < 1e-6 && (got_b[1]).abs() < 1e-6);
    }

    #[test]
    fn pivot_is_relative_to_body_b_com() {
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        // Body B's COM sits at the pivot, so the relative offset is zero.
        let b = body([1.0, 1.0, 1.0, 2.0], [1.0, 0.0, 0.0]);
        let mut jac = OneLinTwoAngJacobian::ZERO;
        build_linear_jacobian_two_pivots(
            &a,
            &b,
            v(0.0, 0.0, 0.0, 0.0),
            v(1.0, 0.0, 0.0, 0.0),
            v(0.0, 1.0, 0.0, 0.0),
            1.0,
            &mut jac,
        );
        assert_eq!(xyz(&jac.angular[1]), [0.0, 0.0, 0.0]);
    }
}
