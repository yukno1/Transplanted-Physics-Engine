//! Jacobian element structs (`hknpJacobianElement.h`).
//!
//! The constraint solver's Jacobian is a set of packed `hkVector4`s: a linear
//! part (direction + right-hand side in `.w`) and one/two angular parts
//! (axis × arm; `.w` holds the effective mass in `angular[0]` and a
//! schema-specific user value / angular RHS in `angular[1]`).
//!
//! P1b ports the *layout* and the trivial accessors; P3a adds the diagonal /
//! non-diagonal effective-mass products (`getDiag`, `getNonDiag`,
//! `getAngularDiag`, `computeDiag`) on top of the accumulator's `m_invMasses`
//! semantics (xyz = diagonal inverse inertia, w = inverse mass) and the SDK's
//! exact add order. See [`crate::phys_solver::constraint_atom::schema`].

use crate::base_math::Vec4;
use crate::phys_solver::constraint_atom::atom::Vector4;
use crate::phys_solver::constraint_atom::solver::body::AtomSolverBody;

/// `hknp2AngJacobian` — a purely angular 1-DOF Jacobian (32 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoAngJacobian {
    /// `angular[0].w` is the inverse Jacobian diagonal (effective mass);
    /// `angular[1].w` usage depends on the enclosing schema.
    pub angular: [Vector4; 2],
}

impl TwoAngJacobian {
    pub const ZERO: Self = Self {
        angular: [Vector4::ZERO, Vector4::ZERO],
    };

    /// `getEffMass()` — reads `angular[0].w`.
    pub fn eff_mass(&self) -> f32 {
        self.angular[0].w
    }

    /// `setEffMass(v)`.
    pub fn set_eff_mass(&mut self, v: f32) {
        self.angular[0].w = v;
    }

    /// `setAngularRhs(v)` — `angular[1].w`.
    pub fn set_angular_rhs(&mut self, v: f32) {
        self.angular[1].w = v;
    }
}

impl Default for TwoAngJacobian {
    fn default() -> Self {
        Self::ZERO
    }
}

/// `hknp1Lin2AngJacobian` — a 1-linear + 2-angular Jacobian (48 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OneLinTwoAngJacobian {
    /// Linear part; `.w` is the right-hand side.
    pub linear: Vector4,
    /// Angular parts; `angular[0].w` is the effective mass, `angular[1].w` a
    /// schema-specific user value.
    pub angular: [Vector4; 2],
}

impl OneLinTwoAngJacobian {
    pub const ZERO: Self = Self {
        linear: Vector4::ZERO,
        angular: [Vector4::ZERO, Vector4::ZERO],
    };

    /// `setRHS(v)` — `linear.w`.
    pub fn set_rhs(&mut self, v: f32) {
        self.linear.w = v;
    }

    /// `getRHS()`.
    pub fn rhs(&self) -> f32 {
        self.linear.w
    }

    /// `getEffMass()` — `angular[0].w`.
    pub fn eff_mass(&self) -> f32 {
        self.angular[0].w
    }

    /// `setEffMass(v)`.
    pub fn set_eff_mass(&mut self, v: f32) {
        self.angular[0].w = v;
    }

    /// `setUserValue(v)` — `angular[1].w`.
    pub fn set_user_value(&mut self, v: f32) {
        self.angular[1].w = v;
    }

    /// `getUserValue()`.
    pub fn user_value(&self) -> f32 {
        self.angular[1].w
    }
}

impl Default for OneLinTwoAngJacobian {
    fn default() -> Self {
        Self::ZERO
    }
}

/// `hknp2Lin2AngJacobian` — a 2-linear + 2-angular Jacobian (64 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoLinTwoAngJacobian {
    /// `linear[0].w` is the RHS, `linear[1].w` is `userValue0`.
    pub linear: [Vector4; 2],
    /// `angular[0].w` is the effective mass, `angular[1].w` is `userValue1`.
    pub angular: [Vector4; 2],
}

impl TwoLinTwoAngJacobian {
    pub const ZERO: Self = Self {
        linear: [Vector4::ZERO, Vector4::ZERO],
        angular: [Vector4::ZERO, Vector4::ZERO],
    };

    /// `setRHS(v)` — `linear[0].w`.
    pub fn set_rhs(&mut self, v: f32) {
        self.linear[0].w = v;
    }

    /// `setEffMass(v)` — `angular[0].w`.
    pub fn set_eff_mass(&mut self, v: f32) {
        self.angular[0].w = v;
    }

    /// `setUserValue0(v)` — `linear[1].w`.
    pub fn set_user_value0(&mut self, v: f32) {
        self.linear[1].w = v;
    }

    /// `setUserValue1(v)` — `angular[1].w`.
    pub fn set_user_value1(&mut self, v: f32) {
        self.angular[1].w = v;
    }
}

impl Default for TwoLinTwoAngJacobian {
    fn default() -> Self {
        Self::ZERO
    }
}

/// `hknpJacDouble2Bil` — two bilateral 1D Jacobians (96 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Double2BilJacobian {
    pub jac0: OneLinTwoAngJacobian,
    pub jac1: OneLinTwoAngJacobian,
}

impl Default for Double2BilJacobian {
    fn default() -> Self {
        Self {
            jac0: OneLinTwoAngJacobian::ZERO,
            jac1: OneLinTwoAngJacobian::ZERO,
        }
    }
}

/// `hknpJacTriple2Bil1Ang` — two bilateral + one angular Jacobian (128 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Triple2Bil1AngJacobian {
    pub jac0: OneLinTwoAngJacobian,
    pub jac1: OneLinTwoAngJacobian,
    pub jac2: TwoAngJacobian,
}

impl Default for Triple2Bil1AngJacobian {
    fn default() -> Self {
        Self {
            jac0: OneLinTwoAngJacobian::ZERO,
            jac1: OneLinTwoAngJacobian::ZERO,
            jac2: TwoAngJacobian::ZERO,
        }
    }
}

// ---------------------------------------------------------------------------
// diag / non-diag products (P3a)
// ---------------------------------------------------------------------------

/// `HK_REAL_EPSILON` (`hkTrait::NumericLimits<hkFloat32>::epsilon()`).
const EPS: f32 = f32::EPSILON;

/// `HK_QUADREAL_EPS_SQRD` — `HK_FLOAT_EPSILON * HK_FLOAT_EPSILON` (2⁻⁴⁶),
/// the "eps squared, really really tiny number" of the SDK constant table.
const EPS_SQRD: f32 = f32::EPSILON * f32::EPSILON;

fn sq(v: &Vector4) -> Vector4 {
    Vector4 {
        x: v.x * v.x,
        y: v.y * v.y,
        z: v.z * v.z,
        w: v.w * v.w,
    }
}

fn mul(a: &Vector4, b: &Vector4) -> Vector4 {
    Vector4 {
        x: a.x * b.x,
        y: a.y * b.y,
        z: a.z * b.z,
        w: a.w * b.w,
    }
}

fn add(a: &Vector4, b: &Vector4) -> Vector4 {
    Vector4 {
        x: a.x + b.x,
        y: a.y + b.y,
        z: a.z + b.z,
        w: a.w + b.w,
    }
}

fn sub(a: &Vector4, b: &Vector4) -> Vector4 {
    Vector4 {
        x: a.x - b.x,
        y: a.y - b.y,
        z: a.z - b.z,
        w: a.w - b.w,
    }
}

/// Body inverse inertia/mass (`base_math::Vec4`) as an atom `Vector4`.
fn body_inv(v: &Vec4) -> Vector4 {
    Vector4 {
        x: v.x,
        y: v.y,
        z: v.z,
        w: v.w,
    }
}

fn broadcast(v: f32) -> Vector4 {
    Vector4 {
        x: v,
        y: v,
        z: v,
        w: v,
    }
}

/// `horizontalAdd<3>()` — x + y + z.
fn hadd3(v: &Vector4) -> f32 {
    v.x + v.y + v.z
}

/// `horizontalAdd<4>()` — the SDK documents the association as `((x+y)+(z+w))`
/// (the `_mm_hadd_ps` order), which float addition does not let us reorder.
fn hadd4(v: &Vector4) -> f32 {
    (v.x + v.y) + (v.z + v.w)
}

impl TwoAngJacobian {
    /// `hknp2AngJacobian::getAngularDiag` — `J·(M⁻¹·J)` with `|linear| = 0`.
    ///
    /// `angular[0]` is dotted against body A's inverse inertia, `angular[1]`
    /// against body B's; the `w` lane (inverse mass) does not participate.
    pub fn angular_diag(&self, a: &AtomSolverBody, b: &AtomSolverBody) -> f32 {
        let ang0 = mul(&sq(&self.angular[0]), &body_inv(&a.inverse_inertia_mass));
        let ang1 = mul(&sq(&self.angular[1]), &body_inv(&b.inverse_inertia_mass));
        hadd3(&add(&ang0, &ang1)) + EPS
    }

    /// `hknp2AngJacobian::getNonDiagOptimized` — `Ja·(M⁻¹·Jb)` for two Jacobians
    /// sharing both bodies.
    pub fn non_diag(&self, a: &AtomSolverBody, b: &AtomSolverBody, jac_b: &Self) -> f32 {
        let ang0 = mul(
            &mul(&self.angular[0], &jac_b.angular[0]),
            &body_inv(&a.inverse_inertia_mass),
        );
        let ang1 = mul(
            &mul(&self.angular[1], &jac_b.angular[1]),
            &body_inv(&b.inverse_inertia_mass),
        );
        hadd3(&add(&ang0, &ang1))
    }

    /// `getNonDiagDifferentObjects_With2ndBodyFromFirstObject` — this Jacobian's
    /// body B is the other Jacobian's body A.
    pub fn non_diag_with_2nd_body_from_first_object(
        &self,
        a: &AtomSolverBody,
        jac_b: &Self,
    ) -> f32 {
        let ang0 = mul(
            &mul(&self.angular[1], &jac_b.angular[0]),
            &body_inv(&a.inverse_inertia_mass),
        );
        hadd3(&ang0)
    }
}

impl OneLinTwoAngJacobian {
    /// `hknp1Lin2AngJacobian::getDiag` → `computeDiag(m_linear0, m_angular[0], m_angular[1], A, B)`.
    ///
    /// The `w` lane is the summed inverse mass (floored at `EPS_SQRD` so the
    /// result is never zero); the linear part must be unit length.
    pub fn diag(&self, a: &AtomSolverBody, b: &AtomSolverBody) -> f32 {
        let mut ang0 = mul(&sq(&self.angular[0]), &body_inv(&a.inverse_inertia_mass));
        let ang1 = mul(&sq(&self.angular[1]), &body_inv(&b.inverse_inertia_mass));
        ang0 = add(&ang0, &ang1);
        let sm = add(
            &body_inv(&a.inverse_inertia_mass),
            &body_inv(&b.inverse_inertia_mass),
        );
        ang0.w = sm.w.max(EPS_SQRD);
        hadd4(&ang0)
    }

    /// `hknp1Lin2AngJacobian::getNonDiag` — `Ja·(M⁻¹·Jb)` for shared bodies.
    pub fn non_diag(&self, a: &AtomSolverBody, b: &AtomSolverBody, jac_b: &Self) -> f32 {
        let lin = mul(&self.linear, &jac_b.linear);
        let ang0 = mul(
            &mul(&self.angular[0], &jac_b.angular[0]),
            &body_inv(&a.inverse_inertia_mass),
        );
        let ang1 = mul(
            &mul(&self.angular[1], &jac_b.angular[1]),
            &body_inv(&b.inverse_inertia_mass),
        );
        let lin0 = mul(&lin, &broadcast(body_inv(&a.inverse_inertia_mass).w));
        let lin1 = mul(&lin, &broadcast(body_inv(&b.inverse_inertia_mass).w));
        hadd3(&add(&add(&ang0, &ang1), &add(&lin0, &lin1)))
    }

    /// `getNonDiagDifferentObjects` — this Jacobian's body B differs from the
    /// other's; only body A is shared.
    pub fn non_diag_different_objects(&self, a: &AtomSolverBody, jac_b: &Self) -> f32 {
        let lin = mul(&self.linear, &jac_b.linear);
        let ang0 = mul(
            &mul(&self.angular[0], &jac_b.angular[0]),
            &body_inv(&a.inverse_inertia_mass),
        );
        let lin0 = mul(&lin, &broadcast(body_inv(&a.inverse_inertia_mass).w));
        hadd3(&add(&ang0, &lin0))
    }

    /// `getNonDiagDifferentObjects_With2ndBodyFromFirstObject` — this Jacobian's
    /// body B is the other's body A; the linear term is subtracted.
    pub fn non_diag_different_objects_with_2nd_body_from_first_object(
        &self,
        a: &AtomSolverBody,
        jac_b: &Self,
    ) -> f32 {
        let lin = mul(&self.linear, &jac_b.linear);
        let ang0 = mul(
            &mul(&self.angular[1], &jac_b.angular[0]),
            &body_inv(&a.inverse_inertia_mass),
        );
        let lin0 = mul(&lin, &broadcast(body_inv(&a.inverse_inertia_mass).w));
        hadd3(&sub(&ang0, &lin0))
    }
}

impl TwoLinTwoAngJacobian {
    /// `hknp2Lin2AngJacobian::getDiag` — the `w` lane adds the (leveraged)
    /// inverse masses plus `EPS`.
    pub fn diag(&self, a: &AtomSolverBody, b: &AtomSolverBody, leverage_ratio: f32) -> f32 {
        let ang0 = mul(&sq(&self.angular[0]), &body_inv(&a.inverse_inertia_mass));
        let ang1 = mul(&sq(&self.angular[1]), &body_inv(&b.inverse_inertia_mass));
        let sum = add(&ang0, &ang1);
        // The SDK precomputes `leverageRatio2 = leverageRatio * leverageRatio`.
        let leverage_ratio2 = leverage_ratio * leverage_ratio;
        let x = body_inv(&a.inverse_inertia_mass).w
            + body_inv(&b.inverse_inertia_mass).w * leverage_ratio2
            + EPS;
        hadd3(&sum) + x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::Mat3;
    use crate::phys_solver::constraint_atom::solver::body::AtomSolverBodyType;
    use core::mem::{align_of, size_of};

    fn body(inv: Vector4) -> AtomSolverBody {
        AtomSolverBody {
            body_type: AtomSolverBodyType::RigidBody,
            gravity_factor: 1.0,
            inverse_inertia_mass: Vec4::new(inv.x, inv.y, inv.z, inv.w),
            linear_velocity: Vec4::ZERO,
            angular_velocity: Vec4::ZERO,
            com: Vec4::ZERO,
            core_from_world: Mat3::IDENTITY,
            core_q_world: crate::phys_solver::constraint_atom::atom::Quaternion::IDENTITY,
        }
    }

    fn v(x: f32, y: f32, z: f32, w: f32) -> Vector4 {
        Vector4 { x, y, z, w }
    }

    #[test]
    fn element_layouts_match_sdk() {
        assert_eq!(
            (size_of::<TwoAngJacobian>(), align_of::<TwoAngJacobian>()),
            (32, 16)
        );
        assert_eq!(
            (
                size_of::<OneLinTwoAngJacobian>(),
                align_of::<OneLinTwoAngJacobian>()
            ),
            (48, 16)
        );
        assert_eq!(
            (
                size_of::<TwoLinTwoAngJacobian>(),
                align_of::<TwoLinTwoAngJacobian>()
            ),
            (64, 16)
        );
        assert_eq!(
            (
                size_of::<Double2BilJacobian>(),
                align_of::<Double2BilJacobian>()
            ),
            (96, 16)
        );
        assert_eq!(
            (
                size_of::<Triple2Bil1AngJacobian>(),
                align_of::<Triple2Bil1AngJacobian>()
            ),
            (128, 16)
        );
    }

    #[test]
    fn accessors_hit_expected_words() {
        let mut j = OneLinTwoAngJacobian::ZERO;
        j.set_rhs(1.5);
        j.set_eff_mass(2.5);
        j.set_user_value(3.5);
        assert_eq!(j.linear.w, 1.5);
        assert_eq!(j.rhs(), 1.5);
        assert_eq!(j.angular[0].w, 2.5);
        assert_eq!(j.eff_mass(), 2.5);
        assert_eq!(j.angular[1].w, 3.5);
        assert_eq!(j.user_value(), 3.5);

        let mut a = TwoAngJacobian::ZERO;
        a.set_eff_mass(7.0);
        a.set_angular_rhs(9.0);
        assert_eq!(a.angular[0].w, 7.0);
        assert_eq!(a.angular[1].w, 9.0);
    }

    #[test]
    fn two_ang_angular_diag_matches_sdk() {
        let a = body(v(1.0, 1.0, 1.0, 2.0));
        let b = body(v(0.5, 0.5, 0.5, 4.0));
        let jac = TwoAngJacobian {
            angular: [v(1.0, 0.0, 0.0, 0.0), v(0.0, 1.0, 0.0, 0.0)],
        };
        // 1²·1 + 1²·0.5 + EPS
        assert!((jac.angular_diag(&a, &b) - 1.5).abs() < 1e-6);
        // The w lane (inverse mass) never participates.
        let jac_w = TwoAngJacobian {
            angular: [v(0.0, 0.0, 0.0, 1.0), v(0.0, 0.0, 0.0, 1.0)],
        };
        assert!(jac_w.angular_diag(&a, &b) < 1e-6);
    }

    #[test]
    fn two_ang_non_diag_matches_sdk() {
        let a = body(v(1.0, 1.0, 1.0, 2.0));
        let b = body(v(0.5, 0.5, 0.5, 4.0));
        let ja = TwoAngJacobian {
            angular: [v(1.0, 0.0, 0.0, 0.0), v(0.0, 1.0, 0.0, 0.0)],
        };
        let jb = TwoAngJacobian {
            angular: [v(0.0, 1.0, 0.0, 0.0), v(1.0, 0.0, 0.0, 0.0)],
        };
        // x̂·ŷ = 0 and ŷ·x̂ = 0, so the shared-body non-diag vanishes.
        assert!(ja.non_diag(&a, &b, &jb).abs() < 1e-6);
        // Aligned angular parts: 1·1·1 + 1·1·0.5
        let jc = TwoAngJacobian {
            angular: [v(1.0, 0.0, 0.0, 0.0), v(0.0, 1.0, 0.0, 0.0)],
        };
        assert!((ja.non_diag(&a, &b, &jc) - 1.5).abs() < 1e-6);
        // 2nd body taken from the first object: ja.angular[1]·jb.angular[0]·mA
        // = ŷ·ŷ·1 = 1
        assert!((ja.non_diag_with_2nd_body_from_first_object(&a, &jb) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn one_lin_two_ang_diag_matches_sdk() {
        let a = body(v(1.0, 1.0, 1.0, 2.0));
        let b = body(v(0.5, 0.5, 0.5, 4.0));
        let jac = OneLinTwoAngJacobian {
            linear: v(1.0, 0.0, 0.0, 0.0),
            angular: [v(1.0, 0.0, 0.0, 0.0), v(0.0, 1.0, 0.0, 0.0)],
        };
        // (1 + 0.5) + (2 + 4) = 7.5
        assert!((jac.diag(&a, &b) - 7.5).abs() < 1e-6);

        // Both bodies fixed: the w lane is floored at EPS_SQRD (2⁻⁴⁶), not zero,
        // so `damping / a` stays finite instead of overflowing to infinity.
        let fixed = body(v(0.0, 0.0, 0.0, 0.0));
        assert_eq!(jac.diag(&fixed, &fixed), EPS_SQRD);
        assert!(0.5 / jac.diag(&fixed, &fixed) < f32::MAX);
    }

    #[test]
    fn one_lin_two_ang_non_diag_matches_sdk() {
        let a = body(v(1.0, 1.0, 1.0, 2.0));
        let b = body(v(0.5, 0.5, 0.5, 4.0));
        let jac = OneLinTwoAngJacobian {
            linear: v(1.0, 0.0, 0.0, 0.0),
            angular: [v(1.0, 0.0, 0.0, 0.0), v(0.0, 1.0, 0.0, 0.0)],
        };
        // lin 2 + 4, ang 1 + 0.5
        assert!((jac.non_diag(&a, &b, &jac) - 7.5).abs() < 1e-6);
        // Different objects: only body A's terms.
        assert!((jac.non_diag_different_objects(&a, &jac) - 3.0).abs() < 1e-6);
        // 2nd body from the first object: ang(1·0 + 0·1)·1 − lin·2 = −2
        assert!(
            (jac.non_diag_different_objects_with_2nd_body_from_first_object(&a, &jac) + 2.0).abs()
                < 1e-6
        );
    }

    #[test]
    fn two_lin_two_ang_diag_matches_sdk() {
        let a = body(v(1.0, 1.0, 1.0, 2.0));
        let b = body(v(0.5, 0.5, 0.5, 4.0));
        let jac = TwoLinTwoAngJacobian {
            linear: [v(1.0, 0.0, 0.0, 0.0), v(0.0, 1.0, 0.0, 0.0)],
            angular: [v(1.0, 0.0, 0.0, 0.0), v(0.0, 1.0, 0.0, 0.0)],
        };
        // (1 + 0.5) + (2 + 4·1²) + EPS = 7.5
        assert!((jac.diag(&a, &b, 1.0) - 7.5).abs() < 1e-6);
        // Leverage 2 scales body B's inverse mass by 4.
        assert!((jac.diag(&a, &b, 2.0) - 19.5).abs() < 1e-5);
    }
}
