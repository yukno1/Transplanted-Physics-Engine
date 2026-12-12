//! Jacobian element structs (`hknpJacobianElement.h`).
//!
//! The constraint solver's Jacobian is a set of packed `hkVector4`s: a linear
//! part (direction + right-hand side in `.w`) and one/two angular parts
//! (axis × arm; `.w` holds the effective mass in `angular[0]` and a
//! schema-specific user value / angular RHS in `angular[1]`).
//!
//! This phase ports the *layout* and the trivial accessors. The diagonal /
//! non-diagonal effective-mass products (`getDiag`, `getNonDiag`,
//! `getAngularDiag`, `computeDiag`) depend on the accumulator's `m_invMasses`
//! semantics and the exact fused-multiply/add order, so they land in **P3**
//! together with the atom→schema builders. See [`crate::phys_solver::constraint_atom::schema`].

use crate::phys_solver::constraint_atom::atom::Vector4;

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

// Superseded by the P3 diag/non-diag port; the trivial accessors above are
// what P1b needs for layout/round-trip. `hknpJacobianBuilder` and the
// `getDiag`/`getNonDiag` products land in P3.

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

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
}
