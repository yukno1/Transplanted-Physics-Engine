//! 1D bilateral Jacobian schemas (`hknpJacobian1dBilateralSchema.h`).
//!
//! A single bilateral DOF with (optionally) an impulse limit, or with a
//! user-supplied `tau`/`damping` pair instead of the world factors.

use super::element::OneLinTwoAngJacobian;
use super::{JacobianSchema, SchemaType};
use crate::phys_solver::constraint_atom::atom::REAL_MAX;

/// `hknpJacobian1dBilateralSchema` — 48 bytes.
///
/// A plain bilateral row reuses this layout for
/// [`SchemaType::BilateralWithImpulseLimit`], storing the max impulse in the
/// Jacobian's `userValue` (`angular[1].w`) and switching the type byte.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bilateral1DSchema {
    pub jac: OneLinTwoAngJacobian,
}

impl Bilateral1DSchema {
    /// `init1dBilateral` — the `maxImpulse == HK_REAL_MAX` fast path stores
    /// [`SchemaType::Bilateral1D`]; any other value stores the limit and marks
    /// [`SchemaType::BilateralWithImpulseLimit`].
    pub fn init_1d_bilateral(&mut self, jac: OneLinTwoAngJacobian, max_impulse: f32) {
        self.jac = jac;
        if max_impulse == REAL_MAX {
            self.set_type(SchemaType::Bilateral1D);
        } else {
            self.jac.set_user_value(max_impulse);
            self.set_type(SchemaType::BilateralWithImpulseLimit);
        }
    }
}

impl JacobianSchema for Bilateral1DSchema {
    const TYPE: SchemaType = SchemaType::Bilateral1D;
}

impl Default for Bilateral1DSchema {
    fn default() -> Self {
        Self {
            jac: OneLinTwoAngJacobian::ZERO,
        }
    }
}

/// `hknpJacobian1dBilateralUserTauSchema` — 64 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BilateralUserTau1DSchema {
    pub jac: OneLinTwoAngJacobian,
    pub tau: f32,
    pub damping: f32,
    pub padding: [f32; 2],
}

impl BilateralUserTau1DSchema {
    /// `init1dBilateralUserTau`.
    pub fn init_1d_bilateral_user_tau(
        &mut self,
        jac: OneLinTwoAngJacobian,
        tau: f32,
        damping: f32,
    ) {
        self.jac = jac;
        self.tau = tau;
        self.damping = damping;
        self.set_type(SchemaType::BilateralUserTau1D);
    }
}

impl JacobianSchema for BilateralUserTau1DSchema {
    const TYPE: SchemaType = SchemaType::BilateralUserTau1D;
}

impl Default for BilateralUserTau1DSchema {
    fn default() -> Self {
        Self {
            jac: OneLinTwoAngJacobian::ZERO,
            tau: 0.0,
            damping: 0.0,
            padding: [0.0; 2],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn bilateral_layouts_match_sdk() {
        assert_eq!(
            (
                size_of::<Bilateral1DSchema>(),
                align_of::<Bilateral1DSchema>()
            ),
            (48, 16)
        );
        assert_eq!(
            (
                size_of::<BilateralUserTau1DSchema>(),
                align_of::<BilateralUserTau1DSchema>()
            ),
            (64, 16)
        );
    }

    #[test]
    fn bilateral_init_selects_type_by_impulse_limit() {
        let jac = OneLinTwoAngJacobian::ZERO;
        let mut plain = Bilateral1DSchema::default();
        plain.init_1d_bilateral(jac, REAL_MAX);
        assert_eq!(plain.get_type(), SchemaType::Bilateral1D);

        let mut limited = Bilateral1DSchema::default();
        limited.init_1d_bilateral(jac, 42.0);
        assert_eq!(limited.get_type(), SchemaType::BilateralWithImpulseLimit);
        assert_eq!(limited.jac.user_value(), 42.0);
    }

    #[test]
    fn bilateral_user_tau_init_roundtrip() {
        let mut s = BilateralUserTau1DSchema::default();
        s.init_1d_bilateral_user_tau(OneLinTwoAngJacobian::ZERO, 0.8, 0.9);
        assert_eq!(s.get_type(), SchemaType::BilateralUserTau1D);
        assert_eq!((s.tau, s.damping), (0.8, 0.9));
    }
}
