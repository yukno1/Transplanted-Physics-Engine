//! Bridge atoms — custom constraints that build their Jacobians by calling back
//! into a `hknpConstraintData`.
//!
//! Ports `original/Physics/Source/Physics/Physics/Dynamics/Constraint/Atom/Bridge/hknpBridgeConstraintAtom.h`.
//! A bridge atom is always the last atom in a constraint's atom list; it reports
//! its own results via the `m_numSolverResults` slot (the base returns the
//! sentinel 100000 so any accidental aggregation crashes).

use super::atom::{AtomType, ConstraintAtom, PtrSlot};
use super::info::ConstraintInfo;

/// Sentinel result count from the bridge base (`hknpBridgeConstraintAtomBase::numSolverResults`).
pub const BRIDGE_SENTINEL_RESULTS: i32 = 100_000;

/// `hknpBridgeConstraintAtomBase` (TYPE_BRIDGE).
///
/// Unlike every other atom, this one refuses to participate in result-sum
/// aggregation: `num_solver_results` returns 100000 so any caller that
/// accidentally adds it is caught immediately.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BridgeAtomBase {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    /// `hknpConstraintAtomBuildJacobianFunc` (`+nosave +overridetype(void*)`).
    pub build_jacobian_func: PtrSlot,
    /// `hkViewPtr<hknpConstraintData>` non-owned view of the owning data.
    pub constraint_data: PtrSlot,
}

impl Default for BridgeAtomBase {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeBridge,
            _base_pad: [0; 14],
            build_jacobian_func: PtrSlot::default(),
            constraint_data: PtrSlot::default(),
        }
    }
}

impl ConstraintAtom for BridgeAtomBase {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeBridge
    }
    fn num_solver_results(&self) -> i32 {
        BRIDGE_SENTINEL_RESULTS
    }
    fn add_to_constraint_info(&self, _info: &mut ConstraintInfo) {}
}

/// `hknpBridgeConstraintAtom` (TYPE_BRIDGE) — a bridge atom with a real result
/// count.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BridgeAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub build_jacobian_func: PtrSlot,
    pub constraint_data: PtrSlot,
    pub num_solver_results: i32,
}

impl Default for BridgeAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeBridge,
            _base_pad: [0; 14],
            build_jacobian_func: PtrSlot::default(),
            constraint_data: PtrSlot::default(),
            num_solver_results: 0,
        }
    }
}

impl ConstraintAtom for BridgeAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeBridge
    }
    fn num_solver_results(&self) -> i32 {
        self.num_solver_results
    }
    fn add_to_constraint_info(&self, _info: &mut ConstraintInfo) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn bridge_layout_matches_sdk() {
        assert_eq!(size_of::<BridgeAtomBase>(), 32);
        assert_eq!(align_of::<BridgeAtomBase>(), 16);
        assert_eq!(size_of::<BridgeAtom>(), 48);
        assert_eq!(align_of::<BridgeAtom>(), 16);
    }

    #[test]
    fn bridge_base_reports_sentinel() {
        assert_eq!(
            BridgeAtomBase::default().num_solver_results(),
            BRIDGE_SENTINEL_RESULTS
        );
    }

    #[test]
    fn bridge_derived_reports_its_own_count() {
        let atom = BridgeAtom {
            num_solver_results: 7,
            ..Default::default()
        };
        assert_eq!(atom.num_solver_results(), 7);
    }
}
