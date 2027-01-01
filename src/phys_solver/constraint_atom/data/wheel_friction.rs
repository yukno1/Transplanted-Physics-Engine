//! `hknpWheelFrictionConstraintData` — wheel tyre friction, with the solver
//! outputs stored inside the atom and a shared external `Axle`.
//!
//! Ports `original/.../Data/WheelFriction/hknpWheelFrictionConstraintData.{h,cpp}`
//! and `hknpWheelFrictionConstraintAtom::Axle` from
//! `Constraint/Atom/hknpConstraintAtom.h`.
//! Atom order: SetLocalTransforms → WheelFriction.
//!
//! Per the plan this family is data + clone only: it has no Jacobian build
//! path in the SDK, so it is marked blocked for the solver phases.

use std::sync::{Arc, Mutex};

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    get_constraint_info_util, make_value_clone, pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::atom::{
    Atom, REAL_MAX, SetLocalTransformsAtom, WheelFrictionAtom,
};

/// `hknpWheelFrictionConstraintAtom::Axle` — state shared by every wheel
/// friction constraint mounted on the same axle.
///
/// The C++ object is user-owned and referenced by raw pointer; the Rust port
/// shares it as `Arc<Mutex<..>>` (the solver phases never build this family,
/// so the lock only guards the data API).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WheelFrictionAxle {
    /// `m_spinVelocity`.
    pub spin_velocity: f32,
    /// `m_sumVelocity` — solver integration accumulator.
    pub sum_velocity: f32,
    /// `m_numWheels`.
    pub num_wheels: i32,
    /// `m_wheelsSolved`.
    pub wheels_solved: i32,
    /// `m_stepsSolved`.
    pub steps_solved: i32,
    /// `m_invInertia`.
    pub inv_inertia: f32,
    /// `m_inertia` — derived from `inv_inertia`.
    pub inertia: f32,
    /// `m_impulseScaling` — scales the impulse applied to body B.
    pub impulse_scaling: f32,
    /// `m_impulseMax` — clips the impulse applied to body B.
    pub impulse_max: f32,
    /// `m_isFixed` (`hkBool`).
    pub is_fixed: bool,
    /// `m_numWheelsOnGround`.
    pub num_wheels_on_ground: i32,
}

impl WheelFrictionAxle {
    /// `init(numWheels, invInertia)`.
    pub fn init(&mut self, num_wheels: i32, inv_inertia: f32) {
        self.num_wheels = num_wheels;
        self.set_inv_inertia(inv_inertia);

        self.spin_velocity = 0.0;
        self.sum_velocity = 0.0;
        self.wheels_solved = 0;
        self.steps_solved = 0;
        self.is_fixed = false;
        self.impulse_scaling = 1.0;
        self.impulse_max = REAL_MAX;
        self.num_wheels_on_ground = 0;
    }

    /// `setInvInertia(invInertia)` — `inertia` is `1/invInertia`, or 0 when
    /// the inverse is 0.
    pub fn set_inv_inertia(&mut self, inv_inertia: f32) {
        self.inv_inertia = inv_inertia;
        if inv_inertia == 0.0 {
            self.inertia = 0.0;
        } else {
            self.inertia = 1.0 / inv_inertia;
        }
    }

    /// `setImpulseScaling(impulseScaling, impulseMax)`.
    pub fn set_impulse_scaling(&mut self, impulse_scaling: f32, impulse_max: f32) {
        self.impulse_scaling = impulse_scaling;
        self.impulse_max = impulse_max;
    }
}

/// `hknpWheelFrictionConstraintData::Runtime` — empty: the solver outputs are
/// stored inside the atom. The C++ type is an empty struct (`sizeof == 1`);
/// the port keeps the same one-byte footprint so `getRuntimeInfo` matches.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Runtime {
    _empty: u8,
}

/// `hknpWheelFrictionConstraintData::Atoms` — the two packed atoms.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Atoms {
    pub transforms: SetLocalTransformsAtom,
    pub friction: WheelFrictionAtom,
}

/// The wheel-friction constraint data.
#[derive(Clone, Debug)]
pub struct WheelFrictionConstraintData {
    pub atoms: Atoms,
    /// The shared axle (`m_atoms.m_friction.m_axle`, a `hkRelPtr` in C++);
    /// the atom keeps only a layout-only pointer slot.
    pub axle: Option<Arc<Mutex<WheelFrictionAxle>>>,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl PartialEq for WheelFrictionConstraintData {
    fn eq(&self, other: &Self) -> bool {
        self.atoms == other.atoms
            && match (&self.axle, &other.axle) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
            && self.num_non_directly_solved_atoms == other.num_non_directly_solved_atoms
    }
}

impl Default for WheelFrictionConstraintData {
    /// Mirrors the C++ constructor: only the axle pointer is cleared; every
    /// other atom field keeps its atom default.
    fn default() -> Self {
        Self {
            atoms: Atoms::default(),
            axle: None,
            num_non_directly_solved_atoms: 0,
        }
    }
}

impl WheelFrictionConstraintData {
    /// The ordered atom stream (`getAtoms()`): transforms → friction.
    fn atom_stream(&self) -> [Atom; 2] {
        [
            Atom::SetLocalTransforms(self.atoms.transforms),
            Atom::WheelFriction(self.atoms.friction),
        ]
    }

    /// `init(axle, radius)` — binds the shared axle and sets the friction
    /// axes (`forward = 1`, `side = 2`) with unlimited friction force.
    pub fn init(&mut self, axle: Arc<Mutex<WheelFrictionAxle>>, radius: f32) {
        self.axle = Some(axle);
        self.atoms.friction.forward_axis = 1;
        self.atoms.friction.side_axis = 2;
        self.atoms.friction.max_friction_force = REAL_MAX;
        self.atoms.friction.is_enabled = 1;
        self.atoms.friction.radius = radius;
    }

    // `setInWorldSpace` needs the body transforms to build the constraint
    // bases (`base_math`), landing in P5 with the family API batch.

    /// `setMaxFrictionForce(maxFrictionForce)`.
    pub fn set_max_friction_force(&mut self, max_friction_force: f32) {
        self.atoms.friction.max_friction_force = max_friction_force;
    }

    /// `setTorque(torque)`.
    pub fn set_torque(&mut self, torque: f32) {
        self.atoms.friction.torque = torque;
    }

    /// `getSpinVelocity()` — `None` before `init`.
    pub fn get_spin_velocity(&self) -> Option<f32> {
        self.with_axle(|axle| axle.spin_velocity)
    }

    /// `setSpinVelocity(spinVelocity)` — no-op before `init`.
    pub fn set_spin_velocity(&mut self, spin_velocity: f32) {
        self.with_axle(|axle| axle.spin_velocity = spin_velocity);
    }

    /// `setInvInertia(invInertia)` — no-op before `init`.
    pub fn set_inv_inertia(&mut self, inv_inertia: f32) {
        self.with_axle(|axle| axle.set_inv_inertia(inv_inertia));
    }

    /// `setImpulseScaling(impulseScaling, impulseMax)` — no-op before `init`.
    pub fn set_impulse_scaling(&mut self, impulse_scaling: f32, impulse_max: f32) {
        self.with_axle(|axle| axle.set_impulse_scaling(impulse_scaling, impulse_max));
    }

    /// `getForwardFrictionImpulse()`.
    pub fn get_forward_friction_impulse(&self) -> f32 {
        self.atoms.friction.friction_impulse[0]
    }

    /// `getSideFrictionImpulse()`.
    pub fn get_side_friction_impulse(&self) -> f32 {
        self.atoms.friction.friction_impulse[1]
    }

    /// `getForwardSlipImpulse()`.
    pub fn get_forward_slip_impulse(&self) -> f32 {
        self.atoms.friction.slip_impulse[0]
    }

    /// `getSideSlipImpulse()`.
    pub fn get_side_slip_impulse(&self) -> f32 {
        self.atoms.friction.slip_impulse[1]
    }

    /// `resetSolverData()` — clear the four stored impulses.
    pub fn reset_solver_data(&mut self) {
        self.atoms.friction.friction_impulse = [0.0; 2];
        self.atoms.friction.slip_impulse = [0.0; 2];
    }

    /// Runs `f` on the axle when one is bound.
    fn with_axle<R>(&self, f: impl FnOnce(&mut WheelFrictionAxle) -> R) -> Option<R> {
        self.axle.as_ref().map(|axle| {
            // A poisoned lock still yields the state; the solver never runs
            // this family, so poisoning only happens on an unrelated panic.
            let mut guard = axle.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            f(&mut guard)
        })
    }
}

impl ConstraintData for WheelFrictionConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::WheelFriction
    }

    fn get_constraint_info(&self, out: &mut ConstraintInfo) {
        let atoms = self.atom_stream();
        get_constraint_info_util(&atoms, self.num_non_directly_solved_atoms(), out);
    }

    fn atom_vec(&self) -> Vec<Atom> {
        self.atom_stream().to_vec()
    }

    fn num_non_directly_solved_atoms(&self) -> i32 {
        self.num_non_directly_solved_atoms.into()
    }

    fn set_num_non_directly_solved_atoms(&mut self, n: i32) {
        self.num_non_directly_solved_atoms = pack_num_non_directly_solved_atoms(n);
    }

    fn clear_num_non_directly_solved_atoms(&mut self) {
        self.num_non_directly_solved_atoms = 0;
    }

    fn make_clone(
        &self,
        _mode: CloneMode,
        map: Option<&mut ClonedObjectMap>,
    ) -> Arc<dyn ConstraintData> {
        // The axle's lifetime is user-managed and cannot be deep-copied, so
        // the clone always shares it (the C++ shallow-copies the raw pointer).
        make_value_clone(self, map)
    }

    fn is_valid(&self) -> bool {
        // `init()` must have been called.
        self.axle.is_some()
    }

    fn get_runtime_info(&self, want_runtime: bool, out: &mut RuntimeInfo) {
        if want_runtime {
            out.num_solver_results = 0;
            out.size_of_external_runtime = core::mem::size_of::<Runtime>() as i32;
        } else {
            *out = RuntimeInfo::default();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_solver::constraint_atom::atom::AtomType;
    use core::mem::size_of;

    #[test]
    fn atom_stream_order_matches_sdk() {
        let data = WheelFrictionConstraintData::default();
        assert_eq!(
            data.atom_stream().map(|a| a.atom_type()),
            [
                AtomType::TypeSetLocalTransforms,
                AtomType::TypeWheelFriction
            ]
        );
    }

    #[test]
    fn runtime_is_one_byte_empty_struct() {
        // C++ empty struct: sizeof == 1.
        assert_eq!(size_of::<Runtime>(), 1);
    }

    #[test]
    fn defaults_match_ctor() {
        let data = WheelFrictionConstraintData::default();
        // The C++ ctor leaves the transforms uninitialized (the atom ctor only
        // sets the type); the Rust atom default zeroes them.
        assert_eq!(data.atoms.transforms, SetLocalTransformsAtom::default());
        // The atom ctor enables friction and zeroes the outputs, but leaves
        // every other field at its default.
        assert_eq!(data.atoms.friction.is_enabled, 1);
        assert_eq!(data.atoms.friction.forward_axis, 0);
        assert_eq!(data.atoms.friction.side_axis, 0);
        assert_eq!(data.atoms.friction.radius, 0.0);
        assert_eq!(data.atoms.friction.max_friction_force, 0.0);
        assert_eq!(data.atoms.friction.friction_impulse, [0.0; 2]);
        assert_eq!(data.atoms.friction.slip_impulse, [0.0; 2]);
        assert!(data.axle.is_none());
        assert!(!data.is_valid());
    }

    #[test]
    fn init_sets_friction_fields_and_validity() {
        let mut data = WheelFrictionConstraintData::default();
        let axle = Arc::new(Mutex::new(WheelFrictionAxle::default()));
        data.init(Arc::clone(&axle), 0.35);

        assert!(data.is_valid());
        assert_eq!(data.atoms.friction.forward_axis, 1);
        assert_eq!(data.atoms.friction.side_axis, 2);
        assert_eq!(data.atoms.friction.max_friction_force, REAL_MAX);
        assert_eq!(data.atoms.friction.is_enabled, 1);
        assert_eq!(data.atoms.friction.radius, 0.35);

        // The axle state round-trips through the handle.
        data.set_spin_velocity(2.5);
        assert_eq!(data.get_spin_velocity(), Some(2.5));
        assert_eq!(axle.lock().unwrap().spin_velocity, 2.5);
    }

    #[test]
    fn axle_helpers_match_sdk() {
        let mut axle = WheelFrictionAxle::default();
        axle.init(2, 4.0);
        assert_eq!(axle.num_wheels, 2);
        assert_eq!(axle.inv_inertia, 4.0);
        assert_eq!(axle.inertia, 0.25);
        assert_eq!(axle.impulse_scaling, 1.0);
        assert_eq!(axle.impulse_max, REAL_MAX);
        assert!(!axle.is_fixed);

        axle.set_inv_inertia(0.0);
        assert_eq!(axle.inertia, 0.0);

        axle.set_impulse_scaling(0.5, 10.0);
        assert_eq!(axle.impulse_scaling, 0.5);
        assert_eq!(axle.impulse_max, 10.0);
    }

    #[test]
    fn setters_before_init_are_noops() {
        let mut data = WheelFrictionConstraintData::default();
        data.set_spin_velocity(1.0);
        assert_eq!(data.get_spin_velocity(), None);
        data.set_inv_inertia(1.0);
        data.set_impulse_scaling(1.0, 1.0);
        assert!(!data.is_valid());
    }

    #[test]
    fn constraint_info_matches_sdk() {
        let data = WheelFrictionConstraintData::default();
        assert_eq!(data.constraint_type(), ConstraintType::WheelFriction);

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);

        // Header 32 + WheelFriction 112.
        assert_eq!(info.info.size_of_schemas, 144);
        assert_eq!(info.info.num_solver_results, 0);
        assert_eq!(info.info.num_solver_elem_temps, 2);
        // SetLocalTransforms 144 + WheelFriction 64.
        assert_eq!(info.size_of_all_atoms, 208);
        assert_eq!(info.extra_schema_size, 0);
    }

    #[test]
    fn runtime_info_reports_one_byte_when_requested() {
        let data = WheelFrictionConstraintData::default();
        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 0);
        assert_eq!(want.size_of_external_runtime, 1);

        let mut no_want = RuntimeInfo::default();
        data.get_runtime_info(false, &mut no_want);
        assert_eq!(no_want, RuntimeInfo::default());
    }

    #[test]
    fn impulses_roundtrip_and_reset() {
        let mut data = WheelFrictionConstraintData::default();
        data.atoms.friction.friction_impulse = [3.0, 4.0];
        data.atoms.friction.slip_impulse = [5.0, 6.0];
        assert_eq!(data.get_forward_friction_impulse(), 3.0);
        assert_eq!(data.get_side_friction_impulse(), 4.0);
        assert_eq!(data.get_forward_slip_impulse(), 5.0);
        assert_eq!(data.get_side_slip_impulse(), 6.0);

        data.reset_solver_data();
        assert_eq!(data.get_forward_friction_impulse(), 0.0);
        assert_eq!(data.get_side_slip_impulse(), 0.0);
    }

    #[test]
    fn clone_shares_the_axle_and_dedups() {
        let mut data = WheelFrictionConstraintData::default();
        let axle = Arc::new(Mutex::new(WheelFrictionAxle::default()));
        data.init(Arc::clone(&axle), 0.5);

        let mut map = ClonedObjectMap::default();
        let a = data.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
        let b = data.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&a, &b));

        // The axle is shared, never deep-copied, even in deep-copy mode.
        let copy = data.clone();
        assert!(Arc::ptr_eq(copy.axle.as_ref().unwrap(), &axle));
        assert_eq!(copy, data);

        // Mutating through one handle is visible through the other.
        data.set_spin_velocity(1.25);
        assert_eq!(copy.get_spin_velocity(), Some(1.25));
    }
}
