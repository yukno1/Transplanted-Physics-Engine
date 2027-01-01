//! The wrapper constraint-data families: `hknpWrappedConstraintData`,
//! `hknpBreakableConstraintData`, and `hknpMalleableConstraintData`.
//!
//! Ports `original/.../Data/Wrapper/` (`hknpWrappedConstraintData.{h,cpp}`,
//! `Breakable/hknpBreakableConstraintData.{h,cpp}`,
//! `Malleable/hknpMalleableConstraintData.{h,cpp}`).
//!
//! # Design mapping
//!
//! * Rust has no inheritance, so the two concrete wrappers carry the shared
//!   `m_constraintData` field themselves and call the shared forwarders below
//!   (the port of `hknpWrappedConstraintDataFunctions`).
//! * `make_clone` deep-copies the wrapped constraint data through the same
//!   [`ClonedObjectMap`], so two wrappers around one shared data share a
//!   single wrapped clone and the wrapped data is never cloned twice.
//! * The C++ mutating forwarder `enableDirectSolver` landed in P4e: like
//!   `updateDirtyAtoms` it is forwarded through [`Arc::get_mut`], so it fails
//!   while the wrapped data is shared. The applied-impulse getters are not in
//!   the trait yet (P7). The P2g 6DOF contract is therefore: compile a 6DOF
//!   data before wrapping it, or keep the wrapped handle uniquely owned; a
//!   shared handle returns `RuntimeUnchanged` and its owner must clone/compile
//!   explicitly.
//! * Breakable's force-exceeded event lands in P6, and Malleable's
//!   `buildJacobian` strength scaling lands with the atom builder in P3.

use std::sync::Arc;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    UpdateAtomsResult, make_clone_adjusted, pack_num_non_directly_solved_atoms,
};
use crate::base_types::HkResult;
use crate::phys_solver::constraint_atom::BuildInput;
use crate::phys_solver::constraint_atom::atom::Atom;
use crate::phys_solver::constraint_atom::bridge::BridgeAtom;
use crate::phys_solver::constraint_atom::schema::SchemaStream;

/// `hknpWrappedConstraintDataFunctions::getConstraintInfo` — forward to the
/// wrapped data.
///
/// The C++ function table dereferences the wrapped pointer unconditionally;
/// the base constructor permits a null pointer, making those calls undefined
/// behaviour. The port instead clears `out` to a default `ConstraintInfo` when
/// the wrapper holds no data.
fn wrapped_constraint_info(wrapped: Option<&Arc<dyn ConstraintData>>, out: &mut ConstraintInfo) {
    match wrapped {
        Some(inner) => inner.get_constraint_info(out),
        None => *out = ConstraintInfo::default(),
    }
}

/// `hknpWrappedConstraintDataFunctions::isValid` — forward to the wrapped
/// data; a null wrapper is invalid instead of crashing.
fn wrapped_is_valid(wrapped: Option<&Arc<dyn ConstraintData>>) -> bool {
    wrapped.is_some_and(|inner| inner.is_valid())
}

/// `hknpWrappedConstraintDataFunctions::getRuntimeInfo` — forward to the
/// wrapped data; a null wrapper reports the default (zero) runtime.
fn wrapped_runtime_info(
    wrapped: Option<&Arc<dyn ConstraintData>>,
    want_runtime: bool,
    out: &mut RuntimeInfo,
) {
    match wrapped {
        Some(inner) => inner.get_runtime_info(want_runtime, out),
        None => *out = RuntimeInfo::default(),
    }
}

/// `hknpWrappedConstraintDataFunctions::updateDirtyAtoms` — forward to the
/// wrapped data.
///
/// The C++ mutates the wrapped data through a raw pointer even when it is
/// shared. The port can only hand out `&mut` while the `Arc` is uniquely
/// owned; when the wrapped data is shared the call is skipped and reported as
/// `RuntimeUnchanged`. This is the settled P2g contract for 6DOF: compile the
/// 6DOF data before wrapping it, or keep the wrapped handle uniquely owned;
/// otherwise the caller must clone/compile explicitly (the test
/// `six_dof_update_dirty_atoms_contract_is_unique_ownership` locks this).
fn wrapped_update_dirty_atoms(wrapped: &mut Option<Arc<dyn ConstraintData>>) -> UpdateAtomsResult {
    match wrapped.as_mut().and_then(Arc::get_mut) {
        Some(inner) => inner.update_dirty_atoms(),
        None => UpdateAtomsResult::RuntimeUnchanged,
    }
}

/// The atom-stream forwarder for the direct-solver support check: the wrapped
/// data's atoms, empty for a null wrapper.
fn wrapped_atom_vec(wrapped: Option<&Arc<dyn ConstraintData>>) -> Vec<Atom> {
    match wrapped {
        Some(inner) => inner.atom_vec(),
        None => Vec::new(),
    }
}

/// `hknpWrappedConstraintData::enableDirectSolver` — forward to the wrapped
/// data's `enableDirectSolverImpl` (the trait's default `enable_direct_solver`)
/// and copy the wrapped data's skip count into the wrapper's own base field on
/// success.
///
/// The C++ mutates the wrapped data through a raw pointer even when it is
/// shared (and dereferences it even when null); the port mirrors the settled
/// `wrapped_update_dirty_atoms` unique-ownership contract instead and fails
/// with `HK_FAILURE` while the wrapped `Arc` is shared or null.
fn wrapped_enable_direct_solver(
    wrapped: &mut Option<Arc<dyn ConstraintData>>,
    num_non_directly_solved_atoms: &mut u8,
    enable: bool,
) -> Result<(), HkResult> {
    match wrapped.as_mut().and_then(Arc::get_mut) {
        Some(inner) => {
            let result = inner.enable_direct_solver(enable);
            if result.is_ok() {
                *num_non_directly_solved_atoms = inner.num_non_directly_solved_atoms() as u8;
            }
            result
        }
        None => Err(HkResult::FAILURE),
    }
}

/// Pointer identity for the wrapped constraint data — the C++ defines no
/// `operator==` for constraint data, so the comparison exists for tests.
fn wrapped_data_eq(
    a: &Option<Arc<dyn ConstraintData>>,
    b: &Option<Arc<dyn ConstraintData>>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

/// `hknpBreakableConstraintData` — wraps a constraint data with a breaking
/// threshold. The force-exceeded event that consumes the threshold lands in
/// P6.
#[derive(Clone, Debug)]
pub struct BreakableConstraintData {
    /// `hknpWrappedConstraintData::m_constraintData`.
    pub constraint_data: Option<Arc<dyn ConstraintData>>,
    /// `m_threshold`.
    pub threshold: f32,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — copied from the
    /// wrapped data when `enableDirectSolver` succeeds; 0 while it is off.
    /// Public like the sibling fields (the C++ keeps it protected); writes
    /// should go through [`ConstraintData::set_num_non_directly_solved_atoms`]
    /// so the `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl BreakableConstraintData {
    /// `hknpBreakableConstraintData(data)` — the threshold starts at 10.0.
    pub fn new(constraint_data: Option<Arc<dyn ConstraintData>>) -> Self {
        Self {
            constraint_data,
            threshold: 10.0,
            num_non_directly_solved_atoms: 0,
        }
    }

    /// `getWrappedConstraintData()` (base class accessor).
    pub fn get_wrapped_constraint_data(&self) -> Option<&Arc<dyn ConstraintData>> {
        self.constraint_data.as_ref()
    }

    /// `getBreakingThreshold()`.
    pub fn get_breaking_threshold(&self) -> f32 {
        self.threshold
    }

    /// `setBreakingThreshold(value)`.
    pub fn set_breaking_threshold(&mut self, value: f32) {
        self.threshold = value;
    }
}

impl PartialEq for BreakableConstraintData {
    fn eq(&self, other: &Self) -> bool {
        wrapped_data_eq(&self.constraint_data, &other.constraint_data)
            && self.threshold == other.threshold
            && self.num_non_directly_solved_atoms == other.num_non_directly_solved_atoms
    }
}

impl ConstraintData for BreakableConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::Breakable
    }

    fn get_constraint_info(&self, out: &mut ConstraintInfo) {
        wrapped_constraint_info(self.constraint_data.as_ref(), out);
    }

    fn atom_vec(&self) -> Vec<Atom> {
        wrapped_atom_vec(self.constraint_data.as_ref())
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

    fn enable_direct_solver(&mut self, enable: bool) -> Result<(), HkResult> {
        wrapped_enable_direct_solver(
            &mut self.constraint_data,
            &mut self.num_non_directly_solved_atoms,
            enable,
        )
    }

    fn is_valid(&self) -> bool {
        wrapped_is_valid(self.constraint_data.as_ref())
    }

    fn build_jacobian(&self, input: &BuildInput, out: &mut SchemaStream) {
        // Breakable has no C++ `buildJacobian`: the solver walks the atoms
        // `getConstraintInfo` forwards from the wrapped data, unchanged. A
        // null wrapped pointer is a C++ dereference (UB); the port appends
        // nothing, mirroring `wrapped_constraint_info`.
        if let Some(inner) = &self.constraint_data {
            inner.build_jacobian(input, out);
        }
    }

    fn make_clone(
        &self,
        mode: CloneMode,
        map: Option<&mut ClonedObjectMap>,
    ) -> Arc<dyn ConstraintData> {
        make_clone_adjusted(self, map, |clone, map| {
            // The C++ copy constructor deep-copies the wrapped data through
            // the same map; `make_clone_adjusted` deduplicates the wrapper
            // itself, and the wrapped data's `make_clone` deduplicates it.
            clone.constraint_data = self
                .constraint_data
                .as_ref()
                .map(|inner| inner.make_clone(mode, map));
        })
    }

    fn get_runtime_info(&self, want_runtime: bool, out: &mut RuntimeInfo) {
        wrapped_runtime_info(self.constraint_data.as_ref(), want_runtime, out);
    }

    fn update_dirty_atoms(&mut self) -> UpdateAtomsResult {
        wrapped_update_dirty_atoms(&mut self.constraint_data)
    }
}

/// `hknpMalleableConstraintData` — a wrapper that softens the wrapped
/// constraint through a bridge atom. Per the SDK note it currently only works
/// with `hknpStiffSpringConstraintData`.
///
/// `atom.num_solver_results` is derived from the wrapped data and
/// `wants_runtime` by the constructor and copy constructor; mutating
/// `constraint_data` or `wants_runtime` directly does not refresh it (build a
/// new value with [`Self::new`] when changing either).
#[derive(Clone, Debug)]
pub struct MalleableConstraintData {
    /// `hknpWrappedConstraintData::m_constraintData`.
    pub constraint_data: Option<Arc<dyn ConstraintData>>,
    /// `m_atom` — the bridge atom exposed to the solver. Its callback and
    /// back-pointer slots are layout-only in the port, so only
    /// `num_solver_results` carries state here.
    pub atom: BridgeAtom,
    /// `m_wantsRuntime`.
    pub wants_runtime: bool,
    /// `m_strength` — 0 (disabled) to 1 (full strength); starts at 0.01.
    pub strength: f32,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — copied from the
    /// wrapped data when `enableDirectSolver` succeeds; 0 while it is off.
    /// Public like the sibling fields (the C++ keeps it protected); writes
    /// should go through [`ConstraintData::set_num_non_directly_solved_atoms`]
    /// so the `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl MalleableConstraintData {
    /// `hknpMalleableConstraintData(constraintData, wantsRuntime)`.
    pub fn new(constraint_data: Option<Arc<dyn ConstraintData>>, wants_runtime: bool) -> Self {
        let mut data = Self {
            constraint_data,
            atom: BridgeAtom::default(),
            wants_runtime,
            strength: 0.01,
            num_non_directly_solved_atoms: 0,
        };
        data.init_atom();
        data
    }

    /// `m_atom.init(this, m_wantsRuntime)` — reset the bridge atom and record
    /// the wrapped data's solver-result count for the chosen runtime mode.
    fn init_atom(&mut self) {
        self.atom = BridgeAtom::default();
        if let Some(inner) = &self.constraint_data {
            let mut info = RuntimeInfo::default();
            inner.get_runtime_info(self.wants_runtime, &mut info);
            self.atom.num_solver_results = info.num_solver_results;
        }
    }

    /// Copy-constructor fix-up: deep-copies the wrapped data through `map`,
    /// then re-initialises the bridge atom against the cloned wrapped data.
    fn rebind_clone(&mut self, source: &Self, mode: CloneMode, map: Option<&mut ClonedObjectMap>) {
        self.constraint_data = source
            .constraint_data
            .as_ref()
            .map(|inner| inner.make_clone(mode, map));
        self.init_atom();
    }

    /// `getWrappedConstraintData()` (base class accessor).
    pub fn get_wrapped_constraint_data(&self) -> Option<&Arc<dyn ConstraintData>> {
        self.constraint_data.as_ref()
    }

    /// `setStrength(strength)`.
    pub fn set_strength(&mut self, strength: f32) {
        self.strength = strength;
    }

    /// `getStrength()`.
    pub fn get_strength(&self) -> f32 {
        self.strength
    }
}

impl PartialEq for MalleableConstraintData {
    fn eq(&self, other: &Self) -> bool {
        wrapped_data_eq(&self.constraint_data, &other.constraint_data)
            && self.atom == other.atom
            && self.wants_runtime == other.wants_runtime
            && self.strength == other.strength
            && self.num_non_directly_solved_atoms == other.num_non_directly_solved_atoms
    }
}

impl ConstraintData for MalleableConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::Malleable
    }

    fn get_constraint_info(&self, out: &mut ConstraintInfo) {
        // `hknpMalleableConstraintDataFunctions::getConstraintInfo`: take the
        // wrapped data's schema totals, then report the single bridge atom as
        // the atom stream (`sizeof(hknpBridgeConstraintAtom)` == 48). The C++
        // also re-points `m_atoms` at `&m_atom`; the port's `ConstraintInfo`
        // holds no atom pointer, so the bridge atom lives on `self.atom`.
        wrapped_constraint_info(self.constraint_data.as_ref(), out);
        out.size_of_all_atoms = core::mem::size_of::<BridgeAtom>() as u32;
    }

    fn atom_vec(&self) -> Vec<Atom> {
        wrapped_atom_vec(self.constraint_data.as_ref())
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

    fn enable_direct_solver(&mut self, enable: bool) -> Result<(), HkResult> {
        wrapped_enable_direct_solver(
            &mut self.constraint_data,
            &mut self.num_non_directly_solved_atoms,
            enable,
        )
    }

    fn is_valid(&self) -> bool {
        wrapped_is_valid(self.constraint_data.as_ref())
    }

    fn build_jacobian(&self, input: &BuildInput, out: &mut SchemaStream) {
        // `hknpConstraintQueryIn::scaleStrength`: tau and damping are scaled,
        // rhsFactor is not (it is derived from tau / damping). A null wrapped
        // pointer appends nothing instead of dereferencing like the C++.
        if let Some(inner) = &self.constraint_data {
            let mut scaled = *input.settings;
            scaled.tau *= self.strength;
            scaled.damping *= self.strength;
            let scaled_input = BuildInput {
                settings: &scaled,
                ..*input
            };
            inner.build_jacobian(&scaled_input, out);
        }
    }

    fn make_clone(
        &self,
        mode: CloneMode,
        map: Option<&mut ClonedObjectMap>,
    ) -> Arc<dyn ConstraintData> {
        make_clone_adjusted(self, map, |clone, map| clone.rebind_clone(self, mode, map))
    }

    fn get_runtime_info(&self, want_runtime: bool, out: &mut RuntimeInfo) {
        wrapped_runtime_info(self.constraint_data.as_ref(), want_runtime, out);
    }

    fn update_dirty_atoms(&mut self) -> UpdateAtomsResult {
        wrapped_update_dirty_atoms(&mut self.constraint_data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::{Mat3, Vec4};
    use crate::phys_solver::constraint_atom::BoundMotors;
    use crate::phys_solver::constraint_atom::atom::{AtomType, Transform, Vector4};
    use crate::phys_solver::constraint_atom::data::make_value_clone;
    use crate::phys_solver::constraint_atom::data::point_to_path::PointToPathConstraintData;
    use crate::phys_solver::constraint_atom::data::six_dof::SixDofConstraintData;
    use crate::phys_solver::constraint_atom::data::stiff_spring::StiffSpringConstraintData;
    use crate::phys_solver::constraint_atom::schema::{
        JacobianSchema, SchemaType, StableStiffSpringSchema,
    };
    use crate::phys_solver::constraint_atom::solver::body::{AtomSolverBody, AtomSolverBodyType};
    use crate::phys_solver::constraint_atom::solver_info::AtomSolverSettings;
    use core::mem::size_of;
    use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};

    fn settings() -> AtomSolverSettings {
        AtomSolverSettings {
            sub_step_delta_time: 1.0 / 60.0,
            micro_step_delta_time: 1.0 / 240.0,
            sub_step_inv_delta_time: 60.0,
            frame_delta_time: 1.0 / 30.0,
            frame_inv_delta_time: 30.0,
            inv_num_steps: 0.5,
            inv_num_steps_times_micro_steps: 0.125,
            tau: 0.8,
            damping: 0.9,
            rhs_factor: 1.0,
            friction_rhs_factor: 1.0,
        }
    }

    fn body(inv: [f32; 4], com: [f32; 3]) -> AtomSolverBody {
        AtomSolverBody {
            body_type: AtomSolverBodyType::RigidBody,
            gravity_factor: 1.0,
            inverse_inertia_mass: Vec4::new(inv[0], inv[1], inv[2], inv[3]),
            linear_velocity: Vec4::ZERO,
            angular_velocity: Vec4::ZERO,
            com: Vec4::new(com[0], com[1], com[2], 0.0),
            core_from_world: Mat3::IDENTITY,
            core_q_world: crate::phys_solver::constraint_atom::atom::Quaternion::IDENTITY,
        }
    }

    fn input<'a>(
        settings: &'a AtomSolverSettings,
        a: &'a AtomSolverBody,
        b: &'a AtomSolverBody,
    ) -> BuildInput<'a> {
        BuildInput {
            settings,
            body_a: a,
            body_b: b,
            base_a_diff_com_a: Transform::IDENTITY,
            base_b_diff_com_a: Transform::IDENTITY,
            runtime: None,
            motors: BoundMotors::default(),
            com_a_in_world: Vector4::ZERO,
            bridge: None,
        }
    }

    fn stiff_spring_stream(data: &dyn ConstraintData, input: &BuildInput) -> SchemaStream {
        let mut stream = SchemaStream::new();
        data.build_jacobian(input, &mut stream);
        stream
    }

    /// The stiff-spring stream is one `StableStiffSpringSchema`, so typed
    /// equality is full byte equality for this family.
    fn assert_same_stiff_spring_stream(actual: &SchemaStream, expected: &SchemaStream) {
        assert_eq!(actual.len(), expected.len());
        assert_eq!(actual.len(), 128);
        assert_eq!(
            actual.get::<StableStiffSpringSchema>(0),
            expected.get::<StableStiffSpringSchema>(0)
        );
        assert_eq!(
            actual.get::<StableStiffSpringSchema>(0).get_type(),
            SchemaType::StableStiffSpring
        );
    }

    fn stiff_spring(valid: bool) -> StiffSpringConstraintData {
        let mut data = StiffSpringConstraintData::default();
        if valid {
            data.set_in_body_space(
                Vector4 {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                    w: 0.0,
                },
                Vector4 {
                    x: 1.0,
                    y: 0.0,
                    z: 0.0,
                    w: 0.0,
                },
                1.0,
            );
        }
        data
    }

    /// Wraps concrete constraint data in an `Arc<dyn ConstraintData>`.
    /// (`Arc<dyn ConstraintData>` is intentionally neither `Send` nor `Sync`,
    /// since the constraint-data object graph mirrors the C++ shared-pointer
    /// graph and is single-threaded.)
    fn as_dyn<T: ConstraintData + 'static>(data: T) -> Arc<dyn ConstraintData> {
        Arc::new(data)
    }

    /// Test double: reports its `id` through the trait methods and assigns
    /// cloned copies a fresh id, so tests can observe deep copies and dedup.
    #[derive(Debug)]
    struct SpyData {
        id: u32,
        clones: Arc<AtomicU32>,
        next_id: Arc<AtomicU32>,
        mode_seen: Arc<AtomicU8>,
        valid: bool,
        want_runtime_aware: bool,
        dirty_result: UpdateAtomsResult,
    }

    impl SpyData {
        fn new(id: u32) -> Self {
            Self {
                id,
                clones: Arc::new(AtomicU32::new(0)),
                next_id: Arc::new(AtomicU32::new(100)),
                mode_seen: Arc::new(AtomicU8::new(0)),
                valid: true,
                want_runtime_aware: false,
                dirty_result: UpdateAtomsResult::RuntimeUnchanged,
            }
        }
    }

    impl Clone for SpyData {
        fn clone(&self) -> Self {
            self.clones.fetch_add(1, Ordering::SeqCst);
            Self {
                id: self.next_id.fetch_add(1, Ordering::SeqCst),
                clones: Arc::clone(&self.clones),
                next_id: Arc::clone(&self.next_id),
                mode_seen: Arc::clone(&self.mode_seen),
                valid: self.valid,
                want_runtime_aware: self.want_runtime_aware,
                dirty_result: self.dirty_result,
            }
        }
    }

    impl ConstraintData for SpyData {
        fn constraint_type(&self) -> ConstraintType {
            ConstraintType::User0
        }

        fn get_constraint_info(&self, out: &mut ConstraintInfo) {
            *out = ConstraintInfo::default();
            out.size_of_all_atoms = self.id;
            out.info.num_solver_results = self.id as i32;
            out.extra_schema_size = self.id as i32;
        }

        fn is_valid(&self) -> bool {
            self.valid
        }

        fn make_clone(
            &self,
            mode: CloneMode,
            map: Option<&mut ClonedObjectMap>,
        ) -> Arc<dyn ConstraintData> {
            let tag = match mode {
                CloneMode::DeepCopyMotors => 1,
                CloneMode::ShallowCopyMotors => 2,
            };
            self.mode_seen.store(tag, Ordering::SeqCst);
            make_value_clone(self, map)
        }

        fn get_runtime_info(&self, want_runtime: bool, out: &mut RuntimeInfo) {
            *out = RuntimeInfo::default();
            if !self.want_runtime_aware || want_runtime {
                out.num_solver_results = self.id as i32;
                out.size_of_external_runtime = self.id as i32;
            }
        }

        fn update_dirty_atoms(&mut self) -> UpdateAtomsResult {
            self.dirty_result
        }
    }

    #[test]
    fn defaults_match_ctors() {
        let inner: Arc<dyn ConstraintData> = Arc::new(StiffSpringConstraintData::default());
        let breakable = BreakableConstraintData::new(Some(Arc::clone(&inner)));
        assert_eq!(breakable.constraint_type(), ConstraintType::Breakable);
        assert_eq!(breakable.get_breaking_threshold(), 10.0);
        assert_eq!(breakable.threshold, 10.0);
        assert!(Arc::ptr_eq(
            breakable.get_wrapped_constraint_data().unwrap(),
            &inner
        ));

        let mut breakable = breakable;
        breakable.set_breaking_threshold(4.5);
        assert_eq!(breakable.get_breaking_threshold(), 4.5);

        // Malleable's strength starts at 0.01; its atom is initialised from
        // the wrapped data's runtime info for the requested `wantsRuntime`.
        let no_rt = MalleableConstraintData::new(Some(Arc::clone(&inner)), false);
        assert_eq!(no_rt.constraint_type(), ConstraintType::Malleable);
        assert_eq!(no_rt.get_strength(), 0.01);
        assert_eq!(no_rt.strength, 0.01);
        assert!(!no_rt.wants_runtime);
        assert!(Arc::ptr_eq(
            no_rt.get_wrapped_constraint_data().unwrap(),
            &inner
        ));
        assert_eq!(no_rt.atom.atom_type, AtomType::TypeBridge);
        assert_eq!(no_rt.atom.num_solver_results, 0);

        let mut want_rt = MalleableConstraintData::new(Some(inner), true);
        assert_eq!(want_rt.atom.num_solver_results, 1);
        want_rt.set_strength(0.25);
        assert_eq!(want_rt.get_strength(), 0.25);
        assert_eq!(want_rt.strength, 0.25);

        // A wrapped data that ignores `wantsRuntime` (PointToPath) always
        // reports its result count.
        let path: Arc<dyn ConstraintData> = as_dyn(PointToPathConstraintData::default());
        let data = MalleableConstraintData::new(Some(path), false);
        assert_eq!(data.atom.num_solver_results, 8);
    }

    #[test]
    fn breakable_forwards_constraint_info_validity_and_runtime() {
        let invalid_inner: Arc<dyn ConstraintData> = Arc::new(stiff_spring(false));
        let data = BreakableConstraintData::new(Some(Arc::clone(&invalid_inner)));
        assert!(!data.is_valid());

        let valid_inner: Arc<dyn ConstraintData> = Arc::new(stiff_spring(true));
        let data = BreakableConstraintData::new(Some(Arc::clone(&valid_inner)));
        assert!(data.is_valid());

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);
        // Same totals as the wrapped stiff spring: header 32 + stable 128.
        assert_eq!(info.info.size_of_schemas, 32 + 128);
        assert_eq!(info.info.num_solver_results, 1);
        assert_eq!(info.info.num_solver_elem_temps, 1);
        assert_eq!(info.size_of_all_atoms, 128);
        assert_eq!(info.extra_schema_size, 0);

        let mut want = RuntimeInfo::default();
        data.get_runtime_info(true, &mut want);
        assert_eq!(want.num_solver_results, 1);
        assert_eq!(want.size_of_external_runtime, 8);

        let mut no_want = RuntimeInfo::default();
        data.get_runtime_info(false, &mut no_want);
        assert_eq!(no_want, RuntimeInfo::default());
    }

    #[test]
    fn malleable_replaces_atoms_with_the_bridge_atom() {
        let invalid: Arc<dyn ConstraintData> = as_dyn(stiff_spring(false));
        assert!(!MalleableConstraintData::new(Some(invalid), true).is_valid());

        // StiffSpring: schema totals come from the wrapped data; the atom
        // extent is the single bridge atom.
        let inner: Arc<dyn ConstraintData> = Arc::new(stiff_spring(true));
        let data = MalleableConstraintData::new(Some(Arc::clone(&inner)), true);
        assert!(data.is_valid());

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);
        assert_eq!(info.info.size_of_schemas, 32 + 128);
        assert_eq!(info.info.num_solver_results, 1);
        assert_eq!(info.info.num_solver_elem_temps, 1);
        assert_eq!(info.size_of_all_atoms, size_of::<BridgeAtom>() as u32);
        assert_eq!(info.size_of_all_atoms, 48);
        assert_eq!(info.extra_schema_size, 0);

        let mut rt = RuntimeInfo::default();
        data.get_runtime_info(true, &mut rt);
        assert_eq!(rt.num_solver_results, 1);
        assert_eq!(rt.size_of_external_runtime, 8);

        // PointToPath: even though its own atom extent is 32, Malleable always
        // reports the bridge atom's size; runtime info is forwarded.
        let path: Arc<dyn ConstraintData> = as_dyn(PointToPathConstraintData::default());
        let data = MalleableConstraintData::new(Some(path), false);
        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);
        assert_eq!(info.info.size_of_schemas, 400);
        assert_eq!(info.info.num_solver_results, 8);
        assert_eq!(info.info.num_solver_elem_temps, 8);
        assert_eq!(info.size_of_all_atoms, 48);
        assert_eq!(info.extra_schema_size, 0);

        let mut rt = RuntimeInfo::default();
        data.get_runtime_info(false, &mut rt);
        assert_eq!(rt.num_solver_results, 8);
        assert_eq!(rt.size_of_external_runtime, 68);
    }

    #[test]
    fn null_wrappers_are_safe_defaults() {
        let mut breakable = BreakableConstraintData::new(None);
        assert!(!breakable.is_valid());
        assert_eq!(
            breakable.update_dirty_atoms(),
            UpdateAtomsResult::RuntimeUnchanged
        );
        let mut info = ConstraintInfo::default();
        info.info.size_of_schemas = 99;
        breakable.get_constraint_info(&mut info);
        assert_eq!(info, ConstraintInfo::default());
        let mut rt = RuntimeInfo {
            num_solver_results: 9,
            ..RuntimeInfo::default()
        };
        breakable.get_runtime_info(true, &mut rt);
        assert_eq!(rt, RuntimeInfo::default());

        let mut malleable = MalleableConstraintData::new(None, true);
        assert!(!malleable.is_valid());
        assert_eq!(
            malleable.update_dirty_atoms(),
            UpdateAtomsResult::RuntimeUnchanged
        );
        assert_eq!(malleable.atom.num_solver_results, 0);
        let mut info = ConstraintInfo::default();
        malleable.get_constraint_info(&mut info);
        assert_eq!(info.info.size_of_schemas, 0);
        assert_eq!(info.info.num_solver_results, 0);
        assert_eq!(info.info.num_solver_elem_temps, 0);
        assert_eq!(info.size_of_all_atoms, 48);
        assert_eq!(info.extra_schema_size, 0);
        let mut rt = RuntimeInfo {
            num_solver_results: 9,
            ..RuntimeInfo::default()
        };
        malleable.get_runtime_info(true, &mut rt);
        assert_eq!(rt, RuntimeInfo::default());
    }

    #[test]
    fn value_clone_preserves_fields_and_shares_the_wrapped_arc() {
        let inner: Arc<dyn ConstraintData> = as_dyn(stiff_spring(true));
        let mut breakable = BreakableConstraintData::new(Some(Arc::clone(&inner)));
        breakable.set_breaking_threshold(3.25);
        let breakable_copy = breakable.clone();
        assert_eq!(breakable_copy.threshold, 3.25);
        // The derived value clone is shallow; `make_clone` is what deep-copies
        // the wrapped data.
        assert!(Arc::ptr_eq(
            breakable_copy.get_wrapped_constraint_data().unwrap(),
            &inner
        ));

        let mut malleable = MalleableConstraintData::new(Some(Arc::clone(&inner)), false);
        malleable.set_strength(0.75);
        let malleable_copy = malleable.clone();
        assert_eq!(malleable_copy.strength, 0.75);
        assert_eq!(malleable_copy.wants_runtime, malleable.wants_runtime);
        assert_eq!(malleable_copy.atom, malleable.atom);
        assert!(Arc::ptr_eq(
            malleable_copy.get_wrapped_constraint_data().unwrap(),
            &inner
        ));
    }

    #[test]
    fn clone_propagates_clone_mode_to_the_wrapped_data() {
        for (mode, expected) in [
            (CloneMode::DeepCopyMotors, 1u8),
            (CloneMode::ShallowCopyMotors, 2u8),
        ] {
            let spy = SpyData::new(10);
            let seen = Arc::clone(&spy.mode_seen);
            let inner: Arc<dyn ConstraintData> = Arc::new(spy);
            let breakable: Arc<dyn ConstraintData> =
                as_dyn(BreakableConstraintData::new(Some(inner)));
            let mut map = ClonedObjectMap::default();
            let _ = breakable.make_clone(mode, Some(&mut map));
            assert_eq!(seen.load(Ordering::SeqCst), expected);

            let spy = SpyData::new(10);
            let seen = Arc::clone(&spy.mode_seen);
            let inner: Arc<dyn ConstraintData> = Arc::new(spy);
            let malleable: Arc<dyn ConstraintData> =
                as_dyn(MalleableConstraintData::new(Some(inner), true));
            let mut map = ClonedObjectMap::default();
            let _ = malleable.make_clone(mode, Some(&mut map));
            assert_eq!(seen.load(Ordering::SeqCst), expected);
        }
    }

    #[test]
    fn breakable_clone_deep_copies_and_dedups() {
        let spy = SpyData::new(10);
        let clone_count = Arc::clone(&spy.clones);
        let inner: Arc<dyn ConstraintData> = Arc::new(spy);
        let source: Arc<dyn ConstraintData> = as_dyn(BreakableConstraintData::new(Some(inner)));

        let mut map = ClonedObjectMap::default();
        let clone = source.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(!Arc::ptr_eq(&clone, &source));
        // Deep copy: the clone reports the freshly cloned spy's id (100).
        let mut info = ConstraintInfo::default();
        clone.get_constraint_info(&mut info);
        assert_eq!(info.size_of_all_atoms, 100);
        assert_eq!(clone_count.load(Ordering::SeqCst), 1);

        // Dedup: a second call returns the registered wrapper clone and does
        // not clone the wrapped data again.
        let again = source.make_clone(CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&clone, &again));
        assert_eq!(clone_count.load(Ordering::SeqCst), 1);

        // Without a map the wrapped data is still deep-copied.
        let fresh = source.make_clone(CloneMode::ShallowCopyMotors, None);
        assert!(!Arc::ptr_eq(&fresh, &source));
        let mut fresh_info = ConstraintInfo::default();
        fresh.get_constraint_info(&mut fresh_info);
        assert_eq!(fresh_info.size_of_all_atoms, 101);
        assert_eq!(clone_count.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn wrappers_sharing_a_wrapped_data_clone_it_once() {
        let spy = SpyData::new(10);
        let clone_count = Arc::clone(&spy.clones);
        let inner: Arc<dyn ConstraintData> = Arc::new(spy);
        let first: Arc<dyn ConstraintData> =
            as_dyn(BreakableConstraintData::new(Some(Arc::clone(&inner))));
        let second: Arc<dyn ConstraintData> = as_dyn(BreakableConstraintData::new(Some(inner)));

        let mut map = ClonedObjectMap::default();
        let a = first.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
        let b = second.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
        assert!(!Arc::ptr_eq(&a, &b));
        assert_eq!(clone_count.load(Ordering::SeqCst), 1);

        let mut info_a = ConstraintInfo::default();
        a.get_constraint_info(&mut info_a);
        let mut info_b = ConstraintInfo::default();
        b.get_constraint_info(&mut info_b);
        // Both wrappers now share the single cloned wrapped data (id 100).
        assert_eq!(info_a.size_of_all_atoms, 100);
        assert_eq!(info_b.size_of_all_atoms, 100);
    }

    #[test]
    fn malleable_clone_rebinds_and_reinitialises_the_atom() {
        let spy = SpyData::new(10);
        let clone_count = Arc::clone(&spy.clones);
        let inner: Arc<dyn ConstraintData> = Arc::new(spy);
        let mut source = MalleableConstraintData::new(Some(Arc::clone(&inner)), true);
        assert_eq!(source.atom.num_solver_results, 10);
        // Simulate a stale value copied by the shallow derived clone.
        source.atom.num_solver_results = 999;

        let mut clone = source.clone();
        assert_eq!(clone.atom.num_solver_results, 999);
        let mut map = ClonedObjectMap::default();
        clone.rebind_clone(&source, CloneMode::ShallowCopyMotors, Some(&mut map));

        // Deep-copied wrapped data and a re-initialised atom (id 100).
        assert!(!Arc::ptr_eq(
            clone.constraint_data.as_ref().unwrap(),
            &inner
        ));
        assert_eq!(clone.atom.num_solver_results, 100);
        assert_eq!(clone_count.load(Ordering::SeqCst), 1);

        let mut info = ConstraintInfo::default();
        clone.get_constraint_info(&mut info);
        assert_eq!(info.info.num_solver_results, 100);
        assert_eq!(info.size_of_all_atoms, 48);

        // The source still wraps the original data (id 10).
        let mut source_info = ConstraintInfo::default();
        source.get_constraint_info(&mut source_info);
        assert_eq!(source_info.info.num_solver_results, 10);
    }

    #[test]
    fn malleable_clone_reinitialises_atom_with_wants_runtime_false() {
        let mut spy = SpyData::new(10);
        spy.want_runtime_aware = true;
        let clone_count = Arc::clone(&spy.clones);
        let inner: Arc<dyn ConstraintData> = Arc::new(spy);
        let mut source = MalleableConstraintData::new(Some(Arc::clone(&inner)), false);
        // A runtime-aware wrapped data reports zero results when
        // `wantsRuntime` is false, so the atom starts at zero.
        assert_eq!(source.atom.num_solver_results, 0);
        source.atom.num_solver_results = 999;

        let mut clone = source.clone();
        let mut map = ClonedObjectMap::default();
        clone.rebind_clone(&source, CloneMode::ShallowCopyMotors, Some(&mut map));
        assert!(!clone.wants_runtime);
        // Re-init uses the cloned wrapped data's `false` runtime info (0), not
        // the stale 999 and not the cloned id 100.
        assert_eq!(clone.atom.num_solver_results, 0);
        assert_eq!(clone_count.load(Ordering::SeqCst), 1);

        // The wrapped data itself is still a real deep copy (id 100).
        let mut info = ConstraintInfo::default();
        clone.get_constraint_info(&mut info);
        assert_eq!(info.info.num_solver_results, 100);
    }

    #[test]
    fn malleable_make_clone_dedups_self_and_wrapped() {
        let spy = SpyData::new(10);
        let clone_count = Arc::clone(&spy.clones);
        let inner: Arc<dyn ConstraintData> = Arc::new(spy);
        let source: Arc<dyn ConstraintData> =
            as_dyn(MalleableConstraintData::new(Some(inner), true));

        let mut map = ClonedObjectMap::default();
        let a = source.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
        let b = source.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&a, &b));
        assert!(!Arc::ptr_eq(&a, &source));
        assert_eq!(clone_count.load(Ordering::SeqCst), 1);

        let mut info = ConstraintInfo::default();
        a.get_constraint_info(&mut info);
        assert_eq!(info.info.num_solver_results, 100);
        assert_eq!(info.size_of_all_atoms, 48);
    }

    #[test]
    fn nested_wrappers_deep_copy_recursively() {
        let spy = SpyData::new(10);
        let clone_count = Arc::clone(&spy.clones);
        let inner: Arc<dyn ConstraintData> = Arc::new(spy);
        let malleable: Arc<dyn ConstraintData> =
            as_dyn(MalleableConstraintData::new(Some(inner), true));
        let outer: Arc<dyn ConstraintData> = as_dyn(BreakableConstraintData::new(Some(malleable)));

        let mut map = ClonedObjectMap::default();
        let clone = outer.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
        assert!(!Arc::ptr_eq(&clone, &outer));
        assert_eq!(clone_count.load(Ordering::SeqCst), 1);

        let mut info = ConstraintInfo::default();
        clone.get_constraint_info(&mut info);
        // Outer Breakable forwards to the cloned Malleable, which forwards
        // the spy's schema totals and overrides the atom extent.
        assert_eq!(info.info.num_solver_results, 100);
        assert_eq!(info.size_of_all_atoms, 48);

        let again = outer.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
        assert!(Arc::ptr_eq(&clone, &again));
        assert_eq!(clone_count.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn update_dirty_atoms_forwards_when_the_wrapped_data_is_unique() {
        // Breakable with unique ownership forwards the result.
        let spy = SpyData {
            dirty_result: UpdateAtomsResult::RuntimeChanged,
            ..SpyData::new(10)
        };
        let inner: Arc<dyn ConstraintData> = Arc::new(spy);
        let mut breakable = BreakableConstraintData::new(Some(inner));
        assert_eq!(
            breakable.update_dirty_atoms(),
            UpdateAtomsResult::RuntimeChanged
        );

        // Once the wrapped data is shared, Rust forbids mutating it through
        // the Arc, so the forwarder reports RuntimeUnchanged.
        let spy = SpyData {
            dirty_result: UpdateAtomsResult::RuntimeChanged,
            ..SpyData::new(10)
        };
        let inner: Arc<dyn ConstraintData> = Arc::new(spy);
        let held = Arc::clone(&inner);
        let mut breakable = BreakableConstraintData::new(Some(inner));
        assert_eq!(
            breakable.update_dirty_atoms(),
            UpdateAtomsResult::RuntimeUnchanged
        );
        drop(held);
        assert_eq!(
            breakable.update_dirty_atoms(),
            UpdateAtomsResult::RuntimeChanged
        );

        // Malleable uses the same forwarder.
        let spy = SpyData {
            dirty_result: UpdateAtomsResult::RuntimeSizeChanged,
            ..SpyData::new(10)
        };
        let inner: Arc<dyn ConstraintData> = Arc::new(spy);
        let mut malleable = MalleableConstraintData::new(Some(inner), false);
        assert_eq!(
            malleable.update_dirty_atoms(),
            UpdateAtomsResult::RuntimeSizeChanged
        );
    }

    #[test]
    // The atom pipeline models `hkRefPtr` shared ownership, not thread sharing:
    // `Arc<dyn ConstraintData>` is deliberately not `Send`/`Sync` (see the
    // trait bounds in `data/mod.rs`), so the `Arc` here never crosses threads.
    #[allow(clippy::arc_with_non_send_sync)]
    fn six_dof_update_dirty_atoms_contract_is_unique_ownership() {
        let six: Arc<SixDofConstraintData> = Arc::new(SixDofConstraintData::default());
        let inner: Arc<dyn ConstraintData> = six.clone();
        let mut breakable = BreakableConstraintData::new(Some(inner));

        // Shared inner Arc: the forwarder cannot mutate and reports unchanged.
        assert_eq!(
            breakable.update_dirty_atoms(),
            UpdateAtomsResult::RuntimeUnchanged
        );
        assert!(six.is_dirty);

        // Once unique, the wrapped 6DOF compiles.
        drop(six);
        assert_eq!(
            breakable.update_dirty_atoms(),
            UpdateAtomsResult::RuntimeChanged
        );
        assert_eq!(
            breakable.update_dirty_atoms(),
            UpdateAtomsResult::RuntimeUnchanged
        );

        let mut info = ConstraintInfo::default();
        breakable.get_constraint_info(&mut info);
        assert_eq!(info.info.size_of_schemas, 32 + 3 * 48 + 0x100);
        assert_eq!(info.info.num_solver_results, 6);
        assert_eq!(info.info.num_solver_elem_temps, 10);
        assert_eq!(info.size_of_all_atoms, 272);
        assert_eq!(info.extra_schema_size, 0);
    }

    #[test]
    fn malleable_wraps_compiled_six_dof_info_and_runtime() {
        let mut six = SixDofConstraintData::default();
        assert_eq!(six.update_dirty_atoms(), UpdateAtomsResult::RuntimeChanged);
        let inner: Arc<dyn ConstraintData> = as_dyn(six);
        let data = MalleableConstraintData::new(Some(inner), false);
        assert_eq!(data.atom.num_solver_results, 19);

        let mut info = ConstraintInfo::default();
        data.get_constraint_info(&mut info);
        assert_eq!(info.info.size_of_schemas, 32 + 3 * 48 + 0x100);
        assert_eq!(info.info.num_solver_results, 6);
        assert_eq!(info.info.num_solver_elem_temps, 10);
        assert_eq!(info.size_of_all_atoms, 48);
        assert_eq!(info.extra_schema_size, 0);

        let mut runtime_info = RuntimeInfo::default();
        data.get_runtime_info(false, &mut runtime_info);
        assert_eq!(runtime_info.num_solver_results, 19);
        assert_eq!(runtime_info.size_of_external_runtime, 192);

        // Deep clone re-clones and recompiles the wrapped 6DOF data.
        let mut map = ClonedObjectMap::default();
        let cloned = data.make_clone(CloneMode::DeepCopyMotors, Some(&mut map));
        let mut cloned_info = ConstraintInfo::default();
        cloned.get_constraint_info(&mut cloned_info);
        assert_eq!(cloned_info, info);
    }

    #[test]
    fn partial_eq_uses_pointer_identity_and_scalar_fields() {
        let inner: Arc<dyn ConstraintData> = Arc::new(StiffSpringConstraintData::default());
        let a = BreakableConstraintData::new(Some(Arc::clone(&inner)));
        let b = BreakableConstraintData::new(Some(Arc::clone(&inner)));
        assert_eq!(a, b);
        let mut c = BreakableConstraintData::new(Some(Arc::clone(&inner)));
        c.set_breaking_threshold(11.0);
        assert_ne!(a, c);
        let other: Arc<dyn ConstraintData> = Arc::new(StiffSpringConstraintData::default());
        let d = BreakableConstraintData::new(Some(other));
        assert_ne!(a, d);
        assert_eq!(
            BreakableConstraintData::new(None),
            BreakableConstraintData::new(None)
        );

        let a = MalleableConstraintData::new(Some(Arc::clone(&inner)), true);
        let b = MalleableConstraintData::new(Some(Arc::clone(&inner)), true);
        assert_eq!(a, b);
        let mut c = MalleableConstraintData::new(Some(Arc::clone(&inner)), true);
        c.set_strength(0.5);
        assert_ne!(a, c);
        let d = MalleableConstraintData::new(Some(inner), false);
        assert_ne!(a, d);
    }

    fn build_paths_bodies() -> (AtomSolverSettings, AtomSolverBody, AtomSolverBody) {
        let s = settings();
        let a = body([1.0, 1.0, 1.0, 2.0], [0.0, 0.0, 0.0]);
        let b = body([1.0, 1.0, 1.0, 3.0], [0.0, 0.0, 0.0]);
        (s, a, b)
    }

    #[test]
    fn breakable_forwards_the_wrapped_jacobian_unchanged() {
        let (s, a, b) = build_paths_bodies();
        let inp = input(&s, &a, &b);
        let inner = stiff_spring(true);
        let direct = stiff_spring_stream(&inner, &inp);

        let breakable = BreakableConstraintData::new(Some(as_dyn(inner)));
        let got = stiff_spring_stream(&breakable, &inp);

        assert_same_stiff_spring_stream(&got, &direct);
    }

    #[test]
    fn breakable_without_wrapped_data_builds_an_empty_stream() {
        let (s, a, b) = build_paths_bodies();
        let inp = input(&s, &a, &b);
        let mut stream = SchemaStream::new();
        BreakableConstraintData::new(None).build_jacobian(&inp, &mut stream);
        assert!(stream.is_empty());
    }

    #[test]
    fn malleable_at_full_strength_matches_the_wrapped_jacobian() {
        let (s, a, b) = build_paths_bodies();
        let inp = input(&s, &a, &b);
        let inner = stiff_spring(true);
        let direct = stiff_spring_stream(&inner, &inp);

        let mut malleable = MalleableConstraintData::new(Some(as_dyn(inner)), true);
        malleable.set_strength(1.0);
        let got = stiff_spring_stream(&malleable, &inp);

        assert_same_stiff_spring_stream(&got, &direct);
    }

    #[test]
    fn malleable_default_strength_scales_tau_and_damping_only() {
        let (s, a, b) = build_paths_bodies();
        let inp = input(&s, &a, &b);
        let inner = stiff_spring(true);
        let direct = stiff_spring_stream(&inner, &inp);

        // `hknpConstraintQueryIn::scaleStrength` scales tau and damping by the
        // 0.01 default strength; rhsFactor is untouched.
        let mut scaled_settings = s;
        scaled_settings.tau *= 0.01;
        scaled_settings.damping *= 0.01;
        let scaled_inp = input(&scaled_settings, &a, &b);
        let expected = stiff_spring_stream(&inner, &scaled_inp);

        let malleable = MalleableConstraintData::new(Some(as_dyn(inner)), true);
        let got = stiff_spring_stream(&malleable, &inp);

        assert_same_stiff_spring_stream(&got, &expected);

        let scaled = got.get::<StableStiffSpringSchema>(0);
        assert!((scaled.damping - 0.9 * 0.01).abs() < 1e-6);
        assert!((scaled.data0.w - 60.0 * 0.8 * 0.01).abs() < 1e-4);
        let full = direct.get::<StableStiffSpringSchema>(0);
        assert!((full.damping - 0.9).abs() < 1e-6);
        assert!(scaled.damping < full.damping);
    }

    #[test]
    fn nested_breakable_malleable_forwards_the_scaled_stream() {
        let (s, a, b) = build_paths_bodies();
        let inp = input(&s, &a, &b);
        let inner = stiff_spring(true);

        let mut scaled_settings = s;
        scaled_settings.tau *= 0.5;
        scaled_settings.damping *= 0.5;
        let expected = stiff_spring_stream(&inner, &input(&scaled_settings, &a, &b));

        let mut malleable = MalleableConstraintData::new(Some(as_dyn(inner)), true);
        malleable.set_strength(0.5);
        let outer = BreakableConstraintData::new(Some(as_dyn(malleable)));
        let got = stiff_spring_stream(&outer, &inp);

        assert_same_stiff_spring_stream(&got, &expected);
    }

    #[test]
    fn malleable_without_wrapped_data_builds_an_empty_stream() {
        let (s, a, b) = build_paths_bodies();
        let inp = input(&s, &a, &b);
        let mut stream = SchemaStream::new();
        MalleableConstraintData::new(None, true).build_jacobian(&inp, &mut stream);
        assert!(stream.is_empty());
    }
}
