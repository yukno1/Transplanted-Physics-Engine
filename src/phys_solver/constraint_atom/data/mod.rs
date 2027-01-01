//! The 21 constraint-data families and the `hknpConstraintData` base.
//!
//! Ports `original/Physics/Source/Physics/Physics/Dynamics/Constraint/Data/`.
//! P2a ships the base type system — [`ConstraintType`], the [`ConstraintData`]
//! trait, [`ConstraintInfo`] / [`RuntimeInfo`] / [`CloneMode`] / [`ClonedObjectMap`] —
//! the shared [`get_constraint_info_util`] atom walk, and the two smallest
//! families (ball-and-socket, point-to-plane) as a vertical slice proving the
//! trait contract. The remaining 19 families land in P2b–P2g.
//!
//! # Design mapping (plan §2.2 / §4.5)
//!
//! * The C++ `hknpConstraintData` base + `hknpConstraintDataFunctions` pointer
//!   table map to a Rust [`ConstraintData`] trait (the `dyn` vtable *is* the
//!   function set); `makeClone` returns [`Arc`]`<dyn ConstraintData>`, matching
//!   the `hkRefPtr` shared-ownership semantics.
//! * The packed atom stream is [`super::atom::Atom`]; [`get_constraint_info_util`]
//!   reproduces `hknpConstraintData::getConstraintInfoUtil` including the
//!   chain/ball-socket/pulley `extraSchemaSize` adjustments.
//! * `buildJacobian` landed in P3 and the `enableDirectSolver` support check
//!   landed in P4e (the private `direct` module + the trait's
//!   `enable_direct_solver`); the applied-impulse accessors (P7) slot into the
//!   trait in their phase.

use std::collections::HashMap;
use std::sync::Arc;

use crate::base_types::HkResult;

use super::atom::{Atom, ConstraintAtom, REAL_MAX, Vector4};
use super::build::{BuildInput, build_jacobian_from_atoms};
use super::info::SchemaTotals;
use super::info::{self as info_base};
use super::motor::ConstraintMotor;
use super::schema::{SchemaStream, SchemaType, schema_num_solver_elem_temps, schema_size};

use self::parametric_curve::ParametricCurve;

/// `hknpConstraintData::ConstraintType` — 21 built-in types, 16 user-defined
/// slots, and the count.
///
/// Serialized into assets, so values must never be renumbered.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConstraintType {
    BallAndSocket = 0,
    Hinge = 1,
    LimitedHinge = 2,
    SixDof = 3,
    Ragdoll = 4,
    Fixed = 5,
    StiffSpring = 6,
    Prismatic = 7,
    Pulley = 8,
    RackAndPinion = 9,
    Rotational = 10,
    PointToPath = 11,
    PointToPlane = 12,
    AngularFriction = 13,
    CogWheel = 14,
    Wheel = 15,
    WheelFriction = 16,
    LinearSlack = 17,
    DeformableFixed = 18,
    Breakable = 19,
    Malleable = 20,
    User0 = 21,
    User1 = 22,
    User2 = 23,
    User3 = 24,
    User4 = 25,
    User5 = 26,
    User6 = 27,
    User7 = 28,
    User8 = 29,
    User9 = 30,
    User10 = 31,
    User11 = 32,
    User12 = 33,
    User13 = 34,
    User14 = 35,
    User15 = 36,
    NumConstraintTypes = 37,
}

/// `hknpConstraintData::ConstraintInfo` — the per-constraint memory totals plus
/// the atom-stream byte extent and the extra schema size added by the stable /
/// chain / pulley special cases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConstraintInfo {
    /// The base accumulator (`hknpConstraintInfo`): max/Σ schema bytes,
    /// solver-results and solver-element-temps.
    pub info: info_base::ConstraintInfo,
    /// Byte extent of the packed atom stream (`m_sizeOfAllAtoms`).
    pub size_of_all_atoms: u32,
    /// Extra schema bytes beyond what `addToConstraintInfo` reports
    /// (`m_extraSchemaSize`); negative for ball-socket, positive for the
    /// chain/lin/pulley schemas that can resize upstream.
    pub extra_schema_size: i32,
}

/// `hknpConstraintData::RuntimeInfo` — the externally allocated runtime size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RuntimeInfo {
    /// `m_sizeOfExternalRuntime`.
    pub size_of_external_runtime: i32,
    /// `m_numSolverResults`.
    pub num_solver_results: i32,
}

/// `hknpConstraintData::UpdateAtomsResult` — what changed when dirty atoms are
/// rebuilt (only the 6DOF dynamic compiler rebuilds on the fly).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UpdateAtomsResult {
    #[default]
    RuntimeUnchanged,
    RuntimeChanged,
    RuntimeSizeChanged,
}

/// `hknpConstraintData::AppliedImpulses::Impulse` — a linear/angular impulse pair.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Impulse {
    pub linear: Vector4,
    pub angular: Vector4,
}

/// `hknpConstraintData::AppliedImpulses` — solver impulses split by role.
/// (`getSumLinear`/`getSumAngular` arithmetic lands with `base_math` in P4.)
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AppliedImpulses {
    pub holonomic: Impulse,
    pub friction: Impulse,
    pub motor: Impulse,
    pub limit: Impulse,
}

/// `hknpConstraintData::CloneMode` — how `makeClone` treats referenced motors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CloneMode {
    /// Deep-copy the motors.
    DeepCopyMotors,
    /// Share the motors.
    #[default]
    ShallowCopyMotors,
}

/// `hknpConstraintDataClonedObjectMap` — dedup across one clone operation.
///
/// `constraint_data_map` mirrors `m_constraintDataMap`; `object_map` mirrors
/// `m_objectMap` (the `hkReferencedObject`s a constraint data points to —
/// motors, plus the PointToPath curve). Both are keyed by object address, as
/// the C++ pointer maps are.
#[derive(Default)]
pub struct ClonedObjectMap {
    constraint_data_map: HashMap<usize, Arc<dyn ConstraintData>>,
    object_map: HashMap<usize, ClonedObject>,
}

/// One entry of the C++ `m_objectMap`: the `hkReferencedObject` kinds the port
/// needs to dedup.
enum ClonedObject {
    Motor(Arc<dyn ConstraintMotor>),
    Curve(Arc<dyn ParametricCurve>),
}

impl ClonedObjectMap {
    /// `m_objectMap` lookup for a motor, keyed by object address.
    pub fn motor_clone(&self, src: &Arc<dyn ConstraintMotor>) -> Option<Arc<dyn ConstraintMotor>> {
        match self.object_map.get(&motor_key(src)) {
            Some(ClonedObject::Motor(motor)) => Some(Arc::clone(motor)),
            _ => None,
        }
    }

    /// Register a motor clone in `m_objectMap`.
    pub fn insert_motor_clone(
        &mut self,
        src: &Arc<dyn ConstraintMotor>,
        clone: Arc<dyn ConstraintMotor>,
    ) {
        self.object_map
            .insert(motor_key(src), ClonedObject::Motor(clone));
    }

    /// `m_objectMap` lookup for a parametric curve, keyed by object address.
    pub fn curve_clone(&self, src: &Arc<dyn ParametricCurve>) -> Option<Arc<dyn ParametricCurve>> {
        match self.object_map.get(&curve_key(src)) {
            Some(ClonedObject::Curve(curve)) => Some(Arc::clone(curve)),
            _ => None,
        }
    }

    /// Register a curve clone in `m_objectMap`.
    pub fn insert_curve_clone(
        &mut self,
        src: &Arc<dyn ParametricCurve>,
        clone: Arc<dyn ParametricCurve>,
    ) {
        self.object_map
            .insert(curve_key(src), ClonedObject::Curve(clone));
    }

    /// Number of `m_objectMap` entries — test support for dedup assertions.
    #[cfg(test)]
    pub(crate) fn object_map_len(&self) -> usize {
        self.object_map.len()
    }
}

/// Address identity of a motor, matching the C++ `&src` map key.
fn motor_key(src: &Arc<dyn ConstraintMotor>) -> usize {
    Arc::as_ptr(src) as *const () as usize
}

/// Address identity of a curve, matching the C++ `&src` map key.
fn curve_key(src: &Arc<dyn ParametricCurve>) -> usize {
    Arc::as_ptr(src) as *const () as usize
}

/// `hknpSolverResults` — one scalar impulse result slot (8 bytes, align 4).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolverResults {
    /// `m_impulseApplied`.
    pub impulse_applied: f32,
    /// `m_internalSolverData`.
    pub internal_solver_data: f32,
}

impl SolverResults {
    /// `hknpSolverResults::init()` — zero both fields.
    pub fn init(&mut self) {
        *self = Self::default();
    }
}

/// The interface shared by all 21 families (`hknpConstraintData`).
///
/// `Debug` is a supertrait (as on [`ConstraintMotor`]) so owned
/// `Arc<dyn ConstraintData>` handles can be formatted by the wrapper families.
///
/// Defaults reproduce the C++ `hknpConstraintData` base / `NullFunctions`
/// semantics; families override the methods that have real behaviour. The
/// C++-registerable functions that do not exist yet below (the applied-impulse
/// accessors) are added in P7.
pub trait ConstraintData: core::fmt::Debug {
    /// `getType()`.
    fn constraint_type(&self) -> ConstraintType;

    /// `getConstraintInfo()` — accumulate schema/results/temps via the shared
    /// atom walk. Must be implemented by every family.
    fn get_constraint_info(&self, out: &mut ConstraintInfo);

    /// `isValid()` — empty (trivially valid) for most families.
    fn is_valid(&self) -> bool {
        true
    }

    /// `makeClone()` — a shared-ownership clone, deduplicated through `map`.
    fn make_clone(
        &self,
        mode: CloneMode,
        map: Option<&mut ClonedObjectMap>,
    ) -> Arc<dyn ConstraintData>;

    /// `setMaximumLinearImpulse()` — default no-op.
    fn set_maximum_linear_impulse(&mut self, _max: f32) {}

    /// `setMaximumAngularImpulse()` — default no-op.
    fn set_maximum_angular_impulse(&mut self, _max: f32) {}

    /// `getMaximumLinearImpulse()` — default `HK_REAL_MAX`. The SDK docs name
    /// this as the default contract, but families that don't override the
    /// function actually inherit the `NullFunctions` release stub (0.0);
    /// returning `HK_REAL_MAX` is an intentional, documented divergence from
    /// that stub.
    fn get_maximum_linear_impulse(&self) -> f32 {
        REAL_MAX
    }

    /// `getMaximumAngularImpulse()` — default `HK_REAL_MAX` (same
    /// intentional divergence from the `NullFunctions` 0.0 stub as the
    /// linear variant above).
    fn get_maximum_angular_impulse(&self) -> f32 {
        REAL_MAX
    }

    /// `setInertiaStabilizationFactor()` — failure when unsupported.
    fn set_inertia_stabilization_factor(&mut self, _factor: f32) -> Result<(), HkResult> {
        Err(HkResult::FAILURE)
    }

    /// `getInertiaStabilizationFactor()` — `None` when unsupported.
    fn get_inertia_stabilization_factor(&self) -> Option<f32> {
        None
    }

    /// `getRuntimeInfo()` — default: no external runtime.
    fn get_runtime_info(&self, _want_runtime: bool, out: &mut RuntimeInfo) {
        *out = RuntimeInfo::default();
    }

    /// `updateDirtyAtoms()` — default: nothing dirty.
    fn update_dirty_atoms(&mut self) -> UpdateAtomsResult {
        UpdateAtomsResult::RuntimeUnchanged
    }

    /// `getNumNonDirectlySolvedAtoms()` — 0 unless the direct solver is enabled.
    ///
    /// Families back this with their `m_numNonDirectlySolvedAtoms` field (the
    /// C++ base-class `hkUint8`); see [`Self::set_num_non_directly_solved_atoms`].
    fn num_non_directly_solved_atoms(&self) -> i32 {
        0
    }

    /// `getAtoms()` as an owned stream — the atom walk the direct-solver
    /// support check ([`Self::enable_direct_solver`]) runs on.
    ///
    /// Families return their packed atom stream; the default is empty, which
    /// the check rejects (the C++ early-exits on a null/empty `m_atoms`).
    fn atom_vec(&self) -> Vec<Atom> {
        Vec::new()
    }

    /// `setNumNonDirectlySolvedAtomsAndEnableDirectSolving(n)` — stores the
    /// number of leading atoms the direct solver skips; `n` must be in
    /// `(0, 256)` (the C++ `HK_ASSERT`s, mirrored by
    /// [`pack_num_non_directly_solved_atoms`]).
    ///
    /// The default is a no-op for data types without the base field; every
    /// built-in family overrides it.
    fn set_num_non_directly_solved_atoms(&mut self, _n: i32) {}

    /// The disable branch of `enableDirectSolverImpl`: the raw
    /// `m_numNonDirectlySolvedAtoms = 0` write (bypasses the setter's
    /// `n > 0` assertion, exactly as the C++ does).
    fn clear_num_non_directly_solved_atoms(&mut self) {}

    /// `enableDirectSolver(newValue)` — the base `enableDirectSolverImpl`
    /// every family registers through `NullFunctions`.
    ///
    /// Enabling runs the `direct::is_supported_by_direct_solver` check over
    /// [`Self::atom_vec`] and stores the skip count on success; an
    /// unsupported stream fails with `HK_FAILURE` and leaves the count
    /// untouched. Disabling zeroes the count unconditionally.
    ///
    /// Re-enable is idempotent in both C++ and this port: the C++
    /// `getConstraintInfoUtil` exposes the full atom stream through
    /// `m_atoms`/`m_sizeOfAllAtoms` unconditionally (the skip count only
    /// truncates the schema-accumulation loop), so the support check
    /// re-judges the full stream there as well.
    ///
    /// The direct-solver tail schema reserves 6 solver results regardless of
    /// the family runtime's slot count; reconciling that capacity conflict is
    /// deferred to P7 (plan decisions #18/#22) — this phase only lands the
    /// structural support check.
    fn enable_direct_solver(&mut self, enable: bool) -> Result<(), HkResult> {
        if enable {
            let atoms = self.atom_vec();
            match direct::is_supported_by_direct_solver(&atoms) {
                Some((num_atoms_to_skip, _num_dofs)) => {
                    self.set_num_non_directly_solved_atoms(num_atoms_to_skip as i32);
                    Ok(())
                }
                None => Err(HkResult::FAILURE),
            }
        } else {
            self.clear_num_non_directly_solved_atoms();
            Ok(())
        }
    }

    /// `buildJacobian()` — append this constraint's Jacobian schemas to `out`.
    ///
    /// Every family overrides this from P3b onward except wheel-friction,
    /// which has no SDK build path (plan §4.6). The default fails loudly
    /// instead of silently emitting an empty stream. Nothing calls it until
    /// the world switch (P5).
    fn build_jacobian(&self, _input: &BuildInput, _out: &mut SchemaStream) {
        unimplemented!(
            "{} has no Jacobian build path",
            core::any::type_name::<Self>()
        )
    }

    /// `isDirectSolverEnabled()`.
    fn is_direct_solver_enabled(&self) -> bool {
        self.num_non_directly_solved_atoms() != 0
    }
}

/// `hknpConstraintData::getConstraintInfoUtil` — walk the ordered atom stream
/// and accumulate the schema/result/temp totals (plus the `extraSchemaSize`
/// adjustments), mirroring the C++ switch.
pub fn get_constraint_info_util(
    atoms: &[Atom],
    num_non_direct_solved_atoms: i32,
    out: &mut ConstraintInfo,
) {
    use info_base::schema as s;

    out.info.clear();
    out.extra_schema_size = 0;
    out.size_of_all_atoms = atoms.iter().map(|a| a.next_offset() as u32).sum();
    out.info.add_header();

    let direct_enabled = num_non_direct_solved_atoms > 0;
    // In the C++ a large sentinel stands in for "no early stop" when the direct
    // solver is off.
    let limit = if direct_enabled {
        num_non_direct_solved_atoms as usize
    } else {
        usize::MAX
    };

    let mut count = 0usize;
    for atom in atoms {
        if count >= limit {
            break;
        }

        match atom {
            // The atom reports the larger of the simple/stable schema; the
            // `extraSchemaSize` records the delta so upstream can reserve the
            // stable size.
            Atom::BallSocket(bs) => {
                bs.add_to_constraint_info(&mut out.info);
                out.extra_schema_size += s::StableBallSocket::SIZEOF
                    - (3 * s::Bilateral1D::SIZEOF).max(s::StableBallSocket::SIZEOF);
            }
            Atom::Lin(lin) => {
                lin.add_to_constraint_info(&mut out.info);
                out.extra_schema_size += s::BilateralUserTau1D::SIZEOF - s::Bilateral1D::SIZEOF;
            }
            Atom::TwoDAngular(two) => {
                two.add_to_constraint_info(&mut out.info);
                out.extra_schema_size += 2 * s::AngularUserTau1D::SIZEOF - 2 * s::Angular1D::SIZEOF;
            }
            Atom::Ang(ang) => {
                ang.add_to_constraint_info(&mut out.info);
                out.extra_schema_size += ang.num_constrained_axes as i32
                    * (s::AngularUserTau1D::SIZEOF - s::Angular1D::SIZEOF);
            }
            Atom::Pulley(pulley) => {
                pulley.add_to_constraint_info(&mut out.info);
                out.extra_schema_size += s::StablePulley::SIZEOF - s::Pulley1D::SIZEOF;
            }
            // Pivot/transform/stabilization atoms are modifiers: they carry no
            // schema of their own (`HK_SKIP_ATOM_BY_TYPE`).
            Atom::SetLocalTransforms(_)
            | Atom::SetLocalTranslations(_)
            | Atom::SetLocalRotations(_)
            | Atom::SetupStabilization(_) => {}
            // The bridge is always last and terminates the walk (its 100000
            // result sentinel must never be aggregated).
            Atom::Bridge(_) => {
                count = usize::MAX;
                continue;
            }
            // Every remaining atom reports its totals directly (the 3D-angular,
            // deformable and stiff-spring extra terms are `X - X == 0` and are
            // therefore elided here, matching their no-op C++ cases).
            other => other.add_to_constraint_info(&mut out.info),
        }
        count += 1;
    }

    // If the direct solver covers the tail atoms, reserve its schema on top.
    if direct_enabled && count < atoms.len() {
        out.info.size_of_schemas += schema_size(SchemaType::SingleConstraintDirectSolver) as i32;
        out.info.num_solver_elem_temps +=
            schema_num_solver_elem_temps(SchemaType::SingleConstraintDirectSolver).unwrap_or(0)
                as i32;
    }
}

/// Shared `makeClone` for pure-value families: return the already-registered
/// clone when `map` carries one, otherwise clone by value and register it.
pub fn make_value_clone<C>(cd: &C, mut map: Option<&mut ClonedObjectMap>) -> Arc<dyn ConstraintData>
where
    C: ConstraintData + Clone + 'static,
{
    let key = cd as *const C as *const () as usize;
    if let Some(existing) = map.as_ref().and_then(|m| m.constraint_data_map.get(&key)) {
        return Arc::clone(existing);
    }
    let fresh: Arc<dyn ConstraintData> = Arc::new(cd.clone());
    if let Some(m) = map.as_mut() {
        m.constraint_data_map.insert(key, Arc::clone(&fresh));
    }
    fresh
}

/// Shared `makeClone` scaffolding for families whose clone needs a fix-up
/// (motor rebinding, shallow-vs-deep copying and the like): dedup by source
/// address, clone by value, let `adjust` rewrite the clone, then register it.
///
/// The C++ registers the clone in `m_constraintDataMap` *before* fixing up the
/// motor pointer; here the registration happens after `adjust` (the clone is
/// only wrapped in an `Arc` once it is final). The difference is observable
/// only if `adjust` re-enters constraint-data cloning for the same source, so
/// `adjust` must not do that.
pub fn make_clone_adjusted<C, F>(
    cd: &C,
    mut map: Option<&mut ClonedObjectMap>,
    adjust: F,
) -> Arc<dyn ConstraintData>
where
    C: ConstraintData + Clone + 'static,
    F: FnOnce(&mut C, Option<&mut ClonedObjectMap>),
{
    let key = cd as *const C as *const () as usize;
    if let Some(existing) = map.as_ref().and_then(|m| m.constraint_data_map.get(&key)) {
        return Arc::clone(existing);
    }
    let mut fresh = cd.clone();
    adjust(&mut fresh, map.as_deref_mut());
    let fresh: Arc<dyn ConstraintData> = Arc::new(fresh);
    if let Some(m) = map {
        m.constraint_data_map.insert(key, Arc::clone(&fresh));
    }
    fresh
}

/// Pointer-identity comparison for optional motor handles — the C++ compares
/// the raw pointers (`getMotor() == other.getMotor()`).
pub fn motors_eq(
    a: &Option<Arc<dyn ConstraintMotor>>,
    b: &Option<Arc<dyn ConstraintMotor>>,
) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

/// The `HK_ASSERT`s of `setNumNonDirectlySolvedAtomsAndEnableDirectSolving`
/// (`0 < n < 256`) plus the `hkUint8` narrowing, shared by every family's
/// [`ConstraintData::set_num_non_directly_solved_atoms`] override.
pub fn pack_num_non_directly_solved_atoms(n: i32) -> u8 {
    debug_assert!(
        n > 0,
        "In hknpConstraintData::setNumNonDirectlySolvedAtoms the input number must be greater than 0"
    );
    debug_assert!(
        n < 256,
        "In hknpConstraintData::setNumNonDirectlySolvedAtoms the input number must be less than 256"
    );
    n as u8
}

mod direct;

pub mod angular_friction;
pub mod ball_and_socket;
pub mod clearance;
pub mod cog_wheel;
pub mod deformable_fixed;
pub mod fixed;
pub mod hinge;
pub mod limited_hinge;
pub mod parametric_curve;
pub mod point_to_path;
pub mod point_to_plane;
pub mod prismatic;
pub mod pulley;
pub mod rack_and_pinion;
pub mod ragdoll;
pub mod rotational;
pub mod six_dof;
pub mod stiff_spring;
pub mod wheel;
pub mod wheel_friction;
pub mod wrapper;

#[cfg(test)]
mod tests {
    use super::super::atom::{
        BallSocketAtom, LinAtom, SetLocalTranslationsAtom, SetupStabilizationAtom,
    };
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn constraint_type_discriminants_match_sdk() {
        assert_eq!(ConstraintType::BallAndSocket as u8, 0);
        assert_eq!(ConstraintType::Hinge as u8, 1);
        assert_eq!(ConstraintType::LimitedHinge as u8, 2);
        assert_eq!(ConstraintType::SixDof as u8, 3);
        assert_eq!(ConstraintType::Ragdoll as u8, 4);
        assert_eq!(ConstraintType::Fixed as u8, 5);
        assert_eq!(ConstraintType::StiffSpring as u8, 6);
        assert_eq!(ConstraintType::Prismatic as u8, 7);
        assert_eq!(ConstraintType::Pulley as u8, 8);
        assert_eq!(ConstraintType::RackAndPinion as u8, 9);
        assert_eq!(ConstraintType::Rotational as u8, 10);
        assert_eq!(ConstraintType::PointToPath as u8, 11);
        assert_eq!(ConstraintType::PointToPlane as u8, 12);
        assert_eq!(ConstraintType::AngularFriction as u8, 13);
        assert_eq!(ConstraintType::CogWheel as u8, 14);
        assert_eq!(ConstraintType::Wheel as u8, 15);
        assert_eq!(ConstraintType::WheelFriction as u8, 16);
        assert_eq!(ConstraintType::LinearSlack as u8, 17);
        assert_eq!(ConstraintType::DeformableFixed as u8, 18);
        assert_eq!(ConstraintType::Breakable as u8, 19);
        assert_eq!(ConstraintType::Malleable as u8, 20);
        assert_eq!(ConstraintType::User0 as u8, 21);
        assert_eq!(ConstraintType::User15 as u8, 36);
        assert_eq!(ConstraintType::NumConstraintTypes as u8, 37);
    }

    #[test]
    fn solver_results_layout_matches_sdk() {
        assert_eq!(
            (size_of::<SolverResults>(), align_of::<SolverResults>()),
            (8, 4)
        );
    }

    #[test]
    fn util_accumulates_basic_stream() {
        // Ball-and-socket minimal stream: pivots + stabilization + ball socket.
        let atoms = [
            Atom::SetLocalTranslations(SetLocalTranslationsAtom::default()),
            Atom::SetupStabilization(SetupStabilizationAtom::default()),
            Atom::BallSocket(BallSocketAtom::default()),
        ];
        let mut info = ConstraintInfo::default();
        get_constraint_info_util(&atoms, 0, &mut info);

        // Header (32) + ball-socket schema (max(3*48,128)=144).
        assert_eq!(info.info.size_of_schemas, 32 + 144);
        assert_eq!(info.info.num_solver_results, 3);
        assert_eq!(info.info.num_solver_elem_temps, 3);
        // 48 + 32 + 32 == 112 bytes of atoms.
        assert_eq!(info.size_of_all_atoms, 112);
        // Stable(128) is smaller than the simple chain it reports; extra is negative.
        assert_eq!(info.extra_schema_size, 128 - 144);
    }

    #[test]
    fn util_applies_lin_extra_schema_size() {
        let atoms = [Atom::Lin(LinAtom::default())];
        let mut info = ConstraintInfo::default();
        get_constraint_info_util(&atoms, 0, &mut info);

        // Header (32) + Lin schema (max(48,64)=64).
        assert_eq!(info.info.size_of_schemas, 32 + 64);
        // BilateralUserTau1D(64) exceeds Bilateral1D(48) by 16.
        assert_eq!(info.extra_schema_size, 64 - 48);
    }

    #[test]
    fn util_direct_solver_tail_replaces_skipped_atoms() {
        let atoms = [
            Atom::SetLocalTranslations(SetLocalTranslationsAtom::default()),
            Atom::SetupStabilization(SetupStabilizationAtom::default()),
            Atom::BallSocket(BallSocketAtom::default()),
        ];
        let mut info = ConstraintInfo::default();
        // The first 2 atoms are solved non-directly; the ball socket is
        // direct-solved, so its schema is replaced by the direct-solver tail.
        get_constraint_info_util(&atoms, 2, &mut info);

        // Header (32) + SingleConstraintDirectSolver (320); no ball-socket
        // schema, results or temps; no ball-socket extra delta either.
        assert_eq!(info.info.size_of_schemas, 32 + 320);
        assert_eq!(info.info.num_solver_results, 0);
        assert_eq!(info.info.num_solver_elem_temps, 6);
        assert_eq!(info.extra_schema_size, 0);
        // The atom-stream extent still covers all atoms.
        assert_eq!(info.size_of_all_atoms, 112);
    }
}
