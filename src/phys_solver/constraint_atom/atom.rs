//! The 27 constraint atom structs (`hknpConstraintAtom` and its derivations).
//!
//! Ports `original/Physics/Source/Physics/Physics/Dynamics/Constraint/Atom/hknpConstraintAtom.h`.
//!
//! # Layout contract (§4.4)
//!
//! Every atom is `#[repr(C, align(16))]` and reproduces the C++ field order,
//! width and alignment exactly: the `hknpConstraintAtom` base sub-object is the
//! 2-byte `hkEnum<AtomType, hkUint16>` discriminator plus tail padding to the
//! 16-byte `HK_REAL_ALIGNMENT` boundary, so every derived field begins at byte
//! 16. `next()` is `HK_NEXT_MULTIPLE_OF(16, size_of)`. Member sizes: `hkReal`
//! = `f32`, `hkUint8`/`hkBool`/`hkUFloat8`/`hkInt8` = `u8`, `hkInt16` = `i16`,
//! `hkEnum<_,u16>` = `u16`, `hkRelPtr`/`hkViewPtr`/function pointers = 8-byte
//! [`PtrSlot`].
//!
//! The embedded vector/quaternion/matrix/transform members use the dedicated
//! layout types below rather than the `glam` re-exports: `glam`'s sizes and
//! alignments follow its SIMD feature configuration, not the SDK ABI, and this
//! module must match `hkVector4` (16 B), `hkQuaternion` (16 B), `hkMatrix3` /
//! `hkRotation` (48 B) and `hkTransform` (64 B) byte-for-byte. Numeric paths
//! (P3+) convert to/from `crate::base_math` as needed.

use super::info::{ConstraintInfo, SchemaTotals, schema};

/// SDK `HK_REAL_MAX` (`HK_FLOAT_MAX`) — the literal `3.40282e+38f`, bit pattern
/// `0x7F7FFFEE`. This is 17 ULP *below* IEEE `f32::MAX`; using `f32::MAX` here
/// would silently diverge from the SDK's default impulse clamps.
pub const REAL_MAX: f32 = 3.40282e38_f32;
/// SDK `HK_REAL_HIGH` (`HK_FLOAT_HIGH`, slightly below `sqrt(FLT_MAX)`).
pub const REAL_HIGH: f32 = 1.844_672_6e19;
/// SDK `HK_REAL_PI`.
pub const REAL_PI: f32 = core::f32::consts::PI;

/// `HK_NEXT_MULTIPLE_OF(16, size)` — the byte offset of the next atom in a
/// packed `hknpConstraintData` stream.
pub const fn next_multiple_of_16(size: usize) -> usize {
    (size + 15) & !15
}

// ---------------------------------------------------------------------------
// Layout-only math types (see module docs)
// ---------------------------------------------------------------------------

/// `hkVector4` layout: four `f32`, 16 bytes, 16-aligned.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vector4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Vector4 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 0.0,
    };
}

impl Default for Vector4 {
    fn default() -> Self {
        Self::ZERO
    }
}

/// `hkQuaternion` layout: sixteen bytes, 16-aligned.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quaternion {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Quaternion {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };
}

/// `hkRotation` / `hkMatrix3` layout: three 16-byte columns, 48 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotationMatrix3 {
    pub col0: Vector4,
    pub col1: Vector4,
    pub col2: Vector4,
}

impl RotationMatrix3 {
    pub const IDENTITY: Self = Self {
        col0: Vector4 {
            x: 1.0,
            y: 0.0,
            z: 0.0,
            w: 0.0,
        },
        col1: Vector4 {
            x: 0.0,
            y: 1.0,
            z: 0.0,
            w: 0.0,
        },
        col2: Vector4 {
            x: 0.0,
            y: 0.0,
            z: 1.0,
            w: 0.0,
        },
    };

    /// `hkRotation::isOrthonormal(epsilon)` — deviation < epsilon, where the
    /// deviation is the max of `|col·col − 1| / 2` over the three columns and
    /// the largest abs component of `col0 × col1 − col2` and
    /// `col1 × col2 − col0`. Only the xyz lanes participate.
    pub fn is_orthonormal(&self, epsilon: f32) -> bool {
        let dev_col = |v: &Vector4| {
            let len_sq = v.x * v.x + v.y * v.y + v.z * v.z;
            (len_sq - 1.0).abs() * 0.5
        };
        let mut dev = dev_col(&self.col0)
            .max(dev_col(&self.col1))
            .max(dev_col(&self.col2));

        let cross = |a: &Vector4, b: &Vector4| Vector4 {
            x: a.y * b.z - a.z * b.y,
            y: a.z * b.x - a.x * b.z,
            z: a.x * b.y - a.y * b.x,
            w: 0.0,
        };
        let c01 = cross(&self.col0, &self.col1);
        let d01 = Vector4 {
            x: (c01.x - self.col2.x).abs(),
            y: (c01.y - self.col2.y).abs(),
            z: (c01.z - self.col2.z).abs(),
            w: 0.0,
        };
        let c12 = cross(&self.col1, &self.col2);
        let d12 = Vector4 {
            x: (c12.x - self.col0.x).abs(),
            y: (c12.y - self.col0.y).abs(),
            z: (c12.z - self.col0.z).abs(),
            w: 0.0,
        };
        dev = dev
            .max(d01.x.max(d01.y).max(d01.z))
            .max(d12.x.max(d12.y).max(d12.z));
        dev < epsilon
    }
}

/// `hkTransform` layout: rotation matrix plus translation, 64 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub rotation: RotationMatrix3,
    pub translation: Vector4,
}

impl Transform {
    pub const IDENTITY: Self = Self {
        rotation: RotationMatrix3::IDENTITY,
        translation: Vector4::ZERO,
    };
}

/// Eight-byte opaque slot matching the in-memory representation of `hkRelPtr`
/// (`hkInt64` offset), `hkViewPtr` (native pointer) and function pointers.
///
/// P0 is layout-only; the concrete reference (an `Arc<dyn ConstraintMotor>`,
/// `Axle` handle, `ConstraintData` view or build-function enum) is bound to
/// this slot from P2 onward.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PtrSlot(pub u64);

// ---------------------------------------------------------------------------
// Enumerations
// ---------------------------------------------------------------------------

/// `hknpConstraintAtom::AtomType` — the 2-byte discriminator of every atom.
///
/// Values are serialized into asset files, so they must never be renumbered.
/// New atoms are added from `TypeOverwritePivot` (27) onward. `TypeLinSoftDeleted`
/// (8) and `TypeOverwritePivot` (27) are sentinels with no associated struct.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomType {
    TypeInvalid = 0,
    TypeBridge = 1,
    TypeSetLocalTransforms = 2,
    TypeSetLocalTranslations = 3,
    TypeSetLocalRotations = 4,
    TypeBallSocket = 5,
    TypeStiffSpring = 6,
    TypeLin = 7,
    /// Sentinel: the deleted soft-linear-limit type (8), invalid now.
    TypeLinSoftDeleted = 8,
    TypeLinLimit = 9,
    TypeLinFriction = 10,
    TypeLinMotor = 11,
    Type2dAng = 12,
    TypeAng = 13,
    TypeAngLimit = 14,
    TypeTwistLimit = 15,
    TypeConeLimit = 16,
    TypeAngFriction = 17,
    TypeAngMotor = 18,
    TypeRagdollMotor = 19,
    TypePulley = 20,
    TypeRackAndPinion = 21,
    TypeCogWheel = 22,
    TypeSetupStabilization = 23,
    Type3dAng = 24,
    TypeDeformable3dLin = 25,
    TypeDeformable3dAng = 26,
    /// Sentinel: patch/enum values are added from here (inclusive) onward.
    TypeOverwritePivot = 27,
    TypeWheelFriction = 28,
    TypeEllipticalLimit = 29,
    TypeMax = 30,
}

/// `hknpConstraintAtom::BodySpaceIndex` — which body's space an atom is defined in.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodySpaceIndex {
    BodyA = 0,
    BodyB = 1,
}

/// `hknpStiffSpringConstraintAtom::ProjectionAxis` — the projection-axis bit
/// flags for the stiff-spring atom.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectionAxis {
    AxisX = 1 << 0,
    AxisY = 1 << 1,
    AxisZ = 1 << 2,
}

/// `hknpConstraintAtomStiffness::Type`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StiffnessKind {
    TauDampingFactors = 0,
    SpringDamper = 1,
}

/// `hknpRagdollMotorConstraintAtom::RagdollMotorMode`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RagdollMotorMode {
    Orthogonal3d = 0,
    Slerp3d = 1,
}

/// `hknpConstraintAtomStiffness` — tau/damping or spring/damper parameters, 12 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtomStiffness {
    pub strength: f32,
    pub damping: f32,
    pub kind: StiffnessKind,
    pub _pad: [u8; 3],
}

impl Default for AtomStiffness {
    fn default() -> Self {
        Self {
            strength: 1.0,
            damping: 1.0,
            kind: StiffnessKind::TauDampingFactors,
            _pad: [0; 3],
        }
    }
}

impl AtomStiffness {
    /// `setTauAndDampingFactors(tauFactor, dampingFactor)` — also selects the
    /// tau/damping interpretation (the C++ debug-warns outside [−0.001, 1.001]).
    pub fn set_tau_and_damping_factors(&mut self, tau_factor: f32, damping_factor: f32) {
        self.kind = StiffnessKind::TauDampingFactors;
        self.strength = tau_factor;
        self.damping = damping_factor;
    }

    /// `getTauAndDampingFactors(tauFactorOut, dampingFactorOut)` — returns
    /// `(tau, damping)`. The C++ only debug-warns when the kind is not
    /// tau/damping; it still returns the two fields, as this does.
    pub fn tau_and_damping_factors(&self) -> (f32, f32) {
        (self.strength, self.damping)
    }

    /// `getConvertedTauDampingValues(solverTau, solverDamping, effectiveMass,
    /// subStepDeltaTime)` — the `(tau, damping)` the solver actually uses.
    ///
    /// A spring/damper pair is converted through the effective mass (with
    /// `HK_DIV_SET_ZERO`, so a zero mass gives a zero inverse) and clamped to
    /// `[0, 1]`; tau/damping factors are just scaled by the solver values.
    pub fn converted_tau_damping_values(
        &self,
        solver_tau: f32,
        solver_damping: f32,
        effective_mass: f32,
        sub_step_delta_time: f32,
    ) -> (f32, f32) {
        if self.kind == StiffnessKind::SpringDamper {
            let inv_eff_mass = if effective_mass == 0.0 {
                0.0
            } else {
                1.0 / effective_mass
            };
            let dt = sub_step_delta_time;
            let tau = (inv_eff_mass * (self.strength * dt * dt)).clamp(0.0, 1.0);
            let damping = (inv_eff_mass * (self.damping * dt)).clamp(0.0, 1.0);
            (tau, damping)
        } else {
            (solver_tau * self.strength, solver_damping * self.damping)
        }
    }
}

// ---------------------------------------------------------------------------
// Common atom interface (`hknpConstraintAtom` base methods)
// ---------------------------------------------------------------------------

/// The methods shared by every atom, mirroring the `hknpConstraintAtom` base.
pub trait ConstraintAtom: Sized {
    /// `getType()`.
    fn atom_type(&self) -> AtomType;
    /// `numSolverResults()` — solver-result slots this atom requires.
    fn num_solver_results(&self) -> i32;
    /// `addToConstraintInfo()` — reports schema/result/temp memory.
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo);
    /// `next()` — byte offset to the following atom in a packed stream.
    fn next_offset() -> usize {
        next_multiple_of_16(core::mem::size_of::<Self>())
    }
}

/// `hkVector4UtilImpl<hkFloat32>::toRange(v, radius, diameter, diameterReciprocal, k)`
/// — reduce `v` into `[-radius, radius]` by whole `diameter` steps,
/// accumulating the step count in `k` (the C++ takes `k` by reference and
/// zeroes it on entry).
pub(crate) fn to_range(v: f32, radius: f32, k: &mut f32) -> f32 {
    *k = 0.0;
    let diameter = radius + radius;
    let inv_diameter = 1.0 / diameter;
    let mut cv = v;
    loop {
        // The C++ debug-builds assert `cvc.isOk() && cv.isOk()` here
        // ("NaN detected, this will cause an infinite loop"); release builds
        // hang on NaN/inf, and so does this port.
        debug_assert!(
            cv.is_finite(),
            "NaN detected, this will cause an infinite loop"
        );
        let kf = ((cv + radius) * inv_diameter).floor();
        cv -= kf * diameter;
        *k += kf;
        // The C++ clamps into a temporary and loops until `cv` already is
        // clamped; the clamp is never written back.
        if cv.clamp(-radius, radius) == cv {
            return cv;
        }
    }
}

// Common 16-byte atom preamble, reproduced verbatim in every struct below:
// `hknpConstraintAtom` is `HK_CLASSALIGN(struct, HK_REAL_ALIGNMENT)` with only
// `m_type`, so the base sub-object occupies 16 bytes and each derived member
// starts at offset 16. `macro_rules!` cannot expand to struct fields, so the
// two lines are written out (not macro-generated).
//
//     pub atom_type: AtomType,
//     pub _base_pad: [u8; 14],

// ---------------------------------------------------------------------------
// Atoms
// ---------------------------------------------------------------------------

/// `hknpSetupStabilizationAtom` (23).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SetupStabilizationAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub max_lin_impulse: f32,
    pub max_ang_impulse: f32,
    pub max_angle: f32,
}

impl Default for SetupStabilizationAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeSetupStabilization,
            _base_pad: [0; 14],
            max_lin_impulse: REAL_MAX,
            max_ang_impulse: REAL_MAX,
            max_angle: REAL_HIGH,
        }
    }
}

impl ConstraintAtom for SetupStabilizationAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeSetupStabilization
    }
    fn num_solver_results(&self) -> i32 {
        0
    }
    fn add_to_constraint_info(&self, _info: &mut ConstraintInfo) {}
}

/// `hknp3dAngConstraintAtom` (24).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThreeDAngularAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub tau_factor: f32,
    pub damping_factor: f32,
}

impl Default for ThreeDAngularAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::Type3dAng,
            _base_pad: [0; 14],
            tau_factor: 1.0,
            damping_factor: 1.0,
        }
    }
}

impl ConstraintAtom for ThreeDAngularAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::Type3dAng
    }
    fn num_solver_results(&self) -> i32 {
        schema::StableAngular3D::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_one::<schema::StableAngular3D>();
    }
}

/// `hknpDeformableLinConstraintAtom` (25).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeformableLinAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub offset: Vector4,
    pub yield_strength_diag: Vector4,
    pub yield_strength_off_diag: Vector4,
    pub ultimate_strength_diag: Vector4,
    pub ultimate_strength_off_diag: Vector4,
}

impl Default for DeformableLinAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeDeformable3dLin,
            _base_pad: [0; 14],
            offset: Vector4::ZERO,
            // C++ ctor leaves the strength tensors uninitialized.
            yield_strength_diag: Vector4::ZERO,
            yield_strength_off_diag: Vector4::ZERO,
            ultimate_strength_diag: Vector4::ZERO,
            ultimate_strength_off_diag: Vector4::ZERO,
        }
    }
}

impl ConstraintAtom for DeformableLinAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeDeformable3dLin
    }
    fn num_solver_results(&self) -> i32 {
        schema::DeformableLinear3D::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_one::<schema::DeformableLinear3D>();
    }
}

/// `hknpDeformableAngConstraintAtom` (26).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeformableAngAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub offset: Quaternion,
    pub yield_strength_diag: Vector4,
    pub yield_strength_off_diag: Vector4,
    pub ultimate_strength_diag: Vector4,
    pub ultimate_strength_off_diag: Vector4,
}

impl Default for DeformableAngAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeDeformable3dAng,
            _base_pad: [0; 14],
            offset: Quaternion::IDENTITY,
            // C++ ctor leaves the strength tensors uninitialized.
            yield_strength_diag: Vector4::ZERO,
            yield_strength_off_diag: Vector4::ZERO,
            ultimate_strength_diag: Vector4::ZERO,
            ultimate_strength_off_diag: Vector4::ZERO,
        }
    }
}

impl ConstraintAtom for DeformableAngAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeDeformable3dAng
    }
    fn num_solver_results(&self) -> i32 {
        schema::DeformableAngular3D::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_one::<schema::DeformableAngular3D>();
    }
}

/// `hknpBallSocketConstraintAtom` (5).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BallSocketAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    /// `hkUFloat8` raw byte; the SDK ctor initializes it to `1.0f`, which
    /// `hkUFloat8` encodes as `0x30` (`s_encodedFloats[0x30] = 0x4000` decodes
    /// to exactly `1.0f`).
    pub velocity_stabilization_factor: u8,
    /// `hkBool`.
    pub enable_linear_impulse_limit: u8,
    pub _pad0: [u8; 2],
    pub tau_factor: f32,
    pub damping_factor: f32,
    pub inertia_stabilization_factor: f32,
}

impl Default for BallSocketAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeBallSocket,
            _base_pad: [0; 14],
            velocity_stabilization_factor: 0x30,
            enable_linear_impulse_limit: 0,
            _pad0: [0; 2],
            tau_factor: 1.0,
            damping_factor: 1.0,
            inertia_stabilization_factor: 0.0,
        }
    }
}

impl ConstraintAtom for BallSocketAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeBallSocket
    }
    fn num_solver_results(&self) -> i32 {
        (3 * schema::Bilateral1D::RESULTS).max(schema::StableBallSocket::RESULTS)
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        let schema_size = (3 * schema::Bilateral1D::SIZEOF).max(schema::StableBallSocket::SIZEOF);
        let temps = (3 * schema::Bilateral1D::TEMPS).max(schema::StableBallSocket::TEMPS);
        info.add(schema_size, self.num_solver_results(), temps);
    }
}

/// `hknpStiffSpringConstraintAtom` (6).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StiffSpringAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub length: f32,
    pub max_length: f32,
    pub spring_constant: f32,
    pub spring_damping: f32,
    pub tau_factor: f32,
    pub damping_factor: f32,
    /// `hkFlags<ProjectionAxis, hkUint8>` — the raw bit-mask.
    pub projection_axes: u8,
    pub is_enabled: u8,
    pub _pad0: [u8; 2],
}

impl Default for StiffSpringAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeStiffSpring,
            _base_pad: [0; 14],
            // C++ ctor leaves `m_length`/`m_maxLength` uninitialized.
            length: 0.0,
            max_length: 0.0,
            spring_constant: -1.0,
            spring_damping: -1.0,
            tau_factor: 1.0,
            damping_factor: 1.0,
            projection_axes: 0,
            is_enabled: 1,
            _pad0: [0; 2],
        }
    }
}

impl StiffSpringAtom {
    /// `setProjectionAxis(axisIndex, value)` — sets or clears a projection-axis
    /// bit in `m_projectionAxes`.
    pub fn set_projection_axis(&mut self, axis_index: ProjectionAxis, value: bool) {
        let bit = axis_index as u8;
        if value {
            self.projection_axes |= bit;
        } else {
            self.projection_axes &= !bit;
        }
    }

    /// `getProjectionAxis()` — returns the projected axis index (`0` = X,
    /// `1` = Y, `2` = Z) or `-1` when no axis is set / all three are set.
    ///
    /// With two bits set, the single non-projected axis is returned instead
    /// (the pair defines a projection plane).
    pub fn get_projection_axis(&self) -> i32 {
        const LIST: [u8; 3] = [
            ProjectionAxis::AxisX as u8,
            ProjectionAxis::AxisY as u8,
            ProjectionAxis::AxisZ as u8,
        ];
        let mut num_proj_axis = 0;
        let mut proj_axis_return: i32 = -1;
        let mut last_non_projected_axis: i32 = -1;
        for (counter, &bit) in LIST.iter().enumerate() {
            let is_axis_projected = (self.projection_axes & bit) != 0;
            if is_axis_projected {
                proj_axis_return = counter as i32;
                num_proj_axis += 1;
            } else {
                last_non_projected_axis = counter as i32;
            }
        }
        if num_proj_axis == 2 {
            proj_axis_return = last_non_projected_axis;
        } else if num_proj_axis == 3 {
            proj_axis_return = -1;
        }
        proj_axis_return
    }
}

impl ConstraintAtom for StiffSpringAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeStiffSpring
    }
    fn num_solver_results(&self) -> i32 {
        schema::StableStiffSpring::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_one::<schema::StableStiffSpring>();
    }
}

/// `hknpSetLocalTransformsConstraintAtom` (2).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SetLocalTransformsAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub transform_a: Transform,
    pub transform_b: Transform,
}

impl Default for SetLocalTransformsAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeSetLocalTransforms,
            _base_pad: [0; 14],
            transform_a: Transform {
                rotation: RotationMatrix3 {
                    col0: Vector4::ZERO,
                    col1: Vector4::ZERO,
                    col2: Vector4::ZERO,
                },
                translation: Vector4::ZERO,
            },
            transform_b: Transform {
                rotation: RotationMatrix3 {
                    col0: Vector4::ZERO,
                    col1: Vector4::ZERO,
                    col2: Vector4::ZERO,
                },
                translation: Vector4::ZERO,
            },
        }
    }
}

impl ConstraintAtom for SetLocalTransformsAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeSetLocalTransforms
    }
    fn num_solver_results(&self) -> i32 {
        0
    }
    fn add_to_constraint_info(&self, _info: &mut ConstraintInfo) {}
}

/// `hknpSetLocalTranslationsConstraintAtom` (3).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SetLocalTranslationsAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub translation_a: Vector4,
    pub translation_b: Vector4,
}

impl Default for SetLocalTranslationsAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeSetLocalTranslations,
            _base_pad: [0; 14],
            translation_a: Vector4::ZERO,
            translation_b: Vector4::ZERO,
        }
    }
}

impl ConstraintAtom for SetLocalTranslationsAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeSetLocalTranslations
    }
    fn num_solver_results(&self) -> i32 {
        0
    }
    fn add_to_constraint_info(&self, _info: &mut ConstraintInfo) {}
}

/// `hknpSetLocalRotationsConstraintAtom` (4).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SetLocalRotationsAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub rotation_a: RotationMatrix3,
    pub rotation_b: RotationMatrix3,
}

impl Default for SetLocalRotationsAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeSetLocalRotations,
            _base_pad: [0; 14],
            rotation_a: RotationMatrix3 {
                col0: Vector4::ZERO,
                col1: Vector4::ZERO,
                col2: Vector4::ZERO,
            },
            rotation_b: RotationMatrix3 {
                col0: Vector4::ZERO,
                col1: Vector4::ZERO,
                col2: Vector4::ZERO,
            },
        }
    }
}

impl ConstraintAtom for SetLocalRotationsAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeSetLocalRotations
    }
    fn num_solver_results(&self) -> i32 {
        0
    }
    fn add_to_constraint_info(&self, _info: &mut ConstraintInfo) {}
}

/// `hknpLinConstraintAtom` (7).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub axis_index: u8,
    pub body_space_index: BodySpaceIndex,
    pub _pad0: [u8; 2],
    pub tau_factor: f32,
    pub damping_factor: f32,
}

impl Default for LinAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeLin,
            _base_pad: [0; 14],
            axis_index: 0,
            body_space_index: BodySpaceIndex::BodyB,
            _pad0: [0; 2],
            tau_factor: 1.0,
            damping_factor: 1.0,
        }
    }
}

impl ConstraintAtom for LinAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeLin
    }
    fn num_solver_results(&self) -> i32 {
        schema::Bilateral1D::RESULTS.max(schema::BilateralUserTau1D::RESULTS)
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        let schema_size = schema::Bilateral1D::SIZEOF.max(schema::BilateralUserTau1D::SIZEOF);
        let temps = schema::Bilateral1D::TEMPS.max(schema::BilateralUserTau1D::TEMPS);
        info.add(schema_size, self.num_solver_results(), temps);
    }
}

/// `hknpAngConstraintAtom` (13).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub constrained_axes: [u8; 3],
    pub num_constrained_axes: u8,
    pub tau_factor: f32,
    pub damping_factor: f32,
}

impl Default for AngAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeAng,
            _base_pad: [0; 14],
            constrained_axes: [0; 3],
            num_constrained_axes: 0,
            tau_factor: 1.0,
            damping_factor: 1.0,
        }
    }
}

impl ConstraintAtom for AngAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeAng
    }
    fn num_solver_results(&self) -> i32 {
        self.num_constrained_axes as i32
            * schema::Angular1D::RESULTS.max(schema::AngularUserTau1D::RESULTS)
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        let n = self.num_constrained_axes as i32;
        let schema_size = n * schema::Angular1D::SIZEOF.max(schema::AngularUserTau1D::SIZEOF);
        let temps = n * schema::Angular1D::TEMPS.max(schema::AngularUserTau1D::TEMPS);
        info.add(schema_size, self.num_solver_results(), temps);
    }
}

/// `hknp2dAngConstraintAtom` (12).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoDAngularAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub free_rotation_axis: u8,
    pub body_space_index: BodySpaceIndex,
    pub _pad0: [u8; 2],
    pub tau_factor: f32,
    pub damping_factor: f32,
}

impl Default for TwoDAngularAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::Type2dAng,
            _base_pad: [0; 14],
            free_rotation_axis: 0,
            body_space_index: BodySpaceIndex::BodyB,
            _pad0: [0; 2],
            tau_factor: 1.0,
            damping_factor: 1.0,
        }
    }
}

impl ConstraintAtom for TwoDAngularAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::Type2dAng
    }
    fn num_solver_results(&self) -> i32 {
        (2 * schema::Angular1D::RESULTS).max(2 * schema::AngularUserTau1D::RESULTS)
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        let schema_size = (2 * schema::Angular1D::SIZEOF).max(2 * schema::AngularUserTau1D::SIZEOF);
        let temps = (2 * schema::Angular1D::TEMPS).max(2 * schema::AngularUserTau1D::TEMPS);
        info.add(schema_size, self.num_solver_results(), temps);
    }
}

/// `hknpLinLimitConstraintAtom` (9).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinLimitAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub axis_index: u8,
    pub body_space_index: BodySpaceIndex,
    pub _pad0: [u8; 2],
    pub min: f32,
    pub max: f32,
    pub stiffness: AtomStiffness,
}

impl Default for LinLimitAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeLinLimit,
            _base_pad: [0; 14],
            axis_index: 0,
            body_space_index: BodySpaceIndex::BodyB,
            _pad0: [0; 2],
            min: 0.0,
            max: 0.0,
            stiffness: AtomStiffness::default(),
        }
    }
}

impl ConstraintAtom for LinLimitAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeLinLimit
    }
    fn num_solver_results(&self) -> i32 {
        schema::LinearLimits1D::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_one::<schema::LinearLimits1D>();
    }
}

/// `hknpAngLimitConstraintAtom` (14).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngLimitAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub is_enabled: u8,
    pub limit_axis: u8,
    pub cosine_axis: u8,
    pub body_space_index: BodySpaceIndex,
    pub min_angle: f32,
    pub max_angle: f32,
    pub stiffness: AtomStiffness,
}

impl Default for AngLimitAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeAngLimit,
            _base_pad: [0; 14],
            is_enabled: 1,
            limit_axis: 0,
            cosine_axis: 1,
            body_space_index: BodySpaceIndex::BodyB,
            min_angle: 0.0,
            max_angle: 0.0,
            stiffness: AtomStiffness::default(),
        }
    }
}

impl ConstraintAtom for AngLimitAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeAngLimit
    }
    fn num_solver_results(&self) -> i32 {
        schema::AngularLimits1D::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_one::<schema::AngularLimits1D>();
    }
}

/// `hknpTwistLimitConstraintAtom` (15).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwistLimitAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub is_enabled: u8,
    pub twist_axis: u8,
    pub ref_axis: u8,
    pub _pad0: u8,
    pub min_angle: f32,
    pub max_angle: f32,
    pub stiffness: AtomStiffness,
}

impl Default for TwistLimitAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeTwistLimit,
            _base_pad: [0; 14],
            is_enabled: 1,
            twist_axis: 0,
            ref_axis: 1,
            _pad0: 0,
            min_angle: -REAL_HIGH,
            max_angle: REAL_HIGH,
            stiffness: AtomStiffness::default(),
        }
    }
}

impl TwistLimitAtom {
    /// `setLimits(minAngleIn, maxAngleIn)` — normalises the range so that
    /// `min <= max` and `[min, max]` intersects `[-pi, pi]`, shifting both
    /// bounds by whole turns when needed. Returns whether the stored values
    /// changed (the C++ returns the same flag).
    pub fn set_limits(&mut self, min_angle_in: f32, max_angle_in: f32) -> bool {
        let mut min_angle = min_angle_in;
        let mut max_angle = max_angle_in;
        if min_angle > max_angle {
            core::mem::swap(&mut min_angle, &mut max_angle);
        }

        // `toRange` only fires when a bound sits outside [-pi, pi]; the C++ discards
        // its return value and only keeps the whole-turn count `k`, which is
        // then subtracted from both original bounds.
        let mut k = 0.0_f32;
        if min_angle > REAL_PI {
            to_range(min_angle, REAL_PI, &mut k);
        } else if max_angle < -REAL_PI {
            to_range(max_angle, REAL_PI, &mut k);
        }

        let shift = (REAL_PI + REAL_PI) * k;
        min_angle -= shift;
        max_angle -= shift;

        let changed = min_angle != self.min_angle || max_angle != self.max_angle;
        self.min_angle = min_angle;
        self.max_angle = max_angle;
        changed
    }

    /// `getMinLimit()`.
    pub fn get_min_limit(&self) -> f32 {
        self.min_angle
    }

    /// `getMaxLimit()`.
    pub fn get_max_limit(&self) -> f32 {
        self.max_angle
    }
}

impl ConstraintAtom for TwistLimitAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeTwistLimit
    }
    fn num_solver_results(&self) -> i32 {
        schema::AngularLimits1D::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_one::<schema::AngularLimits1D>();
    }
}

/// `hknpConeLimitConstraintAtom` (16).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConeLimitAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub is_enabled: u8,
    pub twist_axis_in_a: u8,
    pub ref_axis_in_b: u8,
    pub _pad0: u8,
    pub stiffness: AtomStiffness,
    pub min_angle: f32,
    pub max_angle: f32,
    pub inv_cos_min_angle: f32,
    pub inv_cos_max_angle: f32,
    pub tan_min_angle: f32,
    pub tan_max_angle: f32,
}

impl Default for ConeLimitAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeConeLimit,
            _base_pad: [0; 14],
            is_enabled: 1,
            twist_axis_in_a: 0,
            ref_axis_in_b: 1,
            _pad0: 0,
            stiffness: AtomStiffness::default(),
            min_angle: 0.0,
            max_angle: 0.0,
            inv_cos_min_angle: 0.0,
            inv_cos_max_angle: 0.0,
            tan_min_angle: 0.0,
            tan_max_angle: 0.0,
        }
    }
}

impl ConeLimitAtom {
    /// `getInvCosAngleThreshold()` — the reciprocal-cosine cutoff above which
    /// `hknpJacobianConeLimitSchema::calculateError()` switches to the
    /// square-root estimate.
    pub const INV_COS_ANGLE_THRESHOLD: f32 = 1.0 / 0.9;

    /// `setMinAngle(minAngle)` — also refreshes the estimate coefficients.
    /// A non-positive minimum disables the limit (large negative error).
    pub fn set_min_angle(&mut self, min_angle: f32) {
        self.min_angle = min_angle;
        if min_angle > 0.0 {
            let (inv_cos, tan) = Self::calculate_estimate_coefficients(min_angle);
            self.inv_cos_min_angle = inv_cos;
            self.tan_min_angle = tan;
        } else {
            self.inv_cos_min_angle = Self::INV_COS_ANGLE_THRESHOLD + 1.0;
            self.tan_min_angle = -REAL_HIGH;
        }
    }

    /// `setMaxAngle(maxAngle)` — also refreshes the estimate coefficients.
    /// An angle of at least pi disables the limit.
    pub fn set_max_angle(&mut self, max_angle: f32) {
        self.max_angle = max_angle;
        if max_angle < REAL_PI {
            let (inv_cos, tan) = Self::calculate_estimate_coefficients(max_angle);
            self.inv_cos_max_angle = inv_cos;
            self.tan_max_angle = tan;
        } else {
            self.inv_cos_max_angle = Self::INV_COS_ANGLE_THRESHOLD + 1.0;
            self.tan_max_angle = REAL_HIGH;
        }
    }

    /// `getMinAngle()`.
    pub fn get_min_angle(&self) -> f32 {
        self.min_angle
    }

    /// `getMaxAngle()`.
    pub fn get_max_angle(&self) -> f32 {
        self.max_angle
    }

    /// `calculateEstimateCoefficients(limit, invCosOut, tanOut)` — nudges the
    /// limit away from pi/2 (where `acos'` blows up) before deriving
    /// `1/cos(limit)` and `tan(limit)`.
    fn calculate_estimate_coefficients(limit: f32) -> (f32, f32) {
        const MARGIN: f32 = 3e-2;
        let half_pi = REAL_PI / 2.0;
        let mut diff = (limit - half_pi).abs();
        diff = diff.max(MARGIN);
        diff = if limit > half_pi { diff } else { -diff };
        let limit = half_pi + diff;

        let inv_cos = 1.0 / limit.cos();
        let tan = limit.sin() * inv_cos;
        (inv_cos, tan)
    }
}

impl ConstraintAtom for ConeLimitAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeConeLimit
    }
    fn num_solver_results(&self) -> i32 {
        schema::ConeLimit::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_one::<schema::ConeLimit>();
    }
}

/// `hknpEllipticalLimitConstraintAtom` (29).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EllipticalLimitAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub is_enabled: u8,
    /// `hkBool`.
    pub elliptical_limit_enabled: u8,
    /// `hkBool`.
    pub cone_limit_enabled: u8,
    pub _pad0: u8,
    pub angle0: f32,
    pub angle1: f32,
    pub cone_angle: f32,
    pub angle_corrected0: f32,
    pub angle_corrected1: f32,
    pub cone_angle_corrected: f32,
    pub angle_corrected0_inv: f32,
    pub angle_corrected1_inv: f32,
    pub angular_limits_tau_factor: f32,
    pub angular_limits_damp_factor: f32,
}

impl Default for EllipticalLimitAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeEllipticalLimit,
            _base_pad: [0; 14],
            is_enabled: 1,
            elliptical_limit_enabled: 0,
            cone_limit_enabled: 0,
            _pad0: 0,
            angle0: 0.0,
            angle1: 0.0,
            cone_angle: 0.0,
            angle_corrected0: 0.0,
            angle_corrected1: 0.0,
            cone_angle_corrected: 0.0,
            angle_corrected0_inv: 0.0,
            angle_corrected1_inv: 0.0,
            angular_limits_tau_factor: 1.0,
            angular_limits_damp_factor: 1.0,
        }
    }
}

/// `spherePlanarProject(rad)` — Lambert azimuthal equal-area projection with
/// the SDK's numeric cutoffs.
pub(super) fn sphere_planar_project(rad: f32) -> f32 {
    if rad >= REAL_PI - 0.0001 {
        return REAL_PI * 1.2;
    }
    if rad <= 0.01 {
        return 0.01;
    }
    let x = rad.sin();
    let z = rad.cos();
    x * (2.0 / (1.0 + z)).sqrt()
}

impl EllipticalLimitAtom {
    /// `makeStableByUsingConeAngle(maxSwingAngleDiff = 2.0f)` — clip the
    /// ellipse by a cone to keep the solver stable, refreshing the corrected
    /// angles and their reciprocals.
    pub fn make_stable_by_using_cone_angle(&mut self) {
        self.make_stable_by_using_cone_angle_with(2.0);
    }

    /// `makeStableByUsingConeAngle(maxSwingAngleDiff)` with an explicit
    /// threshold.
    pub fn make_stable_by_using_cone_angle_with(&mut self, max_swing_angle_diff: f32) {
        self.cone_limit_enabled = 0;
        self.elliptical_limit_enabled = 0;

        if self.angle0 == self.angle1 {
            self.cone_angle = self.angle0;
            self.cone_angle_corrected = sphere_planar_project(self.cone_angle);
            self.cone_limit_enabled = 1;
            self.angle_corrected0 = self.cone_angle_corrected;
            self.angle_corrected1 = self.cone_angle_corrected;
            if self.cone_angle_corrected.abs() > f32::EPSILON {
                self.angle_corrected0_inv = 1.0 / self.angle_corrected0;
                self.angle_corrected1_inv = 1.0 / self.angle_corrected1;
            } else {
                self.angle_corrected0_inv = 1.0;
                self.angle_corrected1_inv = 1.0;
            }
            return;
        }

        self.elliptical_limit_enabled = 1;

        let mut angles = [self.angle0, self.angle1];
        let (min_angle, max_angle) = if self.angle0 > self.angle1 {
            (1, 0)
        } else {
            (0, 1)
        };

        if angles[max_angle] > angles[min_angle] * max_swing_angle_diff {
            self.cone_angle = angles[max_angle];
            self.cone_angle_corrected = sphere_planar_project(self.cone_angle);
            self.cone_limit_enabled = 1;

            let ratio =
                angles[max_angle] / (angles[min_angle] * max_swing_angle_diff + f32::EPSILON);
            let ratio = ratio.clamp(1.0, 1.5);
            // Now map to [0, 1].
            let ratio = (ratio - 1.0) * 2.0;
            let a = 1.1 * angles[max_angle];
            let b = a * 1.2 + if a > 0.0 { 0.2 } else { -0.2 };
            let c = a + ratio * (b - a); // interpolate
            angles[max_angle] = c;
        }

        self.angle_corrected0 = sphere_planar_project(angles[0]);
        self.angle_corrected1 = sphere_planar_project(angles[1]);
        self.angle_corrected0_inv = 1.0 / self.angle_corrected0;
        self.angle_corrected1_inv = 1.0 / self.angle_corrected1;
    }
}

impl ConstraintAtom for EllipticalLimitAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeEllipticalLimit
    }
    fn num_solver_results(&self) -> i32 {
        schema::EllipticalLimit::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_one::<schema::EllipticalLimit>();
    }
}

/// `hknpAngFrictionConstraintAtom` (17).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngFrictionAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub is_enabled: u8,
    pub first_friction_axis: u8,
    pub num_friction_axes: u8,
    pub _pad0: u8,
    pub max_friction_torque: f32,
}

impl Default for AngFrictionAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeAngFriction,
            _base_pad: [0; 14],
            is_enabled: 1,
            first_friction_axis: 0,
            num_friction_axes: 1,
            _pad0: 0,
            max_friction_torque: 0.0,
        }
    }
}

impl ConstraintAtom for AngFrictionAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeAngFriction
    }
    fn num_solver_results(&self) -> i32 {
        self.num_friction_axes as i32 * schema::AngularFriction1D::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_multiple::<schema::AngularFriction1D>(self.num_friction_axes as i32);
    }
}

/// `hknpAngMotorConstraintAtom` (18).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngMotorAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    /// `hkBool`.
    pub is_enabled: u8,
    pub motor_axis: u8,
    pub initialized_offset: i16,
    pub previous_target_angle_offset: i16,
    pub _pad0: [u8; 2],
    pub motor: PtrSlot,
    pub target_angle: f32,
    pub corresponding_ang_limit_solver_result_offset: i16,
}

impl Default for AngMotorAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeAngMotor,
            _base_pad: [0; 14],
            is_enabled: 1,
            motor_axis: 0,
            initialized_offset: -1,
            previous_target_angle_offset: -1,
            _pad0: [0; 2],
            motor: PtrSlot::default(),
            target_angle: 0.0,
            corresponding_ang_limit_solver_result_offset: -1,
        }
    }
}

impl ConstraintAtom for AngMotorAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeAngMotor
    }
    fn num_solver_results(&self) -> i32 {
        schema::AngularMotor1D::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_one::<schema::AngularMotor1D>();
    }
}

/// `hknpRagdollMotorConstraintAtom` (19).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RagdollMotorAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    /// `hkBool`.
    pub is_enabled: u8,
    pub ragdoll_motor_mode: RagdollMotorMode,
    pub initialized_offset: i16,
    pub previous_target_angles_offset: i16,
    pub _pad0: [u8; 10],
    pub target_b_rca: RotationMatrix3,
    pub motors: [PtrSlot; 3],
}

impl Default for RagdollMotorAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeRagdollMotor,
            _base_pad: [0; 14],
            is_enabled: 1,
            ragdoll_motor_mode: RagdollMotorMode::Orthogonal3d,
            initialized_offset: -1,
            previous_target_angles_offset: -1,
            _pad0: [0; 10],
            target_b_rca: RotationMatrix3 {
                col0: Vector4::ZERO,
                col1: Vector4::ZERO,
                col2: Vector4::ZERO,
            },
            motors: [PtrSlot::default(); 3],
        }
    }
}

impl RagdollMotorAtom {
    /// `enableSLERPMode(enable = true)`.
    pub fn enable_slerp_mode(&mut self, enable: bool) {
        self.ragdoll_motor_mode = if enable {
            RagdollMotorMode::Slerp3d
        } else {
            RagdollMotorMode::Orthogonal3d
        };
    }

    /// `isSLERPModeEnabled()`.
    pub fn is_slerp_mode_enabled(&self) -> bool {
        self.ragdoll_motor_mode == RagdollMotorMode::Slerp3d
    }
}

impl ConstraintAtom for RagdollMotorAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeRagdollMotor
    }
    fn num_solver_results(&self) -> i32 {
        3 * schema::AngularMotor1D::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_multiple::<schema::AngularMotor1D>(3);
    }
}

/// `hknpLinFrictionConstraintAtom` (10).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinFrictionAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub is_enabled: u8,
    pub friction_axis: u8,
    pub _pad0: [u8; 2],
    pub max_friction_force: f32,
}

impl Default for LinFrictionAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeLinFriction,
            _base_pad: [0; 14],
            is_enabled: 1,
            friction_axis: 0,
            _pad0: [0; 2],
            max_friction_force: 0.0,
        }
    }
}

impl ConstraintAtom for LinFrictionAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeLinFriction
    }
    fn num_solver_results(&self) -> i32 {
        schema::Friction1D::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_one::<schema::Friction1D>();
    }
}

/// `hknpWheelFrictionConstraintAtom` (28).
///
/// The `Axle` struct itself and the wheel-friction caller-exports-results
/// semantics are deferred to P2/P4; P0 keeps the layout and the `hkRelPtr<Axle>`
/// slot only (see the module docs).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WheelFrictionAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub is_enabled: u8,
    pub forward_axis: u8,
    pub side_axis: u8,
    pub _pad0: u8,
    pub radius: f32,
    pub axle: PtrSlot,
    pub max_friction_force: f32,
    pub torque: f32,
    pub friction_impulse: [f32; 2],
    pub slip_impulse: [f32; 2],
}

impl Default for WheelFrictionAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeWheelFriction,
            _base_pad: [0; 14],
            is_enabled: 1,
            forward_axis: 0,
            side_axis: 0,
            _pad0: 0,
            radius: 0.0,
            axle: PtrSlot::default(),
            max_friction_force: 0.0,
            torque: 0.0,
            friction_impulse: [0.0; 2],
            slip_impulse: [0.0; 2],
        }
    }
}

impl ConstraintAtom for WheelFrictionAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeWheelFriction
    }
    fn num_solver_results(&self) -> i32 {
        schema::WheelFriction::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_one::<schema::WheelFriction>();
    }
}

/// `hknpLinMotorConstraintAtom` (11).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinMotorAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    /// `hkBool`.
    pub is_enabled: u8,
    pub motor_axis: u8,
    pub initialized_offset: i16,
    pub previous_target_position_offset: i16,
    pub _pad0: [u8; 2],
    pub motor: PtrSlot,
    pub target_position: f32,
}

impl Default for LinMotorAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeLinMotor,
            _base_pad: [0; 14],
            is_enabled: 1,
            motor_axis: 0,
            initialized_offset: -1,
            previous_target_position_offset: -1,
            _pad0: [0; 2],
            motor: PtrSlot::default(),
            target_position: 0.0,
        }
    }
}

impl ConstraintAtom for LinMotorAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeLinMotor
    }
    fn num_solver_results(&self) -> i32 {
        schema::LinearMotor1D::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_one::<schema::LinearMotor1D>();
    }
}

/// `hknpPulleyConstraintAtom` (20).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PulleyAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub fixed_pivot_a_in_world: Vector4,
    pub fixed_pivot_b_in_world: Vector4,
    pub rope_length: f32,
    pub leverage_on_body_b: f32,
    pub tau_factor: f32,
    pub damping_factor: f32,
}

impl Default for PulleyAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypePulley,
            _base_pad: [0; 14],
            fixed_pivot_a_in_world: Vector4::ZERO,
            fixed_pivot_b_in_world: Vector4::ZERO,
            rope_length: 0.0,
            leverage_on_body_b: 1.0,
            tau_factor: 1.0,
            damping_factor: 1.0,
        }
    }
}

impl ConstraintAtom for PulleyAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypePulley
    }
    fn num_solver_results(&self) -> i32 {
        schema::Pulley1D::RESULTS.max(schema::StablePulley::RESULTS)
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        // The extra `hknpJacobianSchemaInfo::StablePulley` size is added by
        // `hknpConstraintData::getConstraintInfoUtil`; the atom only reports
        // `Pulley1D` (see the C++ comment in the header).
        info.add_one::<schema::Pulley1D>();
    }
}

/// `hknpRackAndPinionConstraintAtom` (21).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RackAndPinionAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub pinion_radius_or_screw_pitch: f32,
    pub tau_factor: f32,
    pub damping_factor: f32,
    /// `hkBool`.
    pub is_screw: u8,
    pub mem_offset_to_initial_angle_offset: i8,
    pub mem_offset_to_prev_angle: i8,
    pub mem_offset_to_revolution_counter: i8,
}

impl Default for RackAndPinionAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeRackAndPinion,
            _base_pad: [0; 14],
            pinion_radius_or_screw_pitch: 0.0,
            tau_factor: 1.0,
            damping_factor: 1.0,
            is_screw: 0,
            mem_offset_to_initial_angle_offset: 0,
            mem_offset_to_prev_angle: 0,
            mem_offset_to_revolution_counter: 0,
        }
    }
}

impl ConstraintAtom for RackAndPinionAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeRackAndPinion
    }
    fn num_solver_results(&self) -> i32 {
        schema::BilateralUserTau1D::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_one::<schema::BilateralUserTau1D>();
    }
}

/// `hknpCogWheelConstraintAtom` (22).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CogWheelAtom {
    pub atom_type: AtomType,
    pub _base_pad: [u8; 14],
    pub cog_wheel_radius_a: f32,
    pub cog_wheel_radius_b: f32,
    pub tau_factor: f32,
    pub damping_factor: f32,
    /// `hkBool` (unused in the SDK).
    pub is_screw: u8,
    pub mem_offset_to_initial_angle_offset: i8,
    pub mem_offset_to_prev_angle: i8,
    pub mem_offset_to_revolution_counter: i8,
}

impl Default for CogWheelAtom {
    fn default() -> Self {
        Self {
            atom_type: AtomType::TypeCogWheel,
            _base_pad: [0; 14],
            cog_wheel_radius_a: 0.0,
            cog_wheel_radius_b: 0.0,
            tau_factor: 1.0,
            damping_factor: 1.0,
            is_screw: 0,
            mem_offset_to_initial_angle_offset: 0,
            mem_offset_to_prev_angle: 0,
            mem_offset_to_revolution_counter: 0,
        }
    }
}

impl ConstraintAtom for CogWheelAtom {
    fn atom_type(&self) -> AtomType {
        AtomType::TypeCogWheel
    }
    fn num_solver_results(&self) -> i32 {
        schema::BilateralUserTau1D::RESULTS
    }
    fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        info.add_one::<schema::BilateralUserTau1D>();
    }
}

// ---------------------------------------------------------------------------
// Unified atom stream
// ---------------------------------------------------------------------------

/// A heterogeneous, ordered view of one constraint's atoms.
///
/// The C++ packs the atoms contiguously inside each `hknpConstraintData` and
/// walks them by discriminator + `next()`; Rust keeps each atom at its own
/// concrete type and enumerates the stream as this enum. The data layer
/// (`crate::phys_solver::constraint_atom::data::get_constraint_info_util`)
/// walks it to reproduce `hknpConstraintData::getConstraintInfoUtil`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Atom {
    Bridge(super::bridge::BridgeAtom),
    SetLocalTransforms(SetLocalTransformsAtom),
    SetLocalTranslations(SetLocalTranslationsAtom),
    SetLocalRotations(SetLocalRotationsAtom),
    BallSocket(BallSocketAtom),
    StiffSpring(StiffSpringAtom),
    Lin(LinAtom),
    LinLimit(LinLimitAtom),
    LinFriction(LinFrictionAtom),
    LinMotor(LinMotorAtom),
    TwoDAngular(TwoDAngularAtom),
    Ang(AngAtom),
    AngLimit(AngLimitAtom),
    TwistLimit(TwistLimitAtom),
    ConeLimit(ConeLimitAtom),
    AngFriction(AngFrictionAtom),
    AngMotor(AngMotorAtom),
    RagdollMotor(RagdollMotorAtom),
    Pulley(PulleyAtom),
    RackAndPinion(RackAndPinionAtom),
    CogWheel(CogWheelAtom),
    SetupStabilization(SetupStabilizationAtom),
    ThreeDAngular(ThreeDAngularAtom),
    DeformableLin(DeformableLinAtom),
    DeformableAng(DeformableAngAtom),
    WheelFriction(WheelFrictionAtom),
    EllipticalLimit(EllipticalLimitAtom),
}

/// Dispatches an interior method call to whichever concrete atom a variant
/// holds. Used to expose the `ConstraintAtom` methods uniformly on [`Atom`]
/// without an extra layer of trait objects.
macro_rules! atom_dispatch {
    ($this:expr, $method:ident $(, $arg:expr)*) => {
        match $this {
            Atom::Bridge(a) => a.$method($($arg)*),
            Atom::SetLocalTransforms(a) => a.$method($($arg)*),
            Atom::SetLocalTranslations(a) => a.$method($($arg)*),
            Atom::SetLocalRotations(a) => a.$method($($arg)*),
            Atom::BallSocket(a) => a.$method($($arg)*),
            Atom::StiffSpring(a) => a.$method($($arg)*),
            Atom::Lin(a) => a.$method($($arg)*),
            Atom::LinLimit(a) => a.$method($($arg)*),
            Atom::LinFriction(a) => a.$method($($arg)*),
            Atom::LinMotor(a) => a.$method($($arg)*),
            Atom::TwoDAngular(a) => a.$method($($arg)*),
            Atom::Ang(a) => a.$method($($arg)*),
            Atom::AngLimit(a) => a.$method($($arg)*),
            Atom::TwistLimit(a) => a.$method($($arg)*),
            Atom::ConeLimit(a) => a.$method($($arg)*),
            Atom::AngFriction(a) => a.$method($($arg)*),
            Atom::AngMotor(a) => a.$method($($arg)*),
            Atom::RagdollMotor(a) => a.$method($($arg)*),
            Atom::Pulley(a) => a.$method($($arg)*),
            Atom::RackAndPinion(a) => a.$method($($arg)*),
            Atom::CogWheel(a) => a.$method($($arg)*),
            Atom::SetupStabilization(a) => a.$method($($arg)*),
            Atom::ThreeDAngular(a) => a.$method($($arg)*),
            Atom::DeformableLin(a) => a.$method($($arg)*),
            Atom::DeformableAng(a) => a.$method($($arg)*),
            Atom::WheelFriction(a) => a.$method($($arg)*),
            Atom::EllipticalLimit(a) => a.$method($($arg)*),
        }
    };
}

impl Atom {
    /// `getType()` — the 2-byte discriminator of the held atom.
    pub fn atom_type(&self) -> AtomType {
        atom_dispatch!(self, atom_type)
    }

    /// `numSolverResults()` — solver-result slots the held atom requires.
    pub fn num_solver_results(&self) -> i32 {
        atom_dispatch!(self, num_solver_results)
    }

    /// `addToConstraintInfo()` — reports the held atom's schema/result/temp memory.
    pub fn add_to_constraint_info(&self, info: &mut ConstraintInfo) {
        atom_dispatch!(self, add_to_constraint_info, info)
    }

    /// `next()` — the held atom's byte stride in a packed stream. Every atom is
    /// 16-aligned and its rounded size equals its `sizeof` (see the layout tests),
    /// so this is the size of one slot in the logical `Atoms` array.
    pub fn next_offset(&self) -> usize {
        match self {
            Atom::Bridge(_) => super::bridge::BridgeAtom::next_offset(),
            Atom::SetLocalTransforms(_) => SetLocalTransformsAtom::next_offset(),
            Atom::SetLocalTranslations(_) => SetLocalTranslationsAtom::next_offset(),
            Atom::SetLocalRotations(_) => SetLocalRotationsAtom::next_offset(),
            Atom::BallSocket(_) => BallSocketAtom::next_offset(),
            Atom::StiffSpring(_) => StiffSpringAtom::next_offset(),
            Atom::Lin(_) => LinAtom::next_offset(),
            Atom::LinLimit(_) => LinLimitAtom::next_offset(),
            Atom::LinFriction(_) => LinFrictionAtom::next_offset(),
            Atom::LinMotor(_) => LinMotorAtom::next_offset(),
            Atom::TwoDAngular(_) => TwoDAngularAtom::next_offset(),
            Atom::Ang(_) => AngAtom::next_offset(),
            Atom::AngLimit(_) => AngLimitAtom::next_offset(),
            Atom::TwistLimit(_) => TwistLimitAtom::next_offset(),
            Atom::ConeLimit(_) => ConeLimitAtom::next_offset(),
            Atom::AngFriction(_) => AngFrictionAtom::next_offset(),
            Atom::AngMotor(_) => AngMotorAtom::next_offset(),
            Atom::RagdollMotor(_) => RagdollMotorAtom::next_offset(),
            Atom::Pulley(_) => PulleyAtom::next_offset(),
            Atom::RackAndPinion(_) => RackAndPinionAtom::next_offset(),
            Atom::CogWheel(_) => CogWheelAtom::next_offset(),
            Atom::SetupStabilization(_) => SetupStabilizationAtom::next_offset(),
            Atom::ThreeDAngular(_) => ThreeDAngularAtom::next_offset(),
            Atom::DeformableLin(_) => DeformableLinAtom::next_offset(),
            Atom::DeformableAng(_) => DeformableAngAtom::next_offset(),
            Atom::WheelFriction(_) => WheelFrictionAtom::next_offset(),
            Atom::EllipticalLimit(_) => EllipticalLimitAtom::next_offset(),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn next_multiple_of_16_rounds_up() {
        assert_eq!(next_multiple_of_16(0), 0);
        assert_eq!(next_multiple_of_16(1), 16);
        assert_eq!(next_multiple_of_16(16), 16);
        assert_eq!(next_multiple_of_16(17), 32);
    }

    #[test]
    fn converted_tau_damping_scales_factors() {
        let s = AtomStiffness::default();
        assert_eq!(
            s.converted_tau_damping_values(0.8, 0.9, 4.0, 1.0 / 60.0),
            (0.8, 0.9)
        );
    }

    #[test]
    fn converted_tau_damping_clamps_spring_damper() {
        let s = AtomStiffness {
            kind: StiffnessKind::SpringDamper,
            strength: 1.0e6,
            damping: 1.0e6,
            ..AtomStiffness::default()
        };
        // invEffMass = 1/4, dt = 1/60 => both far above 1, so both clamp.
        assert_eq!(
            s.converted_tau_damping_values(0.8, 0.9, 4.0, 1.0 / 60.0),
            (1.0, 1.0)
        );

        // A zero effective mass gives a zero inverse (HK_DIV_SET_ZERO).
        assert_eq!(
            s.converted_tau_damping_values(0.8, 0.9, 0.0, 1.0 / 60.0),
            (0.0, 0.0)
        );
    }

    #[test]
    fn rotation_is_orthonormal_matches_sdk() {
        // The SDK default epsilon is 1e-5.
        assert!(RotationMatrix3::IDENTITY.is_orthonormal(1e-5));

        // Zeroed columns: |0 − 1|/2 = 0.5 ≥ epsilon.
        let zeroed = RotationMatrix3 {
            col0: Vector4::ZERO,
            col1: Vector4::ZERO,
            col2: Vector4::ZERO,
        };
        assert!(!zeroed.is_orthonormal(1e-5));

        // Scaled column: |4 − 1|/2 = 1.5.
        let mut scaled = RotationMatrix3::IDENTITY;
        scaled.col0.x = 2.0;
        assert!(!scaled.is_orthonormal(1e-5));

        // Non-orthogonal columns: col1 tilted into col0's direction.
        let mut skewed = RotationMatrix3::IDENTITY;
        skewed.col1.x = 0.5;
        assert!(!skewed.is_orthonormal(1e-5));

        // The w lanes do not participate.
        let mut w_perturbed = RotationMatrix3::IDENTITY;
        w_perturbed.col0.w = 5.0;
        assert!(w_perturbed.is_orthonormal(1e-5));
    }

    #[test]
    fn real_constants_are_bit_exact() {
        // Bit patterns must match the SDK float literals exactly. `REAL_MAX`
        // is 17 ULP below `f32::MAX` (`0x7F7FFFFF`).
        assert_eq!(REAL_MAX.to_bits(), 0x7F7F_FFEE);
        assert_eq!(REAL_HIGH.to_bits(), 0x5F7F_FFF0);
        assert_eq!(REAL_PI.to_bits(), 0x4049_0FDB);
    }

    #[test]
    fn ball_socket_velocity_stabilization_is_one() {
        // `0x30` is the `hkUFloat8` encoding of `1.0f` (the SDK ctor default);
        // `0` would decode to `0.0f` and silently disable stabilization.
        assert_eq!(
            BallSocketAtom::default().velocity_stabilization_factor,
            0x30
        );
    }

    #[test]
    fn atom_type_discriminants_match_sdk() {
        assert_eq!(AtomType::TypeInvalid as u16, 0);
        assert_eq!(AtomType::TypeBridge as u16, 1);
        assert_eq!(AtomType::TypeLin as u16, 7);
        assert_eq!(AtomType::TypeLinSoftDeleted as u16, 8);
        assert_eq!(AtomType::TypeOverwritePivot as u16, 27);
        assert_eq!(AtomType::TypeWheelFriction as u16, 28);
        assert_eq!(AtomType::TypeEllipticalLimit as u16, 29);
        assert_eq!(AtomType::TypeMax as u16, 30);
    }

    fn assert_layout<T>() -> (usize, usize) {
        (size_of::<T>(), align_of::<T>())
    }

    #[test]
    fn atom_layouts_match_sdk() {
        // (size, align) in bytes; align is `HK_REAL_ALIGNMENT` = 16 for every atom.
        assert_eq!(assert_layout::<SetupStabilizationAtom>(), (32, 16));
        assert_eq!(assert_layout::<ThreeDAngularAtom>(), (32, 16));
        assert_eq!(assert_layout::<DeformableLinAtom>(), (96, 16));
        assert_eq!(assert_layout::<DeformableAngAtom>(), (96, 16));
        assert_eq!(assert_layout::<BallSocketAtom>(), (32, 16));
        assert_eq!(assert_layout::<StiffSpringAtom>(), (48, 16));
        assert_eq!(assert_layout::<SetLocalTransformsAtom>(), (144, 16));
        assert_eq!(assert_layout::<SetLocalTranslationsAtom>(), (48, 16));
        assert_eq!(assert_layout::<SetLocalRotationsAtom>(), (112, 16));
        assert_eq!(assert_layout::<LinAtom>(), (32, 16));
        assert_eq!(assert_layout::<LinLimitAtom>(), (48, 16));
        assert_eq!(assert_layout::<TwoDAngularAtom>(), (32, 16));
        assert_eq!(assert_layout::<AngAtom>(), (32, 16));
        assert_eq!(assert_layout::<AngLimitAtom>(), (48, 16));
        assert_eq!(assert_layout::<TwistLimitAtom>(), (48, 16));
        assert_eq!(assert_layout::<ConeLimitAtom>(), (64, 16));
        assert_eq!(assert_layout::<EllipticalLimitAtom>(), (64, 16));
        assert_eq!(assert_layout::<AngFrictionAtom>(), (32, 16));
        assert_eq!(assert_layout::<AngMotorAtom>(), (48, 16));
        assert_eq!(assert_layout::<RagdollMotorAtom>(), (112, 16));
        assert_eq!(assert_layout::<LinFrictionAtom>(), (32, 16));
        assert_eq!(assert_layout::<WheelFrictionAtom>(), (64, 16));
        assert_eq!(assert_layout::<LinMotorAtom>(), (48, 16));
        assert_eq!(assert_layout::<PulleyAtom>(), (64, 16));
        assert_eq!(assert_layout::<RackAndPinionAtom>(), (32, 16));
        assert_eq!(assert_layout::<CogWheelAtom>(), (48, 16));
    }

    #[test]
    fn every_atom_next_offset_equals_size() {
        // `next()` is `HK_NEXT_MULTIPLE_OF(16, sizeof)`; because every atom is
        // 16-aligned its rounded size already is its sizeof (>0).
        assert_eq!(
            SetupStabilizationAtom::next_offset(),
            size_of::<SetupStabilizationAtom>()
        );
        assert_eq!(<DeformableLinAtom as ConstraintAtom>::next_offset(), 96);
        assert_eq!(
            <SetLocalTransformsAtom as ConstraintAtom>::next_offset(),
            144
        );
    }

    #[test]
    fn num_solver_results_match_sdk() {
        assert_eq!(SetupStabilizationAtom::default().num_solver_results(), 0);
        assert_eq!(BallSocketAtom::default().num_solver_results(), 3);
        assert_eq!(StiffSpringAtom::default().num_solver_results(), 1);
        assert_eq!(LinAtom::default().num_solver_results(), 1);
        assert_eq!(TwoDAngularAtom::default().num_solver_results(), 2);
        assert_eq!(RagdollMotorAtom::default().num_solver_results(), 6);
        assert_eq!(WheelFrictionAtom::default().num_solver_results(), 0);

        let ang = AngAtom {
            num_constrained_axes: 3,
            ..Default::default()
        };
        assert_eq!(ang.num_solver_results(), 3);

        let friction = AngFrictionAtom {
            num_friction_axes: 3,
            ..Default::default()
        };
        assert_eq!(friction.num_solver_results(), 6);
    }

    #[test]
    fn add_to_constraint_info_matches_sdk() {
        let mut info = ConstraintInfo::default();
        BallSocketAtom::default().add_to_constraint_info(&mut info);
        // schema size = max(3*48, 128) = 144; results = 3; temps = 3.
        assert_eq!(info.size_of_schemas, 144);
        assert_eq!(info.num_solver_results, 3);
        assert_eq!(info.num_solver_elem_temps, 3);

        let mut info = ConstraintInfo::default();
        let friction = AngFrictionAtom {
            num_friction_axes: 2,
            ..Default::default()
        };
        friction.add_to_constraint_info(&mut info);
        assert_eq!(info.size_of_schemas, 2 * 48);
        assert_eq!(info.num_solver_results, 4);
        assert_eq!(info.num_solver_elem_temps, 4);
    }

    fn test_approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn stiff_spring_projection_axis_matches_sdk() {
        let mut atom = StiffSpringAtom::default();
        assert_eq!(atom.projection_axes, 0);
        assert_eq!(atom.get_projection_axis(), -1);

        atom.set_projection_axis(ProjectionAxis::AxisX, true);
        assert_eq!(atom.projection_axes, 1 << 0);
        assert_eq!(atom.get_projection_axis(), 0);

        atom.set_projection_axis(ProjectionAxis::AxisY, true);
        assert_eq!(atom.projection_axes, (1 << 0) | (1 << 1));
        // Two projected axes return the single non-projected axis.
        assert_eq!(atom.get_projection_axis(), 2);

        atom.set_projection_axis(ProjectionAxis::AxisZ, true);
        assert_eq!(atom.projection_axes, 0b111);
        // All three projected axes are not applicable.
        assert_eq!(atom.get_projection_axis(), -1);

        atom.set_projection_axis(ProjectionAxis::AxisX, false);
        assert_eq!(atom.projection_axes, (1 << 1) | (1 << 2));
        assert_eq!(atom.get_projection_axis(), 0);

        atom.set_projection_axis(ProjectionAxis::AxisY, false);
        assert_eq!(atom.projection_axes, 1 << 2);
        assert_eq!(atom.get_projection_axis(), 2);

        atom.set_projection_axis(ProjectionAxis::AxisZ, false);
        assert_eq!(atom.projection_axes, 0);
        assert_eq!(atom.get_projection_axis(), -1);
    }

    #[test]
    fn elliptical_make_stable_equal_angles_uses_cone() {
        let mut atom = EllipticalLimitAtom {
            angle0: 0.5,
            angle1: 0.5,
            cone_angle: 9.0,
            ..EllipticalLimitAtom::default()
        };
        atom.make_stable_by_using_cone_angle();
        assert_eq!(atom.cone_limit_enabled, 1);
        assert_eq!(atom.elliptical_limit_enabled, 0);
        assert_eq!(atom.cone_angle, 0.5);
        // Hand-computed Lambert projection of 0.5 rad, independent of the code.
        let corrected = 0.4948079_f32;
        assert!(test_approx(atom.cone_angle_corrected, corrected));
        assert!(test_approx(atom.angle_corrected0, corrected));
        assert!(test_approx(atom.angle_corrected1, corrected));
        assert!(test_approx(atom.angle_corrected0_inv, 1.0 / corrected));
        assert!(test_approx(atom.angle_corrected1_inv, 1.0 / corrected));

        // angle == 0: spherePlanarProject clamps to 0.01; reciprocals defined.
        let mut atom = EllipticalLimitAtom {
            angle0: 0.0,
            angle1: 0.0,
            ..EllipticalLimitAtom::default()
        };
        atom.make_stable_by_using_cone_angle();
        assert_eq!(atom.cone_limit_enabled, 1);
        assert_eq!(atom.cone_angle, 0.0);
        assert_eq!(atom.cone_angle_corrected, 0.01);
        assert_eq!(atom.angle_corrected0, 0.01);
        assert_eq!(atom.angle_corrected1, 0.01);
        assert!(test_approx(atom.angle_corrected0_inv, 100.0));
        assert!(test_approx(atom.angle_corrected1_inv, 100.0));

        // angle >= PI - 0.0001: projected value is PI * 1.2.
        let mut atom = EllipticalLimitAtom {
            angle0: REAL_PI,
            angle1: REAL_PI,
            ..EllipticalLimitAtom::default()
        };
        atom.make_stable_by_using_cone_angle();
        assert_eq!(atom.cone_limit_enabled, 1);
        assert_eq!(atom.cone_angle, REAL_PI);
        assert!(test_approx(atom.cone_angle_corrected, REAL_PI * 1.2));
        assert!(test_approx(
            atom.angle_corrected0_inv,
            1.0 / (REAL_PI * 1.2)
        ));
    }

    #[test]
    fn elliptical_make_stable_unequal_angles_clamps_cone_ratio() {
        // Ratio below the stability threshold: ellipse only, cone fields untouched.
        let mut atom = EllipticalLimitAtom {
            angle0: 0.4,
            angle1: 0.5,
            cone_angle: 7.0,
            cone_angle_corrected: 8.0,
            ..EllipticalLimitAtom::default()
        };
        atom.make_stable_by_using_cone_angle();
        assert_eq!(atom.cone_limit_enabled, 0);
        assert_eq!(atom.elliptical_limit_enabled, 1);
        assert_eq!(atom.cone_angle, 7.0);
        assert_eq!(atom.cone_angle_corrected, 8.0);
        let c0 = sphere_planar_project(0.4);
        let c1 = sphere_planar_project(0.5);
        assert!(test_approx(atom.angle_corrected0, c0));
        assert!(test_approx(atom.angle_corrected1, c1));
        assert!(test_approx(atom.angle_corrected0_inv, 1.0 / c0));
        assert!(test_approx(atom.angle_corrected1_inv, 1.0 / c1));

        // Ratio above 1: cone clipped and the larger angle interpolated.
        let mut atom = EllipticalLimitAtom {
            angle0: 2.0,
            angle1: 0.2,
            ..EllipticalLimitAtom::default()
        };
        atom.make_stable_by_using_cone_angle();
        assert_eq!(atom.cone_limit_enabled, 1);
        assert_eq!(atom.elliptical_limit_enabled, 1);
        assert_eq!(atom.cone_angle, 2.0);
        assert!(test_approx(
            atom.cone_angle_corrected,
            sphere_planar_project(2.0)
        ));
        // ratio = 2 / (0.2*2 + eps) > 1.5 -> clamped to 1.5 -> mapped ratio 1.0.
        // Hand-computed: a=2.2, b=2.84, c=b, project(2.84)=1.9773035.
        let corrected0 = 1.9773035_f32;
        let corrected1 = sphere_planar_project(0.2);
        assert!(test_approx(atom.angle_corrected0, corrected0));
        assert!(test_approx(atom.angle_corrected1, corrected1));
        assert!(test_approx(atom.angle_corrected0_inv, 1.0 / corrected0));
        assert!(test_approx(atom.angle_corrected1_inv, 1.0 / corrected1));

        // Intermediate ratio: 1.0 / (0.4*2) = 1.25 -> mapped 0.5 -> c = 1.31.
        // Hand-computed: project(1.31) = 1.2183185, project(0.4) = 0.3973387.
        let mut atom = EllipticalLimitAtom {
            angle0: 1.0,
            angle1: 0.4,
            ..EllipticalLimitAtom::default()
        };
        atom.make_stable_by_using_cone_angle();
        assert_eq!(atom.cone_limit_enabled, 1);
        assert_eq!(atom.elliptical_limit_enabled, 1);
        assert_eq!(atom.cone_angle, 1.0);
        assert!(test_approx(atom.angle_corrected0, 1.2183185));
        assert!(test_approx(atom.angle_corrected1, 0.3973387));

        // Custom threshold is honored (10.0 makes 2.0 vs 0.2 not exceed 0.5).
        let mut atom = EllipticalLimitAtom {
            angle0: 2.0,
            angle1: 0.2,
            cone_angle: 3.0,
            ..EllipticalLimitAtom::default()
        };
        atom.make_stable_by_using_cone_angle_with(10.0);
        assert_eq!(atom.cone_limit_enabled, 0);
        assert_eq!(atom.elliptical_limit_enabled, 1);
        assert_eq!(atom.cone_angle, 3.0);
    }
}
