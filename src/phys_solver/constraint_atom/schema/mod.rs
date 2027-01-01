//! The Jacobian-schema stream framework (P1b).
//!
//! Ports `original/.../Solver/ConstraintAtom/Schemas/`:
//! * [`SchemaType`] and the two per-type lookup tables from `hknpJacobianSchema.{h,cpp}`;
//! * the type-in-first-byte encoding (`get_type` / `set_type` / `set_type_accurate`);
//! * the Jacobian element structs, the header/goto control schemas, all 26
//!   constraint schemas and the 6 compatible/placeholder stubs.
//!
//! # Layout contract (plan §4.4)
//!
//! Every schema is `#[repr(C, align(16))]`, reproduces the C++ field order,
//! width and alignment (16-byte `HK_REAL_ALIGNMENT`), and stores its type in
//! the least-significant byte of the first `hkReal` (little-endian offset 0).
//! The `SCHEMA_SIZE` / `SCHEMA_NUM_SOLVER_ELEM_TEMPS` tables above are the
//! literal arrays from `hknpJacobianSchema.cpp`; a test cross-checks every
//! entry against the actual `size_of::<T>()` of the struct that `SchemaType`
//! resolves to. As everywhere in this module, the contract is structural
//! fidelity, *not* byte-level blitting (the pointer-typed members are
//! [`PtrSlot`](super::atom::PtrSlot) placeholders bound to real handles from
//! P2/P4 onward).
//!
//! The atom → schema *build* math: the shared `hknpJacobianBuilder` helpers and
//! the element diag/non-diag products landed in P3a, together with the
//! [`SchemaStream`] buffer they write into. The per-family `init…` matrix work
//! (which pivots/directions each family picks) lands from P3b onward; this
//! module still ships the layout, the tables and the type encoding.

use core::mem;

/// `hknpJacobianSchema::SchemaType` — the discriminant stored in every
/// schema's first byte. Serialized into streams, so values must never move;
/// new types are appended before [`SchemaType::Max`].
///
/// `Max = 33` (types 0..=32), exactly `SCHEMA_TYPE_MAX` in the SDK.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchemaType {
    End = 0,
    Header = 1,
    /// Control schema: unconditional branch to an offset within the stream.
    Goto = 2,
    /// Control schema: shift the exported solver-results pointer backward.
    ShiftSolverResultsPointer = 3,
    Bilateral1D = 4,
    BilateralWithImpulseLimit = 5,
    BilateralUserTau1D = 6,
    LinearLimits1D = 7,
    Friction1D = 8,
    LinearMotor1D = 9,
    Pulley1D = 10,
    Angular1D = 11,
    AngularUserTau1D = 12,
    AngularLimits1D = 13,
    AngularFriction1D = 14,
    AngularMotor1D = 15,
    AngularMotor3D = 16,
    StableBallSocket = 17,
    StableStiffSpring = 18,
    /// Contact friction (2 directions) — compatible placeholder.
    Friction2D = 19,
    /// Contact friction (3 directions) — compatible placeholder.
    Friction3D = 20,
    /// Modifier schema — compatible placeholder.
    SetMass = 21,
    /// Modifier schema — compatible placeholder.
    SetCenterOfMass = 22,
    Angular3D = 23,
    DeformableLin3D = 24,
    DeformableAng3D = 25,
    EllipticalLimit = 26,
    TimerVolumeBegin = 27,
    TimerVolumeEnd = 28,
    WheelFriction = 29,
    ConeLimit = 30,
    SingleConstraintDirectSolver = 31,
    StablePulley = 32,
    Max = 33,
}

impl SchemaType {
    /// Reinterprets a raw type byte (little-endian schema-type offset) as an
    /// enum, returning `None` for an out-of-range byte (`>= Max`). Only
    /// `0..=32` are valid; callers must fail explicitly on `None`.
    pub fn from_stored(byte: u8) -> Option<Self> {
        if byte < SchemaType::Max as u8 {
            // SAFETY: SchemaType is `#[repr(u8)]` with discriminants 0..=33, so
            // every byte in `0..SchemaType::Max` is a valid discriminant.
            Some(unsafe { mem::transmute::<u8, SchemaType>(byte) })
        } else {
            None
        }
    }
}

/// Little-endian byte offset of the type inside the schema's first word
/// (`HK_SCHEMA_TYPE_OFFSET`).
pub const SCHEMA_TYPE_OFFSET: usize = 0;

/// Byte size of each schema type, indexed by `SchemaType as usize`
/// (`hknpJacobianSchema::s_schemaSize`).
pub const SCHEMA_SIZE: [u16; SchemaType::Max as usize] = [
    16,  // End (HK_REAL_ALIGNMENT)
    32,  // Header
    16,  // Goto
    16,  // ShiftSolverResultsPointer
    48,  // Bilateral1D
    48,  // BilateralWithImpulseLimit (shares Bilateral1D layout)
    64,  // BilateralUserTau1D
    64,  // LinearLimits1D
    64,  // Friction1D
    80,  // LinearMotor1D
    64,  // Pulley1D
    32,  // Angular1D
    48,  // AngularUserTau1D
    48,  // AngularLimits1D
    48,  // AngularFriction1D
    64,  // AngularMotor1D
    128, // AngularMotor3D
    128, // StableBallSocket
    128, // StableStiffSpring
    112, // Friction2D
    160, // Friction3D
    32,  // SetMass
    96,  // SetCenterOfMass
    96,  // Angular3D
    176, // DeformableLin3D
    192, // DeformableAng3D
    112, // EllipticalLimit
    32,  // TimerVolumeBegin
    16,  // TimerVolumeEnd
    112, // WheelFriction
    80,  // ConeLimit
    320, // SingleConstraintDirectSolver
    128, // StablePulley
];

/// `0xff` marks the control schemas that never carry solver-element temps
/// (`hknpJacobianSchema::s_schemaNumSolverElemTemps`).
const NOT_A_SCHEMA: u8 = 0xff;

/// Number of solver-element temps per schema type
/// (`hknpJacobianSchema::s_schemaNumSolverElemTemps`).
pub const SCHEMA_NUM_SOLVER_ELEM_TEMPS: [u8; SchemaType::Max as usize] = [
    NOT_A_SCHEMA, // End
    NOT_A_SCHEMA, // Header
    NOT_A_SCHEMA, // Goto
    NOT_A_SCHEMA, // ShiftSolverResultsPointer
    1,            // Bilateral1D
    1,            // BilateralWithImpulseLimit
    1,            // BilateralUserTau1D
    1,            // LinearLimits1D
    2,            // Friction1D
    2,            // LinearMotor1D
    1,            // Pulley1D
    1,            // Angular1D
    1,            // AngularUserTau1D
    1,            // AngularLimits1D
    2,            // AngularFriction1D
    2,            // AngularMotor1D
    6,            // AngularMotor3D
    3,            // StableBallSocket
    1,            // StableStiffSpring
    3,            // Friction2D
    4,            // Friction3D
    0,            // SetMass
    0,            // SetCenterOfMass
    3,            // Angular3D
    3,            // DeformableLin3D
    3,            // DeformableAng3D
    2,            // EllipticalLimit
    0,            // TimerVolumeBegin
    0,            // TimerVolumeEnd
    2,            // WheelFriction
    1,            // ConeLimit
    6,            // SingleConstraintDirectSolver
    1,            // StablePulley
];

/// Byte size of a schema type (`hknpJacobianSchema::getSize`). The SDK asserts
/// the size is non-zero, non-`0xff` and 16-aligned.
pub fn schema_size(ty: SchemaType) -> usize {
    let size = SCHEMA_SIZE[ty as usize] as usize;
    debug_assert!(size != 0 && size != 0xff);
    debug_assert!(size & 15 == 0);
    size
}

/// Number of solver-element temps a schema type consumes
/// (`hknpJacobianSchema::getNumSolverElemTemps`); `None` for control schemas.
pub fn schema_num_solver_elem_temps(ty: SchemaType) -> Option<u8> {
    let n = SCHEMA_NUM_SOLVER_ELEM_TEMPS[ty as usize];
    if n == NOT_A_SCHEMA { None } else { Some(n) }
}

/// Common behaviour of every schema struct: the type-in-first-byte encoding.
///
/// `set_type` reproduces `HK_SET_SCHEMA_TYPE` — it adds `f32::EPSILON` to the
/// first `hkReal` (all schemas begin with a `f32`/`u32`-sized word) before
/// writing the type into its least-significant byte, avoiding a denormal. The
/// types whose SDK init uses `HK_SET_SCHEMA_TYPE_ACCURATE` (dedicated padding,
/// no float) use [`JacobianSchema::set_type_accurate`] instead.
pub trait JacobianSchema: Sized {
    /// The schema type this struct encodes.
    const TYPE: SchemaType;

    /// `hknpJacobianSchema::getType` — reads the first byte.
    fn get_type(&self) -> SchemaType {
        let byte = unsafe { *(self as *const Self as *const u8).add(SCHEMA_TYPE_OFFSET) };
        SchemaType::from_stored(byte).unwrap_or_else(|| panic!("invalid schema type byte {byte}"))
    }

    /// `hknpJacobianSchema::setType` — epsilon trick + type byte (loses the low
    /// byte of the first `hkReal`, exactly as the SDK).
    fn set_type(&mut self, t: SchemaType) {
        unsafe {
            // `*reinterpret_cast<hkReal*>(this) += HK_REAL_EPSILON;`
            let first = &mut *(self as *mut Self as *mut f32);
            *first += f32::EPSILON;
            // `*reinterpret_cast<JointSchemaType*>(this + offset) = type;`
            *(self as *mut Self as *mut u8).add(SCHEMA_TYPE_OFFSET) = t as u8;
        }
    }

    /// `hknpJacobianSchema::setTypeAccurate` — writes the type byte only.
    fn set_type_accurate(&mut self, t: SchemaType) {
        unsafe {
            *(self as *mut Self as *mut u8).add(SCHEMA_TYPE_OFFSET) = t as u8;
        }
    }

    /// `hknpJacobianSchema::getSize` — the schema's C++ `sizeof`.
    fn schema_size() -> usize {
        mem::size_of::<Self>()
    }
}

/// `hkFloat3` layout: three `f32`, no SIMD alignment (used by the timer
/// begin schema's AABB corners).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Float3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

// Submodules (private; re-exported through `crate::phys_solver::constraint_atom`).
pub(crate) mod angular;
pub(crate) mod bilateral;
pub(crate) mod builder;
pub(crate) mod element;
pub(crate) mod header;
pub(crate) mod linear;
pub(crate) mod motor_solver_info;
pub(crate) mod stable;
pub(crate) mod stream;
pub(crate) mod stubs;

pub use angular::{
    Angular1DSchema, AngularFriction1DSchema, AngularLimits1DSchema, AngularMotor1DSchema,
    AngularMotor3DSchema, AngularUserTau1DSchema,
};
pub use bilateral::{Bilateral1DSchema, BilateralUserTau1DSchema};
pub use builder::{
    build_angular_jacobian, build_linear_and_rhs, build_linear_and_rhs_for_screw,
    build_linear_jacobian, build_linear_jacobian_two_pivots, get_inv_jac01, rotate_quat,
};
pub use element::{
    Double2BilJacobian, OneLinTwoAngJacobian, Triple2Bil1AngJacobian, TwoAngJacobian,
    TwoLinTwoAngJacobian,
};
pub use header::{
    GotoSchema, HEADER_BLOCK_SIZE, HEADER_GROUP_BEGINNING, HEADER_GROUP_END,
    HEADER_GROUP_SOLVED_DIRECTLY, HEADER_IS_LINK_FLIPPED, HEADER_NONE, HeaderSchema,
    JacobianHeaderSchema,
};
pub use linear::{Friction1DSchema, LinearLimits1DSchema, LinearMotor1DSchema, Pulley1DSchema};
pub use motor_solver_info::{OneDMotorSolverInfo, ThreeDAngularMotorSolverInfo};
pub use stable::{
    DeformableAng3DSchema, DeformableLin3DSchema, EllipticalLimitSchema, StableAngular3DSchema,
    StableBallSocketSchema, StablePulleySchema, StableStiffSpringSchema,
};
pub use stream::SchemaStream;
pub(crate) use stubs::bf16_to_f32;
pub use stubs::{
    ConeLimitSchema, Friction2DSchema, Friction3DSchema, LambdaType, SetCenterOfMassSchema,
    SetMassSchema, ShiftSolverResultsPointerSchema, SingleConstraintDirectSolverSchema,
    TimerVolumeBeginSchema, TimerVolumeEndSchema, WheelFrictionSchema,
};

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn schema_type_discriminants_match_sdk() {
        use SchemaType as T;
        assert_eq!(T::End as u8, 0);
        assert_eq!(T::Header as u8, 1);
        assert_eq!(T::Goto as u8, 2);
        assert_eq!(T::ShiftSolverResultsPointer as u8, 3);
        assert_eq!(T::Bilateral1D as u8, 4);
        assert_eq!(T::BilateralWithImpulseLimit as u8, 5);
        assert_eq!(T::BilateralUserTau1D as u8, 6);
        assert_eq!(T::Angular1D as u8, 11);
        assert_eq!(T::AngularMotor3D as u8, 16);
        assert_eq!(T::Friction2D as u8, 19);
        assert_eq!(T::SetMass as u8, 21);
        assert_eq!(T::TimerVolumeBegin as u8, 27);
        assert_eq!(T::WheelFriction as u8, 29);
        assert_eq!(T::StablePulley as u8, 32);
        assert_eq!(T::Max as u8, 33);
    }

    #[test]
    fn schema_size_table_matches_sdk() {
        let expected: [u16; 33] = [
            16, 32, 16, 16, 48, 48, 64, 64, 64, 80, 64, 32, 48, 48, 48, 64, 128, 128, 128, 112,
            160, 32, 96, 96, 176, 192, 112, 32, 16, 112, 80, 320, 128,
        ];
        assert_eq!(SCHEMA_SIZE, expected);
        // Every size is a multiple of 16 (the SDK asserts this).
        assert!(SCHEMA_SIZE.iter().all(|&s| s % 16 == 0));
    }

    #[test]
    fn schema_temps_table_matches_sdk() {
        let expected: [u8; 33] = [
            0xff, 0xff, 0xff, 0xff, 1, 1, 1, 1, 2, 2, 1, 1, 1, 1, 2, 2, 6, 3, 1, 3, 4, 0, 0, 3, 3,
            3, 2, 0, 0, 2, 1, 6, 1,
        ];
        assert_eq!(SCHEMA_NUM_SOLVER_ELEM_TEMPS, expected);
    }

    #[test]
    fn schema_size_lookup_matches_struct_layout() {
        // The real fidelity check: each table entry equals the C++ `sizeof` of
        // the struct that `SchemaType` resolves to (structural layout contract).
        assert_eq!(
            schema_size(SchemaType::Bilateral1D),
            size_of::<Bilateral1DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::BilateralWithImpulseLimit),
            size_of::<Bilateral1DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::BilateralUserTau1D),
            size_of::<BilateralUserTau1DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::LinearLimits1D),
            size_of::<LinearLimits1DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::Friction1D),
            size_of::<Friction1DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::LinearMotor1D),
            size_of::<LinearMotor1DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::Pulley1D),
            size_of::<Pulley1DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::Angular1D),
            size_of::<Angular1DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::AngularUserTau1D),
            size_of::<AngularUserTau1DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::AngularLimits1D),
            size_of::<AngularLimits1DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::AngularFriction1D),
            size_of::<AngularFriction1DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::AngularMotor1D),
            size_of::<AngularMotor1DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::AngularMotor3D),
            size_of::<AngularMotor3DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::StableBallSocket),
            size_of::<StableBallSocketSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::StableStiffSpring),
            size_of::<StableStiffSpringSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::Friction2D),
            size_of::<Friction2DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::Friction3D),
            size_of::<Friction3DSchema>()
        );
        assert_eq!(schema_size(SchemaType::SetMass), size_of::<SetMassSchema>());
        assert_eq!(
            schema_size(SchemaType::SetCenterOfMass),
            size_of::<SetCenterOfMassSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::Angular3D),
            size_of::<StableAngular3DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::DeformableLin3D),
            size_of::<DeformableLin3DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::DeformableAng3D),
            size_of::<DeformableAng3DSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::EllipticalLimit),
            size_of::<EllipticalLimitSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::TimerVolumeBegin),
            size_of::<TimerVolumeBeginSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::TimerVolumeEnd),
            size_of::<TimerVolumeEndSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::WheelFriction),
            size_of::<WheelFrictionSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::ConeLimit),
            size_of::<ConeLimitSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::SingleConstraintDirectSolver),
            size_of::<SingleConstraintDirectSolverSchema>()
        );
        assert_eq!(
            schema_size(SchemaType::StablePulley),
            size_of::<StablePulleySchema>()
        );
        assert_eq!(schema_size(SchemaType::Header), size_of::<HeaderSchema>());
        assert_eq!(schema_size(SchemaType::Goto), size_of::<GotoSchema>());
        assert_eq!(
            schema_size(SchemaType::ShiftSolverResultsPointer),
            size_of::<ShiftSolverResultsPointerSchema>()
        );
        assert_eq!(schema_size(SchemaType::End), 16);
    }

    #[test]
    fn every_schema_is_16_aligned() {
        assert_eq!(mem::align_of::<Bilateral1DSchema>(), 16);
        assert_eq!(mem::align_of::<HeaderSchema>(), 16);
        assert_eq!(mem::align_of::<StableBallSocketSchema>(), 16);
        assert_eq!(mem::align_of::<SingleConstraintDirectSolverSchema>(), 16);
        assert_eq!(mem::align_of::<OneLinTwoAngJacobian>(), 16);
    }

    #[test]
    fn from_stored_maps_valid_bytes_and_rejects_out_of_range() {
        use SchemaType as T;
        let all = [
            T::End,
            T::Header,
            T::Goto,
            T::ShiftSolverResultsPointer,
            T::Bilateral1D,
            T::BilateralWithImpulseLimit,
            T::BilateralUserTau1D,
            T::LinearLimits1D,
            T::Friction1D,
            T::LinearMotor1D,
            T::Pulley1D,
            T::Angular1D,
            T::AngularUserTau1D,
            T::AngularLimits1D,
            T::AngularFriction1D,
            T::AngularMotor1D,
            T::AngularMotor3D,
            T::StableBallSocket,
            T::StableStiffSpring,
            T::Friction2D,
            T::Friction3D,
            T::SetMass,
            T::SetCenterOfMass,
            T::Angular3D,
            T::DeformableLin3D,
            T::DeformableAng3D,
            T::EllipticalLimit,
            T::TimerVolumeBegin,
            T::TimerVolumeEnd,
            T::WheelFriction,
            T::ConeLimit,
            T::SingleConstraintDirectSolver,
            T::StablePulley,
        ];
        assert_eq!(all.len(), T::Max as usize);
        for (byte, &ty) in all.iter().enumerate() {
            assert_eq!(ty as u8, byte as u8);
            assert_eq!(T::from_stored(byte as u8), Some(ty));
        }
        // `Max` and anything above it are not valid stored types.
        assert_eq!(T::from_stored(T::Max as u8), None);
        assert_eq!(T::from_stored(34), None);
        assert_eq!(T::from_stored(255), None);
    }

    #[test]
    fn type_byte_roundtrip() {
        let mut s = Bilateral1DSchema {
            jac: OneLinTwoAngJacobian::ZERO,
        };
        s.set_type(SchemaType::Bilateral1D);
        assert_eq!(s.get_type(), SchemaType::Bilateral1D);

        let mut h = HeaderSchema::default();
        h.set_type(SchemaType::Header);
        assert_eq!(h.get_type(), SchemaType::Header);

        let mut m = SetMassSchema::default();
        m.set_type_accurate(SchemaType::SetMass);
        assert_eq!(m.get_type(), SchemaType::SetMass);
    }
}
