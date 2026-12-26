//! Constraint atoms and the Jacobian-schema pipeline (opt-in).
//!
//! Rust port of the SDK's `hknpConstraintAtom` system — the building blocks a
//! `hknpConstraintData` arranges to describe a constraint's geometry, limits,
//! motors and friction, plus the schema/result/temp memory bookkeeping.
//!
//! This is additive and gated behind a `WorldCinfo` switch (wired in P5); until
//! then nothing outside this module references the atoms, and the existing
//! world-space row solver is untouched.
//!
//! # Phases
//!
//! | Phase | Scope |
//! |---|---|
//! | P0 (this module) | the 27 atom structs, bridge atoms, schema totals and `ConstraintInfo` |
//! | P1 | solver bodies, velocity accumulator, schema framework + stubs |
//! | P2 | the 21 constraint data families, `Cinfo`→atoms, clone map |
//! | P3 | atom → Jacobian schema builders |
//! | P4 | atom solver (setup/iterate/export) and the constraint-instance skeleton |
//! | P5 | `WorldCinfo` opt-in and the new constraint-family APIs |
//! | P6 | deep copy, lifecycle and breakable events |
//! | P7 | island group direct solver (separate milestone) |

pub mod atom;
pub mod bridge;
pub mod build;
pub mod data;
pub mod info;
pub mod instance;
pub mod motor;
pub mod runtime;
pub mod schema;
pub mod solver;
pub mod solver_info;

pub use atom::{
    AngAtom, AngFrictionAtom, AngLimitAtom, AngMotorAtom, Atom, AtomStiffness, AtomType,
    BallSocketAtom, BodySpaceIndex, CogWheelAtom, ConeLimitAtom, ConstraintAtom, DeformableAngAtom,
    DeformableLinAtom, EllipticalLimitAtom, LinAtom, LinFrictionAtom, LinLimitAtom, LinMotorAtom,
    ProjectionAxis, PtrSlot, PulleyAtom, Quaternion, RackAndPinionAtom, RagdollMotorAtom,
    RagdollMotorMode, RotationMatrix3, SetLocalRotationsAtom, SetLocalTransformsAtom,
    SetLocalTranslationsAtom, SetupStabilizationAtom, StiffSpringAtom, StiffnessKind,
    ThreeDAngularAtom, Transform, TwistLimitAtom, TwoDAngularAtom, Vector4, WheelFrictionAtom,
};
pub use bridge::{BRIDGE_SENTINEL_RESULTS, BridgeAtom, BridgeAtomBase};
pub use build::{BoundMotors, BuildInput, InstanceRuntime, build_jacobian_from_atoms};
pub use data::{
    AppliedImpulses, CloneMode, ClonedObjectMap, ConstraintData, ConstraintType, Impulse,
    RuntimeInfo, SolverResults, UpdateAtomsResult,
};
pub use info::{ConstraintInfo, HEADER_SIZE, SchemaTotals};
pub use instance::ConstraintInstance;
pub use motor::{
    CalcMotorDataCallback, CallbackConstraintMotor, CallbackType, ConstraintMotor,
    LimitedForceMotor, MAX_SIZE_CONSTRAINT_MOTOR, MotorInput, MotorOutput, MotorType,
    PositionConstraintMotor, SpringDamperConstraintMotor, VelocityConstraintMotor, calc_motor_data,
    make_motor_clone,
};
pub use runtime::AtomRuntime;
