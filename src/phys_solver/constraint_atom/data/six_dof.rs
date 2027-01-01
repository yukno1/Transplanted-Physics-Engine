//! `hknp6DofConstraintData` — a fully configurable six-degree-of-freedom
//! constraint compiled from blueprint atoms into a variable-length atom stream.
//!
//! Ports `original/.../Data/6Dof/hknp6DofConstraintData.{h,inl,cpp}`.
//!
//! # Dynamic compilation
//!
//! Every public setter mutates the [`Blueprints`] and either patches the
//! matching compiled atom (when the data is clean and that atom exists in the
//! stream) or marks the data dirty. [`ConstraintData::update_dirty_atoms`]
//! rebuilds the compiled stream, the atom-offset table, the result-offset
//! table and the result-to-runtime map in one pass.
//!
//! **Lifecycle contract**: a freshly constructed value is dirty with an empty
//! compiled stream. Call [`ConstraintData::update_dirty_atoms`] after
//! construction and after any change that cannot be patched before calling
//! [`ConstraintData::get_constraint_info`] or handing the data to a solver.
//! `get_constraint_info` carries the original debug assertion that the data is
//! not dirty; its release behavior matches the C++ (it walks whatever is
//! currently compiled).
//!
//! # Motor ownership
//!
//! The six motor handles live on [`SixDofConstraintData`]
//! (`linear_motors` / `angular_motors`); the blueprint and compiled atom
//! pointer slots stay layout-only placeholders, as in the other motor-bearing
//! families.
//!
//! # Wrapping
//!
//! Wrapper forwarders (`BreakableConstraintData` / `MalleableConstraintData`)
//! can only mutate a uniquely owned wrapped `Arc`. The documented contract is
//! to compile a 6DOF data before wrapping it, or to keep the wrapped handle
//! unique; shared handles make the wrapper's `update_dirty_atoms` a no-op that
//! reports `RuntimeUnchanged`.
//!
//! # Deferred API
//!
//! `setInBodySpace` / `setInWorldSpace`, the angular-target getters and setters
//! (`setAngularTarget`, `getAngularTarget`,
//! `setTargetRelativeOrientationOfBodies`, `getTargetRelativeOrientationOfBodies`)
//! and the applied-impulse helpers are deferred to P5 with the family API batch,
//! as in `ragdoll.rs`. `EllipticalLimitAtom::getLimitProjectedOntoSphere` lands
//! with the P3 elliptical schema builder.

use std::sync::Arc;

use crate::base_types::HkResult;

use super::{
    CloneMode, ClonedObjectMap, ConstraintData, ConstraintInfo, ConstraintType, RuntimeInfo,
    SolverResults, UpdateAtomsResult, build_jacobian_from_atoms, get_constraint_info_util,
    make_clone_adjusted, motors_eq, pack_num_non_directly_solved_atoms,
};
use crate::phys_solver::constraint_atom::atom::{
    AngAtom, AngFrictionAtom, AngLimitAtom, Atom, AtomStiffness, BallSocketAtom,
    EllipticalLimitAtom, LinAtom, LinFrictionAtom, LinLimitAtom, LinMotorAtom, ProjectionAxis,
    PtrSlot, REAL_MAX, REAL_PI, RagdollMotorAtom, RotationMatrix3, SetLocalTransformsAtom,
    SetupStabilizationAtom, StiffSpringAtom, StiffnessKind, Transform, TwistLimitAtom, Vector4,
};
use crate::phys_solver::constraint_atom::motor::{ConstraintMotor, make_motor_clone};
use crate::phys_solver::constraint_atom::schema::SchemaStream;
use crate::phys_solver::constraint_atom::{BoundMotors, BuildInput};

mod compile;

// ---------------------------------------------------------------------------
// Result slots (`Result::Enum`)
// ---------------------------------------------------------------------------

/// Linear constraint result slot 0.
pub const SOLVER_RESULT_LIN_0: usize = 0;
/// Linear constraint result slot 1.
pub const SOLVER_RESULT_LIN_1: usize = 1;
/// Linear constraint result slot 2.
pub const SOLVER_RESULT_LIN_2: usize = 2;
/// Linear limit result slot.
pub const SOLVER_RESULT_LIN_LIMIT: usize = 3;

/// Angular motor/friction result slot 0.
pub const SOLVER_RESULT_ANG_MOTOR_0: usize = 4;
/// Angular motor/friction internal result slot 0.
pub const SOLVER_RESULT_ANG_MOTOR_0_INTERNAL: usize = 5;
/// Angular motor/friction result slot 1.
pub const SOLVER_RESULT_ANG_MOTOR_1: usize = 6;
/// Angular motor/friction internal result slot 1.
pub const SOLVER_RESULT_ANG_MOTOR_1_INTERNAL: usize = 7;
/// Angular motor/friction result slot 2.
pub const SOLVER_RESULT_ANG_MOTOR_2: usize = 8;
/// Angular motor/friction internal result slot 2.
pub const SOLVER_RESULT_ANG_MOTOR_2_INTERNAL: usize = 9;

/// Linear motor/friction result slot 0.
pub const SOLVER_RESULT_LIN_MOTOR_0: usize = 10;
/// Linear motor/friction internal result slot 0.
pub const SOLVER_RESULT_LIN_MOTOR_0_INTERNAL: usize = 11;
/// Linear motor/friction result slot 1.
pub const SOLVER_RESULT_LIN_MOTOR_1: usize = 12;
/// Linear motor/friction internal result slot 1.
pub const SOLVER_RESULT_LIN_MOTOR_1_INTERNAL: usize = 13;
/// Linear motor/friction result slot 2.
pub const SOLVER_RESULT_LIN_MOTOR_2: usize = 14;
/// Linear motor/friction internal result slot 2.
pub const SOLVER_RESULT_LIN_MOTOR_2_INTERNAL: usize = 15;

/// Twist angular limit/constraint result slot.
pub const SOLVER_RESULT_TWIST: usize = 16;
/// Swing 0 angular result slot.
pub const SOLVER_RESULT_SWING0: usize = 17;
/// Swing 1 angular result slot.
pub const SOLVER_RESULT_SWING1: usize = 18;
/// Total solver-result slots (`Result::MAX`).
pub const SOLVER_RESULT_MAX: usize = 19;

// ---------------------------------------------------------------------------
// Compiled-atom offset table slots (`AtomTypes::Enum`)
// ---------------------------------------------------------------------------

/// Blueprint slot for the local transforms atom.
pub const ATOM_SET_TRANSFORMS: usize = 0;
/// Blueprint slot for the stabilization atom.
pub const ATOM_SETUP_STABILIZATION: usize = 1;
/// Blueprint slot for the ragdoll/angular motor atom.
pub const ATOM_RAGDOLL_MOTORS: usize = 2;
/// Blueprint slot for the X angular friction atom.
pub const ATOM_ANG_FRICTION_X: usize = 3;
/// Blueprint slot for the Y angular friction atom.
pub const ATOM_ANG_FRICTION_Y: usize = 4;
/// Blueprint slot for the Z angular friction atom.
pub const ATOM_ANG_FRICTION_Z: usize = 5;
/// Blueprint slot for the twist limit atom.
pub const ATOM_TWIST_LIMIT: usize = 6;
/// Blueprint slot for the elliptical limit atom.
pub const ATOM_ELLIPTICAL_LIMIT: usize = 7;
/// Blueprint slot for the stiff-spring atom.
pub const ATOM_STIFF_SPRING: usize = 8;
/// Blueprint slot for the ball-socket atom.
pub const ATOM_BALL_SOCKET: usize = 9;
/// Blueprint slot for the X linear limit atom.
pub const ATOM_LINEAR_LIMIT_X: usize = 10;
/// Blueprint slot for the Y linear limit atom.
pub const ATOM_LINEAR_LIMIT_Y: usize = 11;
/// Blueprint slot for the Z linear limit atom.
pub const ATOM_LINEAR_LIMIT_Z: usize = 12;
/// Blueprint slot for the X linear friction atom.
pub const ATOM_LINEAR_FRICTION_X: usize = 13;
/// Blueprint slot for the Y linear friction atom.
pub const ATOM_LINEAR_FRICTION_Y: usize = 14;
/// Blueprint slot for the Z linear friction atom.
pub const ATOM_LINEAR_FRICTION_Z: usize = 15;
/// Blueprint slot for linear motor 0.
pub const ATOM_LINEAR_MOTOR0: usize = 16;
/// Blueprint slot for linear motor 1.
pub const ATOM_LINEAR_MOTOR1: usize = 17;
/// Blueprint slot for linear motor 2.
pub const ATOM_LINEAR_MOTOR2: usize = 18;
/// Length of the atom-offset table (`AtomTypes::MAX`).
pub const ATOM_TYPES_MAX: usize = 19;

// ---------------------------------------------------------------------------
// Enumerations
// ---------------------------------------------------------------------------

/// `hknp6DofConstraintData::Axis` — the three constraint-space axes.
pub const AXIS_TWIST: usize = 0;
/// Swing 0 constraint-space axis.
pub const AXIS_SWING0: usize = 1;
/// Swing 1 constraint-space axis.
pub const AXIS_SWING1: usize = 2;

/// `hknp6DofConstraintData::AxisIdentifier`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisIdentifier {
    /// Translation along the twist axis.
    LinearX = 0,
    /// Translation along the first swing axis.
    LinearY = 1,
    /// Translation along the second swing axis.
    LinearZ = 2,
    /// Rotation around the twist axis.
    AngularX = 3,
    /// Rotation around the first swing axis.
    AngularY = 4,
    /// Rotation around the second swing axis.
    AngularZ = 5,
}

/// Number of axes (`AxisIdentifier::MAX_AXES`).
pub const MAX_AXES: usize = 6;

/// `hknp6DofConstraintData::AxisMode`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisMode {
    /// No restriction is placed on the axis.
    Unlimited = 0,
    /// Movement is permitted between the min/max limits.
    Limited = 1,
    /// No movement is permitted on the axis.
    Fixed = 2,
}

/// `hknp6DofConstraintData::MotorIndex`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotorIndex {
    /// Twist motor.
    Twist = 0,
    /// Swing 0 motor.
    Swing0 = 1,
    /// Swing 1 motor.
    Swing1 = 2,
    /// Apply the motor to all axes.
    All = 3,
}

// ---------------------------------------------------------------------------
// Runtime
// ---------------------------------------------------------------------------

/// `hknp6DofConstraintData::Runtime` — 19 solver results plus the angular and
/// linear motor caches (192 bytes, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Runtime {
    /// Solver results, indexed through `result_to_runtime`.
    pub solver_results: [SolverResults; SOLVER_RESULT_MAX],
    /// `m_ragdollMotorsInitialized[3]`.
    pub ragdoll_motors_initialized: [u8; 3],
    /// `m_linearMotorsInitialized[3]`.
    pub linear_motors_initialized: [u8; 3],
    /// `m_previousTargetAngles[3]`.
    pub previous_target_angles: [f32; 3],
    /// `m_linearMotorPreviousTargetPosition[3]`.
    pub linear_motor_previous_target_position: [f32; 3],
}

/// `s_unusedSolverResults` — the read-only zero result returned for result
/// slots that are not mapped in the compiled atom stream.
static UNUSED_SOLVER_RESULTS: SolverResults = SolverResults {
    impulse_applied: 0.0,
    internal_solver_data: 0.0,
};

impl Runtime {
    /// `Runtime::get(result, data)` — return the solver results for a result
    /// slot, or the shared read-only zero sentinel when the slot is unmapped.
    ///
    /// The C++ overloads return a mutable reference into the shared
    /// `s_unusedSolverResults` static when unmapped; the port exposes only the
    /// read-only accessor and keeps the sentinel immutable.
    pub fn get(&self, result: usize, data: &SixDofConstraintData) -> &SolverResults {
        assert!(
            result < SOLVER_RESULT_MAX,
            "6DOF result index {result} out of range"
        );
        let runtime_index = data.result_to_runtime[result];
        if runtime_index >= 0 {
            &self.solver_results[runtime_index as usize]
        } else {
            &UNUSED_SOLVER_RESULTS
        }
    }
}

// ---------------------------------------------------------------------------
// Blueprints
// ---------------------------------------------------------------------------

/// `hknp6DofConstraintData::Blueprints` — the blueprint atoms the compiler
/// reads. Motor handles themselves live on [`SixDofConstraintData`].
#[derive(Clone, Debug, PartialEq)]
pub struct Blueprints {
    /// `m_axisMode[MAX_AXES]` (linear X/Y/Z then angular X/Y/Z).
    pub axis_mode: [AxisMode; MAX_AXES],
    /// `m_ellipticalMinMax[4]` — swing0Min, swing0Max, swing1Min, swing1Max.
    pub elliptical_min_max: [f32; 4],
    /// `m_transforms`.
    pub transforms: SetLocalTransformsAtom,
    /// `m_setupStabilization`.
    pub setup_stabilization: SetupStabilizationAtom,
    /// `m_ragdollMotors`.
    pub ragdoll_motors: RagdollMotorAtom,
    /// `m_angFrictions[3]`.
    pub ang_frictions: [AngFrictionAtom; 3],
    /// `m_twistLimit`.
    pub twist_limit: TwistLimitAtom,
    /// `m_ellipticalLimit` (may be converted to a cone/plane limit).
    pub elliptical_limit: EllipticalLimitAtom,
    /// `m_stiffSpring`.
    pub stiff_spring: StiffSpringAtom,
    /// `m_linearLimits[3]`.
    pub linear_limits: [LinLimitAtom; 3],
    /// `m_linearFriction[3]`.
    pub linear_frictions: [LinFrictionAtom; 3],
    /// `m_linearMotor0`.
    pub linear_motor0: LinMotorAtom,
    /// `m_linearMotor1`.
    pub linear_motor1: LinMotorAtom,
    /// `m_linearMotor2`.
    pub linear_motor2: LinMotorAtom,
    /// `m_ballSocket`.
    pub ball_socket: BallSocketAtom,
}

impl Blueprints {
    /// `linearMotor(i)` — one of the three contiguous linear-motor blueprints.
    pub fn linear_motor(&self, i: usize) -> &LinMotorAtom {
        match i {
            0 => &self.linear_motor0,
            1 => &self.linear_motor1,
            2 => &self.linear_motor2,
            _ => panic!("linear motor index {i} out of range"),
        }
    }

    /// Mutable `linearMotor(i)`.
    pub fn linear_motor_mut(&mut self, i: usize) -> &mut LinMotorAtom {
        match i {
            0 => &mut self.linear_motor0,
            1 => &mut self.linear_motor1,
            2 => &mut self.linear_motor2,
            _ => panic!("linear motor index {i} out of range"),
        }
    }
}

impl Default for Blueprints {
    /// Mirrors the `hknp6DofConstraintData` constructor's blueprint setup.
    fn default() -> Self {
        let mut twist_limit = TwistLimitAtom {
            twist_axis: AXIS_TWIST as u8,
            ref_axis: AXIS_SWING0 as u8,
            ..TwistLimitAtom::default()
        };
        twist_limit.set_limits(-REAL_MAX, REAL_MAX);
        twist_limit.stiffness.set_tau_and_damping_factors(0.8, 1.0);

        let ragdoll_motors = RagdollMotorAtom {
            is_enabled: 0,
            initialized_offset: core::mem::offset_of!(Runtime, ragdoll_motors_initialized) as i16,
            previous_target_angles_offset: core::mem::offset_of!(Runtime, previous_target_angles)
                as i16,
            target_b_rca: RotationMatrix3::IDENTITY,
            motors: [PtrSlot::default(); 3],
            ..RagdollMotorAtom::default()
        };

        let ang_frictions = core::array::from_fn(|i| AngFrictionAtom {
            first_friction_axis: i as u8,
            num_friction_axes: 1,
            max_friction_torque: 0.0,
            ..AngFrictionAtom::default()
        });

        let stiff_spring = StiffSpringAtom {
            length: 0.0,
            max_length: REAL_MAX,
            spring_constant: 100.0,
            spring_damping: -1.0,
            projection_axes: 0,
            ..StiffSpringAtom::default()
        };

        let elliptical_limit = EllipticalLimitAtom {
            is_enabled: 1,
            angle0: REAL_PI,
            angle1: REAL_PI,
            angular_limits_tau_factor: 0.8,
            angular_limits_damp_factor: 1.0,
            ..EllipticalLimitAtom::default()
        };

        let linear_limits = core::array::from_fn(|i| LinLimitAtom {
            axis_index: i as u8,
            min: -REAL_MAX,
            max: REAL_MAX,
            ..LinLimitAtom::default()
        });

        let linear_frictions = core::array::from_fn(|i| LinFrictionAtom {
            is_enabled: 1,
            friction_axis: i as u8,
            max_friction_force: 0.0,
            ..LinFrictionAtom::default()
        });

        let linear_motor_atoms: [LinMotorAtom; 3] = core::array::from_fn(|i| LinMotorAtom {
            is_enabled: 0,
            motor_axis: i as u8,
            initialized_offset: core::mem::offset_of!(Runtime, linear_motors_initialized) as i16
                + i as i16,
            previous_target_position_offset: core::mem::offset_of!(
                Runtime,
                linear_motor_previous_target_position
            ) as i16
                + (i * core::mem::size_of::<f32>()) as i16,
            motor: PtrSlot::default(),
            target_position: 0.0,
            ..LinMotorAtom::default()
        });

        Self {
            axis_mode: [AxisMode::Unlimited; MAX_AXES],
            elliptical_min_max: [-REAL_PI, REAL_PI, -REAL_PI, REAL_PI],
            transforms: SetLocalTransformsAtom {
                transform_a: Transform::IDENTITY,
                transform_b: Transform::IDENTITY,
                ..SetLocalTransformsAtom::default()
            },
            setup_stabilization: SetupStabilizationAtom::default(),
            ragdoll_motors,
            ang_frictions,
            twist_limit,
            elliptical_limit,
            stiff_spring,
            linear_limits,
            linear_frictions,
            linear_motor0: linear_motor_atoms[0],
            linear_motor1: linear_motor_atoms[1],
            linear_motor2: linear_motor_atoms[2],
            ball_socket: BallSocketAtom::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// Constraint data
// ---------------------------------------------------------------------------

/// The 6DOF constraint data.
#[derive(Clone, Debug)]
pub struct SixDofConstraintData {
    /// The blueprint atoms.
    pub blueprints: Blueprints,
    /// The three linear motors (`linearMotor(i).m_motor`); the atoms keep
    /// layout-only pointer slots.
    pub linear_motors: [Option<Arc<dyn ConstraintMotor>>; 3],
    /// The three angular motors (`ragdollMotors.m_motors`); slot 0 is also the
    /// SLERP motor.
    pub angular_motors: [Option<Arc<dyn ConstraintMotor>>; 3],
    /// `m_isDirty`.
    pub is_dirty: bool,
    /// `m_numRuntimeElements`.
    pub num_runtime_elements: i32,
    /// `m_atomToCompiledAtomOffset[AtomTypes::MAX]`.
    pub atom_to_compiled_atom_offset: [i32; ATOM_TYPES_MAX],
    /// `m_resultIndexToAtomOffset[Result::MAX]`.
    pub result_index_to_atom_offset: [i32; SOLVER_RESULT_MAX],
    /// `m_resultToRuntime[Result::MAX]`.
    pub result_to_runtime: [i32; SOLVER_RESULT_MAX],
    /// `m_lastOffset`.
    pub last_offset: i32,
    /// The compiled atom stream (`m_compiledAtoms`).
    pub compiled_atoms: Vec<Atom>,
    /// `hknpConstraintData::m_numNonDirectlySolvedAtoms` — the number of
    /// leading atoms skipped by the direct solver; 0 while it is off. Public
    /// like the sibling fields (the C++ keeps it protected); writes should go
    /// through [`ConstraintData::set_num_non_directly_solved_atoms`] so the
    /// `0 < n < 256` assertion is honored.
    pub num_non_directly_solved_atoms: u8,
}

impl PartialEq for SixDofConstraintData {
    fn eq(&self, other: &Self) -> bool {
        self.blueprints == other.blueprints
            && self
                .linear_motors
                .iter()
                .zip(other.linear_motors.iter())
                .all(|(a, b)| motors_eq(a, b))
            && self
                .angular_motors
                .iter()
                .zip(other.angular_motors.iter())
                .all(|(a, b)| motors_eq(a, b))
            && self.is_dirty == other.is_dirty
            && self.num_runtime_elements == other.num_runtime_elements
            && self.atom_to_compiled_atom_offset == other.atom_to_compiled_atom_offset
            && self.result_index_to_atom_offset == other.result_index_to_atom_offset
            && self.result_to_runtime == other.result_to_runtime
            && self.last_offset == other.last_offset
            && self.compiled_atoms == other.compiled_atoms
            && self.num_non_directly_solved_atoms == other.num_non_directly_solved_atoms
    }
}

impl Default for SixDofConstraintData {
    /// Mirrors the C++ constructor: identity transforms, three angular
    /// frictions, disabled motors, dirty state and empty offset tables.
    fn default() -> Self {
        Self {
            blueprints: Blueprints::default(),
            linear_motors: [None, None, None],
            angular_motors: [None, None, None],
            is_dirty: true,
            num_runtime_elements: 0,
            atom_to_compiled_atom_offset: [-1; ATOM_TYPES_MAX],
            result_index_to_atom_offset: [-1; SOLVER_RESULT_MAX],
            result_to_runtime: [-1; SOLVER_RESULT_MAX],
            last_offset: -1,
            compiled_atoms: Vec::new(),
            num_non_directly_solved_atoms: 0,
        }
    }
}

impl SixDofConstraintData {
    /// Resolve a byte offset into `compiled_atoms` to its atom index.
    ///
    /// The offset tables store byte offsets, matching the C++ `int` tables;
    /// this helper bridges them back to the logical atom stream.
    pub fn compiled_atom_index_at_offset(&self, offset: i32) -> Option<usize> {
        if offset < 0 {
            return None;
        }
        let mut running = 0i32;
        for (index, atom) in self.compiled_atoms.iter().enumerate() {
            if running == offset {
                return Some(index);
            }
            running += atom.next_offset() as i32;
            if running > offset {
                break;
            }
        }
        None
    }

    /// `getConstraintFrameA()` — the constraint frame in body A's space.
    pub fn get_constraint_frame_a(&self) -> RotationMatrix3 {
        self.blueprints.transforms.transform_a.rotation
    }

    /// `getConstraintFrameB()` — the constraint frame in body B's space.
    pub fn get_constraint_frame_b(&self) -> RotationMatrix3 {
        self.blueprints.transforms.transform_b.rotation
    }

    /// `setAxisMode(axis, mode)` — marks dirty only when the mode changes.
    pub fn set_axis_mode(&mut self, axis: AxisIdentifier, mode: AxisMode) {
        let index = axis as usize;
        if self.blueprints.axis_mode[index] != mode {
            self.blueprints.axis_mode[index] = mode;
            self.is_dirty = true;
        }
    }

    /// `getAxisMode(axis)`.
    pub fn get_axis_mode(&self, axis: AxisIdentifier) -> AxisMode {
        self.blueprints.axis_mode[axis as usize]
    }

    /// `setAxisLimits(axis, minLimit, maxLimit)`.
    pub fn set_axis_limits(&mut self, axis: AxisIdentifier, min_limit: f32, max_limit: f32) {
        if matches!(
            axis,
            AxisIdentifier::LinearX | AxisIdentifier::LinearY | AxisIdentifier::LinearZ
        ) {
            let index = axis as usize;
            let limit = &mut self.blueprints.linear_limits[index];
            if limit.min != min_limit || limit.max != max_limit {
                limit.min = min_limit;
                limit.max = max_limit;
                let atom = Atom::LinLimit(*limit);
                compile::update_compiled_atom(self, atom, ATOM_LINEAR_LIMIT_X + index);
            }
        } else if axis == AxisIdentifier::AngularX {
            if self.blueprints.twist_limit.set_limits(min_limit, max_limit) {
                let atom = Atom::TwistLimit(self.blueprints.twist_limit);
                compile::update_compiled_atom(self, atom, ATOM_TWIST_LIMIT);
            }
        } else {
            let index = 2 * (axis as usize - AxisIdentifier::AngularY as usize);
            let min_max = &mut self.blueprints.elliptical_min_max;
            if min_max[index] != min_limit || min_max[index + 1] != max_limit {
                min_max[index] = min_limit;
                min_max[index + 1] = max_limit;
                self.is_dirty = true;
            }
        }
    }

    /// `getAxisMinLimit(axis)`.
    pub fn get_axis_min_limit(&self, axis: AxisIdentifier) -> f32 {
        if matches!(
            axis,
            AxisIdentifier::LinearX | AxisIdentifier::LinearY | AxisIdentifier::LinearZ
        ) {
            self.blueprints.linear_limits[axis as usize].min
        } else if axis == AxisIdentifier::AngularX {
            self.blueprints.twist_limit.get_min_limit()
        } else {
            let index = 2 * (axis as usize - AxisIdentifier::AngularY as usize);
            self.blueprints.elliptical_min_max[index]
        }
    }

    /// `getAxisMaxLimit(axis)`.
    pub fn get_axis_max_limit(&self, axis: AxisIdentifier) -> f32 {
        if matches!(
            axis,
            AxisIdentifier::LinearX | AxisIdentifier::LinearY | AxisIdentifier::LinearZ
        ) {
            self.blueprints.linear_limits[axis as usize].max
        } else if axis == AxisIdentifier::AngularX {
            self.blueprints.twist_limit.get_max_limit()
        } else {
            let index = 2 * (axis as usize - AxisIdentifier::AngularY as usize);
            self.blueprints.elliptical_min_max[index + 1]
        }
    }

    /// `setAxisFriction(axis, friction)`.
    pub fn set_axis_friction(&mut self, axis: AxisIdentifier, friction: f32) {
        if matches!(
            axis,
            AxisIdentifier::LinearX | AxisIdentifier::LinearY | AxisIdentifier::LinearZ
        ) {
            let index = axis as usize;
            let atom = &mut self.blueprints.linear_frictions[index];
            if atom.max_friction_force != friction {
                atom.max_friction_force = friction;
                let atom = Atom::LinFriction(*atom);
                compile::update_compiled_atom(self, atom, ATOM_LINEAR_FRICTION_X + index);
            }
        } else {
            let index = axis as usize - AxisIdentifier::AngularX as usize;
            let atom = &mut self.blueprints.ang_frictions[index];
            if friction != atom.max_friction_torque {
                atom.max_friction_torque = friction;
                let atom = Atom::AngFriction(*atom);
                compile::update_compiled_atom(self, atom, ATOM_ANG_FRICTION_X + index);
            }
        }
    }

    /// `getAxisFriction(axis)`.
    pub fn get_axis_friction(&self, axis: AxisIdentifier) -> f32 {
        if matches!(
            axis,
            AxisIdentifier::LinearX | AxisIdentifier::LinearY | AxisIdentifier::LinearZ
        ) {
            self.blueprints.linear_frictions[axis as usize].max_friction_force
        } else {
            let index = axis as usize - AxisIdentifier::AngularX as usize;
            self.blueprints.ang_frictions[index].max_friction_torque
        }
    }

    /// `setAxisMotor(axis, motor)`.
    ///
    /// Linear axes enable the motor only when `motor` is `Some`; angular axes
    /// always set `ragdoll_motors.is_enabled = true`, even when clearing the
    /// motor (the C++ quirk is preserved).
    pub fn set_axis_motor(
        &mut self,
        axis: AxisIdentifier,
        new_motor: Option<Arc<dyn ConstraintMotor>>,
    ) {
        if matches!(
            axis,
            AxisIdentifier::LinearX | AxisIdentifier::LinearY | AxisIdentifier::LinearZ
        ) {
            let index = axis as usize;
            if motors_eq(&self.linear_motors[index], &new_motor) {
                return;
            }
            let enabled = new_motor.is_some();
            self.linear_motors[index] = new_motor;
            self.blueprints.linear_motor_mut(index).is_enabled = if enabled { 1 } else { 0 };
            let atom = Atom::LinMotor(*self.blueprints.linear_motor(index));
            compile::update_compiled_atom(self, atom, ATOM_LINEAR_MOTOR0 + index);
        } else {
            let index = axis as usize - AxisIdentifier::AngularX as usize;
            if motors_eq(&self.angular_motors[index], &new_motor) {
                return;
            }
            self.angular_motors[index] = new_motor;
            self.blueprints.ragdoll_motors.is_enabled = 1;
            let atom = Atom::RagdollMotor(self.blueprints.ragdoll_motors);
            compile::update_compiled_atom(self, atom, ATOM_RAGDOLL_MOTORS);
        }
    }

    /// `getAxisMotor(axis)`.
    pub fn get_axis_motor(&self, axis: AxisIdentifier) -> Option<&Arc<dyn ConstraintMotor>> {
        if matches!(
            axis,
            AxisIdentifier::LinearX | AxisIdentifier::LinearY | AxisIdentifier::LinearZ
        ) {
            self.linear_motors[axis as usize].as_ref()
        } else {
            let index = axis as usize - AxisIdentifier::AngularX as usize;
            self.angular_motors[index].as_ref()
        }
    }

    /// `accessAngularStiffness()` — the twist limit's stiffness block.
    pub fn access_angular_stiffness(&mut self) -> &mut AtomStiffness {
        &mut self.blueprints.twist_limit.stiffness
    }

    /// `accessLinearStiffness(axis)` — `None` for angular axes, corresponding
    /// to the C++ null return.
    pub fn access_linear_stiffness(&mut self, axis: AxisIdentifier) -> Option<&mut AtomStiffness> {
        if matches!(
            axis,
            AxisIdentifier::LinearX | AxisIdentifier::LinearY | AxisIdentifier::LinearZ
        ) {
            Some(&mut self.blueprints.linear_limits[axis as usize].stiffness)
        } else {
            None
        }
    }

    /// `getTwistMinAngularLimit()`.
    pub fn get_twist_min_angular_limit(&self) -> f32 {
        self.blueprints.twist_limit.get_min_limit()
    }

    /// `getTwistMaxAngularLimit()`.
    pub fn get_twist_max_angular_limit(&self) -> f32 {
        self.blueprints.twist_limit.get_max_limit()
    }

    /// `setTwistAngularLimits(minRad, maxRad)`.
    pub fn set_twist_angular_limits(&mut self, min_rad: f32, max_rad: f32) {
        if self.blueprints.twist_limit.set_limits(min_rad, max_rad) {
            let atom = Atom::TwistLimit(self.blueprints.twist_limit);
            compile::update_compiled_atom(self, atom, ATOM_TWIST_LIMIT);
        }
    }

    /// `getSwing0Limit()` — the elliptical limit's angle 0.
    pub fn get_swing0_limit(&self) -> f32 {
        self.blueprints.elliptical_limit.angle0
    }

    /// `setSwing0Limit(rad)` — clamped to `[0, PI]`, updates the elliptical
    /// blueprint and marks dirty (no compiled patch).
    pub fn set_swing0_limit(&mut self, rad: f32) {
        let new_value = rad.clamp(0.0, REAL_PI);
        if new_value != self.blueprints.elliptical_limit.angle0 {
            self.blueprints.elliptical_min_max[0] = -new_value;
            self.blueprints.elliptical_min_max[1] = new_value;
            self.blueprints.elliptical_limit.angle0 = new_value;
            self.blueprints
                .elliptical_limit
                .make_stable_by_using_cone_angle();
            self.is_dirty = true;
        }
    }

    /// `setSwing0Min(min)`.
    pub fn set_swing0_min(&mut self, min: f32) {
        if min != self.blueprints.elliptical_min_max[0] {
            self.blueprints.elliptical_min_max[0] = min;
            self.is_dirty = true;
        }
    }

    /// `setSwing0Max(max)`.
    pub fn set_swing0_max(&mut self, max: f32) {
        if max != self.blueprints.elliptical_min_max[1] {
            self.blueprints.elliptical_min_max[1] = max;
            self.is_dirty = true;
        }
    }

    /// `getSwing1Limit()` — the elliptical limit's angle 1.
    pub fn get_swing1_limit(&self) -> f32 {
        self.blueprints.elliptical_limit.angle1
    }

    /// `setSwing1Limit(rad)` — clamped to `[0, PI]`, updates the elliptical
    /// blueprint and marks dirty (no compiled patch).
    pub fn set_swing1_limit(&mut self, rad: f32) {
        let new_value = rad.clamp(0.0, REAL_PI);
        if self.blueprints.elliptical_limit.angle1 != new_value {
            self.blueprints.elliptical_min_max[2] = -new_value;
            self.blueprints.elliptical_min_max[3] = new_value;
            self.blueprints.elliptical_limit.angle1 = new_value;
            self.blueprints
                .elliptical_limit
                .make_stable_by_using_cone_angle();
            self.is_dirty = true;
        }
    }

    /// `setSwing1Min(min)`.
    pub fn set_swing1_min(&mut self, min: f32) {
        if min != self.blueprints.elliptical_min_max[2] {
            self.blueprints.elliptical_min_max[2] = min;
            self.is_dirty = true;
        }
    }

    /// `setSwing1Max(max)`.
    pub fn set_swing1_max(&mut self, max: f32) {
        if max != self.blueprints.elliptical_min_max[3] {
            self.blueprints.elliptical_min_max[3] = max;
            self.is_dirty = true;
        }
    }

    /// `setAngularLimitsDampFactor(mag)` — updates the twist stiffness (when
    /// it is in tau/damping mode) and the elliptical factor, without patching
    /// or dirtying (C++ behavior).
    pub fn set_angular_limits_damp_factor(&mut self, mag: f32) {
        if self.blueprints.twist_limit.stiffness.kind == StiffnessKind::TauDampingFactors {
            let (tau, _) = self
                .blueprints
                .twist_limit
                .stiffness
                .tau_and_damping_factors();
            self.blueprints
                .twist_limit
                .stiffness
                .set_tau_and_damping_factors(tau, mag);
        }
        self.blueprints.elliptical_limit.angular_limits_damp_factor = mag;
    }

    /// `getAngularLimitsDampFactor()` — the twist stiffness damping factor.
    pub fn get_angular_limits_damp_factor(&self) -> f32 {
        self.blueprints
            .twist_limit
            .stiffness
            .tau_and_damping_factors()
            .1
    }

    /// `setAngularLimitsTauFactor(mag)` — updates the twist stiffness (when it
    /// is in tau/damping mode) and the elliptical factor, without patching or
    /// dirtying (C++ behavior).
    pub fn set_angular_limits_tau_factor(&mut self, mag: f32) {
        if self.blueprints.twist_limit.stiffness.kind == StiffnessKind::TauDampingFactors {
            let (_, damping) = self
                .blueprints
                .twist_limit
                .stiffness
                .tau_and_damping_factors();
            self.blueprints
                .twist_limit
                .stiffness
                .set_tau_and_damping_factors(mag, damping);
        }
        self.blueprints.elliptical_limit.angular_limits_tau_factor = mag;
    }

    /// `getAngularLimitsTauFactor()` — the twist stiffness tau factor.
    pub fn get_angular_limits_tau_factor(&self) -> f32 {
        self.blueprints
            .twist_limit
            .stiffness
            .tau_and_damping_factors()
            .0
    }

    /// `getConeAngularLimit()` — always `0` for the 6DOF constraint.
    pub fn get_cone_angular_limit(&self) -> f32 {
        0.0
    }

    /// `getAngularMotor(index)`.
    ///
    /// `MotorIndex::All` asserts (in debug builds) that all three slots hold
    /// the same motor and returns slot 0, mirroring the C++ debug assertion.
    pub fn get_angular_motor(&self, index: MotorIndex) -> Option<&Arc<dyn ConstraintMotor>> {
        if index == MotorIndex::All {
            debug_assert!(
                motors_eq(&self.angular_motors[0], &self.angular_motors[1])
                    && motors_eq(&self.angular_motors[0], &self.angular_motors[2]),
                "You are trying to get a motor MotorIndex::All, but the motors are different"
            );
            return self.angular_motors[0].as_ref();
        }
        self.angular_motors[index as usize - MotorIndex::Twist as usize].as_ref()
    }

    /// `setAngularMotor(index, newMotor)` — `MotorIndex::All` applies in the
    /// order Swing0, Swing1, Twist. Every assignment sets
    /// `ragdoll_motors.is_enabled = true`, even a null motor.
    pub fn set_angular_motor(
        &mut self,
        index: MotorIndex,
        new_motor: Option<Arc<dyn ConstraintMotor>>,
    ) {
        if index == MotorIndex::All {
            self.set_angular_motor(MotorIndex::Swing0, new_motor.as_ref().map(Arc::clone));
            self.set_angular_motor(MotorIndex::Swing1, new_motor.as_ref().map(Arc::clone));
            self.set_angular_motor(MotorIndex::Twist, new_motor);
            return;
        }
        let slot = index as usize;
        if motors_eq(&self.angular_motors[slot], &new_motor) {
            return;
        }
        self.angular_motors[slot] = new_motor;
        self.blueprints.ragdoll_motors.is_enabled = 1;
        let atom = Atom::RagdollMotor(self.blueprints.ragdoll_motors);
        compile::update_compiled_atom(self, atom, ATOM_RAGDOLL_MOTORS);
    }

    /// `setAngularMotorsEnabled(enable)`.
    pub fn set_angular_motors_enabled(&mut self, enable: bool) {
        let changed = (self.blueprints.ragdoll_motors.is_enabled != 0) != enable;
        if changed {
            self.blueprints.ragdoll_motors.is_enabled = if enable { 1 } else { 0 };
            let atom = Atom::RagdollMotor(self.blueprints.ragdoll_motors);
            compile::update_compiled_atom(self, atom, ATOM_RAGDOLL_MOTORS);
        }
    }

    /// `setAngularMotorsSLERPMode(enable)` — always marks dirty.
    pub fn set_angular_motors_slerp_mode(&mut self, enable: bool) {
        self.blueprints.ragdoll_motors.enable_slerp_mode(enable);
        self.is_dirty = true;
    }

    /// `isAngularMotorInSLERPMode()`.
    pub fn is_angular_motor_in_slerp_mode(&self) -> bool {
        self.blueprints.ragdoll_motors.is_slerp_mode_enabled()
    }

    /// `setAngularSLERPMotor(slerpMotor)` — stores into angular slot 0,
    /// always marks dirty, and does **not** modify `is_enabled`.
    pub fn set_angular_slerp_motor(&mut self, slerp_motor: Option<Arc<dyn ConstraintMotor>>) {
        self.angular_motors[0] = slerp_motor;
        self.is_dirty = true;
    }

    /// `areAngularMotorsEnabled()`.
    pub fn are_angular_motors_enabled(&self) -> bool {
        self.blueprints.ragdoll_motors.is_enabled != 0
    }

    /// `getLinearLimit()` — the stiff spring's maximum length.
    pub fn get_linear_limit(&self) -> f32 {
        self.blueprints.stiff_spring.max_length
    }

    /// `setLinearLimit(distance)` — clamps distance to `>= 0` and patches the
    /// stiff-spring atom (or marks dirty when no such compiled atom exists).
    pub fn set_linear_limit(&mut self, distance: f32) {
        let new_value = if 0.0 > distance { 0.0 } else { distance };
        if self.blueprints.stiff_spring.max_length != new_value {
            self.blueprints.stiff_spring.max_length = new_value;
            let atom = Atom::StiffSpring(self.blueprints.stiff_spring);
            compile::update_compiled_atom(self, atom, ATOM_STIFF_SPRING);
        }
    }

    /// `setLinearDistanceProjectionAxis(projectionAxisInA, value)`.
    pub fn set_linear_distance_projection_axis(
        &mut self,
        projection_axis: ProjectionAxis,
        value: bool,
    ) {
        let old_value = self.blueprints.stiff_spring.projection_axes;
        self.blueprints
            .stiff_spring
            .set_projection_axis(projection_axis, value);
        if old_value != self.blueprints.stiff_spring.projection_axes {
            let atom = Atom::StiffSpring(self.blueprints.stiff_spring);
            compile::update_compiled_atom(self, atom, ATOM_STIFF_SPRING);
        }
    }

    /// `getLinearDistanceProjectionAxis()`.
    pub fn get_linear_distance_projection_axis(&self) -> i32 {
        self.blueprints.stiff_spring.get_projection_axis()
    }

    /// `setLinearLimitStrength(springConstant, springDamping)`.
    pub fn set_linear_limit_strength(&mut self, spring_constant: f32, spring_damping: f32) {
        self.blueprints.stiff_spring.spring_constant = spring_constant;
        self.blueprints.stiff_spring.spring_damping = spring_damping;
        let atom = Atom::StiffSpring(self.blueprints.stiff_spring);
        compile::update_compiled_atom(self, atom, ATOM_STIFF_SPRING);
    }

    /// `setLinearAxisMinLimit(axis, distance)` — always marks dirty.
    pub fn set_linear_axis_min_limit(&mut self, axis: usize, distance: f32) {
        debug_assert!(axis < 3, "linear axis index out of range");
        self.blueprints.linear_limits[axis].min = distance;
        self.is_dirty = true;
    }

    /// `setLinearAxisMaxLimit(axis, distance)` — always marks dirty.
    pub fn set_linear_axis_max_limit(&mut self, axis: usize, distance: f32) {
        debug_assert!(axis < 3, "linear axis index out of range");
        self.blueprints.linear_limits[axis].max = distance;
        self.is_dirty = true;
    }

    /// `setLinearAxisFriction(axis, friction)` — always marks dirty.
    pub fn set_linear_axis_friction(&mut self, axis: usize, friction: f32) {
        debug_assert!(axis < 3, "linear axis index out of range");
        self.blueprints.linear_frictions[axis].max_friction_force = friction;
        self.is_dirty = true;
    }

    /// `getMaxFrictionTorque()` — the first angular friction's torque.
    pub fn get_max_friction_torque(&self) -> f32 {
        self.blueprints.ang_frictions[0].max_friction_torque
    }

    /// `setMaxFrictionTorque(tmag)` — applies to angular X, Y and Z.
    pub fn set_max_friction_torque(&mut self, tmag: f32) {
        self.set_axis_friction(AxisIdentifier::AngularX, tmag);
        self.set_axis_friction(AxisIdentifier::AngularY, tmag);
        self.set_axis_friction(AxisIdentifier::AngularZ, tmag);
    }

    /// `setLinearMotor(axis, motor)` — always sets `is_enabled = true`, even
    /// when `motor` is `None` (the C++ quirk, opposite to linear
    /// [`Self::set_axis_motor`]).
    pub fn set_linear_motor(&mut self, axis: usize, new_motor: Option<Arc<dyn ConstraintMotor>>) {
        debug_assert!(axis < 3, "linear axis index out of range");
        if motors_eq(&self.linear_motors[axis], &new_motor) {
            return;
        }
        self.linear_motors[axis] = new_motor;
        self.blueprints.linear_motor_mut(axis).is_enabled = 1;
        let atom = Atom::LinMotor(*self.blueprints.linear_motor(axis));
        compile::update_compiled_atom(self, atom, ATOM_LINEAR_MOTOR0 + axis);
    }

    /// `getLinearMotor(axis)`.
    pub fn get_linear_motor(&self, axis: usize) -> Option<&Arc<dyn ConstraintMotor>> {
        debug_assert!(axis < 3, "linear axis index out of range");
        self.linear_motors[axis].as_ref()
    }

    /// `setLinearMotorEnabled(axis, isEnabled)`.
    pub fn set_linear_motor_enabled(&mut self, axis: usize, is_enabled: bool) {
        debug_assert!(axis < 3, "linear axis index out of range");
        let atom = self.blueprints.linear_motor_mut(axis);
        if (atom.is_enabled != 0) != is_enabled {
            atom.is_enabled = if is_enabled { 1 } else { 0 };
            let atom_copy = Atom::LinMotor(*atom);
            compile::update_compiled_atom(self, atom_copy, ATOM_LINEAR_MOTOR0 + axis);
        }
    }

    /// `isLinearMotorEnabled(axis)`.
    pub fn is_linear_motor_enabled(&self, axis: usize) -> bool {
        debug_assert!(axis < 3, "linear axis index out of range");
        self.blueprints.linear_motor(axis).is_enabled != 0
    }

    /// `setLinearMotorTargetPosition(position)` — updates the blueprint
    /// targets; per-axis patching only happens when that axis has a motor
    /// bound (the C++ quirk).
    pub fn set_linear_motor_target_position(&mut self, position: Vector4) {
        let targets = [position.x, position.y, position.z];
        for (axis, target) in targets.into_iter().enumerate() {
            let changed = {
                let atom = self.blueprints.linear_motor_mut(axis);
                if atom.target_position != target {
                    atom.target_position = target;
                    true
                } else {
                    false
                }
            };
            if changed && self.linear_motors[axis].is_some() {
                let atom = Atom::LinMotor(*self.blueprints.linear_motor(axis));
                compile::update_compiled_atom(self, atom, ATOM_LINEAR_MOTOR0 + axis);
            }
        }
    }

    /// `getLinearMotorTargetPosition(positionOut)` — `w` is always `0`.
    pub fn get_linear_motor_target_position(&self) -> Vector4 {
        Vector4 {
            x: self.blueprints.linear_motor0.target_position,
            y: self.blueprints.linear_motor1.target_position,
            z: self.blueprints.linear_motor2.target_position,
            w: 0.0,
        }
    }
}

impl ConstraintData for SixDofConstraintData {
    fn constraint_type(&self) -> ConstraintType {
        ConstraintType::SixDof
    }

    fn get_constraint_info(&self, out: &mut ConstraintInfo) {
        debug_assert!(
            !self.is_dirty,
            "If you make changes to the hknp6DofConstraintData, you must call updateDirtyAtoms()"
        );
        get_constraint_info_util(
            &self.compiled_atoms,
            self.num_non_directly_solved_atoms(),
            out,
        );
        out.info.size_of_schemas += 0x100;
        out.info.num_solver_elem_temps += 4;
    }

    fn atom_vec(&self) -> Vec<Atom> {
        self.compiled_atoms.clone()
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

    fn build_jacobian(&self, input: &BuildInput, out: &mut SchemaStream) {
        debug_assert!(
            !self.is_dirty,
            "If you make changes to the hknp6DofConstraintData, you must call updateDirtyAtoms()"
        );
        // The compiled stream is what the solver walks; the motor pointer slots
        // inside it are layout-only, so bind the data's motor handles here.
        let bound = BuildInput {
            motors: BoundMotors {
                lin: [
                    self.linear_motors[0].as_deref(),
                    self.linear_motors[1].as_deref(),
                    self.linear_motors[2].as_deref(),
                ],
                ragdoll: [
                    self.angular_motors[0].as_deref(),
                    self.angular_motors[1].as_deref(),
                    self.angular_motors[2].as_deref(),
                ],
                ..BoundMotors::default()
            },
            ..*input
        };
        build_jacobian_from_atoms(&self.compiled_atoms, &bound, out);
    }

    fn make_clone(
        &self,
        mode: CloneMode,
        map: Option<&mut ClonedObjectMap>,
    ) -> Arc<dyn ConstraintData> {
        make_clone_adjusted(self, map, |clone, mut map| {
            for axis in 0..3 {
                clone.linear_motors[axis] = match &self.linear_motors[axis] {
                    None => None,
                    Some(motor) => match mode {
                        CloneMode::DeepCopyMotors => {
                            Some(make_motor_clone(motor, map.as_deref_mut()))
                        }
                        CloneMode::ShallowCopyMotors => Some(Arc::clone(motor)),
                    },
                };
            }
            for axis in 0..3 {
                clone.angular_motors[axis] = match &self.angular_motors[axis] {
                    None => None,
                    Some(motor) => match mode {
                        CloneMode::DeepCopyMotors => {
                            Some(make_motor_clone(motor, map.as_deref_mut()))
                        }
                        CloneMode::ShallowCopyMotors => Some(Arc::clone(motor)),
                    },
                };
            }
            if !clone.compiled_atoms.is_empty() {
                // The compiled atoms were copied byte-for-byte in the C++; the
                // Rust clone copies values, but the offset tables still need
                // refreshing for the cloned data.
                clone.is_dirty = true;
                clone.compiled_atoms.clear();
                clone.update_dirty_atoms();
            }
        })
    }

    fn is_valid(&self) -> bool {
        let blueprints = &self.blueprints;
        let mut valid = true;
        valid &= blueprints
            .transforms
            .transform_a
            .rotation
            .is_orthonormal(1e-5);
        valid &= blueprints
            .transforms
            .transform_b
            .rotation
            .is_orthonormal(1e-5);
        valid &= blueprints.elliptical_limit.angle0 >= 0.0;
        valid &= blueprints.elliptical_limit.angle0 <= REAL_PI;
        valid &= blueprints.elliptical_limit.angle1 >= 0.0;
        valid &= blueprints.elliptical_limit.angle1 <= REAL_PI;
        valid
    }

    fn set_inertia_stabilization_factor(&mut self, factor: f32) -> Result<(), HkResult> {
        self.blueprints.ball_socket.inertia_stabilization_factor = factor.clamp(0.0, 1.0);
        let atom = Atom::BallSocket(self.blueprints.ball_socket);
        compile::update_compiled_atom(self, atom, ATOM_BALL_SOCKET);
        Ok(())
    }

    fn get_inertia_stabilization_factor(&self) -> Option<f32> {
        Some(self.blueprints.ball_socket.inertia_stabilization_factor)
    }

    fn get_runtime_info(&self, _want_runtime: bool, out: &mut RuntimeInfo) {
        // The C++ sets these unconditionally.
        out.num_solver_results = SOLVER_RESULT_MAX as i32;
        out.size_of_external_runtime = core::mem::size_of::<Runtime>() as i32;
    }

    fn update_dirty_atoms(&mut self) -> UpdateAtomsResult {
        compile::update_dirty_atoms(self)
    }
}

#[cfg(test)]
mod tests;
