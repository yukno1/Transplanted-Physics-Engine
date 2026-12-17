//! Dynamic compilation and in-place patching for
//! [`SixDofConstraintData`](super::SixDofConstraintData).
//!
//! Ports `hknp6DofConstraintData.cpp::updateDirtyAtoms` and its helpers
//! (`appendAtom`, `appendRuntimeManual`, `updateCompiledAtom`).

use crate::base_math::{Mat3, Mat3Ext, Quat, QuatExt, Vec3, Vec4};

use super::*;
use crate::phys_solver::constraint_atom::atom::ThreeDAngularAtom;

/// Byte extent of a logical atom stream.
fn compiled_byte_size(atoms: &[Atom]) -> i32 {
    atoms.iter().map(|atom| atom.next_offset() as i32).sum()
}

/// `updateCompiledAtom(data, source, type)` — copy `atom` over the compiled
/// atom registered at `atom_type`'s byte offset when the data is clean; mark
/// the data dirty instead when the stream has no such atom.
pub(super) fn update_compiled_atom(data: &mut SixDofConstraintData, atom: Atom, atom_type: usize) {
    if data.is_dirty {
        return;
    }
    let offset = data.atom_to_compiled_atom_offset[atom_type];
    if offset >= 0 {
        if let Some(index) = data.compiled_atom_index_at_offset(offset) {
            debug_assert_eq!(
                data.compiled_atoms[index].atom_type(),
                atom.atom_type(),
                "compiled atom at offset does not match the blueprint atom type"
            );
            data.compiled_atoms[index] = atom;
        } else {
            debug_assert!(false, "compiled atom offset does not resolve");
            // Keep the data safe in release builds if the table is ever stale.
            data.is_dirty = true;
        }
    } else {
        data.is_dirty = true;
    }
}

/// `appendAtom` — append a copy of the blueprint atom to the compiled stream,
/// record its byte offset in the offset table and map its solver results.
fn append_atom(
    data: &mut SixDofConstraintData,
    atom: Atom,
    atom_type: Option<usize>,
    result_slot: Option<usize>,
) {
    let offset = compiled_byte_size(&data.compiled_atoms);
    data.last_offset = offset;

    if let Some(slot) = atom_type {
        debug_assert!(
            data.atom_to_compiled_atom_offset[slot] < 0,
            "duplicate atom type {slot} in compiled stream"
        );
        data.atom_to_compiled_atom_offset[slot] = offset;
    }

    if let Some(result_slot) = result_slot {
        let num_results = atom.num_solver_results();
        if num_results != 0 {
            data.result_index_to_atom_offset[result_slot] = data.last_offset;
            for i in 0..num_results {
                let k = result_slot + i as usize;
                debug_assert!(k < SOLVER_RESULT_MAX);
                debug_assert!(
                    data.result_to_runtime[k] == -1,
                    "duplicate runtime mapping for result slot {k}"
                );
                data.result_to_runtime[k] = data.num_runtime_elements;
                data.num_runtime_elements += 1;
            }
        }
    }

    data.compiled_atoms.push(atom);
}

/// `appendRuntimeManual` — map one result slot to the previously appended
/// atom's byte offset without appending an atom.
fn append_runtime_manual(data: &mut SixDofConstraintData, result_slot: Option<usize>) {
    if let Some(result_slot) = result_slot {
        debug_assert!(
            data.result_to_runtime[result_slot] == -1,
            "duplicate runtime mapping for result slot {result_slot}"
        );
        data.result_to_runtime[result_slot] = data.num_runtime_elements;
        data.num_runtime_elements += 1;
        data.result_index_to_atom_offset[result_slot] = data.last_offset;
    }
}

pub(super) fn rotation_to_mat3(rotation: RotationMatrix3) -> Mat3 {
    Mat3::from_cols(
        Vec3::new(rotation.col0.x, rotation.col0.y, rotation.col0.z),
        Vec3::new(rotation.col1.x, rotation.col1.y, rotation.col1.z),
        Vec3::new(rotation.col2.x, rotation.col2.y, rotation.col2.z),
    )
}

pub(super) fn mat3_to_rotation(matrix: Mat3) -> RotationMatrix3 {
    RotationMatrix3 {
        col0: Vector4 {
            x: matrix.x_axis.x,
            y: matrix.x_axis.y,
            z: matrix.x_axis.z,
            w: 0.0,
        },
        col1: Vector4 {
            x: matrix.y_axis.x,
            y: matrix.y_axis.y,
            z: matrix.y_axis.z,
            w: 0.0,
        },
        col2: Vector4 {
            x: matrix.z_axis.x,
            y: matrix.z_axis.y,
            z: matrix.z_axis.z,
            w: 0.0,
        },
    }
}

fn rotation_column(column: Vector4) -> Vec4 {
    Vec4::new(column.x, column.y, column.z, 0.0)
}

/// Apply the twist stiffness's tau/damping factors to an angular atom when the
/// stiffness is in tau/damping mode.
fn copy_twist_tau_damping(
    stiffness: &AtomStiffness,
    tau_factor: &mut f32,
    damping_factor: &mut f32,
) {
    if stiffness.kind == StiffnessKind::TauDampingFactors {
        let (tau, damping) = stiffness.tau_and_damping_factors();
        *tau_factor = tau;
        *damping_factor = damping;
    }
}

/// `updateDirtyAtoms()` — rebuild the compiled atom stream when dirty;
/// otherwise report `RuntimeUnchanged`.
pub(super) fn update_dirty_atoms(data: &mut SixDofConstraintData) -> UpdateAtomsResult {
    if !data.is_dirty {
        return UpdateAtomsResult::RuntimeUnchanged;
    }

    data.is_dirty = false;
    data.atom_to_compiled_atom_offset = [-1; ATOM_TYPES_MAX];
    data.result_index_to_atom_offset = [-1; SOLVER_RESULT_MAX];
    data.num_runtime_elements = 0;
    data.last_offset = -1;
    data.result_to_runtime = [-1; SOLVER_RESULT_MAX];
    data.compiled_atoms.clear();

    // Read from a local snapshot so the compiler can freely mutate `data`
    // (tables and compiled atoms). `elliptical_limit` is the only blueprint
    // field the C++ writes while compiling (the elliptical-limit reorientation
    // smear); it is written back before returning.
    let mut bp = data.blueprints.clone();

    append_atom(
        data,
        Atom::SetLocalTransforms(bp.transforms),
        Some(ATOM_SET_TRANSFORMS),
        None,
    );
    append_atom(
        data,
        Atom::SetupStabilization(bp.setup_stabilization),
        Some(ATOM_SETUP_STABILIZATION),
        None,
    );

    // -------------------------------------------------------------------------
    // Linear motor, friction and stiff-spring part
    // -------------------------------------------------------------------------
    let mut fix_lin_dof =
        usize::from(bp.axis_mode[AxisIdentifier::LinearX as usize] == AxisMode::Fixed)
            + usize::from(bp.axis_mode[AxisIdentifier::LinearY as usize] == AxisMode::Fixed)
            + usize::from(bp.axis_mode[AxisIdentifier::LinearZ as usize] == AxisMode::Fixed);
    if bp.stiff_spring.max_length == 0.0
        && bp.stiff_spring.spring_damping < 0.0
        && bp.stiff_spring.get_projection_axis() < 0
    {
        fix_lin_dof = 3; // zero limit with no spring/projection: fall back to ball socket
    }

    if fix_lin_dof < 3 {
        for i in 0..3 {
            if bp.axis_mode[i] != AxisMode::Fixed && bp.linear_motor(i).is_enabled != 0 {
                append_atom(
                    data,
                    Atom::LinMotor(*bp.linear_motor(i)),
                    Some(ATOM_LINEAR_MOTOR0 + i),
                    Some(SOLVER_RESULT_LIN_MOTOR_0 + 2 * i),
                );
            }
        }
        for i in 0..3 {
            if bp.linear_frictions[i].max_friction_force != 0.0
                && bp.linear_motor(i).is_enabled == 0
            {
                append_atom(
                    data,
                    Atom::LinFriction(bp.linear_frictions[i]),
                    Some(ATOM_LINEAR_FRICTION_X + i),
                    Some(SOLVER_RESULT_LIN_MOTOR_0 + i * 2),
                );
            }
        }
        if bp.stiff_spring.is_enabled != 0 && bp.stiff_spring.max_length < REAL_MAX {
            append_atom(
                data,
                Atom::StiffSpring(bp.stiff_spring),
                Some(ATOM_STIFF_SPRING),
                Some(SOLVER_RESULT_LIN_LIMIT),
            );
        }
    }

    // -------------------------------------------------------------------------
    // Angular part
    // -------------------------------------------------------------------------
    let angular_x = AxisIdentifier::AngularX as usize;
    let angular_y = AxisIdentifier::AngularY as usize;
    let angular_z = AxisIdentifier::AngularZ as usize;

    let fix_swing = usize::from(bp.axis_mode[angular_y] == AxisMode::Fixed)
        + usize::from(bp.axis_mode[angular_z] == AxisMode::Fixed);
    let fix_twist = usize::from(bp.axis_mode[angular_x] == AxisMode::Fixed);
    let fix_ang_dof = fix_twist + fix_swing;
    let limit_twist = bp.axis_mode[angular_x] == AxisMode::Limited;

    if fix_ang_dof < 3 {
        if bp.ragdoll_motors.is_enabled != 0 {
            append_atom(
                data,
                Atom::RagdollMotor(bp.ragdoll_motors),
                Some(ATOM_RAGDOLL_MOTORS),
                Some(SOLVER_RESULT_ANG_MOTOR_0),
            );
        } else {
            for i in 0..3 {
                if bp.ang_frictions[i].is_enabled != 0
                    && bp.axis_mode[angular_x + i] != AxisMode::Fixed
                {
                    append_atom(
                        data,
                        Atom::AngFriction(bp.ang_frictions[i]),
                        Some(ATOM_ANG_FRICTION_X + i),
                        Some(SOLVER_RESULT_ANG_MOTOR_0 + i * 2),
                    );
                }
            }
        }
    }

    if fix_ang_dof == 3 {
        let mut ang_atom = ThreeDAngularAtom::default();
        copy_twist_tau_damping(
            &bp.twist_limit.stiffness,
            &mut ang_atom.tau_factor,
            &mut ang_atom.damping_factor,
        );
        append_atom(
            data,
            Atom::ThreeDAngular(ang_atom),
            None,
            Some(SOLVER_RESULT_TWIST),
        );
    } else if fix_swing == 2 {
        // Hinge: constrain the two swing axes.
        let mut ang_atom = AngAtom::default();
        copy_twist_tau_damping(
            &bp.twist_limit.stiffness,
            &mut ang_atom.tau_factor,
            &mut ang_atom.damping_factor,
        );
        ang_atom.constrained_axes = [1, 2, 0];
        ang_atom.num_constrained_axes = 2;
        append_atom(data, Atom::Ang(ang_atom), None, Some(SOLVER_RESULT_SWING0));

        if limit_twist {
            append_atom(
                data,
                Atom::TwistLimit(bp.twist_limit),
                Some(ATOM_TWIST_LIMIT),
                Some(SOLVER_RESULT_TWIST),
            );
        }
    } else if fix_swing == 1 {
        // One swing axis fixed: hinge-like constraint around the free swing axis.
        let free_constraint_axis = if bp.axis_mode[angular_y] == AxisMode::Fixed {
            2
        } else {
            1
        };

        let mut ang_atom = AngAtom::default();
        copy_twist_tau_damping(
            &bp.twist_limit.stiffness,
            &mut ang_atom.tau_factor,
            &mut ang_atom.damping_factor,
        );
        if fix_twist != 0 {
            if free_constraint_axis == 1 {
                ang_atom.constrained_axes = [2, 0, 1];
            } else {
                ang_atom.constrained_axes = [0, 1, 2];
            }
            ang_atom.num_constrained_axes = 2;
        } else {
            if limit_twist {
                append_atom(
                    data,
                    Atom::TwistLimit(bp.twist_limit),
                    Some(ATOM_TWIST_LIMIT),
                    Some(SOLVER_RESULT_TWIST),
                );
            }
            ang_atom.constrained_axes = [2, 0, free_constraint_axis as u8];
            ang_atom.num_constrained_axes = 1;
        }
        append_atom(data, Atom::Ang(ang_atom), None, None);
        if fix_twist != 0 {
            append_runtime_manual(data, Some(SOLVER_RESULT_TWIST));
            append_runtime_manual(
                data,
                Some(if free_constraint_axis == 1 {
                    SOLVER_RESULT_SWING0
                } else {
                    SOLVER_RESULT_SWING1
                }),
            );
        } else {
            append_runtime_manual(data, Some(SOLVER_RESULT_TWIST + free_constraint_axis));
        }

        if bp.axis_mode[angular_x + free_constraint_axis] == AxisMode::Limited {
            let ang_limit = AngLimitAtom {
                is_enabled: 1,
                limit_axis: free_constraint_axis as u8,
                cosine_axis: 0,
                min_angle: bp.elliptical_min_max[(free_constraint_axis - 1) * 2],
                max_angle: bp.elliptical_min_max[(free_constraint_axis - 1) * 2 + 1],
                stiffness: bp.twist_limit.stiffness,
                ..AngLimitAtom::default()
            };
            append_atom(
                data,
                Atom::AngLimit(ang_limit),
                None,
                Some(if free_constraint_axis == 1 {
                    SOLVER_RESULT_SWING1
                } else {
                    SOLVER_RESULT_SWING0
                }),
            );
        }
    } else {
        // Twist constraint / limit.
        if fix_twist != 0 {
            let mut ang_atom = AngAtom::default();
            copy_twist_tau_damping(
                &bp.twist_limit.stiffness,
                &mut ang_atom.tau_factor,
                &mut ang_atom.damping_factor,
            );
            ang_atom.constrained_axes = [0, 1, 2];
            ang_atom.num_constrained_axes = 1;
            append_atom(data, Atom::Ang(ang_atom), None, Some(SOLVER_RESULT_TWIST));
        } else if limit_twist {
            append_atom(
                data,
                Atom::TwistLimit(bp.twist_limit),
                Some(ATOM_TWIST_LIMIT),
                Some(SOLVER_RESULT_TWIST),
            );
        }

        let y_limited = bp.axis_mode[angular_y] == AxisMode::Limited;
        let z_limited = bp.axis_mode[angular_z] == AxisMode::Limited;
        if y_limited && z_limited {
            // Limits on both swing axes: full elliptical limit, reoriented
            // when the min/max range is not symmetric around zero.
            let reorient_angle0 = bp.elliptical_min_max[0] * 0.5 + bp.elliptical_min_max[1] * 0.5;
            let reorient_angle1 = bp.elliptical_min_max[2] * 0.5 + bp.elliptical_min_max[3] * 0.5;

            if reorient_angle0 != 0.0 || reorient_angle1 != 0.0 {
                let adjust0 = Quat::from_axis_angle_sdk(
                    rotation_column(bp.transforms.transform_b.rotation.col1),
                    reorient_angle0,
                );
                let a0 = adjust0.to_matrix_sdk();

                let adjust1 = Quat::from_axis_angle_sdk(
                    rotation_column(bp.transforms.transform_b.rotation.col2),
                    reorient_angle1,
                );
                let a1 = adjust1.to_matrix_sdk();

                let a1 = a1.mul_mat_sdk(a0);

                let b_rotation = rotation_to_mat3(bp.transforms.transform_b.rotation);
                let extra_transforms = SetLocalTransformsAtom {
                    transform_a: bp.transforms.transform_a,
                    transform_b: Transform {
                        translation: bp.transforms.transform_b.translation,
                        rotation: mat3_to_rotation(a1.mul_mat_sdk(b_rotation)),
                    },
                    ..SetLocalTransformsAtom::default()
                };
                append_atom(data, Atom::SetLocalTransforms(extra_transforms), None, None);
            }

            bp.elliptical_limit.angle0 = bp.elliptical_min_max[1] - reorient_angle0;
            bp.elliptical_limit.angle1 = bp.elliptical_min_max[3] - reorient_angle1;
            bp.elliptical_limit.make_stable_by_using_cone_angle();
            append_atom(
                data,
                Atom::EllipticalLimit(bp.elliptical_limit),
                Some(ATOM_ELLIPTICAL_LIMIT),
                Some(SOLVER_RESULT_SWING0),
            );

            if reorient_angle0 != 0.0 || reorient_angle1 != 0.0 {
                append_atom(data, Atom::SetLocalTransforms(bp.transforms), None, None);
            }
        } else if y_limited || z_limited {
            // Limit on one swing axis only.
            let limited_axis: u8 = if y_limited { 1 } else { 2 };
            let min_max_index = (limited_axis as usize - 1) * 2;
            let ang_limit = AngLimitAtom {
                is_enabled: 1,
                limit_axis: limited_axis,
                cosine_axis: 0,
                min_angle: bp.elliptical_min_max[min_max_index],
                max_angle: bp.elliptical_min_max[min_max_index + 1],
                stiffness: bp.twist_limit.stiffness,
                ..AngLimitAtom::default()
            };
            append_atom(
                data,
                Atom::AngLimit(ang_limit),
                None,
                Some(if limited_axis == 1 {
                    SOLVER_RESULT_SWING0
                } else {
                    SOLVER_RESULT_SWING1
                }),
            );
        }
    }

    // -------------------------------------------------------------------------
    // Linear constraint part (no friction or motors)
    // -------------------------------------------------------------------------
    if fix_lin_dof == 3 {
        append_atom(
            data,
            Atom::BallSocket(bp.ball_socket),
            Some(ATOM_BALL_SOCKET),
            Some(SOLVER_RESULT_LIN_0),
        );
    } else {
        let mut lin_atom = LinAtom::default();
        for i in 0..3 {
            if bp.axis_mode[i] == AxisMode::Fixed {
                lin_atom.axis_index = i as u8;
                // Read the body-space index from the "limited" atom, since
                // users may modify that blueprint.
                lin_atom.body_space_index = bp.linear_limits[i].body_space_index;
                if bp.linear_limits[i].stiffness.kind == StiffnessKind::TauDampingFactors {
                    let (tau, damping) = bp.linear_limits[i].stiffness.tau_and_damping_factors();
                    lin_atom.tau_factor = tau;
                    lin_atom.damping_factor = damping;
                }
                append_atom(
                    data,
                    Atom::Lin(lin_atom),
                    None,
                    Some(SOLVER_RESULT_LIN_0 + i),
                );
            } else if bp.axis_mode[i] == AxisMode::Limited {
                append_atom(
                    data,
                    Atom::LinLimit(bp.linear_limits[i]),
                    Some(ATOM_LINEAR_LIMIT_X + i),
                    Some(SOLVER_RESULT_LIN_0 + i),
                );
            }
        }
    }

    // Persist the in-compile elliptical-limit mutation (C++ `sdcd->m_blueprints`
    // write); the motor PtrSlots in compiled atoms stay layout-only placeholders.
    data.blueprints.elliptical_limit = bp.elliptical_limit;

    UpdateAtomsResult::RuntimeChanged
}
