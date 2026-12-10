//! `Solver` joint entry points and the per-sweep row dispatch.

use crate::phys_solver::solver::SolverBody;

use super::ball_socket::solve_ball_socket_rows;
use super::fixed::solve_fixed_rows;
use super::hinge::{solve_hinge_motor, solve_hinge_rows};
use super::point_to_plane::solve_point_to_plane_rows;
use super::prismatic::{solve_prismatic_motor, solve_prismatic_rows};
use super::ragdoll::solve_ragdoll_rows;
use super::six_dof::solve_six_dof_rows;
use super::spring::solve_spring_rows;
use super::types::{JointConstraint, JointImpulse, JointSolverStats};
use super::warm_start::apply_joint_warm_start;
use super::wheel::{solve_wheel_drive, solve_wheel_rows, solve_wheel_suspension};

impl crate::phys_solver::solver::Solver {
    /// Solve `joints` in place on `bodies`, in slice order for
    /// `settings().iterations` sweeps, without joint warm starting.
    ///
    /// Joints referencing invalid body indices or two identical bodies are
    /// skipped. `delta_time` scales the drift-correction bias (0 disables it)
    /// and the spring-motor integration.
    pub fn solve_joints(
        &self,
        bodies: &mut [SolverBody],
        joints: &[JointConstraint],
        delta_time: f32,
    ) -> JointSolverStats {
        let mut impulses = vec![JointImpulse::default(); joints.len()];
        let indices: Vec<usize> = (0..joints.len()).collect();
        self.solve_joints_subset_with_impulses(bodies, joints, &indices, &mut impulses, delta_time)
    }

    /// Solve all `joints`, warm starting from (and updating) `impulses`.
    ///
    /// `impulses` is indexed like `joints`; entries carried over from a
    /// previous step are applied before the first sweep (bilateral rows
    /// unconditionally, unilateral rows only while violated). When
    /// [`crate::phys_solver::solver::SolverSettings::warm_starting`] is `false` the incoming impulses are
    /// discarded and the call behaves like [`crate::phys_solver::solver::Solver::solve_joints`].
    pub fn solve_joints_with_impulses(
        &self,
        bodies: &mut [SolverBody],
        joints: &[JointConstraint],
        impulses: &mut [JointImpulse],
        delta_time: f32,
    ) -> JointSolverStats {
        let indices: Vec<usize> = (0..joints.len()).collect();
        self.solve_joints_subset_with_impulses(bodies, joints, &indices, impulses, delta_time)
    }

    /// Solve only the joints listed in `subset`, in ascending index order,
    /// without joint warm starting.
    ///
    /// The world calls this with one constraint island's joints; islands share
    /// no dynamic body, so the impulse sequence is identical to a global sweep.
    pub fn solve_joints_subset(
        &self,
        bodies: &mut [SolverBody],
        joints: &[JointConstraint],
        subset: &[usize],
        delta_time: f32,
    ) -> JointSolverStats {
        let mut impulses = vec![JointImpulse::default(); joints.len()];
        self.solve_joints_subset_with_impulses(bodies, joints, subset, &mut impulses, delta_time)
    }

    /// Solve only the joints listed in `subset`, warm starting from (and
    /// updating) `impulses` (indexed like `joints`).
    pub fn solve_joints_subset_with_impulses(
        &self,
        bodies: &mut [SolverBody],
        joints: &[JointConstraint],
        subset: &[usize],
        impulses: &mut [JointImpulse],
        delta_time: f32,
    ) -> JointSolverStats {
        debug_assert!(delta_time >= 0.0 && delta_time.is_finite());
        debug_assert!(impulses.len() >= joints.len());
        let settings = self.settings();
        let bias_scale = if delta_time > 0.0 {
            settings.baumgarte / delta_time
        } else {
            0.0
        };

        if !settings.warm_starting {
            for &index in subset {
                impulses[index] = JointImpulse::default();
            }
        }

        // Motors are applied once per solve, before the sweeps (see
        // `solve_hinge_motor` / `solve_prismatic_motor`); limits run inside
        // the sweeps like any other constraint row.
        for &index in subset {
            match &joints[index] {
                JointConstraint::Hinge(joint) => {
                    if let Some(motor) = joint.motor {
                        solve_hinge_motor(bodies, joint, motor, delta_time);
                    }
                }
                JointConstraint::Prismatic(joint) => {
                    if let Some(motor) = joint.motor {
                        solve_prismatic_motor(bodies, joint, motor, delta_time);
                    }
                }
                JointConstraint::Wheel(joint) => {
                    solve_wheel_suspension(bodies, joint, delta_time);
                    if let Some(drive) = joint.drive {
                        solve_wheel_drive(bodies, joint, drive);
                    }
                }
                _ => {}
            }
        }

        // Warm start: replay last step's row impulses along the current row
        // axes (unilateral rows only while they are violated).
        if settings.warm_starting {
            for &index in subset {
                apply_joint_warm_start(bodies, &joints[index], &impulses[index].rows);
            }
        }

        for _ in 0..settings.iterations {
            for &index in subset {
                let constraint = joints[index];
                let rows = &mut impulses[index].rows;
                match constraint {
                    JointConstraint::BallAndSocket(joint) => {
                        solve_ball_socket_rows(
                            bodies,
                            &joint,
                            rows,
                            bias_scale,
                            settings.max_recovery_speed,
                        );
                    }
                    JointConstraint::Hinge(joint) => {
                        solve_hinge_rows(
                            bodies,
                            &joint,
                            rows,
                            bias_scale,
                            settings.max_recovery_speed,
                        );
                    }
                    JointConstraint::Fixed(joint) => {
                        solve_fixed_rows(
                            bodies,
                            &joint,
                            rows,
                            bias_scale,
                            settings.max_recovery_speed,
                        );
                    }
                    JointConstraint::Ragdoll(joint) => {
                        solve_ragdoll_rows(
                            bodies,
                            &joint,
                            rows,
                            bias_scale,
                            settings.max_recovery_speed,
                        );
                    }
                    JointConstraint::SixDof(joint) => {
                        solve_six_dof_rows(
                            bodies,
                            &joint,
                            rows,
                            bias_scale,
                            settings.max_recovery_speed,
                        );
                    }
                    JointConstraint::Prismatic(joint) => {
                        solve_prismatic_rows(
                            bodies,
                            &joint,
                            rows,
                            bias_scale,
                            settings.max_recovery_speed,
                        );
                    }
                    JointConstraint::Spring(joint) => {
                        solve_spring_rows(
                            bodies,
                            &joint,
                            rows,
                            bias_scale,
                            settings.max_recovery_speed,
                        );
                    }
                    JointConstraint::PointToPlane(joint) => {
                        solve_point_to_plane_rows(
                            bodies,
                            &joint,
                            rows,
                            bias_scale,
                            settings.max_recovery_speed,
                        );
                    }
                    JointConstraint::Wheel(joint) => {
                        solve_wheel_rows(
                            bodies,
                            &joint,
                            rows,
                            bias_scale,
                            settings.max_recovery_speed,
                        );
                    }
                }
            }
        }

        JointSolverStats {
            joints: joints.len(),
            iterations: settings.iterations,
        }
    }
}
