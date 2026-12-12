//! Per-step solver settings for the atom Jacobian pipeline.
//!
//! Ports the time-step / stiffness factorisation the constraint atoms consume,
//! mirroring `hknpSolverInfo` (the solver-level constants) and
//! `hknpConstraintQueryStepInfo::set()` / `hknpConstraintQueryIn` (the per-step
//! values derived from them) in `original/.../Dynamics/Solver/`.
//!
//! The atom solver is driven by an explicit `tau`/`damping`/rhs-factor model,
//! *not* by the row solver's Baumgarte factor, so this carries its own settings
//! (the plan's §4.3 `AtomSolverSettings`). Until the world wires these in
//! (P5), nothing outside this module constructs them.

/// Solver-level constants consumed by the atom pipeline — a faithful subset of
/// `hknpSolverInfo`. The world derives these from `WorldCinfo`
/// (`solver_tau` / `solver_damp`), which the row solver never used.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtomSolverInfo {
    /// `hknpSolverInfo::m_tau` — constraint Baumgarte-like recovery factor.
    pub tau: f32,
    /// `hknpSolverInfo::m_damping` — constraint damping.
    pub damping: f32,
    /// `hknpSolverInfo::m_deltaTime` — frame (sub-step) delta time.
    pub delta_time: f32,
    /// `hknpSolverInfo::m_invDeltaTime` — 1 / `delta_time`.
    pub inv_delta_time: f32,
    /// `hknpSolverInfo::m_invNumSteps` — 1 / number of sub-steps.
    pub inv_num_steps: f32,
    /// `hknpSolverInfo::m_invNumMicroSteps` — 1 / number of micro-steps.
    pub inv_num_micro_steps: f32,
    /// `hknpSolverInfo::m_tauDivDamp` — precomputed `tau / damping`.
    pub tau_div_damp: f32,
    /// `hknpSolverInfo::m_frictionTauDivDamp` — friction `tau / damping`.
    pub friction_tau_div_damp: f32,
}

/// Per-step, per-constraint solver settings derived from [`AtomSolverInfo`]
/// and the frame step info.
///
/// Faithful port of `hknpConstraintQueryStepInfo` (the 9 time/factor fields)
/// merged with the `m_tau` / `m_damping` that the C++ keeps in the derived
/// `hknpConstraintQueryIn`; the plan's §4.3 folds both into one settings block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtomSolverSettings {
    /// `m_subStepDeltaTime` — delta time of one solver sub-step.
    pub sub_step_delta_time: f32,
    /// `m_microStepDeltaTime` — delta time of one micro-step.
    pub micro_step_delta_time: f32,
    /// `m_subStepInvDeltaTime` — 1 / `sub_step_delta_time`.
    pub sub_step_inv_delta_time: f32,
    /// `m_frameDeltaTime` — full frame delta time.
    pub frame_delta_time: f32,
    /// `m_frameInvDeltaTime` — 1 / `frame_delta_time`.
    pub frame_inv_delta_time: f32,
    /// `m_invNumSteps` — 1 / number of sub-steps.
    pub inv_num_steps: f32,
    /// `m_invNumStepsTimesMicroSteps` — `1 / (numSubsteps * numMicroSteps)`.
    pub inv_num_steps_times_micro_steps: f32,
    /// `m_tau` — current global solver recovery factor.
    pub tau: f32,
    /// `m_damping` — current global solver damping.
    pub damping: f32,
    /// `m_rhsFactor` — factor every position/RHS term is multiplied by.
    pub rhs_factor: f32,
    /// `m_frictionRhsFactor` — RHS factor used for friction rows.
    pub friction_rhs_factor: f32,
}

impl AtomSolverSettings {
    /// Derivations of `hknpConstraintQueryStepInfo::set(si, stepInfo)`, applying
    /// the same arithmetic in the same order as the SDK.
    pub fn from_solver_info(
        si: &AtomSolverInfo,
        frame_delta_time: f32,
        frame_inv_delta_time: f32,
    ) -> Self {
        Self {
            sub_step_delta_time: si.delta_time,
            micro_step_delta_time: si.delta_time * si.inv_num_micro_steps,
            sub_step_inv_delta_time: si.inv_delta_time,
            frame_delta_time,
            frame_inv_delta_time,
            inv_num_steps: si.inv_num_steps,
            inv_num_steps_times_micro_steps: si.inv_num_steps * si.inv_num_micro_steps,
            tau: si.tau,
            damping: si.damping,
            rhs_factor: si.tau_div_damp * si.inv_delta_time,
            friction_rhs_factor: si.friction_tau_div_damp * si.inv_delta_time,
        }
    }

    /// `hknpConstraintQueryIn::scaleStrength` — scales impulse strength. Note the
    /// RHS factor is deliberately *not* scaled: it is already `tau / (damping·dt)`.
    pub fn scale_strength(&mut self, strength_factor: f32) {
        self.damping *= strength_factor;
        self.tau *= strength_factor;
    }

    /// `hknpConstraintQueryIn::restoreStrength` — restores the two values that
    /// affect applied impulses from `source`.
    pub fn restore_strength(&mut self, source: &AtomSolverSettings) {
        self.damping = source.damping;
        self.tau = source.tau;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derives_step_factors_like_sdk_set() {
        // Values chosen so every product is exact in f32.
        let si = AtomSolverInfo {
            tau: 0.8,
            damping: 0.9,
            delta_time: 1.0 / 60.0,
            inv_delta_time: 60.0,
            inv_num_steps: 0.25,
            inv_num_micro_steps: 0.5,
            tau_div_damp: 0.8 / 0.9,
            friction_tau_div_damp: 0.7 / 0.9,
        };
        let s = AtomSolverSettings::from_solver_info(&si, 1.0 / 30.0, 30.0);

        assert_eq!(s.sub_step_delta_time, 1.0 / 60.0);
        assert_eq!(s.micro_step_delta_time, (1.0 / 60.0) * 0.5);
        assert_eq!(s.sub_step_inv_delta_time, 60.0);
        assert_eq!(s.frame_delta_time, 1.0 / 30.0);
        assert_eq!(s.frame_inv_delta_time, 30.0);
        assert_eq!(s.inv_num_steps, 0.25);
        assert_eq!(s.inv_num_steps_times_micro_steps, 0.25 * 0.5);
        assert_eq!(s.tau, 0.8);
        assert_eq!(s.damping, 0.9);
        // rhs = tauDivDamp * invDeltaTime
        assert_eq!(s.rhs_factor, (0.8 / 0.9) * 60.0);
        assert_eq!(s.friction_rhs_factor, (0.7 / 0.9) * 60.0);
    }

    #[test]
    fn scale_and_restore_strength() {
        let si = AtomSolverInfo {
            tau: 0.8,
            damping: 0.9,
            delta_time: 1.0 / 60.0,
            inv_delta_time: 60.0,
            inv_num_steps: 0.5,
            inv_num_micro_steps: 0.5,
            tau_div_damp: 0.5,
            friction_tau_div_damp: 0.6,
        };
        let mut s = AtomSolverSettings::from_solver_info(&si, 1.0 / 60.0, 60.0);
        let rhs_before = s.rhs_factor;

        s.scale_strength(2.0);
        assert_eq!(s.damping, 1.8);
        assert_eq!(s.tau, 1.6);
        assert_eq!(
            s.rhs_factor, rhs_before,
            "rhs is tau/(damping·dt), not scaled"
        );

        let original = AtomSolverSettings::from_solver_info(&si, 1.0 / 60.0, 60.0);
        s.restore_strength(&original);
        assert_eq!(s.tau, original.tau);
        assert_eq!(s.damping, original.damping);
    }
}
