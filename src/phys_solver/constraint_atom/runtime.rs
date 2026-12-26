//! Owned per-constraint runtime buffer (`hknpConstraintRuntime` + family payload).
//!
//! The SDK allocates the runtime bytes once per constraint (`hknpConstraint::
//! allocateRuntime`) and the builders mutate them through
//! [`InstanceRuntime`](crate::phys_solver::constraint_atom::InstanceRuntime).
//! Here [`AtomRuntime`] owns the same bytes; the P3 builders receive a
//! [`InstanceRuntime`] view over them and the solver's export phase writes the
//! solver-results slots back in place.
//!
//! `Cell<u8>` storage is intentional: the P3 builders read and update motor
//! caches through a shared `&BuildInput`, and the export happens after the
//! schema walk while the body streams are still borrowed.

use core::cell::Cell;

use crate::phys_solver::constraint_atom::build::InstanceRuntime;
use crate::phys_solver::constraint_atom::data::SolverResults;

/// The bytes of one constraint's runtime, owned by its [`ConstraintInstance`]
/// ([`super::instance::ConstraintInstance`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AtomRuntime {
    bytes: Vec<Cell<u8>>,
}

impl AtomRuntime {
    /// Allocates a zeroed runtime buffer of `size` bytes (an empty buffer is
    /// valid for non-exportable constraints). Sizes come straight from
    /// `RuntimeInfo::size_of_external_runtime`, i.e. `sizeof(Runtime)`.
    pub fn zeroed(size: usize) -> Self {
        Self {
            bytes: (0..size).map(|_| Cell::new(0)).collect(),
        }
    }

    /// `hknpConstraint::allocateRuntime` — reallocates (zeroing) only when the
    /// size changes; a same-size call keeps the existing bytes. `reset` is the
    /// explicit zeroing call.
    pub fn resize_zeroed(&mut self, size: usize) {
        if self.bytes.len() != size {
            self.bytes = (0..size).map(|_| Cell::new(0)).collect();
        }
    }

    /// `resetRuntime()` — zero the bytes without changing the size.
    pub fn reset(&mut self) {
        for byte in &mut self.bytes {
            byte.set(0);
        }
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// A builder/solver view over the owned bytes.
    pub fn view(&self) -> InstanceRuntime<'_> {
        InstanceRuntime::new(&self.bytes)
    }

    /// Mutable raw byte access for tests and result export.
    pub fn cells(&self) -> &[Cell<u8>] {
        &self.bytes
    }

    /// Snapshot bytes for deterministic equality assertions.
    pub fn snapshot(&self) -> Vec<u8> {
        self.bytes.iter().map(Cell::get).collect()
    }

    /// `hknpSolverResults` at `index`, if the buffer covers it.
    pub fn solver_results(&self, index: usize) -> Option<SolverResults> {
        self.view().solver_results(index)
    }

    /// Writes one `hknpSolverResults` slot (`set_solver_results`).
    pub fn set_solver_results(&self, index: usize, results: SolverResults) {
        self.view().set_solver_results(index, results);
    }

    pub fn read_f32(&self, offset: usize) -> f32 {
        self.view().read_f32(offset)
    }

    pub fn write_f32(&self, offset: usize, value: f32) {
        self.view().write_f32(offset, value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeroed_buffer_views_null_results() {
        let runtime = AtomRuntime::zeroed(48);
        assert_eq!(runtime.len(), 48);
        assert_eq!(runtime.solver_results(0).unwrap(), SolverResults::default());
        assert!(runtime.solver_results(6).is_none());
    }

    #[test]
    fn resize_matches_allocate_runtime_semantics() {
        let mut runtime = AtomRuntime::zeroed(8);
        runtime.write_f32(0, 3.5);
        // Same size: `allocateRuntime` keeps the bytes.
        runtime.resize_zeroed(8);
        assert_eq!(runtime.read_f32(0), 3.5);
        // Size change: freshly allocated and zeroed.
        runtime.resize_zeroed(16);
        assert_eq!(runtime.len(), 16);
        assert!(runtime.snapshot().iter().all(|&b| b == 0));
    }

    #[test]
    fn one_byte_runtime_has_no_result_slots() {
        // Wheel-friction's empty `Runtime` is 1 byte with 0 solver results.
        let runtime = AtomRuntime::zeroed(1);
        assert!(runtime.solver_results(0).is_none());
    }

    #[test]
    fn set_results_roundtrip_and_reset() {
        let mut runtime = AtomRuntime::zeroed(64);
        runtime.set_solver_results(
            2,
            SolverResults {
                impulse_applied: 1.5,
                internal_solver_data: -2.5,
            },
        );
        assert_eq!(
            runtime.solver_results(2).unwrap(),
            SolverResults {
                impulse_applied: 1.5,
                internal_solver_data: -2.5
            }
        );
        runtime.reset();
        assert_eq!(runtime.solver_results(2).unwrap(), SolverResults::default());
        assert!(runtime.snapshot().iter().all(|&b| b == 0));
    }
}
