//! Header and goto control schemas (`hknpJacobianHeaderSchema.h`).
//!
//! The header is the first schema of every constraint's stream: it names the
//! two solver bodies and points at the solver-results slot. `Goto` is the
//! unconditional-branch control schema. See [`crate::phys_solver::constraint_atom::schema`]
//! for the layout contract (16-byte alignment, type-in-first-byte).

use super::{JacobianSchema, SchemaType};
use crate::phys_solver::constraint_atom::atom::PtrSlot;

/// `hknpJacobianHeaderSchemaDeprecated` — 32 bytes on x86_64.
///
/// The C++ puts the type byte inside `m_padding0` (little-endian offset 0), so
/// `set_type` (the epsilon-trick variant) is used by `init_header`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct HeaderSchema {
    /// Type byte lives in the least-significant byte (little-endian).
    pub padding0: u8,
    /// `m_solverResultStriding` — how far to stride between solver results.
    pub solver_result_striding: u8,
    /// Big-endian type storage slot; unused on little-endian targets.
    pub padding1: u16,
    /// Index of body A in the accumulator buffer.
    pub body_a_index: u16,
    /// Index of body B in the accumulator buffer.
    pub body_b_index: u16,
    /// `m_solverResultInMainMemory` — pointer to the solver-results slot.
    pub solver_result_in_main_memory: PtrSlot,
    pub padding3: u32,
    pub padding4: u32,
}

impl HeaderSchema {
    /// `hknpJacobianHeaderSchemaDeprecated::initHeader`.
    pub fn init_header(
        &mut self,
        body_a_index: u16,
        body_b_index: u16,
        solver_result: PtrSlot,
        solver_result_striding: u8,
    ) {
        self.body_a_index = body_a_index;
        self.body_b_index = body_b_index;
        self.solver_result_in_main_memory = solver_result;
        // NOTE: the SDK assigns `m_solverResultStriding` *after* setting the
        // type, because `set_type` mutates the first word.
        self.set_type(SchemaType::Header);
        self.solver_result_striding = solver_result_striding;
    }
}

impl JacobianSchema for HeaderSchema {
    const TYPE: SchemaType = SchemaType::Header;
}

/// `hknpJacobianGotoSchema` — 16 bytes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct GotoSchema {
    /// Type byte lives in the least-significant byte.
    pub padding0: u32,
    pub padding1: u32,
    /// Signed byte offset from this schema to its destination.
    pub offset: i64,
}

impl GotoSchema {
    /// `initGoto` — sets the destination byte offset relative to `self`.
    pub fn init_goto(&mut self, destination_offset: i64) {
        self.offset = destination_offset;
        self.set_type(SchemaType::Goto);
    }
}

impl JacobianSchema for GotoSchema {
    const TYPE: SchemaType = SchemaType::Goto;
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn header_and_goto_layouts_match_sdk() {
        assert_eq!(
            (size_of::<HeaderSchema>(), align_of::<HeaderSchema>()),
            (32, 16)
        );
        assert_eq!(
            (size_of::<GotoSchema>(), align_of::<GotoSchema>()),
            (16, 16)
        );
    }

    #[test]
    fn header_init_sets_fields_and_type() {
        let mut h = HeaderSchema::default();
        let sr = PtrSlot(0xdead_beef);
        h.init_header(1, 2, sr, 32);
        assert_eq!(h.body_a_index, 1);
        assert_eq!(h.body_b_index, 2);
        assert_eq!(h.solver_result_in_main_memory, sr);
        assert_eq!(h.solver_result_striding, 32);
        assert_eq!(h.get_type(), SchemaType::Header);
    }

    #[test]
    fn goto_init_sets_offset_and_type() {
        let mut g = GotoSchema::default();
        g.init_goto(-48);
        assert_eq!(g.offset, -48);
        assert_eq!(g.get_type(), SchemaType::Goto);
    }
}
