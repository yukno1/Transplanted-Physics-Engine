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

/// `hknpJacobianHeaderSchema` — the real solver-side header (`p4`), 48 bytes on
/// x86_64. Unlike [`HeaderSchema`] (the 32-byte deprecated layout used by the
/// schema-size table), the solver reads and writes this block at the start of
/// every constraint's Jacobian stream.
///
/// Layout: type/striding/flags/typeBig @0..4, body A/B solver indices (u32)
/// @4..12, cell indices + sizeDiv16 + numTemps @12..16, constraint index
/// @16..20, padding @20..24, solver-results pointer @24..32, header flags @32,
/// padding @33..40, group/immediate union @40..48 (`repr(C, align(16))`).
pub const HEADER_BLOCK_SIZE: usize = core::mem::size_of::<JacobianHeaderSchema>();
const _: () = assert!(HEADER_BLOCK_SIZE == 48);

/// `hknpJacobianHeaderSchema::ConstraintHeaderBits`.
pub const HEADER_NONE: u8 = 0;
/// Beginning of a constraint group.
pub const HEADER_GROUP_BEGINNING: u8 = 1;
/// End of a constraint group.
pub const HEADER_GROUP_END: u8 = 2;
/// Group is solved by the group direct solver (P7).
pub const HEADER_GROUP_SOLVED_DIRECTLY: u8 = 4;
/// The link is flipped (body A/B streams swapped).
pub const HEADER_IS_LINK_FLIPPED: u8 = 8;

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JacobianHeaderSchema {
    pub type_little_endian: u8,
    pub solver_result_striding: u8,
    pub flags: u8,
    pub type_big_endian: u8,
    pub body_a_solver_index: u32,
    pub body_b_solver_index: u32,
    pub cell_index_a: u8,
    pub cell_index_b: u8,
    pub schema_size_div16: u8,
    pub num_temps: u8,
    pub constraint_index: u32,
    pub _pad0: u32,
    /// `m_solverResult` — layout-only pointer to the export buffer; the Rust
    /// solver resolves results through the owning instance instead of dereferencing it.
    pub solver_result: PtrSlot,
    pub header_flags: u8,
    pub _pad1: [u8; 7],
    /// `GroupDirectSolverOrOtherData` union: immediate id (u16) + micro-step
    /// multiplier (u8) or the group direct-solver pointer (P7).
    pub union_data: [u8; 8],
}

impl Default for JacobianHeaderSchema {
    fn default() -> Self {
        Self {
            type_little_endian: 0,
            solver_result_striding: 0,
            flags: 0,
            type_big_endian: 0,
            body_a_solver_index: 0,
            body_b_solver_index: 0,
            cell_index_a: 0,
            cell_index_b: 0,
            schema_size_div16: 0,
            num_temps: 0,
            constraint_index: 0,
            _pad0: 0,
            solver_result: PtrSlot(0),
            header_flags: HEADER_NONE,
            _pad1: [0; 7],
            union_data: [0; 8],
        }
    }
}

impl JacobianHeaderSchema {
    /// `hknpJacobianHeaderSchema::initHeader`. Writes the type first (it shares
    /// the first word with striding/flags), then the remaining fields.
    #[allow(clippy::too_many_arguments)]
    pub fn init_header(
        &mut self,
        body_a_solver_index: u32,
        body_b_solver_index: u32,
        cell_index_a: u8,
        cell_index_b: u8,
        num_temps: u8,
        constraint_index: u32,
        solver_result: PtrSlot,
        solver_result_striding: u8,
        flags: u8,
    ) {
        self.set_type(SchemaType::Header);
        self.solver_result_striding = solver_result_striding;
        self.flags = flags;
        self.body_a_solver_index = body_a_solver_index;
        self.body_b_solver_index = body_b_solver_index;
        self.cell_index_a = cell_index_a;
        self.cell_index_b = cell_index_b;
        self.num_temps = num_temps;
        self.constraint_index = constraint_index;
        self.solver_result = solver_result;
        self.header_flags = HEADER_NONE;
        self.union_data = [0; 8];
    }

    pub fn get_micro_step_multiplier(&self) -> u8 {
        self.union_data[2]
    }

    pub fn set_micro_step_multiplier(&mut self, value: u8) {
        self.union_data[2] = value;
    }

    pub fn get_immediate_constraint_id(&self) -> u16 {
        u16::from_ne_bytes([self.union_data[0], self.union_data[1]])
    }

    pub fn set_immediate_constraint_id(&mut self, id: u16) {
        let bytes = id.to_ne_bytes();
        self.union_data[0] = bytes[0];
        self.union_data[1] = bytes[1];
    }

    pub fn is_link_flipped(&self) -> bool {
        self.header_flags & HEADER_IS_LINK_FLIPPED != 0
    }

    pub fn set_is_link_flipped(&mut self, flipped: bool) {
        if flipped {
            self.header_flags |= HEADER_IS_LINK_FLIPPED;
        } else {
            self.header_flags &= !HEADER_IS_LINK_FLIPPED;
        }
    }
}

impl JacobianSchema for JacobianHeaderSchema {
    const TYPE: SchemaType = SchemaType::Header;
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

    #[test]
    fn jacobian_header_layout_matches_sdk() {
        use core::mem::offset_of;
        assert_eq!(
            (
                size_of::<JacobianHeaderSchema>(),
                align_of::<JacobianHeaderSchema>()
            ),
            (48, 16)
        );
        assert_eq!(HEADER_BLOCK_SIZE, 48);
        assert_eq!(offset_of!(JacobianHeaderSchema, type_little_endian), 0);
        assert_eq!(offset_of!(JacobianHeaderSchema, solver_result_striding), 1);
        assert_eq!(offset_of!(JacobianHeaderSchema, flags), 2);
        assert_eq!(offset_of!(JacobianHeaderSchema, type_big_endian), 3);
        assert_eq!(offset_of!(JacobianHeaderSchema, body_a_solver_index), 4);
        assert_eq!(offset_of!(JacobianHeaderSchema, body_b_solver_index), 8);
        assert_eq!(offset_of!(JacobianHeaderSchema, cell_index_a), 12);
        assert_eq!(offset_of!(JacobianHeaderSchema, cell_index_b), 13);
        assert_eq!(offset_of!(JacobianHeaderSchema, schema_size_div16), 14);
        assert_eq!(offset_of!(JacobianHeaderSchema, num_temps), 15);
        assert_eq!(offset_of!(JacobianHeaderSchema, constraint_index), 16);
        assert_eq!(offset_of!(JacobianHeaderSchema, solver_result), 24);
        assert_eq!(offset_of!(JacobianHeaderSchema, header_flags), 32);
        assert_eq!(offset_of!(JacobianHeaderSchema, union_data), 40);
    }

    #[test]
    fn jacobian_header_init_sets_fields_and_type() {
        assert_eq!(
            (
                HEADER_NONE,
                HEADER_GROUP_BEGINNING,
                HEADER_GROUP_END,
                HEADER_GROUP_SOLVED_DIRECTLY,
                HEADER_IS_LINK_FLIPPED
            ),
            (0, 1, 2, 4, 8)
        );

        let mut h = JacobianHeaderSchema::default();
        h.init_header(7, 9, 3, 4, 5, 11, PtrSlot(0x1000), 32, 0x20);
        assert_eq!(h.get_type(), SchemaType::Header);
        assert_eq!(h.solver_result_striding, 32);
        assert_eq!(h.flags, 0x20);
        assert_eq!(h.body_a_solver_index, 7);
        assert_eq!(h.body_b_solver_index, 9);
        assert_eq!(h.cell_index_a, 3);
        assert_eq!(h.cell_index_b, 4);
        assert_eq!(h.num_temps, 5);
        assert_eq!(h.constraint_index, 11);
        assert_eq!(h.solver_result, PtrSlot(0x1000));
        assert_eq!(h.header_flags, HEADER_NONE);
    }

    #[test]
    fn jacobian_header_union_and_flip_accessors() {
        let mut h = JacobianHeaderSchema::default();
        assert!(!h.is_link_flipped());
        h.set_is_link_flipped(true);
        assert!(h.is_link_flipped());
        assert_eq!(h.header_flags, HEADER_IS_LINK_FLIPPED);
        h.set_is_link_flipped(false);
        assert_eq!(h.header_flags, HEADER_NONE);

        h.set_immediate_constraint_id(0x1234);
        assert_eq!(h.get_immediate_constraint_id(), 0x1234);
        assert_eq!(&h.union_data[..2], &0x1234u16.to_ne_bytes());

        h.set_micro_step_multiplier(3);
        assert_eq!(h.get_micro_step_multiplier(), 3);
        assert_eq!(h.get_immediate_constraint_id(), 0x1234);
    }
}
