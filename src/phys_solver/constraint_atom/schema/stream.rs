//! The schema stream the builders write into (`hknpJacobianSchema` buffer).
//!
//! A constraint's Jacobian is a flat, 16-byte-aligned array of schema structs.
//! The stream owns that buffer and hands out `&mut T` views into it, so a
//! builder can write a schema and then read it back (the SDK does the same
//! through `hknpJacobianSchema::getNext()`).
//!
//! The buffer is a `Vec<u128>`: `u128` is 16-aligned on the supported targets,
//! which is what every schema's `align(16)` requires. Appends stay 16-aligned
//! because every schema size in [`SCHEMA_SIZE`](super::SCHEMA_SIZE) is a
//! multiple of 16.

use core::mem::size_of;

use super::{JacobianSchema, SchemaType};

/// The buffer is `Vec<u128>` for its 16-byte alignment; on a target where
/// `u128` is only 8-aligned the `align(16)` schema views below would be
/// misaligned, so fail the build instead.
const _: () = assert!(core::mem::align_of::<u128>() >= 16);

/// A 16-byte-aligned, append-only schema buffer.
#[derive(Clone, Debug, Default)]
pub struct SchemaStream {
    words: Vec<u128>,
}

impl SchemaStream {
    pub fn new() -> Self {
        Self::default()
    }

    /// Bytes written so far.
    pub fn len(&self) -> usize {
        self.words.len() * 16
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    pub fn clear(&mut self) {
        self.words.clear();
    }

    /// Appends `schema` and returns its byte offset.
    pub fn push<T: JacobianSchema + Copy>(&mut self, schema: &T) -> usize {
        let offset = self.len();
        // SAFETY: `T` is a schema struct (all `#[repr(C)]`, no padding holes
        // that matter) and `size_of::<T>()` is a multiple of 16.
        let bytes =
            unsafe { core::slice::from_raw_parts(schema as *const T as *const u8, size_of::<T>()) };
        self.push_bytes(bytes);
        offset
    }

    /// Appends the 16-byte `End` terminator (the SDK has no `End` struct, only
    /// the type byte and a size of 16).
    pub fn push_end(&mut self) -> usize {
        let offset = self.len();
        self.push_bytes(&[
            SchemaType::End as u8,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]);
        offset
    }

    fn push_bytes(&mut self, bytes: &[u8]) {
        assert_eq!(bytes.len() % 16, 0, "schema streams are 16-byte blocks");
        let base = self.words.len();
        self.words.resize(base + bytes.len() / 16, 0);
        for (i, chunk) in bytes.chunks_exact(16).enumerate() {
            let mut word = [0u8; 16];
            word.copy_from_slice(chunk);
            self.words[base + i] = u128::from_ne_bytes(word);
        }
    }

    /// A mutable view of the schema at `offset`.
    pub fn get_mut<T: JacobianSchema + Copy>(&mut self, offset: usize) -> &mut T {
        assert_eq!(offset % 16, 0, "schema views must be 16-aligned");
        let end = offset
            .checked_add(size_of::<T>())
            .expect("schema view overflows the stream");
        assert!(end <= self.len(), "schema view is out of bounds");
        // SAFETY: the buffer is 16-aligned (`u128`), `offset` is a multiple of
        // 16, and the caller only creates a view for a schema it just pushed.
        unsafe { &mut *(self.words.as_mut_ptr().add(offset / 16) as *mut T) }
    }

    /// A shared view of the schema at `offset`.
    pub fn get<T: JacobianSchema + Copy>(&self, offset: usize) -> &T {
        assert_eq!(offset % 16, 0, "schema views must be 16-aligned");
        let end = offset
            .checked_add(size_of::<T>())
            .expect("schema view overflows the stream");
        assert!(end <= self.len(), "schema view is out of bounds");
        // SAFETY: as in `get_mut`.
        unsafe { &*(self.words.as_ptr().add(offset / 16) as *const T) }
    }

    /// Reads the schema type byte at `offset`.
    pub fn schema_type_at(&self, offset: usize) -> SchemaType {
        assert_eq!(offset % 16, 0, "schema views must be 16-aligned");
        assert!(offset < self.len(), "schema view is out of bounds");
        let word = self.words[offset / 16].to_ne_bytes();
        let byte = word[0];
        SchemaType::from_stored(byte).unwrap_or_else(|| panic!("invalid schema type byte {byte}"))
    }

    /// A mutable view of the last `T` pushed.
    pub fn last_mut<T: JacobianSchema + Copy>(&mut self) -> &mut T {
        let offset = self
            .len()
            .checked_sub(size_of::<T>())
            .expect("stream is shorter than the schema");
        self.get_mut(offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phys_solver::constraint_atom::schema::{
        GotoSchema, HEADER_BLOCK_SIZE, HeaderSchema, JacobianHeaderSchema,
    };

    #[test]
    fn push_is_16_aligned_and_reads_back() {
        let mut stream = SchemaStream::new();
        let mut header = HeaderSchema::default();
        header.init_header(3, 4, Default::default(), 32);

        let at = stream.push(&header);
        assert_eq!(at, 0);
        assert_eq!(stream.len(), 32);
        assert_eq!(stream.get::<HeaderSchema>(0).body_a_index, 3);
        assert_eq!(stream.last_mut::<HeaderSchema>().body_b_index, 4);

        let at2 = stream.push(&GotoSchema::default());
        assert_eq!(at2, 32);
        assert_eq!(stream.len(), 48);
        stream.last_mut::<GotoSchema>().init_goto(-16);
        assert_eq!(stream.get::<GotoSchema>(32).offset, -16);
    }

    #[test]
    fn end_terminator_is_one_block() {
        let mut stream = SchemaStream::new();
        let at = stream.push_end();
        assert_eq!(at, 0);
        assert_eq!(stream.len(), 16);
        assert_eq!(stream.get::<GotoSchema>(0).get_type(), SchemaType::End);
    }

    #[test]
    #[should_panic(expected = "invalid schema type byte 255")]
    fn corrupt_type_byte_panics_explicitly() {
        let mut stream = SchemaStream::new();
        stream.push_end();
        // Overwrite the first (type) byte with an out-of-range 255. `words` is
        // the raw buffer; `from_ne_bytes` keeps the corruption at the type byte.
        let mut word = [0u8; 16];
        word[0] = 255;
        stream.words[0] = u128::from_ne_bytes(word);
        stream.schema_type_at(0);
    }

    #[test]
    fn clear_resets_the_stream() {
        let mut stream = SchemaStream::new();
        stream.push_end();
        stream.clear();
        assert!(stream.is_empty());
        assert_eq!(stream.len(), 0);
    }

    #[test]
    fn jacobian_header_pushes_48_bytes_and_type_reads_back() {
        let mut stream = SchemaStream::new();
        let mut header = JacobianHeaderSchema::default();
        header.init_header(1, 2, 3, 4, 5, 6, Default::default(), 32, 0);
        let at = stream.push(&header);
        assert_eq!(at, 0);
        assert_eq!(stream.len(), HEADER_BLOCK_SIZE);
        assert_eq!(stream.len(), 48);
        assert_eq!(stream.schema_type_at(0), SchemaType::Header);
        assert_eq!(stream.get::<JacobianHeaderSchema>(0).body_a_solver_index, 1);
    }
}
