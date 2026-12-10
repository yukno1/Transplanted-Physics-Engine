//! Compressed integer array
//! (`hknpConnectivityGraph::CompressedIntArray`, runtime-configurable int width).
//!
//! Port of `original/Physics/Source/Physics/Physics/Base/ConnectivityGraph/
//! hknpConnectivityGraph.{h,inl}` (`setBitsAndSize` from
//! `hknpConnectivityGraph.cpp:533-541`). The C++ type stores each integer as
//! 8, 16 or 32 bits depending on the largest value the array must hold, packing
//! values little-endian into 32-bit words.
//!
//! This module stays the standalone container; its consumer is now
//! [`crate::phys_collide::ConnectivityGraph`], which chooses the width per edge
//! list exactly like `hknpConnectivityGraph::initialize`.
//!
//! ```
//! use proton::container::{CompressedIntArray, IntSize};
//! let mut ints = CompressedIntArray::new();
//! ints.set_bits_and_size(IntSize::U16, 10);
//! ints.set(3, 0x1234);
//! assert_eq!(ints.get(3), 0x1234);
//! assert_eq!(ints.size(), 10);
//! ```

/// Width of one stored integer. The discriminant is the number of values that
/// fit into 32 bits (C++ `enum class IntSize : hkUint8`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IntSize {
    /// No width chosen yet (C++ `UNINITIALIZED = 0`).
    #[default]
    Uninitialized = 0,
    /// 8 bits per value; 4 values per word (`UINT8 = 4`).
    U8 = 4,
    /// 16 bits per value; 2 values per word (`UINT16 = 2`).
    U16 = 2,
    /// 32 bits per value; 1 value per word (`UINT32 = 1`).
    U32 = 1,
}

impl IntSize {
    /// `getIntSizeFromValue`: the narrowest width that holds `value`.
    ///
    /// ```
    /// use proton::container::IntSize;
    /// assert_eq!(IntSize::from_value(0xff), IntSize::U8);
    /// assert_eq!(IntSize::from_value(0xffff), IntSize::U16);
    /// assert_eq!(IntSize::from_value(0x1_0000), IntSize::U32);
    /// ```
    pub fn from_value(value: u32) -> IntSize {
        if value > 0xffff {
            IntSize::U32
        } else if value > 0xff {
            IntSize::U16
        } else {
            IntSize::U8
        }
    }

    /// Values packed per 32-bit word (`UNINITIALIZED` behaves like `U8`).
    #[inline]
    pub fn values_per_word(self) -> usize {
        match self {
            IntSize::U32 => 1,
            IntSize::U16 => 2,
            IntSize::U8 | IntSize::Uninitialized => 4,
        }
    }

    /// Bits per stored value.
    #[inline]
    pub fn bits(self) -> u32 {
        match self {
            IntSize::U32 => 32,
            IntSize::U16 => 16,
            IntSize::U8 | IntSize::Uninitialized => 8,
        }
    }
}

/// Runtime-compressed array of `u32` values (`CompressedIntArray`).
///
/// The storage is a `Vec<u32>` of packed words; the C++ `hkRelArray` relative
/// pointer is replaced by the owned vector. Values are packed little-endian:
/// index `i` lives in word `i / values_per_word` at bit offset
/// `bits * (i % values_per_word)`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CompressedIntArray {
    storage: Vec<u32>,
    int_size: IntSize,
    size: usize,
}

impl CompressedIntArray {
    /// Empty, uninitialised array (`CompressedIntArray()`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            storage: Vec::new(),
            int_size: IntSize::Uninitialized,
            size: 0,
        }
    }

    /// Initialise the array with `size` slots and the given element width
    /// (`setBitsAndSize`): `storageRequired = ((size - 1) >> (width / 2)) + 1`.
    ///
    /// The storage is zero-filled; values must be written with [`Self::set`]
    /// before [`Self::get`] returns them.
    pub fn set_bits_and_size(&mut self, int_size: IntSize, size: usize) {
        let shift = (int_size as u32) >> 1;
        let words = if size == 0 {
            0
        } else {
            ((size - 1) >> shift) + 1
        };
        self.int_size = int_size;
        self.size = size;
        self.storage = vec![0; words];
    }

    /// Reset to the empty uninitialised state (`clear`).
    pub fn clear(&mut self) {
        self.storage.clear();
        self.size = 0;
        self.int_size = IntSize::Uninitialized;
    }

    /// Number of stored integers (`getSize`).
    #[inline]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Width of each stored integer.
    #[inline]
    pub const fn int_size(&self) -> IntSize {
        self.int_size
    }

    /// Raw packed storage words (`getStorage`).
    #[inline]
    pub fn storage(&self) -> &[u32] {
        &self.storage
    }

    /// Number of packed storage words.
    #[inline]
    pub fn storage_len(&self) -> usize {
        self.storage.len()
    }

    /// `getIntSizeFromValue`: narrowest width that holds `value`.
    #[inline]
    pub fn get_int_size_from_value(value: u32) -> IntSize {
        IntSize::from_value(value)
    }

    /// Read the value at `index` (`get`).
    ///
    /// # Panics
    ///
    /// Panics when `index >= size` (the C++ build asserts the same range).
    #[inline]
    pub fn get(&self, index: usize) -> u32 {
        assert!(
            index < self.size,
            "CompressedIntArray index {index} out of range (size {})",
            self.size
        );
        let bits = self.int_size.bits();
        let per_word = self.int_size.values_per_word();
        let word = self.storage[index / per_word];
        let shift = bits * (index % per_word) as u32;
        (word >> shift) & (u32::MAX >> (32 - bits))
    }

    /// Write `value` at `index` (`set`).
    ///
    /// In debug builds the value must fit into the configured width; release
    /// builds truncate exactly like the C++ `static_cast`.
    ///
    /// # Panics
    ///
    /// Panics when `index >= size`.
    #[inline]
    pub fn set(&mut self, index: usize, value: u32) {
        assert!(
            index < self.size,
            "CompressedIntArray index {index} out of range (size {})",
            self.size
        );
        let bits = self.int_size.bits();
        debug_assert!(
            bits == 32 || value <= (u32::MAX >> (32 - bits)),
            "value {value:#x} does not fit into {} bits",
            bits
        );
        let per_word = self.int_size.values_per_word();
        let shift = bits * (index % per_word) as u32;
        let mask = (u32::MAX >> (32 - bits)) << shift;
        let word = &mut self.storage[index / per_word];
        *word = (*word & !mask) | ((value << shift) & mask);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int_size_from_value_boundaries() {
        assert_eq!(IntSize::from_value(0), IntSize::U8);
        assert_eq!(IntSize::from_value(0xff), IntSize::U8);
        assert_eq!(IntSize::from_value(0x1_00), IntSize::U16);
        assert_eq!(IntSize::from_value(0xffff), IntSize::U16);
        assert_eq!(IntSize::from_value(0x1_0000), IntSize::U32);
        assert_eq!(IntSize::from_value(u32::MAX), IntSize::U32);
    }

    #[test]
    fn packed_storage_word_counts() {
        let mut ints = CompressedIntArray::new();
        ints.set_bits_and_size(IntSize::U8, 20);
        assert_eq!(ints.storage_len(), 5);
        assert_eq!(ints.size(), 20);

        ints.set_bits_and_size(IntSize::U16, 20);
        assert_eq!(ints.storage_len(), 10);

        ints.set_bits_and_size(IntSize::U32, 20);
        assert_eq!(ints.storage_len(), 20);

        ints.set_bits_and_size(IntSize::U8, 0);
        assert_eq!(ints.storage_len(), 0);
        assert_eq!(ints.size(), 0);
    }

    #[test]
    fn clear_resets_state() {
        let mut ints = CompressedIntArray::new();
        ints.set_bits_and_size(IntSize::U8, 4);
        ints.set(0, 1);
        ints.clear();
        assert_eq!(ints.size(), 0);
        assert_eq!(ints.int_size(), IntSize::Uninitialized);
        assert!(ints.storage().is_empty());
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn get_out_of_range_panics() {
        let ints = CompressedIntArray::new();
        let _ = ints.get(0);
    }
}
