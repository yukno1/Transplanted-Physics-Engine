//! Fixed-size bit set (`hkBitField` / `hkRelOffsetBitField` subset).
//!
//! Port of the range-offset bit field used by
//! `original/Common/Source/Common/Base/Container/BitField/hkBitField.{h,inl}`
//! and `hkRelOffsetBitField.h`. The C++ type stores a `start` bit and a size,
//! addressing bits relative to that start; this port keeps the same
//! [`BitSet::start_bit`] / [`BitSet::size`] pair so masks built from a disjoint
//! set can cover only the node/edge id range they actually use.
//!
//! Only the subset needed by `phys_collide::ConnectivityGraphMask` is ported:
//! range checks, get/set/clear, population count, ascending iteration over set
//! bits, `assignAll`, and a range-preserving `orWith`. The serialized and
//! pointer-based `hkBitField` forms are not ported.
//!
//! ```
//! use proton::container::BitSet;
//!
//! let mut bits = BitSet::new(0, 10, false);
//! bits.set(3);
//! assert!(bits.get(3));
//! assert_eq!(bits.bit_count(), 1);
//! ```

/// A fixed-range bit set backed by 32-bit words.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct BitSet {
    start: usize,
    size: usize,
    words: Vec<u32>,
}

impl BitSet {
    /// Create a bit set covering `[start, start + size)` with every bit set to
    /// `value`. Padding bits above `size` are always zero.
    pub fn new(start: usize, size: usize, value: bool) -> Self {
        let mut bits = Self {
            start,
            size,
            words: vec![if value { u32::MAX } else { 0 }; size.div_ceil(32)],
        };
        bits.clear_padding();
        bits
    }

    /// First bit address covered by the set (`hkRelOffsetBitField::getStartBit`).
    #[inline]
    pub const fn start_bit(&self) -> usize {
        self.start
    }

    /// Number of bits covered by the set (`hkRelOffsetBitField::getSize`).
    #[inline]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// One past the last covered bit address.
    #[inline]
    pub const fn end_bit(&self) -> usize {
        self.start + self.size
    }

    /// True when `bit` falls inside the covered range (`isBitInRange`).
    #[inline]
    pub const fn is_bit_in_range(&self, bit: usize) -> bool {
        bit >= self.start && bit - self.start < self.size
    }

    /// Read a bit (`get`).
    ///
    /// # Panics
    ///
    /// Panics when `bit` is outside the covered range.
    #[inline]
    pub fn get(&self, bit: usize) -> bool {
        assert!(
            self.is_bit_in_range(bit),
            "BitSet bit {bit} out of range [{}, {})",
            self.start,
            self.end_bit()
        );
        self.get_unchecked(bit)
    }

    /// Set a bit to one (`set`).
    ///
    /// # Panics
    ///
    /// Panics when `bit` is outside the covered range.
    #[inline]
    pub fn set(&mut self, bit: usize) {
        assert!(
            self.is_bit_in_range(bit),
            "BitSet bit {bit} out of range [{}, {})",
            self.start,
            self.end_bit()
        );
        self.set_unchecked(bit);
    }

    /// Clear a bit to zero (`clear`).
    ///
    /// # Panics
    ///
    /// Panics when `bit` is outside the covered range.
    #[inline]
    pub fn clear(&mut self, bit: usize) {
        assert!(
            self.is_bit_in_range(bit),
            "BitSet bit {bit} out of range [{}, {})",
            self.start,
            self.end_bit()
        );
        let index = bit - self.start;
        self.words[index / 32] &= !(1u32 << (index % 32));
    }

    /// Number of set bits (`bitCount`), ignoring word padding.
    #[inline]
    pub fn bit_count(&self) -> usize {
        self.words
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    /// True when at least one bit is set (`anyIsSet`).
    #[inline]
    pub fn any_is_set(&self) -> bool {
        self.words.iter().any(|word| *word != 0)
    }

    /// True when every covered bit is set (`allAreSet`).
    #[inline]
    pub fn all_are_set(&self) -> bool {
        self.bit_count() == self.size
    }

    /// Set every covered bit to `value` (`assignAll`).
    pub fn assign_all(&mut self, value: bool) {
        self.words.fill(if value { u32::MAX } else { 0 });
        self.clear_padding();
    }

    /// Call `func` with the address of every set bit, in ascending order.
    pub fn for_each_set_bit(&self, mut func: impl FnMut(usize)) {
        for (word_index, mut word) in self.words.iter().copied().enumerate() {
            while word != 0 {
                let offset = word.trailing_zeros() as usize;
                func(self.start + word_index * 32 + offset);
                word &= word - 1;
            }
        }
    }

    /// Copy every set bit of `other` that lies inside this set's range
    /// (`orWith`). Bits of `other` outside this range are ignored.
    pub fn or_with(&mut self, other: &BitSet) {
        other.for_each_set_bit(|bit| {
            if self.is_bit_in_range(bit) {
                self.set_unchecked(bit);
            }
        });
    }

    /// Raw packed words (little-endian bit order), for bit-level tests.
    #[inline]
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    #[inline]
    fn get_unchecked(&self, bit: usize) -> bool {
        let index = bit - self.start;
        (self.words[index / 32] >> (index % 32)) & 1 != 0
    }

    #[inline]
    fn set_unchecked(&mut self, bit: usize) {
        let index = bit - self.start;
        self.words[index / 32] |= 1u32 << (index % 32);
    }

    /// Zero the unused high bits of the last word so iteration and popcount do
    /// not observe padding.
    fn clear_padding(&mut self) {
        let remainder = self.size % 32;
        if remainder == 0 {
            return;
        }
        let Some(last) = self.words.last_mut() else {
            return;
        };
        *last &= (1u32 << remainder) - 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_boundaries_and_bit_count() {
        let mut bits = BitSet::new(0, 33, false);
        assert_eq!(bits.words().len(), 2);
        for bit in [0, 31, 32] {
            bits.set(bit);
            assert!(bits.get(bit));
        }
        assert_eq!(bits.bit_count(), 3);
        assert!(bits.any_is_set());
        assert!(!bits.all_are_set());
        assert_eq!(bits.words(), &[0x8000_0001, 0x0000_0001]);
    }

    #[test]
    fn padding_bits_are_ignored() {
        let mut bits = BitSet::new(0, 3, false);
        bits.assign_all(true);
        assert_eq!(bits.bit_count(), 3);
        assert_eq!(bits.words(), &[0b111]);
        bits.assign_all(false);
        assert_eq!(bits.bit_count(), 0);
        assert!(!bits.any_is_set());
    }

    #[test]
    fn set_bits_iterate_ascending() {
        let mut bits = BitSet::new(10, 40, false);
        for bit in [10, 15, 41, 49] {
            bits.set(bit);
        }
        let mut seen = Vec::new();
        bits.for_each_set_bit(|bit| seen.push(bit));
        assert_eq!(seen, vec![10, 15, 41, 49]);
    }

    #[test]
    fn or_with_keeps_existing_bits_and_range() {
        let mut target = BitSet::new(0, 20, false);
        target.set(2);
        let source = BitSet::new(5, 10, true); // bits 5..=14
        target.or_with(&source);
        assert_eq!(target.bit_count(), 11);
        assert!(target.get(2));
        assert!(target.get(5));
        assert!(target.get(14));
        assert!(!target.get(4));
    }

    #[test]
    fn empty_set_has_no_bits() {
        let bits = BitSet::new(4, 0, true);
        assert!(!bits.any_is_set());
        assert_eq!(bits.bit_count(), 0);
        assert!(!bits.is_bit_in_range(4));
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn set_out_of_range_panics() {
        let mut bits = BitSet::new(0, 2, false);
        bits.set(2);
    }
}
