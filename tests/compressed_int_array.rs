//! Port of `NpCompressedIntArrayTest`
//! (`original/Physics/Test/UnitTest/Physics/Physics/NpCompressedIntArrayTest.cpp`).
//!
//! `testGetBitsFromValue` checks the width thresholds of
//! [`IntSize::from_value`] (`getIntSizeFromValue`); `testSetGet` fills a
//! 20-element array in each width and reads every value back. The C++ test
//! writes `i * (N / size)` and checks it immediately; this port additionally
//! re-reads the whole array after the write loop, which catches cross-element
//! packing corruption.

use proton::container::{CompressedIntArray, IntSize};

/// `testGetBitsFromValue`.
#[test]
fn get_bits_from_value() {
    assert_eq!(IntSize::from_value(0), IntSize::U8);
    assert_eq!(IntSize::from_value(0xff), IntSize::U8);
    assert_eq!(IntSize::from_value(0xff + 1), IntSize::U16);
    assert_eq!(IntSize::from_value(0xffff), IntSize::U16);
    assert_eq!(IntSize::from_value(0xffff + 1), IntSize::U32);
    assert_eq!(IntSize::from_value(0xffff_ffff), IntSize::U32);
}

/// `testSetGet` for one width: `N` is the largest value that width holds.
fn set_get_for_width(int_size: IntSize, n: u32) {
    const SIZE: u32 = 20;

    let mut ints = CompressedIntArray::new();
    ints.set_bits_and_size(int_size, SIZE as usize);
    assert_eq!(ints.int_size(), int_size);
    assert_eq!(ints.size(), SIZE as usize);

    for i in 0..SIZE {
        let value = i * (n / SIZE);
        ints.set(i as usize, value);
        assert_eq!(
            ints.get(i as usize),
            value,
            "{int_size:?}: immediate read of {i}"
        );
    }

    ints.set(0, n);
    assert_eq!(ints.get(0), n, "{int_size:?}: maximum value at index 0");

    for i in 0..SIZE {
        let value = i * (n / SIZE);
        let expected = if i == 0 { n } else { value };
        assert_eq!(
            ints.get(i as usize),
            expected,
            "{int_size:?}: read-back of index {i}"
        );
    }

    // Replaying the exact same operation sequence must produce bit-identical
    // storage.
    let mut replayed = CompressedIntArray::new();
    replayed.set_bits_and_size(int_size, SIZE as usize);
    for i in 0..SIZE {
        replayed.set(i as usize, i * (n / SIZE));
    }
    replayed.set(0, n);
    assert_eq!(ints.storage(), replayed.storage(), "{int_size:?}: replay");
}

/// `testSetGet`: 8-bit, 16-bit and 32-bit arrays.
#[test]
fn set_get_all_widths() {
    set_get_for_width(IntSize::U8, 0xff);
    set_get_for_width(IntSize::U16, 0xffff);
    set_get_for_width(IntSize::U32, 0xffff_ffff);
}
