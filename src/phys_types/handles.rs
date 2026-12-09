//! Opaque handles used by the physics runtime.
//!
//! Ports of the `HK_DECLARE_HANDLE` declarations in
//! `original/Physics/Source/Physics/Physics/hknpTypes.h` and the ID headers under
//! `Dynamics/{Material,Motion,Body,Constraint}/`.
//!
//! Every handle stores an unsigned value and has an invalid sentinel, exactly like
//! the C++ typedefs: `hknpMaterialId` is `u16` with `0xffff` invalid,
//! `hknpShapeKey` is `u32` with `0xffffffff` invalid, etc. Handles are explicit:
//! `Handle::new(raw)` is the only constructor, and `value()` asserts validity in
//! debug builds (`hknp*Id::valueUnchecked()` is available as `raw()`).

macro_rules! define_handle {
    (
        $(#[$meta:meta])*
        $name:ident, $raw:ty, $invalid:expr
    ) => {
        $(#[$meta])*
        #[repr(transparent)]
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name($raw);

        impl $name {
            /// The invalid sentinel (`INVALID` in the C++ handle).
            pub const INVALID: Self = Self($invalid);

            /// Construct from a raw value (explicit, like the C++ constructor).
            #[inline]
            pub const fn new(value: $raw) -> Self {
                Self(value)
            }

            /// The invalid handle.
            #[inline]
            pub const fn invalid() -> Self {
                Self::INVALID
            }

            /// The raw value, asserting validity in debug builds.
            #[inline]
            pub const fn value(self) -> $raw {
                debug_assert!(self.is_valid(), "handle is invalid");
                self.0
            }

            /// The raw value without any validity check (`valueUnchecked`).
            #[inline]
            pub const fn raw(self) -> $raw {
                self.0
            }

            /// `isValid`: the raw value is not the invalid sentinel.
            #[inline]
            pub const fn is_valid(self) -> bool {
                self.0 != $invalid
            }

            /// `setInvalid`.
            #[inline]
            pub const fn set_invalid(&mut self) {
                self.0 = $invalid;
            }
        }

        impl Default for $name {
            /// The invalid handle (the C++ default constructor leaves storage
            /// uninitialized; choosing the sentinel is the safe Rust equivalent).
            #[inline]
            fn default() -> Self {
                Self::INVALID
            }
        }

        impl core::fmt::Debug for $name {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                if self.is_valid() {
                    write!(f, concat!(stringify!($name), "({})"), self.0)
                } else {
                    write!(f, concat!(stringify!($name), "(invalid)"))
                }
            }
        }
    };
}

define_handle! {
    /// `hknpMotionId` — motion identifier (`hkUint32`, invalid `HK_INT32_MAX`).
    MotionId, u32, 0x7FFF_FFFF
}

impl MotionId {
    /// `hknpMotionId::PRESET_STATIC` — the motion shared by static bodies.
    pub const PRESET_STATIC: Self = Self::new(0);
}

define_handle! {
    /// `hknpMaterialId` — material identifier (`hkUint16`, invalid `0xffff`).
    MaterialId, u16, 0xFFFF
}

impl MaterialId {
    /// `hknpMaterialId::PRESET_DEFAULT` (friction 0.5/0.5, restitution 0).
    pub const PRESET_DEFAULT: Self = Self::new(0);
    /// `hknpMaterialId::PRESET_BROAD_PHASE_TRIGGER`.
    pub const PRESET_BROAD_PHASE_TRIGGER: Self = Self::new(1);
    /// `hknpMaterialId::PRESET_NARROW_PHASE_TRIGGER`.
    pub const PRESET_NARROW_PHASE_TRIGGER: Self = Self::new(2);
    /// `hknpMaterialId::PRESET_CONTACT_SOLVER_TRIGGER`.
    pub const PRESET_CONTACT_SOLVER_TRIGGER: Self = Self::new(3);
}

define_handle! {
    /// `hknpMaterialPaletteEntryId` — palette entry (`hkUint16`, invalid `0xffff`).
    MaterialPaletteEntryId, u16, 0xFFFF
}

define_handle! {
    /// `hknpMotionPropertiesId` — motion property template identifier
    /// (`hkUint16`, invalid `0xffff`).
    MotionPropertiesId, u16, 0xFFFF
}

impl MotionPropertiesId {
    /// `hknpMotionPropertiesId::PRESET_STATIC` (no velocity allowed).
    pub const PRESET_STATIC: Self = Self::new(0);
    /// `hknpMotionPropertiesId::PRESET_DYNAMIC` (default preset).
    pub const PRESET_DYNAMIC: Self = Self::new(1);
    /// `hknpMotionPropertiesId::PRESET_DYNAMIC_NO_GRAVITY`.
    pub const PRESET_DYNAMIC_NO_GRAVITY: Self = Self::new(2);
    /// `hknpMotionPropertiesId::PRESET_ANIMATED`.
    pub const PRESET_ANIMATED: Self = Self::new(3);
    /// `hknpMotionPropertiesId::PRESET_DEBRIS_DEPRECATED`.
    pub const PRESET_DEBRIS_DEPRECATED: Self = Self::new(4);
}

define_handle! {
    /// `hknpBodyQualityId` — body quality preset (`hkUint8`, invalid `0xff`).
    BodyQualityId, u8, 0xFF
}

impl BodyQualityId {
    /// `hknpBodyQualityId::PRESET_STATIC` (default behaviour for static bodies).
    pub const PRESET_STATIC: Self = Self::new(0);
    /// `hknpBodyQualityId::PRESET_DEBRIS`.
    pub const PRESET_DEBRIS: Self = Self::new(1);
    /// `hknpBodyQualityId::PRESET_DEBRIS_TRIANGLE_WELDED`.
    pub const PRESET_DEBRIS_TRIANGLE_WELDED: Self = Self::new(2);
}

define_handle! {
    /// `hknpShapeKey` — identifier of a leaf of a composite shape
    /// (`hkUint32`, invalid `0xffffffff`).
    ShapeKey, u32, 0xFFFF_FFFF
}

/// Port of `hknpShapeKeyPath`: a left-aligned hierarchy of shape-key parts.
///
/// The SDK fills a `u32` key from the most significant bit downwards and sets
/// every unused low bit to `1`. This struct keeps the same key/size pair and
/// reproduces `hknpShapeKeyPath::makeKey` without requiring the SDK's lookup
/// table. Invalid/overflowing operations leave the path unchanged rather than
/// panicking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeKeyPath {
    key: ShapeKey,
    size: u8,
}

impl ShapeKeyPath {
    /// Mask of the `size` most significant bits (`hknpShapeKeyPath_usedBitsMaskTable`).
    #[inline]
    fn used_bits_mask(size: u8) -> u32 {
        match size {
            0 => 0,
            size if size >= 32 => u32::MAX,
            size => u32::MAX << (32 - size),
        }
    }

    /// `hknpShapeKeyPath()` — empty path with the invalid sentinel.
    #[inline]
    pub const fn new() -> Self {
        Self {
            key: ShapeKey::INVALID,
            size: 0,
        }
    }

    /// `hknpShapeKeyPath(sourceKey, bitSize)`.
    #[inline]
    pub const fn from_key(key: ShapeKey, bit_size: u8) -> Self {
        Self {
            key,
            size: if bit_size > 32 { 32 } else { bit_size },
        }
    }

    /// `setFromLocalKey`: left-align a right-aligned local key and fill the
    /// remaining low bits with `1`.
    #[inline]
    pub fn from_local_key(local_key: u32, bit_size: u8) -> Self {
        if bit_size == 0 {
            return Self::new();
        }
        let bits = bit_size.min(32);
        let local = if bits == 32 {
            local_key
        } else {
            local_key & ((1u32 << bits) - 1)
        };
        let key = if bits == 32 {
            local
        } else {
            (local.wrapping_add(1) << (32 - bits)).wrapping_sub(1)
        };
        Self {
            key: ShapeKey::new(key),
            size: bits,
        }
    }

    /// `makeKey(childId, sizeInBits)`; returns `INVALID` on overflow.
    #[inline]
    pub fn make_key(self, child_id: u32, child_bits: u8) -> ShapeKey {
        let size = self.size as u16 + child_bits as u16;
        if size > 32 {
            return ShapeKey::INVALID;
        }
        let size = size as u8;
        let child = if child_bits == 32 {
            child_id
        } else {
            child_id & ((1u32 << child_bits) - 1)
        };
        let subkey = if size == 32 {
            child
        } else {
            (child.wrapping_add(1) << (32 - size)).wrapping_sub(1)
        };
        ShapeKey::new((self.key.raw() & Self::used_bits_mask(self.size)) | subkey)
    }

    /// `extendKey`: append a child part in place. Overflow leaves the path
    /// unchanged so malformed keys cannot produce a bogus `INVALID` sentinel.
    #[inline]
    pub fn extend_key(&mut self, child_id: u32, child_bits: u8) {
        let extended = self.make_key(child_id, child_bits);
        if extended.is_valid() || child_bits == 0 {
            self.key = extended;
            self.size = (self.size as u16 + child_bits as u16) as u8;
        }
    }

    /// `getKey()`.
    #[inline]
    pub const fn get_key(self) -> ShapeKey {
        self.key
    }

    /// `getKeySize()`.
    #[inline]
    pub const fn get_key_size(self) -> u8 {
        self.size
    }

    /// `setUnusedBits()`.
    #[inline]
    pub fn set_unused_bits(&mut self) {
        let unused = !Self::used_bits_mask(self.size);
        self.key = ShapeKey::new(self.key.raw() | unused);
    }

    /// `calcLocalShapeKey`: right-aligned local part of the stored key.
    #[inline]
    pub fn local_key(self) -> u32 {
        if self.size == 0 {
            0
        } else {
            self.key.raw() >> (32 - self.size)
        }
    }
}

impl Default for ShapeKeyPath {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

define_handle! {
    /// `hknpSolverId` — solver identifier (`hkUint32`, invalid `HK_INT32_MAX`).
    SolverId, u32, 0x7FFF_FFFF
}

define_handle! {
    /// `hknpImmediateConstraintId` — immediate constraint identifier
    /// (`hkUint16`, invalid `0xffff`).
    ImmediateConstraintId, u16, 0xFFFF
}

define_handle! {
    /// `hknpConstraintSolverId` — constraint solver slot (`hkUint8`, invalid `0xf`).
    ConstraintSolverId, u8, 0x0F
}

define_handle! {
    /// `hknpConnectivityGraph::EdgeId`.
    ConnectivityEdgeId, u32, 0xFFFF_FFFF
}

define_handle! {
    /// `hknpConnectivityGraph::NodeId`.
    ConnectivityNodeId, u16, 0xFFFF
}

define_handle! {
    /// `hknpConstraintIndex` — internal constraint identifier
    /// (`hkUint32`, invalid `HK_INT32_MAX`).
    ConstraintIndex, u32, 0x7FFF_FFFF
}

/// `hknpConstraintId` — unique constraint identifier in a world.
///
/// 64-bit value whose most significant bit distinguishes storage: when set the
/// low bits are a [`ConstraintIndex`], when clear the value is an arbitrary
/// user ID (63 bits). Port of `Dynamics/Constraint/hknpConstraintId.h`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConstraintId(u64);

impl ConstraintId {
    /// The invalid sentinel (`~Type(0)`).
    pub const INVALID: Self = Self(u64::MAX);

    /// Construct from an arbitrary raw value (`hknpConstraintId(Type)`).
    #[inline]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// Construct from a [`ConstraintIndex`], setting the MSB.
    #[inline]
    pub const fn from_index(index: ConstraintIndex) -> Self {
        Self((1u64 << 63) | index.value() as u64)
    }

    /// The invalid ID.
    #[inline]
    pub const fn invalid() -> Self {
        Self::INVALID
    }

    /// The raw stored value.
    #[inline]
    pub const fn value(self) -> u64 {
        self.0
    }

    /// `isValid`.
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != u64::MAX
    }

    /// Whether the ID stores a [`ConstraintIndex`].
    #[inline]
    pub const fn is_constraint_index(self) -> bool {
        self.0 & (1u64 << 63) != 0
    }

    /// The stored [`ConstraintIndex`], asserting that it is one.
    #[inline]
    pub const fn as_constraint_index(self) -> ConstraintIndex {
        debug_assert!(self.is_constraint_index(), "id is not a constraint index");
        ConstraintIndex::new((self.0 & !(1u64 << 63)) as u32)
    }
}

impl Default for ConstraintId {
    #[inline]
    fn default() -> Self {
        Self::INVALID
    }
}

impl core::fmt::Debug for ConstraintId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        if self.is_valid() {
            write!(f, "ConstraintId({:#x})", self.0)
        } else {
            write!(f, "ConstraintId(invalid)")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_sentinels_match_the_sdk() {
        assert_eq!(MotionId::INVALID.raw(), 0x7FFF_FFFF);
        assert_eq!(MaterialId::INVALID.raw(), 0xFFFF);
        assert_eq!(ShapeKey::INVALID.raw(), 0xFFFF_FFFF);
        assert_eq!(SolverId::INVALID.raw(), 0x7FFF_FFFF);
        assert_eq!(ImmediateConstraintId::INVALID.raw(), 0xFFFF);
        assert_eq!(BodyQualityId::INVALID.raw(), 0xFF);
        assert_eq!(ConstraintSolverId::INVALID.raw(), 0x0F);
        assert_eq!(ConnectivityNodeId::INVALID.raw(), 0xFFFF);
    }

    #[test]
    fn validity_and_defaults() {
        assert!(!MaterialId::invalid().is_valid());
        assert!(!ShapeKey::default().is_valid());
        assert!(MaterialId::new(0).is_valid());
        assert!(MaterialId::PRESET_DEFAULT.is_valid());

        let mut key = ShapeKey::new(7);
        assert_eq!(key.raw(), 7);
        assert_eq!(key.value(), 7);
        key.set_invalid();
        assert!(!key.is_valid());
    }

    #[test]
    fn presets() {
        assert_eq!(MotionId::PRESET_STATIC.raw(), 0);
        assert_eq!(MaterialId::PRESET_DEFAULT.raw(), 0);
        assert_eq!(MaterialId::PRESET_CONTACT_SOLVER_TRIGGER.raw(), 3);
        assert_eq!(BodyQualityId::PRESET_DEBRIS_TRIANGLE_WELDED.raw(), 2);
    }

    #[test]
    fn shape_key_path_matches_sdk_left_aligned_layout() {
        let empty = ShapeKeyPath::new();
        assert_eq!(empty.get_key(), ShapeKey::INVALID);
        assert_eq!(empty.get_key_size(), 0);
        assert_eq!(empty.local_key(), 0);

        let local = ShapeKeyPath::from_local_key(5, 8);
        assert_eq!(local.get_key().raw(), 0x05FF_FFFF);
        assert_eq!(local.get_key_size(), 8);
        assert_eq!(local.local_key(), 5);

        let extended = local.make_key(2, 4);
        assert_eq!(extended.raw(), 0x052F_FFFF);
        assert_eq!(ShapeKeyPath::from_key(extended, 12).local_key(), 0x052);

        let mut path = local;
        path.extend_key(2, 4);
        assert_eq!(path.get_key(), extended);
        assert_eq!(path.get_key_size(), 12);
    }

    #[test]
    fn shape_key_path_marks_unused_bits_and_handles_overflow() {
        let mut path = ShapeKeyPath::from_key(ShapeKey::new(0x1234_5678), 16);
        path.set_unused_bits();
        assert_eq!(path.get_key().raw(), 0x1234_FFFF);

        let full = ShapeKeyPath::from_local_key(u32::MAX, 32);
        assert_eq!(full.get_key_size(), 32);
        let _ = full.local_key();
        let _ = full.make_key(0, 1);

        let mut guarded = ShapeKeyPath::from_local_key(1, 8);
        let before = guarded;
        assert_eq!(guarded.make_key(1, 25), ShapeKey::INVALID);
        guarded.extend_key(1, 25);
        assert_eq!(guarded, before);
    }

    #[test]
    fn handles_are_hashable_and_ordered() {
        use std::collections::HashSet;
        let mut set = HashSet::new();
        assert!(set.insert(ShapeKey::new(1)));
        assert!(!set.insert(ShapeKey::new(1)));
        assert!(ShapeKey::new(1) < ShapeKey::new(2));
        assert_eq!(core::mem::size_of::<MaterialId>(), 2);
        assert_eq!(core::mem::size_of::<ShapeKey>(), 4);
    }
}
