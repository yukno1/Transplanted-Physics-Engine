//! Quantized min-max quad tree for height fields (`hknpMinMaxQuadTree`).
//!
//! Port of `Collide/Shape/Composite/HeightField/hknpMinMaxQuadTree.{h,cpp,inl}`.
//! The tree is a mipmap pyramid of quads; each stored `u32` packs four `u16`
//! minima in its low half and four `u16` maxima in its high half. Heights are
//! quantized with `(height - offset) * inv_multiplier` (plus a one-LSB guard
//! band) and decoded with `offset + u16 * multiplier`.
//!
//! This module is an opt-in representation used by
//! `HeightFieldShape::with_min_max_tree`; the default min/max query keeps
//! scanning samples directly so existing bitwise assertions stay unchanged.

/// One level of the min-max tree (`hknpMinMaxQuadTree::MinMaxLevel`).
#[derive(Clone, Debug, PartialEq)]
pub struct MinMaxLevel {
    min_max_data: Vec<u32>,
    x_res: usize,
    z_res: usize,
}

impl MinMaxLevel {
    /// Number of quads along X/Z at this level.
    #[inline]
    pub fn resolution(&self) -> (usize, usize) {
        (self.x_res, self.z_res)
    }

    /// Raw packed quad words (`[min0|min1<<16, min2|min3<<16,
    /// max0|max1<<16, max2|max3<<16]` per quad).
    #[inline]
    pub fn min_max_data(&self) -> &[u32] {
        &self.min_max_data
    }
}

/// Quantized min-max quad tree (`hknpMinMaxQuadTree`).
#[derive(Clone, Debug, PartialEq)]
pub struct MinMaxQuadTree {
    levels: Vec<MinMaxLevel>,
    offset: f32,
    multiplier: f32,
    inv_multiplier: f32,
}

impl MinMaxQuadTree {
    /// Build an empty tree for a sample grid of `size_x × size_z`.
    ///
    /// Both dimensions must be even and non-zero, matching the SDK's
    /// `init` assertion (`hknpMinMaxQuadTree.cpp:14`). Padding cells used by
    /// the SDK builder are not modelled here; callers set every sample.
    ///
    /// The `inv_multiplier` guard is ported verbatim from
    /// `hknpMinMaxQuadTree.cpp:42`: a flat grid (`max <= min`) yields `0.0`
    /// instead of an infinity (HNP-1300).
    pub fn init(size_x: usize, size_z: usize, min: f32, max: f32) -> Self {
        assert!(size_x > 0 && size_z > 0, "tree dimensions must be non-zero");
        assert!(
            size_x % 2 == 0 && size_z % 2 == 0,
            "tree dimensions must be even"
        );

        let mut x_res = size_x / 2;
        let mut z_res = size_z / 2;
        let largest = x_res.max(z_res).saturating_sub(1);
        let mut count = 1;
        let mut remaining = largest;
        while remaining != 0 {
            remaining >>= 1;
            count += 1;
        }

        let mut levels = Vec::with_capacity(count);
        for _ in 0..count {
            levels.push(MinMaxLevel {
                min_max_data: vec![0; 4 * x_res * z_res],
                x_res,
                z_res,
            });
            x_res = x_res.div_ceil(2);
            z_res = z_res.div_ceil(2);
        }

        let multiplier = (max - min) * (1.0 / 0xffff as f32);
        let inv_multiplier = if max > min { 1.0 / multiplier } else { 0.0 };
        Self {
            levels,
            offset: min,
            multiplier,
            inv_multiplier,
        }
    }

    /// Height offset used for quantization (`m_offset`).
    #[inline]
    pub fn offset(&self) -> f32 {
        self.offset
    }

    /// Float-per-u16 step (`m_multiplier`).
    #[inline]
    pub fn multiplier(&self) -> f32 {
        self.multiplier
    }

    /// Reciprocal step; zero for a flat grid (HNP-1300 guard).
    #[inline]
    pub fn inv_multiplier(&self) -> f32 {
        self.inv_multiplier
    }

    /// Number of pyramid levels.
    #[inline]
    pub fn levels(&self) -> usize {
        self.levels.len()
    }

    /// Level resolutions from finest to coarsest.
    #[inline]
    pub fn level_resolutions(&self) -> Vec<(usize, usize)> {
        self.levels.iter().map(|level| level.resolution()).collect()
    }

    /// Store a sample's min/max at sample coordinates `(x, z)`
    /// (`hknpMinMaxQuadTree::setMinMax`, `inl:49-86`).
    ///
    /// The `(x & 1) + 2 * (z & 1)` slot order is the SDK quad corner order.
    pub fn set_min_max(&mut self, x: usize, z: usize, min: f32, max: f32) {
        let ix = x / 2;
        let iz = z / 2;
        let level = &mut self.levels[0];
        assert!(
            ix < level.x_res && iz < level.z_res,
            "tree sample out of range"
        );
        let index = 4 * (ix * level.z_res + iz);

        let quantize = |value: f32, guard: f32| -> u16 {
            let scaled = (value - self.offset) * self.inv_multiplier + guard;
            if scaled.is_nan() {
                0
            } else {
                scaled.round() as u16
            }
        };
        let int_min = quantize(min, -1.0);
        let int_max = quantize(max, 1.0);

        match (x & 1) + 2 * (z & 1) {
            0 => {
                level.min_max_data[index] =
                    (level.min_max_data[index] & 0xffff_0000) | int_min as u32;
                level.min_max_data[index + 2] =
                    (level.min_max_data[index + 2] & 0xffff_0000) | int_max as u32;
            }
            1 => {
                level.min_max_data[index] =
                    (level.min_max_data[index] & 0x0000_ffff) | ((int_min as u32) << 16);
                level.min_max_data[index + 2] =
                    (level.min_max_data[index + 2] & 0x0000_ffff) | ((int_max as u32) << 16);
            }
            2 => {
                level.min_max_data[index + 1] =
                    (level.min_max_data[index + 1] & 0x0000_ffff) | ((int_min as u32) << 16);
                level.min_max_data[index + 3] =
                    (level.min_max_data[index + 3] & 0x0000_ffff) | ((int_max as u32) << 16);
            }
            _ => {
                level.min_max_data[index + 1] =
                    (level.min_max_data[index + 1] & 0xffff_0000) | int_min as u32;
                level.min_max_data[index + 3] =
                    (level.min_max_data[index + 3] & 0xffff_0000) | int_max as u32;
            }
        }
    }

    /// Decode the four min and four max heights of a quad at `level`
    /// (`hknpMinMaxQuadTree::getMinMax`, `inl:9-47`). Quad coordinates outside
    /// the level return zero vectors, as the SDK does for non-power-of-two
    /// grids.
    pub fn get_min_max(&self, level: usize, x: usize, z: usize) -> ([f32; 4], [f32; 4]) {
        let mut minima = [0.0; 4];
        let mut maxima = [0.0; 4];
        let Some(level_data) = self.levels.get(level) else {
            return (minima, maxima);
        };
        if x >= level_data.x_res || z >= level_data.z_res {
            return (minima, maxima);
        }
        let index = 4 * (x * level_data.z_res + z);
        for slot in 0..2 {
            let word = level_data.min_max_data[index + slot];
            for half in 0..2 {
                let code = if half == 0 { word & 0xffff } else { word >> 16 } as u16;
                minima[2 * slot + half] = self.offset + code as f32 * self.multiplier;
            }
        }
        for slot in 0..2 {
            let word = level_data.min_max_data[index + 2 + slot];
            for half in 0..2 {
                let code = if half == 0 { word & 0xffff } else { word >> 16 } as u16;
                maxima[2 * slot + half] = self.offset + code as f32 * self.multiplier;
            }
        }
        (minima, maxima)
    }

    fn next_min(level: &MinMaxLevel, x: usize, z: usize) -> u16 {
        if x >= level.x_res || z >= level.z_res {
            return 0xffff;
        }
        let index = 4 * (x * level.z_res + z);
        let a = level.min_max_data[index];
        let b = level.min_max_data[index + 1];
        [(a >> 16) as u16, a as u16, (b >> 16) as u16, b as u16]
            .into_iter()
            .min()
            .unwrap_or(0xffff)
    }

    fn next_max(level: &MinMaxLevel, x: usize, z: usize) -> u16 {
        if x >= level.x_res || z >= level.z_res {
            return 0;
        }
        let index = 4 * (x * level.z_res + z);
        let a = level.min_max_data[index + 2];
        let b = level.min_max_data[index + 3];
        [(a >> 16) as u16, a as u16, (b >> 16) as u16, b as u16]
            .into_iter()
            .max()
            .unwrap_or(0)
    }

    /// Rebuild coarse levels covering the finest-level quad rectangle
    /// `(x0, z0)..=(x1, z1)` (`hknpMinMaxQuadTree::updateRegion`, `cpp:77-113`).
    /// Returns the decoded global min/max from the top level.
    pub fn update_region(&mut self, x0: usize, z0: usize, x1: usize, z1: usize) -> (f32, f32) {
        let (mut x0, mut z0, mut x1, mut z1) = (x0, z0, x1, z1);
        let levels = &mut self.levels;
        for level in 1..levels.len() {
            x0 /= 2;
            x1 /= 2;
            z0 /= 2;
            z1 /= 2;
            let (previous_levels, current_levels) = levels.split_at_mut(level);
            let previous = &previous_levels[level - 1];
            let coarse = &mut current_levels[0];
            for ix in x0..=x1 {
                for iz in z0..=z1 {
                    let minima = [
                        Self::next_min(previous, 2 * ix, 2 * iz),
                        Self::next_min(previous, 2 * ix + 1, 2 * iz),
                        Self::next_min(previous, 2 * ix + 1, 2 * iz + 1),
                        Self::next_min(previous, 2 * ix, 2 * iz + 1),
                    ];
                    let maxima = [
                        Self::next_max(previous, 2 * ix, 2 * iz),
                        Self::next_max(previous, 2 * ix + 1, 2 * iz),
                        Self::next_max(previous, 2 * ix + 1, 2 * iz + 1),
                        Self::next_max(previous, 2 * ix, 2 * iz + 1),
                    ];
                    let index = 4 * (ix * coarse.z_res + iz);
                    coarse.min_max_data[index] = (minima[0] as u32) | ((minima[1] as u32) << 16);
                    coarse.min_max_data[index + 1] =
                        (minima[2] as u32) | ((minima[3] as u32) << 16);
                    coarse.min_max_data[index + 2] =
                        (maxima[0] as u32) | ((maxima[1] as u32) << 16);
                    coarse.min_max_data[index + 3] =
                        (maxima[2] as u32) | ((maxima[3] as u32) << 16);
                }
            }
        }

        let top = self.levels.len() - 1;
        let (minima, maxima) = self.get_min_max(top, 0, 0);
        (
            minima.into_iter().fold(f32::INFINITY, f32::min),
            maxima.into_iter().fold(f32::NEG_INFINITY, f32::max),
        )
    }

    /// Rebuild every level and return the decoded global min/max
    /// (`hknpMinMaxQuadTree::buildTree`, `inl:88-91`).
    pub fn build_tree(&mut self) -> (f32, f32) {
        let (x_res, z_res) = self.levels[0].resolution();
        self.update_region(0, 0, x_res - 1, z_res - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(min: f32, size_x: usize, size_z: usize) -> MinMaxQuadTree {
        let mut tree = MinMaxQuadTree::init(size_x, size_z, min, min);
        for z in 0..size_z {
            for x in 0..size_x {
                tree.set_min_max(x, z, min, min);
            }
        }
        tree
    }

    fn ramp(size_x: usize, size_z: usize) -> MinMaxQuadTree {
        let mut tree = MinMaxQuadTree::init(size_x, size_z, 0.0, 10.0);
        for z in 0..size_z {
            for x in 0..size_x {
                let value = 10.0 * (x + z) as f32 / ((size_x + size_z - 2) as f32);
                tree.set_min_max(x, z, value, value);
            }
        }
        tree
    }

    #[test]
    fn flat_grid_has_zero_inv_multiplier() {
        for i in 0..10 {
            let height = i as f32 + 4.0 * f32::EPSILON;
            let tree = flat(height, 2, 2);
            assert_eq!(tree.inv_multiplier(), 0.0);
            assert!(tree.inv_multiplier() > -f32::MAX && tree.inv_multiplier() < f32::MAX);
        }
    }

    #[test]
    fn non_flat_grid_multipliers_are_finite_reciprocals() {
        let tree = ramp(4, 4);
        assert!(tree.multiplier() > 0.0 && tree.multiplier().is_finite());
        assert!((tree.inv_multiplier() - 1.0 / tree.multiplier()).abs() <= f32::EPSILON);
        assert!(tree.inv_multiplier().is_finite());
    }

    #[test]
    fn set_min_max_round_trip() {
        let mut tree = MinMaxQuadTree::init(4, 4, 0.0, 10.0);
        tree.set_min_max(0, 0, 1.0, 9.0);
        tree.set_min_max(1, 0, 2.0, 8.0);
        tree.set_min_max(0, 1, 3.0, 7.0);
        tree.set_min_max(1, 1, 4.0, 6.0);
        let (minima, maxima) = tree.get_min_max(0, 0, 0);
        let tolerance = tree.multiplier() * 4.0;
        for (actual, expected) in minima.iter().zip([1.0, 2.0, 4.0, 3.0]) {
            assert!(
                (actual - expected).abs() <= tolerance,
                "min {actual} vs {expected}"
            );
        }
        for (actual, expected) in maxima.iter().zip([9.0, 8.0, 6.0, 7.0]) {
            assert!(
                (actual - expected).abs() <= tolerance,
                "max {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn build_tree_aggregates_two_levels() {
        let mut tree = MinMaxQuadTree::init(4, 4, 0.0, 10.0);
        for z in 0..4 {
            for x in 0..4 {
                let value = 10.0 * (x + z) as f32 / 6.0;
                tree.set_min_max(x, z, value, value);
            }
        }
        assert_eq!(tree.levels(), 2);
        let (min, max) = tree.build_tree();
        let tolerance = tree.multiplier() * 4.0;
        assert!((min - 0.0).abs() <= tolerance, "global min {min}");
        assert!((max - 10.0).abs() <= tolerance, "global max {max}");
    }

    #[test]
    fn non_square_grid_resolutions() {
        let tree = MinMaxQuadTree::init(6, 4, 0.0, 10.0);
        assert_eq!(tree.level_resolutions(), vec![(3, 2), (2, 1), (1, 1)]);
    }

    #[test]
    fn repeated_construction_is_bitwise_identical() {
        let first = ramp(6, 4);
        let second = ramp(6, 4);
        assert_eq!(first.offset().to_bits(), second.offset().to_bits());
        assert_eq!(first.multiplier().to_bits(), second.multiplier().to_bits());
        assert_eq!(
            first.inv_multiplier().to_bits(),
            second.inv_multiplier().to_bits()
        );
        assert_eq!(first, second);
    }
}
