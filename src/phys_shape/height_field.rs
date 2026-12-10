//! Height field (`hknpHeightFieldShape`).
//!
//! Simplified port of `Collide/Shape/Composite/HeightField/hknpHeightFieldShape.h`.
//! The SDK height field is a grid of heights on the XZ plane (scaled by
//! `m_floatToIntScale`/`m_intToFloatScale`) with a bounding-volume structure per
//! cell; this phase keeps the grid samples, the float scales and the derived
//! AABB. The per-cell BVH and SDF queries live in `phys-collide` (Phase 7).
//!
//! Quad diagonal folding ([`QuadType`]) mirrors
//! `hknpHeightFieldGeometry::QuadType`: corner 0 of a cell is `(x, z)`, corner 1
//! is `(x+1, z)`, corner 2 is `(x, z+1)` and corner 3 is `(x+1, z+1)`. The
//! default fold is `FOLD_VERTICES_0_3`, matching the diagonal this port has
//! always used. One documented deviation: the raycast/leaf-key traversal keeps
//! this port's original vertex order `(0,1,3)/(0,3,2)` for the default fold
//! instead of the SDK's `(0,2,3)/(3,1,0)` winding, so default query results stay
//! bitwise identical. [`HeightFieldShape::get_min_max_in_region_inclusive`]
//! scans the region directly by default; the SDK's quantized min-max quad tree
//! is available opt-in through [`HeightFieldShape::with_min_max_tree`]
//! (`hknpMinMaxQuadTree`, including the flat-grid `invMultiplier` guard).

use core::any::Any;

use glam::Vec3A;
use glam::Vec4;

use crate::base_math::Aabb;
use crate::base_math::Vec4Ext;
use crate::phys_types::{CollisionDispatchType, ShapeFlags, ShapeType};

use crate::phys_shape::height_field_min_max_tree::MinMaxQuadTree;
use crate::phys_shape::mass::mass_from_aabb;
use crate::phys_shape::{
    MassConfig, MassError, MassProperties, MassQuality, Shape, TriangleShape, aabb_bounding_radius,
};

/// Errors from [`HeightFieldShape::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeightFieldError {
    /// A grid dimension is zero.
    InvalidDimensions,
    /// `heights.len() != size_x * size_z`.
    LengthMismatch {
        /// Expected sample count.
        expected: usize,
        /// Provided sample count.
        actual: usize,
    },
    /// The scale has a non-positive or non-finite component.
    InvalidScale,
}

impl core::fmt::Display for HeightFieldError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidDimensions => f.write_str("height field dimensions must be non-zero"),
            Self::LengthMismatch { expected, actual } => {
                write!(f, "height field needs {expected} samples, got {actual}")
            }
            Self::InvalidScale => f.write_str("height field scale must be positive and finite"),
        }
    }
}

impl std::error::Error for HeightFieldError {}

/// Quad diagonal fold (`hknpHeightFieldGeometry::QuadType`).
///
/// Cell corners are numbered `0 = (x, z)`, `1 = (x+1, z)`, `2 = (x, z+1)`,
/// `3 = (x+1, z+1)`; the fold selects which diagonal splits the quad into two
/// triangles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QuadType {
    /// Diagonal connects corners 0 and 3; this port's default and the geometry
    /// assumed by mass integration.
    #[default]
    FoldVertices03,
    /// Diagonal connects corners 1 and 2 (`FOLD_VERTICES_1_2`).
    FoldVertices12,
}

impl QuadType {
    /// Local triangle corner indices for `sub_triangle` of a quad
    /// (`hknpHeightFieldShapeUtils::getCellTriangleIndices`).
    ///
    /// Returns `None` when `sub_triangle >= 2`.
    #[inline]
    pub fn cell_triangle_indices(self, sub_triangle: usize) -> Option<[usize; 3]> {
        match (self, sub_triangle) {
            (Self::FoldVertices03, 0) => Some([0, 2, 3]),
            (Self::FoldVertices03, 1) => Some([3, 1, 0]),
            (Self::FoldVertices12, 0) => Some([0, 2, 1]),
            (Self::FoldVertices12, 1) => Some([3, 1, 2]),
            _ => None,
        }
    }
}

/// Height field grid (`hknpHeightFieldShape`).
#[derive(Clone, Debug, PartialEq)]
pub struct HeightFieldShape {
    int_size_x: usize,
    int_size_z: usize,
    scale: Vec4,
    heights: Vec<f32>,
    aabb: Aabb,
    quad_type: QuadType,
    min_max_tree: Option<MinMaxQuadTree>,
}

impl HeightFieldShape {
    /// Build a height field from integer dimensions, a scale and the samples.
    ///
    /// `heights` are stored row-major along X (index = `z * size_x + x`). The
    /// shape's XZ plane occupies `[0, (size_x-1)*scale.x] × [0, (size_z-1)*scale.z]`;
    /// sample heights are multiplied by `scale.y`.
    pub fn new(
        int_size_x: usize,
        int_size_z: usize,
        scale: Vec4,
        heights: Vec<f32>,
    ) -> Result<Self, HeightFieldError> {
        if int_size_x == 0 || int_size_z == 0 {
            return Err(HeightFieldError::InvalidDimensions);
        }
        if !(scale.x > 0.0 && scale.y > 0.0 && scale.z > 0.0)
            || !scale.x.is_finite()
            || !scale.y.is_finite()
            || !scale.z.is_finite()
        {
            return Err(HeightFieldError::InvalidScale);
        }
        let expected = int_size_x * int_size_z;
        if heights.len() != expected {
            return Err(HeightFieldError::LengthMismatch {
                expected,
                actual: heights.len(),
            });
        }

        let min_height = heights.iter().copied().fold(f32::INFINITY, f32::min) * scale.y;
        let max_height = heights.iter().copied().fold(f32::NEG_INFINITY, f32::max) * scale.y;
        let aabb = Aabb::from_corners(
            Vec3A::from(Vec4::from_xyz(0.0, min_height, 0.0).truncate()),
            Vec3A::from(
                Vec4::from_xyz(
                    (int_size_x - 1) as f32 * scale.x,
                    max_height,
                    (int_size_z - 1) as f32 * scale.z,
                )
                .truncate(),
            ),
        );

        Ok(Self {
            int_size_x,
            int_size_z,
            scale,
            heights,
            aabb,
            quad_type: QuadType::default(),
            min_max_tree: None,
        })
    }

    /// Build a height field with an explicit quad fold
    /// (`hknpHeightFieldShape` with a non-default `QuadType`).
    pub fn with_quad_type(
        int_size_x: usize,
        int_size_z: usize,
        scale: Vec4,
        heights: Vec<f32>,
        quad_type: QuadType,
    ) -> Result<Self, HeightFieldError> {
        let mut shape = Self::new(int_size_x, int_size_z, scale, heights)?;
        shape.quad_type = quad_type;
        Ok(shape)
    }

    /// Build a height field with an SDK-style min-max quad tree attached
    /// (`hknpHeightFieldShape` bounding volume).
    ///
    /// The tree quantizes sample heights to `u16` with a guard that makes the
    /// reciprocal step zero for flat fields (HNP-1300). Both grid dimensions
    /// must be even, matching `hknpMinMaxQuadTree::init`; odd dimensions return
    /// [`HeightFieldError::InvalidDimensions`]. The default constructors leave
    /// the tree absent and keep the direct-scan min/max path unchanged.
    pub fn with_min_max_tree(
        int_size_x: usize,
        int_size_z: usize,
        scale: Vec4,
        heights: Vec<f32>,
    ) -> Result<Self, HeightFieldError> {
        if int_size_x % 2 != 0 || int_size_z % 2 != 0 {
            return Err(HeightFieldError::InvalidDimensions);
        }
        let mut shape = Self::new(int_size_x, int_size_z, scale, heights)?;
        let min_height = shape.heights.iter().copied().fold(f32::INFINITY, f32::min) * scale.y;
        let max_height = shape
            .heights
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
            * scale.y;
        let mut tree = MinMaxQuadTree::init(int_size_x, int_size_z, min_height, max_height);
        for z in 0..int_size_z {
            for x in 0..int_size_x {
                let sample = shape.heights[z * int_size_x + x] * scale.y;
                tree.set_min_max(x, z, sample, sample);
            }
        }
        tree.build_tree();
        shape.min_max_tree = Some(tree);
        Ok(shape)
    }

    /// Integer size along X (`m_intSizeX`).
    #[inline]
    pub fn int_size_x(&self) -> usize {
        self.int_size_x
    }

    /// Integer size along Z (`m_intSizeZ`).
    #[inline]
    pub fn int_size_z(&self) -> usize {
        self.int_size_z
    }

    /// XZ cell scale and Y height scale (`getShapeFromGeometryScale`).
    #[inline]
    pub fn scale(&self) -> Vec4 {
        self.scale
    }

    /// Height samples, row-major along X.
    #[inline]
    pub fn heights(&self) -> &[f32] {
        &self.heights
    }

    /// Sample at grid coordinates `(x, z)`.
    #[inline]
    pub fn height(&self, x: usize, z: usize) -> f32 {
        assert!(
            x < self.int_size_x && z < self.int_size_z,
            "height field sample out of range"
        );
        self.heights[z * self.int_size_x + x]
    }

    /// World-space vertex at grid coordinates `(x, z)`.
    #[inline]
    pub fn vertex(&self, x: usize, z: usize) -> Vec4 {
        Vec4::from_xyz(
            x as f32 * self.scale.x,
            self.height(x, z) * self.scale.y,
            z as f32 * self.scale.z,
        )
    }

    /// Quad diagonal fold of this shape (`hknpHeightFieldShape` quad type).
    #[inline]
    pub fn quad_type(&self) -> QuadType {
        self.quad_type
    }

    /// Optional SDK-style min-max quad tree (`m_boundingVolumeData`).
    #[inline]
    pub fn min_max_tree(&self) -> Option<&MinMaxQuadTree> {
        self.min_max_tree.as_ref()
    }

    /// Inclusive sample min/max over a sub-rectangle, scaled to world Y
    /// (`getMinMaxInRegionInclusive`).
    ///
    /// The default path scans the region directly. An SDK-style quantized
    /// min-max tree is available via [`HeightFieldShape::with_min_max_tree`],
    /// but its `u16` encoding does not answer this query bit-for-bit.
    ///
    /// # Panics
    /// Panics when the region is empty or out of range.
    pub fn get_min_max_in_region_inclusive(
        &self,
        x_min: usize,
        z_min: usize,
        x_max: usize,
        z_max: usize,
    ) -> (f32, f32) {
        assert!(
            x_min <= x_max && z_min <= z_max,
            "height field region corners must not be crossed"
        );
        assert!(
            x_max < self.int_size_x && z_max < self.int_size_z,
            "height field region out of range"
        );
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for z in z_min..=z_max {
            let row = z * self.int_size_x;
            for x in x_min..=x_max {
                let height = self.heights[row + x];
                min = min.min(height);
                max = max.max(height);
            }
        }
        (min * self.scale.y, max * self.scale.y)
    }

    /// World-space vertices of a cell's sub-triangle following
    /// [`QuadType::cell_triangle_indices`] (`hknpHeightFieldShape::getLeafShapes`
    /// triangle subset).
    ///
    /// Returns `None` when the cell or `sub_triangle` is out of range.
    pub fn cell_triangle_vertices(
        &self,
        cell_x: usize,
        cell_z: usize,
        sub_triangle: usize,
    ) -> Option<[Vec4; 3]> {
        if cell_x + 1 >= self.int_size_x || cell_z + 1 >= self.int_size_z {
            return None;
        }
        let indices = self.quad_type.cell_triangle_indices(sub_triangle)?;
        let corners = [
            self.vertex(cell_x, cell_z),
            self.vertex(cell_x + 1, cell_z),
            self.vertex(cell_x, cell_z + 1),
            self.vertex(cell_x + 1, cell_z + 1),
        ];
        Some([
            corners[indices[0]],
            corners[indices[1]],
            corners[indices[2]],
        ])
    }
}

impl Shape for HeightFieldShape {
    fn shape_type(&self) -> ShapeType {
        ShapeType::HeightField
    }

    fn dispatch_type(&self) -> CollisionDispatchType {
        CollisionDispatchType::Composite
    }

    fn flags(&self) -> ShapeFlags {
        ShapeFlags::IS_COMPOSITE_SHAPE | ShapeFlags::IS_HEIGHT_FIELD_SHAPE
    }

    fn aabb(&self) -> Aabb {
        self.aabb
    }

    fn bounding_radius(&self) -> f32 {
        aabb_bounding_radius(&self.aabb)
    }

    fn volume(&self) -> Option<f32> {
        None
    }

    fn mass_properties(&self, config: MassConfig) -> Result<MassProperties, MassError> {
        if config.quality != MassQuality::High || self.int_size_x < 2 || self.int_size_z < 2 {
            return mass_from_aabb(&self.aabb, config);
        }
        let mut properties = Vec::with_capacity((self.int_size_x - 1) * (self.int_size_z - 1) * 2);
        for z in 0..self.int_size_z - 1 {
            for x in 0..self.int_size_x - 1 {
                let p00 = self.vertex(x, z);
                let p10 = self.vertex(x + 1, z);
                let p01 = self.vertex(x, z + 1);
                let p11 = self.vertex(x + 1, z + 1);
                let first = TriangleShape::with_convex_radius(p00, p10, p11, 0.0);
                let second = TriangleShape::with_convex_radius(p00, p11, p01, 0.0);
                properties.push(first.mass_properties(config)?);
                properties.push(second.mass_properties(config)?);
            }
        }
        Ok(MassProperties::combine_all(properties))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3A;

    fn sample_grid() -> Result<HeightFieldShape, HeightFieldError> {
        HeightFieldShape::new(
            3,
            3,
            Vec4::new(1.0, 1.0, 1.0, 1.0),
            vec![0.0, 1.0, 2.0, 3.0, 8.0, 5.0, 6.0, 7.0, 4.0],
        )
    }

    #[test]
    fn dimensions_and_samples() {
        let heightfield = sample_grid().unwrap();
        assert_eq!(heightfield.int_size_x(), 3);
        assert_eq!(heightfield.int_size_z(), 3);
        assert_eq!(heightfield.height(0, 0), 0.0);
        assert_eq!(heightfield.height(1, 1), 8.0);
        assert_eq!(heightfield.vertex(1, 1), Vec4::from_xyz(1.0, 8.0, 1.0));
        assert_eq!(heightfield.vertex(2, 0), Vec4::from_xyz(2.0, 2.0, 0.0));
    }

    #[test]
    fn aabb_reflects_extent_and_height_range() {
        let heightfield = sample_grid().unwrap();
        let aabb = heightfield.aabb();
        assert!(aabb.min.abs_diff_eq(Vec3A::new(0.0, 0.0, 0.0), 0.0));
        assert!(aabb.max.abs_diff_eq(Vec3A::new(2.0, 8.0, 2.0), 0.0));
    }

    #[test]
    fn scale_applies_to_spacing_and_heights() {
        let heightfield = HeightFieldShape::new(
            2,
            2,
            Vec4::new(2.0, 0.5, 3.0, 1.0),
            vec![0.0, 4.0, 8.0, -2.0],
        )
        .unwrap();
        assert_eq!(heightfield.vertex(1, 0), Vec4::from_xyz(2.0, 2.0, 0.0));
        assert_eq!(heightfield.vertex(0, 1), Vec4::from_xyz(0.0, 4.0, 3.0));
        let aabb = heightfield.aabb();
        assert_eq!(aabb.min.y, -1.0);
        assert_eq!(aabb.max.y, 4.0);
    }

    #[test]
    fn validation_errors() {
        assert_eq!(
            HeightFieldShape::new(0, 2, Vec4::ONE, Vec::new()),
            Err(HeightFieldError::InvalidDimensions)
        );
        assert_eq!(
            HeightFieldShape::new(2, 2, Vec4::ONE, vec![0.0; 3]),
            Err(HeightFieldError::LengthMismatch {
                expected: 4,
                actual: 3
            })
        );
        assert_eq!(
            HeightFieldShape::new(2, 2, Vec4::new(0.0, 1.0, 1.0, 1.0), vec![0.0; 4]),
            Err(HeightFieldError::InvalidScale)
        );
    }

    #[test]
    fn is_a_composite_height_field() {
        let heightfield = sample_grid().unwrap();
        assert_eq!(
            heightfield.dispatch_type(),
            CollisionDispatchType::Composite
        );
        assert!(
            heightfield
                .flags()
                .contains(ShapeFlags::IS_HEIGHT_FIELD_SHAPE)
        );
        assert_eq!(heightfield.volume(), None);
    }

    #[test]
    fn cell_triangle_indices_match_sdk_table() {
        // hknpHeightFieldShapeUtils::getCellTriangleIndices fixed tables.
        assert_eq!(
            QuadType::FoldVertices03.cell_triangle_indices(0),
            Some([0, 2, 3])
        );
        assert_eq!(
            QuadType::FoldVertices03.cell_triangle_indices(1),
            Some([3, 1, 0])
        );
        assert_eq!(
            QuadType::FoldVertices12.cell_triangle_indices(0),
            Some([0, 2, 1])
        );
        assert_eq!(
            QuadType::FoldVertices12.cell_triangle_indices(1),
            Some([3, 1, 2])
        );
        assert_eq!(QuadType::FoldVertices03.cell_triangle_indices(2), None);
    }

    #[test]
    fn cell_triangle_vertices_follow_the_fold() {
        // 2x2 grid of zero heights, unit scale: corners 0..3 are
        // (0,0),(1,0),(0,1),(1,1) on the XZ plane.
        let flat = HeightFieldShape::new(2, 2, Vec4::ONE, vec![0.0; 4]).unwrap();
        assert_eq!(flat.quad_type(), QuadType::FoldVertices03);
        assert_eq!(
            flat.cell_triangle_vertices(0, 0, 0).unwrap(),
            [
                Vec4::from_xyz(0.0, 0.0, 0.0),
                Vec4::from_xyz(0.0, 0.0, 1.0),
                Vec4::from_xyz(1.0, 0.0, 1.0),
            ]
        );
        assert_eq!(
            flat.cell_triangle_vertices(0, 0, 1).unwrap(),
            [
                Vec4::from_xyz(1.0, 0.0, 1.0),
                Vec4::from_xyz(1.0, 0.0, 0.0),
                Vec4::from_xyz(0.0, 0.0, 0.0),
            ]
        );

        let folded = HeightFieldShape::with_quad_type(
            2,
            2,
            Vec4::ONE,
            vec![0.0; 4],
            QuadType::FoldVertices12,
        )
        .unwrap();
        assert_eq!(
            folded.cell_triangle_vertices(0, 0, 0).unwrap(),
            [
                Vec4::from_xyz(0.0, 0.0, 0.0),
                Vec4::from_xyz(0.0, 0.0, 1.0),
                Vec4::from_xyz(1.0, 0.0, 0.0),
            ]
        );
        assert_eq!(
            folded.cell_triangle_vertices(0, 0, 1).unwrap(),
            [
                Vec4::from_xyz(1.0, 0.0, 1.0),
                Vec4::from_xyz(1.0, 0.0, 0.0),
                Vec4::from_xyz(0.0, 0.0, 1.0),
            ]
        );
        assert!(flat.cell_triangle_vertices(1, 0, 0).is_none());
        assert!(flat.cell_triangle_vertices(0, 0, 2).is_none());
    }

    #[test]
    fn min_max_region_matches_direct_scan_bitwise() {
        let heightfield = sample_grid().unwrap();
        for z_min in 0..heightfield.int_size_z() {
            for z_max in z_min..heightfield.int_size_z() {
                for x_min in 0..heightfield.int_size_x() {
                    for x_max in x_min..heightfield.int_size_x() {
                        let (shape_min, shape_max) =
                            heightfield.get_min_max_in_region_inclusive(x_min, z_min, x_max, z_max);
                        let mut geom_min = f32::INFINITY;
                        let mut geom_max = f32::NEG_INFINITY;
                        for z in z_min..=z_max {
                            for x in x_min..=x_max {
                                let height = heightfield.height(x, z);
                                geom_min = geom_min.min(height);
                                geom_max = geom_max.max(height);
                            }
                        }
                        assert_eq!(shape_min, geom_min * heightfield.scale().y);
                        assert_eq!(shape_max, geom_max * heightfield.scale().y);
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "height field region out of range")]
    fn min_max_region_rejects_out_of_range() {
        let heightfield = sample_grid().unwrap();
        let _ = heightfield.get_min_max_in_region_inclusive(0, 0, 3, 0);
    }
}
