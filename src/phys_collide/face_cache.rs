//! Per-step, per-shape cache of nominal polygon faces for face-clip queries.
//!
//! The face-clip generator enumerates a shape's nominal faces for every
//! candidate pair. In scenes where one shape meets many others (a ground box
//! under a stack, for example) the same face list is rebuilt repeatedly. This
//! module builds one read-only snapshot per world step, keyed by shape
//! identity and body version, and lets the narrow phase reuse those faces.
//!
//! The cache is opt-in (`WorldCinfo::with_shape_face_cache`), never changes
//! face order or values, and is not a port of an SDK structure: the SDK's
//! `hknpShape` face cache and shape-key internals are not available here.

use std::sync::Arc;

use crate::phys_shape::{Shape, ShapeFace, has_polytope_faces, polytope_faces_into};

/// Identity of one cached face list.
///
/// The pointer comes from the `Arc` held by the world body, and the version
/// comes from that body's shape slot so a replaced shape never reuses stale
/// faces. The `Arc` is retained in the snapshot as well, which prevents the
/// allocator from handing the same address to a different shape while the
/// snapshot is alive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ShapeFaceCacheKey {
    shape: usize,
    version: u64,
}

impl ShapeFaceCacheKey {
    fn new(shape: &Arc<dyn Shape>, version: u64) -> Self {
        Self::from_ptr(Arc::as_ptr(shape) as *const () as usize, version)
    }

    fn from_ptr(shape: usize, version: u64) -> Self {
        Self { shape, version }
    }
}

/// Read-only face snapshot for one world step.
#[derive(Clone, Debug, Default)]
pub(crate) struct ShapeFaceCacheSnapshot {
    entries: Vec<(ShapeFaceCacheKey, Arc<dyn Shape>, Vec<ShapeFace>)>,
}

impl ShapeFaceCacheSnapshot {
    /// Build a snapshot from the shapes present in this step's candidates.
    ///
    /// Iteration order follows the input, so the snapshot is deterministic.
    /// Shapes without polygon faces (spheres, capsules, face-less hulls) are
    /// skipped; they keep the existing face-less decline path in face-clip.
    pub(crate) fn from_shapes(shapes: impl IntoIterator<Item = (Arc<dyn Shape>, u64)>) -> Self {
        let mut entries = Vec::new();
        for (shape, version) in shapes {
            let key = ShapeFaceCacheKey::new(&shape, version);
            if entries.iter().any(|(entry, _, _)| *entry == key) {
                continue;
            }
            if !has_polytope_faces(shape.as_ref()) {
                continue;
            }
            let mut faces = Vec::new();
            if polytope_faces_into(shape.as_ref(), &mut faces) {
                entries.push((key, shape, faces));
            }
        }
        Self { entries }
    }

    /// Faces for `shape` in this step, or `None` when it was not cached.
    ///
    /// Accepts `&dyn Shape` so the narrow phase can query it without owning
    /// the `Arc`; the retained `Arc` is still checked by pointer identity.
    pub(crate) fn faces_for(&self, shape: &dyn Shape, version: u64) -> Option<&[ShapeFace]> {
        let ptr = shape as *const dyn Shape as *const () as usize;
        let key = ShapeFaceCacheKey::from_ptr(ptr, version);
        self.entries
            .iter()
            .find(|(entry, cached_shape, _)| {
                *entry == key && Arc::as_ptr(cached_shape) as *const () as usize == ptr
            })
            .map(|(_, _, faces)| faces.as_slice())
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use glam::Vec4;

    use super::*;
    use crate::base_math::Vec4Ext;
    use crate::phys_shape::{BoxShape, CylinderShape, Shape, SphereShape};

    fn box_arc() -> Arc<dyn Shape> {
        Arc::new(BoxShape::with_convex_radius(Vec4::splat(1.0), 0.0)) as Arc<dyn Shape>
    }

    #[test]
    fn deduplicates_same_shape_and_version() {
        let shape = box_arc();
        let snapshot =
            ShapeFaceCacheSnapshot::from_shapes([(Arc::clone(&shape), 7), (Arc::clone(&shape), 7)]);
        assert_eq!(snapshot.len(), 1);
        assert!(snapshot.faces_for(shape.as_ref(), 7).is_some());
    }

    #[test]
    fn version_mismatch_is_a_miss() {
        let shape = box_arc();
        let snapshot = ShapeFaceCacheSnapshot::from_shapes([(Arc::clone(&shape), 7)]);
        assert!(snapshot.faces_for(shape.as_ref(), 7).is_some());
        assert!(snapshot.faces_for(shape.as_ref(), 8).is_none());
    }

    #[test]
    fn distinct_shapes_keep_first_seen_order() {
        let a = box_arc();
        let b = Arc::new(CylinderShape::with_params(
            Vec4::from_xyz(0.0, 0.0, -1.0),
            Vec4::from_xyz(0.0, 0.0, 1.0),
            0.5,
            8,
            0.0,
        )) as Arc<dyn Shape>;
        let snapshot = ShapeFaceCacheSnapshot::from_shapes([
            (Arc::clone(&a), 1),
            (Arc::clone(&b), 2),
            (Arc::clone(&a), 1),
        ]);
        assert_eq!(snapshot.len(), 2);
        let a_faces = snapshot.faces_for(a.as_ref(), 1).unwrap();
        let b_faces = snapshot.faces_for(b.as_ref(), 2).unwrap();
        assert_eq!(a_faces.len(), 6);
        assert_eq!(b_faces.len(), 10);
    }

    #[test]
    fn faceless_shapes_are_skipped() {
        let sphere = Arc::new(SphereShape::new(Vec4::ZERO, 1.0)) as Arc<dyn Shape>;
        let snapshot = ShapeFaceCacheSnapshot::from_shapes([(Arc::clone(&sphere), 1)]);
        assert_eq!(snapshot.len(), 0);
        assert!(snapshot.faces_for(sphere.as_ref(), 1).is_none());
    }
}
