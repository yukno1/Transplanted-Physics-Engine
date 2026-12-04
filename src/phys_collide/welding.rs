//! Neighbour-contact welding (`hknpNeighborWeldingUtil` / `hknpWeldingUtil`
//! subset).
//!
//! The SDK welds several manifolds of one master body: a contact whose point
//! is only a small step above an already-solved contact gets the master's
//! normal, and its points are reprojected onto the new plane. This removes the
//! spurious edge normal when an object slides across adjacent surface tiles.
//!
//! # Reduction from the SDK
//!
//! - The narrow phase here is convex-convex only and emits exactly one
//!   [`Manifold`] per body pair, so there are no mesh leaf shape keys. The
//!   caller groups manifolds by their `body_a` (the lower pair id) to form the
//!   SDK's "master body + neighbour manifolds" set.
//! - Only the neighbour-weld branch is ported: `radiusB = 0`,
//!   `distanceCorrection = 0`, no motion welding and no TOI ghost planes.
//! - `triangle_normal` is the master's face normal when available, otherwise
//!   the manifold's own normal (the SDK uses the contacted triangle normal).
//! - This module is crate-private and opt-in; the public manifold types are
//!   unchanged.

use crate::base_math::{Vec4, Vec4Ext};
use crate::phys_collide::manifold::Manifold;
use crate::phys_types::BodyId;

/// One manifold taking part in a neighbour-weld group.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WeldCandidate {
    /// Index into the caller's manifold slice (used to write results back).
    pub(crate) manifold_index: usize,
    /// Master body (the shared `body_a` of the group).
    pub(crate) body_a: BodyId,
    /// The other body in the pair; part of the deterministic sort key.
    pub(crate) body_b: BodyId,
    /// Current manifold normal (B → A).
    pub(crate) normal: Vec4,
    /// Representative contact point in world space (the SDK's GSK position).
    pub(crate) anchor: Vec4,
    /// Master face normal used by the SDK's three-way normal selection.
    pub(crate) triangle_normal: Vec4,
    /// Convex radius of the master shape.
    pub(crate) radius_a: f32,
    /// Whether this candidate was welded by an earlier manifold.
    pub(crate) welded: bool,
    /// Normal chosen when this candidate was welded.
    pub(crate) welded_normal: Vec4,
}

/// Lower bound for the signed distance after reprojection. Mirror of the SDK
/// passing `hkSimdReal_MinusMax` for neighbour welding (no ghost planes).
const MINIMUM_DISTANCE: f32 = f32::MIN;

/// Reproject a manifold's contact points from `manifold.normal` onto
/// `new_normal` using the SDK's `_applyModifiedNormal` with
/// `offsetDistance = false` and `radiusB = 0`.
///
/// The SDK converts each point to the master surface (adding `radius_a`),
/// then back onto the new plane (subtracting `radius_a` scaled by the normal
/// dot product). When the normals are bitwise equal the function returns
/// immediately, exactly like the SDK's early-out.
pub(crate) fn apply_modified_normal(manifold: &mut Manifold, new_normal: Vec4, radius_a: f32) {
    let old = manifold.normal;
    if bits3(old) == bits3(new_normal) {
        return;
    }
    if !normal_is_valid(new_normal) || !normal_is_valid(old) {
        return;
    }
    // `product = abs(old · new)`; SDK clamps it to positive to keep the
    // reprojection distance non-negative.
    let product = old.dot3(new_normal).abs();
    for point in &mut manifold.points {
        let old_radius_corrected = point.distance + radius_a;
        let new_radius_corrected = old_radius_corrected * product;
        // Walk back to the master surface along the old normal, then forward
        // onto the welded plane along the new normal.
        point.position =
            point.position + old * old_radius_corrected - new_normal * new_radius_corrected;
        point.distance = (new_radius_corrected - radius_a).max(MINIMUM_DISTANCE);
    }
    manifold.normal = new_normal;
}

/// Weld a group of manifolds sharing one master body. Returns the number of
/// manifolds that were welded.
///
/// Sort and pairing mirror `hknpNeighborWeldingUtil::neighborWeld`: for each
/// candidate `i` (as master), every later unwelded candidate `j` whose anchor
/// is at most `tolerance` above the master plane is welded to a normal chosen
/// from the master, the candidate's own and the candidate's face normal.
pub(crate) fn weld_group(candidates: &mut [WeldCandidate], tolerance: f32) -> usize {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return 0;
    }
    candidates.sort_by(|a, b| {
        a.body_b
            .cmp(&b.body_b)
            .then_with(|| bits3(a.anchor).cmp(&bits3(b.anchor)))
            .then_with(|| a.manifold_index.cmp(&b.manifold_index))
    });

    let mut welded = 0usize;
    for i in 0..candidates.len() {
        let master_body = candidates[i].body_a;
        let master_normal = candidates[i].normal;
        if !normal_is_valid(master_normal) {
            continue;
        }
        let master_anchor = candidates[i].anchor;
        let triangle_normal_a = candidates[i].triangle_normal;
        for candidate in candidates.iter_mut().skip(i + 1) {
            if candidate.body_a != master_body
                || candidate.welded
                || !normal_is_valid(candidate.normal)
            {
                continue;
            }
            // A point sticking out above the master plane cannot be shielded.
            let pos_diff = candidate.anchor - master_anchor;
            if master_normal.dot3(pos_diff) > tolerance {
                continue;
            }
            let normal_j = candidate.normal;
            let triangle_normal_j = if normal_is_valid(candidate.triangle_normal) {
                candidate.triangle_normal
            } else {
                triangle_normal_a
            };
            let normal_dot_master = normal_j.dot3(master_normal);
            let normal_dot_triangle = normal_j.dot3(triangle_normal_j);
            let triangle_dot_triangle = master_normal.dot3(triangle_normal_j);
            let mut chosen = normal_j;
            if triangle_dot_triangle > normal_dot_master {
                chosen = triangle_normal_j;
            }
            if normal_dot_master > normal_dot_triangle {
                chosen = master_normal;
            }
            if !normal_is_valid(chosen) {
                continue;
            }
            candidate.welded = true;
            candidate.normal = chosen;
            candidate.welded_normal = chosen;
            welded += 1;
        }
    }
    welded
}

fn bits3(vector: Vec4) -> [u32; 3] {
    [vector.x.to_bits(), vector.y.to_bits(), vector.z.to_bits()]
}

fn normal_is_valid(normal: Vec4) -> bool {
    normal.x.is_finite()
        && normal.y.is_finite()
        && normal.z.is_finite()
        && normal.dot3(normal) > 1e-12
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(index: usize, body_b: u64, normal: Vec4, anchor: Vec4) -> WeldCandidate {
        WeldCandidate {
            manifold_index: index,
            body_a: BodyId::new(1),
            body_b: BodyId::new(body_b),
            normal,
            anchor,
            triangle_normal: Vec4::ZERO,
            radius_a: 0.0,
            welded: false,
            welded_normal: Vec4::ZERO,
        }
    }

    fn bits_vec(vector: Vec4) -> [u32; 4] {
        [
            vector.x.to_bits(),
            vector.y.to_bits(),
            vector.z.to_bits(),
            vector.w.to_bits(),
        ]
    }

    #[test]
    fn apply_modified_normal_is_identity_for_equal_normals() {
        let mut manifold = Manifold::new(
            Vec4::Y,
            vec![
                crate::phys_collide::manifold::ContactPoint {
                    position: Vec4::from_xyz(1.0, 2.0, 3.0),
                    distance: -0.01,
                },
                crate::phys_collide::manifold::ContactPoint {
                    position: Vec4::from_xyz(-4.0, 5.0, 6.0),
                    distance: 0.02,
                },
            ],
        );
        let before: Vec<_> = manifold
            .points
            .iter()
            .map(|p| (bits_vec(p.position), p.distance.to_bits()))
            .collect();
        apply_modified_normal(&mut manifold, Vec4::Y, 0.1);
        let after: Vec<_> = manifold
            .points
            .iter()
            .map(|p| (bits_vec(p.position), p.distance.to_bits()))
            .collect();
        assert_eq!(before, after);
    }

    #[test]
    fn apply_modified_normal_matches_sdk_formula() {
        let mut manifold = Manifold::new(
            Vec4::Y,
            vec![crate::phys_collide::manifold::ContactPoint {
                position: Vec4::from_xyz(1.0, 2.0, 3.0),
                distance: 0.5,
            }],
        );
        let radius_a = 0.25;
        let new_normal = Vec4::X;
        apply_modified_normal(&mut manifold, new_normal, radius_a);
        // product = abs(Y·X) = 0; old_rc = 0.75; new_rc = 0.
        // surface_on_a = (1,2,3) + Y*0.75 = (1,2.75,3);
        // new position = surface_on_a - X*0 = (1,2.75,3);
        // new distance = max(0 - 0.25, f32::MIN) = -0.25.
        assert_eq!(manifold.normal, new_normal);
        assert_eq!(manifold.points[0].position, Vec4::from_xyz(1.0, 2.75, 3.0));
        assert_eq!(manifold.points[0].distance, -0.25);
    }

    #[test]
    fn apply_modified_normal_preserves_point_on_master_surface() {
        let mut manifold = Manifold::new(
            Vec4::Y,
            vec![crate::phys_collide::manifold::ContactPoint {
                position: Vec4::from_xyz(0.0, 1.0, 0.0),
                distance: -0.05,
            }],
        );
        let radius_a = 0.1;
        // position + old_normal*(distance + radius_a) = (0, 1.05, 0)
        let surface_before = manifold.points[0].position
            + manifold.normal * (manifold.points[0].distance + radius_a);
        let tilted = Vec4::from_xyz(0.6, 0.8, 0.0);
        apply_modified_normal(&mut manifold, tilted, radius_a);
        let surface_after = manifold.points[0].position
            + manifold.normal * (manifold.points[0].distance + radius_a);
        assert!((surface_before - surface_after).length3() < 1e-6);
    }

    #[test]
    fn weld_group_welds_small_step_and_skips_large_step() {
        let mut small = [
            candidate(0, 2, Vec4::Y, Vec4::ZERO),
            candidate(
                1,
                3,
                Vec4::from_xyz(0.1, 0.99, 0.0).normalize_or_zero3(),
                Vec4::from_xyz(0.0, 0.01, 0.0),
            ),
        ];
        // In this reduction the "face normal" is the master's manifold normal
        // shared by the whole group (no mesh leaf normal is available).
        for c in &mut small {
            c.triangle_normal = Vec4::Y;
        }
        assert_eq!(weld_group(&mut small, 0.02), 1);
        assert!(small[1].welded);
        assert_eq!(small[1].normal, Vec4::Y);

        let mut large = [
            candidate(0, 2, Vec4::Y, Vec4::ZERO),
            candidate(1, 3, Vec4::Y, Vec4::from_xyz(0.0, 0.5, 0.0)),
        ];
        assert_eq!(weld_group(&mut large, 0.02), 0);
        assert!(!large[1].welded);
    }

    #[test]
    fn weld_group_is_deterministic_regardless_of_input_order() {
        let build = |reverse: bool| {
            let mut group = vec![
                candidate(0, 4, Vec4::Y, Vec4::from_xyz(0.0, 0.0, 0.0)),
                candidate(1, 2, Vec4::Y, Vec4::from_xyz(0.01, 0.0, 0.0)),
                candidate(2, 3, Vec4::Y, Vec4::from_xyz(0.02, 0.0, 0.0)),
            ];
            for c in &mut group {
                c.triangle_normal = Vec4::Y;
            }
            if reverse {
                group.reverse();
            }
            assert_eq!(weld_group(&mut group, 0.05), 2);
            group
                .into_iter()
                .map(|c| (c.manifold_index, c.welded, bits_vec(c.welded_normal)))
                .collect::<Vec<_>>()
        };
        assert_eq!(build(false), build(true));
    }

    #[test]
    fn weld_group_ignores_non_finite_normals_and_negative_tolerance() {
        let mut group = [
            candidate(0, 2, Vec4::Y, Vec4::ZERO),
            candidate(1, 3, Vec4::splat(f32::NAN), Vec4::ZERO),
        ];
        assert_eq!(weld_group(&mut group, 0.05), 0);
        assert_eq!(weld_group(&mut group, -1.0), 0);
    }
}
