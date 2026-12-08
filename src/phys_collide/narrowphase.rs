//! Narrow phase: convex-convex contact generation.
//!
//! Port of the convex-convex path of `hknpConvexConvexCollisionDetector`
//! (`Collide/NarrowPhase/Detector/ConvexConvex/`). Dispatch mirrors the SDK's
//! generator table: sphere-sphere uses an analytic contact, capsule-capsule
//! uses a straight port of `hkLineSegmentUtil::capsuleCapsuleManifold` (up to
//! three points) and every other convex pair goes through the face-clip
//! manifold generator (`face_clip` module) with the GJK/EPA single-point path as
//! fallback for edge/vertex contacts and face-less shapes.

use glam::Vec4;

use crate::base_math::{Transform, Vec4Ext};
use crate::phys_shape::{CapsuleShape, Shape, SphereShape};
use crate::phys_types::ShapeType;

use crate::phys_collide::epa;
use crate::phys_collide::face_cache::ShapeFaceCacheSnapshot;
use crate::phys_collide::face_clip::face_clip_manifold_cached;
use crate::phys_collide::gjk;
use crate::phys_collide::manifold::{ContactPoint, Manifold};
use crate::phys_collide::support::{GskFeatures, transform_point, world_support};

/// Generate a contact manifold for a pair of shapes.
///
/// Returns `None` when the shapes are separated by more than `tolerance`, when
/// a shape has no convex support function (mesh/height field/compound), or
/// when the penetration estimate fails.
pub fn collide_with_tolerance(
    shape_a: &dyn Shape,
    transform_a: &Transform,
    shape_b: &dyn Shape,
    transform_b: &Transform,
    tolerance: f32,
) -> Option<Manifold> {
    collide_with_tolerance_seeded(shape_a, transform_a, shape_b, transform_b, tolerance, None).0
}

/// Narrow-phase entry accepting a previous GJK witness list and returning the
/// witnesses produced by this query.
///
/// Sphere-sphere, capsule-capsule and non-convex pairs ignore and produce no
/// seed. The cold path delegates here with `seed = None`, preserving the
/// existing manifold formulas and ordering.
pub(crate) fn collide_with_tolerance_seeded(
    shape_a: &dyn Shape,
    transform_a: &Transform,
    shape_b: &dyn Shape,
    transform_b: &Transform,
    tolerance: f32,
    seed: Option<&GskFeatures>,
) -> (Option<Manifold>, Option<GskFeatures>) {
    collide_with_tolerance_cached(
        shape_a,
        transform_a,
        shape_b,
        transform_b,
        tolerance,
        seed,
        0,
        0,
        None,
    )
}

/// Full narrow-phase context: optional GSK seed and optional per-step face
/// cache. `version_a`/`version_b` must match the keys used to build `cache`;
/// without a cache they are ignored.
#[allow(clippy::too_many_arguments)]
pub(crate) fn collide_with_tolerance_cached(
    shape_a: &dyn Shape,
    transform_a: &Transform,
    shape_b: &dyn Shape,
    transform_b: &Transform,
    tolerance: f32,
    seed: Option<&GskFeatures>,
    version_a: u64,
    version_b: u64,
    cache: Option<&ShapeFaceCacheSnapshot>,
) -> (Option<Manifold>, Option<GskFeatures>) {
    debug_assert!(tolerance >= 0.0 && tolerance.is_finite());
    if !shape_a.is_convex() || !shape_b.is_convex() {
        return (None, None);
    }

    if let (Some(sphere_a), Some(sphere_b)) = (downcast_sphere(shape_a), downcast_sphere(shape_b)) {
        return (
            sphere_sphere(sphere_a, transform_a, sphere_b, transform_b, tolerance),
            None,
        );
    }

    if let (Some(capsule_a), Some(capsule_b)) =
        (downcast_capsule(shape_a), downcast_capsule(shape_b))
    {
        return (
            capsule_capsule(capsule_a, transform_a, capsule_b, transform_b, tolerance),
            None,
        );
    }

    let Some((result, features)) = gjk::closest_points_with_seed(
        shape_a,
        transform_a,
        shape_b,
        transform_b,
        seed.map(|features| features.as_slice()),
    ) else {
        return (None, None);
    };
    let manifold = manifold_from_gjk(
        shape_a,
        transform_a,
        shape_b,
        transform_b,
        &result,
        tolerance,
        version_a,
        version_b,
        cache,
    );
    (manifold, Some(features))
}

#[allow(clippy::too_many_arguments)]
fn manifold_from_gjk(
    shape_a: &dyn Shape,
    transform_a: &Transform,
    shape_b: &dyn Shape,
    transform_b: &Transform,
    result: &gjk::GjkResult,
    tolerance: f32,
    version_a: u64,
    version_b: u64,
    cache: Option<&ShapeFaceCacheSnapshot>,
) -> Option<Manifold> {
    if result.intersects {
        if let Some(penetration) =
            epa::penetration(shape_a, transform_a, shape_b, transform_b, &result.simplex)
        {
            // Reconstruct the signed distance from the EPA witnesses.
            let distance = penetration
                .normal_ba
                .dot3(penetration.point_a - penetration.point_b);
            if distance <= tolerance {
                return face_clip_manifold_cached(
                    shape_a,
                    transform_a,
                    shape_b,
                    transform_b,
                    penetration.normal_ba,
                    tolerance,
                    version_a,
                    version_b,
                    cache,
                )
                .or_else(|| {
                    Some(single_point(
                        penetration.normal_ba,
                        penetration.point_b,
                        distance,
                    ))
                });
            }
            return None;
        }
        return support_estimate(shape_a, transform_a, shape_b, transform_b, tolerance);
    }

    if result.distance <= tolerance {
        return face_clip_manifold_cached(
            shape_a,
            transform_a,
            shape_b,
            transform_b,
            result.normal,
            tolerance,
            version_a,
            version_b,
            cache,
        )
        .or_else(|| Some(single_point(result.normal, result.point_b, result.distance)));
    }
    None
}

/// Generate contacts with zero tolerance (touching or penetrating only).
pub fn collide(
    shape_a: &dyn Shape,
    transform_a: &Transform,
    shape_b: &dyn Shape,
    transform_b: &Transform,
) -> Option<Manifold> {
    collide_with_tolerance(shape_a, transform_a, shape_b, transform_b, 0.0)
}

fn single_point(normal: Vec4, position_on_b: Vec4, distance: f32) -> Manifold {
    Manifold::new(
        normal,
        vec![ContactPoint {
            position: position_on_b,
            distance,
        }],
    )
}

fn downcast_sphere(shape: &dyn Shape) -> Option<&SphereShape> {
    if shape.shape_type() == ShapeType::Sphere {
        shape.as_any().downcast_ref::<SphereShape>()
    } else {
        None
    }
}

fn downcast_capsule(shape: &dyn Shape) -> Option<&CapsuleShape> {
    if shape.shape_type() == ShapeType::Capsule {
        shape.as_any().downcast_ref::<CapsuleShape>()
    } else {
        None
    }
}

/// `hkLineSegmentUtil::capsuleCapsuleManifold` endpoint flags (port keeps the
/// C++ bit values; only used internally).
const CLSLS_POINTA_START: u32 = 1;
const CLSLS_POINTA_END: u32 = 2;
const CLSLS_POINTB_START: u32 = 4;
const CLSLS_POINTB_END: u32 = 8;

/// One contact of the capsule-capsule manifold before manifold assembly.
struct CapsuleContact {
    normal: Vec4,
    position: Vec4,
    distance: f32,
}

/// Port of `hkLineSegmentUtil::capsuleCapsuleManifold` (`Common/Base/Algorithm/
/// Collide/LineSegment/hkLineSegmentUtil.cpp:122`): up to three contact points
/// between two capsules, computed from their core segments and radii.
///
/// The operation order (including the `closestLineSegLineSeg` core, the
/// parallel-case threshold `denom > D1*D2/5` and the endpoint-projection loop)
/// follows the C++ exactly; everything runs in world space here, so no
/// `bTa` transform is applied.
fn capsule_capsule(
    capsule_a: &CapsuleShape,
    transform_a: &Transform,
    capsule_b: &CapsuleShape,
    transform_b: &Transform,
    tolerance: f32,
) -> Option<Manifold> {
    // World-space segment endpoints.
    let endpoint_a0 = transform_point(transform_a, transform_a.rotation, capsule_a.point_a);
    let endpoint_a1 = transform_point(transform_a, transform_a.rotation, capsule_a.point_b);
    let endpoint_b0 = transform_point(transform_b, transform_b.rotation, capsule_b.point_a);
    let endpoint_b1 = transform_point(transform_b, transform_b.rotation, capsule_b.point_b);

    let mut segment_a0 = endpoint_a0;
    let mut segment_a1 = endpoint_a1;
    let mut d_a = segment_a1 - segment_a0;
    let d_b = endpoint_b1 - endpoint_b0;

    let mut r = d_a.dot3(d_b);
    if r < 0.0 {
        r = -r;
        d_a = -d_a;
        core::mem::swap(&mut segment_a0, &mut segment_a1);
    }
    let big_a = segment_a0;
    let big_b = endpoint_b0;
    let mut d_a_current = d_a;
    let mut d_b_current = d_b;

    //
    //  Copy of `hkLineSegmentUtil::closestLineSegLineSeg`
    //
    let d12 = big_b - big_a;
    let s1 = d_a.dot3(d12);
    let s2 = d_b.dot3(d12);
    let d1 = d_a.dot3(d_a);
    let d2 = d_b.dot3(d_b);

    let d1d2 = d1 * d2;
    let denom = (d1d2 - r * r).abs();
    let eps = (d1d2.abs() + r * r) * (f32::EPSILON * 8.0);

    let mut return_value: u32;
    let mut t = s1 * d2 - s2 * r;

    // Step 2
    if t * denom >= denom * denom {
        t = 1.0;
        return_value = CLSLS_POINTA_START;
    } else if t <= 0.0 {
        t = 0.0;
        return_value = CLSLS_POINTA_END;
    } else if denom > eps {
        t /= denom;
        return_value = 0;
    } else {
        t = 1.0;
        return_value = CLSLS_POINTA_START;
    }

    // Step 3
    let mut u = t * r - s2;
    let mut skip_step_4 = false;
    if u >= d2 {
        u = 1.0;
        return_value = CLSLS_POINTB_START;
    } else if u <= 0.0 {
        u = 0.0;
        return_value = CLSLS_POINTB_END;
    } else {
        u /= d2;
        skip_step_4 = true;
    }

    // Step 4
    if !skip_step_4 {
        t = u * r + s1;
        if t <= 0.0 {
            t = 0.0;
            return_value |= CLSLS_POINTA_END;
        } else if t >= d1 {
            t = 1.0;
            return_value |= CLSLS_POINTA_START;
        } else {
            t /= d1;
        }
    }

    //
    //  Calculate the closest point and contact point 0
    //
    let closest_a = big_a + d_a * t;
    let closest_b = big_b + d_b * u;
    let a_minus_b = closest_a - closest_b;

    let radius_sum = capsule_a.radius + capsule_b.radius;
    let ref_dist = f32::EPSILON.max(tolerance);

    let dist = a_minus_b.length3();
    let contact_dist = dist - radius_sum;
    if contact_dist >= ref_dist {
        // Separated beyond the tolerance: only the separating plane exists.
        return None;
    }

    let (dist, sep_normal) = if dist < f32::EPSILON {
        let perpendicular = calculate_perpendicular_vector(d_a);
        (0.0, perpendicular / perpendicular.length3())
    } else {
        (dist, a_minus_b / dist)
    };
    let position = closest_a + sep_normal * (capsule_b.radius - dist);
    let mut contacts = vec![CapsuleContact {
        normal: sep_normal,
        position,
        distance: contact_dist,
    }];

    //
    //  Check if the two lines are parallel; only then extend with the endpoint
    //  projection contacts (`denom / (D1*D2) < sin(angle)` means parallel)
    //
    if denom > 0.2 * d1 * d2 {
        return Some(assemble_capsule_manifold(contacts));
    }

    let inv_d12 = 1.0 / (d1 * d2);
    let inv_d1 = d2 * inv_d12;
    let inv_d2 = d1 * inv_d12;

    let mut closest_a_current = big_a;
    let mut closest_b_current = big_b;
    let mut p_aon_b = -s2;
    let mut p_bon_a = s1;
    let mut i = 0usize;
    let mut mask = CLSLS_POINTA_END | CLSLS_POINTB_END;
    loop {
        if return_value & mask == 0 {
            // Project each endpoint onto the other line.
            let mut projected = true;
            if p_aon_b > 0.0 {
                if p_aon_b > d2 {
                    projected = false;
                } else if p_bon_a > 0.0 {
                    if p_bon_a > d1 {
                        projected = false;
                    } else if p_aon_b * p_aon_b * inv_d2 > p_bon_a * p_bon_a * inv_d1 {
                        closest_a_current += d_a_current * (p_bon_a * inv_d1);
                    } else {
                        closest_b_current += d_b_current * (p_aon_b * inv_d2);
                    }
                } else {
                    closest_b_current += d_b_current * (p_aon_b * inv_d2);
                }
            } else if p_bon_a > 0.0 {
                if p_bon_a > d1 {
                    projected = false;
                } else {
                    closest_a_current += d_a_current * (p_bon_a * inv_d1);
                }
            }

            if projected {
                let a_minus_b = closest_a_current - closest_b_current;
                let ref_dist = radius_sum + tolerance;
                let dist_squared = a_minus_b.dot3(a_minus_b);
                if dist_squared < ref_dist * ref_dist {
                    let dist = dist_squared.sqrt();
                    let sep_normal = if dist_squared > f32::EPSILON {
                        a_minus_b / dist
                    } else {
                        contacts[0].normal
                    };
                    let position = closest_a_current + sep_normal * (capsule_b.radius - dist);
                    contacts.push(CapsuleContact {
                        normal: sep_normal,
                        position,
                        distance: dist - radius_sum,
                    });
                }
            }
        }

        if i == 1 {
            break;
        }
        closest_a_current = segment_a1;
        closest_b_current = endpoint_b1;
        p_aon_b = d2 - p_aon_b - r;
        p_bon_a = d1 - p_bon_a - r;
        d_a_current = -d_a_current;
        d_b_current = -d_b_current;
        i += 1;
        mask = CLSLS_POINTA_START | CLSLS_POINTB_START;
    }

    Some(assemble_capsule_manifold(contacts))
}

fn assemble_capsule_manifold(contacts: Vec<CapsuleContact>) -> Manifold {
    let normal = contacts[0].normal;
    let points = contacts
        .into_iter()
        .map(|contact| ContactPoint {
            position: contact.position,
            distance: contact.distance,
        })
        .collect();
    Manifold::new(normal, points)
}

/// Port of `hkVector4UtilImpl::calculatePerpendicularVector`: a vector
/// perpendicular to `v`'s xyz, chosen by the smaller of `x²+y²` / `x²+z²`.
fn calculate_perpendicular_vector(vector: Vec4) -> Vec4 {
    let length_xy = vector.x * vector.x + vector.y * vector.y;
    let length_xz = vector.x * vector.x + vector.z * vector.z;
    if length_xy < length_xz {
        Vec4::from_xyz(-vector.z, 0.0, vector.x)
    } else {
        Vec4::from_xyz(-vector.y, vector.x, 0.0)
    }
}

fn sphere_sphere(
    sphere_a: &SphereShape,
    transform_a: &Transform,
    sphere_b: &SphereShape,
    transform_b: &Transform,
    tolerance: f32,
) -> Option<Manifold> {
    let center_a = transform_point(transform_a, transform_a.rotation, sphere_a.center);
    let center_b = transform_point(transform_b, transform_b.rotation, sphere_b.center);
    let delta = center_a - center_b;
    let center_distance = delta.length3();
    let normal = if center_distance > 1e-8 {
        delta / center_distance
    } else {
        Vec4::X
    };
    let separation = center_distance - sphere_a.radius - sphere_b.radius;
    if separation > tolerance {
        return None;
    }
    let position = center_b + normal * sphere_b.radius;
    Some(Manifold::new(
        normal,
        vec![ContactPoint {
            position,
            distance: separation,
        }],
    ))
}

/// Fallback used when GJK reports intersection but EPA has no full tetrahedron.
///
/// Uses the center direction and the extreme support points facing each other.
fn support_estimate(
    shape_a: &dyn Shape,
    transform_a: &Transform,
    shape_b: &dyn Shape,
    transform_b: &Transform,
    tolerance: f32,
) -> Option<Manifold> {
    let center_direction = transform_a.translation - transform_b.translation;
    let normal = if center_direction.length3() > 1e-8 {
        center_direction.normalize_or_zero3()
    } else {
        Vec4::X
    };
    // Support points facing each other: A along -normal, B along +normal.
    let point_a = world_support(shape_a, transform_a, -normal)?;
    let point_b = world_support(shape_b, transform_b, normal)?;
    let distance = normal.dot3(point_a - point_b);
    if distance > tolerance {
        return None;
    }
    Some(Manifold::new(
        normal,
        vec![ContactPoint {
            position: point_b,
            distance,
        }],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::base_math::{Quat, Vec4};
    use crate::phys_shape::{BoxShape, CapsuleShape};
    use std::sync::Arc;

    fn sphere(radius: f32) -> Arc<dyn Shape> {
        Arc::new(SphereShape::new(Vec4::ZERO, radius)) as Arc<dyn Shape>
    }

    fn box_shape(half: f32) -> Arc<dyn Shape> {
        Arc::new(BoxShape::with_convex_radius(Vec4::splat(half), 0.0)) as Arc<dyn Shape>
    }

    fn translation(x: f32, y: f32, z: f32) -> Transform {
        Transform::from_quat(Quat::IDENTITY, Vec4::from_xyz(x, y, z))
    }

    #[test]
    fn seeded_narrow_phase_returns_reusable_features() {
        let a = box_shape(1.0);
        let b = box_shape(1.0);
        let ta = Transform::IDENTITY;
        let tb = translation(2.1, 0.0, 0.0);
        let cold = collide_with_tolerance(a.as_ref(), &ta, b.as_ref(), &tb, 0.2)
            .expect("speculative box contact");
        let (initial, features) =
            collide_with_tolerance_seeded(a.as_ref(), &ta, b.as_ref(), &tb, 0.2, None);
        let features = features.expect("convex pair produces GSK features");
        assert_eq!(initial, Some(cold.clone()));

        let (warm, next) =
            collide_with_tolerance_seeded(a.as_ref(), &ta, b.as_ref(), &tb, 0.2, Some(&features));
        let warm = warm.expect("seeded contact");
        assert!(!next.expect("reusable features").is_empty());
        assert_eq!(warm.normal, cold.normal);
        assert_eq!(warm.points.len(), cold.points.len());
        for (left, right) in warm.points.iter().zip(&cold.points) {
            assert_eq!(left.position, right.position);
            assert_eq!(left.distance, right.distance);
        }
    }

    #[test]
    fn overlapping_spheres_generate_analytic_contact() {
        let a = sphere(1.0);
        let b = sphere(1.0);
        let manifold = collide(
            a.as_ref(),
            &Transform::IDENTITY,
            b.as_ref(),
            &translation(1.5, 0.0, 0.0),
        )
        .expect("contact");
        assert_eq!(manifold.num_points(), 1);
        assert!((manifold.normal - Vec4::from_xyz(-1.0, 0.0, 0.0)).length3() < 1e-5);
        let point = manifold.points[0];
        assert!((point.position.x - 0.5).abs() < 1e-5);
        assert!((point.distance + 0.5).abs() < 1e-5);
        assert!(
            manifold
                .point_on_a(0)
                .unwrap()
                .all_equal3(Vec4::from_xyz(1.0, 0.0, 0.0), 1e-5)
        );
    }

    #[test]
    fn separated_spheres_have_no_contact_within_zero_tolerance() {
        let a = sphere(1.0);
        let b = sphere(1.0);
        assert!(
            collide(
                a.as_ref(),
                &Transform::IDENTITY,
                b.as_ref(),
                &translation(3.0, 0.0, 0.0),
            )
            .is_none()
        );
        let manifold = collide_with_tolerance(
            a.as_ref(),
            &Transform::IDENTITY,
            b.as_ref(),
            &translation(3.0, 0.0, 0.0),
            1.0,
        )
        .expect("speculative contact");
        assert_eq!(manifold.points[0].distance, 1.0);
    }

    #[test]
    fn overlapping_boxes_generate_contact() {
        let a = box_shape(1.0);
        let b = box_shape(1.0);
        let manifold = collide(
            a.as_ref(),
            &Transform::IDENTITY,
            b.as_ref(),
            &translation(1.5, 0.0, 0.0),
        )
        .expect("box contact");
        // Face-clip manifold: the full 2 x 2 overlap square.
        assert_eq!(manifold.num_points(), 4);
        let normal = manifold.normal;
        assert!((normal.x + 1.0).abs() < 1e-2, "normal {normal:?}");
        assert!((manifold.points[0].distance + 0.5).abs() < 1e-2);
    }

    #[test]
    fn separated_boxes_respect_tolerance() {
        let a = box_shape(1.0);
        let b = box_shape(1.0);
        // Gap of 1.0 along X.
        assert!(
            collide(
                a.as_ref(),
                &Transform::IDENTITY,
                b.as_ref(),
                &translation(3.0, 0.0, 0.0),
            )
            .is_none()
        );
        let manifold = collide_with_tolerance(
            a.as_ref(),
            &Transform::IDENTITY,
            b.as_ref(),
            &translation(3.0, 0.0, 0.0),
            1.5,
        )
        .expect("speculative contact");
        assert!((manifold.points[0].distance - 1.0).abs() < 1e-2);
    }

    #[test]
    fn capsules_collide() {
        let a = Arc::new(CapsuleShape::new(
            Vec4::from_xyz(0.0, -1.0, 0.0),
            Vec4::from_xyz(0.0, 1.0, 0.0),
            0.5,
        )) as Arc<dyn Shape>;
        let b = Arc::new(CapsuleShape::new(
            Vec4::from_xyz(0.0, -1.0, 0.0),
            Vec4::from_xyz(0.0, 1.0, 0.0),
            0.5,
        )) as Arc<dyn Shape>;
        let manifold = collide(
            a.as_ref(),
            &Transform::IDENTITY,
            b.as_ref(),
            &translation(0.5, 0.0, 0.0),
        )
        .expect("capsule contact");
        assert!((manifold.points[0].distance + 0.5).abs() < 1e-2);
    }

    #[test]
    fn non_convex_shapes_are_skipped() {
        use crate::phys_collide::gjk::tests_support::mesh_shape;
        let mesh = mesh_shape();
        assert!(
            collide(
                mesh.as_ref(),
                &Transform::IDENTITY,
                mesh.as_ref(),
                &Transform::IDENTITY,
            )
            .is_none()
        );
    }

    #[test]
    fn parallel_touching_capsules_produce_end_contact_manifold() {
        // Two side-by-side horizontal capsules touching radially: the
        // exactly-parallel branch clamps to the segment ends (flags
        // POINTA_START | POINTB_START), so the manifold holds the two end
        // contacts; the endpoint projection at the masked end is skipped —
        // faithful to the C++ flag flow.
        let capsule = |x: f32| {
            CapsuleShape::new(
                Vec4::from_xyz(x, 0.0, -1.0),
                Vec4::from_xyz(x, 0.0, 1.0),
                0.5,
            )
        };
        let manifold = collide(
            &capsule(0.0),
            &Transform::IDENTITY,
            &capsule(0.5),
            &Transform::IDENTITY,
        )
        .expect("parallel capsule contact");
        assert_eq!(manifold.num_points(), 2);
        // Normal B → A points from the offset capsule back toward the origin.
        assert!((manifold.normal.x + 1.0).abs() < 1e-5);
        // Both contacts share the penetration depth 0.5 and sit at the two
        // segment ends.
        for point in &manifold.points {
            assert!((point.distance + 0.5).abs() < 1e-5);
        }
        assert!((manifold.points[0].position.z - 1.0).abs() < 1e-5);
        assert!((manifold.points[1].position.z + 1.0).abs() < 1e-5);
    }

    #[test]
    fn crossed_capsules_produce_single_point_manifold() {
        // Two capsules crossing at right angles, cores separated by 0.6 along
        // z (radii 0.5 each): the non-parallel branch emits contact 0 only.
        let capsule_a = CapsuleShape::new(
            Vec4::from_xyz(-1.0, 0.0, 0.0),
            Vec4::from_xyz(1.0, 0.0, 0.0),
            0.5,
        );
        let capsule_b = CapsuleShape::new(
            Vec4::from_xyz(0.25, -1.0, 0.6),
            Vec4::from_xyz(0.25, 1.0, 0.6),
            0.5,
        );
        let manifold = collide(
            &capsule_a,
            &Transform::IDENTITY,
            &capsule_b,
            &Transform::IDENTITY,
        )
        .expect("crossed capsule contact");
        assert_eq!(manifold.num_points(), 1);
        assert!((manifold.points[0].distance + 0.4).abs() < 1e-5);
        // Normal B → A along -z; the contact sits on B's surface between the
        // cores.
        assert!((manifold.normal.z + 1.0).abs() < 1e-5);
        assert!((manifold.points[0].position.z - 0.1).abs() < 1e-5);
    }

    #[test]
    fn separated_capsules_respect_tolerance() {
        let capsule = CapsuleShape::new(
            Vec4::from_xyz(0.0, 0.0, -1.0),
            Vec4::from_xyz(0.0, 0.0, 1.0),
            0.5,
        );
        // Separation 3.0 - 1.0 = 2.0, beyond the tolerance.
        assert!(
            collide(
                &capsule,
                &Transform::IDENTITY,
                &capsule,
                &translation(3.0, 0.0, 0.0),
            )
            .is_none()
        );
        // Separation 1.4, within the 1.5 tolerance: contact 0 plus the
        // unmasked endpoint projection.
        let manifold = collide_with_tolerance(
            &capsule,
            &Transform::IDENTITY,
            &capsule,
            &translation(2.4, 0.0, 0.0),
            1.5,
        )
        .expect("speculative capsule contact");
        assert_eq!(manifold.num_points(), 2);
        for point in &manifold.points {
            assert!((point.distance - 1.4).abs() < 1e-5);
        }
    }
}
