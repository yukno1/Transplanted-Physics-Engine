//! Parametric curves for the PointToPath constraint.
//!
//! Ports `original/.../Data/PointToPath/hknpParametricCurve.h` and
//! `hknpLinearParametricCurve.{h,cpp}`.
//!
//! # Design mapping
//!
//! * The C++ interface reports results through `hkVector4&` out-parameters, and
//!   `getNearestPoint` even passes the *same* vector as input and output. The
//!   port returns them instead (`get_point`, `get_nearest_point`, …), which
//!   keeps the call sites free of aliasing gymnastics.
//! * The curve math uses the `glam`-backed [`Vec4`] / [`crate::base_math::Transform`]
//!   types rather than the packed layout types in
//!   [`crate::phys_solver::constraint_atom::atom`]: a curve is a
//!   `hkReferencedObject`, not part of the packed atom stream.
//! * `clone()` maps to [`ParametricCurve::clone_curve`], returning a fresh
//!   `Arc` so the owning constraint can dedup through the clone map.

use std::fmt::Debug;
use std::sync::Arc;

use glam::Vec4;

use crate::base_math::{Transform, Vec4Ext};

/// `hknpParametricCurve` — the path interface the PointToPath constraint walks.
pub trait ParametricCurve: Debug {
    /// `getPoint(t, pointOnPathOut)` — map a parametric value to a point.
    fn get_point(&self, t: f32) -> Vec4;

    /// `getNearestPoint(t, nearPoint, pointOnPathOut)` — project `near_point`
    /// onto the curve, returning `(parametric value, point on the curve)`.
    fn get_nearest_point(&self, t: f32, near_point: &Vec4) -> (f32, Vec4);

    /// `getTangent(t, tangentOut)` — the normalized tangent at `t`.
    fn get_tangent(&self, t: f32) -> Vec4;

    /// `getStart()` — the smallest parametric value on the curve.
    fn get_start(&self) -> f32;

    /// `getEnd()` — the largest parametric value on the curve.
    fn get_end(&self) -> f32;

    /// `getLengthFromStart(t)` — physical arc length from the start to `t`.
    fn get_length_from_start(&self, t: f32) -> f32;

    /// `getBinormal(t, upOut)` — the normalized "up" for a path.
    ///
    /// Only used when *all* angular degrees of freedom are constrained.
    fn get_binormal(&self, t: f32) -> Vec4;

    /// `isClosedLoop()`.
    fn is_closed_loop(&self) -> bool;

    /// `getPointsToDraw(pathPoints)` — the display points (a copy).
    fn get_points_to_draw(&self) -> Vec<Vec4>;

    /// `transformPoints(transformation)`.
    fn transform_points(&mut self, transformation: &Transform);

    /// `clone()` — an exact copy of the curve.
    fn clone_curve(&self) -> Arc<dyn ParametricCurve>;

    /// Upcast for downcasting a clone back to its concrete type, mirroring
    /// `ConstraintMotor::as_any`.
    fn as_any(&self) -> &dyn std::any::Any;
}

/// `hkMath::hkFloatToInt` — the `cvttss_si32` conversion: truncate toward zero,
/// and anything the conversion cannot represent (NaN, ±inf, out of `i32` range)
/// yields `i32::MIN`. Callers then clamp with `max2(0, …)`, so those inputs all
/// collapse to index 0 exactly as they do in the SDK.
fn hk_float_to_int(v: f32) -> i32 {
    // 2^31, the first value `f32` cannot represent as an `i32` (`i32::MAX as f32`
    // already rounds up to it).
    const LIMIT: f32 = 2_147_483_648.0;
    if v.is_finite() && (-LIMIT..LIMIT).contains(&v) {
        v as i32
    } else {
        i32::MIN
    }
}

/// `hkMath::max2(a, b)`.
fn max2(a: i32, b: i32) -> i32 {
    if a < b { b } else { a }
}

/// `hkVector4Util::calculatePerpendicularVector(v, out)` — pick whichever of
/// the two canonical perpendiculars `(-y, x, 0, 0)` / `(-z, 0, x, 0)` is
/// longer, for numerical stability.
pub(crate) fn calculate_perpendicular_vector(v: Vec4) -> Vec4 {
    let h = Vec4::new(v.x, v.y, v.z, 0.0);
    let d0 = Vec4::new(-h.y, h.x, 0.0, 0.0);
    let d1 = Vec4::new(-h.z, 0.0, h.x, 0.0);
    // `lengthSquared<2>` of the input vs `lengthSquared<4>` of d1 (w is zero).
    let l0 = v.x * v.x + v.y * v.y;
    let l1 = d1.dot(d1);
    if l0 < l1 { d1 } else { d0 }
}

/// `hknpLinearParametricCurve` — a piecewise linear curve.
///
/// The parametric value is the *point index* plus the fractional position along
/// that segment, so `getEnd()` is `points.len() - 1`.
#[derive(Clone, Debug)]
pub struct LinearParametricCurve {
    /// `m_smoothingFactor` — fraction of each segment over which the tangent is
    /// smoothed across a seam. 0.01 by default.
    pub smoothing_factor: f32,
    /// `m_closedLoop`.
    pub closed_loop: bool,
    /// `m_dirNotParallelToTangentAlongWholePath` — the hint direction used when
    /// the tangent is (nearly) parallel to the reference "up".
    pub dir_not_parallel_to_tangent_along_whole_path: Vec4,
    /// `m_points`.
    pub points: Vec<Vec4>,
    /// `m_distance` — cumulative arc length at each point (same length as
    /// `points`).
    pub distance: Vec<f32>,
}

/// How many times [`LinearParametricCurve::get_nearest_point`] re-runs the
/// search after wrapping a closed loop. The SDK recurses instead; the bound only
/// matters for a degenerate two-point closed loop, where the wrapped value never
/// leaves the wrap window and the SDK would recurse until the stack overflows.
const MAX_CLOSED_LOOP_REMAPS: u32 = 4;

impl Default for LinearParametricCurve {
    /// Mirrors the C++ constructor: smoothing 0.01, open loop, hint
    /// `HK_QUADREAL_0100` = `(0,1,0,0)` (the +Y axis).
    fn default() -> Self {
        Self {
            smoothing_factor: 0.01,
            closed_loop: false,
            dir_not_parallel_to_tangent_along_whole_path: Vec4::new(0.0, 1.0, 0.0, 0.0),
            points: Vec::new(),
            distance: Vec::new(),
        }
    }
}

impl LinearParametricCurve {
    /// `addPoint(p)` — append a point and extend the cumulative arc length.
    pub fn add_point(&mut self, p: Vec4) {
        self.points.push(p);
        if self.points.len() == 1 {
            self.distance.push(0.0);
        } else {
            let p0 = self.points[self.points.len() - 2];
            let delta = p - p0;
            let last_dist = self.distance[self.distance.len() - 1];
            self.distance.push(delta.length3() + last_dist);
        }
    }

    /// `getSmoothingFactor()`.
    pub fn get_smoothing_factor(&self) -> f32 {
        self.smoothing_factor
    }

    /// `setSmoothingFactor(smooth)`.
    pub fn set_smoothing_factor(&mut self, smooth: f32) {
        self.smoothing_factor = smooth;
    }

    /// `setClosedLoop(closeLoop)`.
    pub fn set_closed_loop(&mut self, close_loop: bool) {
        self.closed_loop = close_loop;
    }

    /// The straddling-segment search, without the closed-loop wrap.
    fn nearest_point_once(&self, t: f32, near_point: &Vec4) -> (f32, Vec4) {
        // The SDK asserts `m_points.getSize() > 1` here.
        if self.points.len() < 2 {
            let only = self.points.first().copied().unwrap_or(Vec4::ZERO);
            return (0.0, only);
        }

        let mut ia = max2(0, hk_float_to_int(t)) as usize;
        let mut ib = ia + 1;
        if ib >= self.points.len() {
            ib = self.points.len() - 1;
            ia = ib - 1;
        }

        let mut near_proj_ab;
        loop {
            let tangent_ab = self.points[ib] - self.points[ia];

            // Check the first side.
            let from_a = *near_point - self.points[ia];
            near_proj_ab = tangent_ab.dot3(from_a);
            // Between 0 and 1 when the point lies between them; < 0 or > 1 at
            // the boundary cases.
            let tan_len_sqrd = tangent_ab.dot3(tangent_ab);
            near_proj_ab /= tan_len_sqrd;

            if near_proj_ab < 0.0 {
                if ia == 0 {
                    break;
                }
                ia -= 1;
                ib -= 1;
                continue;
            }

            let from_b = *near_point - self.points[ib];
            let check_end_ab = tangent_ab.dot3(from_b);
            if check_end_ab <= 0.0 {
                break;
            }

            let ic = ib + 1;
            if ic >= self.points.len() {
                break;
            }

            let tangent_bc = self.points[ic] - self.points[ib];
            let near_proj_bc = tangent_bc.dot3(from_b);
            if near_proj_bc > 0.0 {
                ia += 1;
                ib += 1;
                continue;
            }

            // Ack, it's in the reflex elbow of a seam: find the segment it is
            // angularly closer to and make the point lie there.
            let tangent_ab = tangent_ab.normalized3();
            let tangent_bc = tangent_bc.normalized3();

            let angle_to_ab = from_b.dot3(tangent_ab);
            let angle_to_bc = from_b.dot3(tangent_bc);

            near_proj_ab = if -angle_to_bc > angle_to_ab {
                0.99
            } else {
                ia += 1;
                ib += 1;
                0.01
            };
            break;
        }

        let mut point = self.points[ia];
        point.set_interpolate(self.points[ia], self.points[ib], near_proj_ab);

        (ia as f32 + near_proj_ab, point)
    }
}

impl ParametricCurve for LinearParametricCurve {
    fn get_point(&self, t: f32) -> Vec4 {
        // The SDK indexes `m_points[ia]` unconditionally.
        if self.points.is_empty() {
            return Vec4::ZERO;
        }
        let ia = max2(0, hk_float_to_int(t));
        let ib = ia + 1;
        if (ib as usize) < self.points.len() {
            let mut point = self.points[ia as usize];
            point.set_interpolate(
                self.points[ia as usize],
                self.points[ib as usize],
                t - ia as f32,
            );
            point
        } else {
            // The SDK reads `m_points[ia]` un-clamped here, which is out of
            // bounds (UB) for `t` past the last point; clamping is a deliberate
            // safety divergence.
            self.points[(ia as usize).min(self.points.len() - 1)]
        }
    }

    fn get_nearest_point(&self, t: f32, near_point: &Vec4) -> (f32, Vec4) {
        let mut t = t;
        let mut result = self.nearest_point_once(t, near_point);

        // For a closed loop the last segment should overlap the first exactly,
        // so two transition points are placed where the body jumps from one end
        // of the path to the other.
        for _ in 0..MAX_CLOSED_LOOP_REMAPS {
            if !self.closed_loop {
                break;
            }
            let end_point = (self.points.len().saturating_sub(1)) as f32;
            let value = result.0;
            if value < 0.25 {
                t = end_point - (1.0 - value);
            } else if value > end_point - 0.25 {
                t = 1.0 - (end_point - value);
            } else {
                break;
            }
            result = self.nearest_point_once(t, near_point);
        }

        result
    }

    fn get_tangent(&self, t: f32) -> Vec4 {
        // The SDK indexes `m_points[ia]` unconditionally.
        if self.points.is_empty() {
            return Vec4::ZERO;
        }
        if self.points.len() == 1 {
            return self.points[0].normalized3();
        }

        let smooth_tolerance = self.smoothing_factor;
        let smooth_tolerance_inv = 1.0 / smooth_tolerance;
        let tt = t;

        // `storeSaturateInt32` is `_mm_cvttps_epi32` — despite the name it does
        // *not* saturate: NaN/±inf/out-of-range all yield `i32::MIN`, exactly
        // like `hkFloatToInt`. Using `hk_float_to_int` keeps that behaviour and
        // avoids the `ia + 1` overflow a Rust `as i32` would cause on `+inf`.
        let t_i = hk_float_to_int(tt);

        let mut ia = max2(0, t_i);
        let mut ib = ia + 1;

        if ib >= self.points.len() as i32 {
            ib = self.points.len() as i32 - 1;
            ia = ib - 1;
        }

        let mut tangent = (self.points[ib as usize] - self.points[ia as usize]).normalized3();

        let mut t_remainder = tt - ia as f32;
        // If we are near a seam, smooth it out a bit.
        if t_remainder < smooth_tolerance && ia > 0 {
            ia -= 1;
            ib -= 1;

            let tangent2 = (self.points[ib as usize] - self.points[ia as usize]).normalized3();

            let interp = 0.5 * (smooth_tolerance - t_remainder) * smooth_tolerance_inv;
            tangent.set_interpolate(tangent, tangent2, interp);
            tangent.normalize3();
        }

        t_remainder = ib as f32 - tt;
        // If we are near a seam, smooth it out a bit.
        if t_remainder < smooth_tolerance && ib < self.points.len() as i32 - 1 {
            ia += 1;
            ib += 1;

            let tangent2 = (self.points[ib as usize] - self.points[ia as usize]).normalized3();

            let interp = 0.5 * (smooth_tolerance - t_remainder) * smooth_tolerance_inv;
            tangent.set_interpolate(tangent, tangent2, interp);
            tangent.normalize3();
        }

        tangent
    }

    fn get_start(&self) -> f32 {
        0.0
    }

    fn get_end(&self) -> f32 {
        (self.points.len() as f32) - 1.0
    }

    fn get_length_from_start(&self, t: f32) -> f32 {
        // The SDK indexes `m_distance[ia - 1]` unconditionally.
        if self.distance.len() < 2 {
            return 0.0;
        }
        let mut ia = max2(0, hk_float_to_int(t));
        let segment_scale = if ia as usize >= self.points.len() - 1 {
            ia = self.points.len() as i32 - 1;
            self.distance[ia as usize] - self.distance[ia as usize - 1]
        } else {
            self.distance[ia as usize + 1] - self.distance[ia as usize]
        };

        self.distance[ia as usize] + (t - ia as f32) * segment_scale
    }

    fn get_binormal(&self, t: f32) -> Vec4 {
        let tangent = self.get_tangent(t);

        // `tangent.dot<3>(identity.getColumn<1>()) < 0.98f`
        let mut up = if tangent.y < 0.98 {
            tangent.cross3(self.dir_not_parallel_to_tangent_along_whole_path)
        } else {
            calculate_perpendicular_vector(tangent)
        };

        up.normalize3();
        up
    }

    fn is_closed_loop(&self) -> bool {
        self.closed_loop
    }

    fn get_points_to_draw(&self) -> Vec<Vec4> {
        self.points.clone()
    }

    fn transform_points(&mut self, transformation: &Transform) {
        for point in &mut self.points {
            *point = transformation.transform_point(*point);
        }
    }

    fn clone_curve(&self) -> Arc<dyn ParametricCurve> {
        let mut clone = self.clone();
        // The C++ clone does `setXYZ_0` on the hint vector.
        clone.dir_not_parallel_to_tangent_along_whole_path.w = 0.0;
        Arc::new(clone)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve(points: &[(f32, f32, f32)]) -> LinearParametricCurve {
        let mut curve = LinearParametricCurve::default();
        for (x, y, z) in points {
            curve.add_point(Vec4::new(*x, *y, *z, 0.0));
        }
        curve
    }

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    fn point_approx(a: Vec4, b: Vec4) -> bool {
        (a - b).length3() < 1e-5
    }

    #[test]
    fn default_matches_ctor() {
        let curve = LinearParametricCurve::default();
        assert_eq!(curve.smoothing_factor, 0.01);
        assert!(!curve.closed_loop);
        // `HK_QUADREAL_0100` — the +Y axis, not +Z.
        assert_eq!(
            curve.dir_not_parallel_to_tangent_along_whole_path,
            Vec4::new(0.0, 1.0, 0.0, 0.0)
        );
        assert!(curve.points.is_empty());
        assert!(curve.distance.is_empty());
    }

    #[test]
    fn add_point_accumulates_arc_length() {
        let curve = curve(&[(0.0, 0.0, 0.0), (3.0, 4.0, 0.0), (3.0, 8.0, 0.0)]);
        assert_eq!(curve.distance, [0.0, 5.0, 9.0]);
        assert_eq!(curve.get_start(), 0.0);
        assert_eq!(curve.get_end(), 2.0);
    }

    #[test]
    fn get_point_interpolates_and_clamps_past_the_end() {
        let curve = curve(&[(0.0, 0.0, 0.0), (2.0, 0.0, 0.0)]);
        assert!(point_approx(
            curve.get_point(0.0),
            Vec4::new(0.0, 0.0, 0.0, 0.0)
        ));
        assert!(point_approx(
            curve.get_point(0.5),
            Vec4::new(1.0, 0.0, 0.0, 0.0)
        ));
        assert!(point_approx(
            curve.get_point(1.0),
            Vec4::new(2.0, 0.0, 0.0, 0.0)
        ));
        // Past the last segment the SDK reads out of bounds (UB); the port
        // clamps to the final point as a safety divergence.
        assert!(point_approx(
            curve.get_point(7.0),
            Vec4::new(2.0, 0.0, 0.0, 0.0)
        ));
        // Negative values clamp the *index* to 0 but keep the negative fraction,
        // so the first segment is extrapolated backwards.
        assert!(point_approx(
            curve.get_point(-3.0),
            Vec4::new(-6.0, 0.0, 0.0, 0.0)
        ));
    }

    #[test]
    fn get_nearest_point_finds_the_straddling_segment() {
        let curve = curve(&[(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 10.0, 0.0)]);
        let near = Vec4::new(4.0, 1.0, 0.0, 0.0);
        let (t, point) = curve.get_nearest_point(0.0, &near);
        assert!(approx(t, 0.4));
        assert!(point_approx(point, Vec4::new(4.0, 0.0, 0.0, 0.0)));

        // A point off the second segment projects onto it.
        let near = Vec4::new(11.0, 4.0, 0.0, 0.0);
        let (t, point) = curve.get_nearest_point(0.0, &near);
        assert!(approx(t, 1.4));
        assert!(point_approx(point, Vec4::new(10.0, 4.0, 0.0, 0.0)));
    }

    #[test]
    fn get_nearest_point_handles_the_reflex_elbow() {
        // A sharp V: the near point sits *behind* the seam (negative y), which
        // is the reflex elbow the SDK special-cases.
        let curve = curve(&[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)]);

        // `-angleToBC > angleToAB` → stay on the first segment at 0.99.
        let near = Vec4::new(1.1, -0.2, 0.0, 0.0);
        let (t, point) = curve.get_nearest_point(0.0, &near);
        assert!(approx(t, 0.99));
        assert!(point_approx(point, Vec4::new(0.99, 0.0, 0.0, 0.0)));

        // The equal-angle case takes the else branch → next segment at 0.01.
        let near = Vec4::new(1.1, -0.1, 0.0, 0.0);
        let (t, point) = curve.get_nearest_point(0.0, &near);
        assert!(approx(t, 1.01));
        assert!(point_approx(point, Vec4::new(1.0, 0.01, 0.0, 0.0)));
    }

    #[test]
    fn closed_loop_wraps_the_parametric_value() {
        // A closed loop: the last segment overlaps the first.
        let mut curve = curve(&[
            (0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
            (10.0, 10.0, 0.0),
            (0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
        ]);
        curve.set_closed_loop(true);
        assert!(curve.is_closed_loop());

        // Near the start of the path the value wraps to the end of the path.
        let near = Vec4::new(0.1, 0.1, 0.0, 0.0);
        let (t, _) = curve.get_nearest_point(0.0, &near);
        assert!(t > 3.0, "expected a wrapped value near the end, got {t}");

        // A search started near the end wraps the other way, to `1 - (end - t)`.
        let near = Vec4::new(8.0, 0.1, 0.0, 0.0);
        let (t, _) = curve.get_nearest_point(3.9, &near);
        assert!(approx(t, 0.8), "expected the upper wrap, got {t}");

        // A point in the middle is unaffected by the wrap.
        let near = Vec4::new(5.0, 1.0, 0.0, 0.0);
        let (t, _) = curve.get_nearest_point(0.0, &near);
        assert!(approx(t, 0.5));
    }

    #[test]
    fn get_tangent_is_normalized_and_smoothed_at_seams() {
        let curve = curve(&[(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 10.0, 0.0)]);
        let tangent = curve.get_tangent(0.5);
        assert!(approx(tangent.length3(), 1.0));
        assert!(point_approx(tangent, Vec4::new(1.0, 0.0, 0.0, 0.0)));

        // Exactly at the seam the two segment tangents are blended.
        let seam = curve.get_tangent(1.0);
        assert!(approx(seam.length3(), 1.0));
        assert!(
            seam.x < 1.0 && seam.y > 0.0,
            "expected a blend, got {seam:?}"
        );

        // With smoothing disabled the tangent is discontinuous at the seam: the
        // value at t == 1.0 belongs to the *following* segment.
        let mut sharp = curve.clone();
        sharp.set_smoothing_factor(0.0);
        let sharp_seam = sharp.get_tangent(1.0);
        assert!(point_approx(sharp_seam, Vec4::new(0.0, 1.0, 0.0, 0.0)));
    }

    #[test]
    fn get_length_from_start_is_piecewise_linear() {
        let curve = curve(&[(0.0, 0.0, 0.0), (3.0, 4.0, 0.0), (3.0, 8.0, 0.0)]);
        assert!(approx(curve.get_length_from_start(0.0), 0.0));
        assert!(approx(curve.get_length_from_start(0.5), 2.5));
        assert!(approx(curve.get_length_from_start(1.0), 5.0));
        assert!(approx(curve.get_length_from_start(1.5), 7.0));
        assert!(approx(curve.get_length_from_start(2.0), 9.0));
        // Past the end the last segment's scale keeps extrapolating.
        assert!(approx(curve.get_length_from_start(3.0), 13.0));
    }

    #[test]
    fn get_binormal_is_perpendicular_to_the_tangent() {
        let curve = curve(&[(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)]);
        let up = curve.get_binormal(0.5);
        assert!(approx(up.length3(), 1.0));
        assert!(approx(up.dot3(curve.get_tangent(0.5)), 0.0));
        // `tangent.cross(dir)` with tangent +X and dir +Y is +Z.
        assert!(point_approx(up, Vec4::new(0.0, 0.0, 1.0, 0.0)));
    }

    #[test]
    fn get_binormal_falls_back_when_the_tangent_is_near_up() {
        // A tangent parallel to +Y takes the perpendicular-vector branch.
        let curve = curve(&[(0.0, 0.0, 0.0), (0.0, 10.0, 0.0)]);
        let up = curve.get_binormal(0.5);
        assert!(approx(up.length3(), 1.0));
        assert!(approx(up.dot3(curve.get_tangent(0.5)), 0.0));
    }

    #[test]
    fn transform_points_moves_every_point() {
        let mut curve = curve(&[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]);
        let transform = Transform::from_quat(
            crate::base_math::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            Vec4::new(0.0, 0.0, 1.0, 0.0),
        );
        curve.transform_points(&transform);
        assert!(point_approx(curve.points[0], Vec4::new(0.0, 0.0, 1.0, 0.0)));
        assert!(point_approx(curve.points[1], Vec4::new(0.0, 1.0, 1.0, 0.0)));
        // The transform does not change the (already computed) arc length table.
        assert_eq!(curve.distance, [0.0, 1.0]);
    }

    #[test]
    fn clone_is_independent() {
        let mut curve = curve(&[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]);
        curve.set_smoothing_factor(0.25);
        // A caller-written w is dropped by the clone (`setXYZ_0`).
        curve.dir_not_parallel_to_tangent_along_whole_path.w = 3.0;
        let clone = curve.clone_curve();
        curve.add_point(Vec4::new(2.0, 0.0, 0.0, 0.0));
        curve.set_smoothing_factor(0.5);

        let clone = clone
            .as_any()
            .downcast_ref::<LinearParametricCurve>()
            .expect("clone_curve returns a LinearParametricCurve");
        assert_eq!(clone.points.len(), 2);
        assert_eq!(clone.smoothing_factor, 0.25);
        assert_eq!(clone.dir_not_parallel_to_tangent_along_whole_path.w, 0.0);
    }
}
