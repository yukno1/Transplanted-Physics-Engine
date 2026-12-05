//! Support-function plumbing shared by GJK and EPA.
//!
//! `Transform` stays legacy per the migration boundary convention
//! (`docs/refactor-glam-plan.md` 步骤 2 惯例①)；本模块在边界把 rotation/translation
//! 逐位转成 glam 后全程 glam 运算，公式与 legacy `Mat3::mul_vec` /
//! `Mat3::rotate_inverse` / `Transform::transform_point` 逐位一致。

use glam::{Mat3, Vec3, Vec4};

use crate::base_math::{Mat3Ext, Transform, Vec4Ext};
use crate::phys_shape::Shape;

/// legacy `Mat3::rotate_inverse`（`matrix3.rs:133-135`）的 glam 版本：
/// `xyz` 分量为各列与 `v` 的 `dot3`（固定加法顺序），`w` 恒为零。
#[inline]
pub(crate) fn inverse_rotate(rotation: Mat3, v: Vec4) -> Vec4 {
    Vec4::from_xyz(
        rotation.x_axis.dot(v.truncate()),
        rotation.y_axis.dot(v.truncate()),
        rotation.z_axis.dot(v.truncate()),
    )
}

/// legacy `Transform::transform_point`（`transform.rs:88-90`，
/// `R * p + t` 列展开顺序）的 glam 版本，逐位一致。
#[inline]
pub(crate) fn transform_point(transform: &Transform, rotation: Mat3, point: Vec4) -> Vec4 {
    let rotated = rotation.mul_vec_sdk(Vec3::new(point.x, point.y, point.z));
    Vec4::new(rotated.x, rotated.y, rotated.z, 0.0) + transform.translation
}

/// legacy `Transform::inverse_transform_point`（`R^T * (p - t)`）的 glam
/// 版本，与 [`transform_point`] 互为逆变换，供 GSK 缓存保存局部 witness。
#[inline]
pub(crate) fn inverse_transform_point(transform: &Transform, point: Vec4) -> Vec4 {
    let translated = Vec4::new(
        point.x - transform.translation.x,
        point.y - transform.translation.y,
        point.z - transform.translation.z,
        0.0,
    );
    inverse_rotate(transform.rotation, translated)
}

/// One cached GJK witness pair in the two shapes' local spaces.
///
/// The SDK GSK cache stores shape vertex IDs; the Rust support API only
/// exposes points, so the reduced cache stores local witness points instead.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LocalWitness {
    pub point_a: Vec4,
    pub point_b: Vec4,
}

/// Cached witness list produced by one GJK query and reusable as the next
/// query's starting simplex.
pub(crate) type GskFeatures = Vec<LocalWitness>;

impl LocalWitness {
    fn is_finite(self) -> bool {
        [self.point_a.x, self.point_a.y, self.point_a.z]
            .iter()
            .all(|v| v.is_finite())
            && [self.point_b.x, self.point_b.y, self.point_b.z]
                .iter()
                .all(|v| v.is_finite())
    }
}

/// Convert the final GJK simplex into local witnesses for the next step.
pub(crate) fn local_witnesses(
    simplex: &[SupportVertex],
    transform_a: &Transform,
    transform_b: &Transform,
) -> Vec<LocalWitness> {
    simplex
        .iter()
        .map(|vertex| LocalWitness {
            point_a: inverse_transform_point(transform_a, vertex.point_a),
            point_b: inverse_transform_point(transform_b, vertex.point_b),
        })
        .collect()
}

/// Restore cached witnesses into world-space Minkowski simplex vertices.
///
/// Non-finite and duplicate entries are dropped. The returned points are
/// still valid Minkowski-difference points after a transform change, so GJK's
/// own support-progress and duplicate checks decide whether the seed helps.
pub(crate) fn restore_witnesses(
    witnesses: &[LocalWitness],
    transform_a: &Transform,
    transform_b: &Transform,
) -> Vec<SupportVertex> {
    let mut simplex = Vec::with_capacity(witnesses.len().min(4));
    for witness in witnesses.iter().take(4) {
        if !witness.is_finite() {
            continue;
        }
        let point_a = transform_point(transform_a, transform_a.rotation, witness.point_a);
        let point_b = transform_point(transform_b, transform_b.rotation, witness.point_b);
        let minkowski = point_a - point_b;
        if !minkowski.x.is_finite() || !minkowski.y.is_finite() || !minkowski.z.is_finite() {
            continue;
        }
        if simplex
            .iter()
            .any(|vertex: &SupportVertex| (vertex.minkowski - minkowski).length_squared3() <= 1e-12)
        {
            continue;
        }
        simplex.push(SupportVertex {
            minkowski,
            point_a,
            point_b,
        });
    }
    simplex
}

/// World-space support point of a convex shape in world direction `direction`.
///
/// Returns `None` for shapes without a support function (composites, meshes).
pub(crate) fn world_support(
    shape: &dyn Shape,
    transform: &Transform,
    direction: Vec4,
) -> Option<Vec4> {
    let rotation = transform.rotation;
    let local_direction = inverse_rotate(rotation, direction);
    shape
        .support(local_direction)
        .map(|point| transform_point(transform, rotation, point))
}

/// Both sides of a Minkowski-difference support point.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SupportVertex {
    /// `support_a(direction) - support_b(-direction)`.
    pub minkowski: Vec4,
    /// Witness point on shape A.
    pub point_a: Vec4,
    /// Witness point on shape B.
    pub point_b: Vec4,
}

/// Compute a Minkowski-difference support vertex in `direction`.
pub(crate) fn support_vertex(
    shape_a: &dyn Shape,
    transform_a: &Transform,
    shape_b: &dyn Shape,
    transform_b: &Transform,
    direction: Vec4,
) -> Option<SupportVertex> {
    let point_a = world_support(shape_a, transform_a, direction)?;
    let point_b = world_support(shape_b, transform_b, -direction)?;
    Some(SupportVertex {
        minkowski: point_a - point_b,
        point_a,
        point_b,
    })
}
