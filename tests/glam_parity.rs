//! glam 实现与 SDK 标量公式的回归门（取代退役的 `simd_parity`）。
//!
//! 期望值全部由公开字段 + 标量 Rust 表达式按 C++ `Fpu` 顺序算得，不依赖
//! 已删除的 legacy 类型。`+ - * /` 与比较要求逐位一致；由 `sin`/`cos`/
//! `sqrt` 或 glam 原生 SIMD 归约派生的值使用容差比较。
//! Determinism 的最终基准仍是 `tests/determinism.rs` (Phase 9 golden trace)。

use glam::{DVec4, Mat3, Quat, Vec3, Vec3A, Vec4};

use proton::math::{Aabb, Mat3Ext, PreciseTransform, QuatExt, Vec4Ext, quat_mul, quat_normalize};

fn bits4(v: Vec4) -> [u32; 4] {
    v.to_array().map(f32::to_bits)
}

fn scalar_dot3(a: Vec4, b: Vec4) -> f32 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

fn scalar_cross3(a: Vec4, b: Vec4) -> Vec4 {
    Vec4::new(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
        0.0,
    )
}

fn scalar_mul_mat(m: Mat3, v: Vec3) -> Vec3 {
    m.x_axis * v.x + m.y_axis * v.y + m.z_axis * v.z
}

/// Special-value pairs: signed zeros, subnormals, infinities, NaN payloads.
const SPECIAL_PAIRS: &[(f32, f32)] = &[
    (0.0, -0.0),
    (-0.0, 0.0),
    (f32::from_bits(1), f32::from_bits(2)),
    (f32::MIN_POSITIVE / 2.0, f32::MIN_POSITIVE),
    (f32::MAX, 2.0),
    (-f32::MAX, -2.0),
    (f32::NAN, 1.0),
    (1.0, f32::NAN),
    (f32::INFINITY, f32::INFINITY),
    (0.0, 0.0),
    (1.0e-8, 3.0),
];

#[test]
fn vec4_ext_matches_scalar_reference() {
    for &(x, y) in SPECIAL_PAIRS {
        let a = Vec4::new(x, y, -x, y);
        let b = Vec4::new(y, x, -y, x);

        assert_eq!(a.dot3(b).to_bits(), scalar_dot3(a, b).to_bits(), "dot3");
        assert_eq!(
            a.horizontal_add3().to_bits(),
            (a.x + a.y + a.z).to_bits(),
            "horizontal_add3"
        );
        assert_eq!(bits4(a.cross3(b)), bits4(scalar_cross3(a, b)), "cross3");
        let len2 = a.x * a.x + a.y * a.y + a.z * a.z;
        assert_eq!(a.length_squared3().to_bits(), len2.to_bits());
        assert_eq!(a.length3().to_bits(), len2.sqrt().to_bits());

        let eps = 1e-3;
        let all_equal =
            (a.x - b.x).abs() <= eps && (a.y - b.y).abs() <= eps && (a.z - b.z).abs() <= eps;
        assert_eq!(a.all_equal3(b, eps), all_equal);

        // Component-wise min/max: glam's SIMD `minps`/`maxps` differ from
        // Rust `f32::min/max` on NaN operands. The engine's sdk-order paths use
        // explicit scalar `f32::min/max` (e.g. Aabb); compare those paths here.
        if !x.is_nan() && !y.is_nan() {
            let min = Vec4::new(a.x.min(b.x), a.y.min(b.y), a.z.min(b.z), a.w.min(b.w));
            let max = Vec4::new(a.x.max(b.x), a.y.max(b.y), a.z.max(b.z), a.w.max(b.w));
            assert_eq!(a.min(b), min, "min");
            assert_eq!(a.max(b), max, "max");
        }
    }

    let v = Vec4::new(3.0, 4.0, 0.0, 7.0);
    let length = v.length3();
    let expected = Vec4::new(v.x / length, v.y / length, v.z / length, v.w);
    assert_eq!(v.normalize_or_zero3(), expected);
    assert_eq!(Vec4::ZERO.normalize_or_zero3(), Vec4::ZERO);

    let mut mutating = v;
    mutating.normalize3();
    // Legacy `normalize3` only divides xyz; w is preserved.
    assert_eq!(mutating, expected);
    assert_eq!(v.normalized3(), mutating);
    assert_eq!(Vec4::ZERO.normalized3(), Vec4::ZERO);

    let mut interpolated = Vec4::ZERO;
    interpolated.set_interpolate(v, Vec4::new(1.0, 2.0, 3.0, 4.0), 0.25);
    let delta = Vec4::new(1.0, 2.0, 3.0, 4.0) - v;
    assert_eq!(interpolated, v + delta * 0.25);
}

#[test]
fn quat_ext_matches_sdk_scalar_formulas() {
    for &(x, y) in &[(0.3f32, 0.4f32), (-0.7f32, 0.1f32)] {
        let axis = Vec4::new(1.0, 2.0, 2.0, 0.0).normalize_or_zero3();
        let angle = x + 0.5 * y.abs();
        let q = Quat::from_axis_angle_sdk(axis, angle);
        let (sin, cos) = (0.5 * angle).sin_cos();
        let imag = axis * sin;
        assert_eq!(
            [q.x.to_bits(), q.y.to_bits(), q.z.to_bits(), q.w.to_bits()],
            [
                imag.x.to_bits(),
                imag.y.to_bits(),
                imag.z.to_bits(),
                cos.to_bits()
            ]
        );

        let direction = Vec4::new(1.0, -2.0, 0.5, 0.0);
        // SDK `_setRotatedDir` formula, computed with fixed scalar order.
        let sdk_rotate = |q: Quat, dir: Vec4, inverse: bool| {
            let imag = q.imag_sdk();
            let t = q.w * q.w - 0.5;
            let cross = if inverse {
                scalar_cross3(dir, imag)
            } else {
                scalar_cross3(imag, dir)
            };
            let mut result = dir * t;
            result += imag * scalar_dot3(imag, dir);
            result += cross * q.w;
            result + result
        };
        assert!(
            q.rotate_sdk(direction)
                .abs_diff_eq(sdk_rotate(q, direction, false), 1e-5)
        );
        assert!(
            q.rotate_inverse_sdk(direction)
                .abs_diff_eq(sdk_rotate(q, direction, true), 1e-5)
        );

        let other = Quat::from_axis_angle_sdk(Vec4::X, y);
        let scalar_product = Quat::from_xyzw(
            q.x * other.w + q.w * other.x + q.y * other.z - q.z * other.y,
            q.y * other.w + q.w * other.y + q.z * other.x - q.x * other.z,
            q.z * other.w + q.w * other.z + q.x * other.y - q.y * other.x,
            q.w * other.w - q.x * other.x - q.y * other.y - q.z * other.z,
        );
        assert!(quat_mul(q, other).abs_diff_eq(scalar_product, 1e-6));
        assert!(
            q.mul_inverse_sdk(other)
                .abs_diff_eq(q * other.inverse(), 0.0)
        );
        assert!(
            q.inverse_mul_sdk(other)
                .abs_diff_eq(q.inverse() * other, 0.0)
        );

        // Matrix round trip must preserve the rotation action (sign of q is free).
        let m = q.to_matrix_sdk();
        let back = Quat::from_matrix_sdk(m);
        let v = Vec3::new(1.0, -2.0, 0.5);
        assert!(back.mul_vec3(v).abs_diff_eq(q.mul_vec3(v), 1e-5));
    }

    let q = Quat::from_xyzw(0.5, -0.5, 1.0e-8, 2.0);
    let length = (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w).sqrt();
    let normalized = quat_normalize(q);
    assert!(normalized.abs_diff_eq(
        Quat::from_xyzw(q.x / length, q.y / length, q.z / length, q.w / length),
        1e-6
    ));
    assert_eq!(
        quat_normalize(Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)),
        Quat::from_xyzw(0.0, 0.0, 0.0, 0.0)
    );
}

#[test]
fn mat3_ext_matches_scalar_reference() {
    // Columns of a symmetric positive-definite matrix and a singular matrix.
    let cases = [
        Mat3::from_cols(
            Vec3::new(2.0, 1.0, 0.0),
            Vec3::new(1.0, 3.0, 1.0),
            Vec3::new(0.0, 1.0, 2.0),
        ),
        Mat3::from_cols(
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::new(2.0, 4.0, 6.0),
            Vec3::new(1.0, 1.0, 1.0),
        ),
        Mat3::IDENTITY,
    ];

    let v = Vec4::new(0.5, -1.5, 2.0, 0.0);
    for m in cases {
        let expected = scalar_mul_mat(m, v.truncate());
        assert_eq!(m.mul_vec_sdk(v.truncate()), expected);
        assert_eq!(m.mul_vec4_sdk(v), expected.extend(0.0));
        assert_eq!(m.rotate_sdk(v), expected.extend(0.0));
        assert_eq!(
            m.rotate_inverse_sdk(v),
            m.transpose().mul_vec_sdk(v.truncate()).extend(0.0)
        );

        let (inv, det) = m.inverse_sdk();
        let r0 = m.y_axis.cross(m.z_axis);
        let r1 = m.z_axis.cross(m.x_axis);
        let r2 = m.x_axis.cross(m.y_axis);
        let scalar_det = m.x_axis.dot(r0);
        assert_eq!(det.to_bits(), scalar_det.to_bits());
        let eps = (f32::EPSILON * (m.x_axis.x.abs() + m.x_axis.y.abs() + m.x_axis.z.abs()))
            * ((m.y_axis.x.abs() + m.y_axis.y.abs() + m.y_axis.z.abs())
                * (m.z_axis.x.abs() + m.z_axis.y.abs() + m.z_axis.z.abs()));
        let det_inv = if scalar_det.abs() > eps {
            1.0 / scalar_det
        } else {
            0.0
        };
        let expected_inv = Mat3::from_cols(
            Vec3::new(r0.x, r1.x, r2.x) * det_inv,
            Vec3::new(r0.y, r1.y, r2.y) * det_inv,
            Vec3::new(r0.z, r1.z, r2.z) * det_inv,
        );
        assert_eq!(inv.to_cols_array(), expected_inv.to_cols_array());

        for row in 0..3 {
            for column in 0..3 {
                let axis = [m.x_axis, m.y_axis, m.z_axis][column];
                let scalar = [axis.x, axis.y, axis.z][row];
                assert_eq!(m.element_sdk(row, column).to_bits(), scalar.to_bits());
            }
        }
    }

    let product = cases[0].mul_mat_sdk(cases[2]);
    assert_eq!(product, cases[0]);

    let from_cols = Mat3::from_cols_sdk(
        Vec4::new(1.0, 0.0, 0.0, 9.0),
        Vec4::new(0.0, 1.0, 0.0, 9.0),
        Vec4::new(0.0, 0.0, 1.0, 9.0),
    );
    assert_eq!(from_cols, Mat3::IDENTITY);

    let mut mutable = Mat3::IDENTITY;
    mutable.set_element_sdk(1, 2, -7.5);
    assert_eq!(mutable.element_sdk(1, 2), -7.5);
}

#[test]
fn aabb_matches_scalar_reference() {
    let mut aabb = Aabb::empty();
    aabb.include_point(Vec4::new(1.0, -2.0, 0.5, 0.0));
    aabb.include_point(Vec4::new(-1.0, 3.0, -0.5, 0.0));
    aabb.include_point(Vec4::new(-0.0, 0.0, f32::NAN, 0.0));

    let mut reference_min = [f32::MAX; 3];
    let mut reference_max = [-f32::MAX; 3];
    for p in [
        [1.0f32, -2.0, 0.5],
        [-1.0, 3.0, -0.5],
        [-0.0, 0.0, f32::NAN],
    ] {
        for i in 0..3 {
            reference_min[i] = reference_min[i].min(p[i]);
            reference_max[i] = reference_max[i].max(p[i]);
        }
    }
    assert_eq!(aabb.min.to_array(), reference_min);
    assert_eq!(aabb.max.to_array(), reference_max);

    let box_ = Aabb::from_corners(Vec3A::new(-1.0, -2.0, -3.0), Vec3A::new(1.0, 2.0, 3.0));
    assert_eq!(box_.center().to_array(), [0.0, 0.0, 0.0]);
    assert_eq!(box_.extents().to_array(), [2.0, 4.0, 6.0]);
    assert_eq!(box_.volume(), 48.0);

    let inner = Aabb::from_corners(Vec3A::ZERO, Vec3A::splat(1.0));
    assert!(inner.overlaps(&Aabb::from_corners(Vec3A::splat(1.0), Vec3A::splat(2.0))));
    assert!(inner.contains(&Aabb::from_corners(Vec3A::splat(0.5), Vec3A::splat(1.0))));
    assert!(inner.contains_point3(Vec3A::splat(1.0)));
    assert!(!inner.contains_point3(Vec3A::new(1.5, 0.5, 0.5)));
}

#[test]
fn precise_transform_matches_double_float_model() {
    let translation = DVec4::new(1_234_567.25, -2_000_003.5, 12.000_000_1, 1.0);
    let precise = PreciseTransform::from_translation_d(Mat3::IDENTITY, translation);
    let model = [
        translation.x as f32 as f64 + (translation.x - translation.x as f32 as f64),
        translation.y as f32 as f64 + (translation.y - translation.y as f32 as f64),
        translation.z as f32 as f64 + (translation.z - translation.z as f32 as f64),
    ];
    let reconstructed = precise.translation_d();
    for (i, &component) in reconstructed.to_array()[..3].iter().enumerate() {
        assert!((component - model[i]).abs() < 1e-6, "axis {i}");
    }

    let mut shifted = PreciseTransform::from_translation_d(
        Mat3::IDENTITY,
        DVec4::new(10_000_000.0, 0.0, 0.0, 1.0),
    );
    shifted.add_translation(Vec4::new(0.25, 0.0, 0.0, 0.0));
    assert!((shifted.translation_d().x - 10_000_000.25).abs() < 1e-4);
    assert_eq!(shifted.translation.x, 10_000_000.0);
    assert!((shifted.translation_adjustment.x - 0.25).abs() < 1e-6);

    let a = PreciseTransform::from_translation_d(
        Mat3::IDENTITY,
        DVec4::new(1_000_000.0, 0.0, 0.0, 1.0),
    );
    let c = PreciseTransform::from_translation_d(
        Mat3::IDENTITY,
        DVec4::new(1_000_002.5, 0.0, 0.0, 1.0),
    );
    let relative = a.relative_to(c);
    assert!((relative.translation.x - 2.5).abs() < 1e-3);

    let point = DVec4::new(1_000_003.5, 0.0, 0.0, 0.0);
    let local = a.inverse_transform_point_d(point);
    assert!((local.x - 3.5).abs() < 1e-3);
    let back = a.transform_point_d(local);
    assert!((back.x - point.x).abs() < 1e-3);
}

#[test]
fn determinism_smoke_repeated_evaluations_agree() {
    let q = Quat::from_axis_angle_sdk(Vec4::new(1.0, 2.0, 2.0, 0.0).normalize_or_zero3(), 0.7);
    let v = Vec4::new(1.0, -2.0, 0.5, 0.0);
    let first = bits4(q.rotate_sdk(v));
    for _ in 0..100 {
        assert_eq!(bits4(q.rotate_sdk(v)), first);
    }
}
