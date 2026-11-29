//! `base-math` — vectors, quaternions, matrices, transforms and AABBs.
//!
//! Rust port of the core math layer in
//! `original/Common/Source/Common/Base/Math/` (migration Phase 2, README §4).
//!
//! # glam 主体
//!
//! 数学层已迁移到 [`glam`]（`docs/refactor-glam-plan.md`）。本模块提供：
//!
//! * **glam re-exports** — canonical types: [`Vec4`], [`Vec3A`], [`Quat`],
//!   [`Mat3`], [`Affine3A`], [`BVec4`], [`DVec4`].
//! * **SDK 语义薄封装** — [`Vec4Ext`], [`QuatExt`], [`Mat3Ext`]，仅在需要
//!   复现 C++ `Fpu` 标量运算顺序或补齐 glam 缺失语义（如 `w = 0` 的
//!   `from_xyz`、零向量归一化）时使用。
//! * **无 glam 对应物的保留类型** — [`Aabb`]（xyz-only 比较、空盒语义）与
//!   [`PreciseTransform`]（double-float 补偿加法）。
//! * **glam-backed 刚体变换** — [`Transform`]（`Mat3` + `Vec4`）。
//!
//! 旧的 `Vector4`/`Quaternion`/`Matrix3` 自实现类型已删除；不再提供别名。
//!
//! # Determinism
//!
//! 数值热点保持 C++ 标量运算顺序，不启用 FMA 收缩与重结合。`sqrt`/`sin`/`cos`
//! 的数值由 Rust 标准库/libm 决定，跨编译器仅保证 `+ - * /` 与比较逐位一致；
//! 相关数值由 `tests/glam_parity.rs` 与 `tests/determinism.rs` 双重守护。

pub mod aabb;
pub mod mat3;
pub mod precise_transform;
pub mod quat;
pub mod transform;
pub mod vec4;

pub use glam::{Affine3A, BVec4, DVec4, Mat3, Quat, Vec3, Vec3A, Vec4};

pub use aabb::Aabb;
pub use mat3::Mat3Ext;
pub use precise_transform::PreciseTransform;
pub use quat::{QuatExt, quat_mul, quat_normalize};
pub use transform::Transform;
pub use vec4::Vec4Ext;
