//! Integration tests for the opt-in normal impulse clipping subset.
//!
//! The material cap is a per-iteration normal impulse increment limit, not an
//! accumulated impulse limit. With clipping disabled the material fields are
//! inert, so every historical trajectory stays bit-identical.

use std::sync::Arc;

use proton::body::BodyCinfo;
use proton::body::material::{Material, MaterialLibrary};
use proton::math::{Vec4, Vec4Ext};
use proton::np_types::{BodyId, MaterialId, MotionType};
use proton::shape::{BoxShape, Shape};
use proton::world::{
    SolverBlockContext, SolverBlockStream, SolverDataHook, SolverDataView, World, WorldCinfo,
};

const STEP: f32 = 1.0 / 60.0;
const CLIPPED_MATERIAL: MaterialId = MaterialId::new(31);

fn box_shape(half_extents: Vec4) -> Arc<dyn Shape> {
    Arc::new(BoxShape::with_convex_radius(half_extents, 0.0)) as Arc<dyn Shape>
}

fn build_world(clipping: bool, cap: f32, fraction: f32) -> (World, BodyId) {
    let mut world = World::new(WorldCinfo::new().with_impulse_clipping(clipping));
    let mut library = MaterialLibrary::new();
    library.set(
        CLIPPED_MATERIAL,
        Material::DEFAULT
            .with_max_contact_impulse(cap)
            .with_fraction_of_clipped_impulse_to_apply(fraction),
    );
    world.set_material_library(library);

    world.create_body(
        &BodyCinfo::new(box_shape(Vec4::from_xyz(10.0, 0.5, 10.0)))
            .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
    );
    let body = world.create_body(
        &BodyCinfo::new(box_shape(Vec4::splat(0.5)))
            .with_motion_type(MotionType::Dynamic)
            .with_mass(1.0)
            .with_position(Vec4::from_xyz(0.0, 0.6, 0.0))
            .with_material(CLIPPED_MATERIAL),
    );
    (world, body)
}

struct SetImpulseClip(f32, f32);

impl SolverDataHook for SetImpulseClip {
    fn modify(&self, _view: &mut SolverDataView<'_>) {}

    fn modify_block(&self, stream: &mut SolverBlockStream, _ctx: &SolverBlockContext<'_>) {
        for index in 0..stream.len() {
            if let Some(row) = stream.row_mut(index) {
                row.max_contact_impulse = self.0;
                row.fraction_of_clipped_impulse_to_apply = self.1;
            }
        }
    }
}

#[test]
fn clipping_disabled_keeps_custom_material_bitwise_identical() {
    let (mut plain, _) = build_world(false, f32::MAX, 1.0);
    let (mut custom, _) = build_world(false, 0.001, 0.0);
    for _ in 0..30 {
        plain.step(STEP);
        custom.step(STEP);
    }
    assert_eq!(plain.snapshot().to_text(), custom.snapshot().to_text());
}

#[test]
fn clipping_caps_support_and_changes_the_trajectory() {
    let (mut plain, plain_body) = build_world(false, 0.001, 1.0);
    let (mut clipped, clipped_body) = build_world(true, 0.001, 1.0);
    for _ in 0..30 {
        plain.step(STEP);
        clipped.step(STEP);
    }
    let plain_y = plain.body_position(plain_body).unwrap().y;
    let clipped_y = clipped.body_position(clipped_body).unwrap().y;
    assert!(
        clipped_y < plain_y - 0.001,
        "clipped y {clipped_y} should fall below unclipped y {plain_y}"
    );
}

#[test]
fn clipping_runs_are_bitwise_identical_across_thread_counts() {
    fn run(threads: usize) -> String {
        let (mut world, _) = build_world(true, 0.001, 1.0);
        for _ in 0..30 {
            if threads == 1 {
                world.step(STEP);
            } else {
                world.step_with_threads(STEP, threads);
            }
        }
        world.snapshot().to_text()
    }
    assert_eq!(run(1), run(4));
}

#[test]
fn block_hook_can_override_impulse_clipping_fields() {
    fn run(use_hook: bool) -> f32 {
        let cinfo = WorldCinfo::new()
            .with_impulse_clipping(true)
            .with_solver_block_stream(true);
        let mut world = World::new(cinfo);
        if use_hook {
            world.register_solver_data_hook(Arc::new(SetImpulseClip(0.001, 1.0)));
        }
        world.create_body(
            &BodyCinfo::new(box_shape(Vec4::from_xyz(10.0, 0.5, 10.0)))
                .with_position(Vec4::from_xyz(0.0, -0.5, 0.0)),
        );
        let body = world.create_body(
            &BodyCinfo::new(box_shape(Vec4::splat(0.5)))
                .with_motion_type(MotionType::Dynamic)
                .with_mass(1.0)
                .with_position(Vec4::from_xyz(0.0, 0.6, 0.0)),
        );
        for _ in 0..30 {
            world.step(STEP);
        }
        world.body_position(body).unwrap().y
    }

    assert!(run(true) < run(false) - 0.001);
}
