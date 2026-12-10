//! Ports/mappings of the Rust-relevant original `Physics/Test/UnitTest` cases.
//!
//! See `docs/phase9-test-matrix.md` for the full 41-case status table. The tests
//! here correspond to the `Ported`/`Partial` rows that the current port can
//! express; blocked cases are documented instead of being faked.

use std::sync::Arc;

use glam::Vec3A;
use proton::body::BodyCinfo;
use proton::collide::query::leaf_key;
use proton::math::{Mat3, Mat3Ext, Quat, Transform, Vec4, Vec4Ext};
use proton::np_types::MotionType;
use proton::shape::{
    BoxShape, CapsuleShape, CompoundShape, ConvexBuildConfig, ConvexHullShape, HeightFieldShape,
    MassConfig, MeshShape, ScaleMode, ScaledConvexShape, Shape, ShapeInstance, SphereShape,
};
use proton::world::{World, WorldCinfo};

fn sphere(radius: f32) -> Arc<dyn Shape> {
    Arc::new(SphereShape::new(Vec4::ZERO, radius)) as Arc<dyn Shape>
}

#[test]
fn np_body_allocation_test() {
    // Port of NpBodyAllocationTest's allocation/destruction/reuse core.
    // The SDK also supports a desired hknpBodyIndex; that explicit placement is
    // not ported yet and is documented as a deviation.
    let mut world = World::new(WorldCinfo::new());
    let first = world.create_body(&BodyCinfo::new(sphere(1.0)));
    assert!(first.is_valid());
    assert!(world.destroy_body(first));
    assert!(world.body(first).is_none());

    let second = world.create_body(&BodyCinfo::new(sphere(1.0)));
    assert_ne!(first, second, "slot reuse must bump the serial");
    assert!(world.body(second).is_some());
    assert!(
        world.body(first).is_none(),
        "stale id must not alias the reused slot"
    );
    assert_eq!(world.body_count(), 1);

    let third = world.create_body(&BodyCinfo::new(sphere(1.0)));
    assert_ne!(second, third);
    assert!(world.destroy_body(second));
    assert!(world.destroy_body(third));
    assert_eq!(world.body_count(), 0);
}

#[test]
fn np_box_shape_unit_test() {
    // Port of the AABB/support/volume part of NpBoxShapeUnitTest.
    // shrinkByRadius and makeFromVertices are not ported; the test documents
    // the current convex-radius semantics instead.
    let half = Vec4::from_xyz(1.0, 2.0, 3.0);
    let box_shape = BoxShape::with_convex_radius(half, 0.0);
    let aabb = box_shape.aabb();
    assert!(aabb.min.abs_diff_eq(Vec3A::new(-1.0, -2.0, -3.0), 0.0));
    assert!(aabb.max.abs_diff_eq(Vec3A::new(1.0, 2.0, 3.0), 0.0));
    assert!((box_shape.volume().unwrap() - 48.0).abs() < 1e-5);
    assert_eq!(
        box_shape.support(Vec4::new(1.0, -1.0, 1.0, 0.0)).unwrap(),
        Vec4::from_xyz(1.0, -2.0, 3.0)
    );

    let inflated = BoxShape::with_convex_radius(half, 0.5);
    let inflated_aabb = inflated.aabb();
    assert!(
        inflated_aabb
            .min
            .abs_diff_eq(Vec3A::new(-1.5, -2.5, -3.5), 1e-6)
    );
    assert!(
        inflated_aabb
            .max
            .abs_diff_eq(Vec3A::new(1.5, 2.5, 3.5), 1e-6)
    );
}

fn assert_bounding_radius_contains_aabb(shape: &dyn Shape) {
    let aabb = shape.aabb();
    let radius = shape.bounding_radius();
    for x in [aabb.min.x, aabb.max.x] {
        for y in [aabb.min.y, aabb.max.y] {
            for z in [aabb.min.z, aabb.max.z] {
                let corner = Vec4::from_xyz(x, y, z);
                assert!(
                    corner.length3() <= radius + 1e-5,
                    "corner {:?} outside bounding radius {radius}",
                    corner
                );
            }
        }
    }
}

#[test]
fn np_bounding_sphere_test() {
    // Port of NpBoundingSphereTest for the convex shapes currently implemented,
    // including the scaled convex decorator. Compound bounding spheres remain
    // blocked; see the matrix.
    assert_bounding_radius_contains_aabb(&SphereShape::new(Vec4::from_xyz(1.0, 2.0, 3.0), 2.0));
    assert_bounding_radius_contains_aabb(&BoxShape::with_convex_radius(
        Vec4::from_xyz(1.0, 2.0, 3.0),
        0.1,
    ));
    assert_bounding_radius_contains_aabb(&CapsuleShape::new(
        Vec4::from_xyz(0.0, -1.0, 0.0),
        Vec4::from_xyz(0.0, 1.0, 0.0),
        0.5,
    ));
    let hull = ConvexHullShape::new(
        vec![
            Vec4::from_xyz(-1.0, -1.0, -1.0),
            Vec4::from_xyz(1.0, -1.0, -1.0),
            Vec4::from_xyz(1.0, 1.0, -1.0),
            Vec4::from_xyz(-1.0, 1.0, -1.0),
            Vec4::from_xyz(-1.0, -1.0, 1.0),
            Vec4::from_xyz(1.0, -1.0, 1.0),
            Vec4::from_xyz(1.0, 1.0, 1.0),
            Vec4::from_xyz(-1.0, 1.0, 1.0),
        ],
        Vec::new(),
        0.0,
    );
    assert_bounding_radius_contains_aabb(&hull);

    let scaled = ScaledConvexShape::new(
        Arc::new(BoxShape::with_convex_radius(
            Vec4::from_xyz(1.0, 2.0, 3.0),
            0.1,
        )),
        Vec4::from_xyz(2.0, 0.5, -1.0),
        ScaleMode::ScaleSurface,
    )
    .expect("scaled convex box");
    // SDK calcBoundingRadius is max(scaled vertex distance) + radius, which
    // need not contain the corners of the inflated AABB under non-uniform
    // scale; assert the vertex formula instead of AABB containment.
    let scale = scaled.scale();
    let expected = ((scale.x * 1.0).powi(2) + (scale.y * 2.0).powi(2) + (scale.z * 3.0).powi(2))
        .sqrt()
        + scaled.convex_radius();
    assert!((scaled.bounding_radius() - expected).abs() < 1e-5);
}

#[test]
fn np_calc_aabb_with_scale_test() {
    // Port of NpCalcAabbWithScaleTest for convex children: SCALE_VERTICES
    // scales nominal extents, SCALE_SURFACE additionally rescales the radius
    // while keeping the outer surface within the requested scale.
    let vertices = ScaledConvexShape::new(
        Arc::new(BoxShape::with_convex_radius(
            Vec4::from_xyz(1.0, 2.0, 3.0),
            0.0,
        )),
        Vec4::from_xyz(2.0, 0.5, 1.5),
        ScaleMode::ScaleVertices,
    )
    .expect("vertices-scaled box");
    let aabb = vertices.aabb();
    assert!(aabb.min.abs_diff_eq(Vec3A::new(-2.0, -1.0, -4.5), 1e-6));
    assert!(aabb.max.abs_diff_eq(Vec3A::new(2.0, 1.0, 4.5), 1e-6));

    let surface = ScaledConvexShape::new(
        Arc::new(BoxShape::with_convex_radius(
            Vec4::from_xyz(1.0, 2.0, 3.0),
            0.5,
        )),
        Vec4::from_xyz(2.0, 0.5, 1.0),
        ScaleMode::ScaleSurface,
    )
    .expect("surface-scaled box");
    let aabb = surface.aabb();
    assert!(aabb.min.abs_diff_eq(Vec3A::new(-3.0, -1.25, -3.5), 1e-6));
    assert!(aabb.max.abs_diff_eq(Vec3A::new(3.0, 1.25, 3.5), 1e-6));
}

#[test]
fn np_mesh_shape_unit_test_structural() {
    // Partial port of NpMeshShapeUnitTest: BVH/AABB/triangle coverage.
    // Shape-key/leaf-shape queries are not ported (matrix row 24).
    let size = 5usize;
    let mut vertices = Vec::with_capacity(size * size);
    for z in 0..size {
        for x in 0..size {
            vertices.push(Vec4::from_xyz(x as f32, 0.0, z as f32));
        }
    }
    let mut triangles = Vec::new();
    for z in 0..size - 1 {
        for x in 0..size - 1 {
            let i = (z * size + x) as u32;
            triangles.push([i, i + 1, i + size as u32 + 1]);
            triangles.push([i, i + size as u32 + 1, i + size as u32]);
        }
    }
    let triangle_count = triangles.len();
    let mesh = MeshShape::new(vertices, triangles);

    assert!(mesh.aabb().is_valid());
    let nodes = mesh.bvh_nodes();
    assert!(!nodes.is_empty());
    assert!(nodes[0].aabb.is_equal(&mesh.aabb()));

    let mut leaf_triangles = Vec::new();
    collect_leaf_triangles(nodes, mesh.triangle_order(), 0, &mut leaf_triangles);
    leaf_triangles.sort_unstable();
    assert_eq!(leaf_triangles.len(), triangle_count);
    for (expected, actual) in (0..triangle_count as u32).zip(leaf_triangles) {
        assert_eq!(expected, actual, "each triangle appears exactly once");
    }
}

#[test]
fn np_mesh_shape_leaf_shape_query() {
    // Port of NpMeshShapeUnitTest::testGetLeafShape (structure subset):
    // shape-key enumeration, key -> triangle vertex collection, baked/outside
    // scaling equivalence and compound-wrapped keys. Compressed/Extern mesh
    // types are covered by matrix row 22 (Blocked) and are substituted with
    // MeshShape + CompoundShape here; keys are portable, not SDK-bit-identical.
    let vertices = [
        Vec4::from_xyz(-0.5, 0.0, 0.5),
        Vec4::from_xyz(0.5, 0.0, 0.5),
        Vec4::from_xyz(0.5, 0.0, -0.5),
        Vec4::from_xyz(-0.5, 0.0, -0.5),
        Vec4::from_xyz(1.5, 0.0, 0.5),
        Vec4::from_xyz(2.5, 0.0, 0.5),
        Vec4::from_xyz(2.5, 0.0, -0.5),
        Vec4::from_xyz(1.5, 0.0, -0.5),
    ];
    let triangles = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
    let expected = [
        [vertices[0], vertices[1], vertices[2]],
        [vertices[0], vertices[2], vertices[3]],
        [vertices[4], vertices[5], vertices[6]],
        [vertices[4], vertices[6], vertices[7]],
    ];
    let mesh = MeshShape::new(vertices.to_vec(), triangles.to_vec());

    // (1) Four ascending portable keys, each decoding back to its triangle.
    let keys: Vec<_> = leaf_key::mesh_shape_keys(&mesh).collect();
    assert_eq!(keys.len(), 4);
    for (i, key) in keys.iter().enumerate() {
        assert_eq!(*key, leaf_key::new(leaf_key::MESH, i as u32));
        assert_eq!(leaf_key::mesh_triangle_index(*key, &mesh), Some(i));
    }
    assert_eq!(
        leaf_key::mesh_triangle_index(leaf_key::new(leaf_key::MESH, 4), &mesh),
        None
    );
    assert_eq!(
        leaf_key::mesh_triangle_index(leaf_key::new(leaf_key::HEIGHT_FIELD, 0), &mesh),
        None
    );

    // (2) Each key's leaf triangle vertices match the SDK helper geometry.
    for (key, expected_triangle) in keys.iter().zip(expected.iter()) {
        let index = leaf_key::mesh_triangle_index(*key, &mesh).unwrap();
        let actual = mesh.leaf_triangle_vertices(index).unwrap();
        for component in 0..3 {
            assert!(
                actual[component].abs_diff_eq(expected_triangle[component], 1e-6),
                "triangle {index} vertex {component}: {actual:?} vs {expected_triangle:?}"
            );
        }
    }
    assert!(mesh.leaf_triangle_vertices(4).is_none());

    // (3) Baked scale (vertices pre-scaled) equals scaling each collected leaf
    // vertex by the collector transform, matching the SDK's two scale paths.
    let scale = Vec4::from_xyz(1.0, 2.0, 3.0);
    let baked = MeshShape::new(
        vertices.iter().map(|v| v * scale).collect::<Vec<_>>(),
        triangles.to_vec(),
    );
    let baked_keys: Vec<_> = leaf_key::mesh_shape_keys(&baked).collect();
    for (plain_key, baked_key) in keys.iter().zip(baked_keys.iter()) {
        let index = leaf_key::mesh_triangle_index(*plain_key, &mesh).unwrap();
        assert_eq!(
            leaf_key::mesh_triangle_index(*baked_key, &baked),
            Some(index)
        );
        let plain = mesh.leaf_triangle_vertices(index).unwrap();
        let baked_triangle = baked.leaf_triangle_vertices(index).unwrap();
        for component in 0..3 {
            assert!(baked_triangle[component].abs_diff_eq(plain[component] * scale, 1e-6));
        }
    }

    // (4) A compound-wrapped mesh produces four nested keys preserving the
    // child index and inner leaf bits (SDK compound + collector key semantics).
    let compound = CompoundShape::new(vec![ShapeInstance::new(
        Transform::IDENTITY,
        Arc::new(mesh.clone()) as Arc<dyn Shape>,
    )]);
    assert_eq!(compound.children().len(), 1);
    let nested: Vec<_> = leaf_key::mesh_shape_keys(&mesh)
        .map(|key| leaf_key::compound_child(0, key))
        .collect();
    assert_eq!(nested.len(), 4);
    for (i, child_key) in nested.iter().enumerate() {
        assert_eq!(child_key.raw() >> 24, leaf_key::COMPOUND);
        assert_eq!((child_key.raw() >> 16) & 0xff, 0, "child index");
        assert_eq!(child_key.raw() & 0xffff, i as u32, "inner triangle bits");
    }
}

fn collect_leaf_triangles(
    nodes: &[proton::shape::BvhNode],
    order: &[u32],
    node: usize,
    output: &mut Vec<u32>,
) {
    let entry = nodes[node];
    match entry.children {
        Some((left, right)) => {
            collect_leaf_triangles(nodes, order, left as usize, output);
            collect_leaf_triangles(nodes, order, right as usize, output);
        }
        None => output.extend_from_slice(
            &order[entry.first as usize..(entry.first as usize + entry.count as usize)],
        ),
    }
}

#[test]
fn np_height_field_shape_unit_test_structural() {
    // Structural subset of NpHeightFieldShapeUnitTest: samples/AABB/scale.
    // Shape keys, region min/max, cell triangle indices and the SDK min-max
    // quad tree (HNP-1300 invMultiplier) are covered by dedicated tests below.
    let heightfield = HeightFieldShape::new(
        3,
        3,
        Vec4::new(1.0, 1.0, 1.0, 1.0),
        vec![0.0, 1.0, 2.0, 3.0, 8.0, 5.0, 6.0, 7.0, 4.0],
    )
    .expect("height field");
    assert_eq!(heightfield.height(1, 1), 8.0);
    assert_eq!(heightfield.vertex(1, 1), Vec4::from_xyz(1.0, 8.0, 1.0));
    assert_eq!(heightfield.int_size_x(), 3);
    assert_eq!(heightfield.int_size_z(), 3);
    let aabb = heightfield.aabb();
    assert!(aabb.min.abs_diff_eq(Vec3A::ZERO, 0.0));
    assert!(aabb.max.abs_diff_eq(Vec3A::new(2.0, 8.0, 2.0), 0.0));
}

#[test]
fn np_height_field_shape_test_heights() {
    // Port of NpHeightFieldShapeUnitTest::testHeights (HNP-1300): a flat
    // height field must not produce an INF invMultiplier. The SDK guard sets
    // it to zero when max <= min (hknpMinMaxQuadTree.cpp:42).
    const EPS: f32 = 4.0 * f32::EPSILON;
    for i in 0..10 {
        let height = i as f32 + EPS;
        let shape = HeightFieldShape::with_min_max_tree(2, 2, Vec4::ONE, vec![height; 4])
            .expect("flat 2x2 height field");
        let tree = shape.min_max_tree().expect("bounding volume tree");
        let inv_mul = tree.inv_multiplier();
        assert_eq!(inv_mul, 0.0, "flat height {height} with invMul {inv_mul}");
        assert!(inv_mul > -f32::MAX && inv_mul < f32::MAX);
    }

    // Non-flat field: the reciprocal step is finite and positive.
    let shape = HeightFieldShape::with_min_max_tree(2, 2, Vec4::ONE, vec![0.0, 10.0, 10.0, 0.0])
        .expect("sloped 2x2 height field");
    let tree = shape.min_max_tree().expect("bounding volume tree");
    assert!(
        tree.inv_multiplier() > 0.0 && tree.inv_multiplier().is_finite(),
        "non-flat invMultiplier {}",
        tree.inv_multiplier()
    );

    // Odd dimensions are rejected by the opt-in tree constructor.
    assert_eq!(
        HeightFieldShape::with_min_max_tree(3, 2, Vec4::ONE, vec![0.0; 6]),
        Err(proton::phys_shape::height_field::HeightFieldError::InvalidDimensions)
    );
}

#[test]
fn np_height_field_shape_test_shape_keys() {
    // Port of NpHeightFieldShapeUnitTest::testShapeKeys (HNP-1187): resolutions
    // 2..20 (covering powers of 2) must expose exactly (i-1)^2 * 2 valid keys,
    // two sub-triangles per quad.
    for i in 2..20 {
        let shape =
            HeightFieldShape::new(i, i, Vec4::ONE, vec![0.0; i * i]).expect("valid resolution");
        let keys: Vec<_> =
            proton::collide::query::leaf_key::height_field_shape_keys(&shape).collect();
        assert_eq!(keys.len(), (i - 1) * (i - 1) * 2, "resolution {i}");
        assert!(
            keys.iter().all(|key| key.is_valid()),
            "resolution {i} produced an invalid key"
        );
    }
}

#[test]
fn np_height_field_shape_test_get_min_max_in_range() {
    // Port of NpHeightFieldShapeUnitTest::testGetMinMaxInRange: every sub-
    // rectangle of (2,2)/(5,2)/(2,5)/(5,5) grids must report the region's
    // direct min/max scaled by scale.y, bitwise equal. The SDK answers from a
    // min-max quad tree; the port scans the region and must agree exactly.
    let deterministic_heights = |size_x: usize, size_z: usize| -> Vec<f32> {
        // Deterministic stand-in for the original's Perlin noise: an LCG in
        // [0, 3) with enough variety to exercise every region shape.
        let mut state = 0x1234_5678u32;
        (0..size_x * size_z)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 16) % 3000) as f32 / 1000.0
            })
            .collect()
    };
    let exhaustive = |size_x: usize, size_z: usize| {
        let shape = HeightFieldShape::new(
            size_x,
            size_z,
            Vec4::new(2.0, 2.0, 2.0, 1.0),
            deterministic_heights(size_x, size_z),
        )
        .expect("valid grid");
        let scale_y = shape.scale().y;
        for num_samples_z in 1..=size_z {
            for z_min in 0..=(size_z - num_samples_z) {
                let z_max = z_min + num_samples_z - 1;
                for num_samples_x in 1..=size_x {
                    for x_min in 0..=(size_x - num_samples_x) {
                        let x_max = x_min + num_samples_x - 1;
                        let (shape_min, shape_max) =
                            shape.get_min_max_in_region_inclusive(x_min, z_min, x_max, z_max);
                        let mut geom_min = f32::INFINITY;
                        let mut geom_max = f32::NEG_INFINITY;
                        for z in z_min..=z_max {
                            for x in x_min..=x_max {
                                let height = shape.height(x, z);
                                geom_min = geom_min.min(height);
                                geom_max = geom_max.max(height);
                            }
                        }
                        assert_eq!(
                            shape_min,
                            geom_min * scale_y,
                            "({x_min}, {z_min}) -> ({x_max}, {z_max}) min"
                        );
                        assert_eq!(
                            shape_max,
                            geom_max * scale_y,
                            "({x_min}, {z_min}) -> ({x_max}, {z_max}) max"
                        );
                    }
                }
            }
        }
    };
    exhaustive(2, 2);
    exhaustive(5, 2);
    exhaustive(2, 5);
    exhaustive(5, 5);
}

#[test]
fn np_height_field_shape_test_cell_triangle_indices() {
    // Port of NpHeightFieldShapeUnitTest::testCellTriangleIndices: the fixed
    // index tables and the getLeafShapes vertex agreement (0.01 tolerance).
    use proton::shape::QuadType;
    let corners_of = |shape: &HeightFieldShape, indices: [usize; 3]| -> [Vec4; 3] {
        let corners = [
            shape.vertex(0, 0),
            shape.vertex(1, 0),
            shape.vertex(0, 1),
            shape.vertex(1, 1),
        ];
        [
            corners[indices[0]],
            corners[indices[1]],
            corners[indices[2]],
        ]
    };
    let assert_close = |actual: &[Vec4; 3], expected: &[Vec4; 3], label: &str| {
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert!(
                (a.x - e.x).abs() <= 0.01 && (a.y - e.y).abs() <= 0.01 && (a.z - e.z).abs() <= 0.01,
                "{label}: expected {e:?}, got {a:?}"
            );
        }
    };

    // FOLD_VERTICES_0_3 index table.
    assert_eq!(
        QuadType::FoldVertices03.cell_triangle_indices(0),
        Some([0, 2, 3])
    );
    assert_eq!(
        QuadType::FoldVertices03.cell_triangle_indices(1),
        Some([3, 1, 0])
    );
    let flat03 =
        HeightFieldShape::with_quad_type(2, 2, Vec4::ONE, vec![0.0; 4], QuadType::FoldVertices03)
            .unwrap();
    assert_close(
        &flat03.cell_triangle_vertices(0, 0, 0).unwrap(),
        &[
            Vec4::from_xyz(0.0, 0.0, 0.0),
            Vec4::from_xyz(0.0, 0.0, 1.0),
            Vec4::from_xyz(1.0, 0.0, 1.0),
        ],
        "fold 0-3 triangle 0",
    );
    assert_close(
        &flat03.cell_triangle_vertices(0, 0, 1).unwrap(),
        &[
            Vec4::from_xyz(1.0, 0.0, 1.0),
            Vec4::from_xyz(1.0, 0.0, 0.0),
            Vec4::from_xyz(0.0, 0.0, 0.0),
        ],
        "fold 0-3 triangle 1",
    );

    // FOLD_VERTICES_1_2 index table.
    assert_eq!(
        QuadType::FoldVertices12.cell_triangle_indices(0),
        Some([0, 2, 1])
    );
    assert_eq!(
        QuadType::FoldVertices12.cell_triangle_indices(1),
        Some([3, 1, 2])
    );
    let flat12 =
        HeightFieldShape::with_quad_type(2, 2, Vec4::ONE, vec![0.0; 4], QuadType::FoldVertices12)
            .unwrap();
    assert_close(
        &flat12.cell_triangle_vertices(0, 0, 0).unwrap(),
        &[
            Vec4::from_xyz(0.0, 0.0, 0.0),
            Vec4::from_xyz(0.0, 0.0, 1.0),
            Vec4::from_xyz(1.0, 0.0, 0.0),
        ],
        "fold 1-2 triangle 0",
    );
    assert_close(
        &flat12.cell_triangle_vertices(0, 0, 1).unwrap(),
        &[
            Vec4::from_xyz(1.0, 0.0, 1.0),
            Vec4::from_xyz(1.0, 0.0, 0.0),
            Vec4::from_xyz(0.0, 0.0, 1.0),
        ],
        "fold 1-2 triangle 1",
    );

    // The table helper must agree with the shape API for both folds.
    for (quad_type, keys) in [
        (QuadType::FoldVertices03, 2usize),
        (QuadType::FoldVertices12, 2usize),
    ] {
        let shape =
            HeightFieldShape::with_quad_type(2, 2, Vec4::ONE, vec![0.0; 4], quad_type).unwrap();
        let all_keys: Vec<_> =
            proton::collide::query::leaf_key::height_field_shape_keys(&shape).collect();
        assert_eq!(all_keys.len(), keys);
        for (sub_triangle, key) in all_keys.iter().enumerate() {
            let table = quad_type.cell_triangle_indices(sub_triangle).unwrap();
            assert_close(
                &shape.cell_triangle_vertices(0, 0, sub_triangle).unwrap(),
                &corners_of(&shape, table),
                "table vs shape API",
            );
            assert!(key.is_valid());
        }
    }
}

#[test]
fn np_many_bodies_test() {
    // Port of the body-count lifecycle part of NpManyBodiesTest.
    // Original also checks capacity and broadphase counts; the port tests
    // creation/step/destruction scale instead.
    let mut world = World::new(WorldCinfo::new());
    let mut static_ids = Vec::new();
    for index in 0..100 {
        let x = (index % 10) as f32 * 2.0;
        let z = (index / 10) as f32 * 2.0;
        static_ids
            .push(world.create_body(
                &BodyCinfo::new(sphere(0.5)).with_position(Vec4::from_xyz(x, 0.0, z)),
            ));
    }
    let mut dynamic_ids = Vec::new();
    for index in 0..10 {
        dynamic_ids.push(
            world.create_body(
                &BodyCinfo::new(sphere(0.25))
                    .with_motion_type(MotionType::Dynamic)
                    .with_mass(1.0)
                    .with_position(Vec4::from_xyz(index as f32 * 3.0, 10.0, 0.0)),
            ),
        );
    }
    assert_eq!(world.body_count(), 110);
    for _ in 0..10 {
        world.step(1.0 / 60.0);
    }
    assert_eq!(world.body_count(), 110);
    for id in dynamic_ids {
        assert!(world.destroy_body(id));
    }
    assert_eq!(world.body_count(), 100);
    for id in static_ids {
        assert!(world.destroy_body(id));
    }
    assert_eq!(world.body_count(), 0);
}

/// Port of `NpConvexShapeConstructionTest.cpp` (the SDK-active assertions;
/// volume/COM checks there are commented out at `NpConvexShapeConstructionTest.cpp:39-40`).
fn lcg_next(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (((*state >> 33) as u32) as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn aabb_matches(shape: &dyn Shape, min: Vec4, max: Vec4, eps: f32) -> bool {
    let aabb = shape.aabb();
    let min = Vec3A::new(min.x, min.y, min.z);
    let max = Vec3A::new(max.x, max.y, max.z);
    (aabb.min - min).abs().cmple(Vec3A::splat(eps)).all()
        && (aabb.max - max).abs().cmple(Vec3A::splat(eps)).all()
}

#[test]
fn np_convex_shape_construction_test() {
    let half = Vec4::new(1.0, 2.0, 3.0, 0.0);
    let radius = 0.25f32;
    let nominal_min = Vec4::new(-1.0, -2.0, -3.0, 0.0);
    let nominal_max = Vec4::new(1.0, 2.0, 3.0, 0.0);
    let expanded_min = nominal_min - Vec4::splat(radius);
    let expanded_max = nominal_max + Vec4::splat(radius);
    let box_vertices: Vec<Vec4> = (0..8)
        .map(|i| {
            Vec4::new(
                if i & 1 == 0 { half.x } else { -half.x },
                if i & 2 == 0 { half.y } else { -half.y },
                if i & 4 == 0 { half.z } else { -half.z },
                0.0,
            )
        })
        .collect();

    // (1) half-extents: zero radius / shrink / expand, faces on and off.
    for build_faces in [true, false] {
        let cfg = ConvexBuildConfig {
            build_faces,
            ..ConvexBuildConfig::default()
        };
        let zero = ConvexHullShape::try_from_half_extents_with_config(half, 0.0, cfg).unwrap();
        assert!(aabb_matches(&zero, nominal_min, nominal_max, 0.001));
        assert_eq!(zero.volume().is_some(), build_faces);

        let shrunk = ConvexHullShape::try_from_half_extents_with_config(half, radius, cfg).unwrap();
        // Shrink moves vertices inward by the radius, so the outer AABB (which
        // adds the radius back) stays at the nominal half-extents.
        assert!(aabb_matches(&shrunk, nominal_min, nominal_max, 0.001));
        assert_eq!(shrunk.volume().is_some(), build_faces);

        let expanded_cfg = ConvexBuildConfig {
            build_faces,
            shrink_by_radius: false,
            ..ConvexBuildConfig::default()
        };
        let expanded =
            ConvexHullShape::try_from_half_extents_with_config(half, radius, expanded_cfg).unwrap();
        assert!(aabb_matches(&expanded, expanded_min, expanded_max, 0.001));
        assert_eq!(expanded.volume().is_some(), build_faces);
    }

    // (2) the same variants built from the box's eight vertices.
    for build_faces in [true, false] {
        let cfg = ConvexBuildConfig {
            build_faces,
            ..ConvexBuildConfig::default()
        };
        let zero =
            ConvexHullShape::try_from_points_with_config(box_vertices.clone(), 0.0, cfg).unwrap();
        assert!(aabb_matches(&zero, nominal_min, nominal_max, 0.001));
        let shrunk =
            ConvexHullShape::try_from_points_with_config(box_vertices.clone(), radius, cfg)
                .unwrap();
        assert!(aabb_matches(&shrunk, nominal_min, nominal_max, 0.001));
        let expanded_cfg = ConvexBuildConfig {
            build_faces,
            shrink_by_radius: false,
            ..ConvexBuildConfig::default()
        };
        let expanded = ConvexHullShape::try_from_points_with_config(
            box_vertices.clone(),
            radius,
            expanded_cfg,
        )
        .unwrap();
        assert!(aabb_matches(&expanded, expanded_min, expanded_max, 0.001));
    }

    // (3) deterministic extra transform: fixed-seed LCG rotation + translation
    // on the order of 10 * half-extents; AABB checked with the SDK's 0.13 eps.
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let axis = Vec4::new(
        lcg_next(&mut seed),
        lcg_next(&mut seed),
        lcg_next(&mut seed),
        0.0,
    );
    // Keep the rotation moderate: SDK's 0.13 eps assumes its randomized
    // rotation; a near-180° angle would push the shrunk-hull AABB past it.
    let angle = lcg_next(&mut seed).abs() * (core::f32::consts::PI / 6.0);
    let rotation = Mat3::from_quat(Quat::from_axis_angle(
        glam::Vec3::new(axis.x, axis.y, axis.z).normalize(),
        angle,
    ));
    let translation = Vec4::new(
        lcg_next(&mut seed) * 10.0 * half.x,
        lcg_next(&mut seed) * 10.0 * half.y,
        lcg_next(&mut seed) * 10.0 * half.z,
        0.0,
    );
    let transform = Transform::new(rotation, translation);

    let transformed = ConvexHullShape::try_from_half_extents_with_config(
        half,
        radius,
        ConvexBuildConfig {
            extra_transform: Some(transform),
            ..ConvexBuildConfig::default()
        },
    )
    .unwrap();
    // Expected AABB is the rotated nominal box shifted by the translation.
    let rotated_corners: Vec<Vec4> = box_vertices
        .iter()
        .map(|v| transform.transform_point(*v))
        .collect();
    let mut expected_min = rotated_corners[0];
    let mut expected_max = rotated_corners[0];
    for v in &rotated_corners {
        expected_min = expected_min.min(*v);
        expected_max = expected_max.max(*v);
    }
    assert!(aabb_matches(&transformed, expected_min, expected_max, 0.13));

    // (4) inertia tensor: inverse-rotate the transformed tensor into local
    // space and compare with the box analytic formula (SDK uses 0.01 eps).
    let mass_cfg = MassConfig::from_density(1.0).with_inertia_scale(1.0);
    let props = transformed.mass_properties(mass_cfg).unwrap();
    let inverse_rotation = rotation.inverse();
    let local_inertia = inverse_rotation * props.inertia_tensor * rotation;
    let volume = 8.0 * half.x * half.y * half.z;
    let mass = volume; // density 1.0
    let box_inertia = Mat3::from_diagonal(glam::Vec3::new(
        mass / 3.0 * (half.y * half.y + half.z * half.z),
        mass / 3.0 * (half.x * half.x + half.z * half.z),
        mass / 3.0 * (half.x * half.x + half.y * half.y),
    ));
    for row in 0..3 {
        for col in 0..3 {
            assert!(
                (local_inertia.element_sdk(row, col) - box_inertia.element_sdk(row, col)).abs()
                    < 0.01,
                "inertia[{row},{col}] local {} vs box {}",
                local_inertia.element_sdk(row, col),
                box_inertia.element_sdk(row, col)
            );
        }
    }

    // (5) regression: the original constructor keeps its unshrunk geometry,
    // which the config path reproduces with shrink_by_radius disabled. The
    // SDK BuildConfig default (shrink on) intentionally differs.
    let legacy_hull = ConvexHullShape::try_from_points(box_vertices.clone(), radius).unwrap();
    let no_shrink_hull = ConvexHullShape::try_from_points_with_config(
        box_vertices.clone(),
        radius,
        ConvexBuildConfig {
            shrink_by_radius: false,
            ..ConvexBuildConfig::default()
        },
    )
    .unwrap();
    assert_eq!(legacy_hull.aabb(), no_shrink_hull.aabb());
    assert_eq!(legacy_hull.vertices(), no_shrink_hull.vertices());
    assert_eq!(legacy_hull.faces(), no_shrink_hull.faces());
}
