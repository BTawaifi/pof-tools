use crate::{BspData, NormalId, PolyVertex, Polygon, TextureId, Vec3d, VertexId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollisionShape {
    Box,
    Cylinder,
}

impl CollisionShape {
    pub fn detect(bsp: &BspData) -> Self {
        if bsp.verts.len() == 8 {
            Self::Box
        } else {
            Self::Cylinder
        }
    }
}

pub fn collision_primitive(shape: CollisionShape, dimensions: Vec3d, texture: TextureId) -> BspData {
    const MIN_DIMENSION: f32 = 0.001;
    const MAX_DIMENSION: f32 = 1_000_000.0;
    let sanitize = |value: f32| {
        if value.is_finite() {
            value.clamp(MIN_DIMENSION, MAX_DIMENSION)
        } else {
            MIN_DIMENSION
        }
    };
    let dimensions = Vec3d::new(sanitize(dimensions.x), sanitize(dimensions.y), sanitize(dimensions.z));
    match shape {
        CollisionShape::Box => collision_box(
            [
                Vec3d::new(dimensions.x * 0.5, 0.0, 0.0),
                Vec3d::new(0.0, dimensions.y * 0.5, 0.0),
                Vec3d::new(0.0, 0.0, dimensions.z * 0.5),
            ],
            texture,
        ),
        CollisionShape::Cylinder => collision_cylinder(dimensions, texture),
    }
}

pub fn collision_box(axes: [Vec3d; 3], texture: TextureId) -> BspData {
    let verts = vec![
        -axes[0] - axes[1] - axes[2],
        axes[0] - axes[1] - axes[2],
        axes[0] + axes[1] - axes[2],
        -axes[0] + axes[1] - axes[2],
        -axes[0] - axes[1] + axes[2],
        axes[0] - axes[1] + axes[2],
        axes[0] + axes[1] + axes[2],
        -axes[0] + axes[1] + axes[2],
    ];
    let face = |indices: [u32; 4]| Polygon {
        normal: Vec3d::ZERO,
        texture,
        verts: indices
            .into_iter()
            .map(|index| PolyVertex {
                vertex_id: VertexId(index),
                normal_id: NormalId(0),
                uv: (0.0, 0.0),
            })
            .collect(),
    };
    let polygons = vec![
        face([0, 3, 2, 1]),
        face([4, 5, 6, 7]),
        face([0, 1, 5, 4]),
        face([1, 2, 6, 5]),
        face([2, 3, 7, 6]),
        face([3, 0, 4, 7]),
    ];
    BspData {
        collision_tree: BspData::recalculate(&verts, polygons.into_iter()),
        verts,
        norms: vec![Vec3d::new(0.0, 0.0, 1.0)],
    }
}

fn collision_cylinder(dimensions: Vec3d, texture: TextureId) -> BspData {
    const SEGMENTS: usize = 12;
    let mut verts = Vec::with_capacity(SEGMENTS * 2 + 2);
    let mut norms = Vec::with_capacity(SEGMENTS + 2);
    let half_height = dimensions.z * 0.5;
    for z in [-half_height, half_height] {
        for segment in 0..SEGMENTS {
            let angle = segment as f32 / SEGMENTS as f32 * std::f32::consts::TAU;
            verts.push(Vec3d::new(dimensions.x * 0.5 * angle.cos(), dimensions.y * 0.5 * angle.sin(), z));
        }
    }
    for segment in 0..SEGMENTS {
        let angle = segment as f32 / SEGMENTS as f32 * std::f32::consts::TAU;
        norms.push(Vec3d::new(angle.cos(), angle.sin(), 0.0).normalize());
    }
    let back_normal = norms.len();
    norms.push(Vec3d::new(0.0, 0.0, -1.0));
    let front_normal = norms.len();
    norms.push(Vec3d::new(0.0, 0.0, 1.0));
    let back_center = verts.len();
    verts.push(Vec3d::new(0.0, 0.0, -half_height));
    let front_center = verts.len();
    verts.push(Vec3d::new(0.0, 0.0, half_height));

    let vertex = |id: usize, normal: usize| PolyVertex {
        vertex_id: VertexId(id as u32),
        normal_id: NormalId(normal as u32),
        uv: (0.0, 0.0),
    };
    let mut polygons = Vec::with_capacity(SEGMENTS * 3);
    for segment in 0..SEGMENTS {
        let next = (segment + 1) % SEGMENTS;
        polygons.push(Polygon {
            normal: norms[segment],
            texture,
            verts: vec![
                vertex(segment, segment),
                vertex(next, next),
                vertex(SEGMENTS + next, next),
                vertex(SEGMENTS + segment, segment),
            ],
        });
        polygons.push(Polygon {
            normal: norms[back_normal],
            texture,
            verts: vec![vertex(back_center, back_normal), vertex(next, back_normal), vertex(segment, back_normal)],
        });
        polygons.push(Polygon {
            normal: norms[front_normal],
            texture,
            verts: vec![
                vertex(front_center, front_normal),
                vertex(SEGMENTS + segment, front_normal),
                vertex(SEGMENTS + next, front_normal),
            ],
        });
    }
    BspData {
        collision_tree: BspData::recalculate(&verts, polygons.into_iter()),
        verts,
        norms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitives_have_requested_bounds_and_shape() {
        for shape in [CollisionShape::Box, CollisionShape::Cylinder] {
            let bsp = collision_primitive(shape, Vec3d::new(2.0, 4.0, 6.0), TextureId(0));
            let bbox = crate::BoundingBox::from_vectors(bsp.verts.iter().copied());
            assert!((bbox.min - Vec3d::new(-1.0, -2.0, -3.0)).magnitude() < 0.0001);
            assert!((bbox.max - Vec3d::new(1.0, 2.0, 3.0)).magnitude() < 0.0001);
            assert_eq!(CollisionShape::detect(&bsp), shape);
        }
    }

    #[test]
    fn hostile_dimensions_stay_finite_and_bounded() {
        for shape in [CollisionShape::Box, CollisionShape::Cylinder] {
            let bsp = collision_primitive(shape, Vec3d::new(f32::INFINITY, f32::NAN, -5.0), TextureId(0));
            assert!(bsp.verts.iter().all(|vertex| {
                [vertex.x, vertex.y, vertex.z]
                    .into_iter()
                    .all(|value| value.is_finite() && value.abs() <= 500_000.0)
            }));
            assert!(bsp
                .norms
                .iter()
                .all(|normal| { [normal.x, normal.y, normal.z].into_iter().all(|value| value.is_finite()) }));
        }
    }
}
