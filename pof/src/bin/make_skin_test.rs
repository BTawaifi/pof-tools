// Generates skintest.pof: a cylinder mesh (detail0) with a 3-bone chain
// (bone0 -> bone1 -> bone2, joints at z = 0/4/8) and a SKIN chunk with
// linear-falloff weights. Test asset for FSO GPU skinning (U7).
// Usage: make_skin_test <output.pof>
use pof::{BoundingBox, BspData, Model, PolyVertex, SkinSection, SkinVertex, Submodel, SubmodelId, TextureId, Vec3d, Version, VertexId};

const SEGMENTS: usize = 8;
const RINGS: usize = 7; // z = 0, 2, ..., 12
const RING_STEP: f32 = 2.0;
const RADIUS: f32 = 1.0;

fn cylinder() -> (Vec<Vec3d>, Vec<Vec3d>, Vec<Vec<PolyVertex>>) {
    let mut verts = vec![];
    let mut norms = vec![];
    let mut polys: Vec<Vec<PolyVertex>> = vec![];

    // radial norms per segment + two axial cap norms
    for s in 0..SEGMENTS {
        let a = s as f32 / SEGMENTS as f32 * std::f32::consts::TAU;
        norms.push(Vec3d::new(a.cos(), a.sin(), 0.0));
    }
    let norm_back = norms.len();
    norms.push(Vec3d::new(0.0, 0.0, -1.0));
    let norm_front = norms.len();
    norms.push(Vec3d::new(0.0, 0.0, 1.0));

    for r in 0..RINGS {
        let z = r as f32 * RING_STEP;
        for s in 0..SEGMENTS {
            let a = s as f32 / SEGMENTS as f32 * std::f32::consts::TAU;
            verts.push(Vec3d::new(RADIUS * a.cos(), RADIUS * a.sin(), z));
        }
    }
    let center_back = verts.len();
    verts.push(Vec3d::new(0.0, 0.0, 0.0));
    let center_front = verts.len();
    verts.push(Vec3d::new(0.0, 0.0, (RINGS - 1) as f32 * RING_STEP));

    let pv = |vert: usize, norm: usize, u: f32, v: f32| PolyVertex {
        vertex_id: VertexId(vert as u32),
        normal_id: pof::NormalId(norm as u32),
        uv: (u, v),
    };
    let ring_vert = |r: usize, s: usize| r * SEGMENTS + s % SEGMENTS;
    let uv = |r: usize, s: usize| (s as f32 / SEGMENTS as f32, r as f32 / (RINGS - 1) as f32);

    // side quads, wound so normals face outward
    for r in 0..RINGS - 1 {
        for s in 0..SEGMENTS {
            let (u0, v0) = uv(r, s);
            let (u1, v1) = uv(r + 1, s + 1);
            polys.push(vec![
                pv(ring_vert(r, s), s, u0, v0),
                pv(ring_vert(r, s + 1), (s + 1) % SEGMENTS, u1, v0),
                pv(ring_vert(r + 1, s + 1), (s + 1) % SEGMENTS, u1, v1),
                pv(ring_vert(r + 1, s), s, u0, v1),
            ]);
        }
    }
    // caps (fans), back cap faces -z, front cap faces +z
    for s in 0..SEGMENTS {
        polys.push(vec![
            pv(center_back, norm_back, 0.5, 0.5),
            pv(ring_vert(0, s + 1), norm_back, 0.5, 0.5),
            pv(ring_vert(0, s), norm_back, 0.5, 0.5),
        ]);
        polys.push(vec![
            pv(center_front, norm_front, 0.5, 0.5),
            pv(ring_vert(RINGS - 1, s), norm_front, 0.5, 0.5),
            pv(ring_vert(RINGS - 1, s + 1), norm_front, 0.5, 0.5),
        ]);
    }
    (verts, norms, polys)
}

// tiny tetrahedron marker so bone submodels have valid geometry
fn bone_marker() -> (Vec<Vec3d>, Vec<Vec3d>, Vec<Vec<PolyVertex>>) {
    const S: f32 = 0.05;
    let verts = vec![Vec3d::new(S, S, S), Vec3d::new(S, -S, -S), Vec3d::new(-S, S, -S), Vec3d::new(-S, -S, S)];
    let norms = vec![Vec3d::new(0.0, 0.0, 1.0)];
    let tri = |a: u32, b: u32, c: u32| {
        [a, b, c]
            .iter()
            .map(|&i| PolyVertex {
                vertex_id: VertexId(i),
                normal_id: pof::NormalId(0),
                uv: (0.0, 0.0),
            })
            .collect::<Vec<_>>()
    };
    let polys = vec![tri(0, 1, 2), tri(0, 3, 1), tri(0, 2, 3), tri(1, 3, 2)];
    (verts, norms, polys)
}

fn make_submodel(
    id: u32, parent: Option<u32>, name: &str, offset: Vec3d, (verts, norms, polys): (Vec<Vec3d>, Vec<Vec3d>, Vec<Vec<PolyVertex>>),
) -> Submodel {
    let mut sm = Submodel {
        id: SubmodelId(id),
        parent: parent.map(SubmodelId),
        offset,
        geo_center: offset,
        name: name.to_string(),
        bsp_data: BspData {
            norms,
            collision_tree: BspData::recalculate(
                &verts,
                polys
                    .into_iter()
                    .map(|verts| pof::Polygon { normal: Default::default(), texture: TextureId(0), verts }),
            ),
            verts,
        },
        ..Default::default()
    };
    sm.bbox = sm.recalc_bbox();
    sm.radius = sm.recalc_radius();
    sm
}

// joints at z = 0 (bone0), 4 (bone1), 8 (bone2); linear falloff between joints
fn weights_for_z(z: f32) -> ([SubmodelId; 4], [f32; 4]) {
    let bone = |i: u32| SubmodelId(i + 1); // bones are submodels 1..=3
    let pad = SubmodelId(0);
    if z <= 0.0 {
        ([bone(0), pad, pad, pad], [1.0, 0.0, 0.0, 0.0])
    } else if z < 4.0 {
        let t = z / 4.0;
        ([bone(0), bone(1), pad, pad], [1.0 - t, t, 0.0, 0.0])
    } else if z < 8.0 {
        let t = (z - 4.0) / 4.0;
        ([bone(1), bone(2), pad, pad], [1.0 - t, t, 0.0, 0.0])
    } else {
        ([bone(2), pad, pad, pad], [1.0, 0.0, 0.0, 0.0])
    }
}

fn main() {
    let out = std::env::args().nth(1).expect("usage: make_skin_test <output.pof>");

    let mut model = Model::default();
    model.version = Version::V23_02;
    model.textures = vec!["skintest".to_string()];

    model.submodels.0.push(make_submodel(0, None, "detail0", Vec3d::ZERO, cylinder()));
    model
        .submodels
        .0
        .push(make_submodel(1, Some(0), "bone0", Vec3d::new(0.0, 0.0, 0.0), bone_marker()));
    model
        .submodels
        .0
        .push(make_submodel(2, Some(1), "bone1", Vec3d::new(0.0, 0.0, 4.0), bone_marker()));
    model
        .submodels
        .0
        .push(make_submodel(3, Some(2), "bone2", Vec3d::new(0.0, 0.0, 4.0), bone_marker()));

    let hull_verts = &model.submodels.0[0].bsp_data.verts;
    let vertices = hull_verts
        .iter()
        .map(|v| {
            let (bone_indices, weights) = weights_for_z(v.z);
            SkinVertex { bone_indices, weights }
        })
        .collect();
    model.skin.push(SkinSection { mesh_submodel: SubmodelId(0), vertices });

    model.header.num_submodels = model.submodels.0.len() as u32;
    model.header.detail_levels = vec![SubmodelId(0)];
    model.header.max_radius = model.submodels.0[0].radius;
    model.header.bbox = BoundingBox {
        min: Vec3d::new(-RADIUS, -RADIUS, 0.0),
        max: Vec3d::new(RADIUS, RADIUS, 12.0),
    };
    model.header.mass = 10.0;
    model.header.moment_of_inertia.rvec.x = 0.1;
    model.header.moment_of_inertia.uvec.y = 0.1;
    model.header.moment_of_inertia.fvec.z = 0.1;
    model.recalc_all_children_ids();

    let mut file = std::io::BufWriter::new(std::fs::File::create(&out).unwrap());
    model.write(&mut file).unwrap();
    println!(
        "wrote {} ({} submodels, {} hull verts, {} skin records)",
        out,
        model.submodels.0.len(),
        model.submodels.0[0].bsp_data.verts.len(),
        model.skin[0].vertices.len()
    );
    drop(file);

    // self-check: parse the file back and verify the skin survived
    let parsed = pof::Parser::new(std::fs::File::open(&out).unwrap())
        .unwrap()
        .parse(out.clone().into())
        .unwrap();
    assert_eq!(parsed.submodels.0.len(), 4);
    assert_eq!(parsed.skin.len(), 1);
    assert_eq!(parsed.skin[0].vertices.len(), parsed.submodels.0[0].bsp_data.verts.len());
    // a mid-cylinder vert (z=2) must blend bone0/bone1 at 0.5/0.5
    let mid = parsed.submodels.0[0].bsp_data.verts.iter().position(|v| v.z == 2.0).unwrap();
    let sv = &parsed.skin[0].vertices[mid];
    assert_eq!(sv.bone_indices[..2], [SubmodelId(1), SubmodelId(2)]);
    assert_eq!(sv.weights, [0.5, 0.5, 0.0, 0.0]);
    println!("parse-back self-check OK (errors: {:?}, warnings: {})", parsed.errors, parsed.warnings.len());
}
