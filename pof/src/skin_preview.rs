use nalgebra::{Matrix3, Matrix4, Point3, Translation3, UnitQuaternion, Vector3};

use crate::{Model, SkinSection, SubmodelId, Vec3d, VertexId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnimationInterpolation {
    Step,
    Linear,
}

#[derive(Clone, Debug)]
pub enum AnimationValues {
    Translation(Vec<Vec3d>),
    Rotation(Vec<[f32; 4]>),
    Scale(Vec<Vec3d>),
}

#[derive(Clone, Debug)]
pub struct AnimationChannel {
    pub bone: SubmodelId,
    pub times: Vec<f32>,
    pub values: AnimationValues,
    pub interpolation: AnimationInterpolation,
}

#[derive(Clone, Debug)]
pub struct AnimationClip {
    pub name: String,
    pub duration: f32,
    pub channels: Vec<AnimationChannel>,
}

#[derive(Clone, Copy)]
struct LocalPose {
    translation: Vec3d,
    rotation: UnitQuaternion<f32>,
    scale: Vec3d,
}

/// One pose evaluator owns all editor skinning math. Rendering code only asks
/// it for deformed vertices and posed submodel transforms.
pub struct SkinPreview {
    bind_world: Vec<Matrix4<f32>>,
    inverse_bind: Vec<Matrix4<f32>>,
    world: Vec<Matrix4<f32>>,
    skin_matrices: Vec<Matrix4<f32>>,
    manual_rotation: Vec<[f32; 3]>,
}

impl SkinPreview {
    pub fn new(model: &Model) -> Self {
        let bind_world = build_world(
            model,
            &model
                .submodels
                .iter()
                .map(|submodel| LocalPose {
                    translation: submodel.offset,
                    rotation: UnitQuaternion::identity(),
                    scale: Vec3d::new(1.0, 1.0, 1.0),
                })
                .collect::<Vec<_>>(),
        );
        let inverse_bind = bind_world
            .iter()
            .map(|matrix| matrix.try_inverse().unwrap_or_else(Matrix4::identity))
            .collect();
        let world = bind_world.clone();
        let skin_matrices = world
            .iter()
            .zip(&inverse_bind)
            .map(|(world, inverse_bind)| world * inverse_bind)
            .collect();
        Self {
            world,
            bind_world,
            inverse_bind,
            skin_matrices,
            manual_rotation: vec![[0.0; 3]; model.submodels.len()],
        }
    }

    pub fn rotation_degrees(&self, bone: SubmodelId) -> [f32; 3] {
        self.manual_rotation
            .get(bone.0 as usize)
            .copied()
            .unwrap_or([0.0; 3])
            .map(f32::to_degrees)
    }

    pub fn set_rotation_degrees(&mut self, bone: SubmodelId, value: [f32; 3]) {
        if let Some(rotation) = self.manual_rotation.get_mut(bone.0 as usize) {
            *rotation = value.map(f32::to_radians);
        }
    }

    pub fn reset_bind_pose(&mut self) {
        self.manual_rotation.fill([0.0; 3]);
        self.world.clone_from(&self.bind_world);
        self.skin_matrices = self
            .world
            .iter()
            .zip(&self.inverse_bind)
            .map(|(world, inverse_bind)| world * inverse_bind)
            .collect();
    }

    pub fn evaluate(&mut self, model: &Model, clip: Option<&AnimationClip>, time: f32, looping: bool) {
        let mut pose = model
            .submodels
            .iter()
            .map(|submodel| LocalPose {
                translation: submodel.offset,
                rotation: UnitQuaternion::identity(),
                scale: Vec3d::new(1.0, 1.0, 1.0),
            })
            .collect::<Vec<_>>();

        if let Some(clip) = clip {
            let time = clip_time(time, clip.duration, looping);
            for channel in &clip.channels {
                let Some(local) = pose.get_mut(channel.bone.0 as usize) else { continue };
                match &channel.values {
                    AnimationValues::Translation(values) => {
                        local.translation += sample_vec3(&channel.times, values, time, channel.interpolation, Vec3d::ZERO)
                    }
                    AnimationValues::Rotation(values) => local.rotation = sample_quaternion(&channel.times, values, time, channel.interpolation),
                    AnimationValues::Scale(values) => {
                        local.scale = sample_vec3(&channel.times, values, time, channel.interpolation, Vec3d::new(1.0, 1.0, 1.0))
                    }
                }
            }
        }

        for (local, rotation) in pose.iter_mut().zip(&self.manual_rotation) {
            local.rotation *= UnitQuaternion::from_euler_angles(rotation[0], rotation[1], rotation[2]);
        }
        self.world = build_world(model, &pose);
        self.skin_matrices = self
            .world
            .iter()
            .zip(&self.inverse_bind)
            .map(|(world, inverse_bind)| world * inverse_bind)
            .collect();
    }

    pub fn submodel_transform(&self, id: SubmodelId) -> Matrix4<f32> {
        self.world.get(id.0 as usize).copied().unwrap_or_else(Matrix4::identity)
    }

    pub fn deform_positions(&self, model: &Model, section: &SkinSection) -> Vec<Vec3d> {
        let mesh = &model.submodels[section.mesh_submodel];
        let mesh_inverse = self.inverse_bind[section.mesh_submodel.0 as usize];
        mesh.bsp_data
            .verts
            .iter()
            .enumerate()
            .map(|(index, position)| {
                let bind_world_position = transform_point(&self.bind_world[section.mesh_submodel.0 as usize], *position);
                let mut result = Vector3::zeros();
                for slot in 0..4 {
                    let weight = section.vertices[index].weights[slot];
                    if weight == 0.0 {
                        continue;
                    }
                    let bone = section.vertices[index].bone_indices[slot].0 as usize;
                    result += Vector3::from(transform_point(&self.skin_matrices[bone], bind_world_position)) * weight;
                }
                transform_point(&mesh_inverse, Vec3d::from(result))
            })
            .collect()
    }

    pub fn deform_normal(&self, section: &SkinSection, vertex: VertexId, normal: Vec3d) -> Vec3d {
        let mesh = section.mesh_submodel.0 as usize;
        let mesh_inverse = self.inverse_bind[mesh];
        let mut result = Vector3::zeros();
        for slot in 0..4 {
            let weight = section.vertices[vertex.0 as usize].weights[slot];
            if weight == 0.0 {
                continue;
            }
            let bone = section.vertices[vertex.0 as usize].bone_indices[slot].0 as usize;
            result += self.skin_matrices[bone].fixed_view::<3, 3>(0, 0) * Vector3::from(normal) * weight;
        }
        let local = mesh_inverse.fixed_view::<3, 3>(0, 0) * result;
        // Degenerate geometry or a zero scale must not upload NaN normals to the GPU.
        if local.norm_squared().is_finite() && local.norm_squared() > f32::EPSILON {
            Vec3d::from(local.normalize())
        } else {
            Vec3d::ZERO
        }
    }

    pub fn heatmap(section: &SkinSection, bone: SubmodelId) -> Vec<f32> {
        section
            .vertices
            .iter()
            .map(|vertex| {
                // Never upload malformed weights as NaN heatmap values.
                vertex
                    .bone_indices
                    .iter()
                    .zip(vertex.weights)
                    .filter(|(id, weight)| **id == bone && weight.is_finite() && *weight > 0.0)
                    .map(|(_, weight)| weight)
                    .sum()
            })
            .collect()
    }

    pub fn transform_submodel_point(&self, id: SubmodelId, point: Vec3d) -> Vec3d {
        transform_point(&self.world[id.0 as usize], point)
    }

    pub fn transform_submodel_vector(&self, id: SubmodelId, vector: Vec3d) -> Vec3d {
        Vec3d::from(self.world[id.0 as usize].fixed_view::<3, 3>(0, 0) * Vector3::from(vector))
    }
}

fn build_world(model: &Model, pose: &[LocalPose]) -> Vec<Matrix4<f32>> {
    fn resolve(
        id: usize, model: &Model, pose: &[LocalPose], skin_roots: &[bool], world: &mut [Option<Matrix4<f32>>], visiting: &mut [bool],
    ) -> Matrix4<f32> {
        if let Some(matrix) = world[id] {
            return matrix;
        }
        // Malformed POF parent graphs must not recurse forever or index outside the model.
        if visiting[id] {
            return Matrix4::identity();
        }
        visiting[id] = true;
        // Match FSO: a parentless root is the model space and is not included
        // in the submodel chain used for skin matrices.
        let matrix = if let Some(parent) = model.submodels[SubmodelId(id as u32)]
            .parent
            .filter(|parent| (parent.0 as usize) < model.submodels.len())
        {
            let parent = resolve(parent.0 as usize, model, pose, skin_roots, world, visiting);
            let local = Translation3::from(Vector3::from(pose[id].translation)).to_homogeneous()
                * pose[id].rotation.to_homogeneous()
                * Matrix4::new_nonuniform_scaling(&Vector3::from(pose[id].scale));
            parent * local
        } else if skin_roots[id] {
            Matrix4::identity()
        } else {
            Translation3::from(Vector3::from(pose[id].translation)).to_homogeneous()
                * pose[id].rotation.to_homogeneous()
                * Matrix4::new_nonuniform_scaling(&Vector3::from(pose[id].scale))
        };
        visiting[id] = false;
        world[id] = Some(matrix);
        matrix
    }
    let mut world = vec![None; model.submodels.len()];
    let mut visiting = vec![false; model.submodels.len()];
    let mut skin_roots = vec![false; model.submodels.len()];
    for section in &model.skin {
        if let Some(root) = skin_roots.get_mut(section.mesh_submodel.0 as usize) {
            *root = true;
        }
    }
    (0..model.submodels.len())
        .map(|id| resolve(id, model, pose, &skin_roots, &mut world, &mut visiting))
        .collect()
}

fn transform_point(matrix: &Matrix4<f32>, point: Vec3d) -> Vec3d {
    Vec3d::from(matrix.transform_point(&Point3::from(point)))
}

pub fn clip_time(time: f32, duration: f32, looping: bool) -> f32 {
    if !time.is_finite() || !duration.is_finite() || duration <= 0.0 {
        0.0
    } else if looping {
        time.rem_euclid(duration)
    } else {
        time.clamp(0.0, duration)
    }
}

fn sample_indices(times: &[f32], time: f32) -> (usize, usize, f32) {
    if times.len() <= 1 || !time.is_finite() || !times[0].is_finite() || time <= times[0] {
        return (0, 0, 0.0);
    }
    let upper = times.partition_point(|sample| *sample <= time).min(times.len() - 1);
    if upper == 0 {
        return (0, 0, 0.0);
    }
    if upper == times.len() - 1 && time >= times[upper] {
        return (upper, upper, 0.0);
    }
    let lower = upper - 1;
    let span = times[upper] - times[lower];
    (lower, upper, if span > 0.0 { (time - times[lower]) / span } else { 0.0 })
}

fn sample_vec3(times: &[f32], values: &[Vec3d], time: f32, interpolation: AnimationInterpolation, fallback: Vec3d) -> Vec3d {
    // A malformed accessor pair may disagree on count; only complete samples are usable.
    let count = times.len().min(values.len());
    if count == 0 {
        return fallback;
    }
    let (times, values) = (&times[..count], &values[..count]);
    let (a, b, mut mix) = sample_indices(times, time);
    if interpolation == AnimationInterpolation::Step {
        mix = 0.0;
    }
    let sampled = values[a] * (1.0 - mix) + values[b] * mix;
    if sampled.x.is_finite() && sampled.y.is_finite() && sampled.z.is_finite() {
        sampled
    } else {
        fallback
    }
}

fn sample_quaternion(times: &[f32], values: &[[f32; 4]], time: f32, interpolation: AnimationInterpolation) -> UnitQuaternion<f32> {
    let count = times.len().min(values.len());
    if count == 0 {
        return UnitQuaternion::identity();
    }
    let (times, values) = (&times[..count], &values[..count]);
    let (a, b, mut mix) = sample_indices(times, time);
    if interpolation == AnimationInterpolation::Step {
        mix = 0.0;
    }
    quaternion(values[a]).slerp(&quaternion(values[b]), mix)
}

fn quaternion(value: [f32; 4]) -> UnitQuaternion<f32> {
    let quaternion = nalgebra::Quaternion::new(value[3], value[0], value[1], value[2]);
    if quaternion.norm_squared().is_finite() && quaternion.norm_squared() > f32::EPSILON {
        UnitQuaternion::new_normalize(quaternion)
    } else {
        UnitQuaternion::identity()
    }
}

pub(crate) fn convert_y_up_rotation(value: [f32; 4]) -> [f32; 4] {
    let source = quaternion(value).to_rotation_matrix();
    let basis = Matrix3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0);
    let converted = UnitQuaternion::from_matrix(&(basis * source.matrix() * basis));
    let q = converted.quaternion();
    [q.i, q.j, q.k, q.w]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BspData, SkinVertex, Submodel};

    fn model() -> Model {
        let mut model = Model::default();
        let mut mesh = Submodel { id: SubmodelId(0), name: "mesh".into(), ..Default::default() };
        mesh.bsp_data = BspData { verts: vec![Vec3d::new(2.0, 0.0, 0.0)], ..Default::default() };
        let bone = Submodel {
            id: SubmodelId(1),
            parent: Some(SubmodelId(0)),
            offset: Vec3d::new(1.0, 0.0, 0.0),
            name: "bone".into(),
            ..Default::default()
        };
        let child = Submodel {
            id: SubmodelId(2),
            parent: Some(SubmodelId(1)),
            offset: Vec3d::new(1.0, 0.0, 0.0),
            name: "child".into(),
            ..Default::default()
        };
        model.submodels.0 = vec![mesh, bone, child];
        model.skin = vec![SkinSection {
            mesh_submodel: SubmodelId(0),
            vertices: vec![SkinVertex {
                bone_indices: [SubmodelId(1); 4],
                weights: [1.0, 0.0, 0.0, 0.0],
            }],
        }];
        model
    }

    #[test]
    fn bind_pose_identity_and_one_bone_deformation() {
        let model = model();
        let mut preview = SkinPreview::new(&model);
        assert!((preview.deform_positions(&model, &model.skin[0])[0] - Vec3d::new(2.0, 0.0, 0.0)).magnitude() < 0.0001);
        preview.set_rotation_degrees(SubmodelId(1), [0.0, 0.0, 90.0]);
        preview.evaluate(&model, None, 0.0, false);
        assert!((preview.deform_positions(&model, &model.skin[0])[0] - Vec3d::new(1.0, 1.0, 0.0)).magnitude() < 0.0001);
    }

    #[test]
    fn child_helpers_follow_parent_pose_and_heatmap_matches_weight() {
        let model = model();
        let mut preview = SkinPreview::new(&model);
        preview.set_rotation_degrees(SubmodelId(1), [0.0, 0.0, 90.0]);
        preview.evaluate(&model, None, 0.0, false);
        assert!((preview.transform_submodel_point(SubmodelId(2), Vec3d::ZERO) - Vec3d::new(1.0, 1.0, 0.0)).magnitude() < 0.0001);
        assert_eq!(SkinPreview::heatmap(&model.skin[0], SubmodelId(1)), vec![1.0]);
    }

    #[test]
    fn parentless_rigid_submodel_keeps_its_offset() {
        let mut model = model();
        model.submodels.0.push(Submodel {
            id: SubmodelId(3),
            offset: Vec3d::new(5.0, 0.0, 0.0),
            name: "debris".into(),
            ..Default::default()
        });

        let preview = SkinPreview::new(&model);
        assert_eq!(preview.transform_submodel_point(SubmodelId(3), Vec3d::ZERO), Vec3d::new(5.0, 0.0, 0.0));
    }

    #[test]
    fn animation_interpolation_and_looping() {
        assert_eq!(clip_time(2.5, 2.0, true), 0.5);
        let values = [Vec3d::ZERO, Vec3d::new(2.0, 0.0, 0.0)];
        assert_eq!(sample_vec3(&[0.0, 2.0], &values, 1.0, AnimationInterpolation::Linear, Vec3d::ZERO), Vec3d::new(1.0, 0.0, 0.0));
        assert_eq!(sample_vec3(&[0.0, 2.0], &values, 1.0, AnimationInterpolation::Step, Vec3d::ZERO), Vec3d::ZERO);
    }

    #[test]
    fn non_finite_clip_times_fail_closed() {
        assert_eq!(clip_time(f32::NAN, 2.0, false), 0.0);
        assert_eq!(clip_time(f32::INFINITY, 2.0, true), 0.0);
        assert_eq!(clip_time(1.0, f32::NAN, false), 0.0);
        assert_eq!(clip_time(1.0, f32::INFINITY, false), 0.0);
    }

    #[test]
    fn mismatched_animation_accessors_use_only_complete_samples() {
        assert_eq!(
            sample_vec3(&[0.0, 1.0], &[Vec3d::new(3.0, 0.0, 0.0)], 0.5, AnimationInterpolation::Linear, Vec3d::ZERO),
            Vec3d::new(3.0, 0.0, 0.0)
        );
        let rotation = quaternion([0.0; 4]) * Vector3::x();
        assert!((rotation - Vector3::x()).norm() < 0.0001);
    }

    #[test]
    fn degenerate_deformed_normal_stays_finite() {
        let model = model();
        let preview = SkinPreview::new(&model);
        assert_eq!(preview.deform_normal(&model.skin[0], VertexId(0), Vec3d::ZERO), Vec3d::ZERO);
    }

    #[test]
    fn adversarial_heatmap_ignores_non_finite_weights() {
        let mut model = model();
        model.skin[0].vertices[0].weights[0] = f32::NAN;
        assert_eq!(SkinPreview::heatmap(&model.skin[0], SubmodelId(1)), vec![0.0]);
    }

    #[test]
    fn cyclic_bone_parenting_does_not_overflow() {
        let mut model = Model::default();
        model.submodels.0 = vec![
            Submodel {
                id: SubmodelId(0),
                parent: Some(SubmodelId(1)),
                name: "a".into(),
                ..Default::default()
            },
            Submodel {
                id: SubmodelId(1),
                parent: Some(SubmodelId(0)),
                name: "b".into(),
                ..Default::default()
            },
        ];
        let transform = SkinPreview::new(&model).submodel_transform(SubmodelId(0));
        assert!(transform.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn out_of_range_bone_parent_fails_closed() {
        let mut model = Model::default();
        model.submodels.0 = vec![Submodel {
            id: SubmodelId(0),
            parent: Some(SubmodelId(999)),
            name: "orphan".into(),
            ..Default::default()
        }];
        let transform = SkinPreview::new(&model).submodel_transform(SubmodelId(0));
        assert!(transform.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn non_finite_animation_samples_fail_closed() {
        let model = model();
        let mut preview = SkinPreview::new(&model);
        let clip = AnimationClip {
            name: "malformed".into(),
            duration: 1.0,
            channels: vec![AnimationChannel {
                bone: SubmodelId(1),
                times: vec![f32::NAN, 1.0],
                values: AnimationValues::Translation(vec![Vec3d::new(f32::NAN, 0.0, 0.0), Vec3d::new(1.0, 0.0, 0.0)]),
                interpolation: AnimationInterpolation::Linear,
            }],
        };
        preview.evaluate(&model, Some(&clip), 0.5, false);
        assert_eq!(preview.deform_positions(&model, &model.skin[0])[0], Vec3d::new(2.0, 0.0, 0.0));
    }

    #[test]
    fn empty_scale_channel_preserves_bind_pose() {
        let model = model();
        let mut preview = SkinPreview::new(&model);
        let clip = AnimationClip {
            name: "empty scale".into(),
            duration: 1.0,
            channels: vec![AnimationChannel {
                bone: SubmodelId(1),
                times: vec![],
                values: AnimationValues::Scale(vec![]),
                interpolation: AnimationInterpolation::Linear,
            }],
        };
        preview.evaluate(&model, Some(&clip), 0.5, false);
        assert_eq!(preview.deform_positions(&model, &model.skin[0])[0], Vec3d::new(2.0, 0.0, 0.0));
    }

    #[test]
    fn repeated_pose_and_reset_refreshes_cached_skin_matrices() {
        let model = model();
        let mut preview = SkinPreview::new(&model);
        for angle in [90.0, -90.0].into_iter().cycle().take(1_000) {
            preview.set_rotation_degrees(SubmodelId(1), [0.0, 0.0, angle]);
            preview.evaluate(&model, None, 0.0, false);
            assert!(preview.deform_positions(&model, &model.skin[0])[0].magnitude().is_finite());
            preview.reset_bind_pose();
            assert_eq!(preview.deform_positions(&model, &model.skin[0])[0], Vec3d::new(2.0, 0.0, 0.0));
        }
    }

    #[test]
    fn deep_bone_chain_does_not_overflow() {
        let mut model = Model::default();
        model.submodels.0 = (0..10_000)
            .map(|id| Submodel {
                id: SubmodelId(id),
                parent: (id > 0).then(|| SubmodelId(id - 1)),
                name: format!("bone_{id}"),
                ..Default::default()
            })
            .collect();
        let transform = SkinPreview::new(&model).submodel_transform(SubmodelId(9_999));
        assert!(transform.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn y_up_rotation_uses_basis_conjugation_and_bind_translation_delta_is_identity() {
        let source = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), std::f32::consts::FRAC_PI_2);
        let q = source.quaternion();
        let converted = quaternion(convert_y_up_rotation([q.i, q.j, q.k, q.w]));
        let rotated = converted * Vector3::x();
        assert!((rotated - Vector3::z()).norm() < 0.0001);

        let model = model();
        let mut preview = SkinPreview::new(&model);
        let clip = AnimationClip {
            name: "bind".into(),
            duration: 1.0,
            channels: vec![AnimationChannel {
                bone: SubmodelId(1),
                times: vec![0.0],
                values: AnimationValues::Translation(vec![Vec3d::ZERO]),
                interpolation: AnimationInterpolation::Linear,
            }],
        };
        preview.evaluate(&model, Some(&clip), 0.0, false);
        assert!((preview.deform_positions(&model, &model.skin[0])[0] - Vec3d::new(2.0, 0.0, 0.0)).magnitude() < 0.0001);
    }

    #[test]
    #[ignore = "performance smoke test; run explicitly"]
    fn nathan_size_preview_frame_stays_interactive() {
        let vertex_count = 10_828;
        let bone_count = 88;
        let mut model = Model::default();
        let mut mesh = Submodel { id: SubmodelId(0), name: "mesh".into(), ..Default::default() };
        mesh.bsp_data = BspData {
            verts: vec![Vec3d::new(1.0, 0.0, 0.0); vertex_count],
            ..Default::default()
        };
        model.submodels.0.push(mesh);
        model.submodels.0.extend((1..=bone_count).map(|id| Submodel {
            id: SubmodelId(id),
            parent: Some(SubmodelId(0)),
            name: format!("bone_{id}"),
            ..Default::default()
        }));
        model.skin = vec![SkinSection {
            mesh_submodel: SubmodelId(0),
            vertices: (0..vertex_count)
                .map(|index| SkinVertex {
                    bone_indices: [SubmodelId((index % bone_count as usize) as u32 + 1); 4],
                    weights: [0.4, 0.3, 0.2, 0.1],
                })
                .collect(),
        }];
        let mut preview = SkinPreview::new(&model);
        preview.evaluate(&model, None, 0.0, false);

        let start = std::time::Instant::now();
        let positions = preview.deform_positions(&model, &model.skin[0]);
        for vertex in 0..vertex_count {
            std::hint::black_box(preview.deform_normal(&model.skin[0], VertexId(vertex as u32), Vec3d::new(0.0, 1.0, 0.0)));
        }
        std::hint::black_box(positions);
        let elapsed = start.elapsed();
        assert!(elapsed.as_millis() < 50, "Nathan-sized skinning frame took {elapsed:?}");
    }
}
