use std::{
    collections::{HashMap, HashSet},
    fmt::Write as _,
    fs,
    panic::{catch_unwind, AssertUnwindSafe},
    path::Path,
};

use nalgebra::{Point3, Quaternion, UnitQuaternion};
use nalgebra_glm::Mat4;

use crate::{
    collision_box, AnimationChannel, AnimationClip, AnimationInterpolation, AnimationValues, BoundingBox, BspData, Model, NormalVec3, SkinSection,
    SkinVertex, Submodel, SubmodelId, TextureId, Turret, UpAxis, Vec3d, Version,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GltfSkinImportError {
    pub message: String,
}

impl std::fmt::Display for GltfSkinImportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for GltfSkinImportError {}

pub struct GltfSkinImportReport {
    pub model: Model,
    pub animations: Vec<AnimationClip>,
    pub mesh_vertices: usize,
    pub bones: usize,
    pub collision_proxies: usize,
    pub attachments: usize,
    pub turrets: usize,
}

pub fn import_gltf_animations(model: &Model, rigged_path: &Path) -> Result<Vec<AnimationClip>, GltfSkinImportError> {
    let (document, buffers, _) = gltf::import(rigged_path).map_err(|error| import_error(format!("read rigged glTF: {error}")))?;
    let nodes = document.nodes().collect::<Vec<_>>();
    let mut parents = vec![None; nodes.len()];
    for node in &nodes {
        for child in node.children() {
            parents[child.index()] = Some(node.index());
        }
    }
    let mesh_node = only_skinned_mesh(&nodes)?;
    let joints = mesh_node.skin().unwrap().joints().collect::<Vec<_>>();
    let names = short_bone_names(&joints.iter().map(|joint| joint.name()).collect::<Vec<_>>());
    let mut bone_ids = HashMap::new();
    let mut mapped_bones = HashSet::new();
    for (joint, name) in joints.iter().zip(names) {
        let bone = model
            .get_model_id_by_name(&name)
            .ok_or_else(|| import_error(format!("POF has no submodel matching glTF bone {:?}", name)))?;
        if !mapped_bones.insert(bone.0) {
            return Err(import_error(format!("multiple glTF joints map to POF bone {:?}", name)));
        }
        bone_ids.insert(joint.index(), bone);
    }
    for animation in document.animations() {
        for channel in animation.channels() {
            if channel.sampler().interpolation() == gltf::animation::Interpolation::CubicSpline {
                return Err(import_error(format!(
                    "animation {:?} uses cubic-spline interpolation, which FSO submodel animations cannot preserve",
                    animation.name().unwrap_or("unnamed")
                )));
            }
            if channel.target().property() == gltf::animation::Property::MorphTargetWeights {
                return Err(import_error(format!(
                    "animation {:?} uses morph-target weights, which FSO submodel animations do not support",
                    animation.name().unwrap_or("unnamed")
                )));
            }
            if !bone_ids.contains_key(&channel.target().node().index()) {
                return Err(import_error(format!(
                    "animation {:?} targets non-bone node {:?}",
                    animation.name().unwrap_or("unnamed"),
                    channel.target().node().name().unwrap_or("unnamed")
                )));
            }
        }
    }
    Ok(animation_clips(&document, &buffers, &bone_ids, &nodes, &parents))
}

pub fn animation_table(model: &Model, animations: &[AnimationClip], looping: bool) -> Result<String, GltfSkinImportError> {
    if animations.is_empty() {
        return Err(import_error("glTF contains no animation clips"));
    }

    let mut names = HashSet::new();
    let mut table = String::from("#Animations\n\n");
    for clip in animations {
        validate_table_name(&clip.name, "animation")?;
        if !names.insert(clip.name.to_lowercase()) {
            return Err(import_error(format!("duplicate animation name {:?}", clip.name)));
        }
        if !clip.duration.is_finite() || clip.duration <= 0.0 {
            return Err(import_error(format!("animation {:?} has invalid duration {}", clip.name, clip.duration)));
        }
        if clip.channels.is_empty() {
            return Err(import_error(format!("animation {:?} has no supported bone channels", clip.name)));
        }

        writeln!(table, "$Name: {}", clip.name).unwrap();
        writeln!(table, "$Type: scripted").unwrap();
        writeln!(table, "+Triggered By: {}", clip.name).unwrap();
        let flags = if looping {
            "\"loop\" \"reset at completion\""
        } else {
            "\"reset at completion\""
        };
        writeln!(table, "$Flags: ( {flags} )").unwrap();
        writeln!(table, "$Segment Parallel:").unwrap();
        writeln!(table, "$Wait:").unwrap();
        writeln!(table, "+Time: {:.6}", clip.duration).unwrap();

        let mut exported_channels = 0;
        let mut channel_targets = HashSet::new();
        for channel in &clip.channels {
            let bone = model
                .submodels
                .0
                .get(channel.bone.0 as usize)
                .ok_or_else(|| import_error(format!("animation {:?} references missing bone {}", clip.name, channel.bone.0)))?;
            validate_table_name(&bone.name, "bone")?;
            validate_channel(clip, channel)?;
            let property = match &channel.values {
                AnimationValues::Translation(_) => 0,
                AnimationValues::Rotation(_) => 1,
                AnimationValues::Scale(_) => 2,
            };
            if !channel_targets.insert((channel.bone.0, property)) {
                return Err(import_error(format!("animation {:?} has a duplicate channel for bone {:?}", clip.name, bone.name)));
            }
            if let AnimationValues::Scale(values) = &channel.values {
                if !values
                    .iter()
                    .all(|value| value.x.is_finite() && value.y.is_finite() && value.z.is_finite())
                {
                    return Err(import_error(format!("animation {:?} has a non-finite scale keyframe", clip.name)));
                }
                if values
                    .iter()
                    .all(|value| (value.x - 1.0).abs() <= 0.00001 && (value.y - 1.0).abs() <= 0.00001 && (value.z - 1.0).abs() <= 0.00001)
                {
                    continue;
                }
                return Err(import_error(format!(
                    "animation {:?} scales bone {:?}; FSO submodel animations do not support scale",
                    clip.name, bone.name
                )));
            }

            writeln!(table, "$Segment Sequential:").unwrap();
            writeln!(table, "+Submodel: {}", bone.name).unwrap();
            match &channel.values {
                AnimationValues::Translation(values) => {
                    write_translation_channel(&mut table, channel, values)?;
                }
                AnimationValues::Rotation(values) => {
                    write_rotation_channel(&mut table, channel, values)?;
                }
                AnimationValues::Scale(_) => unreachable!(),
            }
            writeln!(table, "+End Segment").unwrap();
            exported_channels += 1;
        }
        if exported_channels == 0 {
            return Err(import_error(format!("animation {:?} has no rotation or translation channels", clip.name)));
        }
        writeln!(table, "+End Segment\n").unwrap();
    }
    table.push_str("#End\n");
    Ok(table)
}

fn import_error(message: impl Into<String>) -> GltfSkinImportError {
    GltfSkinImportError { message: message.into() }
}

fn validate_table_name(name: &str, kind: &str) -> Result<(), GltfSkinImportError> {
    // Animation names must also be safe inside the quoted ship-table $Animations list.
    if name.trim().is_empty() || name.len() > crate::MAX_NAME_LEN || name.contains('"') || name.chars().any(char::is_control) {
        return Err(import_error(format!("{kind} name {:?} is not a valid FSO table name", name)));
    }
    Ok(())
}

fn validate_channel(clip: &AnimationClip, channel: &AnimationChannel) -> Result<(), GltfSkinImportError> {
    let value_count = match &channel.values {
        AnimationValues::Translation(values) | AnimationValues::Scale(values) => values.len(),
        AnimationValues::Rotation(values) => values.len(),
    };
    if channel.times.is_empty() || channel.times.len() != value_count {
        return Err(import_error(format!("animation {:?} has mismatched or empty keyframes", clip.name)));
    }
    let mut previous = -1.0;
    for &time in &channel.times {
        if !time.is_finite() || time < 0.0 || time > clip.duration || time < previous {
            return Err(import_error(format!("animation {:?} has invalid keyframe time {time}", clip.name)));
        }
        if time == previous {
            return Err(import_error(format!("animation {:?} has duplicate keyframe time {time}", clip.name)));
        }
        previous = time;
    }
    Ok(())
}

fn write_translation_channel(table: &mut String, channel: &AnimationChannel, values: &[Vec3d]) -> Result<(), GltfSkinImportError> {
    for (index, (&time, value)) in channel.times.iter().zip(values).enumerate() {
        if !value.x.is_finite() || !value.y.is_finite() || !value.z.is_finite() {
            return Err(import_error("translation keyframe is not finite"));
        }
        write_keyframe_prefix(table, channel, index, time);
        if channel.interpolation == AnimationInterpolation::Step || time == 0.0 {
            writeln!(table, "$Set Offset:").unwrap();
            writeln!(table, "+Target: {:.6}, {:.6}, {:.6}", value.x, value.y, value.z).unwrap();
            writeln!(table, "+Absolute").unwrap();
        } else {
            writeln!(table, "$Translation:").unwrap();
            writeln!(table, "+Vector: {:.6}, {:.6}, {:.6}", value.x, value.y, value.z).unwrap();
            writeln!(table, "+Absolute").unwrap();
            let previous = if index == 0 { 0.0 } else { channel.times[index - 1] };
            writeln!(table, "+Time: {:.6}", time - previous).unwrap();
        }
    }
    Ok(())
}

fn write_rotation_channel(table: &mut String, channel: &AnimationChannel, values: &[[f32; 4]]) -> Result<(), GltfSkinImportError> {
    for (index, (&time, value)) in channel.times.iter().zip(values).enumerate() {
        let [pitch, bank, heading] = quaternion_to_pbh(*value)?;
        write_keyframe_prefix(table, channel, index, time);
        if channel.interpolation == AnimationInterpolation::Step || time == 0.0 {
            writeln!(table, "$Set Orientation:").unwrap();
            writeln!(table, "+Angle: {pitch:.6}, {bank:.6}, {heading:.6}").unwrap();
            writeln!(table, "+Absolute").unwrap();
        } else {
            writeln!(table, "$Rotation:").unwrap();
            writeln!(table, "+Angle: {pitch:.6}, {bank:.6}, {heading:.6}").unwrap();
            writeln!(table, "+Absolute").unwrap();
            let previous = if index == 0 { 0.0 } else { channel.times[index - 1] };
            writeln!(table, "+Time: {:.6}", time - previous).unwrap();
        }
    }
    Ok(())
}

fn write_keyframe_prefix(table: &mut String, channel: &AnimationChannel, index: usize, time: f32) {
    if channel.interpolation == AnimationInterpolation::Step {
        let previous = if index == 0 { 0.0 } else { channel.times[index - 1] };
        if time > previous {
            writeln!(table, "$Wait:").unwrap();
            writeln!(table, "+Time: {:.6}", time - previous).unwrap();
        }
    }
}

fn quaternion_to_pbh(value: [f32; 4]) -> Result<[f32; 3], GltfSkinImportError> {
    if !value.iter().all(|value| value.is_finite()) {
        return Err(import_error("rotation keyframe is not finite"));
    }
    let quaternion = Quaternion::new(value[3], value[0], value[1], value[2]);
    if quaternion.norm_squared() <= f32::EPSILON {
        return Err(import_error("rotation keyframe has a zero quaternion"));
    }
    let rotation = UnitQuaternion::new_normalize(quaternion).to_rotation_matrix();
    let matrix = rotation.matrix();
    let pitch = (-matrix[(1, 2)]).clamp(-1.0, 1.0).asin();
    let (bank, heading) = if matrix[(1, 2)].abs() > 0.9999 {
        (0.0, (-matrix[(2, 0)]).atan2(matrix[(0, 0)]))
    } else {
        (matrix[(1, 0)].atan2(matrix[(1, 1)]), matrix[(0, 2)].atan2(matrix[(2, 2)]))
    };
    Ok([pitch.to_degrees(), bank.to_degrees(), heading.to_degrees()].map(|value| if value.abs() < 0.000001 { 0.0 } else { value }))
}

fn animation_clips(
    document: &gltf::Document, buffers: &[gltf::buffer::Data], bone_ids: &HashMap<usize, SubmodelId>, nodes: &[gltf::Node<'_>],
    parents: &[Option<usize>],
) -> Vec<AnimationClip> {
    document
        .animations()
        .enumerate()
        .map(|(animation_index, animation)| {
            let mut duration: f32 = 0.0;
            let channels = animation
                .channels()
                .filter_map(|channel| {
                    let node = channel.target().node();
                    let bone = *bone_ids.get(&node.index())?;
                    let reader = channel.reader(|buffer| Some(&buffers[buffer.index()]));
                    let times = reader.read_inputs()?.collect::<Vec<_>>();
                    duration = duration.max(times.last().copied().unwrap_or(0.0));
                    let interpolation = match channel.sampler().interpolation() {
                        gltf::animation::Interpolation::Step => AnimationInterpolation::Step,
                        gltf::animation::Interpolation::Linear | gltf::animation::Interpolation::CubicSpline => AnimationInterpolation::Linear,
                    };
                    let cubic = channel.sampler().interpolation() == gltf::animation::Interpolation::CubicSpline;
                    let (bind_translation, bind_rotation, bind_scale) = node.transform().decomposed();
                    let parent_transform = parents[node.index()]
                        .map(|parent| global_transform(parent, nodes, parents))
                        .unwrap_or_else(Mat4::identity);
                    let bind_rotation =
                        UnitQuaternion::new_normalize(Quaternion::new(bind_rotation[3], bind_rotation[0], bind_rotation[1], bind_rotation[2]));
                    let values = match reader.read_outputs()? {
                        gltf::animation::util::ReadOutputs::Translations(values) => {
                            let values = values.collect::<Vec<_>>();
                            let values = if cubic {
                                values.chunks_exact(3).map(|values| values[1]).collect()
                            } else {
                                values
                            };
                            AnimationValues::Translation(
                                values
                                    .into_iter()
                                    .map(|value| animation_translation_delta(&parent_transform, value, bind_translation))
                                    .collect(),
                            )
                        }
                        gltf::animation::util::ReadOutputs::Rotations(values) => {
                            let values = values.into_f32().collect::<Vec<_>>();
                            let values = if cubic {
                                values.chunks_exact(3).map(|values| values[1]).collect()
                            } else {
                                values
                            };
                            AnimationValues::Rotation(
                                values
                                    .into_iter()
                                    .map(|value| {
                                        let animated = UnitQuaternion::new_normalize(Quaternion::new(value[3], value[0], value[1], value[2]));
                                        let delta = animated * bind_rotation.inverse();
                                        let q = delta.quaternion();
                                        crate::skin_preview::convert_y_up_rotation([q.i, q.j, q.k, q.w])
                                    })
                                    .collect(),
                            )
                        }
                        gltf::animation::util::ReadOutputs::Scales(values) => {
                            let values = values.collect::<Vec<_>>();
                            let values = if cubic {
                                values.chunks_exact(3).map(|values| values[1]).collect()
                            } else {
                                values
                            };
                            AnimationValues::Scale(
                                values
                                    .into_iter()
                                    .map(|value| Vec3d::new(value[0] / bind_scale[0], value[1] / bind_scale[1], value[2] / bind_scale[2]))
                                    .collect(),
                            )
                        }
                        gltf::animation::util::ReadOutputs::MorphTargetWeights(_) => return None,
                    };
                    (times.len()
                        == match &values {
                            AnimationValues::Translation(values) | AnimationValues::Scale(values) => values.len(),
                            AnimationValues::Rotation(values) => values.len(),
                        })
                    .then_some(AnimationChannel { bone, times, values, interpolation })
                })
                .collect();
            AnimationClip {
                name: animation
                    .name()
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("Animation {}", animation_index + 1)),
                duration,
                channels,
            }
        })
        .collect()
}

fn animation_translation_delta(parent_transform: &Mat4, value: [f32; 3], bind: [f32; 3]) -> Vec3d {
    let delta = nalgebra::Vector3::new(value[0] - bind[0], value[1] - bind[1], value[2] - bind[2]);
    Vec3d::from(parent_transform.transform_vector(&delta)).to_coord(UpAxis::YUp)
}

enum Feature {
    Collision {
        name: String,
        bone: String,
        center: Vec3d,
        axes: [Vec3d; 3],
    },
    Attachment {
        name: String,
        bone: String,
        position: Vec3d,
    },
    Turret {
        name: String,
        bone: String,
        position: Vec3d,
        normal: Vec3d,
    },
}

fn parse_vec3(parts: &[&str], start: usize, path: &Path, line_number: usize) -> Vec3d {
    let parse = |index: usize| {
        let value = parts[index]
            .parse::<f32>()
            .unwrap_or_else(|_| panic!("{}:{}: '{}' is not a number", path.display(), line_number, parts[index]));
        assert!(value.is_finite(), "{}:{}: '{}' is not a finite number", path.display(), line_number, parts[index]);
        value
    };
    Vec3d::new(parse(start), parse(start + 1), parse(start + 2))
}

fn collision_axes_are_safe(axes: &[Vec3d; 3]) -> bool {
    const MAX_HALF_AXIS: f32 = 500_000.0;
    let lengths = axes.map(|axis| axis.magnitude());
    let axes_valid = axes
        .iter()
        .zip(lengths)
        .all(|(axis, length)| [axis.x, axis.y, axis.z].into_iter().all(f32::is_finite) && length > 0.00001 && length <= MAX_HALF_AXIS);
    if !axes_valid {
        return false;
    }
    // Nonzero axes can still be collinear and create a zero-volume collision proxy.
    axes[0].dot(&axes[1].cross(&axes[2])).abs() > lengths.into_iter().product::<f32>() * 0.0001
}

fn parse_features(path: &Path) -> Vec<Feature> {
    fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("read feature file {}: {error}", path.display()))
        .lines()
        .enumerate()
        .filter_map(|(line_index, line)| {
            let line_number = line_index + 1;
            let line = line.split('#').next().unwrap().trim();
            if line.is_empty() {
                return None;
            }
            let parts = line.split_whitespace().collect::<Vec<_>>();
            let feature = match parts[0] {
                "collision" if parts.len() == 15 => Feature::Collision {
                    name: parts[1].to_string(),
                    bone: parts[2].to_string(),
                    center: parse_vec3(&parts, 3, path, line_number),
                    axes: [
                        parse_vec3(&parts, 6, path, line_number),
                        parse_vec3(&parts, 9, path, line_number),
                        parse_vec3(&parts, 12, path, line_number),
                    ],
                },
                "attachment" if parts.len() == 6 => Feature::Attachment {
                    name: parts[1].to_string(),
                    bone: parts[2].to_string(),
                    position: parse_vec3(&parts, 3, path, line_number),
                },
                "turret" if parts.len() == 9 => Feature::Turret {
                    name: parts[1].to_string(),
                    bone: parts[2].to_string(),
                    position: parse_vec3(&parts, 3, path, line_number),
                    normal: parse_vec3(&parts, 6, path, line_number),
                },
                "attachment" => panic!("{}:{line_number}: attachment requires: name bone position(x y z)", path.display()),
                "turret" => panic!("{}:{line_number}: turret requires: name bone position(x y z) normal(x y z)", path.display()),
                "collision" => panic!("{}:{line_number}: collision requires: name bone center(x y z) and three half-axis vectors", path.display()),
                kind => panic!("{}:{line_number}: unknown feature type '{kind}'", path.display()),
            };
            let name = match &feature {
                Feature::Collision { name, .. } | Feature::Attachment { name, .. } | Feature::Turret { name, .. } => name,
            };
            assert!(
                !name.is_empty() && name.is_ascii() && name.len() <= crate::MAX_NAME_LEN,
                "{}:{line_number}: feature name must be 1..={} ASCII bytes",
                path.display(),
                crate::MAX_NAME_LEN
            );
            Some(feature)
        })
        .collect()
}

fn global_transform(index: usize, nodes: &[gltf::Node<'_>], parents: &[Option<usize>]) -> Mat4 {
    let mut chain = Vec::new();
    let mut current = Some(index);
    while let Some(node) = current {
        chain.push(nodes[node].clone());
        current = parents[node];
    }
    chain.into_iter().rev().fold(Mat4::identity(), |transform, node| {
        let local: Mat4 = node.transform().matrix().into();
        transform * local
    })
}

fn pof_position(transform: &Mat4, position: [f32; 3]) -> Vec3d {
    Vec3d::from(transform.transform_point(&Point3::from(position))).from_coord(UpAxis::YUp)
}

fn position_key(position: Vec3d) -> (i64, i64, i64) {
    const PRECISION: f64 = 10_000.0;
    let quantize = |value: f32| {
        let scaled = f64::from(value) * PRECISION;
        // Float-to-int casts saturate, which would alias hostile coordinates to valid vertices.
        assert!(scaled.is_finite() && scaled.abs() <= i64::MAX as f64, "non-finite or out-of-range mesh position");
        scaled.round() as i64
    };
    (quantize(position.x), quantize(position.y), quantize(position.z))
}

fn same_skin_weights(left: &SkinVertex, right: &SkinVertex) -> bool {
    left.bone_indices.iter().chain(&right.bone_indices).all(|bone| {
        let left_weight: f32 = left
            .bone_indices
            .iter()
            .zip(left.weights)
            .filter(|(candidate, _)| *candidate == bone)
            .map(|(_, weight)| weight)
            .sum();
        let right_weight: f32 = right
            .bone_indices
            .iter()
            .zip(right.weights)
            .filter(|(candidate, _)| *candidate == bone)
            .map(|(_, weight)| weight)
            .sum();
        (left_weight - right_weight).abs() <= 0.00001
    })
}

fn only_skinned_mesh<'nodes, 'document>(nodes: &'nodes [gltf::Node<'document>]) -> Result<&'nodes gltf::Node<'document>, GltfSkinImportError> {
    let mut matches = nodes.iter().filter(|node| node.mesh().is_some() && node.skin().is_some());
    let mesh = matches.next().ok_or_else(|| import_error("rigged glTF must contain exactly one skinned mesh"))?;
    if matches.next().is_some() {
        return Err(import_error("rigged glTF must contain exactly one skinned mesh"));
    }
    Ok(mesh)
}

fn strongest_influences(primary: ([u16; 4], [f32; 4]), secondary: Option<([u16; 4], [f32; 4])>) -> Vec<(u16, f32)> {
    let mut influences = primary
        .0
        .into_iter()
        .zip(primary.1)
        .chain(secondary.into_iter().flat_map(|(joints, weights)| joints.into_iter().zip(weights)))
        .filter(|(_, weight)| *weight > 0.0)
        .collect::<Vec<_>>();
    influences.sort_by(|a, b| b.1.total_cmp(&a.1));
    influences.truncate(4);
    influences
}

fn short_bone_names(names: &[Option<&str>]) -> Vec<String> {
    let common_prefix = names
        .iter()
        .filter_map(|name| *name)
        .reduce(|prefix, name| {
            let length = prefix
                .chars()
                .zip(name.chars())
                .take_while(|(left, right)| left == right)
                .map(|(character, _)| character.len_utf8())
                .sum();
            &prefix[..length]
        })
        .and_then(|prefix| prefix.rfind('_').map(|end| &prefix[..=end]))
        .filter(|prefix| !prefix.is_empty() && names.len() > 1);

    names
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let Some(name) = name else { return format!("bone{index}") };
            let mut short = common_prefix.and_then(|prefix| name.strip_prefix(prefix)).unwrap_or(name);
            short = short.rsplit(['/', '\\', ':']).next().unwrap_or(short);
            let end = short
                .char_indices()
                .map(|(index, character)| index + character.len_utf8())
                .take_while(|end| *end <= crate::MAX_NAME_LEN)
                .last()
                .unwrap_or(0);
            short[..end].to_string()
        })
        .collect()
}

pub fn import_gltf_skin(
    static_path: &Path, rigged_path: &Path, output_path: &Path, feature_path: Option<&Path>,
) -> Result<GltfSkinImportReport, GltfSkinImportError> {
    catch_unwind(AssertUnwindSafe(|| import_unchecked(static_path, rigged_path, output_path, feature_path))).map_err(|panic| GltfSkinImportError {
        message: panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|message| (*message).to_string()))
            .unwrap_or_else(|| "rigged glTF import failed".to_string()),
    })
}

fn import_unchecked(static_path: &Path, rigged_path: &Path, output_path: &Path, feature_path: Option<&Path>) -> GltfSkinImportReport {
    let features = feature_path.map(parse_features).unwrap_or_default();
    let mut model = crate::parse_gltf(static_path.to_path_buf());
    assert_eq!(model.submodels.len(), 1, "static glTF must contain exactly one mesh");
    model.version = Version::V23_02;

    let (document, buffers, _) = gltf::import(rigged_path).expect("read rigged glTF");
    let nodes = document.nodes().collect::<Vec<_>>();
    let mut parents = vec![None; nodes.len()];
    for node in &nodes {
        for child in node.children() {
            parents[child.index()] = Some(node.index());
        }
    }
    let mesh_node = only_skinned_mesh(&nodes).unwrap_or_else(|error| panic!("{error}"));
    let skin = mesh_node.skin().unwrap();
    let joints = skin.joints().collect::<Vec<_>>();
    let joint_nodes = joints.iter().map(|joint| joint.index()).collect::<Vec<_>>();
    let first_bone = model.submodels.len() as u32;
    let bone_ids = joint_nodes
        .iter()
        .enumerate()
        .map(|(joint, node)| (*node, SubmodelId(first_bone + joint as u32)))
        .collect::<HashMap<_, _>>();
    let animations = animation_clips(&document, &buffers, &bone_ids, &nodes, &parents);
    let detail0 = model.header.detail_levels.first().copied().unwrap_or_else(|| {
        let detail0 = SubmodelId(0);
        model.header.detail_levels.push(detail0);
        detail0
    });
    let detail0_offset = model.submodels[detail0].offset;
    let mut bones_by_name = HashMap::new();
    let mut bone_positions = HashMap::new();

    let shortened_bone_names = short_bone_names(&joints.iter().map(|joint| joint.name()).collect::<Vec<_>>());
    for (joint_index, joint) in joints.iter().enumerate() {
        let node_index = joint.index();
        let position = pof_position(&global_transform(node_index, &nodes, &parents), [0.0; 3]);
        let bone_id = SubmodelId(first_bone + joint_index as u32);
        let bone_name = shortened_bone_names[joint_index].clone();
        let mut ancestor = parents[node_index];
        let parent = loop {
            match ancestor {
                Some(index) if bone_ids.contains_key(&index) => break bone_ids[&index],
                Some(index) => ancestor = parents[index],
                None => break detail0,
            }
        };
        let parent_position = if parent == detail0 {
            detail0_offset
        } else {
            pof_position(&global_transform(joint_nodes[(parent.0 - first_bone) as usize], &nodes, &parents), [0.0; 3])
        };
        assert!(bones_by_name.insert(bone_name.clone(), bone_id).is_none(), "duplicate shortened bone name '{bone_name}'");
        if let Some(full_name) = joint.name() {
            if let Some(existing) = bones_by_name.insert(full_name.to_string(), bone_id) {
                assert_eq!(existing, bone_id, "bone name '{full_name}' is ambiguous after shortening");
            }
        }
        bone_positions.insert(bone_id, position);
        model.submodels.0.push(Submodel {
            id: bone_id,
            parent: Some(parent),
            offset: position - parent_position,
            geo_center: position - parent_position,
            bbox: BoundingBox { min: Vec3d::ZERO, max: Vec3d::ZERO },
            radius: 0.0001,
            name: bone_name,
            bsp_data: BspData::default(),
            ..Default::default()
        });
    }
    bones_by_name.entry("detail0".to_string()).or_insert(detail0);
    bones_by_name.entry(model.submodels[detail0].name.clone()).or_insert(detail0);
    bone_positions.insert(detail0, detail0_offset);

    let mesh_transform = global_transform(mesh_node.index(), &nodes, &parents);
    let mut weights_by_position = HashMap::new();
    let mut rig_positions = Vec::new();
    for primitive in mesh_node.mesh().unwrap().primitives() {
        let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
        let positions = reader.read_positions().expect("mesh positions");
        let joints0 = reader.read_joints(0).expect("JOINTS_0").into_u16();
        let weights0 = reader.read_weights(0).expect("WEIGHTS_0").into_f32();
        let mut joints1 = reader.read_joints(1).map(|joints| joints.into_u16());
        let mut weights1 = reader.read_weights(1).map(|weights| weights.into_f32());
        assert_eq!(joints1.is_some(), weights1.is_some(), "JOINTS_1 and WEIGHTS_1 must be provided together");
        for ((position, joint_indices), weights) in positions.zip(joints0).zip(weights0) {
            let secondary = match (&mut joints1, &mut weights1) {
                (Some(joints), Some(weights)) => Some((joints.next().expect("JOINTS_1 vertex"), weights.next().expect("WEIGHTS_1 vertex"))),
                _ => None,
            };
            let influences = strongest_influences((joint_indices, weights), secondary)
                .into_iter()
                .map(|(joint, weight)| (bone_ids[&joint_nodes[joint as usize]], weight))
                .collect::<Vec<_>>();
            let total = influences.iter().map(|(_, weight)| weight).sum::<f32>();
            assert!(total.is_finite() && total > 0.0, "unweighted or invalid mesh vertex");
            let mut bone_indices = [detail0; 4];
            let mut vertex_weights = [0.0; 4];
            for (slot, (bone, weight)) in influences.into_iter().enumerate() {
                bone_indices[slot] = bone;
                vertex_weights[slot] = weight / total;
            }
            let position = pof_position(&mesh_transform, position);
            let skin_vertex = SkinVertex { bone_indices, weights: vertex_weights };
            if let Some(existing) = weights_by_position.insert(position_key(position), skin_vertex.clone()) {
                assert!(
                    same_skin_weights(&existing, &skin_vertex),
                    "coincident rigged vertices have different skin weights; the static POF vertex cannot represent both"
                );
            }
            rig_positions.push((position, skin_vertex));
        }
        if let Some(joints) = &mut joints1 {
            assert!(joints.next().is_none(), "JOINTS_1 has more vertices than POSITION");
        }
        if let Some(weights) = &mut weights1 {
            assert!(weights.next().is_none(), "WEIGHTS_1 has more vertices than POSITION");
        }
    }
    let skin_vertices = model.submodels[detail0]
        .bsp_data
        .verts
        .iter()
        .map(|position| {
            weights_by_position.get(&position_key(*position)).cloned().unwrap_or_else(|| {
                let nearest = rig_positions
                    .iter()
                    .min_by(|(a, _), (b, _)| (*a - *position).magnitude_squared().total_cmp(&(*b - *position).magnitude_squared()))
                    .unwrap();
                let distance = (nearest.0 - *position).magnitude();
                assert!(distance <= 0.00001, "no rig weight for static vertex {position}; nearest rig vertex {} (distance {distance})", nearest.0);
                nearest.1.clone()
            })
        })
        .collect::<Vec<_>>();
    model.skin.push(SkinSection { mesh_submodel: detail0, vertices: skin_vertices });

    let collision_count = features.iter().filter(|feature| matches!(feature, Feature::Collision { .. })).count();
    let attachment_count = features.iter().filter(|feature| matches!(feature, Feature::Attachment { .. })).count();
    let turret_count = features.iter().filter(|feature| matches!(feature, Feature::Turret { .. })).count();
    if collision_count > 0 {
        crate::properties_set_flag(&mut model.submodels[detail0].properties, "$nocollide_this_only");
        let invisible_texture = model
            .textures
            .iter()
            .position(|texture| texture.eq_ignore_ascii_case("invisible"))
            .unwrap_or_else(|| {
                model.textures.push("invisible".to_string());
                model.textures.len() - 1
            });
        let invisible_texture = TextureId(invisible_texture as u32);
        for feature in &features {
            let Feature::Collision { name, bone, center, axes } = feature else {
                continue;
            };
            assert!(collision_axes_are_safe(axes), "collision proxy '{name}' has a zero-sized or excessively large axis");
            assert!(
                !model.submodels.iter().any(|submodel| submodel.name == *name),
                "collision proxy name '{name}' duplicates a bone or another feature"
            );
            let parent = *bones_by_name
                .get(bone)
                .unwrap_or_else(|| panic!("collision proxy '{name}' references unknown bone '{bone}'"));
            let parent_position = bone_positions[&parent];
            let id = SubmodelId(model.submodels.len() as u32);
            let mut submodel = Submodel {
                id,
                parent: Some(parent),
                offset: *center - parent_position,
                geo_center: Vec3d::ZERO,
                name: name.clone(),
                bsp_data: collision_box(*axes, invisible_texture),
                ..Default::default()
            };
            crate::properties_set_flag(&mut submodel.properties, "$collide_invisible");
            submodel.bbox = submodel.recalc_bbox();
            submodel.radius = submodel.recalc_radius();
            model.submodels.0.push(submodel);
        }
    }
    for feature in &features {
        let (name, bone, position, turret_normal) = match feature {
            Feature::Attachment { name, bone, position } => (name, bone, position, None),
            Feature::Turret { name, bone, position, normal } => (name, bone, position, Some(*normal)),
            Feature::Collision { .. } => continue,
        };
        assert!(!model.submodels.iter().any(|submodel| submodel.name == *name), "attachment name '{name}' duplicates a bone or another feature");
        let parent = *bones_by_name
            .get(bone)
            .unwrap_or_else(|| panic!("attachment '{name}' references unknown bone '{bone}'"));
        let id = SubmodelId(model.submodels.len() as u32);
        let mut submodel = Submodel {
            id,
            parent: Some(parent),
            offset: *position - bone_positions[&parent],
            geo_center: Vec3d::ZERO,
            bbox: BoundingBox { min: Vec3d::ZERO, max: Vec3d::ZERO },
            radius: 0.0001,
            name: name.clone(),
            bsp_data: BspData::default(),
            ..Default::default()
        };
        crate::properties_update_field(&mut submodel.properties, "$special", "subsystem");
        model.submodels.0.push(submodel);
        if let Some(normal) = turret_normal {
            model.turrets.push(Turret {
                base_model: id,
                gun_model: id,
                normal: NormalVec3::try_from(normal).unwrap_or_else(|_| panic!("turret '{name}' has a zero normal")),
                fire_points: vec![Vec3d::ZERO],
            });
        }
    }
    model.header.num_submodels = model.submodels.len() as u32;
    model.recalc_all_children_ids();
    for id in (first_bone as usize + joints.len())..model.submodels.len() {
        model.expand_bounds_for_submodel(detail0, SubmodelId(id as u32));
    }
    let mut bytes = Vec::new();
    model.write(&mut bytes).expect("write skinned POF");
    let parsed = crate::Parser::new(std::io::Cursor::new(&bytes))
        .expect("parse output POF header")
        .parse(output_path.to_path_buf())
        .expect("parse output POF");
    assert_eq!(parsed.skin.len(), 1);
    assert!(parsed.errors.is_empty(), "parse-back errors: {:?}", parsed.errors);
    assert_eq!(parsed.skin[0].vertices.len(), parsed.submodels[detail0].bsp_data.verts.len());
    assert_eq!(parsed.turrets.len(), turret_count);
    assert_eq!(parsed.submodels.len(), 1 + joints.len() + collision_count + attachment_count + turret_count);
    assert!(parsed.submodels.iter().all(|submodel| submodel.radius > 0.00001), "FSO rejects submodel radii <= 0.00001");
    crate::replace_file(output_path, &bytes).expect("replace output POF");
    GltfSkinImportReport {
        model: parsed,
        animations,
        mesh_vertices: model.submodels[detail0].bsp_data.verts.len(),
        bones: joints.len(),
        collision_proxies: collision_count,
        attachments: attachment_count,
        turrets: turret_count,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        animation_table, animation_translation_delta, collision_axes_are_safe, import_gltf_animations, import_gltf_skin, only_skinned_mesh,
        parse_vec3, position_key, quaternion_to_pbh, same_skin_weights, short_bone_names, strongest_influences,
    };
    use crate::{
        properties_get_field, skin_preview::SkinPreview, AnimationChannel, AnimationClip, AnimationInterpolation, AnimationValues, Model, SkinVertex,
        Submodel, SubmodelId, Vec3d,
    };
    use std::path::{Path, PathBuf};

    #[test]
    fn short_bone_name_keeps_existing_short_names_and_removes_long_prefixes() {
        assert_eq!(short_bone_names(&[Some("hip")]), vec!["hip"]);
        assert_eq!(short_bone_names(&[Some("rp_nathan_animated_003_walking_hip"), Some("rp_nathan_animated_003_walking_hand")]), vec!["hip", "hand"]);
        assert_eq!(short_bone_names(&[None, None, None, None, None, None, None, None])[7], "bone7");
    }

    #[test]
    fn short_bone_names_handle_unicode_prefixes_and_byte_limits() {
        assert_eq!(short_bone_names(&[Some("é_arm"), Some("ê_leg")]), vec!["é_arm", "ê_leg"]);
        let shortened = short_bone_names(&[Some("骨".repeat(31).as_str())]);
        assert!(shortened[0].len() <= crate::MAX_NAME_LEN);
        assert!(!shortened[0].is_empty());
    }

    #[test]
    fn animation_table_exports_scripted_linear_and_step_channels() {
        let mut model = Model::default();
        model.submodels.0 = vec![
            Submodel { id: SubmodelId(0), name: "root".into(), ..Default::default() },
            Submodel {
                id: SubmodelId(1),
                parent: Some(SubmodelId(0)),
                name: "arm".into(),
                ..Default::default()
            },
        ];
        let half_angle = std::f32::consts::FRAC_PI_4;
        let clip = AnimationClip {
            name: "Wave".into(),
            duration: 1.0,
            channels: vec![
                AnimationChannel {
                    bone: SubmodelId(1),
                    times: vec![0.25, 1.0],
                    values: AnimationValues::Rotation(vec![[0.0, 0.0, 0.0, 1.0], [half_angle.sin(), 0.0, 0.0, half_angle.cos()]]),
                    interpolation: AnimationInterpolation::Linear,
                },
                AnimationChannel {
                    bone: SubmodelId(1),
                    times: vec![0.0, 0.5],
                    values: AnimationValues::Translation(vec![Vec3d::ZERO, Vec3d::new(1.0, 2.0, 3.0)]),
                    interpolation: AnimationInterpolation::Step,
                },
                AnimationChannel {
                    bone: SubmodelId(1),
                    times: vec![0.0, 1.0],
                    values: AnimationValues::Scale(vec![Vec3d::new(1.0, 1.0, 1.0); 2]),
                    interpolation: AnimationInterpolation::Linear,
                },
            ],
        };

        let table = animation_table(&model, &[clip.clone()], false).unwrap();
        assert!(table.starts_with("#Animations\n\n$Name: Wave\n$Type: scripted\n+Triggered By: Wave\n"));
        assert!(table.contains("$Flags: ( \"reset at completion\" )"));
        assert!(table.contains("+Submodel: arm\n$Rotation:\n+Angle: 0.000000, 0.000000, 0.000000\n+Absolute\n+Time: 0.250000"));
        assert!(table.contains("$Rotation:\n+Angle: 90.000000, 0.000000, 0.000000\n+Absolute\n+Time: 0.750000"));
        assert!(table.contains("$Wait:\n+Time: 0.500000\n$Set Offset:\n+Target: 1.000000, 2.000000, 3.000000\n+Absolute"));
        assert!(table.ends_with("+End Segment\n\n#End\n"));

        let looping = animation_table(&model, &[clip], true).unwrap();
        assert!(looping.contains("$Flags: ( \"loop\" \"reset at completion\" )"));
    }

    #[test]
    fn animation_table_rejects_scale_instead_of_dropping_it() {
        let mut model = Model::default();
        model.submodels.0 = vec![Submodel { id: SubmodelId(0), name: "bone".into(), ..Default::default() }];
        let clip = AnimationClip {
            name: "Scaled".into(),
            duration: 1.0,
            channels: vec![AnimationChannel {
                bone: SubmodelId(0),
                times: vec![0.0, 1.0],
                values: AnimationValues::Scale(vec![Vec3d::new(1.0, 1.0, 1.0), Vec3d::new(2.0, 2.0, 2.0)]),
                interpolation: AnimationInterpolation::Linear,
            }],
        };

        let error = animation_table(&model, &[clip], false).unwrap_err();
        assert!(error.message.contains("do not support scale"));
    }

    #[test]
    fn adversarial_animation_table_rejects_duplicate_step_times() {
        let mut model = Model::default();
        model.submodels.0 = vec![Submodel { id: SubmodelId(0), name: "bone".into(), ..Default::default() }];
        let clip = AnimationClip {
            name: "duplicate times".into(),
            duration: 1.0,
            channels: vec![AnimationChannel {
                bone: SubmodelId(0),
                times: vec![0.0, 0.0],
                values: AnimationValues::Translation(vec![Vec3d::ZERO, Vec3d::new(1.0, 0.0, 0.0)]),
                interpolation: AnimationInterpolation::Step,
            }],
        };

        assert!(animation_table(&model, &[clip], false)
            .unwrap_err()
            .message
            .contains("duplicate keyframe time"));
    }

    #[test]
    fn adversarial_animation_table_rejects_duplicate_property_channels() {
        let mut model = Model::default();
        model.submodels.0 = vec![Submodel { id: SubmodelId(0), name: "bone".into(), ..Default::default() }];
        let channel = AnimationChannel {
            bone: SubmodelId(0),
            times: vec![0.0, 1.0],
            values: AnimationValues::Rotation(vec![[0.0, 0.0, 0.0, 1.0]; 2]),
            interpolation: AnimationInterpolation::Linear,
        };
        let clip = AnimationClip {
            name: "duplicate channels".into(),
            duration: 1.0,
            channels: vec![channel.clone(), channel],
        };

        assert!(animation_table(&model, &[clip], false).unwrap_err().message.contains("duplicate channel"));
    }

    #[test]
    fn adversarial_animation_table_rejects_unquotable_names() {
        let mut model = Model::default();
        model.submodels.0 = vec![Submodel { id: SubmodelId(0), name: "bone".into(), ..Default::default() }];
        let clip = AnimationClip {
            name: "bad\"name".into(),
            duration: 1.0,
            channels: vec![AnimationChannel {
                bone: SubmodelId(0),
                times: vec![0.0, 1.0],
                values: AnimationValues::Translation(vec![Vec3d::ZERO; 2]),
                interpolation: AnimationInterpolation::Linear,
            }],
        };

        assert!(animation_table(&model, &[clip], false)
            .unwrap_err()
            .message
            .contains("valid FSO table name"));
    }

    #[test]
    fn adversarial_animation_import_rejects_two_joints_mapped_to_one_pof_bone() {
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/RiggedSimple.glb");
        let mut bytes = std::fs::read(&fixture).unwrap();
        let old = b"Bone.001\"";
        let replacement = b"Bone\"    ";
        let offset = bytes.windows(old.len()).position(|window| window == old).unwrap();
        bytes[offset..offset + old.len()].copy_from_slice(replacement);
        let duplicate = std::env::temp_dir().join(format!("pof-tools-duplicate-bones-{}.glb", std::process::id()));
        std::fs::write(&duplicate, bytes).unwrap();

        let mut model = Model::default();
        model.submodels.0 = vec![
            Submodel { id: SubmodelId(0), name: "Bone".into(), ..Default::default() },
            Submodel {
                id: SubmodelId(1),
                name: "Bone.001".into(),
                ..Default::default()
            },
        ];
        let error = import_gltf_animations(&model, &duplicate).unwrap_err();
        std::fs::remove_file(duplicate).unwrap();

        assert!(error.message.contains("multiple glTF joints map to POF bone"));
    }

    #[test]
    fn secondary_joint_set_contributes_to_the_strongest_four_influences() {
        let influences = strongest_influences(
            ([0, 1, 2, 3], [0.1, 0.2, 0.3, 0.4]),
            Some(([4, 5, 6, 7], [0.9, 0.8, 0.05, 0.01])),
        );

        assert_eq!(influences.iter().map(|(joint, _)| *joint).collect::<Vec<_>>(), vec![4, 5, 3, 2]);
    }

    #[test]
    fn skinned_mesh_selection_rejects_multiple_matches() {
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/RiggedSimple.glb");
        let (document, _, _) = gltf::import(fixture).unwrap();
        let mesh = document.nodes().find(|node| node.mesh().is_some() && node.skin().is_some()).unwrap();
        let duplicate = vec![mesh.clone(), mesh];

        assert!(only_skinned_mesh(&duplicate).unwrap_err().message.contains("exactly one skinned mesh"));
    }

    #[test]
    fn quaternion_conversion_matches_fso_pitch_bank_heading_axes() {
        let half_angle = std::f32::consts::FRAC_PI_4;
        let cases = [
            ([half_angle.sin(), 0.0, 0.0, half_angle.cos()], [90.0, 0.0, 0.0]),
            ([0.0, 0.0, half_angle.sin(), half_angle.cos()], [0.0, 90.0, 0.0]),
            ([0.0, half_angle.sin(), 0.0, half_angle.cos()], [0.0, 0.0, 90.0]),
        ];
        for (quaternion, expected) in cases {
            let actual = quaternion_to_pbh(quaternion).unwrap();
            assert!(actual
                .into_iter()
                .zip(expected)
                .all(|(actual, expected)| (actual - expected).abs() < 0.001));
        }
    }

    #[test]
    fn importer_returns_an_error_for_missing_input() {
        let missing = Path::new("this-rigged-import-file-does-not-exist.glb");
        let output = std::env::temp_dir().join(format!("pof-tools-import-preserve-{}.pof", std::process::id()));
        std::fs::write(&output, b"existing").unwrap();
        let result = import_gltf_skin(missing, missing, &output, None);

        assert!(result.is_err());
        assert_eq!(std::fs::read(&output).unwrap(), b"existing");
        std::fs::remove_file(output).unwrap();
    }

    #[test]
    fn khronos_rigged_simple_exercises_import_features_and_preview() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let glb = fixtures.join("RiggedSimple.glb");
        let features = fixtures.join("RiggedSimple.features.txt");
        let temp = std::env::temp_dir();
        let output = temp.join(format!("pof-tools-rigged-simple-{}.pof", std::process::id()));
        let control_output = temp.join(format!("pof-tools-rigged-simple-control-{}.pof", std::process::id()));

        let control = import_gltf_skin(&glb, &glb, &control_output, None).unwrap();
        assert_eq!((control.mesh_vertices, control.bones, control.animations.len()), (96, 2, 1));
        assert_eq!((control.collision_proxies, control.attachments, control.turrets), (0, 0, 0));
        assert_eq!(control.model.submodels.len(), 3);
        assert!(control.model.header.max_radius > 1.0);

        let report = import_gltf_skin(&glb, &glb, &output, Some(&features)).unwrap();
        assert_eq!((report.mesh_vertices, report.bones, report.animations.len()), (96, 2, 1));
        assert_eq!((report.collision_proxies, report.attachments, report.turrets), (1, 1, 1));
        assert_eq!(report.model.validate_skin(), Ok(()));
        assert_eq!(report.model.skin[0].vertices.len(), report.mesh_vertices);
        assert!(report.model.header.max_radius.is_finite() && report.model.header.max_radius > 1.0);

        let detail0 = report.model.header.detail_levels[0];
        let bone = report.model.get_model_id_by_name("Bone").unwrap();
        let child_bone = report.model.get_model_id_by_name("Bone.001").unwrap();
        let collision = report.model.get_model_id_by_name("collision_root").unwrap();
        let attachment = report.model.get_model_id_by_name("sensor").unwrap();
        let turret = report.model.get_model_id_by_name("turret_test").unwrap();
        assert_eq!(report.model.submodels[collision].parent, Some(detail0));
        assert!(report.model.submodels[collision].properties.contains("$collide_invisible"));
        assert_eq!(report.model.submodels[attachment].parent, Some(bone));
        assert_eq!(properties_get_field(&report.model.submodels[attachment].properties, "$special"), Some("subsystem"));
        assert_eq!(report.model.submodels[turret].parent, Some(child_bone));
        assert!(report
            .model
            .turrets
            .iter()
            .any(|entry| entry.base_model == turret && entry.gun_model == turret));

        let section = &report.model.skin[0];
        let heatmap = SkinPreview::heatmap(section, bone);
        assert_eq!(heatmap.len(), report.mesh_vertices);
        assert!(heatmap.iter().any(|weight| *weight > 0.0));
        assert!(heatmap.iter().all(|weight| weight.is_finite() && *weight >= 0.0 && *weight <= 1.0));

        let mut preview = SkinPreview::new(&report.model);
        let bind = preview.deform_positions(&report.model, section);
        let clip = &report.animations[0];
        preview.evaluate(&report.model, Some(clip), clip.duration * 0.5, false);
        let animated = preview.deform_positions(&report.model, section);
        assert!(animated
            .iter()
            .all(|position| position.x.is_finite() && position.y.is_finite() && position.z.is_finite()));
        assert!(bind.iter().zip(&animated).any(|(before, after)| (*before - *after).magnitude() > 0.0001));
        assert!(preview.transform_submodel_point(attachment, Vec3d::ZERO).magnitude().is_finite());
        assert!(preview.transform_submodel_point(turret, Vec3d::ZERO).magnitude().is_finite());

        let animations = import_gltf_animations(&report.model, &glb).unwrap();
        assert_eq!((animations.len(), animations[0].channels.len()), (1, 3));

        let first_bytes = std::fs::read(&output).unwrap();
        import_gltf_skin(&glb, &glb, &output, Some(&features)).unwrap();
        assert_eq!(std::fs::read(&output).unwrap(), first_bytes);

        std::fs::remove_file(output).unwrap();
        std::fs::remove_file(control_output).unwrap();
    }

    #[test]
    #[should_panic(expected = "is not a finite number")]
    fn feature_vectors_reject_non_finite_values() {
        parse_vec3(&["inf", "0", "0"], 0, Path::new("hostile.features"), 1);
    }

    #[test]
    fn collision_axes_reject_overflowing_geometry() {
        assert!(collision_axes_are_safe(&[
            crate::Vec3d::new(1.0, 0.0, 0.0),
            crate::Vec3d::new(0.0, 1.0, 0.0),
            crate::Vec3d::new(0.0, 0.0, 1.0),
        ]));
        assert!(!collision_axes_are_safe(&[
            crate::Vec3d::new(f32::MAX, 0.0, 0.0),
            crate::Vec3d::new(0.0, 1.0, 0.0),
            crate::Vec3d::new(0.0, 0.0, 1.0),
        ]));
    }

    #[test]
    fn adversarial_collision_axes_reject_zero_volume_boxes() {
        assert!(!collision_axes_are_safe(&[
            crate::Vec3d::new(1.0, 0.0, 0.0),
            crate::Vec3d::new(2.0, 0.0, 0.0),
            crate::Vec3d::new(0.0, 0.0, 1.0),
        ]));
    }

    #[test]
    fn coincident_vertex_weight_conflicts_are_detected() {
        let left = SkinVertex {
            bone_indices: [SubmodelId(1); 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        let right = SkinVertex {
            bone_indices: [SubmodelId(2); 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        let reordered = SkinVertex {
            bone_indices: [SubmodelId(2), SubmodelId(1), SubmodelId(1), SubmodelId(1)],
            weights: [0.25, 0.75, 0.0, 0.0],
        };
        let ordered = SkinVertex {
            bone_indices: [SubmodelId(1), SubmodelId(2), SubmodelId(1), SubmodelId(1)],
            weights: [0.75, 0.25, 0.0, 0.0],
        };
        assert!(!same_skin_weights(&left, &right));
        assert!(same_skin_weights(&left, &left));
        assert!(same_skin_weights(&ordered, &reordered));
    }

    #[test]
    fn adversarial_position_keys_reject_non_finite_or_unrepresentable_coordinates() {
        for position in [crate::Vec3d::new(f32::NAN, 0.0, 0.0), crate::Vec3d::new(f32::MAX, 0.0, 0.0)] {
            assert!(std::panic::catch_unwind(|| position_key(position)).is_err());
        }
    }

    #[test]
    fn animation_translation_inherits_parent_scale_and_orientation() {
        let parent = nalgebra_glm::rotation(-std::f32::consts::FRAC_PI_2, &nalgebra_glm::vec3(1.0, 0.0, 0.0))
            * nalgebra_glm::scaling(&nalgebra_glm::vec3(0.01, 0.01, 0.01));
        let delta = animation_translation_delta(&parent, [0.0, 100.0, 0.0], [0.0; 3]);

        assert!((delta - crate::Vec3d::new(0.0, 0.0, 1.0)).magnitude() < 0.0001);
    }
}
