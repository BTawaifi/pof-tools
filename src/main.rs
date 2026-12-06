//     This disables the console that pops up if you run the program on windows but also supresses output on stdout
// VVV wasn't sure how to handle it so i leave it on for debug but turn it off for release
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#![allow(clippy::useless_format)]
#![allow(clippy::explicit_auto_deref)]
#![allow(clippy::collapsible_if)]
#[macro_use]
extern crate log;
extern crate nalgebra_glm as glm;
extern crate simplelog;

use crate::{
    primitives::OCTAHEDRON_VERTS,
    ui::{
        DisplayMode, DockingTreeValue, DragAxis, EyeTreeValue, GizmoDrag, GizmoMode, GizmoTarget, GlowTreeValue, InsigniaTreeValue, PathTreeValue,
        SpecialPointTreeValue, SubmodelTreeValue, TextureTreeValue, ThrusterTreeValue, TurretTreeValue, UndoAction, WeaponTreeValue,
    },
    ui_properties_panel::transform_submodel,
};
use eframe::egui::PointerButton;
use egui::{Color32, RichText, TextEdit, ViewportId};
use glium::{glutin::surface::WindowSurface, texture::SrgbTexture2d, BlendingFunction, Display, IndexBuffer, LinearBlendingFactor, VertexBuffer};
use glm::{Mat4x4, TMat4};
use native_dialog::FileDialog;
use pof::{
    properties_get_field, AnimationClip, BspData, CollisionShape, Insignia, NameLink, NormalId, NormalVec3, Parser, PolyVertex, Polygon, Set,
    ShieldData, SkinPreview, Submodel, SubmodelId, SubmodelVec, TextureId, Vec3d, VertexId,
};
use simplelog::*;
use std::{
    collections::HashMap,
    f32::consts::PI,
    fs::File,
    io::{Cursor, Read},
    ops::{Deref, DerefMut},
    path::PathBuf,
    sync::mpsc::{Receiver, TryRecvError},
    time::{Duration, Instant},
};
use ui::{PofToolsGui, TreeValue};
use winit::window::Window;

mod primitives;
mod ui;
mod ui_import;
mod ui_properties_panel;

fn create_window_display(event_loop: &winit::event_loop::EventLoop<()>) -> (winit::window::Window, glium::Display<WindowSurface>) {
    let window_builder = winit::window::WindowBuilder::new()
        .with_resizable(true)
        .with_inner_size(winit::dpi::LogicalSize { width: 800.0f32, height: 600.0f32 })
        .with_title(format!("Pof Tools v{}", POF_TOOLS_VERSION))
        .with_window_icon(Some(winit::window::Icon::from_rgba(include_bytes!("icon.raw").to_vec(), 32, 32).unwrap()));

    glium::backend::glutin::SimpleWindowBuilder::new()
        .set_window_builder(window_builder)
        .build(event_loop)
}

const ADDITIVE_BLEND: glium::draw_parameters::Blend = glium::draw_parameters::Blend {
    color: BlendingFunction::Addition {
        source: LinearBlendingFactor::One,
        destination: LinearBlendingFactor::One,
    },
    alpha: BlendingFunction::Addition {
        source: LinearBlendingFactor::One,
        destination: LinearBlendingFactor::One,
    },
    constant_value: (0.0, 0.0, 1.0, 0.0),
};

struct GlLollipops {
    color: [f32; 4], // RGBA
    lolly_vertices: VertexBuffer<InstanceMatrix>,
    stick_vertices: VertexBuffer<Vertex>,
    stick_indices: glium::index::NoIndices,
}

struct GlArrowhead {
    color: [f32; 4],
    transform: Mat4x4,
}

struct GlLollipopsBuilder {
    color: [f32; 4], // RGBA
    lolly_vertices: Vec<InstanceMatrix>,
    stick_vertices: Vec<Vertex>,
}
impl GlLollipopsBuilder {
    fn new(color: [f32; 4]) -> Self {
        Self { color, lolly_vertices: vec![], stick_vertices: vec![] }
    }

    fn push(&mut self, vertex: Vec3d, normal: Vec3d, radius: f32) {
        let mut matrix = glm::translation(&glm::vec3(vertex.x, vertex.y, vertex.z));
        matrix = glm::scale(&matrix, &glm::vec3(radius, radius, radius));
        self.lolly_vertices.push(InstanceMatrix { world_matrix: matrix.into() });

        self.stick_vertices.push(Vertex { position: vertex.to_tuple(), uv: (0.0, 0.0) });
        self.stick_vertices
            .push(Vertex { position: (vertex + normal).to_tuple(), uv: (0.0, 0.0) });
    }

    fn finish(&self, display: &Display<WindowSurface>) -> GlLollipops {
        GlLollipops {
            color: self.color,
            lolly_vertices: glium::VertexBuffer::new(display, &self.lolly_vertices).unwrap(),
            stick_vertices: glium::VertexBuffer::new(display, &self.stick_vertices).unwrap(),
            stick_indices: glium::index::NoIndices(glium::index::PrimitiveType::LinesList),
        }
    }
}

fn build_lollipops(
    colors: &[[f32; 4]], display: &Display<WindowSurface>, iter: impl Iterator<Item = (Vec3d, Vec3d, f32, usize)>,
) -> Vec<GlLollipops> {
    let mut builders: Vec<_> = colors.iter().map(|c| GlLollipopsBuilder::new(*c)).collect();
    for (vertex, normal, radius, selection) in iter {
        builders[selection].push(vertex, normal, radius)
    }
    builders.into_iter().map(|builder| builder.finish(display)).collect()
}
struct GlBufferedShield {
    vertices: VertexBuffer<Vertex>,
    normals: VertexBuffer<Normal>,
    indices: IndexBuffer<u32>,
}
impl GlBufferedShield {
    fn new(display: &Display<WindowSurface>, shield_data: &ShieldData) -> GlBufferedShield {
        info!("Building buffer for the shield");
        let mut vertices = vec![];
        let mut normals = vec![];
        let mut indices = vec![];

        for poly in &shield_data.polygons {
            vertices.push(Vertex {
                position: shield_data.verts[poly.verts.0 .0 as usize].to_tuple(),
                uv: (0.0, 0.0),
            });
            normals.push(Normal { normal: poly.normal.to_tuple() });
            indices.push(indices.len() as u32);

            vertices.push(Vertex {
                position: shield_data.verts[poly.verts.1 .0 as usize].to_tuple(),
                uv: (0.0, 0.0),
            });
            normals.push(Normal { normal: poly.normal.to_tuple() });
            indices.push(indices.len() as u32);

            vertices.push(Vertex {
                position: shield_data.verts[poly.verts.2 .0 as usize].to_tuple(),
                uv: (0.0, 0.0),
            });
            normals.push(Normal { normal: poly.normal.to_tuple() });
            indices.push(indices.len() as u32);
        }

        GlBufferedShield {
            vertices: glium::VertexBuffer::new(display, &vertices).unwrap(),
            normals: glium::VertexBuffer::new(display, &normals).unwrap(),
            indices: glium::IndexBuffer::new(display, glium::index::PrimitiveType::TrianglesList, &indices).unwrap(),
        }
    }
}

struct GlBufferedInsignia {
    vertices: VertexBuffer<Vertex>,
    normals: VertexBuffer<Normal>,
    indices: IndexBuffer<u32>,
}
impl GlBufferedInsignia {
    fn new(display: &Display<WindowSurface>, insignia: &Insignia) -> GlBufferedInsignia {
        info!("Building buffer for a LOD {} insignia ", insignia.detail_level);
        let mut vertices = vec![];
        let mut normals = vec![];
        let mut indices = vec![];

        for (vert1, vert2, vert3) in &insignia.faces {
            let [v1, v2, v3] = [vert1, vert2, vert3].map(|i| nalgebra_glm::Vec3::from(insignia.vertices[i.vertex_id.0 as usize]));
            let normal: Vec3d = (v2 - v1).cross(&(v3 - v1)).normalize().into();

            vertices.push(Vertex {
                position: insignia.vertices[vert1.vertex_id.0 as usize].to_tuple(),
                uv: vert1.uv,
            });
            normals.push(Normal { normal: normal.to_tuple() });
            indices.push(indices.len() as u32);

            vertices.push(Vertex {
                position: insignia.vertices[vert2.vertex_id.0 as usize].to_tuple(),
                uv: vert2.uv,
            });
            normals.push(Normal { normal: normal.to_tuple() });
            indices.push(indices.len() as u32);

            vertices.push(Vertex {
                position: insignia.vertices[vert3.vertex_id.0 as usize].to_tuple(),
                uv: vert3.uv,
            });
            normals.push(Normal { normal: normal.to_tuple() });
            indices.push(indices.len() as u32);
        }

        GlBufferedInsignia {
            vertices: glium::VertexBuffer::new(display, &vertices).unwrap(),
            normals: glium::VertexBuffer::new(display, &normals).unwrap(),
            indices: glium::IndexBuffer::new(display, glium::index::PrimitiveType::TrianglesList, &indices).unwrap(),
        }
    }
}

#[derive(Default)]
struct GlMeshBuilder {
    vertices: Vec<Vertex>,
    normals: Vec<Normal>,
    source_vertex_ids: Vec<VertexId>,
    source_normal_ids: Vec<NormalId>,
    map: HashMap<(VertexId, NormalId, u32, u32), u32>,
}

impl GlMeshBuilder {
    fn get_index(&mut self, bsp_data: &BspData, vert: &PolyVertex) -> u32 {
        *self
            .map
            .entry((vert.vertex_id, vert.normal_id, vert.uv.0.to_bits(), vert.uv.1.to_bits()))
            .or_insert_with(|| {
                let n = self.vertices.len();
                self.vertices.push(Vertex {
                    position: bsp_data.verts[vert.vertex_id.0 as usize].to_tuple(),
                    uv: vert.uv,
                });
                self.normals.push(Normal { normal: bsp_data.norms[vert.normal_id.0 as usize].to_tuple() });
                self.source_vertex_ids.push(vert.vertex_id);
                self.source_normal_ids.push(vert.normal_id);
                n.try_into().unwrap()
            })
    }
}

#[derive(Default)]
struct GlMeshesBuilder {
    inner: GlMeshBuilder,
    indices: Vec<u32>,
    wireframe_indices: Vec<u32>,
}

impl GlMeshesBuilder {
    fn push(&mut self, bsp_data: &BspData, poly: &Polygon) {
        // need to triangulate possibly
        // we'll make tris like this 0,1,2 .. 0,2,3 .. 0,3,4... etc
        if let [v0, v1, v2, remainder @ ..] = &*poly.verts {
            // get indices for v0, v1, v2
            let index0 = self.inner.get_index(bsp_data, v0);
            let index1 = self.inner.get_index(bsp_data, v1);
            let mut index = self.inner.get_index(bsp_data, v2);

            if remainder.is_empty() {
                // special case for tris which are common
                // triangle is v0-v1-v2
                self.indices.extend_from_slice(&[index0, index1, index]);
                // don't create wireframe unless we have previously encountered a quad
                if !self.wireframe_indices.is_empty() {
                    // wireframe is [v0-v1, v1-v2, v2-v0]
                    self.wireframe_indices.extend_from_slice(&[index0, index1, index1, index, index, index0]);
                }
            } else {
                // if this is not a tri
                if self.wireframe_indices.is_empty() {
                    // lazy initialization of wireframe object
                    for vs in self.indices.chunks_exact(3) {
                        // everything prior is a tri, so wireframe is [v0-v1, v1-v2, v2-v0]
                        self.wireframe_indices.extend_from_slice(&[vs[0], vs[1], vs[1], vs[2], vs[2], vs[0]]);
                    }
                }
                // first tri is v0-v1-v2
                self.indices.extend_from_slice(&[index0, index1, index]);
                // start drawing the outline with [v0-v1, v1-v2]
                self.wireframe_indices.extend_from_slice(&[index0, index1, index1, index]);
                // for each pair of verts in the remainder make a tri of [v0, v(i-1), vi]
                for vi in remainder {
                    let index2 = self.inner.get_index(bsp_data, vi);
                    // tri is v0-v(i-1)-vi
                    self.indices.extend_from_slice(&[index0, index, index2]);
                    // wireframe gets an extra line v(i-1)-vi
                    self.wireframe_indices.extend_from_slice(&[index, index2]);
                    index = index2;
                }
                // finish the wireframe polygon with vn-v0
                self.wireframe_indices.extend_from_slice(&[index, index0]);
            }
        }
    }

    fn finish(self, display: &Display<WindowSurface>, smodel: &Submodel, texture_id: Option<TextureId>, out: &mut Vec<GlMeshBuffer>) {
        if !self.indices.is_empty() {
            info!("Built buffer for submodel {}", smodel.name);
            out.push(GlMeshBuffer {
                texture_id,
                vertices: glium::VertexBuffer::new(display, &self.inner.vertices).unwrap(),
                normals: glium::VertexBuffer::new(display, &self.inner.normals).unwrap(),
                heat: glium::VertexBuffer::new(display, &vec![Heat { heat: 0.0 }; self.inner.vertices.len()]).unwrap(),
                indices: glium::IndexBuffer::new(display, glium::index::PrimitiveType::TrianglesList, &self.indices).unwrap(),
                wireframe_indices: if self.wireframe_indices.is_empty() {
                    None
                } else {
                    Some(glium::IndexBuffer::new(display, glium::index::PrimitiveType::LinesList, &self.wireframe_indices).unwrap())
                },
                tint_val: 0.0,
                bind_vertices: self.inner.vertices,
                bind_normals: self.inner.normals,
                source_vertex_ids: self.inner.source_vertex_ids,
                source_normal_ids: self.inner.source_normal_ids,
            })
        }
    }
}

struct GlMeshBuffer {
    texture_id: Option<TextureId>,
    vertices: VertexBuffer<Vertex>,
    normals: VertexBuffer<Normal>,
    heat: VertexBuffer<Heat>,
    indices: IndexBuffer<u32>,
    wireframe_indices: Option<IndexBuffer<u32>>,
    tint_val: f32,
    bind_vertices: Vec<Vertex>,
    bind_normals: Vec<Normal>,
    source_vertex_ids: Vec<VertexId>,
    source_normal_ids: Vec<NormalId>,
}

struct GlMeshBuffers {
    buffers: Vec<GlMeshBuffer>,
}

impl GlMeshBuffers {
    fn new(display: &Display<WindowSurface>, smodel: &Submodel, num_textures: usize) -> Self {
        let mut textures = Vec::from_iter(std::iter::repeat_with(GlMeshesBuilder::default).take(num_textures));

        let bsp_data = &smodel.bsp_data;

        for (_, poly) in bsp_data.collision_tree.leaves() {
            textures[poly.texture.0 as usize].push(bsp_data, poly);
        }

        let mut buffers = vec![];
        for (i, builder) in textures.into_iter().enumerate() {
            builder.finish(display, smodel, Some(TextureId(i as u32)), &mut buffers)
        }
        Self { buffers }
    }

    fn clone(&self, display: &Display<WindowSurface>) -> Self {
        let mut new_bufs = GlMeshBuffers { buffers: vec![] };
        for buf in &self.buffers {
            let vertices = glium::VertexBuffer::empty(display, buf.vertices.len()).unwrap();
            buf.vertices.copy_to(vertices.as_slice()).unwrap();
            let normals = glium::VertexBuffer::empty(display, buf.normals.len()).unwrap();
            buf.normals.copy_to(normals.as_slice()).unwrap();
            let indices = glium::IndexBuffer::empty(display, glium::index::PrimitiveType::TrianglesList, buf.indices.len()).unwrap();
            buf.indices.copy_to(indices.as_slice()).unwrap();

            let mut wireframe_indices = None;
            if let Some(original_wireframe_indices) = buf.wireframe_indices.as_ref() {
                let new_buf =
                    glium::IndexBuffer::empty(display, glium::index::PrimitiveType::TrianglesList, original_wireframe_indices.len()).unwrap();
                buf.indices.copy_to(new_buf.as_slice()).unwrap();
                wireframe_indices = Some(new_buf);
            }

            new_bufs.buffers.push(GlMeshBuffer {
                texture_id: buf.texture_id,
                vertices,
                normals,
                heat: glium::VertexBuffer::new(display, &vec![Heat { heat: 0.0 }; buf.vertices.len()]).unwrap(),
                indices,
                wireframe_indices,
                tint_val: buf.tint_val,
                bind_vertices: buf.bind_vertices.clone(),
                bind_normals: buf.bind_normals.clone(),
                source_vertex_ids: buf.source_vertex_ids.clone(),
                source_normal_ids: buf.source_normal_ids.clone(),
            });
        }
        new_bufs
    }
}

#[derive(Copy, Clone)]
pub struct InstanceMatrix {
    world_matrix: [[f32; 4]; 4],
}

glium::implement_vertex!(InstanceMatrix, world_matrix);

#[derive(Copy, Clone, Debug)]
pub struct Vertex {
    position: (f32, f32, f32),
    uv: (f32, f32),
}

glium::implement_vertex!(Vertex, position, uv);

#[derive(Copy, Clone)]
pub struct Normal {
    normal: (f32, f32, f32),
}

glium::implement_vertex!(Normal, normal);

#[derive(Copy, Clone)]
struct Heat {
    heat: f32,
}

glium::implement_vertex!(Heat, heat);

// pof tools uses an indirection here, including extra data that is not necessarily part of the canonical pof model itself
// but is useful to associate along with it, particularly for the undo system
pub struct Model {
    pof_model: pof::Model,
    /// Annoying, but 'merge' textures is best handled as simply filling this map and deferring the actual task
    /// of merging textures until write
    texture_map: HashMap<TextureId, TextureId>,
    submodel_transform_matrix: SubmodelVec<TMat4<f32>>,
    submodel_duplicated: SubmodelVec<bool>,
    buffer_meshes: SubmodelVec<GlMeshBuffers>, // all the submodels, conditionally rendered based on the current tree selection
}
impl Deref for Model {
    type Target = pof::Model;

    fn deref(&self) -> &pof::Model {
        &self.pof_model
    }
}
impl DerefMut for Model {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.pof_model
    }
}
impl Model {
    pub fn clean_up(&mut self) {
        // apply changes form the texture map
        for smodel in self.pof_model.submodels.iter_mut() {
            for (_, poly) in smodel.bsp_data.collision_tree.leaves_mut() {
                poly.texture = self.texture_map[&poly.texture];
            }
        }

        for id in 0..self.pof_model.submodels.len() {
            let id = SubmodelId(id as u32);
            self.pof_model.apply_submodel_transform_mesh(id, &self.submodel_transform_matrix[id]);
        }

        self.pof_model.clean_up();
    }
}

/// * `None`: If the thread is inactive
/// * `Some(Reciever)`: Otherwise if something is being loaded or the window is open. Reciever results are:
///     * `Ok(Some(Model))`: If the thread has successfuly loaded and returned a model
///     * `Ok(None)`: The loading was canceled, probably because they closed the window before choosing anything
///     * `Err(panic message)`: the loading failed! Probably while parsing the model
type LoadingThread = Option<Receiver<Result<Option<Box<pof::Model>>, String>>>;

struct SkinPreviewState {
    evaluator: SkinPreview,
    animations: Vec<AnimationClip>,
    selected_animation: usize,
    time: f32,
    playing: bool,
    looping: bool,
    heatmap: bool,
    use_animation: bool,
    heat_bone: Option<SubmodelId>,
    open: bool,
    enabled: bool,
    last_tick: Instant,
}

impl SkinPreviewState {
    fn new(model: &pof::Model, animations: Vec<AnimationClip>) -> Self {
        let use_animation = !animations.is_empty();
        Self {
            evaluator: SkinPreview::new(model),
            animations,
            selected_animation: 0,
            time: 0.0,
            playing: false,
            looping: true,
            heatmap: false,
            use_animation,
            heat_bone: None,
            open: true,
            enabled: true,
            last_tick: Instant::now(),
        }
    }
}

#[derive(Default)]
struct RiggedImportState {
    open: bool,
    static_path: PathBuf,
    rigged_path: PathBuf,
    feature_path: PathBuf,
    output_path: PathBuf,
    error: Option<String>,
    summary: Option<String>,
    receiver: Option<Receiver<Result<pof::GltfSkinImportReport, String>>>,
}

impl PofToolsGui {
    fn save_model(model: &pof::Model) -> Result<Option<String>, String> {
        let mut out = Ok(None);
        // use a scoped thread here, its ok to block the main window for now i guess
        crossbeam::thread::scope(|s| {
            s.spawn(|_| {
                let path = FileDialog::new()
                    .set_filename(&model.path_to_file.file_name().unwrap_or_default().to_string_lossy())
                    .add_filter("All Supported Files", &["pof", "dae", "gltf", "glb"])
                    .add_filter("Parallax Object File", &["pof"])
                    .add_filter("Digital Asset Exchange file", &["dae"])
                    .add_filter("GL Transmission Format (Embedded)", &["gltf"])
                    .add_filter("GL Transmission Format (Binary)", &["glb"])
                    .show_save_single_file();
                if let Ok(Some(path)) = path {
                    let mut bytes = Vec::new();
                    let result = match path.extension().and_then(|ext| ext.to_str()).map(str::to_ascii_lowercase).as_deref() {
                        Some("glb") => model.write_gltf(&mut bytes, true).map_err(|error| error.to_string()),
                        Some("gltf") => model.write_gltf(&mut bytes, false).map_err(|error| error.to_string()),
                        Some("dae") => model.write_dae(&mut bytes).map_err(|error| format!("{error:?}")),
                        Some("pof") => model.write(&mut bytes).map_err(|error| error.to_string()),
                        extension => Err(format!("unexpected extension {extension:?}")),
                    };
                    out = result
                        .and_then(|_| pof::replace_file(&path, &bytes).map_err(|error| error.to_string()))
                        .map(|_| Some(path.file_name().and_then(|f| f.to_str()).unwrap_or("").to_string()));
                }
            });
        })
        .map_err(|_| "save thread panicked".to_string())?;
        out
    }

    /// Opens a dialog to load a model. Must be run off the main thread.
    fn load_model(filepath: Option<PathBuf>) -> Result<Option<Box<pof::Model>>, String> {
        let model = std::panic::catch_unwind(move || {
            let path = filepath.or_else(|| {
                FileDialog::new()
                    .add_filter("All supported files", &["pof", "dae", "gltf", "glb"])
                    .add_filter("COLLADA", &["dae"])
                    .add_filter("Parallax Object File", &["pof"])
                    .add_filter("GL Transmission Format", &["gltf", "glb"])
                    .show_open_single_file()
                    .unwrap()
            });

            path.map(|path| {
                let ext = path.extension().map(|ext| ext.to_ascii_lowercase());
                let filename = path.file_name().and_then(|f| f.to_str()).unwrap_or("").to_string();
                info!("Attempting to load {}", filename);
                Box::new(match ext.as_ref().and_then(|ext| ext.to_str()) {
                    Some("dae") => pof::parse_dae(path),
                    Some("gltf" | "glb") => pof::parse_gltf(path),
                    Some("pof") => {
                        let file = File::open(&path).expect("TODO invalid file or smth i dunno");
                        let mut parser = Parser::new(file).expect("TODO invalid version of file or smth i dunno");
                        parser.parse(path).expect("TODO invalid pof file or smth i dunno")
                    }
                    _ => todo!(),
                })
            })
        });
        model.map_err(|panic| *panic.downcast().unwrap())
    }

    /// same as `handle_model_loading_thread` but for the import model
    fn handle_import_model_loading_thread(&mut self) {
        if let Some(thread) = &self.import_window.import_model_loading_thread {
            let response = thread.try_recv();
            match response {
                Ok(Ok(Some(data))) => {
                    self.import_window.model = Some(data);
                    self.import_window.import_model_loading_thread = None;
                    self.import_window.import_selection.clear();
                }
                Err(TryRecvError::Disconnected) => self.import_window.import_model_loading_thread = None,
                Ok(Ok(None)) => self.import_window.import_model_loading_thread = None,
                Ok(Err(_)) => self.import_window.import_model_loading_thread = None,

                Err(TryRecvError::Empty) => {}
            }
        }
    }

    /// opens a thread which opens the dialog and starts parsing a model
    fn start_loading_model(&mut self, filepath: Option<PathBuf>) {
        let (sender, receiver) = std::sync::mpsc::channel();
        self.ui_state.load_error = None;
        self.model_loading_thread = Some(receiver);

        // the model loading thread
        std::thread::spawn(move || drop(sender.send(Self::load_model(filepath))));
    }

    /// handles talking to the model loading thread, ending it when concluded
    fn handle_model_loading_thread(&mut self, window: &Window, display: &Display<WindowSurface>) -> bool {
        if let Some(thread) = &self.model_loading_thread {
            let response = thread.try_recv();
            match response {
                Ok(Ok(Some(data))) => {
                    self.ui_state.load_error = None;
                    self.model = Box::new(Model {
                        pof_model: *data,
                        texture_map: HashMap::new(),
                        submodel_transform_matrix: Default::default(),
                        submodel_duplicated: Default::default(),
                        buffer_meshes: Default::default(),
                    });
                    self.finish_loading_model(window, display);

                    self.model_loading_thread = None;
                    return true;
                }
                Err(TryRecvError::Disconnected) => self.model_loading_thread = None,
                Ok(Ok(None)) => self.model_loading_thread = None,
                Ok(Err(error)) => {
                    self.ui_state.load_error = Some(error);
                    self.model_loading_thread = None;
                }

                Err(TryRecvError::Empty) => {}
            }
        }

        false
    }

    // after the above thread has returned, stuffs the new model in
    fn finish_loading_model(&mut self, window: &Window, display: &Display<WindowSurface>) {
        self.model.buffer_meshes.clear();
        self.buffer_shield = None;
        self.buffer_insignias.clear();

        for submodel in &self.model.pof_model.submodels {
            self.model
                .buffer_meshes
                .push(GlMeshBuffers::new(display, submodel, self.model.pof_model.textures.len()));
        }

        for insignia in &self.model.insignias {
            self.buffer_insignias.push(GlBufferedInsignia::new(display, insignia));
        }

        if let Some(shield) = &self.model.shield_data {
            self.buffer_shield = Some(GlBufferedShield::new(display, shield));
        }

        for _ in 0..self.model.submodels.len() {
            self.model.submodel_transform_matrix.push(glm::identity());
            self.model.submodel_duplicated.push(false);
        }
        self.model.recheck_warnings(pof::Set::All);
        self.model.recheck_errors(pof::Set::All);
        for i in 0..self.model.textures.len() {
            self.model.texture_map.insert(TextureId(i as u32), TextureId(i as u32));
        }
        self.import_window = Default::default();
        self.ui_state.tree_view_selection = Default::default();
        self.ui_state.refresh_properties_panel(&self.model);
        self.camera_heading = 2.7;
        self.camera_pitch = -0.4;
        self.camera_offset = Vec3d::ZERO;
        self.camera_scale = self.model.header.max_radius * 1.5;
        self.ui_state.last_selected_smodel = self.model.header.detail_levels.first().copied();
        self.ui_state.tree_view_selection = TreeValue::Header;
        self.skin_preview = (!self.model.skin.is_empty()).then(|| SkinPreviewState::new(&self.model.pof_model, vec![]));

        self.maybe_recalculate_3d_helpers(display);
        self.load_textures();

        let filename = self.model.path_to_file.file_name().unwrap_or_default().to_string_lossy();
        window.set_title(&format!("Pof Tools v{} - {}", POF_TOOLS_VERSION, filename));

        info!("Loaded {}", filename);
    }

    fn handle_rigged_import(&mut self, window: &Window, display: &Display<WindowSurface>) -> bool {
        let response = self.rigged_import.receiver.as_ref().map(Receiver::try_recv);
        match response {
            Some(Ok(Ok(report))) => {
                let pof::GltfSkinImportReport { model, animations, mesh_vertices, bones, collision_proxies, attachments, turrets } = report;
                self.model = Box::new(Model {
                    pof_model: model,
                    texture_map: HashMap::new(),
                    submodel_transform_matrix: Default::default(),
                    submodel_duplicated: Default::default(),
                    buffer_meshes: Default::default(),
                });
                self.finish_loading_model(window, display);
                self.skin_preview = Some(SkinPreviewState::new(&self.model.pof_model, animations));
                self.update_skin_preview_buffers();
                self.rigged_import.receiver = None;
                self.rigged_import.summary = Some(format!(
                    "Imported {mesh_vertices} vertices, {bones} bones, {collision_proxies} collision proxies, {attachments} attachments, and {turrets} turrets."
                ));
                self.rigged_import.error = None;
                true
            }
            Some(Ok(Err(error))) => {
                self.rigged_import.receiver = None;
                self.rigged_import.error = Some(error);
                false
            }
            Some(Err(TryRecvError::Disconnected)) => {
                self.rigged_import.receiver = None;
                self.rigged_import.error = Some("rigged import stopped unexpectedly".to_string());
                false
            }
            _ => false,
        }
    }

    fn update_skin_preview_buffers(&mut self) {
        let Some(state) = &self.skin_preview else { return };
        let selected_bone = match self.ui_state.tree_view_selection {
            TreeValue::Submodels(SubmodelTreeValue::Submodel(id)) => Some(id),
            _ => None,
        };
        for section in self.model.skin.clone() {
            let positions = state.enabled.then(|| state.evaluator.deform_positions(&self.model.pof_model, &section));
            let heat = selected_bone.map(|bone| SkinPreview::heatmap(&section, bone));
            let normals_source = self.model.submodels[section.mesh_submodel].bsp_data.norms.clone();
            for buffer in &mut self.model.buffer_meshes[section.mesh_submodel].buffers {
                let mut vertices = buffer.bind_vertices.clone();
                let mut normals = buffer.bind_normals.clone();
                let mut heat_values = vec![Heat { heat: 0.0 }; vertices.len()];
                for index in 0..vertices.len() {
                    let vertex = buffer.source_vertex_ids[index];
                    if let Some(positions) = &positions {
                        vertices[index].position = positions[vertex.0 as usize].to_tuple();
                    }
                    let normal = normals_source[buffer.source_normal_ids[index].0 as usize];
                    if state.enabled {
                        normals[index].normal = state.evaluator.deform_normal(&section, vertex, normal).to_tuple();
                    }
                    if state.enabled && state.heatmap {
                        heat_values[index].heat = heat.as_ref().map_or(0.0, |values| values[vertex.0 as usize]);
                    }
                }
                buffer.vertices.write(&vertices);
                buffer.normals.write(&normals);
                buffer.heat.write(&heat_values);
            }
        }
    }

    pub(crate) fn rebuild_skin_preview(&mut self) {
        if let Some(state) = &mut self.skin_preview {
            state.evaluator = SkinPreview::new(&self.model.pof_model);
            let clip = (state.enabled && state.use_animation).then(|| state.animations.get(state.selected_animation)).flatten().cloned();
            state.evaluator.evaluate(&self.model.pof_model, clip.as_ref(), state.time, state.looping);
        }
        self.update_skin_preview_buffers();
        self.ui_state.viewport_3d_dirty = true;
    }

    pub(crate) fn add_collision_proxy(&mut self, display: &Display<WindowSurface>, parent: SubmodelId, shape: CollisionShape) -> SubmodelId {
        let texture = self.model.textures.iter().position(|name| name.eq_ignore_ascii_case("invisible")).unwrap_or_else(|| {
            self.model.textures.push("invisible".to_string());
            self.model.textures.len() - 1
        });
        let texture = TextureId(texture as u32);
        self.model.texture_map.insert(texture, texture);
        let id = SubmodelId(self.model.submodels.len() as u32);
        let mut number = 1;
        let name = loop {
            let candidate = format!("collision_{number:03}");
            if self.model.submodels.iter().all(|submodel| submodel.name != candidate) { break candidate; }
            number += 1;
        };
        let size = (self.model.header.max_radius * 0.15).max(0.1);
        let mut submodel = Submodel {
            id,
            parent: Some(parent),
            name,
            bsp_data: pof::collision_primitive(shape, Vec3d::new(size, size, size), texture),
            ..Default::default()
        };
        pof::properties_set_flag(&mut submodel.properties, "$collide_invisible");
        submodel.bbox = submodel.recalc_bbox();
        submodel.radius = submodel.recalc_radius();
        let buffers = GlMeshBuffers::new(display, &submodel, self.model.textures.len());
        self.model.submodels[parent].children.push(id);
        self.model.submodels.push(submodel);
        self.model.buffer_meshes.push(buffers);
        self.model.submodel_transform_matrix.push(glm::identity());
        self.model.submodel_duplicated.push(false);
        self.model.header.num_submodels = self.model.submodels.len() as u32;
        let root = self.model.header.detail_levels[0];
        self.model.expand_bounds_for_submodel(root, id);
        self.show_collision_proxies = true;
        self.rebuild_skin_preview();
        id
    }

    pub(crate) fn replace_collision_proxy(
        &mut self, display: &Display<WindowSurface>, id: SubmodelId, shape: CollisionShape, dimensions: Vec3d,
    ) {
        let texture = self.model.submodels[id]
            .bsp_data
            .collision_tree
            .leaves()
            .next()
            .map_or(TextureId(0), |(_, polygon)| polygon.texture);
        let num_textures = self.model.textures.len();
        let submodel = &mut self.model.submodels[id];
        submodel.bsp_data = pof::collision_primitive(shape, dimensions, texture);
        submodel.bbox = submodel.recalc_bbox();
        submodel.radius = submodel.recalc_radius();
        self.model.buffer_meshes[id] = GlMeshBuffers::new(display, submodel, num_textures);
        let root = self.model.header.detail_levels[0];
        self.model.expand_bounds_for_submodel(root, id);
        self.ui_state.viewport_3d_dirty = true;
        self.model.recheck_warnings(Set::All);
        self.model.recheck_errors(Set::All);
    }

    fn show_skin_preview_window(&mut self, ctx: &egui::Context) {
        let Some(mut state) = self.skin_preview.take() else { return };
        let now = Instant::now();
        let elapsed = now.duration_since(state.last_tick).as_secs_f32();
        state.last_tick = now;
        if state.enabled && state.playing {
            let duration = state.animations.get(state.selected_animation).map_or(0.0, |clip| clip.duration);
            state.time = pof::clip_time(state.time + elapsed, duration, state.looping);
            if !state.looping && state.time >= duration { state.playing = false; }
            ctx.request_repaint();
        }

        let selected_bone = match self.ui_state.tree_view_selection {
            TreeValue::Submodels(SubmodelTreeValue::Submodel(id)) => Some(id),
            _ => None,
        };
        let mut changed = state.playing || state.heat_bone != selected_bone;
        state.heat_bone = selected_bone;
        let mut open = state.open;
        egui::Window::new("Skin Preview").open(&mut open).default_width(330.0).show(ctx, |ui| {
            ui.add_enabled_ui(state.enabled, |ui| if let Some(bone) = selected_bone {
                ui.label(format!("Pose: {}", self.model.submodels[bone].name));
                let mut rotation = state.evaluator.rotation_degrees(bone);
                for (value, axis) in rotation.iter_mut().zip(["X", "Y", "Z"]) {
                    changed |= ui.add(egui::Slider::new(value, -180.0..=180.0).suffix("°").text(axis)).changed();
                }
                if changed { state.evaluator.set_rotation_degrees(bone, rotation); }
            } else {
                ui.label("Select a bone or submodel in the tree to pose it.");
            });
            ui.horizontal(|ui| {
                if ui.button("Reset bind pose").clicked() { state.evaluator.reset_bind_pose(); state.time = 0.0; state.playing = false; state.use_animation = false; changed = true; }
                changed |= ui.checkbox(&mut state.heatmap, "Show bone weights").changed();
            });
            ui.separator();
            if state.animations.is_empty() {
                ui.label("No clips in this session. Import the original rigged GLB to load them.");
            } else {
                state.selected_animation = state.selected_animation.min(state.animations.len() - 1);
                egui::ComboBox::from_label("Animation").selected_text(&state.animations[state.selected_animation].name).show_ui(ui, |ui| {
                    for (index, animation) in state.animations.iter().enumerate() {
                        changed |= ui.selectable_value(&mut state.selected_animation, index, &animation.name).changed();
                    }
                });
                let duration = state.animations[state.selected_animation].duration;
                if changed && state.time > duration { state.time = 0.0; }
                ui.horizontal(|ui| {
                    if ui.button(if state.playing { "Pause" } else { "Play" }).clicked() {
                        // Starting again from a completed non-looping clip should replay it, not stop on the next frame.
                        if !state.playing && state.time >= duration { state.time = 0.0; }
                        state.playing = !state.playing;
                        state.use_animation = true;
                        changed = true;
                    }
                    changed |= ui.checkbox(&mut state.use_animation, "Apply clip").changed();
                    changed |= ui.checkbox(&mut state.looping, "Loop").changed();
                });
                changed |= ui.add(egui::Slider::new(&mut state.time, 0.0..=duration.max(0.001)).text("Time").suffix(" s")).changed();
            }
        });
        state.open = open;
        let clip = (state.enabled && state.use_animation).then(|| state.animations.get(state.selected_animation)).flatten();
        if changed { state.evaluator.evaluate(&self.model.pof_model, clip, state.time, state.looping); }
        self.skin_preview = Some(state);
        if changed { self.update_skin_preview_buffers(); self.ui_state.viewport_3d_dirty = true; }
    }

    fn handle_texture_loading_thread(&mut self, display: &Display<WindowSurface>) {
        if let Some(thread) = &self.texture_loading_thread {
            let response = thread.try_recv();
            match response {
                Ok(Some(data)) => {
                    let texture = SrgbTexture2d::new(display, data.0).unwrap();
                    self.buffer_textures.insert(data.1, texture);
                }
                Err(TryRecvError::Disconnected) | Ok(None) => self.texture_loading_thread = None,
                Err(TryRecvError::Empty) => {}
            }
        }
    }

    fn load_textures(&mut self) {
        self.buffer_textures.clear();
        let (sender, receiver) = std::sync::mpsc::channel();
        self.texture_loading_thread = Some(receiver);
        let textures = self.model.textures.clone();
        let path = self.model.path_to_file.clone();

        // the texture loading thread
        std::thread::spawn(move || {
            for (i, tex_name) in textures.iter().enumerate() {
                if let Some((mut file, format)) = ["png", "dds"].iter().find_map(|ext| {
                    if let Ok(file) = std::fs::File::open(path.with_file_name(format!("{}.{}", tex_name, ext))) {
                        Some((file, image::ImageFormat::from_extension(ext).unwrap()))
                    } else {
                        Some((
                            std::fs::File::open(path.with_file_name(format!("../maps/{}.{}", tex_name, ext))).ok()?,
                            image::ImageFormat::from_extension(ext).unwrap(),
                        ))
                    }
                }) {
                    let mut buf = vec![];
                    if let Err(e) = file.read_to_end(&mut buf) {
                        error!("Failed to load texture {}.{}: {:?}", tex_name, format.extensions_str()[0], e);
                        continue;
                    }
                    let image = match image::load(Cursor::new(buf), format) {
                        Ok(image) => image.to_rgba8(),
                        Err(e) => {
                            error!("Failed to load texture {}.{}: {:?}", tex_name, format.extensions_str()[0], e);
                            continue;
                        }
                    };

                    let image_dimensions = image.dimensions();
                    let image = glium::texture::RawImage2d::from_raw_rgba(image.into_raw(), image_dimensions);

                    info!("Loaded texture {}.{}", tex_name, format.extensions_str()[0]);

                    let _ = sender.send(Some((image, TextureId(i as u32))));
                }
            }

            let _ = sender.send(None);
        });
    }
}

/// same as `start_loading_model` but for the import model
/// borrow checker stuff makes this easier to do as a free function
pub fn start_loading_import_model(thread: &mut LoadingThread) {
    let (sender, receiver) = std::sync::mpsc::channel();
    *thread = Some(receiver);

    // the model loading thread
    std::thread::spawn(move || drop(sender.send(PofToolsGui::load_model(None))));
}

impl PofToolsGui {
    fn show_rigged_import_window(&mut self, ctx: &egui::Context) {
        let mut state = std::mem::take(&mut self.rigged_import);
        let mut open = state.open;
        egui::Window::new("Import Rigged Model").open(&mut open).resizable(true).show(ctx, |ui| {
            let path_field = |ui: &mut egui::Ui, label: &str, path: &mut PathBuf, save: bool, optional: bool| {
                ui.label(if optional { format!("{label} (optional)") } else { label.to_string() });
                ui.horizontal(|ui| {
                    let mut text = path.to_string_lossy().into_owned();
                    if ui.add(egui::TextEdit::singleline(&mut text).desired_width(390.0)).changed() { *path = PathBuf::from(text); }
                    if ui.button("Browse…").clicked() {
                        let dialog = FileDialog::new();
                        let chosen = if save {
                            dialog.add_filter("Parallax Object File", &["pof"]).show_save_single_file()
                        } else if optional {
                            dialog.add_filter("POF skin features", &["features", "txt"]).show_open_single_file()
                        } else {
                            dialog.add_filter("glTF", &["gltf", "glb"]).show_open_single_file()
                        };
                        if let Ok(Some(chosen)) = chosen { *path = chosen; }
                    }
                    if optional && !path.as_os_str().is_empty() && ui.button("Clear").clicked() { path.clear(); }
                });
            };
            path_field(ui, "Static mesh GLB", &mut state.static_path, false, false);
            path_field(ui, "Rigged GLB", &mut state.rigged_path, false, false);
            path_field(ui, "Feature file", &mut state.feature_path, false, true);
            path_field(ui, "Output POF", &mut state.output_path, true, false);

            if let Some(error) = &state.error { ui.colored_label(egui::Color32::RED, error); }
            if let Some(summary) = &state.summary { ui.colored_label(egui::Color32::LIGHT_GREEN, summary); }
            ui.separator();
            let busy = state.receiver.is_some();
            if busy { ui.spinner(); }
            if ui.add_enabled(!busy, egui::Button::new("Import and open")).clicked() {
                state.error = validate_rigged_import(&state).err();
                state.summary = None;
                if state.error.is_none() {
                    let static_path = state.static_path.clone();
                    let rigged_path = state.rigged_path.clone();
                    let feature_path = (!state.feature_path.as_os_str().is_empty()).then(|| state.feature_path.clone());
                    let output_path = state.output_path.clone();
                    let (sender, receiver) = std::sync::mpsc::channel();
                    state.receiver = Some(receiver);
                    if let Err(error) = std::thread::Builder::new().name(RIGGED_IMPORT_THREAD.to_string()).spawn(move || {
                        let result = pof::import_gltf_skin(&static_path, &rigged_path, &output_path, feature_path.as_deref()).map_err(|error| error.to_string());
                        let _ = sender.send(result);
                    }) {
                        state.receiver = None;
                        state.error = Some(format!("could not start import: {error}"));
                    }
                }
            }
        });
        state.open = open;
        self.rigged_import = state;
    }
}

fn validate_rigged_import(state: &RiggedImportState) -> Result<(), String> {
    for (label, path) in [("Static mesh GLB", &state.static_path), ("Rigged GLB", &state.rigged_path)] {
        if !path.is_file() { return Err(format!("{label} does not exist: {}", path.display())); }
        if !matches!(path.extension().and_then(|ext| ext.to_str()).map(str::to_ascii_lowercase).as_deref(), Some("glb" | "gltf")) {
            return Err(format!("{label} must be a .glb or .gltf file"));
        }
    }
    if !state.feature_path.as_os_str().is_empty() && !state.feature_path.is_file() {
        return Err(format!("Feature file does not exist: {}", state.feature_path.display()));
    }
    if state.output_path.as_os_str().is_empty() || state.output_path.extension().and_then(|ext| ext.to_str()).is_none_or(|ext| !ext.eq_ignore_ascii_case("pof")) {
        return Err("Output must be a .pof file".to_string());
    }
    Ok(())
}

const RIGGED_IMPORT_THREAD: &str = "pof-rigged-import";
const POF_TOOLS_VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() {
    // set up a panic handler to grab the backtrace
    let default_hook = std::panic::take_hook();
    let (panic_data_send, panic_data_recv) = std::sync::mpsc::sync_channel(1);
    std::panic::set_hook(Box::new(move |panic_info| {
        // The glTF importer catches asset-validation panics and turns them into
        // recoverable errors for the diagnostics bar.
        if std::thread::current().name() == Some(RIGGED_IMPORT_THREAD) {
            return;
        }
        default_hook(panic_info);
        let backtrace = backtrace::Backtrace::new();
        let msg = panic_info.payload().downcast_ref::<String>().map_or("unknown panic", |x| x);
        let msg = format!("{},  {}", msg, panic_info.location().unwrap());
        error!("{}", msg);
        let mut frames = vec![];
        for frame in backtrace.frames() {
            // filter out anything which doesn't have pof-tools in the path
            // maybe not great? but filters out a huge amount of unrelated shit
            let should_print = frame.symbols().iter().any(|symbol| match symbol.filename().and_then(|s| s.to_str()) {
                Some(file) => file.contains("pof-tools"),
                None => symbol.name().and_then(|name| name.as_str()).is_some_and(|name| name.contains("pof")),
            });
            if should_print {
                frames.push(frame.clone())
            }
        }
        let _ = panic_data_send.send((msg, if frames.is_empty() { backtrace } else { frames.into() }));
    }));

    // set up the logger
    let mut logger_config = ConfigBuilder::new();
    logger_config.set_time_level(LevelFilter::Off);
    logger_config.set_max_level(LevelFilter::Off);
    if let Ok(file) = File::create("pof-tools.log") {
        let _ = WriteLogger::init(LevelFilter::Info, logger_config.build(), file);
    }
    info!("Pof Tools {} - {}", POF_TOOLS_VERSION, chrono::Local::now());

    let event_loop = eframe::EventLoopBuilder::with_user_event().build().unwrap();
    let (window, display) = create_window_display(&event_loop);

    let mut args = std::env::args();
    args.next();
    let path = args.next().map(|arg| PathBuf::from(arg.as_str()));

    let mut egui = egui_glium::EguiGlium::new(ViewportId::ROOT, &display, &window, &event_loop);
    let mut pt_gui = PofToolsGui::new(&display, egui.egui_ctx());

    pt_gui.start_loading_model(path);

    let model = &pt_gui.model;

    pt_gui.camera_heading = 2.7;
    pt_gui.camera_pitch = -0.4;
    pt_gui.camera_offset = Vec3d::ZERO;
    pt_gui.camera_scale = model.header.max_radius * 2.0;

    let mut undo_history = undo::History::new();

    let mut errored = None;
    info!("Beginning event loop...");

    let result = event_loop.run(move |event, target| {
        let mut catch_redraw = || {
            let redraw = || {
                // handle whether the thread which handles loading has responded (if it exists)
                if pt_gui.handle_model_loading_thread(&window, &display) {
                    undo_history.clear();
                    pt_gui.gizmo_drag = None;
                }
                if pt_gui.handle_rigged_import(&window, &display) {
                    undo_history.clear();
                    pt_gui.gizmo_drag = None;
                }

                pt_gui.handle_texture_loading_thread(&display);

                pt_gui.handle_import_model_loading_thread();

                egui.run(&window, |ctx| pt_gui.show_ui(ctx, &window, &display, &mut undo_history));

                let next_frame_time = std::time::Instant::now().checked_add(Duration::from_millis(1000 / 60)).unwrap();
                target.set_control_flow(winit::event_loop::ControlFlow::WaitUntil(next_frame_time));

                {
                    use glium::Surface as _;
                    let mut target = display.draw();

                    target.clear_color_and_depth((0.0, 0.0, 0.0, 1.0), 1.0);

                    // undo/redo
                    if egui.egui_ctx().input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::Z)) {
                        // an in-progress gizmo drag was never pushed to history; revert its
                        // live-applied delta first so the undo doesn't land on top of it
                        if let Some(drag) = pt_gui.gizmo_drag.take() {
                            pt_gui.revert_gizmo_drag(&drag);
                        }
                        undo_history.undo(&mut *pt_gui.model);

                        pt_gui.model.recalc_semantic_name_links();
                        pt_gui.model.recheck_warnings(Set::All);
                        pt_gui.model.recheck_errors(Set::All);
                        pt_gui.sanitize_ui_state();
                        pt_gui.ui_state.refresh_properties_panel(&pt_gui.model);
                        if pt_gui
                            .ui_state
                            .last_selected_smodel
                            .is_some_and(|id| id.0 as usize >= pt_gui.model.submodels.len())
                        {
                            pt_gui.ui_state.last_selected_smodel = pt_gui.model.header.detail_levels.first().copied();
                        }
                    }

                    let model = &pt_gui.model;

                    // set up the camera matrix
                    let perspective_matrix = {
                        let (width, height) = target.get_dimensions();
                        let aspect_ratio = height as f32 / width as f32;

                        if pt_gui.camera_orthographic {
                            let zfar = (model.header.max_radius) * 2.0;
                            let znear = (model.header.max_radius) * -2.0;
                            let f = 1.5 / pt_gui.camera_scale;
                            Mat4x4::from([
                                [f * aspect_ratio, 0.0, 0.0, 0.0],
                                [0.0, f, 0.0, 0.0],
                                [0.0, 0.0, (2.0) / (zfar - znear), 0.0],
                                [0.0, 0.0, -(zfar + znear) / (zfar - znear), 1.0],
                            ])
                        } else {
                            let fov: f32 = std::f32::consts::PI / 3.0;
                            let zfar = (model.header.max_radius + pt_gui.camera_scale) * 2.0;
                            let znear = (model.header.max_radius + pt_gui.camera_scale) / 1000.;

                            let f = 1.0 / (fov / 2.0).tan();

                            Mat4x4::from([
                                [f * aspect_ratio, 0.0, 0.0, 0.0],
                                [0.0, f, 0.0, 0.0],
                                [0.0, 0.0, (zfar + znear) / (zfar - znear), 1.0],
                                [0.0, 0.0, -(2.0 * zfar * znear) / (zfar - znear), 0.0],
                            ])
                        }
                    };

                    let mut view_mat = glm::rotation(pt_gui.camera_pitch, &glm::vec3(1., 0., 0.)); // pitch
                    view_mat *= glm::rotation(pt_gui.camera_heading, &glm::vec3(0., 1., 0.)); // heading

                    let rot_only_view_mat = view_mat;

                    // handle user interactions like rotating the camera
                    let rect = egui.egui_ctx().available_rect(); // the rectangle not covered by egui UI, i.e. the 3d viewport
                    let mut mouse_in_3d_viewport = false;
                    egui.egui_ctx().input(|input| {
                        let mouse_pos = input.pointer.hover_pos();
                        mouse_in_3d_viewport = mouse_pos.is_some_and(|hover_pos| rect.contains(hover_pos));
                        if rect.is_positive() {
                            let last_click_pos = input.pointer.press_origin();
                            let clicked_in_3d_viewport = last_click_pos.is_some_and(|hover_pos| rect.contains(hover_pos));
                            if clicked_in_3d_viewport {
                                if !input.modifiers.shift && input.pointer.button_down(egui::PointerButton::Secondary) {
                                    pt_gui.camera_heading += input.pointer.delta().x * -0.01;
                                    pt_gui.camera_pitch += input.pointer.delta().y * -0.01;
                                } else if input.pointer.button_down(egui::PointerButton::Middle)
                                    || input.modifiers.shift && input.pointer.button_down(egui::PointerButton::Secondary)
                                {
                                    let x = input.pointer.delta().x * -0.003 * pt_gui.camera_scale; // for some reason x gets inverted
                                    let y = input.pointer.delta().y * 0.003 * pt_gui.camera_scale;

                                    pt_gui.camera_offset += view_mat.transpose().transform_vector(&glm::vec3(x, y, 0.)).into();
                                }
                            }
                            if mouse_in_3d_viewport && !pt_gui.import_window.open {
                                pt_gui.camera_scale *= 1.0 + (input.raw_scroll_delta.y * -0.001)
                            }
                        }
                    });
                    let model = &pt_gui.model;

                    if !pt_gui.camera_orthographic {
                        view_mat.append_translation_mut(&glm::vec3(0.0, 0.0, pt_gui.camera_scale));
                    }

                    view_mat.prepend_translation_mut(&glm::vec3(-pt_gui.camera_offset.x, -pt_gui.camera_offset.y, -pt_gui.camera_offset.z));
                    view_mat.prepend_translation_mut(&glm::vec3(-model.visual_center.x, -model.visual_center.y, -model.visual_center.z));

                    // egui positions are in logical points but the framebuffer is in physical pixels,
                    // so scale by pixels_per_point or hit-testing lands offset on scaled displays
                    let pixels_per_point = egui.egui_ctx().pixels_per_point();
                    let mouse_pos = egui.egui_ctx().input(|i| {
                        i.pointer.hover_pos().map(|pos| {
                            (
                                (pos.x * pixels_per_point / target.get_dimensions().0 as f32) * 2.0 - 1.0,
                                (pos.y * pixels_per_point / target.get_dimensions().1 as f32) * 2.0 - 1.0,
                            )
                        })
                    });
                    let mouse_vec = {
                        mouse_pos.map(|pos| {
                            let matrix = (perspective_matrix * view_mat).try_inverse().unwrap();
                            let pos1 = &matrix * Vec3d::new(pos.0, -pos.1, 0.0);
                            let pos2 = &matrix * Vec3d::new(pos.0, -pos.1, 1.0);
                            (pos1, pos2)
                        })
                    };

                    if mouse_in_3d_viewport {
                        pt_gui.hover_lollipop = pt_gui.get_hover_lollipop(mouse_vec);
                    } else {
                        pt_gui.hover_lollipop = None;
                    }

                    // start the drag/selection if the user clicked on a lollipop
                    if let Some((vec1, vec2)) = mouse_vec {
                        egui.egui_ctx().input(|input| {
                            if input.pointer.button_clicked(PointerButton::Primary) {
                                if let Some(lollipop) = pt_gui.hover_lollipop {
                                    pt_gui.drag_lollipop = Some(lollipop);
                                    let vec = (vec1 - vec2).normalize();
                                    pt_gui.drag_axis = {
                                        let modifiers = input.modifiers;
                                        match (modifiers.shift, modifiers.ctrl, modifiers.alt) {
                                            (true, _, _) => DragAxis::YZ,
                                            (_, true, _) => DragAxis::XZ,
                                            (_, _, true) => DragAxis::XY,
                                            _ => match (vec.x, vec.y, vec.z) {
                                                _ if vec.x.abs() > vec.y.abs() && vec.x.abs() > vec.z.abs() => DragAxis::YZ,
                                                _ if vec.y.abs() > vec.x.abs() && vec.y.abs() > vec.z.abs() => DragAxis::XZ,
                                                _ if vec.z.abs() > vec.x.abs() && vec.z.abs() > vec.y.abs() => DragAxis::XY,
                                                _ => DragAxis::YZ,
                                            },
                                        }
                                    };
                                    pt_gui.drag_start = *lollipop.get_position_ref(&mut pt_gui.model).unwrap();
                                    if let TreeValue::Turrets(TurretTreeValue::TurretPoint(i, _)) = lollipop {
                                        pt_gui.drag_start += pt_gui.model.get_total_submodel_offset(pt_gui.model.turrets[i].gun_model);
                                    }

                                    pt_gui.select_new_tree_val(lollipop);
                                    pt_gui.ui_state.properties_panel_dirty = true;
                                }
                            }
                        });
                    }

                    // continue the drag if the user is still dragging the lollipop
                    if let Some(drag_lollipop) = pt_gui.drag_lollipop {
                        let press_origin = egui.egui_ctx().input(|input| input.pointer.press_origin());
                        let hover_pos = egui.egui_ctx().input(|input| input.pointer.hover_pos());
                        let availble_rect = egui.egui_ctx().available_rect();

                        // only drag if they've sufficiently moved the mouse
                        if !pt_gui.actually_dragging
                            && press_origin.is_some_and(|origin| hover_pos.is_some_and(|current_pos| current_pos.distance(origin) > 4.))
                        {
                            pt_gui.actually_dragging = true;
                        }

                        let primary_down = egui.egui_ctx().input(|input| input.pointer.primary_down());
                        if pt_gui.actually_dragging {
                            // take into account turret offset
                            let mut maybe_turret_offset = Vec3d::ZERO;
                            if let Some(TreeValue::Turrets(TurretTreeValue::TurretPoint(i, _))) = pt_gui.drag_lollipop {
                                maybe_turret_offset = pt_gui.model.get_total_submodel_offset(pt_gui.model.turrets[i].gun_model);
                            }

                            let modifiers = egui.egui_ctx().input(|input| input.modifiers);
                            if let Some(vec) = drag_lollipop.get_position_ref(&mut pt_gui.model) {
                                // if the user pressed a hotkey, reset drag_start and use a new axis
                                pt_gui.drag_axis = match (modifiers.shift, modifiers.ctrl, modifiers.alt) {
                                    (true, _, _) if pt_gui.drag_axis != DragAxis::YZ => {
                                        pt_gui.drag_start = *vec + maybe_turret_offset;
                                        DragAxis::YZ
                                    }
                                    (_, true, _) if pt_gui.drag_axis != DragAxis::XZ => {
                                        pt_gui.drag_start = *vec + maybe_turret_offset;
                                        DragAxis::XZ
                                    }
                                    (_, _, true) if pt_gui.drag_axis != DragAxis::XY => {
                                        pt_gui.drag_start = *vec + maybe_turret_offset;
                                        DragAxis::XY
                                    }
                                    _ => pt_gui.drag_axis,
                                };

                                let mouse_vec = mouse_vec.unwrap();
                                let t = match pt_gui.drag_axis {
                                    DragAxis::YZ => ((*vec + maybe_turret_offset).x - mouse_vec.0.x) / (mouse_vec.1.x - mouse_vec.0.x),
                                    DragAxis::XZ => ((*vec + maybe_turret_offset).y - mouse_vec.0.y) / (mouse_vec.1.y - mouse_vec.0.y),
                                    DragAxis::XY => ((*vec + maybe_turret_offset).z - mouse_vec.0.z) / (mouse_vec.1.z - mouse_vec.0.z),
                                };

                                let in_3d_viewport = hover_pos.is_some_and(|hover_pos| availble_rect.contains(hover_pos));
                                if mouse_pos.is_none() || !(-1.0..=1.0).contains(&t) || !primary_down || !in_3d_viewport {
                                    // awkward but this will immediately apply the action, even though its already been done (we just need to push it to the stack)
                                    // so filter out its first invocation
                                    let mut delta_vec =
                                        (pt_gui.drag_start - maybe_turret_offset) - *drag_lollipop.get_position_ref(&mut pt_gui.model).unwrap();
                                    let mut first_time = true;
                                    let func = Box::new(move |model: &mut Model| {
                                        info!("Modifying: {} position", drag_lollipop);
                                        if first_time {
                                            first_time = false;
                                        } else {
                                            *drag_lollipop.get_position_ref(model).unwrap() += delta_vec;
                                            delta_vec = -delta_vec;
                                        }
                                    });
                                    let _ = undo_history.apply(&mut pt_gui.model, UndoAction { function: func });
                                    pt_gui.drag_lollipop = None;
                                    pt_gui.actually_dragging = false;
                                } else {
                                    let new_pos = mouse_vec.0 + (mouse_vec.1 - mouse_vec.0) * t;
                                    let delta_vec = new_pos - maybe_turret_offset - *vec;
                                    *drag_lollipop.get_position_ref(&mut pt_gui.model).unwrap() += delta_vec;

                                    pt_gui.ui_state.refresh_properties_panel(&pt_gui.model);
                                    pt_gui.ui_state.viewport_3d_dirty = true;
                                }
                            }
                        }

                        // for when the user releases
                        if !primary_down {
                            pt_gui.drag_lollipop = None;
                            pt_gui.actually_dragging = false;
                        }
                    }

                    //
                    // TRANSFORM GIZMO ============================================================================================
                    //

                    // G/R/S mode hotkeys, gated on the viewport being hovered, egui not capturing the keyboard,
                    // no modifiers held (so e.g. ctrl+S doesn't toggle scale), and no drag being in progress
                    if mouse_in_3d_viewport && !egui.egui_ctx().wants_keyboard_input() && pt_gui.gizmo_drag.is_none() {
                        if let Some(gizmo_target) = pt_gui.gizmo_target() {
                            egui.egui_ctx().input(|input| {
                                for (key, mode) in [
                                    (egui::Key::G, GizmoMode::Translate),
                                    (egui::Key::R, GizmoMode::Rotate),
                                    (egui::Key::S, GizmoMode::Scale),
                                ] {
                                    // rotate/scale only apply to submodels
                                    let applicable = mode == GizmoMode::Translate || matches!(gizmo_target, GizmoTarget::Submodel(_));
                                    if applicable && input.modifiers.is_none() && input.key_pressed(key) {
                                        pt_gui.gizmo_mode = if pt_gui.gizmo_mode == Some(mode) { None } else { Some(mode) };
                                    }
                                }
                            });
                        }
                    }

                    // ponytail: screen-constant-ish handle size; ignores camera panning, fine in practice
                    let gizmo_len = pt_gui.camera_scale * 0.15;

                    // hit-test the gizmo handles, and maybe start a drag (never while a lollipop drag is live)
                    pt_gui.gizmo_hover_axis = None;
                    if pt_gui.gizmo_drag.is_none() && pt_gui.drag_lollipop.is_none() && mouse_in_3d_viewport {
                        if let (Some(gizmo_target), Some(mode), Some((ray_a, ray_b))) = (pt_gui.gizmo_target(), pt_gui.gizmo_mode, mouse_vec) {
                            let mode = effective_gizmo_mode(mode, gizmo_target);
                            let center = gizmo_center(&mut pt_gui.model, gizmo_target);
                            let axes = gizmo_axes(&pt_gui.model, gizmo_target, pt_gui.gizmo_local);

                            let mut best = gizmo_len * 0.2;
                            for (i, axis) in axes.iter().enumerate() {
                                let dist = match mode {
                                    // translate/scale handles are grabbed by their tips
                                    GizmoMode::Translate | GizmoMode::Scale => {
                                        let tip = center + *axis * gizmo_len;
                                        (closest_approach(ray_a, ray_b, tip) - tip).magnitude()
                                    }
                                    // rotation rings are grabbed anywhere along their circumference
                                    GizmoMode::Rotate => match ray_plane_intersect(center, *axis, ray_a, ray_b) {
                                        Some(hit) => ((hit - center).magnitude() - gizmo_len).abs(),
                                        None => f32::INFINITY,
                                    },
                                };
                                if dist < best {
                                    best = dist;
                                    pt_gui.gizmo_hover_axis = Some(i);
                                }
                            }

                            if let Some(axis_idx) = pt_gui.gizmo_hover_axis {
                                if egui.egui_ctx().input(|input| input.pointer.button_clicked(PointerButton::Primary)) {
                                    let axis_vec = axes[axis_idx];
                                    pt_gui.gizmo_drag = match mode {
                                        GizmoMode::Translate | GizmoMode::Scale => axis_ray_param(center, axis_vec, ray_a, ray_b)
                                            .filter(|s| mode == GizmoMode::Translate || s.abs() > gizmo_len * 1e-3)
                                            .map(|s| GizmoDrag {
                                                mode,
                                                target: gizmo_target,
                                                axis: axis_idx,
                                                axis_vec,
                                                center,
                                                start_param: s,
                                                last_param: if mode == GizmoMode::Scale { 1.0 } else { s },
                                                last_vec: Vec3d::ZERO,
                                                accum_offset: Vec3d::ZERO,
                                                accum_mat: glm::identity(),
                                            }),
                                        GizmoMode::Rotate => ray_plane_intersect(center, axis_vec, ray_a, ray_b)
                                            .filter(|hit| (*hit - center).magnitude() > gizmo_len * 1e-3)
                                            .map(|hit| GizmoDrag {
                                                mode,
                                                target: gizmo_target,
                                                axis: axis_idx,
                                                axis_vec,
                                                center,
                                                start_param: 0.0,
                                                last_param: 0.0,
                                                last_vec: (hit - center).normalize(),
                                                accum_offset: Vec3d::ZERO,
                                                accum_mat: glm::identity(),
                                            }),
                                    };
                                }
                            }
                        }
                    }

                    // continue, cancel, or finish an active gizmo drag
                    if let Some(mut drag) = pt_gui.gizmo_drag.take() {
                        let (primary_down, escape) = egui
                            .egui_ctx()
                            .input(|input| (input.pointer.primary_down(), input.key_pressed(egui::Key::Escape)));
                        let target_gone = match drag.target {
                            GizmoTarget::Submodel(id) => id.0 as usize >= pt_gui.model.submodels.len(),
                            GizmoTarget::Point(_) => false, // same staleness assumptions as the lollipop drag
                        };
                        let preview_active = pt_gui.skin_preview.as_ref().is_some_and(|preview| preview.enabled);

                        if target_gone {
                            // the model changed underneath us, just drop the drag
                        } else if escape || preview_active {
                            pt_gui.revert_gizmo_drag(&drag);
                        } else if !primary_down {
                            // completed drag: push one undo action. The change is already applied, so the
                            // first invocation is a no-op (same pattern as the lollipop drag above)
                            let gizmo_target = drag.target;
                            let func: Option<Box<dyn FnMut(&mut Model)>> = match (drag.mode, drag.target) {
                                (GizmoMode::Translate, _) if drag.accum_offset != Vec3d::ZERO => {
                                    let mut delta = -drag.accum_offset;
                                    let mut first_time = true;
                                    Some(Box::new(move |model: &mut Model| {
                                        info!("Modifying: gizmo translate");
                                        if first_time {
                                            first_time = false;
                                        } else {
                                            apply_gizmo_translation(model, gizmo_target, delta);
                                            delta = -delta;
                                        }
                                    }))
                                }
                                (GizmoMode::Rotate | GizmoMode::Scale, GizmoTarget::Submodel(id))
                                    if drag.accum_mat != glm::identity::<f32, 4>() =>
                                {
                                    drag.accum_mat.try_inverse().map(|inv| -> Box<dyn FnMut(&mut Model)> {
                                        let mut mat = inv;
                                        let mut first_time = true;
                                        Box::new(move |model: &mut Model| {
                                            info!("Modifying: gizmo transform submodel {:?}", id);
                                            if first_time {
                                                first_time = false;
                                            } else if apply_world_transform(model, id, &mat) {
                                                mat = mat.try_inverse().unwrap_or(mat);
                                            }
                                        })
                                    })
                                }
                                _ => None,
                            };
                            if let Some(function) = func {
                                let _ = undo_history.apply(&mut pt_gui.model, UndoAction { function });
                                pt_gui.model.recheck_warnings(Set::One(pof::Warning::Detail0NonZeroOffset));
                            }
                        } else {
                            if let Some((ray_a, ray_b)) = mouse_vec {
                                match (drag.mode, drag.target) {
                                    (GizmoMode::Translate, _) => {
                                        if let Some(s) = axis_ray_param(drag.center, drag.axis_vec, ray_a, ray_b) {
                                            let delta = drag.axis_vec * (s - drag.last_param);
                                            apply_gizmo_translation(&mut pt_gui.model, drag.target, delta);
                                            drag.accum_offset += delta;
                                            drag.last_param = s;
                                        }
                                    }
                                    (GizmoMode::Rotate, GizmoTarget::Submodel(id)) => {
                                        if let Some(hit) = ray_plane_intersect(drag.center, drag.axis_vec, ray_a, ray_b) {
                                            let v = hit - drag.center;
                                            if v.magnitude() > 1e-6 {
                                                let v = v.normalize();
                                                let delta_angle = drag.last_vec.cross(&v).dot(&drag.axis_vec).atan2(drag.last_vec.dot(&v));
                                                if delta_angle != 0.0 {
                                                    let rot = glm::rotation(delta_angle, &drag.axis_vec.into());
                                                    if apply_world_transform(&mut pt_gui.model, id, &rot) {
                                                        drag.accum_mat = rot * drag.accum_mat;
                                                        drag.last_vec = v;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    (GizmoMode::Scale, GizmoTarget::Submodel(id)) => {
                                        if let Some(s) = axis_ray_param(drag.center, drag.axis_vec, ray_a, ray_b) {
                                            // total factor relative to the drag start, clamped away from zero
                                            // (which also prevents dragging through the center into a mirror)
                                            let total = (s / drag.start_param).clamp(0.01, 100.0);
                                            let step = total / drag.last_param;
                                            if step != 1.0 {
                                                let scale = axis_scaling(drag.axis_vec, step);
                                                if apply_world_transform(&mut pt_gui.model, id, &scale) {
                                                    drag.accum_mat = scale * drag.accum_mat;
                                                    drag.last_param = total;
                                                }
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            pt_gui.ui_state.refresh_properties_panel(&pt_gui.model);
                            pt_gui.ui_state.viewport_3d_dirty = true;
                            pt_gui.gizmo_drag = Some(drag);
                        }
                    }

                    // click to select: pick the submodel under the cursor, unless the click is
                    // grabbing a gizmo handle or a lollipop
                    if pt_gui.click_select
                        && mouse_in_3d_viewport
                        && pt_gui.gizmo_hover_axis.is_none()
                        && pt_gui.gizmo_drag.is_none()
                        && pt_gui.hover_lollipop.is_none()
                        && pt_gui.drag_lollipop.is_none()
                    {
                        if let Some((ray_a, ray_b)) = mouse_vec {
                            if egui.egui_ctx().input(|input| input.pointer.button_clicked(PointerButton::Primary)) {
                                if let Some(id) = pt_gui.ray_pick_submodel(ray_a, ray_b) {
                                    pt_gui.select_new_tree_val(TreeValue::Submodels(SubmodelTreeValue::Submodel(id)));
                                    // rebuild the panel now: it must match the new selection family
                                    // before it is next drawn, or its unreachable!() arms fire
                                    pt_gui.ui_state.refresh_properties_panel(&pt_gui.model);
                                }
                            }
                        }
                    }

                    // resolve the gizmo's draw parameters now: the render section below holds a
                    // shared borrow of the model, and gizmo_center needs it mutably
                    let mut gizmo_draw = None;
                    if let (Some(gizmo_target), Some(mode)) = (pt_gui.gizmo_target(), pt_gui.gizmo_mode) {
                        let mode = effective_gizmo_mode(mode, gizmo_target);
                        let center = gizmo_center(&mut pt_gui.model, gizmo_target);
                        let axes = gizmo_axes(&pt_gui.model, gizmo_target, pt_gui.gizmo_local);
                        gizmo_draw = Some((mode, center, axes));
                    }

                    //
                    // TIME TO RENDER STUFF =======================================================================================
                    //

                    // start with the 'orient billboards', the text in the distance that says forward, left, etc
                    for i in 0..6 {
                        let mut matrix = rot_only_view_mat;
                        match i {
                            1 => matrix *= glm::rotation(std::f32::consts::PI, &glm::vec3(0.0, 1.0, 0.0)),
                            2 => matrix *= glm::rotation(-std::f32::consts::FRAC_PI_2, &glm::vec3(0.0, 1.0, 0.0)),
                            3 => matrix *= glm::rotation(std::f32::consts::FRAC_PI_2, &glm::vec3(0.0, 1.0, 0.0)),
                            4 => matrix *= glm::rotation(-std::f32::consts::FRAC_PI_2, &glm::vec3(1.0, 0.0, 0.0)),
                            5 => matrix *= glm::rotation(std::f32::consts::FRAC_PI_2, &glm::vec3(1.0, 0.0, 0.0)),
                            _ => (),
                        }

                        if !pt_gui.camera_orthographic {
                            matrix.append_translation_mut(&glm::vec3(0.0, 0.0, 0.001f32));
                            matrix.prepend_translation_mut(&glm::vec3(0.0, 0.0, 10.0f32));
                        } else {
                            matrix.append_scaling_mut(pt_gui.model.header.max_radius * 0.3);
                            matrix.prepend_translation_mut(&glm::vec3(0.0, 0.0, 6.5));
                        }

                        let vert_matrix: [[f32; 4]; 4] = (perspective_matrix * matrix).into();
                        let uniforms = glium::uniform! {
                            vert_matrix: vert_matrix,
                            tex: &pt_gui.graphics.orient_billboards[i],
                        };

                        target
                            .draw(
                                &pt_gui.graphics.square_verts,
                                &pt_gui.graphics.square_indices,
                                &pt_gui.graphics.flat_textured_material_shader,
                                &uniforms,
                                &pt_gui.graphics.orient_billboards_params,
                            )
                            .unwrap();
                    }

                    // maybe redo lollipops and stuff
                    pt_gui.maybe_recalculate_3d_helpers(&display);

                    let model = &pt_gui.model;

                    // brighten up the dark bits so wireframe is easier to see
                    let mut dark_color;
                    if pt_gui.display_mode == DisplayMode::Wireframe {
                        pt_gui.graphics.default_material_draw_params.polygon_mode = glium::draw_parameters::PolygonMode::Line;
                        pt_gui.graphics.default_material_draw_params.backface_culling = glium::draw_parameters::BackfaceCullingMode::CullingDisabled;
                        dark_color = [0.2, 0.2, 0.2f32];
                    } else {
                        pt_gui.graphics.default_material_draw_params.polygon_mode = glium::draw_parameters::PolygonMode::Fill;
                        pt_gui.graphics.default_material_draw_params.backface_culling =
                            glium::draw_parameters::BackfaceCullingMode::CullCounterClockwise;
                        dark_color = [0.01, 0.01, 0.01f32];
                    }

                    // dim down the bright bits when lollipops are on screen
                    let light_color;
                    match &pt_gui.ui_state.tree_view_selection {
                        TreeValue::Thrusters(_)
                        | TreeValue::Weapons(_)
                        | TreeValue::DockingBays(_)
                        | TreeValue::Glows(_)
                        | TreeValue::SpecialPoints(_)
                        | TreeValue::Turrets(_)
                        | TreeValue::Paths(_)
                        | TreeValue::EyePoints(_)
                        | TreeValue::VisualCenter => {
                            light_color = [0.3, 0.3, 0.3f32];
                            if pt_gui.display_mode == DisplayMode::Wireframe {
                                dark_color = [0.05, 0.05, 0.05f32];
                            }
                        }
                        _ => light_color = [1.0, 1.0, 1.0f32],
                    }

                    let light_vec = glm::vec3(0.5, 1.0, -1.0);

                    let displayed_submodels =
                        get_list_of_display_submodels(model, pt_gui.ui_state.tree_view_selection, pt_gui.ui_state.last_selected_smodel);

                    // draw the actual submodels of the model
                    for (i, buffer_meshes) in pt_gui.model.buffer_meshes.iter().enumerate() {
                        let id = SubmodelId(i as u32);
                        // only render if its currently being displayed
                        if displayed_submodels.0.get(i).is_some_and(|val| *val) {
                            let preview = pt_gui.skin_preview.as_ref().filter(|preview| preview.enabled);
                            let mat = if let Some(preview) = preview {
                                preview.evaluator.submodel_transform(id) * pt_gui.model.submodel_transform_matrix[id]
                            } else {
                                let mut mat = pt_gui.model.submodel_transform_matrix[id];
                                mat.append_translation_mut(&pt_gui.model.get_total_submodel_offset(id).into());
                                mat
                            };

                            let matrix = view_mat * mat;
                            let norm_matrix: [[f32; 3]; 3] = glm::mat4_to_mat3(&matrix).try_inverse().unwrap().transpose().into();
                            let vert_matrix: [[f32; 4]; 4] = (perspective_matrix * matrix).into();

                            for buffer_mesh in &buffer_meshes.buffers {
                                let collision_proxy = properties_get_field(&pt_gui.model.submodels[id].properties, "$collide_invisible").is_some();
                                if collision_proxy && !pt_gui.show_collision_proxies { continue; }
                                let indices = if pt_gui.display_mode == DisplayMode::Wireframe || collision_proxy {
                                    buffer_mesh.wireframe_indices.as_ref().unwrap_or(&buffer_mesh.indices)
                                } else {
                                    &buffer_mesh.indices
                                };

                                let show_heat = pt_gui.skin_preview.as_ref().is_some_and(|preview| preview.enabled && preview.heatmap)
                                    && pt_gui.model.skin.iter().any(|section| section.mesh_submodel == id);
                                if show_heat {
                                    let uniforms = glium::uniform! {
                                        norm_matrix: norm_matrix,
                                        vert_matrix: vert_matrix,
                                        u_light: <[f32; 3]>::from(light_vec),
                                    };
                                    target.draw(
                                        (&buffer_mesh.vertices, &buffer_mesh.normals, &buffer_mesh.heat),
                                        indices,
                                        &pt_gui.graphics.heat_material_shader,
                                        &uniforms,
                                        &pt_gui.graphics.default_material_draw_params,
                                    ).unwrap();
                                    continue;
                                }
                                if collision_proxy {
                                    let uniforms = glium::uniform! { vert_matrix: vert_matrix };
                                    target.draw(
                                        &buffer_mesh.vertices,
                                        indices,
                                        &pt_gui.graphics.wireframe_shader,
                                        &uniforms,
                                        &pt_gui.graphics.wireframe_params,
                                    ).unwrap();
                                    continue;
                                }

                                if let Some(texture) = buffer_mesh
                                    .texture_id
                                    // if the buffer has a tex id assigned...
                                    .filter(|_| pt_gui.display_mode == DisplayMode::Textured)
                                    // if we're displaying textures...
                                    .and_then(|tex_id| pt_gui.buffer_textures.get(&tex_id))
                                //     and we have a texture loaded, then display
                                {
                                    // draw textured
                                    let uniforms = glium::uniform! {
                                        norm_matrix: norm_matrix,
                                        vert_matrix: vert_matrix,
                                        u_light: <[f32; 3]>::from(light_vec),
                                        dark_color: dark_color,
                                        light_color: light_color,
                                        tint_color: [0.0, 0.0, 1.0f32],
                                        tint_val: buffer_mesh.tint_val,
                                        tex: texture,
                                    };

                                    target
                                        .draw(
                                            (&buffer_mesh.vertices, &buffer_mesh.normals),
                                            indices,
                                            &pt_gui.graphics.textured_material_shader,
                                            &uniforms,
                                            &pt_gui.graphics.default_material_draw_params,
                                        )
                                        .unwrap();
                                } else {
                                    // draw untextured
                                    let uniforms = glium::uniform! {
                                        norm_matrix: norm_matrix,
                                        vert_matrix: vert_matrix,
                                        u_light: <[f32; 3]>::from(light_vec),
                                        dark_color: dark_color,
                                        light_color: light_color,
                                        tint_color: [0.0, 0.0, 1.0f32],
                                        tint_val: buffer_mesh.tint_val,
                                    };

                                    target
                                        .draw(
                                            (&buffer_mesh.vertices, &buffer_mesh.normals),
                                            indices,
                                            &pt_gui.graphics.default_material_shader,
                                            &uniforms,
                                            &pt_gui.graphics.default_material_draw_params,
                                        )
                                        .unwrap();
                                }
                            }
                        }
                    }

                    // maybe draw the insignias
                    if let TreeValue::Insignia(insignia_select) = pt_gui.tree_view_selection {
                        let (current_detail_level, current_insignia_idx) = match insignia_select {
                            InsigniaTreeValue::Header => (0, None),
                            InsigniaTreeValue::Insignia(idx) => (pt_gui.model.insignias[idx].detail_level, Some(idx)),
                        };

                        for (i, insig_buffer) in pt_gui.buffer_insignias.iter().enumerate() {
                            let insignia = &pt_gui.model.insignias[i];
                            if insignia.detail_level == current_detail_level {
                                let mut mat = glm::identity::<f32, 4>();
                                mat.append_translation_mut(&insignia.offset.into());
                                let matrix = view_mat * mat;
                                let norm_matrix: [[f32; 3]; 3] = glm::mat4_to_mat3(&matrix).try_inverse().unwrap().transpose().into();
                                let vert_matrix: [[f32; 4]; 4] = (perspective_matrix * matrix).into();

                                let color = if current_insignia_idx == Some(i) {
                                    [1.0, 0.0, 0.0f32]
                                } else {
                                    [0.0, 0.0, 1.0f32]
                                };

                                // only render if its currently being displayed
                                let uniforms = glium::uniform! {
                                    norm_matrix: norm_matrix,
                                    vert_matrix: vert_matrix,
                                    u_light: <[f32; 3]>::from(light_vec),
                                    dark_color: dark_color,
                                    light_color: light_color,
                                    tint_color: color,
                                    tint_val: 0.3f32,
                                };

                                target
                                    .draw(
                                        (&insig_buffer.vertices, &insig_buffer.normals),
                                        &insig_buffer.indices,
                                        &pt_gui.graphics.default_material_shader,
                                        &uniforms,
                                        &pt_gui.graphics.default_material_draw_params,
                                    )
                                    .unwrap();
                            }
                        }
                    }

                    // maybe draw the shield
                    if let TreeValue::Shield = pt_gui.tree_view_selection {
                        if let Some(shield) = &pt_gui.buffer_shield {
                            let matrix = view_mat;
                            let norm_matrix: [[f32; 3]; 3] = glm::mat4_to_mat3(&matrix).try_inverse().unwrap().transpose().into();
                            let vert_matrix: [[f32; 4]; 4] = (perspective_matrix * matrix).into();

                            let uniforms = glium::uniform! {
                                norm_matrix: norm_matrix,
                                vert_matrix: vert_matrix,
                                u_light: [0.0, 0.0, -1.0f32],
                                dark_color: [0.0, 0.0, 0.0f32],
                                light_color: [0.2, 0.3, 0.9f32],
                                tint_color: [0.0, 0.0, 1.0f32],
                                tint_val: 0.0f32,
                            };

                            target
                                .draw(
                                    (&shield.vertices, &shield.normals),
                                    &shield.indices,
                                    &pt_gui.graphics.shield_shader,
                                    &uniforms,
                                    &pt_gui.graphics.shield_draw_params,
                                )
                                .unwrap();

                            //      DEBUG - Draw BSP node bounding boxes
                            //      This is quite useful but incredibly ineffcient
                            //      TODO make this more efficient
                            //
                            // let initial_node = pt_gui.model.shield_data.as_ref().unwrap().collision_tree.as_ref().unwrap();
                            // let mut node_stack = vec![(initial_node, 0u32)];
                            // while let Some((node, depth)) = node_stack.pop() {
                            //     let bbox = match node {
                            //         pof::ShieldNode::Split { bbox, front, back, .. } => {
                            //             node_stack.push((front, depth + 1));
                            //             node_stack.push((back, depth + 1));
                            //             bbox
                            //         }
                            //         pof::ShieldNode::Leaf { bbox, .. } => bbox,
                            //     };

                            //     let mut mat = glm::scaling(&(bbox.max - bbox.min).into());
                            //     mat.append_translation_mut(&(bbox.min).into());
                            //     let color = 2.0 / (1.5f32.powf(depth as f32));

                            //     let uniforms = glium::uniform! {
                            //         model: <[[f32; 4]; 4]>::from(mat),
                            //         view: view_mat,
                            //         perspective: perspective_matrix,
                            //         lollipop_color: [color, color, color, 1.0f32],
                            //     };

                            //     target
                            //         .draw(&box_verts, &box_indices, &lollipop_stick_shader, &uniforms, &lollipop_stick_params)
                            //         .unwrap();
                            // }
                        }
                    }

                    let mut model_id = None; // None also indicates the header being possibly selected
                    if let TreeValue::Submodels(SubmodelTreeValue::Submodel(id)) = pt_gui.tree_view_selection {
                        model_id = Some(id);

                        //      DEBUG - Draw BSP node bounding boxes
                        //      This is quite useful but incredibly ineffcient
                        //      TODO make this more efficient
                        //
                        // let mut node_stack = vec![(&pt_gui.model.sub_objects[id].bsp_data.collision_tree, 0u32)];
                        // while let Some((node, depth)) = node_stack.pop() {
                        //     let bbox = match node {
                        //         BspNode::Split { bbox, front, back, .. } => {
                        //             node_stack.push((front, depth + 1));
                        //             node_stack.push((back, depth + 1));
                        //             bbox
                        //         }
                        //         BspNode::Leaf { bbox, .. } => bbox,
                        //         BspNode::Empty => continue,
                        //     };

                        //     let mut mat = glm::scaling(&(bbox.max - bbox.min).into());
                        //     mat.append_translation_mut(&(bbox.min + pt_gui.model.get_total_subobj_offset(id)).into());
                        //     let color = 2.0 / (1.5f32.powf(depth as f32));
                        //     let matrix = view_mat * mat;
                        //     let vert_matrix: [[f32; 4]; 4] = (perspective_matrix * matrix).into();

                        //     let uniforms = glium::uniform! {
                        //         vert_matrix: vert_matrix,
                        //         lollipop_color: [color, color, color, 1.0f32],
                        //     };

                        //     target
                        //         .draw(&box_verts, &box_indices, &lollipop_stick_shader, &uniforms, &lollipop_stick_params)
                        //         .unwrap();
                        // }
                    }

                    // draw wireframe bounding boxes
                    if pt_gui.display_bbox {
                        let bbox = if let Some(id) = model_id {
                            &pt_gui.model.submodels[id].bbox
                        } else {
                            &pt_gui.model.header.bbox
                        };

                        let mut mat = glm::scaling(&(bbox.max - bbox.min).into());
                        let offset = if let Some(id) = model_id {
                            pt_gui.model.get_total_submodel_offset(id)
                        } else {
                            Vec3d::ZERO
                        };
                        mat.append_translation_mut(&(bbox.min + offset).into());

                        let matrix = view_mat * mat;
                        let vert_matrix: [[f32; 4]; 4] = (perspective_matrix * matrix).into();

                        let uniforms = glium::uniform! {
                            vert_matrix: vert_matrix
                        };

                        target
                            .draw(
                                &pt_gui.graphics.box_verts,
                                &pt_gui.graphics.box_indices,
                                &pt_gui.graphics.wireframe_shader,
                                &uniforms,
                                &pt_gui.graphics.wireframe_params,
                            )
                            .unwrap();
                    }

                    // draw wireframe 'sphere'
                    if pt_gui.display_radius {
                        for i in 0..3 {
                            let rad = if let Some(id) = model_id {
                                pt_gui.model.submodels[id].radius
                            } else {
                                pt_gui.model.header.max_radius
                            };

                            let mut mat = glm::scaling(&glm::vec3(rad, rad, rad));
                            if i == 1 {
                                mat *= glm::rotation(std::f32::consts::FRAC_PI_2, &glm::vec3(0.0, 1.0, 0.0));
                            } else if i == 2 {
                                mat *= glm::rotation(std::f32::consts::FRAC_PI_2, &glm::vec3(1.0, 0.0, 0.0));
                            }

                            let offset = if let Some(id) = model_id {
                                pt_gui.model.get_total_submodel_offset(id)
                            } else {
                                Vec3d::ZERO
                            };
                            mat.append_translation_mut(&offset.into());
                            let matrix = view_mat * mat;
                            let vert_matrix: [[f32; 4]; 4] = (perspective_matrix * matrix).into();

                            let uniforms = glium::uniform! {
                                vert_matrix: vert_matrix
                            };

                            target
                                .draw(
                                    &pt_gui.graphics.circle_verts,
                                    &pt_gui.graphics.circle_indices,
                                    &pt_gui.graphics.wireframe_shader,
                                    &uniforms,
                                    &pt_gui.graphics.wireframe_params,
                                )
                                .unwrap();
                        }
                    }

                    // draw the 'drag axes' if the user is dragging a lollipop
                    if pt_gui.drag_lollipop.is_some() && pt_gui.actually_dragging {
                        let mut mat = view_mat;
                        mat.prepend_translation_mut(&pt_gui.drag_start.into());
                        mat.prepend_scaling_mut(pt_gui.model.header.max_radius * 2.0);

                        let vert_matrix: [[f32; 4]; 4] = (perspective_matrix * mat).into();

                        let (vert1, vert2, vert3, vert4, color1, color2) = match pt_gui.drag_axis {
                            DragAxis::YZ => (
                                OCTAHEDRON_VERTS[2],
                                OCTAHEDRON_VERTS[3],
                                OCTAHEDRON_VERTS[4],
                                OCTAHEDRON_VERTS[5],
                                [0.0, 1.0, 0.0, 1.0f32],
                                [0.1, 0.1, 1.0, 1.0f32],
                            ),
                            DragAxis::XZ => (
                                OCTAHEDRON_VERTS[0],
                                OCTAHEDRON_VERTS[1],
                                OCTAHEDRON_VERTS[4],
                                OCTAHEDRON_VERTS[5],
                                [1.0, 0.0, 0.0, 1.0f32],
                                [0.1, 0.1, 1.0, 1.0f32],
                            ),
                            DragAxis::XY => (
                                OCTAHEDRON_VERTS[0],
                                OCTAHEDRON_VERTS[1],
                                OCTAHEDRON_VERTS[2],
                                OCTAHEDRON_VERTS[3],
                                [0.0, 1.0, 0.0, 1.0f32],
                                [1.0, 0.0, 0.0, 1.0f32],
                            ),
                        };

                        let uniforms = glium::uniform! {
                            vert_matrix: vert_matrix,
                            lollipop_color: color1,
                        };
                        target
                            .draw(
                                &glium::VertexBuffer::new(&display, &[vert1, vert2]).unwrap(),
                                glium::index::NoIndices(glium::index::PrimitiveType::LinesList),
                                &pt_gui.graphics.lollipop_stick_shader,
                                &uniforms,
                                &pt_gui.graphics.drag_axis_params,
                            )
                            .unwrap();

                        let uniforms = glium::uniform! {
                            vert_matrix: vert_matrix,
                            lollipop_color: color2,
                        };
                        target
                            .draw(
                                &glium::VertexBuffer::new(&display, &[vert3, vert4]).unwrap(),
                                glium::index::NoIndices(glium::index::PrimitiveType::LinesList),
                                &pt_gui.graphics.lollipop_stick_shader,
                                &uniforms,
                                &pt_gui.graphics.drag_axis_params,
                            )
                            .unwrap();
                    }

                    // draw the transform gizmo (always on top, like the lollipop sticks)
                    if let Some((mode, center, axes)) = gizmo_draw {
                        let active_axis = pt_gui.gizmo_drag.as_ref().map(|drag| drag.axis).or(pt_gui.gizmo_hover_axis);
                        let world_vert_matrix: [[f32; 4]; 4] = (perspective_matrix * view_mat).into();

                        for (i, axis) in axes.iter().enumerate() {
                            let color = if active_axis == Some(i) { GIZMO_HOVER_COLOR } else { GIZMO_AXIS_COLORS[i] };
                            // the stick shader halves its color, so compensate
                            let stick_color = color.map(|c| c * 2.0);

                            match mode {
                                GizmoMode::Translate | GizmoMode::Scale => {
                                    let tip = center + *axis * gizmo_len;
                                    let verts = [
                                        Vertex { position: (center.x, center.y, center.z), uv: (0.0, 0.0) },
                                        Vertex { position: (tip.x, tip.y, tip.z), uv: (0.0, 0.0) },
                                    ];
                                    let uniforms = glium::uniform! {
                                        vert_matrix: world_vert_matrix,
                                        lollipop_color: stick_color,
                                    };
                                    target
                                        .draw(
                                            &glium::VertexBuffer::new(&display, &verts).unwrap(),
                                            glium::index::NoIndices(glium::index::PrimitiveType::LinesList),
                                            &pt_gui.graphics.lollipop_stick_shader,
                                            &uniforms,
                                            &pt_gui.graphics.lollipop_stick_params,
                                        )
                                        .unwrap();

                                    if mode == GizmoMode::Translate {
                                        // arrowhead tip
                                        let mut mat = glm::translation::<f32>(&tip.into());
                                        mat *= axis.to_rotation_matrix();
                                        mat *= glm::scaling(&glm::vec3(gizmo_len * 0.15, gizmo_len * 0.15, gizmo_len * 0.15));
                                        let vert_matrix: [[f32; 4]; 4] = (perspective_matrix * view_mat * mat).into();
                                        let uniforms = glium::uniform! {
                                            vert_matrix: vert_matrix,
                                            lollipop_color: color,
                                        };
                                        target
                                            .draw(
                                                &pt_gui.graphics.arrowhead_verts,
                                                &pt_gui.graphics.arrowhead_indices,
                                                &pt_gui.graphics.arrowhead_shader,
                                                &uniforms,
                                                &pt_gui.graphics.lollipop_stick_params,
                                            )
                                            .unwrap();
                                    } else {
                                        // wireframe cube tip
                                        let side = gizmo_len * 0.12;
                                        let mut mat = glm::translation::<f32>(&glm::vec3(tip.x - side * 0.5, tip.y - side * 0.5, tip.z - side * 0.5));
                                        mat *= glm::scaling(&glm::vec3(side, side, side));
                                        let vert_matrix: [[f32; 4]; 4] = (perspective_matrix * view_mat * mat).into();
                                        let uniforms = glium::uniform! {
                                            vert_matrix: vert_matrix,
                                            lollipop_color: stick_color,
                                        };
                                        target
                                            .draw(
                                                &pt_gui.graphics.box_verts,
                                                &pt_gui.graphics.box_indices,
                                                &pt_gui.graphics.lollipop_stick_shader,
                                                &uniforms,
                                                &pt_gui.graphics.lollipop_stick_params,
                                            )
                                            .unwrap();
                                    }
                                }
                                GizmoMode::Rotate => {
                                    // the circle primitive lies in the XY plane; rotate its +Z normal onto the axis
                                    let mut mat = glm::translation::<f32>(&center.into());
                                    mat *= axis.to_rotation_matrix();
                                    mat *= glm::rotation(-std::f32::consts::FRAC_PI_2, &glm::vec3(1.0, 0.0, 0.0));
                                    mat *= glm::scaling(&glm::vec3(gizmo_len, gizmo_len, gizmo_len));
                                    let vert_matrix: [[f32; 4]; 4] = (perspective_matrix * view_mat * mat).into();
                                    let uniforms = glium::uniform! {
                                        vert_matrix: vert_matrix,
                                        lollipop_color: stick_color,
                                    };
                                    target
                                        .draw(
                                            &pt_gui.graphics.circle_verts,
                                            &pt_gui.graphics.circle_indices,
                                            &pt_gui.graphics.lollipop_stick_shader,
                                            &uniforms,
                                            &pt_gui.graphics.lollipop_stick_params,
                                        )
                                        .unwrap();
                                }
                            }
                        }
                    }

                    // don't display lollipops if you're in header or submodels, unless display_origin is on, since that's the only lollipop they have

                    let display_lollipops = (!matches!(pt_gui.ui_state.tree_view_selection, TreeValue::Header)
                        && !matches!(pt_gui.ui_state.tree_view_selection, TreeValue::Submodels(_)))
                        || pt_gui.display_origin
                        || pt_gui.display_uvec_fvec
                        || pt_gui.show_bones;

                    if display_lollipops {
                        for lollipop_group in &pt_gui.lollipops {
                            if let TreeValue::Paths(_) = pt_gui.ui_state.tree_view_selection {
                                pt_gui.graphics.lollipop_params.blend = glium::Blend::alpha_blending();
                            } else {
                                pt_gui.graphics.lollipop_params.blend = ADDITIVE_BLEND;
                            }
                            let vert_matrix: [[f32; 4]; 4] = (perspective_matrix * view_mat).into();

                            let uniforms = glium::uniform! {
                                vert_matrix: vert_matrix,
                                lollipop_color: lollipop_group.color,
                            };

                            target
                                .draw(
                                    (&pt_gui.graphics.icosphere_verts, lollipop_group.lolly_vertices.per_instance().unwrap()),
                                    &pt_gui.graphics.icosphere_indices,
                                    &pt_gui.graphics.lollipop_shader,
                                    &uniforms,
                                    &pt_gui.graphics.lollipop_params,
                                )
                                .unwrap();
                            target
                                .draw(
                                    &lollipop_group.stick_vertices,
                                    lollipop_group.stick_indices,
                                    &pt_gui.graphics.lollipop_stick_shader,
                                    &uniforms,
                                    &pt_gui.graphics.lollipop_stick_params,
                                )
                                .unwrap();

                            if !matches!(pt_gui.ui_state.tree_view_selection, TreeValue::Paths(_)) {
                                // ...then draw the lollipops with reverse depth order, darker
                                // this gives the impression that the lollipops are dimly visible through the model
                                // (dont do it for path lollipops, they're busy enough)

                                // same uniforms as above, but darkened
                                // i cant just modify the previous uniforms variable, the uniforms! macro is doing some crazy shit
                                let vert_matrix: [[f32; 4]; 4] = (perspective_matrix * view_mat).into();

                                let uniforms = glium::uniform! {
                                    vert_matrix: vert_matrix,
                                    lollipop_color: lollipop_group.color.map(|col| col * 0.15 ), // <<< THIS IS DIFFERENT FROM ABOVE
                                };

                                target
                                    .draw(
                                        (&pt_gui.graphics.icosphere_verts, lollipop_group.lolly_vertices.per_instance().unwrap()),
                                        &pt_gui.graphics.icosphere_indices,
                                        &pt_gui.graphics.lollipop_shader,
                                        &uniforms,
                                        &pt_gui.graphics.lollipop_rev_depth_params,
                                    )
                                    .unwrap();
                            }
                        }

                        // draw arrowheads
                        for arrowhead in &pt_gui.arrowheads {
                            let vert_matrix: [[f32; 4]; 4] = (perspective_matrix * view_mat * arrowhead.transform).into();
                            let uniforms = glium::uniform! {
                                vert_matrix: vert_matrix,
                                lollipop_color: arrowhead.color,
                            };
                            target
                                .draw(
                                    &pt_gui.graphics.arrowhead_verts,
                                    &pt_gui.graphics.arrowhead_indices,
                                    &pt_gui.graphics.arrowhead_shader,
                                    &uniforms,
                                    &pt_gui.graphics.arrowhead_params,
                                )
                                .unwrap();

                            // darker, reverse depth, as above
                            let uniforms = glium::uniform! {
                                vert_matrix: vert_matrix,
                                lollipop_color: arrowhead.color.map(|col| col * 0.25 ),
                            };
                            target
                                .draw(
                                    &pt_gui.graphics.arrowhead_verts,
                                    &pt_gui.graphics.arrowhead_indices,
                                    &pt_gui.graphics.arrowhead_shader,
                                    &uniforms,
                                    &pt_gui.graphics.arrowhead_rev_depth_params,
                                )
                                .unwrap();
                        }
                    }

                    // draw the turret fov angular frustum thing
                    if let TreeValue::Submodels(SubmodelTreeValue::Submodel(id)) = pt_gui.tree_view_selection {
                        if let Some(val) = properties_get_field(&model.submodels[id].properties, "$fov").and_then(|str| str.parse::<f32>().ok()) {
                            let max_fov = properties_get_field(&model.submodels[id].properties, "$max_fov")
                                .and_then(|str| str.parse::<f32>().ok())
                                .unwrap_or(90.0);
                            let base_fov = properties_get_field(&model.submodels[id].properties, "$base_fov")
                                .and_then(|str| str.parse::<f32>().ok())
                                .unwrap_or(360.0);

                            if let Some((turret_idx, _)) = pt_gui.model.turrets.iter().enumerate().find(|(_, turret)| turret.base_model == id) {
                                let mut turret_mat = pt_gui.model.turret_matrix(turret_idx);
                                let offset = if let Some(preview) = pt_gui.skin_preview.as_ref().filter(|preview| preview.enabled) {
                                    turret_mat = preview.evaluator.submodel_transform(id) * turret_mat;
                                    preview.evaluator.transform_submodel_point(id, Vec3d::ZERO)
                                } else {
                                    let offset = pt_gui.model.get_total_submodel_offset(id);
                                    turret_mat.append_translation_mut(&offset.into());
                                    offset
                                };
                                let vert_matrix: [[f32; 4]; 4] = (perspective_matrix * view_mat * turret_mat).into();
                                let uniforms = glium::uniform! {
                                    vert_matrix: vert_matrix,
                                    world_offset: [offset.x, offset.y, offset.z],
                                    scale: pt_gui.model.header.max_radius * 0.4,
                                    fov: val * 0.5 * PI / 180.0,
                                    max_fov: (90.0 - max_fov) * PI / 180.0,
                                    base_fov: base_fov * 0.5 * PI / 180.0,
                                    lollipop_color: [1.0, 0.0, 0.0, 1.0f32],
                                };
                                target
                                    .draw(
                                        &pt_gui.graphics.frustum_verts,
                                        glium::index::NoIndices(glium::index::PrimitiveType::LinesList),
                                        &pt_gui.graphics.fov_shader,
                                        &uniforms,
                                        &pt_gui.graphics.lollipop_stick_params,
                                    )
                                    .unwrap();
                            }
                        }
                    }

                    egui.paint(&display, &mut target);

                    target.finish().unwrap();
                }
            };

            // error handling (crude as it is)
            // do the whole frame, catch any panics
            if errored.is_none() {
                drop(std::panic::catch_unwind(std::panic::AssertUnwindSafe(redraw)));
                match panic_data_recv.try_recv() {
                    Ok((msg, backtrace)) => errored = Some((msg, backtrace)),
                    Err(e) => match e {
                        TryRecvError::Empty => {}
                        TryRecvError::Disconnected => errored = Some(("double panic".into(), backtrace::Backtrace::new())),
                    },
                }
            }

            // if there was an error, do this mini event loop and display the error message
            if let Some((error_string, backtrace)) = &errored {
                egui.run(&window, |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.heading(RichText::new("Error! Please report this!").color(Color32::RED));
                                if ui.button("Copy").clicked() {
                                    ui.output_mut(|o| o.copied_text = format!("{}\n\n{:?}", error_string, backtrace));
                                }
                            });
                            ui.add_sized(ui.available_size(), TextEdit::multiline(&mut &*format!("{}\n\n{:?}", error_string, backtrace)));
                        });
                    });
                });

                // Needs testing
                let next_frame_time = std::time::Instant::now().checked_add(Duration::from_millis(1000 / 60)).unwrap();
                target.set_control_flow(winit::event_loop::ControlFlow::WaitUntil(next_frame_time));

                let mut target = display.draw();
                use glium::Surface as _;
                target.clear_color_and_depth((0.0, 0.0, 0.0, 1.0), 1.0);

                egui.paint(&display, &mut target);

                target.finish().unwrap();
            }
        };

        match event {
            winit::event::Event::WindowEvent { event, .. } => {
                match event {
                    winit::event::WindowEvent::RedrawRequested => catch_redraw(),
                    winit::event::WindowEvent::CloseRequested => target.exit(),
                    _ => {}
                }
                if egui.on_event(&window, &event).repaint {
                    window.request_redraw();
                }
            }
            winit::event::Event::AboutToWait
                if pt_gui.skin_preview.as_ref().is_some_and(|preview| preview.enabled && preview.playing) => window.request_redraw(),
            _ => {}
        }
    });
    result.unwrap();
}

// based on the current selection which submodels should be displayed
// TODO show destroyed models
fn get_list_of_display_submodels(model: &Model, tree_selection: TreeValue, last_selected_smodel: Option<SubmodelId>) -> SubmodelVec<bool> {
    let mut out = SubmodelVec(vec![false; model.submodels.len()]);

    if model.submodels.is_empty() {
        return out;
    }

    if let TreeValue::Insignia(InsigniaTreeValue::Insignia(idx)) = tree_selection {
        // show the LOD objects according to the detail level of the currently selected insignia
        for (i, submodel) in model.submodels.iter().enumerate() {
            out.0[i] = model.is_model_id_ancestor(submodel.id, model.header.detail_levels[model.insignias[idx].detail_level as usize])
                && !submodel.is_destroyed_model();
        }
    } else if let Some(id) = last_selected_smodel {
        //find the top level parent of the currently submodel
        let mut top_level_parent = id;
        while let Some(id) = model.submodels[top_level_parent].parent() {
            top_level_parent = id;
        }

        let displaying_destroyed_models = model.submodels[id].is_destroyed_model();

        model.do_for_recursive_smodel_children(top_level_parent, &mut |smodel| {
            if let Some(id) = smodel.parent() {
                let has_a_destroyed_version = smodel.name_links.iter().any(|link| matches!(link, NameLink::DestroyedVersion(_)));
                let parent = &model.submodels[id];
                let parent_has_a_destroyed_version = parent.name_links.iter().any(|link| matches!(link, NameLink::DestroyedVersion(_)));

                if (!parent_has_a_destroyed_version || (displaying_destroyed_models == parent.is_destroyed_model()))
                    && (!has_a_destroyed_version || (displaying_destroyed_models == smodel.is_destroyed_model()))
                {
                    out[smodel.id] = true;
                }
            } else {
                out[smodel.id] = true;
            }
        });

        // if they have debris selected show all the debris
        if model.submodels[id].is_debris_model {
            for (i, submodel) in model.submodels.iter().enumerate() {
                out.0[i] = submodel.is_debris_model;
            }
        }
    }

    out
}

impl PofToolsGui {
    /// reverts a live-applied (but never history-pushed) gizmo drag, e.g. on Escape or ctrl+Z mid-drag
    fn revert_gizmo_drag(&mut self, drag: &GizmoDrag) {
        if let GizmoTarget::Submodel(id) = drag.target {
            if id.0 as usize >= self.model.submodels.len() {
                return;
            }
        }
        match drag.mode {
            GizmoMode::Translate => apply_gizmo_translation(&mut self.model, drag.target, -drag.accum_offset),
            GizmoMode::Rotate | GizmoMode::Scale => {
                if let (GizmoTarget::Submodel(id), Some(inv)) = (drag.target, drag.accum_mat.try_inverse()) {
                    apply_world_transform(&mut self.model, id, &inv);
                }
            }
        }
        self.ui_state.refresh_properties_panel(&self.model);
        self.ui_state.viewport_3d_dirty = true;
    }

    /// picks the displayed submodel whose mesh the mouse ray hits first, if any
    fn ray_pick_submodel(&self, ray_a: Vec3d, ray_b: Vec3d) -> Option<SubmodelId> {
        let displayed = get_list_of_display_submodels(&self.model, self.ui_state.tree_view_selection, self.ui_state.last_selected_smodel);
        let preview = self.skin_preview.as_ref().filter(|preview| preview.enabled);
        if self.show_bones && !self.model.skin.is_empty() {
            let mut best = (0.05 * self.model.header.max_radius, None);
            for (bone, parent_position, bone_position) in skin_bone_segments(&self.model, preview) {
                let distance = line_segment_distance(ray_a, ray_b, parent_position, bone_position);
                if distance < best.0 {
                    best = (distance, Some(bone));
                }
            }
            if best.1.is_some() {
                return best.1;
            }
        }
        let mut best_t = f32::INFINITY;
        let mut best = None;
        for submodel in self.model.submodels.iter() {
            if !displayed[submodel.id] {
                continue;
            }
            if !self.show_collision_proxies && properties_get_field(&submodel.properties, "$collide_invisible").is_some() {
                continue;
            }
            // the same mesh->world matrix the renderer uses; test the ray in mesh-local space
            let mat = if let Some(preview) = preview {
                preview.evaluator.submodel_transform(submodel.id) * self.model.submodel_transform_matrix[submodel.id]
            } else {
                let mut mat = self.model.submodel_transform_matrix[submodel.id];
                mat.append_translation_mut(&self.model.get_total_submodel_offset(submodel.id).into());
                mat
            };
            let Some(inv) = mat.try_inverse() else { continue };
            let local_a = &inv * ray_a;
            let local_dir = (&inv * ray_b) - local_a;
            let deformed = preview.and_then(|preview| {
                self.model
                    .skin
                    .iter()
                    .find(|section| section.mesh_submodel == submodel.id)
                    .map(|section| preview.evaluator.deform_positions(&self.model.pof_model, section))
            });
            let vertices = pick_vertices(&submodel.bsp_data.verts, deformed.as_deref());
            for (_, poly) in submodel.bsp_data.collision_tree.leaves() {
                // fan-triangulate the polygon; an affine map preserves the ray parameter t,
                // so hits are comparable across submodels
                for i in 2..poly.verts.len() {
                    let v0 = vertices[poly.verts[0].vertex_id.0 as usize];
                    let v1 = vertices[poly.verts[i - 1].vertex_id.0 as usize];
                    let v2 = vertices[poly.verts[i].vertex_id.0 as usize];
                    if let Some(t) = ray_triangle_intersect(local_a, local_dir, v0, v1, v2) {
                        if t < best_t {
                            best_t = t;
                            best = Some(submodel.id);
                        }
                    }
                }
            }
        }
        best
    }

    fn get_hover_lollipop(&mut self, mouse_vec: Option<(Vec3d, Vec3d)>) -> Option<TreeValue> {
        let (camera_vec, mouse_vec) = mouse_vec?;

        let mut best_approach = 0.05 * self.model.header.max_radius;
        let mut result = None;
        let mut proximity_test = |test_point: Vec3d, value: TreeValue| {
            let closest_approach = closest_approach(camera_vec, mouse_vec, test_point);
            let proximity_modified = (closest_approach - test_point).magnitude();
            if proximity_modified < best_approach {
                best_approach = proximity_modified;
                result = Some(value);
            }
        };
        match self.ui_state.tree_view_selection {
            TreeValue::Weapons(WeaponTreeValue::Header) => {
                for (i, bank) in self.model.primary_weps.iter().enumerate() {
                    for (j, point) in bank.iter().enumerate() {
                        proximity_test(point.position, TreeValue::Weapons(WeaponTreeValue::PriBankPoint(i, j)));
                    }
                }
                for (i, bank) in self.model.secondary_weps.iter().enumerate() {
                    for (j, point) in bank.iter().enumerate() {
                        proximity_test(point.position, TreeValue::Weapons(WeaponTreeValue::SecBankPoint(i, j)));
                    }
                }
            }
            TreeValue::Weapons(WeaponTreeValue::SecBank(_))
            | TreeValue::Weapons(WeaponTreeValue::SecBankPoint(..))
            | TreeValue::Weapons(WeaponTreeValue::SecHeader) => {
                for (i, bank) in self.model.secondary_weps.iter().enumerate() {
                    for (j, point) in bank.iter().enumerate() {
                        proximity_test(point.position, TreeValue::Weapons(WeaponTreeValue::SecBankPoint(i, j)));
                    }
                }
            }
            TreeValue::Weapons(WeaponTreeValue::PriBank(_))
            | TreeValue::Weapons(WeaponTreeValue::PriBankPoint(..))
            | TreeValue::Weapons(WeaponTreeValue::PriHeader) => {
                for (i, bank) in self.model.primary_weps.iter().enumerate() {
                    for (j, point) in bank.iter().enumerate() {
                        proximity_test(point.position, TreeValue::Weapons(WeaponTreeValue::PriBankPoint(i, j)));
                    }
                }
            }
            TreeValue::DockingBays(_) => {
                for (i, dock) in self.model.docking_bays.iter().enumerate() {
                    proximity_test(dock.position, TreeValue::DockingBays(DockingTreeValue::Bay(i)));
                }
            }
            TreeValue::Thrusters(_) => {
                for (i, bank) in self.model.thruster_banks.iter().enumerate() {
                    for (j, point) in bank.glows.iter().enumerate() {
                        proximity_test(point.position, TreeValue::Thrusters(ThrusterTreeValue::BankPoint(i, j)));
                    }
                }
            }
            TreeValue::Glows(_) => {
                for (i, bank) in self.model.glow_banks.iter().enumerate() {
                    for (j, point) in bank.glow_points.iter().enumerate() {
                        proximity_test(point.position, TreeValue::Glows(GlowTreeValue::BankPoint(i, j)));
                    }
                }
            }
            TreeValue::SpecialPoints(_) => {
                for (i, point) in self.model.special_points.iter().enumerate() {
                    proximity_test(point.position, TreeValue::SpecialPoints(SpecialPointTreeValue::Point(i)));
                }
            }
            TreeValue::Turrets(_) => {
                for (i, turret) in self.model.turrets.iter().enumerate() {
                    for (j, point) in turret.fire_points.iter().enumerate() {
                        let point = self.skin_preview.as_ref().filter(|preview| preview.enabled).map_or_else(
                            || *point + self.model.get_total_submodel_offset(turret.gun_model),
                            |preview| preview.evaluator.transform_submodel_point(turret.gun_model, *point),
                        );
                        proximity_test(point, TreeValue::Turrets(TurretTreeValue::TurretPoint(i, j)));
                    }
                }
            }
            TreeValue::Paths(_) => {
                for (i, path) in self.model.paths.iter().enumerate() {
                    for (j, point) in path.points.iter().enumerate() {
                        proximity_test(point.position, TreeValue::Paths(PathTreeValue::PathPoint(i, j)));
                    }
                }
            }
            TreeValue::EyePoints(_) => {
                for (i, point) in self.model.eye_points.iter().enumerate() {
                    proximity_test(point.position, TreeValue::EyePoints(EyeTreeValue::EyePoint(i)));
                }
            }
            TreeValue::VisualCenter => proximity_test(self.model.visual_center, TreeValue::VisualCenter),
            _ => (),
        }
        result
    }

    fn maybe_recalculate_3d_helpers(&mut self, display: &Display<WindowSurface>) {
        if self.model.buffer_meshes.is_empty() {
            return;
        }

        // for lollipop hovering we have to do this every frame, maybe address this later but performance still seems to be ok
        // if !(self.ui_state.viewport_3d_dirty || (self.glow_point_simulation && matches!(self.tree_view_selection, TreeValue::Glows(_)))) {
        //     return;
        // }

        for buffers in self.model.buffer_meshes.iter_mut() {
            for buffer in &mut buffers.buffers {
                buffer.tint_val = 0.0;
            }
        }

        self.lollipops.clear();
        self.arrowheads.clear();

        let model = &self.model.pof_model;
        let hover_lollipop = self.drag_lollipop.or(self.hover_lollipop);

        const UNSELECTED: usize = 0;
        const SELECTED_POINT: usize = 1;
        const SELECTED_BANK: usize = 2;

        // determine what bank/point is selected, if any
        // push the according lollipop positions/normals based on the points positions/normals
        // push into 3 separate vectors, for 3 separate colors depending on selection state
        match self.ui_state.tree_view_selection {
            TreeValue::Submodels(SubmodelTreeValue::Submodel(model_id)) => {
                for (i, buffers) in self.model.buffer_meshes.iter_mut().enumerate() {
                    if i as u32 == model_id.0 {
                        for buffer in &mut buffers.buffers {
                            buffer.tint_val = 0.2;
                        }
                    }
                }

                let radius = model.submodels[model_id].radius;
                let size = 0.05 * radius;
                let pos = self.skin_preview.as_ref().filter(|preview| preview.enabled).map_or_else(
                    || model.get_total_submodel_offset(model_id),
                    |preview| preview.evaluator.transform_submodel_point(model_id, Vec3d::ZERO),
                );

                let mut ball_origin = GlLollipopsBuilder::new(LOLLIPOP_SELECTED_POINT_COLOR);
                // Origin lollipop (ball only)
                ball_origin.push(pos, Vec3d::ZERO, size);
                let ball_origin = ball_origin.finish(display);
                self.lollipops = vec![ball_origin];

                if let Some((uvec, fvec)) = model.submodels[model_id].uvec_fvec() {
                    // Set up arrowhead sticks
                    let stick_length = 2. * radius;
                    // Blue lollipop (stick only) for uvec
                    let mut stick_uvec = GlLollipopsBuilder::new(UVEC_COLOR);
                    stick_uvec.push(pos, uvec * stick_length, 0.);
                    let stick_uvec = stick_uvec.finish(display);
                    self.lollipops.push(stick_uvec);
                    // Green lollipop (stick only) for fvec
                    let mut stick_fvec = GlLollipopsBuilder::new(FVEC_COLOR);
                    stick_fvec.push(pos, fvec * stick_length, 0.);
                    let stick_fvec = stick_fvec.finish(display);
                    self.lollipops.push(stick_fvec);
                    // Set up arrowheads
                    let uvec_pos = pos + uvec * stick_length;
                    let fvec_pos = pos + fvec * stick_length;
                    let uvec_matrix = {
                        let mut m = glm::translation::<f32>(&uvec_pos.into());
                        m *= uvec.to_rotation_matrix();
                        m *= glm::scaling(&glm::vec3(radius * 0.5, radius * 0.5, radius * 0.5));
                        m
                    };
                    let fvec_matrix = {
                        let mut m = glm::translation::<f32>(&fvec_pos.into());
                        m *= fvec.to_rotation_matrix();
                        m *= glm::scaling(&glm::vec3(radius * 0.5, radius * 0.5, radius * 0.5));
                        m
                    };
                    self.arrowheads.push(GlArrowhead { color: UVEC_COLOR, transform: uvec_matrix });
                    self.arrowheads.push(GlArrowhead { color: FVEC_COLOR, transform: fvec_matrix });
                }
            }
            TreeValue::Textures(TextureTreeValue::Texture(tex)) => {
                for buffers in self.model.buffer_meshes.iter_mut() {
                    for buffer in &mut buffers.buffers {
                        if buffer.texture_id.map(|id| self.model.texture_map[&id]) == Some(tex) {
                            buffer.tint_val = 0.3;
                        }
                    }
                }
            }
            TreeValue::Thrusters(thruster_selection) => {
                let mut selected_bank = None;
                let mut selected_point = None;
                match thruster_selection {
                    ThrusterTreeValue::Bank(bank) => selected_bank = Some(bank),
                    ThrusterTreeValue::BankPoint(bank, point) => {
                        selected_bank = Some(bank);
                        selected_point = Some(point);
                    }
                    _ => {}
                }

                const COLORS: [[f32; 4]; 3] = [LOLLIPOP_UNSELECTED_COLOR, LOLLIPOP_SELECTED_POINT_COLOR, LOLLIPOP_SELECTED_BANK_COLOR];
                self.lollipops = build_lollipops(
                    &COLORS,
                    display,
                    model.thruster_banks.iter().enumerate().flat_map(|(bank_idx, thruster_bank)| {
                        thruster_bank.glows.iter().enumerate().map(move |(point_idx, thruster_point)| {
                            let position = thruster_point.position;
                            let normal = thruster_point.normal.0 * thruster_point.radius * 2.0;
                            let mut radius = thruster_point.radius;
                            if hover_lollipop == Some(TreeValue::Thrusters(ThrusterTreeValue::BankPoint(bank_idx, point_idx))) {
                                radius = radius * 1.1 + 0.4
                            };
                            let selection = if selected_bank == Some(bank_idx) {
                                if selected_point == Some(point_idx) {
                                    SELECTED_POINT
                                } else {
                                    SELECTED_BANK
                                }
                            } else {
                                UNSELECTED
                            };
                            (position, normal, radius, selection)
                        })
                    }),
                );
            }
            TreeValue::Weapons(weapons_selection) => {
                let mut only_secondaries_displayed = false;
                let mut selected_bank = None;
                let mut selected_point = None;
                let mut selected_weapon_system = None;
                match weapons_selection {
                    WeaponTreeValue::PriBank(bank) => {
                        selected_bank = Some(bank);
                        selected_weapon_system = Some(&model.primary_weps);
                    }
                    WeaponTreeValue::SecBank(bank) => {
                        only_secondaries_displayed = true;
                        selected_bank = Some(bank);
                        selected_weapon_system = Some(&model.secondary_weps);
                    }
                    WeaponTreeValue::PriBankPoint(bank, point) => {
                        selected_bank = Some(bank);
                        selected_point = Some(point);
                        selected_weapon_system = Some(&model.primary_weps);
                    }
                    WeaponTreeValue::SecBankPoint(bank, point) => {
                        only_secondaries_displayed = true;
                        selected_bank = Some(bank);
                        selected_point = Some(point);
                        selected_weapon_system = Some(&model.secondary_weps);
                    }
                    WeaponTreeValue::PriHeader => {
                        selected_weapon_system = Some(&model.primary_weps);
                    }
                    WeaponTreeValue::SecHeader => {
                        only_secondaries_displayed = true;
                        selected_weapon_system = Some(&model.secondary_weps);
                    }
                    _ => {}
                }

                let weapon_system = if let Some(weapon_list) = selected_weapon_system {
                    weapon_list.iter().collect::<Vec<_>>()
                } else {
                    model.primary_weps.iter().chain(&model.secondary_weps).collect()
                };

                let primary_banks = self.model.primary_weps.len();

                const COLORS: [[f32; 4]; 3] = [LOLLIPOP_UNSELECTED_COLOR, LOLLIPOP_SELECTED_POINT_COLOR, LOLLIPOP_SELECTED_BANK_COLOR];
                self.lollipops = build_lollipops(
                    &COLORS,
                    display,
                    weapon_system.iter().enumerate().flat_map(|(bank_idx, weapon_bank)| {
                        weapon_bank.iter().enumerate().map(move |(point_idx, weapon_point)| {
                            let position = weapon_point.position;

                            // we're hovering a secondary if the bank is beyond the number of primary banks (because we're displaying everything and they were chained together)
                            // or we're only displaying secondaries in the first place
                            let hovered = (bank_idx >= primary_banks
                                && hover_lollipop == Some(TreeValue::Weapons(WeaponTreeValue::SecBankPoint(bank_idx - primary_banks, point_idx))))
                                || (only_secondaries_displayed
                                    && hover_lollipop == Some(TreeValue::Weapons(WeaponTreeValue::SecBankPoint(bank_idx, point_idx))))
                                || hover_lollipop == Some(TreeValue::Weapons(WeaponTreeValue::PriBankPoint(bank_idx, point_idx)));

                            let radius = if hovered {
                                model.header.max_radius * 0.06
                            } else {
                                model.header.max_radius * 0.03
                            };

                            let normal = weapon_point.normal.0 * radius * 2.0;
                            let selection = if selected_bank == Some(bank_idx) {
                                if selected_point == Some(point_idx) {
                                    SELECTED_POINT
                                } else {
                                    SELECTED_BANK
                                }
                            } else {
                                UNSELECTED
                            };
                            (position, normal, radius, selection)
                        })
                    }),
                );
            }
            TreeValue::DockingBays(docking_selection) => {
                let selected_bank = if let DockingTreeValue::Bay(num) = docking_selection {
                    Some(num)
                } else {
                    None
                };

                let get_matrix = |pos: Vec3d, dir: NormalVec3, scale| {
                    let mut m = glm::translation::<f32>(&pos.into());
                    m *= dir.0.to_rotation_matrix();
                    m *= glm::scaling(&glm::vec3(scale * 0.5, scale * 0.5, scale * 0.5));
                    m
                };

                const COLORS: [[f32; 4]; 3] = [LOLLIPOP_UNSELECTED_COLOR, LOLLIPOP_SELECTED_POINT_COLOR, LOLLIPOP_SELECTED_BANK_COLOR];
                self.lollipops = build_lollipops(
                    &COLORS,
                    display,
                    model.docking_bays.iter().enumerate().flat_map(|(bay_idx, docking_bay)| {
                        let position = docking_bay.position;
                        let mut radius = self.model.header.max_radius.powf(0.4) / 4.0;
                        if hover_lollipop == Some(TreeValue::DockingBays(DockingTreeValue::Bay(bay_idx))) {
                            radius *= 2.
                        };
                        let fvec = docking_bay.fvec.0 * radius * 2.0;
                        let uvec = docking_bay.uvec.0 * radius * 2.0;
                        // while we're here, add the arrowheads to indicate the directions
                        let (selection1, selection2) = if selected_bank == Some(bay_idx) {
                            self.arrowheads.push(GlArrowhead {
                                color: LOLLIPOP_SELECTED_BANK_COLOR,
                                transform: get_matrix(position + fvec, docking_bay.fvec, radius * 1.5),
                            });
                            self.arrowheads.push(GlArrowhead {
                                color: LOLLIPOP_SELECTED_POINT_COLOR,
                                transform: get_matrix(position + uvec, docking_bay.uvec, radius * 1.5),
                            });
                            (SELECTED_BANK, SELECTED_POINT)
                        } else {
                            self.arrowheads.push(GlArrowhead {
                                color: LOLLIPOP_UNSELECTED_COLOR,
                                transform: get_matrix(position + fvec, docking_bay.fvec, radius * 1.5),
                            });
                            self.arrowheads.push(GlArrowhead {
                                color: LOLLIPOP_UNSELECTED_COLOR,
                                transform: get_matrix(position + uvec, docking_bay.uvec, radius * 1.5),
                            });
                            (UNSELECTED, UNSELECTED)
                        };

                        let lollipop1 = (position, fvec, radius, selection1);
                        let lollipop2 = (position, uvec, 0.0, selection2);
                        vec![lollipop1, lollipop2]
                    }),
                );
            }
            TreeValue::Glows(glow_selection) => {
                let mut selected_bank = None;
                let mut selected_point = None;
                match glow_selection {
                    GlowTreeValue::Bank(bank) => selected_bank = Some(bank),
                    GlowTreeValue::BankPoint(bank, point) => {
                        selected_bank = Some(bank);
                        selected_point = Some(point);
                    }
                    _ => {}
                }

                let elapsed = self.glow_point_sim_start.elapsed().as_millis();

                const COLORS: [[f32; 4]; 3] = [LOLLIPOP_UNSELECTED_COLOR, LOLLIPOP_SELECTED_POINT_COLOR, LOLLIPOP_SELECTED_BANK_COLOR];
                self.lollipops = build_lollipops(
                    &COLORS,
                    display,
                    model.glow_banks.iter().enumerate().flat_map(|(bank_idx, glow_bank)| {
                        let enabled = !self.glow_point_simulation
                            || (glow_bank.on_time + glow_bank.off_time > 0
                                && (elapsed as i128 - glow_bank.disp_time as i128)
                                    .rem_euclid(glow_bank.on_time as i128 + glow_bank.off_time as i128)
                                    < glow_bank.on_time as i128);
                        glow_bank.glow_points.iter().enumerate().map(move |(point_idx, glow_point)| {
                            let position = glow_point.position;
                            let normal = glow_point.normal * glow_point.radius * 2.0;
                            let mut radius = glow_point.radius * if enabled { 1.0 } else { 0.25 };
                            if hover_lollipop == Some(TreeValue::Glows(GlowTreeValue::BankPoint(bank_idx, point_idx))) {
                                radius *= 2.
                            };
                            let selection = if selected_bank == Some(bank_idx) {
                                if selected_point == Some(point_idx) {
                                    SELECTED_POINT
                                } else {
                                    SELECTED_BANK
                                }
                            } else {
                                UNSELECTED
                            };
                            (position, normal, radius, selection)
                        })
                    }),
                );
            }
            TreeValue::SpecialPoints(special_selection) => {
                let mut selected_point = None;
                if let SpecialPointTreeValue::Point(point) = special_selection {
                    selected_point = Some(point);
                }

                const COLORS: [[f32; 4]; 2] = [LOLLIPOP_SELECTED_BANK_COLOR, LOLLIPOP_SELECTED_POINT_COLOR];
                self.lollipops = build_lollipops(
                    &COLORS,
                    display,
                    model.special_points.iter().enumerate().map(|(point_idx, special_point)| {
                        let position = special_point.position;
                        let normal = Default::default(); // 0 vec
                        let mut radius = special_point.radius;
                        if hover_lollipop == Some(TreeValue::SpecialPoints(SpecialPointTreeValue::Point(point_idx))) {
                            radius = radius * 1.1 + 0.4
                        };
                        let selection = if selected_point == Some(point_idx) { SELECTED_POINT } else { UNSELECTED };
                        (position, normal, radius, selection)
                    }),
                );
            }
            TreeValue::Turrets(turret_selection) => {
                let mut selected_turret = None;
                let mut selected_point = None;
                match turret_selection {
                    TurretTreeValue::Turret(turret) => selected_turret = Some(turret),
                    TurretTreeValue::TurretPoint(turret, point) => {
                        selected_turret = Some(turret);
                        selected_point = Some(point);
                    }
                    _ => {}
                }

                let size = 0.007 * model.header.max_radius;

                const COLORS: [[f32; 4]; 3] = [LOLLIPOP_UNSELECTED_COLOR, LOLLIPOP_SELECTED_POINT_COLOR, LOLLIPOP_SELECTED_BANK_COLOR];
                let preview = self.skin_preview.as_ref().filter(|preview| preview.enabled);
                self.lollipops = build_lollipops(
                    &COLORS,
                    display,
                    model.turrets.iter().enumerate().flat_map(|(turret_idx, turret)| {
                        turret.fire_points.iter().enumerate().map(move |(point_idx, fire_point)| {
                            let position = preview.map_or_else(
                                || *fire_point + model.get_total_submodel_offset(turret.gun_model),
                                |preview| preview.evaluator.transform_submodel_point(turret.gun_model, *fire_point),
                            );
                            let normal = preview.map_or(turret.normal.0, |preview| preview.evaluator.transform_submodel_vector(turret.gun_model, turret.normal.0)) * size * 2.0;
                            let radius = if hover_lollipop == Some(TreeValue::Turrets(TurretTreeValue::TurretPoint(turret_idx, point_idx))) {
                                size * 2.
                            } else {
                                size
                            };

                            let selection = if selected_turret == Some(turret_idx) {
                                if selected_point == Some(point_idx) {
                                    SELECTED_POINT
                                } else {
                                    SELECTED_BANK
                                }
                            } else {
                                UNSELECTED
                            };
                            (position, normal, radius, selection)
                        })
                    }),
                );
            }
            TreeValue::Paths(path_selection) => {
                let mut selected_path = None;
                let mut selected_point = None;
                match path_selection {
                    PathTreeValue::Path(path) => selected_path = Some(path),
                    PathTreeValue::PathPoint(path, point) => {
                        selected_path = Some(path);
                        selected_point = Some(point);
                    }
                    _ => {}
                }

                const COLORS: [[f32; 4]; 3] = [
                    LOLLIPOP_UNSELECTED_PATH_COLOR,
                    LOLLIPOP_SELECTED_PATH_POINT_COLOR,
                    LOLLIPOP_SELECTED_PATH_COLOR,
                ];
                self.lollipops = build_lollipops(
                    &COLORS,
                    display,
                    model.paths.iter().enumerate().flat_map(|(path_idx, path)| {
                        path.points.iter().enumerate().map(move |(point_idx, path_point)| {
                            let position = path_point.position;
                            let mut radius = path_point.radius;
                            if hover_lollipop == Some(TreeValue::Paths(PathTreeValue::PathPoint(path_idx, point_idx))) {
                                radius = radius * 1.1 + 0.4
                            };
                            let normal = {
                                if point_idx != path.points.len() - 1 {
                                    path.points[point_idx + 1].position - path_point.position
                                } else {
                                    Default::default()
                                }
                            };
                            let selection = if selected_path == Some(path_idx) {
                                if selected_point == Some(point_idx) {
                                    SELECTED_POINT
                                } else {
                                    SELECTED_BANK
                                }
                            } else {
                                UNSELECTED
                            };
                            (position, normal, radius, selection)
                        })
                    }),
                );
            }
            TreeValue::EyePoints(eye_selection) => {
                let mut selected_eye = None;
                if let EyeTreeValue::EyePoint(point) = eye_selection {
                    selected_eye = Some(point)
                }

                let size = 0.007 * model.header.max_radius;
                const COLORS: [[f32; 4]; 2] = [LOLLIPOP_SELECTED_BANK_COLOR, LOLLIPOP_SELECTED_POINT_COLOR];
                self.lollipops = build_lollipops(
                    &COLORS,
                    display,
                    model.eye_points.iter().enumerate().map(|(eye_idx, eye_point)| {
                        let position = eye_point.position;
                        let normal = eye_point.normal.0 * size * 2.0;
                        let radius = if hover_lollipop == Some(TreeValue::EyePoints(EyeTreeValue::EyePoint(eye_idx))) {
                            size * 2.
                        } else {
                            size
                        };

                        let selection = if selected_eye == Some(eye_idx) { SELECTED_POINT } else { UNSELECTED };
                        (position, normal, radius, selection)
                    }),
                );
            }
            TreeValue::VisualCenter => {
                let size = if hover_lollipop == Some(TreeValue::VisualCenter) {
                    0.04 * model.header.max_radius
                } else {
                    0.02 * model.header.max_radius
                };

                let mut lollipop_origin = GlLollipopsBuilder::new(LOLLIPOP_SELECTED_BANK_COLOR);
                lollipop_origin.push(Vec3d::ZERO, Vec3d::ZERO, size);
                let lollipop_origin = lollipop_origin.finish(display);

                let mut lollipop_visual_center = GlLollipopsBuilder::new(LOLLIPOP_SELECTED_POINT_COLOR);
                lollipop_visual_center.push(model.visual_center, Vec3d::ZERO, size);
                let lollipop_visual_center = lollipop_visual_center.finish(display);

                self.lollipops = vec![lollipop_origin, lollipop_visual_center];
            }
            _ => {}
        }

        if self.show_bones && !model.skin.is_empty() {
            let preview = self.skin_preview.as_ref().filter(|preview| preview.enabled);
            let mut bones = GlLollipopsBuilder::new([0.2, 0.7, 1.0, 1.0]);
            let radius = (model.header.max_radius * 0.003).max(0.002);
            for (_, parent_position, bone_position) in skin_bone_segments(model, preview) {
                bones.push(parent_position, bone_position - parent_position, radius);
            }
            self.lollipops.push(bones.finish(display));
        }

        self.ui_state.viewport_3d_dirty = false;
    }
}

fn skin_bone_segments(model: &pof::Model, preview: Option<&SkinPreviewState>) -> Vec<(SubmodelId, Vec3d, Vec3d)> {
    let skin_bones = model.skin_bones();
    model
        .submodels
        .iter()
        .filter(|submodel| skin_bones.contains(&submodel.id))
        .filter_map(|bone| {
            let parent = bone.parent?;
            let parent_position = preview.map_or_else(
                || model.get_total_submodel_offset(parent),
                |preview| preview.evaluator.transform_submodel_point(parent, Vec3d::ZERO),
            );
            let bone_position = preview.map_or_else(
                || model.get_total_submodel_offset(bone.id),
                |preview| preview.evaluator.transform_submodel_point(bone.id, Vec3d::ZERO),
            );
            Some((bone.id, parent_position, bone_position))
        })
        .collect()
}

fn closest_approach(line_a: Vec3d, line_b: Vec3d, point: Vec3d) -> Vec3d {
    let a2p = point - line_a;
    let a2b = line_b - line_a;

    let a2b_2 = a2b.magnitude_squared();
    let dot = a2p.dot(&a2b);

    let t = (dot) / (a2b_2);

    (a2b * t) + line_a
}

fn line_segment_distance(line_a: Vec3d, line_b: Vec3d, segment_a: Vec3d, segment_b: Vec3d) -> f32 {
    let axis = segment_b - segment_a;
    let ray = line_b - line_a;
    // Viewport resize can briefly collapse the pick ray; measure point-to-segment instead of producing NaN.
    if ray.magnitude_squared() <= f32::EPSILON {
        if axis.magnitude_squared() <= f32::EPSILON {
            return (line_a - segment_a).magnitude();
        }
        let s = (line_a - segment_a).dot(&axis) / axis.magnitude_squared();
        return (line_a - (segment_a + axis * s.clamp(0.0, 1.0))).magnitude();
    }
    if axis.magnitude_squared() <= f32::EPSILON {
        return (closest_approach(line_a, line_b, segment_a) - segment_a).magnitude();
    }
    let s = axis_ray_param(segment_a, axis, line_a, line_b).unwrap_or(0.0).clamp(0.0, 1.0);
    let point = segment_a + axis * s;
    (closest_approach(line_a, line_b, point) - point).magnitude()
}

fn pick_vertices<'a>(bind: &'a [Vec3d], deformed: Option<&'a [Vec3d]>) -> &'a [Vec3d] {
    deformed.unwrap_or(bind)
}

/// Möller–Trumbore ray/triangle intersection; returns the ray parameter t if the ray hits
fn ray_triangle_intersect(origin: Vec3d, dir: Vec3d, v0: Vec3d, v1: Vec3d, v2: Vec3d) -> Option<f32> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let p = dir.cross(&e2);
    let det = e1.dot(&p);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = origin - v0;
    let u = s.dot(&p) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(&e1);
    let v = dir.dot(&q) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(&q) * inv_det;
    (t > 0.0).then_some(t)
}

/// the parameter s of the point on the line `center + s * axis` closest to the line through `ray_a`/`ray_b`,
/// or None if the two lines are (near) parallel
fn axis_ray_param(center: Vec3d, axis: Vec3d, ray_a: Vec3d, ray_b: Vec3d) -> Option<f32> {
    let dir = ray_b - ray_a;
    let w = center - ray_a;
    let a = axis.magnitude_squared();
    let b = axis.dot(&dir);
    let c = dir.magnitude_squared();
    let d = axis.dot(&w);
    let e = dir.dot(&w);
    let denom = a * c - b * b;
    if denom.abs() < 1e-12 * a * c {
        return None;
    }
    Some((b * e - c * d) / denom)
}

/// where the line through `ray_a`/`ray_b` hits the plane through `center` with normal `normal`,
/// or None if they're (near) parallel
fn ray_plane_intersect(center: Vec3d, normal: Vec3d, ray_a: Vec3d, ray_b: Vec3d) -> Option<Vec3d> {
    let dir = ray_b - ray_a;
    let denom = dir.dot(&normal);
    if denom.abs() < 1e-9 * dir.magnitude() {
        return None;
    }
    let t = (center - ray_a).dot(&normal) / denom;
    Some(ray_a + dir * t)
}

/// scaling by `factor` along the unit axis `axis`: I + (factor - 1) * axis * axisᵀ
fn axis_scaling(axis: Vec3d, factor: f32) -> TMat4<f32> {
    let mut mat = glm::identity::<f32, 4>();
    let f = factor - 1.0;
    let axis = [axis.x, axis.y, axis.z];
    for row in 0..3 {
        for col in 0..3 {
            mat[(row, col)] += f * axis[row] * axis[col];
        }
    }
    mat
}

/// the gizmo mode that actually applies to a target: points have no orientation in POF,
/// so they only ever translate
fn effective_gizmo_mode(mode: GizmoMode, target: GizmoTarget) -> GizmoMode {
    match target {
        GizmoTarget::Submodel(_) => mode,
        GizmoTarget::Point(_) => GizmoMode::Translate,
    }
}

/// the gizmo's world-space center for a target, matching where the viewport draws it
fn gizmo_center(model: &mut Model, target: GizmoTarget) -> Vec3d {
    match target {
        GizmoTarget::Submodel(id) => model.get_total_submodel_offset(id),
        GizmoTarget::Point(tree_val) => {
            let mut pos = *tree_val.get_position_ref(model).unwrap();
            // turret fire points are stored relative to their gun submodel
            if let TreeValue::Turrets(TurretTreeValue::TurretPoint(i, _)) = tree_val {
                pos += model.get_total_submodel_offset(model.turrets[i].gun_model);
            }
            pos
        }
    }
}

/// moves a gizmo target by a world-space delta
fn apply_gizmo_translation(model: &mut Model, target: GizmoTarget, delta: Vec3d) {
    match target {
        GizmoTarget::Submodel(id) => model.submodels[id].offset += delta,
        GizmoTarget::Point(tree_val) => *tree_val.get_position_ref(model).unwrap() += delta,
    }
}

/// the gizmo's world-space axes. World basis is the identity; Local basis (submodels only) is the
/// submodel's accumulated staged rotation with scale removed (orthonormalized). The POF hierarchy
/// itself stores translations only, so no parent rotations are involved.
fn gizmo_axes(model: &Model, target: GizmoTarget, local: bool) -> [Vec3d; 3] {
    let world = [Vec3d::new(1.0, 0.0, 0.0), Vec3d::new(0.0, 1.0, 0.0), Vec3d::new(0.0, 0.0, 1.0)];
    let id = match target {
        GizmoTarget::Submodel(id) if local => id,
        _ => return world,
    };
    let mat = &model.submodel_transform_matrix[id];
    let col = |i| Vec3d::new(mat[(0, i)], mat[(1, i)], mat[(2, i)]);
    // Gram-Schmidt, falling back to the world basis if the staged matrix is degenerate
    let x = col(0);
    if x.magnitude() < 1e-6 {
        return world;
    }
    let x = x.normalize();
    let y = col(1) - x * col(1).dot(&x);
    if y.magnitude() < 1e-6 {
        return world;
    }
    let y = y.normalize();
    let z = x.cross(&y);
    // preserve the basis' handedness so Local axes match the displayed (possibly mirrored) mesh
    let z = if col(2).dot(&z) < 0.0 { -z } else { z };
    [x, y, z]
}

/// applies a world-space linear transform (about the submodel's origin) to a submodel's staged
/// matrix by conjugating it into the mesh-local frame, propagating through `transform_submodel`.
/// Returns false (doing nothing) if the staged matrix is singular.
fn apply_world_transform(model: &mut Model, id: SubmodelId, world_mat: &TMat4<f32>) -> bool {
    let staged = model.submodel_transform_matrix[id];
    match staged.try_inverse() {
        Some(inv) => {
            transform_submodel(model, id, &(inv * world_mat * staged), false);
            true
        }
        None => false,
    }
}

const LOLLIPOP_UNSELECTED_COLOR: [f32; 4] = [0.3, 0.3, 0.3, 0.15];
const LOLLIPOP_SELECTED_BANK_COLOR: [f32; 4] = [0.15, 0.15, 1.0, 0.15];
const LOLLIPOP_SELECTED_POINT_COLOR: [f32; 4] = [1.0, 0.15, 0.15, 0.15];

const UVEC_COLOR: [f32; 4] = [0.15, 0.15, 1.0, 0.15];
const FVEC_COLOR: [f32; 4] = [0.15, 1.0, 0.15, 0.15];

/// gizmo handle colors for the X/Y/Z axes
const GIZMO_AXIS_COLORS: [[f32; 4]; 3] = [[0.9, 0.2, 0.2, 1.0], [0.2, 0.9, 0.2, 1.0], [0.25, 0.4, 1.0, 1.0]];
/// hovered/dragged gizmo handle highlight
const GIZMO_HOVER_COLOR: [f32; 4] = [1.0, 1.0, 0.2, 1.0];

const LOLLIPOP_UNSELECTED_PATH_COLOR: [f32; 4] = [0.3, 0.3, 0.3, 0.005];
const LOLLIPOP_SELECTED_PATH_COLOR: [f32; 4] = [0.15, 0.15, 1.0, 0.05];
const LOLLIPOP_SELECTED_PATH_POINT_COLOR: [f32; 4] = [1.0, 0.15, 0.15, 0.1];

struct Graphics {
    circle_verts: VertexBuffer<Vertex>,
    circle_indices: IndexBuffer<u16>,
    square_verts: VertexBuffer<Vertex>,
    square_indices: IndexBuffer<u16>,
    box_verts: VertexBuffer<Vertex>,
    box_indices: IndexBuffer<u16>,
    icosphere_verts: VertexBuffer<Vertex>,
    icosphere_indices: IndexBuffer<u16>,
    arrowhead_verts: VertexBuffer<Vertex>,
    arrowhead_indices: IndexBuffer<u16>,
    frustum_verts: VertexBuffer<Vertex>,

    default_material_draw_params: glium::DrawParameters<'static>,
    arrowhead_params: glium::DrawParameters<'static>,
    arrowhead_rev_depth_params: glium::DrawParameters<'static>,
    shield_draw_params: glium::DrawParameters<'static>,
    wireframe_params: glium::DrawParameters<'static>,
    lollipop_params: glium::DrawParameters<'static>,
    lollipop_stick_params: glium::DrawParameters<'static>,
    lollipop_rev_depth_params: glium::DrawParameters<'static>,
    drag_axis_params: glium::DrawParameters<'static>,
    orient_billboards_params: glium::DrawParameters<'static>,
    /// f, b, l, r, u, d
    orient_billboards: [SrgbTexture2d; 6],

    default_material_shader: glium::Program,
    heat_material_shader: glium::Program,
    textured_material_shader: glium::Program,
    flat_textured_material_shader: glium::Program,
    shield_shader: glium::Program,
    wireframe_shader: glium::Program,
    lollipop_stick_shader: glium::Program,
    lollipop_shader: glium::Program,
    arrowhead_shader: glium::Program,
    fov_shader: glium::Program,
}
impl Graphics {
    fn init(display: &Display<WindowSurface>) -> Self {
        fn load_img(display: &Display<WindowSurface>, bytes: &[u8]) -> SrgbTexture2d {
            let image = image::load(Cursor::new(bytes), image::ImageFormat::Png).unwrap().to_rgba8();
            let image_dimensions = image.dimensions();
            let image_raw = image.into_raw();
            SrgbTexture2d::new(display, glium::texture::RawImage2d::from_raw_rgba(image_raw, image_dimensions)).unwrap()
        }

        macro_rules! shader {
            ($vert_shader:expr, $frag_shader:expr) => {
                glium::program::Program::new(
                    display,
                    glium::program::ProgramCreationInput::SourceCode {
                        vertex_shader: $vert_shader,
                        tessellation_control_shader: None,
                        tessellation_evaluation_shader: None,
                        geometry_shader: None,
                        fragment_shader: $frag_shader,
                        transform_feedback_varyings: None,
                        outputs_srgb: false,
                        uses_point_size: false,
                    },
                )
                .unwrap()
            };
        }

        Graphics {
            circle_verts: glium::VertexBuffer::new(display, &*primitives::CIRCLE_VERTS).unwrap(),
            circle_indices: glium::IndexBuffer::new(display, glium::index::PrimitiveType::LineLoop, &primitives::CIRCLE_INDICES).unwrap(),
            square_verts: glium::VertexBuffer::new(display, &primitives::SQUARE_VERTS).unwrap(),
            square_indices: glium::IndexBuffer::new(display, glium::index::PrimitiveType::TrianglesList, &primitives::SQUARE_INDICES).unwrap(),
            box_verts: glium::VertexBuffer::new(display, &primitives::BOX_VERTS).unwrap(),
            box_indices: glium::IndexBuffer::new(display, glium::index::PrimitiveType::LinesList, &primitives::BOX_INDICES).unwrap(),
            icosphere_verts: glium::VertexBuffer::new(display, &primitives::SPHERE_VERTS).unwrap(),
            icosphere_indices: glium::IndexBuffer::new(display, glium::index::PrimitiveType::TrianglesList, &primitives::SPHERE_INDICES).unwrap(),
            arrowhead_verts: glium::VertexBuffer::new(display, &primitives::ARROWHEAD_VERTS).unwrap(),
            arrowhead_indices: glium::IndexBuffer::new(display, glium::index::PrimitiveType::TrianglesList, &primitives::ARROWHEAD_INDICES).unwrap(),
            frustum_verts: glium::VertexBuffer::new(display, &primitives::FRUSTUM_VERTS).unwrap(),
            default_material_draw_params: glium::DrawParameters {
                depth: glium::Depth {
                    test: glium::draw_parameters::DepthTest::IfLess,
                    write: true,
                    ..Default::default()
                },
                line_width: Some(1.0),
                backface_culling: glium::draw_parameters::BackfaceCullingMode::CullCounterClockwise,
                ..Default::default()
            },
            arrowhead_params: glium::DrawParameters {
                depth: glium::Depth {
                    test: glium::draw_parameters::DepthTest::IfLess,
                    write: false,
                    ..Default::default()
                },
                backface_culling: glium::draw_parameters::BackfaceCullingMode::CullCounterClockwise,
                ..Default::default()
            },
            arrowhead_rev_depth_params: glium::DrawParameters {
                depth: glium::Depth {
                    test: glium::draw_parameters::DepthTest::IfMore,
                    write: false,
                    ..Default::default()
                },
                backface_culling: glium::draw_parameters::BackfaceCullingMode::CullCounterClockwise,
                ..Default::default()
            },
            shield_draw_params: glium::DrawParameters {
                depth: glium::Depth {
                    test: glium::draw_parameters::DepthTest::IfLess,
                    write: true,
                    ..Default::default()
                },
                blend: glium::Blend::alpha_blending(),
                backface_culling: glium::draw_parameters::BackfaceCullingMode::CullCounterClockwise,
                ..Default::default()
            },
            wireframe_params: glium::DrawParameters {
                depth: glium::Depth {
                    test: glium::draw_parameters::DepthTest::Overwrite,
                    ..Default::default()
                },
                line_width: Some(1.0),
                backface_culling: glium::draw_parameters::BackfaceCullingMode::CullingDisabled,
                ..Default::default()
            },
            lollipop_params: glium::DrawParameters {
                depth: glium::Depth {
                    test: glium::draw_parameters::DepthTest::IfLess,
                    ..Default::default()
                },
                blend: ADDITIVE_BLEND,
                backface_culling: glium::draw_parameters::BackfaceCullingMode::CullingDisabled,
                ..Default::default()
            },
            lollipop_stick_params: glium::DrawParameters {
                depth: glium::Depth {
                    test: glium::draw_parameters::DepthTest::Overwrite,
                    write: false,
                    ..Default::default()
                },
                line_width: Some(1.0),
                backface_culling: glium::draw_parameters::BackfaceCullingMode::CullingDisabled,
                ..Default::default()
            },
            lollipop_rev_depth_params: glium::DrawParameters {
                depth: glium::Depth {
                    test: glium::draw_parameters::DepthTest::IfMore,
                    ..Default::default()
                },
                blend: ADDITIVE_BLEND,
                ..Default::default()
            },
            drag_axis_params: glium::DrawParameters {
                depth: glium::Depth {
                    test: glium::draw_parameters::DepthTest::IfLess,
                    write: false,
                    ..Default::default()
                },
                line_width: Some(1.0),
                ..Default::default()
            },
            orient_billboards_params: glium::DrawParameters {
                depth: glium::Depth {
                    test: glium::draw_parameters::DepthTest::IfLess,
                    write: false,
                    ..Default::default()
                },
                backface_culling: glium::draw_parameters::BackfaceCullingMode::CullCounterClockwise,
                ..Default::default()
            },
            orient_billboards: [
                load_img(display, include_bytes!("zforward.png")),
                load_img(display, include_bytes!("zbackward.png")),
                load_img(display, include_bytes!("xleft.png")),
                load_img(display, include_bytes!("xright.png")),
                load_img(display, include_bytes!("yup.png")),
                load_img(display, include_bytes!("ydown.png")),
            ],
            default_material_shader: shader!(DEFAULT_VERTEX_SHADER, DEFAULT_MAT_FRAGMENT_SHADER),
            heat_material_shader: shader!(HEAT_VERTEX_SHADER, HEAT_FRAGMENT_SHADER),
            textured_material_shader: shader!(DEFAULT_VERTEX_SHADER, TEXTURED_FRAGMENT_SHADER),
            flat_textured_material_shader: shader!(NO_NORMS_VERTEX_SHADER, FLAT_TEXTURED_FRAGMENT_SHADER),
            shield_shader: shader!(DEFAULT_VERTEX_SHADER, SHIELD_FRAGMENT_SHADER),
            wireframe_shader: shader!(NO_NORMS_VERTEX_SHADER, WIRE_FRAGMENT_SHADER),
            lollipop_stick_shader: shader!(NO_NORMS_VERTEX_SHADER, LOLLIPOP_STICK_FRAGMENT_SHADER),
            lollipop_shader: shader!(LOLLIPOP_VERTEX_SHADER, LOLLIPOP_FRAGMENT_SHADER),
            arrowhead_shader: shader!(NO_NORMS_VERTEX_SHADER, LOLLIPOP_FRAGMENT_SHADER),
            fov_shader: shader!(FOV_VERTEX_SHADER, LOLLIPOP_STICK_FRAGMENT_SHADER),
        }
    }
}

const DEFAULT_VERTEX_SHADER: &str = r#"
#version 140

in vec3 position;
in vec3 normal;
in vec2 uv;

out vec2 v_uv;
out vec3 v_normal;

uniform mat4 vert_matrix;
uniform mat3 norm_matrix;

void main() {
    v_uv = uv;
    v_normal = norm_matrix * normal;
    gl_Position = vert_matrix * vec4(position, 1.0);
}
"#;

const HEAT_VERTEX_SHADER: &str = r#"
#version 140

in vec3 position;
in vec3 normal;
in float heat;

out vec3 v_normal;
out float v_heat;

uniform mat4 vert_matrix;
uniform mat3 norm_matrix;

void main() {
    v_normal = norm_matrix * normal;
    v_heat = heat;
    gl_Position = vert_matrix * vec4(position, 1.0);
}
"#;

const HEAT_FRAGMENT_SHADER: &str = r#"
#version 140

in vec3 v_normal;
in float v_heat;
out vec4 color;
uniform vec3 u_light;

void main() {
    float brightness = 0.35 + 0.65 * max(dot(normalize(v_normal), normalize(u_light)), 0.0);
    vec3 cold = vec3(0.05, 0.1, 1.0);
    vec3 hot = vec3(1.0, 0.05, 0.0);
    color = vec4(mix(cold, hot, clamp(v_heat, 0.0, 1.0)) * brightness, 1.0);
}
"#;

const FOV_VERTEX_SHADER: &str = r#"
#version 140

in vec3 position;

uniform mat4 vert_matrix;
uniform vec3 world_offset;
uniform float scale;
uniform float fov;
uniform float max_fov;
uniform float base_fov;

void main() {
    float theta = fov + (max_fov - fov) * position.y;
    float phi = base_fov * position.x;
    vec3 pos = vec3(sin(theta) * sin(phi), cos(theta), sin(theta) * cos(phi)) * position.z;
    gl_Position = vert_matrix * vec4(pos * scale, 1.0);
}
"#;

const NO_NORMS_VERTEX_SHADER: &str = r#"
#version 140

in vec3 position;
in vec2 uv;

uniform mat4 vert_matrix;

out vec2 v_uv;

void main() {
    v_uv = uv;
    gl_Position = vert_matrix * vec4(position, 1.0);
}
"#;

const FLAT_TEXTURED_FRAGMENT_SHADER: &str = r#"
#version 140

in vec2 v_uv;

out vec4 color;

uniform sampler2D tex;

void main() {
    vec4 tex_color = texture(tex, v_uv);

    color = tex_color;
}
"#;

const TEXTURED_FRAGMENT_SHADER: &str = r#"
#version 140

in vec3 v_normal;
in vec2 v_uv;

out vec4 color;

uniform vec3 u_light;
uniform vec3 dark_color;
uniform vec3 light_color;
uniform vec3 tint_color;
uniform float tint_val;
uniform sampler2D tex;

void main() {
    float brightness = dot(normalize(v_normal), normalize(u_light));
    brightness = 0.3 + 0.7 * brightness;
    brightness = clamp(brightness, 0.0, 1.0);
    brightness = pow(brightness, 2.5);

    vec4 tex_color = texture(tex, v_uv);
    vec3 untinted_color = mix(dark_color * tex_color.xyz, light_color * tex_color.xyz, brightness);

    color = vec4(mix(untinted_color, tint_color, tint_val), 0.5);
}
"#;

const DEFAULT_MAT_FRAGMENT_SHADER: &str = r#"
#version 140

in vec3 v_normal;

out vec4 color;

uniform vec3 u_light;
uniform vec3 dark_color;
uniform vec3 light_color;
uniform vec3 tint_color;
uniform float tint_val;

void main() {
    float brightness = dot(normalize(v_normal), normalize(u_light));
    brightness = 0.3 + 0.7 * brightness;
    brightness = clamp(brightness, 0.0, 1.0);
    brightness = pow(brightness, 2.5);

    vec3 untinted_color = mix(dark_color, light_color, brightness);

    color = vec4(mix(untinted_color, tint_color, tint_val), 0.5);
}
"#;

const SHIELD_FRAGMENT_SHADER: &str = r#"
#version 140

in vec3 v_normal;

out vec4 color;

uniform vec3 u_light;
uniform vec3 dark_color;
uniform vec3 light_color;
uniform vec3 tint_color;
uniform float tint_val;

void main() {
    float brightness = dot(normalize(v_normal), normalize(u_light));
    brightness = 0.3 + 0.7 * brightness;
    brightness = clamp(brightness, 0.0, 1.0);
    brightness = pow(brightness, 2.5);

    vec3 untinted_color = mix(dark_color, light_color, brightness);

    color = vec4(mix(untinted_color, tint_color, tint_val), 0.5);
}
"#;

const LOLLIPOP_VERTEX_SHADER: &str = r#"
#version 140

in mat4 world_matrix;
in vec3 position;

uniform mat4 vert_matrix;

void main() {
    gl_Position = vert_matrix * world_matrix * vec4(position, 1.0);
}
"#;

const WIRE_FRAGMENT_SHADER: &str = r#"
#version 140

out vec4 color;

void main() {
    color = vec4(1.0, 1.0, 1.0, 1.0);
}
"#;

const LOLLIPOP_STICK_FRAGMENT_SHADER: &str = r#"
#version 140

out vec4 color;

uniform vec4 lollipop_color;

void main() {
    color = vec4(lollipop_color.xyz * 0.5, 1.0);
}
"#;

const LOLLIPOP_FRAGMENT_SHADER: &str = r#"
#version 140

out vec4 color;

uniform vec4 lollipop_color;

void main() {
    color = lollipop_color;
}
"#;

#[cfg(test)]
mod gizmo_tests {
    use super::*;

    fn assert_close(a: Vec3d, b: Vec3d) {
        assert!((a - b).magnitude() < 1e-4, "{:?} != {:?}", a, b);
    }

    #[test]
    fn gizmo_math() {
        // closest point on the X axis to a +Z ray passing through (5, 5, z) is at s = 5
        let s = axis_ray_param(Vec3d::ZERO, Vec3d::new(1.0, 0.0, 0.0), Vec3d::new(5.0, 5.0, -10.0), Vec3d::new(5.0, 5.0, 10.0)).unwrap();
        assert!((s - 5.0).abs() < 1e-4);
        // parallel lines have no unique closest point
        assert!(axis_ray_param(Vec3d::ZERO, Vec3d::new(0.0, 0.0, 1.0), Vec3d::new(5.0, 5.0, -10.0), Vec3d::new(5.0, 5.0, 10.0)).is_none());

        // bone picking measures against the finite rendered segment, not its infinite axis
        assert!(line_segment_distance(
            Vec3d::new(0.5, 0.01, -1.0),
            Vec3d::new(0.5, 0.01, 1.0),
            Vec3d::ZERO,
            Vec3d::new(1.0, 0.0, 0.0),
        ) < 0.02);
        assert!(line_segment_distance(
            Vec3d::new(2.0, 0.0, -1.0),
            Vec3d::new(2.0, 0.0, 1.0),
            Vec3d::ZERO,
            Vec3d::new(1.0, 0.0, 0.0),
        ) > 0.9);
        // Collapsed joints are rendered as points and remain selectable.
        assert!(line_segment_distance(
            Vec3d::new(0.0, 0.01, -1.0),
            Vec3d::new(0.0, 0.01, 1.0),
            Vec3d::ZERO,
            Vec3d::ZERO,
        ) < 0.02);
        // A collapsed mouse ray can occur while the viewport is being resized.
        let distance = line_segment_distance(
            Vec3d::new(0.5, 0.01, 0.0),
            Vec3d::new(0.5, 0.01, 0.0),
            Vec3d::ZERO,
            Vec3d::new(1.0, 0.0, 0.0),
        );
        assert!(distance.is_finite() && (distance - 0.01).abs() < 0.0001);

        // ray through the plane z = 3 hits at the expected point
        let hit = ray_plane_intersect(Vec3d::new(0.0, 0.0, 3.0), Vec3d::new(0.0, 0.0, 1.0), Vec3d::new(1.0, 2.0, -10.0), Vec3d::new(1.0, 2.0, 10.0))
            .unwrap();
        assert_close(hit, Vec3d::new(1.0, 2.0, 3.0));

        // scaling by 2 along a diagonal axis only stretches the component along that axis
        let mat = axis_scaling(Vec3d::new(1.0, 1.0, 0.0).normalize(), 3.0);
        assert_close(&mat * Vec3d::new(1.0, 0.0, 0.0), Vec3d::new(2.0, 1.0, 0.0));
        // scaling along X leaves Y/Z alone
        let mat = axis_scaling(Vec3d::new(1.0, 0.0, 0.0), 2.0);
        assert_close(&mat * Vec3d::new(1.0, 1.0, 1.0), Vec3d::new(2.0, 1.0, 1.0));

        // a scale drag's total factor times its accumulated inverse steps returns to identity:
        // apply 2.0 then step to total 0.5 (step 0.25), then invert the accumulated matrix
        let axis = Vec3d::new(0.0, 1.0, 0.0);
        let accum = axis_scaling(axis, 0.25) * axis_scaling(axis, 2.0);
        let round_trip = accum.try_inverse().unwrap() * accum;
        assert!((round_trip - glm::identity::<f32, 4>()).abs().max() < 1e-4);
    }

    #[test]
    fn posed_mesh_picking_uses_deformed_vertices() {
        let bind = [Vec3d::ZERO];
        let deformed = [Vec3d::new(1.0, 2.0, 3.0)];
        assert_eq!(pick_vertices(&bind, Some(&deformed)), &deformed);
    }
}
