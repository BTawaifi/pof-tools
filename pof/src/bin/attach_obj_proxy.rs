//! Attach a watertight OBJ as an invisible, bone-local collision proxy.
use pof::{BspData, NormalId, Parser, PolyVertex, Polygon, Submodel, SubmodelId, TextureId, Vec3d, Version, VertexId};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, OpenOptions},
    io::{Cursor, Write},
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, String>;
const MAX_FILE: u64 = 128 * 1024 * 1024;
const MAX_PROXY_TRIS: usize = 16_384;
const EXACT_PAIR_MAX_TRIANGLES: usize = 512;
const EXACT_PAIR_MAX_POINTS: usize = 2048;
fn err<T>(s: impl Into<String>) -> Result<T> {
    Err(s.into())
}
fn finite(s: &str) -> Result<f32> {
    let f = s.parse::<f32>().map_err(|_| format!("invalid coordinate {}", s))?;
    if !f.is_finite() || f.abs() > 1_000_000.0 {
        return err("coordinates must be finite and <= 1e6 units in magnitude");
    }
    Ok(f)
}
fn file(path: &Path) -> Result<Vec<u8>> {
    let info = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !info.is_file() || info.len() > MAX_FILE {
        return err("input must be a regular file no larger than 128 MiB");
    }
    fs::read(path).map_err(|e| e.to_string())
}
fn obj(src: &[u8]) -> Result<(Vec<Vec3d>, Vec<[u32; 3]>)> {
    let mut verts = vec![];
    let mut tris = vec![];
    let mut pos = BTreeSet::new();
    for (index, line) in std::str::from_utf8(src).map_err(|e| e.to_string())?.lines().enumerate() {
        let line = line.split('#').next().unwrap();
        let mut w = line.split_whitespace();
        let Some(key) = w.next() else { continue };
        let result: Result<()> = (|| {
            match key {
                "v" => {
                    let vals = w.map(finite).collect::<Result<Vec<_>>>()?;
                    if vals.len() != 3 {
                        return err("position must have exactly three coordinates");
                    }
                    let bits = vals.iter().map(|x| if *x == 0.0 { 0 } else { x.to_bits() }).collect::<Vec<_>>();
                    if !pos.insert(bits) {
                        return err("coincident vertex: weld the OBJ before exporting");
                    }
                    verts.push(Vec3d::new(vals[0], vals[1], vals[2]));
                    if verts.len() > MAX_PROXY_TRIS * 3 {
                        return err("too many vertices");
                    }
                }
                "f" => {
                    let v = w
                        .map(|z| {
                            let idx = z
                                .split('/')
                                .next()
                                .unwrap()
                                .parse::<u32>()
                                .map_err(|_| "faces must use positive vertex indices".to_string())?;
                            if idx == 0 || idx as usize > verts.len() {
                                return err("face index is not a preceding vertex");
                            }
                            Ok(idx - 1)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    if v.len() != 3 || v[0] == v[1] || v[1] == v[2] || v[0] == v[2] {
                        return err("face must be a triangle with three different vertices");
                    }
                    let [a, b, c] = [verts[v[0] as usize], verts[v[1] as usize], verts[v[2] as usize]];
                    if (b - a).cross(&(c - a)).magnitude_squared() <= 1e-16 {
                        return err("degenerate triangle");
                    }
                    tris.push([v[0], v[1], v[2]]);
                    if tris.len() > MAX_PROXY_TRIS {
                        return err("too many triangles");
                    }
                }
                "vn" | "vt" | "o" | "g" | "s" | "usemtl" | "mtllib" => {}
                _ => return err(format!("unsupported OBJ record {key}")),
            }
            Ok(())
        })();
        result.map_err(|e| format!("OBJ line {}: {e}", index + 1))?;
    }
    if verts.len() < 4 || tris.len() < 4 {
        return err("not enough geometry for a solid");
    }
    let mut edges: BTreeMap<(u32, u32), Vec<(usize, bool)>> = BTreeMap::new();
    let mut used = BTreeSet::new();
    let mut unique = BTreeSet::new();
    let mut volume6 = 0.0f64;
    let o = verts[0];
    for (i, &[a, b, c]) in tris.iter().enumerate() {
        used.extend([a, b, c]);
        for (x, y) in [(a, b), (b, c), (c, a)] {
            edges.entry((x.min(y), x.max(y))).or_default().push((i, x < y));
        }
        let mut sorted = [a, b, c];
        sorted.sort_unstable();
        if !unique.insert(sorted) {
            return err("duplicate triangle");
        }
        let [a, b, c] = [verts[a as usize] - o, verts[b as usize] - o, verts[c as usize] - o];
        volume6 += a.dot(&b.cross(&c)) as f64;
    }
    if used.len() != verts.len() {
        return err("unused vertices; clean the OBJ");
    }
    let mut links = vec![vec![]; tris.len()];
    for inc in edges.values() {
        if inc.len() != 2 || inc[0].1 == inc[1].1 {
            return err("mesh must be closed, manifold, and consistently wound");
        }
        links[inc[0].0].push(inc[1].0);
        links[inc[1].0].push(inc[0].0);
    }
    let mut seen = BTreeSet::new();
    let mut work = vec![0];
    while let Some(i) = work.pop() {
        if seen.insert(i) {
            work.extend(&links[i]);
        }
    }
    if seen.len() != tris.len() {
        return err("each proxy must be one connected shell; attach separate OBJ files separately");
    }
    // For a closed edge-manifold, the incident triangles around each vertex
    // must also form a single fan. Reject pinched/bow-tie vertices.
    let mut vertex_faces = vec![Vec::new(); verts.len()];
    for (face, tri) in tris.iter().enumerate() {
        for &v in tri {
            vertex_faces[v as usize].push(face);
        }
    }
    for (v, faces) in vertex_faces.iter().enumerate() {
        let mut seen = BTreeSet::new();
        let mut work = vec![faces[0]];
        while let Some(i) = work.pop() {
            if seen.insert(i) {
                work.extend(links[i].iter().copied().filter(|next| tris[*next].contains(&(v as u32))));
            }
        }
        if seen.len() != faces.len() {
            return err("a vertex joins disconnected triangle fans");
        }
    }
    if !volume6.is_finite() || volume6 <= 1e-10 {
        return err("mesh has zero volume or inward winding; export outward-facing triangles");
    }
    Ok((verts, tris))
}
struct Chunk<'a> {
    tag: [u8; 4],
    pay: &'a [u8],
    whole: &'a [u8],
}
fn u32at(b: &[u8], i: usize) -> Result<u32> {
    let x = b.get(i..i + 4).ok_or("short POF integer")?;
    Ok(u32::from_le_bytes(x.try_into().unwrap()))
}
fn chunks(b: &[u8]) -> Result<Vec<Chunk<'_>>> {
    if b.get(0..4) != Some(b"PSPO") || u32at(b, 4)? != 2302 {
        return err("expected POF 23.02");
    }
    let mut i = 8;
    let mut out = vec![];
    while i < b.len() {
        let tag = b.get(i..i + 4).ok_or("short chunk header")?.try_into().unwrap();
        let n = u32at(b, i + 4)? as usize;
        let end = i.checked_add(8 + n).filter(|&e| e <= b.len()).ok_or("invalid chunk envelope")?;
        out.push(Chunk { tag, pay: &b[i + 8..end], whole: &b[i..end] });
        i = end;
    }
    Ok(out)
}
fn single<'a, 'b>(cs: &'a [Chunk<'b>], name: [u8; 4]) -> Result<&'a Chunk<'b>> {
    let found = cs.iter().filter(|c| c.tag == name).collect::<Vec<_>>();
    if found.len() != 1 {
        return err(format!("expected one {} chunk", String::from_utf8_lossy(&name)));
    }
    Ok(found[0])
}
fn parse(b: &[u8], path: &Path) -> Result<pof::Model> {
    Parser::new(Cursor::new(b))
        .map_err(|e| e.to_string())?
        .parse(path.to_path_buf())
        .map_err(|e| e.to_string())
}
fn put_f32(b: &mut [u8], i: usize, f: f32) {
    b[i..i + 4].copy_from_slice(&f.to_le_bytes());
}
fn put_chunk(dst: &mut Vec<u8>, tag: [u8; 4], body: &[u8]) {
    dst.extend(tag);
    dst.extend((body.len() as u32).to_le_bytes());
    dst.extend(body);
}
fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
fn run() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 8 {
        return err("usage: attach_obj_proxy <input.pof> <output.pof> <mesh.obj> <parent-bone-name> <new-proxy-name> <x> <y> <z>");
    }
    let inpath = PathBuf::from(&args[0]);
    let outpath = PathBuf::from(&args[1]);
    let objpath = PathBuf::from(&args[2]);
    if outpath.exists() {
        return err("output already exists; choose a new path");
    }
    let st = |n: usize| args[n].to_str().ok_or("expected UTF-8 string");
    let parent_name = st(3)?;
    let name = st(4)?;
    if !name.starts_with("proxy_") || name.len() > pof::MAX_NAME_LEN || !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') {
        return err("proxy name must start with proxy_, use ASCII alphanumeric/underscore, and fit 31 bytes");
    }
    let offset = Vec3d::new(finite(st(5)?)?, finite(st(6)?)?, finite(st(7)?)?);
    let raw = file(&inpath)?;
    let cs = chunks(&raw)?;
    let old_hdr = single(&cs, *b"HDR2")?;
    let old_skin = single(&cs, *b"SKIN")?;
    let txtrs = cs.iter().filter(|x| x.tag == *b"TXTR").count();
    if old_hdr.pay.len() < 36 || txtrs > 1 {
        return err("ambiguous or short POF headers");
    }
    let mut model = parse(&raw, &inpath)?;
    if model.version != Version::V23_02 || model.skin.is_empty() {
        return err("a validated skinned POF is required");
    }
    model.validate_skin().map_err(|e| e.to_string())?;
    if model.submodels.iter().any(|s| s.name.eq_ignore_ascii_case(name)) {
        return err("proxy name already exists");
    }
    let parents = model
        .submodels
        .iter()
        .filter(|s| s.name.eq_ignore_ascii_case(parent_name))
        .collect::<Vec<_>>();
    if parents.len() != 1 {
        return err("parent bone name must identify exactly one submodel");
    }
    let parent = parents[0].id;
    let main = *model.header.detail_levels.first().ok_or("missing detail 0 submodel")?;
    let mut ancestor = Some(parent);
    let mut seen = BTreeSet::new();
    let mut below = false;
    while let Some(id) = ancestor {
        if !seen.insert(id.0) || id.0 as usize >= model.submodels.len() {
            return err("invalid parent ancestry");
        }
        below |= id == main;
        if pof::properties_get_field(&model.submodels[id].properties, "$no_collisions").is_some() {
            return err("parent chain disables collisions");
        }
        ancestor = model.submodels[id].parent;
    }
    if !below {
        return err("parent is outside the main hierarchy");
    }
    let (verts, tris) = obj(&file(&objpath)?)?;
    if tris.len() > EXACT_PAIR_MAX_TRIANGLES || verts.len() > EXACT_PAIR_MAX_POINTS {
        eprintln!(
            "warning: {} triangles / {} points exceed exact proxy-pair query limits ({} triangles / {} points per proxy); export continues, but checkHullMeshOverlap will not support this mesh",
            tris.len(), verts.len(), EXACT_PAIR_MAX_TRIANGLES, EXACT_PAIR_MAX_POINTS
        );
    }
    let existing_invisible = model.textures.iter().position(|x| x.eq_ignore_ascii_case("invisible"));
    let texture = if let Some(i) = existing_invisible {
        TextureId(i as u32)
    } else {
        if model.textures.len() >= pof::MAX_TEXTURES {
            return err("no room for the invisible texture");
        }
        let idx = model.textures.len();
        model.textures.push("invisible".to_string());
        TextureId(idx as u32)
    };
    let norms = tris
        .iter()
        .map(|&[a, b, c]| {
            (verts[b as usize] - verts[a as usize])
                .cross(&(verts[c as usize] - verts[a as usize]))
                .normalize()
        })
        .collect::<Vec<_>>();
    let polys = tris.iter().enumerate().map(|(i, tri)| Polygon {
        normal: norms[i],
        texture,
        verts: tri
            .iter()
            .map(|&v| PolyVertex {
                vertex_id: VertexId(v),
                normal_id: NormalId(i as u32),
                uv: (0.0, 0.0),
            })
            .collect(),
    });
    let tree = BspData::recalculate(&verts, polys);
    let mut proxy = Submodel {
        id: SubmodelId(model.submodels.len() as u32),
        parent: Some(parent),
        offset,
        name: name.to_string(),
        bsp_data: BspData { verts, norms, collision_tree: tree },
        ..Default::default()
    };
    pof::properties_set_flag(&mut proxy.properties, "$collide_invisible");
    pof::properties_set_flag(&mut proxy.properties, "$pof_tools_custom_proxy");
    proxy.bbox = proxy.recalc_bbox();
    proxy.radius = proxy.recalc_radius();
    let id = proxy.id;
    let total_offset = model.get_total_submodel_offset(parent) + offset;
    let bounds = pof::BoundingBox {
        min: proxy.bbox.min + total_offset,
        max: proxy.bbox.max + total_offset,
    };
    let radius = proxy
        .bsp_data
        .verts
        .iter()
        .map(|&v| (v + total_offset).magnitude())
        .fold(model.header.max_radius, f32::max);
    let min = model.header.bbox.min;
    let max = model.header.bbox.max;
    model.submodels.0.push(proxy);
    model.header.num_submodels = model.submodels.len() as u32;
    model.recalc_all_children_ids();
    let mut draft = vec![];
    model.write(&mut draft).map_err(|e| e.to_string())?;
    let generated = chunks(&draft)?;
    let appended = generated
        .iter()
        .filter(|c| c.tag == *b"OBJ2")
        .find(|c| u32at(c.pay, 0) == Ok(id.0))
        .ok_or("writer omitted the new OBJ2")?;
    let mut hdr = old_hdr.pay.to_vec();
    put_f32(&mut hdr, 0, radius);
    hdr[8..12].copy_from_slice(&model.header.num_submodels.to_le_bytes());
    for (i, f) in [
        min.x.min(bounds.min.x),
        min.y.min(bounds.min.y),
        min.z.min(bounds.min.z),
        max.x.max(bounds.max.x),
        max.y.max(bounds.max.y),
        max.z.max(bounds.max.z),
    ]
    .into_iter()
    .enumerate()
    {
        put_f32(&mut hdr, 12 + i * 4, f);
    }
    let replacement_txtr = if existing_invisible.is_none() {
        Some(single(&generated, *b"TXTR")?)
    } else {
        None
    };
    let mut final_pof = raw[..8].to_vec();
    for c in &cs {
        if c.tag == *b"HDR2" {
            put_chunk(&mut final_pof, c.tag, &hdr);
        } else if c.tag == *b"TXTR" && replacement_txtr.is_some() {
            final_pof.extend_from_slice(replacement_txtr.unwrap().whole);
        } else {
            final_pof.extend_from_slice(c.whole);
        }
    }
    if txtrs == 0 && replacement_txtr.is_some() {
        final_pof.extend_from_slice(replacement_txtr.unwrap().whole);
    }
    final_pof.extend_from_slice(appended.whole);
    let output_chunks = chunks(&final_pof)?;
    if single(&output_chunks, *b"SKIN")?.whole != old_skin.whole {
        return err("SKIN bytes changed");
    }
    let p = parse(&final_pof, &outpath)?;
    p.validate_skin().map_err(|e| e.to_string())?;
    if p.header.num_submodels != model.header.num_submodels || p.textures != model.textures {
        return err("round-trip model or textures differ");
    }
    let s = &p.submodels[id];
    if s.offset != offset
        || s.parent != Some(parent)
        || s.name != name
        || pof::properties_get_field(&s.properties, "$collide_invisible").is_none()
        || pof::properties_get_field(&s.properties, "$pof_tools_custom_proxy").is_none()
        || s.bsp_data.verts != model.submodels[id].bsp_data.verts
    {
        return err("authored geometry or parent changed on readback");
    }
    let mut faces = s
        .bsp_data
        .collision_tree
        .leaves()
        .map(|(_, poly)| {
            if poly.texture != texture || poly.verts.len() != 3 {
                return err("non-triangle or wrong texture on readback");
            }
            let a = poly.verts[0].vertex_id.0;
            let b = poly.verts[1].vertex_id.0;
            let c = poly.verts[2].vertex_id.0;
            Ok(cycle([a, b, c]))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut wanted = tris.iter().copied().map(cycle).collect::<Vec<_>>();
    faces.sort_unstable();
    wanted.sort_unstable();
    if faces != wanted {
        return err("triangle indices/winding changed on readback");
    }
    let mut o = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&outpath)
        .map_err(|e| e.to_string())?;
    o.write_all(&final_pof).map_err(|e| e.to_string())?;
    println!(
        "{}: {} positions, {} outward triangles, parent {} ({}) -> {} as invisible rigid proxy; original SKIN bytes preserved",
        outpath.display(),
        s.bsp_data.verts.len(),
        faces.len(),
        parent_name,
        parent.0,
        name
    );
    Ok(())
}
fn cycle(t: [u32; 3]) -> [u32; 3] {
    if t[0] < t[1] && t[0] < t[2] {
        t
    } else if t[1] < t[2] {
        [t[1], t[2], t[0]]
    } else {
        [t[2], t[0], t[1]]
    }
}
