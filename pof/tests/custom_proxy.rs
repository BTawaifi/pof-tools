use pof::{Parser, Vec3d, Version};
use std::{
    fs,
    io::Cursor,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

const VERTICES: &str = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n";
const OUTWARD: &str = "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n";
static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let dir = loop {
            let name = format!("pof-obj-proxy-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed));
            let dir = std::env::temp_dir().join(name);
            match fs::create_dir(&dir) {
                Ok(()) => break dir,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create fixture: {e}"),
            }
        };
        let fixture = Self(dir);
        let glb = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/RiggedSimple.glb");
        pof::import_gltf_skin(&glb, &glb, &fixture.0.join("input.pof"), None).unwrap();
        fixture
    }

    fn attach(&self, faces: &str, parent: &str) -> Output {
        fs::write(self.0.join("mesh.obj"), format!("{VERTICES}{faces}")).unwrap();
        Command::new(env!("CARGO_BIN_EXE_attach_obj_proxy"))
            .current_dir(&self.0)
            .args(["input.pof", "output.pof", "mesh.obj", parent, "proxy_fixture", "0.2", "0.3", "0.4"])
            .output()
            .unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        for name in ["input.pof", "output.pof", "mesh.obj"] {
            let _ = fs::remove_file(self.0.join(name));
        }
        let _ = fs::remove_dir(&self.0);
    }
}

fn raw_skin(pof: &[u8]) -> &[u8] {
    let mut i = 8;
    while i < pof.len() {
        let len = u32::from_le_bytes(pof[i + 4..i + 8].try_into().unwrap()) as usize;
        if &pof[i..i + 4] == b"SKIN" {
            return &pof[i..i + 8 + len];
        }
        i += 8 + len;
    }
    panic!("no SKIN chunk");
}

#[test]
fn attaches_authored_triangle_shell_without_rewriting_skin() {
    let f = Fixture::new();
    let input = f.0.join("input.pof");
    let source = fs::read(&input).unwrap();
    let result = f.attach(OUTWARD, "Bone.001");
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert_eq!(fs::read(&input).unwrap(), source);
    let output = fs::read(f.0.join("output.pof")).unwrap();
    assert_eq!(raw_skin(&output), raw_skin(&source));
    let model = Parser::new(Cursor::new(&output)).unwrap().parse(f.0.join("output.pof")).unwrap();
    assert_eq!(model.version, Version::V23_02);
    model.validate_skin().unwrap();
    let proxy = model.submodels.iter().find(|s| s.name == "proxy_fixture").unwrap();
    assert!((proxy.offset - Vec3d::new(0.2, 0.3, 0.4)).magnitude_squared() < 1e-10);
    assert_eq!(model.submodels[proxy.parent.unwrap()].name, "Bone.001");
    assert!(pof::properties_get_field(&proxy.properties, "$collide_invisible").is_some());
    assert!(pof::properties_get_field(&proxy.properties, "$pof_tools_custom_proxy").is_some());
    assert_eq!(proxy.bsp_data.verts.len(), 4);
    let leaves = proxy.bsp_data.collision_tree.leaves().collect::<Vec<_>>();
    assert_eq!(leaves.len(), 4);
    assert!(leaves.iter().all(|(_, p)| p.verts.len() == 3));
}

#[test]
fn rejects_open_and_inward_shells_without_touching_source_or_output() {
    let f = Fixture::new();
    let input = f.0.join("input.pof");
    let source = fs::read(&input).unwrap();
    // Replace one tetrahedron face with a triangle using a fifth vertex, and
    // reverse all faces of an otherwise closed tetrahedron.
    for (faces, expected) in [
        ("v 1 1 1\nf 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 5\n", "mesh must be closed"),
        ("f 1 2 3\nf 1 4 2\nf 1 3 4\nf 2 4 3\n", "inward winding"),
    ] {
        let result = f.attach(faces, "Bone.001");
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains(expected));
        assert!(!f.0.join("output.pof").exists());
        assert_eq!(fs::read(&input).unwrap(), source);
    }
}

#[test]
fn protects_existing_output_and_reports_a_missing_parent() {
    let f = Fixture::new();
    let output = f.0.join("output.pof");
    let missing = f.attach(OUTWARD, "nonexistent");
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("parent bone name"));
    assert!(!output.exists());
    fs::write(&output, b"keep me").unwrap();
    let result = f.attach(OUTWARD, "Bone.001");
    assert!(!result.status.success());
    assert_eq!(fs::read(&output).unwrap(), b"keep me");
}
