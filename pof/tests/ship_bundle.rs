use std::sync::atomic::{AtomicUsize, Ordering};
use std::{fs, path::PathBuf, process::Command};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("pof-bundle-test-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        for child in ["ship.pof", "ship-anim.tbm", "existing"] {
            let _ = fs::remove_file(self.0.join("out").join(child));
        }
        let _ = fs::remove_dir(self.0.join("out"));
        let _ = fs::remove_dir(&self.0);
    }
}

fn fixture_input() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/RiggedSimple.glb")
}

#[test]
fn publishes_a_readable_pof_with_named_scripted_animation() {
    let input = fixture_input();
    let dir = Fixture::new();
    let dest = dir.0.join("out");
    let result = Command::new(env!("CARGO_BIN_EXE_gltf_ship_bundle"))
        .arg(&input)
        .arg(&input)
        .arg(&dest)
        .output()
        .unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let output = dest.join("ship.pof");
    let parsed = pof::Parser::new(fs::File::open(&output).unwrap()).unwrap().parse(output).unwrap();
    assert_eq!(parsed.skin[0].vertices.len(), 96);
    let table = fs::read_to_string(dest.join("ship-anim.tbm")).unwrap();
    assert!(table.contains("$Type: scripted"));
    assert!(table.contains("+Triggered By:"));
}

#[test]
fn bad_inputs_leave_no_partial_result_and_existing_output_is_preserved() {
    let input = fixture_input();
    let dir = Fixture::new();
    let dest = dir.0.join("out");
    let run = |input: &std::path::Path| {
        Command::new(env!("CARGO_BIN_EXE_gltf_ship_bundle"))
            .arg(input)
            .arg(input)
            .arg(&dest)
            .output()
            .unwrap()
    };
    assert!(!run(&dir.0.join("missing.glb")).status.success());
    assert!(!dest.exists());
    fs::create_dir(&dest).unwrap();
    fs::write(dest.join("existing"), b"keep").unwrap();
    assert!(!run(&input).status.success());
    assert_eq!(fs::read(dest.join("existing")).unwrap(), b"keep");
    assert_eq!(fs::read_dir(dest).unwrap().count(), 1);
}
