use std::{env, fs::File, path::PathBuf};

fn main() {
    let mut args = env::args_os().skip(1);
    let pof_path = PathBuf::from(args.next().expect("POF path"));
    let gltf_path = PathBuf::from(args.next().expect("rigged glTF path"));
    let output_path = PathBuf::from(args.next().expect("animation table path"));
    let looping = match args.next().as_deref().and_then(|arg| arg.to_str()) {
        None => false,
        Some("--loop") => true,
        _ => panic!("usage: gltf_animation_to_tbm <model.pof> <rigged.glb> <output-anim.tbm> [--loop]"),
    };
    assert!(args.next().is_none(), "usage: gltf_animation_to_tbm <model.pof> <rigged.glb> <output-anim.tbm> [--loop]");

    let model = pof::Parser::new(File::open(&pof_path).unwrap_or_else(|error| panic!("could not open {}: {}", pof_path.display(), error)))
        .unwrap_or_else(|error| panic!("could not read {}: {}", pof_path.display(), error))
        .parse(pof_path.clone())
        .unwrap_or_else(|error| panic!("could not parse {}: {}", pof_path.display(), error));
    let animations = pof::import_gltf_animations(&model, &gltf_path).unwrap_or_else(|error| panic!("{}", error));
    let table = pof::animation_table(&model, &animations, looping).unwrap_or_else(|error| panic!("{}", error));
    pof::replace_file(&output_path, table.as_bytes()).unwrap_or_else(|error| panic!("could not write {}: {}", output_path.display(), error));
    println!("wrote {} ({} animation clips)", output_path.display(), animations.len());
}
