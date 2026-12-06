use std::{
    env,
    error::Error,
    fs::{self, File},
    io,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const USAGE: &str = "usage: gltf_ship_bundle <static.glb> <rigged.glb> <new-output-dir> [--features <file>] [--loop]";

fn bad_input(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn bundle(static_model: &Path, rigged_model: &Path, output: &Path, features: Option<&Path>, looping: bool) -> Result<()> {
    // Exclusive creation protects existing output and input directories. Only
    // remove files we created ourselves if import or validation fails.
    fs::create_dir(output)?;
    let model_path = output.join("ship.pof");
    let table_path = output.join("ship-anim.tbm");
    let run = || -> Result<()> {
        let report = pof::import_gltf_skin(static_model, rigged_model, &model_path, features)?;
        let parsed = pof::Parser::new(File::open(&model_path)?)?.parse(model_path.clone())?;
        parsed.validate_skin().map_err(|error| bad_input(&format!("invalid written SKIN: {error:?}")))?;
        if parsed.skin.is_empty() {
            return Err(bad_input("written POF did not retain its skeletal weights").into());
        }
        // Re-read from the original glTF against the actual serialized bone
        // indices; this also rejects input interpolation the engine cannot play.
        let clips = pof::import_gltf_animations(&parsed, rigged_model)?;
        if !clips.is_empty() {
            let table = pof::animation_table(&parsed, &clips, looping)?;
            pof::replace_file(&table_path, table.as_bytes())?;
        }
        println!(
            "Verified POF: {} weights-bearing vertices, {} bones, {} proxies, {} clips",
            report.mesh_vertices,
            report.bones,
            report.collision_proxies,
            clips.len()
        );
        Ok(())
    };
    let result = run();
    if result.is_err() {
        let _ = fs::remove_file(&table_path);
        let _ = fs::remove_file(&model_path);
        let _ = fs::remove_dir(output);
    }
    result
}

fn run() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let static_model = PathBuf::from(args.next().ok_or_else(|| bad_input(USAGE))?);
    let rigged_model = PathBuf::from(args.next().ok_or_else(|| bad_input(USAGE))?);
    let output = PathBuf::from(args.next().ok_or_else(|| bad_input(USAGE))?);
    let mut features = None;
    let mut looping = false;
    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("--features") if features.is_none() => {
                features = Some(PathBuf::from(args.next().ok_or_else(|| bad_input(USAGE))?));
            }
            Some("--loop") if !looping => looping = true,
            _ => return Err(bad_input(USAGE).into()),
        }
    }
    bundle(&static_model, &rigged_model, &output, features.as_deref(), looping)
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("gltf_ship_bundle: {err}");
            std::process::ExitCode::FAILURE
        }
    }
}
