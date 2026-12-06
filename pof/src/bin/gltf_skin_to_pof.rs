use std::{env, path::PathBuf};

fn main() {
    let mut args = env::args_os().skip(1);
    let static_path = PathBuf::from(args.next().expect("static .glb path"));
    let rigged_path = PathBuf::from(args.next().expect("rigged .glb path"));
    let output_path = PathBuf::from(args.next().expect("output .pof path"));
    let feature_path = args.next().map(PathBuf::from);
    assert!(args.next().is_none(), "usage: gltf_skin_to_pof <static.glb> <rigged.glb> <output.pof> [features.txt]");

    let report = pof::import_gltf_skin(&static_path, &rigged_path, &output_path, feature_path.as_deref())
        .unwrap_or_else(|error| panic!("{}", error));
    println!(
        "wrote {} ({} mesh vertices, {} bones, {} animation clips, {} collision proxies, {} attachments, {} turrets, {} SKIN records, radius {}, bounds {:?})",
        output_path.display(),
        report.mesh_vertices,
        report.bones,
        report.animations.len(),
        report.collision_proxies,
        report.attachments,
        report.turrets,
        report.model.skin[0].vertices.len(),
        report.model.header.max_radius,
        report.model.header.bbox
    );
}
