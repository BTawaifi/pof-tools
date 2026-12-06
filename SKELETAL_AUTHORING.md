# Skeletal ship authoring

This fork writes FreeSpace Open POF 23.02 with SKIN weights and bone-linked collision geometry. Use a FreeSpace Open build with SKIN support to preview it.

1. Export the same bind mesh twice from Blender: first without an armature for the static POF geometry, and then with its rig and animations. Keep point positions consistent between the exports.
2. If you have bone-parented markers, use `pof/scripts/blender_export_skin_features.py` to export them. This is optional.
3. Run:

   ```text
   cargo run --manifest-path pof/Cargo.toml --bin gltf_ship_bundle -- static.glb rigged.glb ship-output --features output.features
   ```

   Omit `--features output.features` if there are no markers. Add `--loop` only if all exported clips should loop. The output directory must not already exist. The command writes `ship.pof` and, if the rig contains clips, `ship-anim.tbm`. It reads the written POF back and validates its skin before succeeding. An existing asset is never overwritten by this command.

4. Copy the POF to data/models and the animation table to data/tables. Point the ship class at that POF and add the generated clip names to its $Animations: ( "<clip>" ) list. Trigger those names from a mission event with the existing trigger-ship-animation SEXP. Collision proxies are rigid bone-local shapes, not a copy of the deforming skin. Verify at least one hit and one clean miss in the game.

For a custom closed triangulated OBJ proxy, attach the bone-local mesh to the exported POF as a separate step:

~~~~text
cargo run --manifest-path pof/Cargo.toml --bin attach_obj_proxy -- ship-output/ship.pof ship-with-proxy.pof hull.obj right_fin guard 0 0 0
~~~~

The destination must be new. In POF Tools, the proxy appears as Custom OBJ; it can be reparented or offset, but the primitive resize controls cannot replace its geometry. Keep the source POF and set the ship table to the final model name. The three numbers are the proxy offset in the parent bone's local POF coordinates.