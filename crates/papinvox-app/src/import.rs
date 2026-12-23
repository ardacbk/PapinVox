//! Load an editable mesh scene. Blender evaluates native files and exports
//! the same triangulated Y-up OBJ that the engine accepts directly.
//!
//! `--import FILE [--object NAME] [--at X Y Z]`: a .blend or .obj file, one
//! mesh of a .blend file, and where to put it in the default landscape
//! (metres); without a place it stands on a floor of its own.

use crate::args::Args;
use papinvox_core::gen::{generate_world, GenParams, Scene};
use papinvox_core::glam::{IVec3, Vec3};
use papinvox_core::mesh::{import_obj, VoxelMesh};
use papinvox_core::world::{World, CHUNK};
use papinvox_core::{RES, VOXEL_M};
use papinvox_render::Camera;
use std::path::{Path, PathBuf};
use std::process::Command as Process;

const EXPORT: &str = r#"
import bpy, sys
out, name = sys.argv[sys.argv.index('--') + 1:]
if name:
    obj = bpy.context.view_layer.objects.get(name)
    if obj is None or obj.type != 'MESH':
        raise ValueError(f'No mesh named {name!r} in the active view layer')
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
bpy.ops.wm.obj_export(filepath=out, export_selected_objects=bool(name),
    export_triangulated_mesh=True, apply_modifiers=True, export_uv=False, export_normals=False,
    forward_axis='NEGATIVE_Z', up_axis='Y', global_scale=bpy.context.scene.unit_settings.scale_length)
"#;

fn blender() -> PathBuf {
    if let Some(path) = std::env::var_os("BLENDER") {
        return path.into();
    }
    #[cfg(target_os = "windows")]
    if let Some(root) = std::env::var_os("ProgramFiles") {
        if let Ok(entries) = std::fs::read_dir(PathBuf::from(root).join("Blender Foundation")) {
            if let Some(path) = entries.flatten().map(|e| e.path().join("blender.exe")).filter(|p| p.is_file()).max() {
                return path;
            }
        }
    }
    #[cfg(target_os = "macos")]
    if Path::new("/Applications/Blender.app/Contents/MacOS/Blender").is_file() {
        return "/Applications/Blender.app/Contents/MacOS/Blender".into();
    }
    "blender".into()
}

fn read_mesh(path: &Path, object: Option<&str>) -> Result<VoxelMesh, String> {
    let path = path.canonicalize().map_err(|e| format!("{}: {e}", path.display()))?;
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or_default();
    let cell = VOXEL_M;
    if ext.eq_ignore_ascii_case("obj") && object.is_none() {
        return import_obj(&path, cell);
    }
    if !ext.eq_ignore_ascii_case("blend") {
        return Err("use a .blend or .obj file; --object selects a mesh in a .blend file".into());
    }

    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?.as_nanos();
    let temp = std::env::temp_dir().join(format!("papinvox-mesh-{}-{stamp}", std::process::id()));
    std::fs::create_dir(&temp).map_err(|e| format!("temporary export directory: {e}"))?;
    let obj = temp.join("mesh.obj");
    let result = (|| {
        let out = Process::new(blender())
            .args(["--background", "--factory-startup", "--disable-autoexec"])
            .arg(&path)
            .args(["--python-exit-code", "1", "--python-expr", EXPORT, "--"])
            .arg(&obj)
            .arg(object.unwrap_or(""))
            .output()
            .map_err(|e| format!("cannot run Blender: {e}. Set BLENDER to its executable or use an exported OBJ"))?;
        if !out.status.success() {
            return Err(format!("Blender export failed: {}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)));
        }
        import_obj(&obj, cell)
    })();
    let _ = std::fs::remove_dir_all(&temp);
    result
}

/// A world with an imported model in it.
pub struct Import {
    pub params: GenParams,
    pub world: World,
    /// A view of the whole model.
    pub camera: Camera,
}

/// The world the command line asks to import, if it does.
pub fn from_args(args: &Args) -> Result<Option<Import>, String> {
    if !args.has("--import") {
        return Ok(None);
    }
    let path = args.value("--import").ok_or("--import needs a .blend or .obj path")?;
    let object = args.value("--object");
    if object.is_none() && args.has("--object") {
        return Err("--object needs a Blender object name".into());
    }
    let place = match args.values("--at", 3) {
        Some(v) => {
            let p: Vec<f32> = v.iter().filter_map(|v| v.parse().ok()).filter(|v: &f32| v.is_finite()).collect();
            Some(Vec3::from_slice(p.get(..3).ok_or("--at needs three finite coordinates in metres")?))
        }
        None if args.has("--at") => return Err("--at needs three finite coordinates in metres".into()),
        None => None,
    };
    load(Path::new(path), object, place).map(Some)
}

/// The model in `path` (see the module), at `place` in the default landscape.
pub fn load(path: &Path, object: Option<&str>, place: Option<Vec3>) -> Result<Import, String> {
    let mut model = read_mesh(path, object)?;
    let (params, mut world, base) = if let Some(p) = place {
        let params = GenParams::default();
        let origin = (p / VOXEL_M).round();
        if origin.min_element() < 0.0 || (origin + model.size.as_vec3()).cmpgt((params.chunks * CHUNK).as_vec3()).any() {
            return Err("the model at --at would extend beyond the valley".into());
        }
        let world = generate_world(&params);
        (params, world, origin.as_ivec3())
    } else {
        let pad = 10 * RES;
        let base = IVec3::new(pad, 2, pad);
        let chunks = (model.size + base + IVec3::new(pad, 4, pad) + CHUNK - 1) / CHUNK;
        let mut world = World::with_chunks(chunks);
        world.fill_box(IVec3::ZERO, IVec3::new(chunks.x * CHUNK, base.y, chunks.z * CHUNK), papinvox_core::material::ids::STONE);
        (GenParams { chunks, scene: Scene::Stored, ..GenParams::default() }, world, base)
    };
    println!("imported {}: {} occupied cells, {} x {} x {} cells", path.display(), model.cells.len(), model.size.x, model.size.y, model.size.z);
    for (pos, _) in &mut model.cells {
        *pos += base;
    }
    // Track edited chunks so a valley checkpoint retains the imported model.
    world.write_cells(&model.cells);
    let center = base.as_vec3() + model.size.as_vec3() * 0.5;
    let eye = center + Vec3::new(1.0, 0.65, 1.5).normalize() * (model.size.as_vec3().length().max(8.0) * 1.2);
    Ok(Import { params, world, camera: Camera::look_at(eye, center, 55.0) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Engine;

    #[test]
    fn an_obj_placed_in_the_valley_survives_a_checkpoint() {
        struct Plain;
        impl crate::Game for Plain {}
        let path = std::env::temp_dir().join(format!("papinvox-checkpoint-{}.obj", std::process::id()));
        std::fs::write(&path, b"v 0 0 0\nv 0.4 0 0\nv 0 0.4 0\nf 1 2 3\n").unwrap();
        let position = Vec3::new(4.0, 26.0, 5.0);
        let result = load(&path, None, Some(position));
        std::fs::remove_file(path).unwrap();
        let Import { params, world, .. } = result.unwrap();
        let mut e = Engine::with_chunks(world, params.chunks);
        e.origin = params;
        let cell = (position / VOXEL_M).round().as_ivec3();
        let stone = papinvox_core::material::ids::STONE;
        assert_eq!(e.sim.world.material(cell), stone);
        let checkpoint = e.save(&Plain);
        e.sim.world.write_cells(&[(cell, papinvox_core::world::AIR)]);
        e.load(&mut Plain, &checkpoint).unwrap();
        assert_eq!(e.sim.world.material(cell), stone);
    }
}
