//! Load an editable mesh scene. Blender evaluates native files and exports
//! the same triangulated Y-up OBJ that the engine accepts directly.

use super::*;
use papinvox_core::mesh::{import_obj, VoxelMesh};
use papinvox_core::world::{World, CHUNK};
use std::path::Path;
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
    let cell = papinvox_core::voxel_size_m();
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

pub(super) fn from_args(args: &[String]) -> Result<Option<App>, String> {
    let Some(i) = args.iter().position(|a| a == "--import") else { return Ok(None) };
    let path = args.get(i + 1).filter(|p| !p.starts_with("--")).ok_or("--import needs a .blend or .obj path")?;
    let object = args
        .iter()
        .position(|a| a == "--object")
        .map(|j| args.get(j + 1).filter(|n| !n.starts_with("--")).map(String::as_str).ok_or("--object needs a Blender object name"))
        .transpose()?;
    let mut placement = None;
    if let Some(i) = args.iter().position(|a| a == "--at") {
        let mut p = [0.0; 3];
        for (axis, value) in p.iter_mut().enumerate() {
            *value =
                args.get(i + 1 + axis).and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite()).ok_or("--at needs three finite coordinates in metres")?;
        }
        placement = Some(Vec3::from(p));
    }
    scene(Path::new(path), object, placement).map(Some)
}

fn scene(path: &Path, object: Option<&str>, placement: Option<Vec3>) -> Result<App, String> {
    let start = Instant::now();
    let mut model = read_mesh(path, object)?;
    let (params, mut world, base) = if let Some(p) = placement {
        let params = GenParams::at_res(papinvox_core::res());
        let origin = (p / papinvox_core::voxel_size_m()).round();
        if origin.min_element() < 0.0 || (origin + model.size.as_vec3()).cmpgt((params.chunks * CHUNK).as_vec3()).any() {
            return Err("the model at --at would extend beyond the valley".into());
        }
        let world = generate_world(&params);
        (params, world, origin.as_ivec3())
    } else {
        let pad = 10 * papinvox_core::res();
        let base = IVec3::new(pad, 2, pad);
        let chunks = (model.size + base + IVec3::new(pad, 4, pad) + CHUNK - 1) / CHUNK;
        let mut world = World::with_chunks(chunks);
        world.fill_box(IVec3::ZERO, IVec3::new(chunks.x * CHUNK, base.y, chunks.z * CHUNK), papinvox_core::material::ids::STONE);
        (GenParams { chunks, res: papinvox_core::res(), scene: Scene::Stored, ..GenParams::default() }, world, base)
    };
    println!("imported {}: {} occupied cells, {} x {} x {} cells", path.display(), model.cells.len(), model.size.x, model.size.y, model.size.z);
    for (pos, _) in &mut model.cells {
        *pos += base;
    }
    // Track edited chunks so a valley checkpoint retains the imported model.
    world.write_cells(&model.cells);
    let mut app = App::from_world(params, world, start.elapsed().as_secs_f32() * 1000.0);
    app.e.controls.quick_save = Some(PathBuf::from("saves/import.vxs"));
    let center = base.as_vec3() + model.size.as_vec3() * 0.5;
    let eye = center + Vec3::new(1.0, 0.65, 1.5).normalize() * (model.size.as_vec3().length().max(8.0) * 1.2);
    app.e.camera = Camera::look_at(eye, center, 55.0);
    Ok(app)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_obj_placed_in_the_valley_survives_a_checkpoint() {
        let path = std::env::temp_dir().join(format!("papinvox-checkpoint-{}.obj", std::process::id()));
        std::fs::write(&path, b"v 0 0 0\nv 0.4 0 0\nv 0 0.4 0\nf 1 2 3\n").unwrap();
        let position = Vec3::new(4.0, 26.0, 5.0);
        let result = scene(&path, None, Some(position));
        std::fs::remove_file(path).unwrap();
        let mut app = result.unwrap();
        let cell = (position / papinvox_core::voxel_size_m()).round().as_ivec3();
        let stone = papinvox_core::material::ids::STONE;
        assert_eq!(app.e.sim.world.material(cell), stone);
        let checkpoint = app.e.save(&app.demo);
        app.e.sim.world.write_cells(&[(cell, papinvox_core::world::AIR)]);
        app.e.load(&mut app.demo, &checkpoint).unwrap();
        assert_eq!(app.e.sim.world.material(cell), stone);
    }
}
