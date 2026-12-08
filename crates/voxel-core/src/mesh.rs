//! Import a Y-up Wavefront mesh in metres as editable world cells.

use crate::material::{catalog, ids, Material};
use crate::world::MaterialId;
use glam::{IVec3, Vec3};
use rapier3d::parry::query::PointQueryWithLocation;
use rapier3d::parry::shape::TriMesh;
use rapier3d::parry::transformation::voxelization::{FillMode, VoxelSet};
use std::path::Path;

/// Cell positions are local to the model's minimum corner.
pub struct VoxelMesh {
    pub size: IVec3,
    pub cells: Vec<(IVec3, MaterialId)>,
}

fn material_id(src: &tobj::Material, materials: &[Material]) -> MaterialId {
    if let Some(m) = materials.iter().find(|m| m.id != ids::AIR && m.key.eq_ignore_ascii_case(&src.name)) {
        return m.id;
    }
    let Some(kd) = src.diffuse else { return ids::STONE };
    // Blender exports linear diffuse values. Match ordinary opaque solids
    // so a colour alone never gives an object water or foliage behaviour.
    let rgb = Vec3::from(kd).clamp(Vec3::ZERO, Vec3::ONE).powf(1.0 / 2.2);
    materials
        .iter()
        .filter(|m| m.id != ids::AIR && !m.transparent && !m.foliage && m.light == [0.0; 3])
        .min_by(|a, b| rgb.distance_squared(a.color.into()).total_cmp(&rgb.distance_squared(b.color.into())))
        .map_or(ids::STONE, |m| m.id)
}

/// Read geometry and companion MTL files, fill enclosed volumes and keep
/// open surfaces. Named engine materials retain their simulation properties.
pub fn import_obj(path: &Path, cell_metres: f32) -> Result<VoxelMesh, String> {
    let options = tobj::LoadOptions { triangulate: true, ignore_lines: true, ignore_points: true, ..Default::default() };
    let (models, materials) = tobj::load_obj(path, &options).map_err(|e| format!("OBJ {}: {e}", path.display()))?;
    voxelize(models, materials.map_err(|e| format!("OBJ material library: {e}"))?, cell_metres)
}

fn voxelize(models: Vec<tobj::Model>, materials: Vec<tobj::Material>, cell_metres: f32) -> Result<VoxelMesh, String> {
    if !cell_metres.is_finite() || cell_metres <= 0.0 {
        return Err("cell size must be finite and positive".into());
    }
    let palette = catalog();
    let materials: Vec<_> = materials.iter().map(|m| material_id(m, &palette)).collect();
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    let mut face_materials = Vec::new();
    for model in models {
        let mesh = model.mesh;
        let base = u32::try_from(vertices.len()).map_err(|_| "too many mesh vertices")?;
        vertices.extend(mesh.positions.chunks_exact(3).map(Vec3::from_slice));
        let mat = mesh.material_id.and_then(|i| materials.get(i)).copied().unwrap_or(ids::STONE);
        for t in mesh.indices.chunks_exact(3) {
            faces.push([base + t[0], base + t[1], base + t[2]]);
            face_materials.push(mat);
        }
    }
    if faces.is_empty() {
        return Err("the mesh contains no faces".into());
    }
    if vertices.iter().any(|v| !v.is_finite()) {
        return Err("the mesh contains a non-finite vertex".into());
    }
    let min = vertices.iter().copied().reduce(Vec3::min).unwrap();
    let max = vertices.iter().copied().reduce(Vec3::max).unwrap();
    let extent = ((max - min) / cell_metres).ceil().max(Vec3::splat(2.0)) + Vec3::ONE;
    // The voxelizer uses a dense scratch grid. Check before allocating it.
    if !extent.is_finite() || extent.max_element() > 4096.0 || extent.element_product() > 8_388_608.0 {
        return Err("model exceeds the import grid (4096 cells per axis or 8M total); reduce its size or choose a coarser voxel resolution".into());
    }
    for v in &mut vertices {
        *v -= min;
    }
    let volume = VoxelSet::with_voxel_size(&vertices, &faces, cell_metres, FillMode::default(), false);
    let first = face_materials[0];
    let mesh = if face_materials.iter().any(|&m| m != first) { Some(TriMesh::new(vertices, faces).map_err(|e| format!("mesh surface: {e}"))?) } else { None };
    let mut cells = Vec::with_capacity(volume.voxels().len());
    let mut size = IVec3::ZERO;
    for v in volume.voxels() {
        let pos = v.coords;
        let mat = mesh.as_ref().map_or(first, |mesh| {
            let center = volume.origin + pos.as_vec3() * volume.scale;
            let (_, (face, _)) = mesh.project_local_point_and_get_location(center, false);
            face_materials[face as usize]
        });
        cells.push((pos, mat));
        size = size.max(pos + IVec3::ONE);
    }
    if cells.is_empty() {
        return Err("the mesh produced no occupied cells".into());
    }
    Ok(VoxelMesh { size, cells })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Two materials on one closed object. The floor and lid are quads.
    const BOX: &[u8] = b"mtllib object.mtl\nv 4 1 2\nv 5 1 2\nv 5 1 2.3\nv 4 1 2.3\n\
v 4 1.6 2\nv 5 1.6 2\nv 5 1.6 2.3\nv 4 1.6 2.3\n\
usemtl planks\nf 1 2 3 4\nf 1 5 6 2\nf 2 6 7 3\nf 3 7 8 4\nf 4 8 5 1\nusemtl glow\nf 5 8 7 6\n";

    fn read(cell: f32) -> Result<VoxelMesh, String> {
        let (models, materials) = tobj::load_obj_buf(&mut &BOX[..], &tobj::LoadOptions { triangulate: true, ..Default::default() }, |_| {
            tobj::load_mtl_buf(&mut &b"newmtl planks\nKd 1 0 0\nnewmtl glow\nKd 0 1 0\n"[..])
        })
        .unwrap();
        voxelize(models, materials.unwrap(), cell)
    }

    #[test]
    fn obj_preserves_axes_scale_solid_interior_and_named_face_materials() {
        let mesh = read(0.1).unwrap();
        assert_eq!(mesh.size, IVec3::new(11, 7, 4));
        assert!(mesh.cells.contains(&(IVec3::new(5, 2, 2), ids::PLANKS)));
        assert!(mesh.cells.contains(&(IVec3::new(5, 6, 2), ids::GLOW)));
    }

    #[test]
    fn rejects_invalid_or_oversized_voxel_grids_before_allocation() {
        for cell in [0.0, f32::NAN, 1e-12] {
            assert!(read(cell).is_err());
        }
    }
}
