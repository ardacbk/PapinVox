//! Rigid bodies for the trace: their poses and boxes, and a BVH over them.

use super::*;

/// One moving body as the shader sees it (std430, 80 B).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuBody {
    /// Columns of the rotation = rows of the world→local rotation.
    pub r: [[f32; 4]; 3],
    /// Local origin, grid-local cells. Word 3 carries the optional offset
    /// of the hull's dry mask as a normal float (zero means no mask).
    pub pos: [f32; 4],
    /// Brick dims xyz, w = index base; or with `FLAT_BIT` in w, cell dims
    /// and the pool word of the flat array.
    pub dims: [i32; 4],
}

/// Shader records for the grid's body slots at the given poses (global cells).
pub fn gpu_bodies(grid: &GpuGrid, poses: &[(Vec3, glam::Quat)]) -> Vec<GpuBody> {
    let origin = (grid.origin_brick * 8).as_vec3();
    grid.body_slots
        .iter()
        .zip(poses)
        .map(|(slot, &(pos, rot))| {
            let m = glam::Mat3::from_quat(rot);
            let p = pos - origin;
            // w of the rotation rows: the appearance anchor (world cells)
            let a = slot.pattern.as_vec3();
            GpuBody {
                r: [m.x_axis.extend(a.x).to_array(), m.y_axis.extend(a.y).to_array(), m.z_axis.extend(a.z).to_array()],
                pos: [p.x, p.y, p.z, slot.dry_offset.map_or(0.0, |off| f32::from_bits(off | 0x2000_0000))],
                dims: [slot.dims.x, slot.dims.y, slot.dims.z, slot.index_base as i32],
            }
        })
        .collect()
}

/// World-space box of a body record (grid-local cells), padded a little.
pub(crate) fn body_box(b: &GpuBody) -> (Vec3, Vec3) {
    let flat = b.dims[3] as u32 & papinvox_core::raycast::FLAT_BIT != 0;
    let h = glam::IVec3::new(b.dims[0], b.dims[1], b.dims[2]).as_vec3() * if flat { 0.5 } else { 4.0 };
    let r = [Vec3::from_slice(&b.r[0][..3]), Vec3::from_slice(&b.r[1][..3]), Vec3::from_slice(&b.r[2][..3])];
    let c = Vec3::from_slice(&b.pos[..3]) + r[0] * h.x + r[1] * h.y + r[2] * h.z;
    let e = r[0].abs() * h.x + r[1].abs() * h.y + r[2].abs() * h.z + Vec3::splat(0.01);
    (c - e, c + e)
}

/// The body records followed by a bounding volume hierarchy over them (07),
/// walked without a stack: nodes in depth-first order, node `k` is record
/// `n + k`, `2n - 1` nodes, root first. `r[0]` = box min, w = body index for
/// a leaf or -1; `r[1]` = box max, w = the node after this one's subtree
/// (where the walk goes when the box is missed). Indices are small integers
/// stored as floats (exact below 2^24).
pub fn with_bvh(bodies: &[GpuBody]) -> Vec<GpuBody> {
    let mut out = bodies.to_vec();
    if bodies.is_empty() {
        return out;
    }
    let boxes: Vec<(Vec3, Vec3)> = bodies.iter().map(body_box).collect();
    let mut nodes: Vec<GpuBody> = Vec::with_capacity(2 * bodies.len() - 1);
    let mut items: Vec<usize> = (0..bodies.len()).collect();
    bvh_node(&boxes, &mut items, &mut nodes);
    out.extend(nodes);
    out
}

/// Append the subtree over `items` (one or more) in depth-first order.
pub(crate) fn bvh_node(boxes: &[(Vec3, Vec3)], items: &mut [usize], nodes: &mut Vec<GpuBody>) {
    let me = nodes.len();
    let (lo, hi) = items.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |a, &i| (a.0.min(boxes[i].0), a.1.max(boxes[i].1)));
    nodes.push(GpuBody { r: [lo.extend(-1.0).to_array(), hi.extend(0.0).to_array(), [0.0; 4]], pos: [0.0; 4], dims: [0; 4] });
    if items.len() == 1 {
        nodes[me].r[0][3] = items[0] as f32;
    } else {
        // split at the median along the widest spread of box centres
        let (mut clo, mut chi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for &i in items.iter() {
            let c = boxes[i].0 + boxes[i].1;
            clo = clo.min(c);
            chi = chi.max(c);
        }
        let ext = chi - clo;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        items.sort_by(|&a, &b| (boxes[a].0 + boxes[a].1)[axis].total_cmp(&(boxes[b].0 + boxes[b].1)[axis]).then(a.cmp(&b)));
        let mid = items.len() / 2;
        let (l, r) = items.split_at_mut(mid);
        bvh_node(boxes, l, nodes);
        bvh_node(boxes, r, nodes);
    }
    nodes[me].r[1][3] = nodes.len() as f32;
}
