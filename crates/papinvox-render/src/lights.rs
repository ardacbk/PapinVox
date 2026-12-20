//! Lights from glowing cells, laid out for the trace: a list of lights and a
//! coarse grid over the world whose cells list the lights that reach them.
//! A shaded point reads its grid cell, picks one of the lights there at
//! random (in proportion to how much it would receive from each) and traces
//! a shadow ray to a point on it; the temporal blend averages the picks.

use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Vec3};
use papinvox_core::fasthash::FastMap;

use crate::*;
use papinvox_core::lights::Flame;

/// Edge of a light grid cell, metres.
pub const LIGHT_CELL_M: f32 = 2.0;
/// Most lights listed in one grid cell (the strongest there are kept).
pub const MAX_PER_CELL: usize = 24;
/// Most lights in the scene (the strongest are kept).
pub const MAX_LIGHTS: usize = 8192;
/// A light reaches as far as it gives at least this much light (about a
/// quarter of the sky's light at night).
const MIN_IRRADIANCE: f32 = 0.008;
/// Reach of a light, metres: at least, at most.
const RANGE_M: (f32, f32) = (1.5, 14.0);

/// One light as the trace sees it (std430, 32 B).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuLight {
    /// Centre (grid-local cells), w = reach (cells).
    pub pos: [f32; 4],
    /// Intensity (linear RGB, cells²: a surface `d` cells away receives
    /// `col / d²`), w = radius of the glowing lump (cells, for soft shadows), negative
    /// for a flame.
    pub col: [f32; 4],
}

/// A light source before layout: centre (grid-local cells), radius of the
/// lump (cells) and intensity (see [`GpuLight::col`]).
#[derive(Copy, Clone, Debug)]
pub struct Source {
    pub centre: Vec3,
    pub radius: f32,
    pub intensity: Vec3,
    /// A flame: its light flickers and wanders a little.
    pub flicker: bool,
}

impl Source {
    /// The light of glowing cells, moved by `shift` (None: it has none, or
    /// belongs to a flame).
    pub(crate) fn of(l: &papinvox_core::lights::BrickLight, shift: Vec3) -> Option<Self> {
        (l.cells > 0 && l.wick.is_none()).then(|| Self { centre: l.centre + shift, radius: l.half.max_element(), intensity: l.intensity(), flicker: false })
    }

    /// The light of a whole flame.
    pub(crate) fn flame(f: &papinvox_core::lights::Flame) -> Self {
        Self { centre: f.heart(), radius: f.radius(), intensity: f.intensity(), flicker: true }
    }
}

/// A flame's light at `time` seconds: it flickers and wanders a little with
/// the tongues of fire. Flames side by side keep their own time, and one
/// that is carried along does not skip.
pub(crate) fn flicker(l: &GpuLight, time: f32) -> GpuLight {
    let p = Vec3::new(l.pos[0], l.pos[1], l.pos[2]);
    let s = p.dot(Vec3::new(0.071, 0.053, 0.089));
    let wave = |hz: f32, k: f32| (time * hz + s * k).sin();
    // (slowly: every shadow swings with it, many times as far)
    let lean = Vec3::new(wave(3.7, 1.0) + 0.5 * wave(6.1, 2.1), 1.2 * wave(5.3, 1.3), wave(3.1, 1.7) + 0.5 * wave(6.7, -1.0));
    let glow = 1.0 + 0.17 * wave(9.1, 1.0) * wave(5.3, 1.7) + 0.09 * wave(19.0, 2.3) + 0.08 * wave(3.1, 0.7);
    let at = p + lean * (0.12 * l.col[3].abs());
    GpuLight { pos: [at.x, at.y, at.z, l.pos[3]], col: [l.col[0] * glow, l.col[1] * glow, l.col[2] * glow, l.col[3]] }
}

/// The lights and their grid, ready to upload.
pub struct Layout {
    pub lights: Vec<GpuLight>,
    /// Per grid cell `(first index << 8) | count`, then the index lists; the
    /// first index counts from the start of this array.
    pub grid: Vec<u32>,
    /// Grid cells along each axis.
    pub dims: IVec3,
    /// Edge of a grid cell, cells.
    pub cell: f32,
    /// Low corner of the grid (grid-local cells).
    pub origin: IVec3,
}

fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// Lay out `sources` over the box of `size` cells from `origin`,
/// `cells_per_metre` cells to the metre.
pub fn layout(sources: &[Source], origin: IVec3, size: IVec3, cells_per_metre: f32) -> Layout {
    let cell = LIGHT_CELL_M * cells_per_metre;
    let o = origin.as_vec3();
    let dims = (size.as_vec3() / cell).ceil().as_ivec3().max(IVec3::ONE);
    let mut src: Vec<&Source> = sources.iter().filter(|s| luminance(s.intensity) > 0.0).collect();
    if src.len() > MAX_LIGHTS {
        src.sort_by(|a, b| luminance(b.intensity).total_cmp(&luminance(a.intensity)));
        src.truncate(MAX_LIGHTS);
    }
    let lights: Vec<GpuLight> = src
        .iter()
        .map(|s| {
            let reach = (luminance(s.intensity) / MIN_IRRADIANCE).sqrt().clamp(RANGE_M.0 * cells_per_metre, RANGE_M.1 * cells_per_metre);
            GpuLight {
                pos: [s.centre.x, s.centre.y, s.centre.z, reach],
                col: [s.intensity.x, s.intensity.y, s.intensity.z, if s.flicker { -s.radius.max(0.5) } else { s.radius }],
            }
        })
        .collect();
    // per grid cell: (how much it gets from the light at its centre, light)
    let mut lists: FastMap<u32, Vec<(f32, u32)>> = FastMap::default();
    for (i, l) in lights.iter().enumerate() {
        let c = Vec3::new(l.pos[0], l.pos[1], l.pos[2]);
        let reach = l.pos[3];
        let lo = ((c - o - Vec3::splat(reach)) / cell).floor().as_ivec3().max(IVec3::ZERO);
        let hi = ((c - o + Vec3::splat(reach)) / cell).floor().as_ivec3().min(dims - IVec3::ONE);
        let lum = luminance(Vec3::new(l.col[0], l.col[1], l.col[2]));
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let g = IVec3::new(x, y, z);
                    let bmin = o + g.as_vec3() * cell;
                    let near = c.clamp(bmin, bmin + Vec3::splat(cell));
                    if near.distance_squared(c) > reach * reach {
                        continue;
                    }
                    let d2 = (bmin + Vec3::splat(cell * 0.5)).distance_squared(c).max(1.0);
                    let k = (x + y * dims.x + z * dims.x * dims.y) as u32;
                    lists.entry(k).or_default().push((lum / d2, i as u32));
                }
            }
        }
    }
    let n = (dims.x * dims.y * dims.z) as usize;
    let mut grid = vec![0u32; n];
    let mut keys: Vec<u32> = lists.keys().copied().collect();
    keys.sort_unstable();
    for k in keys {
        let list = lists.get_mut(&k).expect("listed cell");
        if list.len() > MAX_PER_CELL {
            // Sorting every candidate dominates the cost of dense moving
            // lights. Partition first, retaining the same tie break by id.
            let strongest = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
            list.select_nth_unstable_by(MAX_PER_CELL, strongest);
            list.truncate(MAX_PER_CELL);
            list.sort_unstable_by(strongest);
        }
        grid[k as usize] = ((grid.len() as u32) << 8) | list.len() as u32;
        grid.extend(list.iter().map(|e| e.1));
    }
    Layout { lights, grid, dims, cell, origin }
}

/// The light list and grid on the GPU (trace.wgsl `lights`, `light_grid`).
pub(crate) struct LightRes {
    pub(crate) list: wgpu::Buffer,
    pub(crate) grid: wgpu::Buffer,
    /// Capacities in entries.
    pub(crate) list_cap: usize,
    pub(crate) grid_cap: usize,
    /// Number of lights, grid dims and cell size of the uploaded layout.
    pub(crate) count: u32,
    pub(crate) dims: IVec3,
    pub(crate) cell: f32,
    pub(crate) origin: IVec3,
    /// What the uploaded layout was built from: the grid's light revision,
    /// and whether bodies had lights (they move, so then every frame).
    pub(crate) built: Option<(u64, bool)>,
    /// Lights of the near land past the box (grid-local cells), the box
    /// they are laid out over with the grid's, and what they came from (the
    /// window's corner and light revision).
    pub(crate) near: Vec<Source>,
    pub(crate) near_box: Option<(IVec3, IVec3)>,
    pub(crate) near_key: Option<(IVec3, u64)>,
    /// What burns on the near land past the box, brick by brick.
    pub(crate) near_flames: Vec<Flame>,
    /// The uploaded lights when there are flames among them (they change
    /// from frame to frame).
    pub(crate) lively: Vec<GpuLight>,
    /// Every whole flame, of the land and of bodies (grid-local cells).
    pub(crate) flames: Vec<Flame>,
    /// Finish bits (`papinvox_core::material::Finish::GLASS`, `POLISHED`) of
    /// what is about: on the near land past the box, and anywhere.
    pub(crate) near_finish: u8,
    pub(crate) finish: u8,
}

impl LightRes {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self {
            list: light_buffer(device, "lights", 64 * std::mem::size_of::<lights::GpuLight>()),
            grid: light_buffer(device, "light grid", 4096 * 4),
            list_cap: 64,
            grid_cap: 4096,
            count: 0,
            dims: IVec3::ONE,
            cell: 1.0,
            origin: IVec3::ZERO,
            built: None,
            near: vec![],
            near_box: None,
            near_key: None,
            near_flames: vec![],
            lively: vec![],
            flames: vec![],
            near_finish: 0,
            finish: 0,
        }
    }
}

pub(crate) fn light_buffer(device: &wgpu::Device, label: &str, bytes: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(64) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_light_is_listed_where_it_reaches() {
        let cpm = 20.0;
        let s = Source { centre: Vec3::new(100.0, 50.0, 100.0), radius: 3.0, intensity: Vec3::splat(40.0), flicker: false };
        let l = layout(&[s], IVec3::ZERO, IVec3::new(1280, 640, 1280), cpm);
        assert_eq!(l.lights.len(), 1);
        assert_eq!(l.dims, IVec3::new(32, 16, 32));
        let reach = l.lights[0].pos[3];
        assert!(reach >= RANGE_M.0 * cpm && reach <= RANGE_M.1 * cpm);
        let at = |p: Vec3| {
            let g = (p / l.cell).floor().as_ivec3();
            let h = l.grid[(g.x + g.y * l.dims.x + g.z * l.dims.x * l.dims.y) as usize];
            let (first, count) = ((h >> 8) as usize, (h & 0xFF) as usize);
            l.grid[first..first + count].to_vec()
        };
        assert_eq!(at(Vec3::new(100.0, 50.0, 100.0)), vec![0]);
        assert_eq!(at(Vec3::new(100.0 + reach * 0.9, 50.0, 100.0)), vec![0]);
        assert!(at(Vec3::new(1200.0, 600.0, 1200.0)).is_empty());
    }

    #[test]
    fn a_grid_past_the_box_lists_lights_from_its_corner() {
        let cpm = 20.0;
        let s = Source { centre: Vec3::new(-500.0, 30.0, 2000.0), radius: 2.0, intensity: Vec3::splat(40.0), flicker: false };
        let origin = IVec3::new(-800, -40, 1800);
        let l = layout(&[s], origin, IVec3::new(640, 320, 640), cpm);
        let g = ((s.centre - origin.as_vec3()) / l.cell).floor().as_ivec3();
        let h = l.grid[(g.x + g.y * l.dims.x + g.z * l.dims.x * l.dims.y) as usize];
        assert_eq!(h & 0xFF, 1);
        assert_eq!(l.grid[(h >> 8) as usize], 0);
        assert_eq!(l.lights[0].pos[0], -500.0);
    }

    #[test]
    fn a_flame_flickers_about_its_mean() {
        let l = GpuLight { pos: [40.0, 20.0, 60.0, 100.0], col: [8.0, 4.0, 1.0, -3.0] };
        let seen: Vec<f32> = (0..600).map(|i| flicker(&l, i as f32 / 60.0).col[0] / 8.0).collect();
        let mean = seen.iter().sum::<f32>() / seen.len() as f32;
        let (lo, hi) = seen.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        assert!((mean - 1.0).abs() < 0.03 && lo > 0.6 && lo < 0.85 && hi < 1.4 && hi > 1.15, "{lo} {mean} {hi}");
        let at = flicker(&l, 3.0).pos;
        assert!((at[0] - 40.0).abs() < 1.5 && at[3] == 100.0);
    }

    #[test]
    fn a_crowded_cell_keeps_the_strongest() {
        let srcs: Vec<Source> = (0..40)
            .map(|i| Source { centre: Vec3::new(10.0 + i as f32, 10.0, 10.0), radius: 1.0, intensity: Vec3::splat(1.0 + i as f32), flicker: false })
            .collect();
        let l = layout(&srcs, IVec3::ZERO, IVec3::splat(200), 10.0);
        let h = l.grid[0];
        assert_eq!(h & 0xFF, MAX_PER_CELL as u32);
        let first = (h >> 8) as usize;
        // what reaches the cell most: the near ones, not the far bright one
        let kept = &l.grid[first..first + MAX_PER_CELL];
        assert!(kept.contains(&1) && !kept.contains(&39), "{kept:?}");
    }
}
