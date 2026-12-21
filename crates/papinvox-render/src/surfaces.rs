//! The densities around each brick in view, worked out once and kept
//! (trace.wgsl `density_row`): the shading of a pixel smooths the surface
//! over the 27 bricks around it, three dependent reads each, and the same
//! brick is under dozens of pixels frame after frame. And what rays from
//! the land's cells found (`find_place`), kept the same way.

use super::*;

/// Bricks kept, a power of two (trace.wgsl `surfaces`): three `vec4<u32>`
/// each, 12.6 MB in all.
const SLOTS: usize = 1 << 18;
/// Bricks along a side of the regions that edits mark (trace.wgsl
/// `REGION_SHIFT`).
const REGION_SHIFT: u32 = 3;
/// Marks, a power of two, behind the slots: a region has the one its corner
/// hashes to.
const MARKS: usize = 1 << 12;

pub(crate) struct Surfaces {
    pub(crate) buf: wgpu::Buffer,
    marks: Vec<u32>,
    /// Part of every key: nothing kept under an older one is found again.
    pub(crate) epoch: u32,
}

/// The mark of region `r` (trace.wgsl `region_mark`).
fn mark_of(r: IVec3) -> usize {
    let r = r.as_uvec3();
    let h = r.x.wrapping_mul(0x9e37_79b1) ^ r.y.wrapping_mul(0x85eb_ca6b) ^ r.z.wrapping_mul(0xc2b2_ae35);
    (h ^ (h >> 15)) as usize & (MARKS - 1)
}

impl Surfaces {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self { buf: lights::light_buffer(device, "surface densities", SLOTS * 48 + MARKS * 4), marks: vec![0; MARKS], epoch: 1 }
    }

    /// Everything may have changed (another window, another level).
    pub(crate) fn forget(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// A grid (the world's, the near land's or a coarse level's) changed by
    /// `up`: what is kept for the bricks beside its edits is stale. (A mark
    /// is shared by the levels; one too many only costs a new look.)
    pub(crate) fn changed(&mut self, queue: &wgpu::Queue, up: &Upload) {
        match up.terrain_bounds {
            Some(cells) => self.edited(queue, cells),
            None if up.index_entries.is_empty() && up.pool_ranges.is_empty() => {}
            None => self.forget(),
        }
    }

    /// The cells in `[lo, hi)` of a grid changed.
    fn edited(&mut self, queue: &wgpu::Queue, (lo, hi): (IVec3, IVec3)) {
        // the bricks that have an edited one around them
        let region = |brick: IVec3| -> IVec3 { brick >> REGION_SHIFT };
        let (a, b) = (region((lo >> 3) - 1), region(((hi - 1) >> 3) + 1));
        let n = b - a + 1;
        if n.x as i64 * n.y as i64 * n.z as i64 > MARKS as i64 / 4 {
            self.forget();
            return;
        }
        let mut span = (MARKS, 0);
        for z in a.z..=b.z {
            for y in a.y..=b.y {
                for x in a.x..=b.x {
                    let i = mark_of(IVec3::new(x, y, z));
                    self.marks[i] = self.marks[i].wrapping_add(1);
                    span = (span.0.min(i), span.1.max(i + 1));
                }
            }
        }
        queue.write_buffer(&self.buf, ((SLOTS * 12 + span.0) * 4) as u64, bytemuck::cast_slice(&self.marks[span.0..span.1]));
    }
}

/// Entries of [`Places`], a power of two: 32 MB, room for the cells of a
/// 1080p view three times over (with fewer, two in view fight for a slot and
/// one of them is traced each frame).
const PLACES: usize = 1 << 22;
/// How far the key light turns (degrees) before the places look at it again:
/// a shadow 20 m long moves 3.5 cm (as `SUN_MAP_TURN_DEG`).
const PLACES_TURN_DEG: f32 = 0.1;

/// Whether the sun reaches the faces past the sun map, and the sky the cells
/// (trace.wgsl `places`).
pub(crate) struct Places {
    pub(crate) buf: wgpu::Buffer,
    /// Counts what makes every entry worth another look; 16 bits.
    pub(crate) epoch: u32,
    /// The light the entries are for, and the last frame's.
    light: Option<(Vec3, Vec3)>,
}

impl Places {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self { buf: lights::light_buffer(device, "kept places", PLACES * 8), epoch: 1, light: None }
    }

    /// The entries serve on until each has been looked at again.
    pub(crate) fn stale(&mut self) {
        self.epoch = (self.epoch + 1) & 0xffff;
    }

    /// The key light shines from `dir` this frame.
    pub(crate) fn follow_sun(&mut self, dir: Vec3) {
        let Some((kept, last)) = self.light else {
            self.light = Some((dir, dir));
            return;
        };
        let turned = kept.dot(dir) < PLACES_TURN_DEG.to_radians().cos() || (last == dir && kept != dir);
        if turned {
            self.stale();
        }
        self.light = Some((if turned { dir } else { kept }, dir));
    }
}
