//! The densities around each brick in view, worked out once and kept
//! (trace.wgsl `density_row`): the shading of a pixel smooths the surface
//! over the 27 bricks around it, three dependent reads each, and the same
//! brick is under dozens of pixels frame after frame.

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
    /// The marks changed since the graphics card was told ([`Self::flush`]).
    news: std::ops::Range<usize>,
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
        Self { buf: storage_buffer(device, "surface densities", SLOTS * 48 + MARKS * 4), marks: vec![0; MARKS], news: 0..0, epoch: 1 }
    }

    /// Everything may have changed (another window, another level).
    pub(crate) fn forget(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// A grid (the world's, the near land's or a coarse level's) changed by
    /// `up`: what is kept for the bricks beside its edits is stale. (A mark
    /// is shared by the levels; one too many only costs a new look.) Where
    /// only water ran the densities are what they were.
    pub(crate) fn changed(&mut self, up: &Upload) {
        for t in up.touched.iter().filter(|t| t.shape) {
            self.edited(t.lo, t.hi);
        }
    }

    /// The marks for the next frame, all at once.
    pub(crate) fn flush(&mut self, queue: &wgpu::Queue) {
        let news = std::mem::take(&mut self.news);
        if !news.is_empty() {
            queue.write_buffer(&self.buf, ((SLOTS * 12 + news.start) * 4) as u64, bytemuck::cast_slice(&self.marks[news]));
        }
    }

    /// The cells in `[lo, hi)` of a grid changed.
    fn edited(&mut self, lo: IVec3, hi: IVec3) {
        // the bricks that have an edited one around them
        let region = |brick: IVec3| -> IVec3 { brick >> REGION_SHIFT };
        let (a, b) = (region((lo >> 3) - 1), region(((hi - 1) >> 3) + 1));
        let n = b - a + 1;
        if n.x as i64 * n.y as i64 * n.z as i64 > MARKS as i64 / 4 {
            self.forget();
            return;
        }
        for z in a.z..=b.z {
            for y in a.y..=b.y {
                for x in a.x..=b.x {
                    let i = mark_of(IVec3::new(x, y, z));
                    self.marks[i] = self.marks[i].wrapping_add(1);
                    self.news = if self.news.is_empty() { i..i + 1 } else { self.news.start.min(i)..self.news.end.max(i + 1) };
                }
            }
        }
    }
}
