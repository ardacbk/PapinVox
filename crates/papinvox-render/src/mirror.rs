//! The GPU's copy of the world: the brick index and pool of
//! [`GpuGrid`], and the loose bodies that stand in it.

use super::*;
use papinvox_core::raycast::BodySlot;

#[derive(Default, Clone, Debug)]
pub struct UploadStats {
    pub total_bytes: u64,
    pub last_bytes: u64,
    pub pool_reallocs: u32,
    pub writes: u64,
}

/// Pool records at most this many words apart are uploaded in one write.
const POOL_WRITE_GAP_WORDS: usize = 4096;

pub(crate) struct Mirror {
    /// Terrain groups, then the bodies' index.
    pub(crate) index: wgpu::Buffer,
    index_capacity: usize,
    pub(crate) pool: wgpu::Buffer,
    /// In words.
    pool_capacity: usize,
    pub(crate) bodies: wgpu::Buffer,
    body_capacity: usize,
    /// Bodies drawn.
    pub(crate) body_count: u32,
    poses: Vec<(BodySlot, (Vec3, glam::Quat))>,
    pub(crate) stats: UploadStats,
}

fn body_buffer(device: &wgpu::Device, n: usize) -> wgpu::Buffer {
    storage_buffer(device, "bodies", n * std::mem::size_of::<GpuBody>())
}

/// The records `ranges` (offset and length in words), those at most `gap`
/// words apart joined into one write: the pool here is an exact copy of the
/// GPU's, so the words between them can be written again as they are.
pub(crate) fn joined(ranges: &[(u32, u32)], gap: usize) -> Vec<std::ops::Range<usize>> {
    let mut sorted: Vec<_> = ranges.iter().map(|&(off, len)| off as usize..(off + len) as usize).collect();
    sorted.sort_unstable_by_key(|r| r.start);
    let mut out: Vec<std::ops::Range<usize>> = vec![];
    for r in sorted {
        match out.last_mut() {
            Some(last) if r.start <= last.end + gap => last.end = last.end.max(r.end),
            _ => out.push(r),
        }
    }
    out
}

impl Mirror {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid) -> Self {
        let index_capacity = grid.groups.len() + grid.body_index.len().max(4096);
        let pool_capacity = (grid.pool_words() * 3 / 2).max(1 << 18);
        let body_capacity = 16;
        let bytes = ((grid.groups.len() + grid.pool.len()) * 4) as u64;
        let mirror = Self {
            index: storage_buffer(device, "brick index", index_capacity * 4),
            index_capacity,
            pool: storage_buffer(device, "brick pool", pool_capacity * 4),
            pool_capacity,
            bodies: body_buffer(device, body_capacity),
            body_capacity,
            body_count: 0,
            poses: Vec::new(),
            stats: UploadStats { total_bytes: bytes, last_bytes: bytes, ..Default::default() },
        };
        write(queue, &mirror.index, 0, &grid.groups);
        write(queue, &mirror.index, grid.groups.len(), &grid.body_index);
        write(queue, &mirror.pool, 0, &grid.pool);
        mirror
    }

    /// Send what `up` changed of `grid`. Returns whether a buffer was
    /// replaced by a larger one.
    pub(crate) fn apply(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid, up: &Upload) -> bool {
        let mut words = 0;
        let mut replaced = false;
        if grid.pool_words() > self.pool_capacity {
            self.pool_capacity = grid.pool_words() * 3 / 2;
            self.pool = storage_buffer(device, "brick pool", self.pool_capacity * 4);
            words += write(queue, &self.pool, 0, &grid.pool);
            self.stats.pool_reallocs += 1;
            replaced = true;
        } else {
            for r in joined(&up.pool_ranges, POOL_WRITE_GAP_WORDS) {
                words += write(queue, &self.pool, r.start, &grid.pool[r]);
            }
        }
        if up.bodies_changed {
            let need = grid.groups.len() + grid.body_index.len();
            let grew = need > self.index_capacity;
            if grew {
                self.index_capacity = need * 3 / 2;
                self.index = storage_buffer(device, "brick index", self.index_capacity * 4);
                words += write(queue, &self.index, 0, &grid.groups);
                replaced = true;
            }
            let all = 0..grid.body_index.len();
            let range = up.body_index_range.clone().filter(|_| !grew).unwrap_or(all);
            // Several simulation ticks can precede a draw. Use the latest
            // words and clip an earlier request if later bodies shrank.
            let end = range.end.min(grid.body_index.len());
            if range.start < end {
                words += write(queue, &self.index, grid.groups.len() + range.start, &grid.body_index[range.start..end]);
                self.stats.writes += 1;
            }
        }
        // Index entries are written after the pool data they point at, in the
        // same queue, so the GPU never sees an entry pointing at stale content.
        let mut entries = up.index_entries.clone();
        entries.sort_unstable_by_key(|e| e.0);
        entries.dedup_by_key(|e| e.0);
        for run in entries.chunk_by(|a, b| b.0 == a.0 + 1) {
            let data: Vec<u32> = run.iter().map(|e| e.1).collect();
            words += write(queue, &self.index, run[0].0 as usize, &data);
            self.stats.writes += 1;
        }
        self.stats.last_bytes = words as u64 * 4;
        self.stats.total_bytes += self.stats.last_bytes;
        replaced
    }

    /// The bodies stand at `poses`. Returns whether anything moved, and
    /// whether the buffer was replaced by a larger one.
    pub(crate) fn place_bodies(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, grid: &GpuGrid, poses: &[(Vec3, glam::Quat)]) -> (bool, bool) {
        let scene = grid.body_slots.iter().copied().zip(poses.iter().copied());
        if self.poses.iter().copied().eq(scene.clone()) {
            return (false, false);
        }
        self.poses.clear();
        self.poses.extend(scene);
        self.body_count = self.poses.len() as u32;
        let data = with_bvh(&gpu_bodies(grid, &poses[..self.poses.len()]));
        let grew = data.len() > self.body_capacity;
        if grew {
            self.body_capacity = data.len().next_power_of_two();
            self.bodies = body_buffer(device, self.body_capacity);
        }
        if !data.is_empty() {
            queue.write_buffer(&self.bodies, 0, bytemuck::cast_slice(&data));
        }
        (true, grew)
    }
}

/// Write `data` from word `at` on. Returns its length.
pub(crate) fn write(queue: &wgpu::Queue, buffer: &wgpu::Buffer, at: usize, data: &[u32]) -> usize {
    if !data.is_empty() {
        queue.write_buffer(buffer, at as u64 * 4, bytemuck::cast_slice(data));
    }
    data.len()
}

#[cfg(test)]
mod tests {
    #[test]
    fn records_close_together_go_up_in_one_write() {
        let ranges = [(100, 10), (0, 4), (120, 5), (112, 2), (500, 1)];
        assert_eq!(super::joined(&ranges, 10), [0..4, 100..125, 500..501]);
        assert_eq!(super::joined(&ranges, 1000), std::slice::from_ref(&(0..501)));
        assert!(super::joined(&[], 10).is_empty());
    }
}
