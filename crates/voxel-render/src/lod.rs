//! The coarse levels of `voxel_core::lod` on the GPU: one storage buffer
//! (binding 29) with, level after level, its group table and then its brick
//! pool with room to grow. `trace.wgsl` reads it with the rows of
//! [`Params::lod`].

use super::*;
use voxel_core::lod::{Lod, MAX_LEVELS};

/// Words added to each level's pool for edits before it must be laid out again.
const POOL_SPARE: usize = 1 << 16;

/// How far an upload of the levels has got: level, part (0 the group
/// table, 1 the pool) and word in it.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Cursor {
    level: usize,
    part: usize,
    word: usize,
}

pub(crate) struct LodRes {
    pub buf: wgpu::Buffer,
    /// Per level: group table base, pool base and pool capacity, in words.
    slots: Vec<(usize, usize, usize)>,
    /// Per level three rows: origin (cells) and shift; dims (bricks) and
    /// table base; pool base.
    pub rows: [[i32; 4]; 3 * MAX_LEVELS],
}

impl LodRes {
    /// No levels (a small buffer, so that the binding is valid).
    pub fn empty(device: &wgpu::Device) -> Self {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lod"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { buf, slots: Vec::new(), rows: [[0; 4]; 3 * MAX_LEVELS] }
    }

    pub fn levels(&self) -> usize {
        self.slots.len()
    }

    /// Lay out and upload `lod`: as many levels, finest first, as the
    /// device lets one buffer hold.
    pub fn build(device: &wgpu::Device, queue: &wgpu::Queue, lod: &Lod) -> Self {
        let mut res = Self::layout(device, lod, None);
        let mut cursor = Cursor::default();
        res.upload(queue, lod, &mut cursor, usize::MAX);
        res
    }

    /// The buffer and the rows for `lod`, nothing in it yet: fill it with
    /// [`Self::upload`]. `spare` is used instead of a new buffer when it is
    /// large enough (making and freeing 200 MB held frames up by tens of ms).
    pub fn layout(device: &wgpu::Device, lod: &Lod, spare: Option<wgpu::Buffer>) -> Self {
        let limit = (device.limits().max_storage_buffer_binding_size as u64).min(device.limits().max_buffer_size) as usize / 4;
        let mut slots = vec![];
        let mut end = 0usize;
        for l in &lod.levels {
            let table = l.grid.groups.len();
            let cap = l.grid.pool_words() + l.grid.pool_words() / 4 + POOL_SPARE;
            if end + table + cap > limit {
                break; // the rest would not fit: drawn as far as the levels that do
            }
            slots.push((end, end + table, cap));
            end += table + cap;
        }
        if slots.is_empty() {
            return Self::empty(device);
        }
        let buf = match spare {
            Some(b) if b.size() >= (end * 4) as u64 => b,
            _ => device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("lod"),
                // a little room, so that the next windows can reuse it
                size: (end * 4 + end / 2) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };
        let mut rows = [[0; 4]; 3 * MAX_LEVELS];
        for (k, (&(table, pool, _), l)) in slots.iter().zip(&lod.levels).enumerate() {
            let (o, d) = (l.spec.origin, l.grid.dims);
            rows[3 * k] = [o.x, o.y, o.z, l.spec.shift as i32];
            rows[3 * k + 1] = [d.x, d.y, d.z, table as i32];
            rows[3 * k + 2] = [pool as i32, 0, 0, 0];
        }
        Self { buf, slots, rows }
    }

    /// Send up to `budget` more bytes of `lod` from where `cursor` is (level
    /// by level: its group table, then its pool). True once all of it is
    /// sent.
    pub fn upload(&mut self, queue: &wgpu::Queue, lod: &Lod, cursor: &mut Cursor, mut budget: usize) -> bool {
        while let (Some(&(table, pool, _)), Some(l)) = (self.slots.get(cursor.level), lod.levels.get(cursor.level)) {
            let (words, base) = if cursor.part == 0 { (&l.grid.groups[..], table) } else { (&l.grid.pool[..], pool) };
            let left = words.len().saturating_sub(cursor.word);
            let n = left.min(budget / 4);
            if n > 0 {
                let w = &words[cursor.word..cursor.word + n];
                queue.write_buffer(&self.buf, ((base + cursor.word) * 4) as u64, bytemuck::cast_slice(w));
                cursor.word += n;
                budget -= n * 4;
            }
            if cursor.word < words.len() {
                return false;
            }
            cursor.word = 0;
            cursor.part += 1;
            if cursor.part == 2 {
                cursor.part = 0;
                cursor.level += 1;
            }
        }
        true
    }

    /// Send the changes `up` of level `k`. False when its pool outgrew the
    /// room it has (lay everything out again then).
    pub fn apply(&mut self, queue: &wgpu::Queue, lod: &Lod, k: usize, up: &Upload) -> bool {
        let (Some(&(table, pool, cap)), Some(l)) = (self.slots.get(k), lod.levels.get(k)) else { return true };
        if l.grid.pool_words() > cap {
            return false;
        }
        let words = &l.grid.pool;
        let mut ranges = up.pool_ranges.clone();
        ranges.sort_unstable();
        let mut i = 0;
        while i < ranges.len() {
            let (off, mut end) = (ranges[i].0 as usize, (ranges[i].0 + ranges[i].1) as usize);
            i += 1;
            while i < ranges.len() && ranges[i].0 as usize <= end + 1024 {
                end = end.max((ranges[i].0 + ranges[i].1) as usize);
                i += 1;
            }
            queue.write_buffer(&self.buf, ((pool + off) * 4) as u64, bytemuck::cast_slice(&words[off..end]));
        }
        // entries after the records they point at
        for &(idx, _) in &up.index_entries {
            let idx = idx as usize;
            queue.write_buffer(&self.buf, ((table + idx) * 4) as u64, bytemuck::bytes_of(&l.grid.groups[idx]));
        }
        true
    }
}
