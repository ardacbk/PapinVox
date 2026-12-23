//! Land past the box on the GPU: the coarse levels of `papinvox_core::lod`
//! in one storage buffer, and the far land in fine cells round the eye in
//! another ([`Land`]): it follows the eye without the coarse ones. A buffer
//! holds, level after level, its group table and then its brick pool with
//! room to grow. `trace.wgsl` reads them with the rows of [`Params::lod`].

use super::*;
use crate::mirror::{joined, write};
use papinvox_core::lod::{Level, MAX_LEVELS};

/// Words added to each level's pool for edits before it must be laid out again.
const POOL_SPARE: usize = 1 << 16;
/// Pool records at most this many words apart are uploaded in one write.
const WRITE_GAP_WORDS: usize = 1024;

/// How far an upload of the levels has got: level, part (0 the group
/// table, 1 the pool) and word in it.
#[derive(Clone, Copy, Debug, Default)]
struct Cursor {
    level: usize,
    part: usize,
    word: usize,
}

struct Slot {
    /// Where its group table and its pool begin and how long the pool may
    /// get, in words.
    table: usize,
    pool: usize,
    capacity: usize,
}

/// Three rows a level: origin (cells) and shift; dims (bricks) and table
/// base; pool base.
pub(crate) type LevelRows = [[i32; 4]; 3];

/// Levels laid out in a buffer.
struct Laid {
    buf: wgpu::Buffer,
    slots: Vec<Slot>,
    rows: Vec<LevelRows>,
}

impl Laid {
    /// The buffer and the rows for as many of `levels`, finest first, as the
    /// device lets one buffer hold; nothing in it yet. `spare` is used
    /// instead of a new buffer when it is large enough (making and freeing
    /// 200 MB held frames up by tens of ms).
    fn new(device: &wgpu::Device, levels: &[Level], spare: Option<wgpu::Buffer>) -> Self {
        let limit = (device.limits().max_storage_buffer_binding_size as u64).min(device.limits().max_buffer_size) as usize / 4;
        let (mut slots, mut rows) = (vec![], vec![]);
        let mut end = 0;
        for l in levels.iter().take(MAX_LEVELS) {
            let (table, pool) = (end, end + l.grid.groups.len());
            let capacity = l.grid.pool_words() * 5 / 4 + POOL_SPARE;
            if pool + capacity > limit {
                break; // the rest would not fit: drawn as far as the levels that do
            }
            end = pool + capacity;
            slots.push(Slot { table, pool, capacity });
            let (o, d) = (l.spec.origin, l.grid.dims);
            rows.push([[o.x, o.y, o.z, l.spec.shift as i32], [d.x, d.y, d.z, table as i32], [pool as i32, 0, 0, 0]]);
        }
        // (a little room, so that the next windows can reuse it)
        let buf = spare.filter(|b| b.size() >= end as u64 * 4).unwrap_or_else(|| storage_buffer(device, "land past the box", end * 4 + end / 2));
        Self { buf, slots, rows }
    }

    /// Send up to `budget` more bytes of `levels` from where `cursor` is
    /// (level by level: its group table, then its pool). True once all of
    /// it is sent.
    fn upload(&self, queue: &wgpu::Queue, levels: &[Level], cursor: &mut Cursor, mut budget: usize) -> bool {
        while let (Some(slot), Some(l)) = (self.slots.get(cursor.level), levels.get(cursor.level)) {
            let (words, base) = if cursor.part == 0 { (&l.grid.groups[..], slot.table) } else { (&l.grid.pool[..], slot.pool) };
            let n = words.len().saturating_sub(cursor.word).min(budget / 4);
            write(queue, &self.buf, base + cursor.word, &words[cursor.word..cursor.word + n]);
            cursor.word += n;
            budget -= n * 4;
            if cursor.word < words.len() {
                return false;
            }
            *cursor = if cursor.part == 0 { Cursor { part: 1, word: 0, ..*cursor } } else { Cursor { level: cursor.level + 1, ..Default::default() } };
        }
        true
    }

    /// Send the changes `up` of level `k`. False when its pool outgrew the
    /// room it has (lay everything out again then).
    fn apply(&self, queue: &wgpu::Queue, levels: &[Level], k: usize, up: &Upload) -> bool {
        let (Some(slot), Some(l)) = (self.slots.get(k), levels.get(k)) else { return true };
        if l.grid.pool_words() > slot.capacity {
            return false;
        }
        for r in joined(&up.pool_ranges, WRITE_GAP_WORDS) {
            write(queue, &self.buf, slot.pool + r.start, &l.grid.pool[r]);
        }
        // entries after the records they point at
        for &(i, _) in &up.index_entries {
            write(queue, &self.buf, slot.table + i as usize, &l.grid.groups[i as usize..][..1]);
        }
        true
    }
}

/// Levels drawn, and the next ones on their way over several frames (sending
/// 200 MB at once held a frame up 87-148 ms).
pub(crate) struct Land {
    drawn: Laid,
    sending: Option<(Laid, Cursor)>,
    /// The buffer of the ones last replaced, for the next.
    spare: Option<wgpu::Buffer>,
}

impl Land {
    pub(crate) fn none(device: &wgpu::Device) -> Self {
        Self { drawn: Laid::new(device, &[], None), sending: None, spare: None }
    }

    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.drawn.buf
    }

    pub(crate) fn rows(&self) -> &[LevelRows] {
        &self.drawn.rows
    }

    pub(crate) fn sending(&self) -> bool {
        self.sending.is_some()
    }

    /// Replace the levels drawn with `levels`, once [`Self::upload`] has
    /// sent them.
    pub(crate) fn stage(&mut self, device: &wgpu::Device, levels: &[Level]) {
        let spare = self.sending.take().map(|(laid, _)| laid.buf).or_else(|| self.spare.take());
        self.sending = Some((Laid::new(device, levels, spare), Cursor::default()));
    }

    /// Draw no levels. Returns the rows of those drawn before.
    pub(crate) fn clear(&mut self, device: &wgpu::Device) -> Vec<LevelRows> {
        self.sending = None;
        self.draw(Laid::new(device, &[], None))
    }

    fn draw(&mut self, laid: Laid) -> Vec<LevelRows> {
        let old = std::mem::replace(&mut self.drawn, laid);
        self.spare = Some(old.buf);
        old.rows
    }

    /// Send up to `budget` bytes of the staged levels. Once all is sent they
    /// are drawn: the rows of those drawn before.
    pub(crate) fn upload(&mut self, queue: &wgpu::Queue, levels: &[Level], budget: usize) -> Option<Vec<LevelRows>> {
        let (laid, cursor) = self.sending.as_mut()?;
        if !laid.upload(queue, levels, cursor, budget) {
            return None;
        }
        let (laid, _) = self.sending.take()?;
        Some(self.draw(laid))
    }

    /// Send the changes `up` of level `k`, to the staged levels while there
    /// are some. False when they have outgrown their buffer.
    pub(crate) fn apply(&self, queue: &wgpu::Queue, levels: &[Level], k: usize, up: &Upload) -> bool {
        self.sending.as_ref().map_or(&self.drawn, |(laid, _)| laid).apply(queue, levels, k, up)
    }
}
