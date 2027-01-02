//! Ray traversal.
//!
//! * [`raycast_reference`]: plain single-level Amanatides–Woo DDA over cells,
//!   reading the sparse [`World`] directly. This is the independent reference.
//! * [`GpuGrid`]: the exact byte layout uploaded to the GPU (brick index +
//!   brick pool of packed u16 pairs) and [`GpuGrid::raycast`], a line-by-line
//!   CPU mirror of the WGSL two-level traversal in `papinvox-render`.
//!
//! Units: 1.0 = one cell (10 cm). `t` is the distance along a normalised dir.
//! Conventions shared by both:
//! * half-open cells: cell c covers [c, c+1);
//! * exact ties between axes advance all tied axes together;
//! * the reported normal uses axis priority x > y > z among tied axes;
//! * a ray starting inside a solid cell hits it at t = 0 with normal 0.

use crate::fasthash::{FastMap, FastSet};
use crate::lights::{brick_sources, dense_sources, BrickLight, FuelParts, Sources};
use crate::material::{blocks_ray, holds_still, Finish, Glow};
use crate::packed::{rays, Packed, PackedBrick};
use crate::world::{Brick, MaterialId, World, AIR, BRICK};
use glam::{IVec3, Vec3};
use hashbrown::HashTable;

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Hit {
    pub cell: IVec3,
    pub normal: IVec3,
    pub t: f32,
    pub material: MaterialId,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum RayResult {
    Hit(Hit),
    Miss,
    StepLimit,
}

impl RayResult {
    pub fn hit(&self) -> Option<Hit> {
        match self {
            RayResult::Hit(h) => Some(*h),
            _ => None,
        }
    }
}

#[inline]
fn inv_dir(d: Vec3) -> Vec3 {
    Vec3::new(
        if d.x != 0.0 { 1.0 / d.x } else { f32::INFINITY },
        if d.y != 0.0 { 1.0 / d.y } else { f32::INFINITY },
        if d.z != 0.0 { 1.0 / d.z } else { f32::INFINITY },
    )
}

/// Slab test against [lo, hi). Returns (t_enter, t_exit, entry_axis).
fn slab(o: Vec3, inv: Vec3, lo: Vec3, hi: Vec3) -> (f32, f32, i32) {
    let mut t0 = f32::NEG_INFINITY;
    let mut t1 = f32::INFINITY;
    let mut axis = -1;
    for a in 0..3 {
        if inv[a].is_infinite() {
            if o[a] < lo[a] || o[a] >= hi[a] {
                return (1.0, 0.0, -1);
            }
            continue;
        }
        let ta = (lo[a] - o[a]) * inv[a];
        let tb = (hi[a] - o[a]) * inv[a];
        let (n, f) = if ta < tb { (ta, tb) } else { (tb, ta) };
        if n > t0 {
            t0 = n;
            axis = a as i32;
        }
        t1 = t1.min(f);
    }
    (t0, t1, axis)
}

/// Next boundary distance for each axis, computed fresh from the integer cell
/// (no accumulation) so every implementation produces bit-identical values.
#[inline]
fn next_t(cell: IVec3, scale: i32, step: IVec3, o: Vec3, inv: Vec3) -> Vec3 {
    let mut r = Vec3::splat(f32::INFINITY);
    for a in 0..3 {
        if step[a] != 0 {
            let b = (cell[a] + if step[a] > 0 { 1 } else { 0 }) * scale;
            r[a] = (b as f32 - o[a]) * inv[a];
        }
    }
    r
}

/// Advance: returns (t, mask of tied axes, first axis by priority).
#[inline]
fn advance(tm: Vec3) -> (f32, IVec3, usize) {
    let m = tm.x.min(tm.y).min(tm.z);
    let mask = IVec3::new((tm.x == m) as i32, (tm.y == m) as i32, (tm.z == m) as i32);
    let first = if mask.x != 0 {
        0
    } else if mask.y != 0 {
        1
    } else {
        2
    };
    (m, mask, first)
}

/// Direction-aware cell lookup: a point exactly on a boundary belongs to the
/// cell the ray is moving *into* (consistent with the tie rule).
#[inline]
fn cell_at(p: Vec3, step: IVec3) -> IVec3 {
    let mut c = p.floor().as_ivec3();
    for a in 0..3 {
        if step[a] < 0 {
            c[a] = p[a].ceil() as i32 - 1;
        }
    }
    c
}

#[inline]
fn sign(d: Vec3) -> IVec3 {
    IVec3::new(
        if d.x > 0.0 {
            1
        } else if d.x < 0.0 {
            -1
        } else {
            0
        },
        if d.y > 0.0 {
            1
        } else if d.y < 0.0 {
            -1
        } else {
            0
        },
        if d.z > 0.0 {
            1
        } else if d.z < 0.0 {
            -1
        } else {
            0
        },
    )
}

/// Independent reference: one cell at a time, inside the box [bmin, bmax).
pub fn raycast_reference(world: &World, bmin: IVec3, bmax: IVec3, o: Vec3, d: Vec3, max_steps: u32) -> RayResult {
    raycast_cells(world, bmin, bmax, o, d, max_steps, blocks_ray)
}

/// Like the solid pick, but stop at the first visible water surface too.
pub fn pick_liquid(world: &World, o: Vec3, d: Vec3, reach: f32) -> Option<Hit> {
    let pad = IVec3::splat(reach.ceil() as i32 + 1);
    let p = o.floor().as_ivec3();
    raycast_cells(world, p - pad, p + pad, o, d, 4096, |m| blocks_ray(m) || m == crate::material::ids::WATER).hit().filter(|h| h.t <= reach)
}

pub(crate) fn raycast_cells(world: &World, bmin: IVec3, bmax: IVec3, o: Vec3, d: Vec3, max_steps: u32, stops: impl Fn(MaterialId) -> bool) -> RayResult {
    raycast_through(|cell| world.material(cell), bmin, bmax, o, d, max_steps, stops)
}

/// [`raycast_cells`], the cells read by `material`: many short rays close
/// to one another share a [`crate::world::Cells`].
pub(crate) fn raycast_through(
    mut material: impl FnMut(IVec3) -> MaterialId,
    bmin: IVec3,
    bmax: IVec3,
    o: Vec3,
    d: Vec3,
    max_steps: u32,
    stops: impl Fn(MaterialId) -> bool,
) -> RayResult {
    let inv = inv_dir(d);
    let (t0, t1, entry_axis) = slab(o, inv, bmin.as_vec3(), bmax.as_vec3());
    let t_start = t0.max(0.0);
    if t1 < t_start {
        return RayResult::Miss;
    }
    let step = sign(d);
    let p = o + d * t_start;
    let mut cell = cell_at(p, step).clamp(bmin, bmax - IVec3::ONE);
    let mut normal = IVec3::ZERO;
    if t0 > 0.0 && entry_axis >= 0 {
        normal[entry_axis as usize] = -step[entry_axis as usize];
    }
    let mut t = t_start;
    for _ in 0..max_steps {
        let m = material(cell);
        if stops(m) {
            return RayResult::Hit(Hit { cell, normal, t, material: m });
        }
        let tm = next_t(cell, 1, step, o, inv);
        let (tn, mask, first) = advance(tm);
        t = tn;
        cell += step * mask;
        normal = IVec3::ZERO;
        normal[first] = -step[first];
        if cell.cmplt(bmin).any() || cell.cmpge(bmax).any() {
            return RayResult::Miss;
        }
    }
    RayResult::StepLimit
}

/// Independent reference for the renderer's water segment: distance
/// to the first WATER cell along the ray and to the first open non-water cell
/// after it (-1 = none), plus the opaque hit.
pub fn water_segment_reference(world: &World, bmin: IVec3, bmax: IVec3, o: Vec3, d: Vec3, max_steps: u32) -> (f32, f32, RayResult) {
    let (mut entry, mut exit) = (-1.0f32, -1.0f32);
    let inv = inv_dir(d);
    let (t0, t1, _) = slab(o, inv, bmin.as_vec3(), bmax.as_vec3());
    let mut t = t0.max(0.0);
    if t1 < t {
        return (entry, exit, RayResult::Miss);
    }
    let step = sign(d);
    let mut cell = cell_at(o + d * t, step).clamp(bmin, bmax - IVec3::ONE);
    for _ in 0..max_steps {
        let m = world.material(cell);
        if m == crate::material::ids::WATER {
            if entry < 0.0 {
                entry = t;
            }
        } else if entry >= 0.0 && exit < 0.0 && !blocks_ray(m) {
            exit = t;
        }
        if blocks_ray(m) {
            return (entry, exit, RayResult::Hit(Hit { cell, normal: IVec3::ZERO, t, material: m }));
        }
        let (tn, mask, _) = advance(next_t(cell, 1, step, o, inv));
        t = tn;
        cell += step * mask;
        if cell.cmplt(bmin).any() || cell.cmpge(bmax).any() {
            return (entry, exit, RayResult::Miss);
        }
    }
    (entry, exit, RayResult::StepLimit)
}

// ---------------------------------------------------------------------------
// GPU layout
// ---------------------------------------------------------------------------

/// Brick entry encoding (u32), in pages and in body indices:
/// * `0`                  → empty brick
/// * `UNIFORM | mat`      → whole brick is `mat`
/// * otherwise [`rays::entry`] → packed brick record in the pool (layout in
///   [`rays`])
pub const UNIFORM_BIT: u32 = 0x8000_0000;

/// Where in the pool the record of the brick entry `e` is, if it has one.
#[inline]
pub fn record_at(e: u32) -> Option<u32> {
    (e != 0 && e & UNIFORM_BIT == 0).then(|| (e & rays::ENTRY_AT) - 1)
}

/// Bricks per side of a group: the world grid is indexed in two levels,
/// a table with one entry per group of 4³ bricks (counted from the grid
/// origin), and 64-entry pages of brick entries for the groups that need them.
pub const GROUP: i32 = 4;
const PAGE: usize = (GROUP * GROUP * GROUP) as usize;
/// Masks of a page's bricks, a bit a brick (see [`page_bit`]) and two words
/// each, in front of its entries: which hold something that the wind does not
/// move, which hold more than air or are not full of water, which hold turf,
/// and which are not empty ([`BrickGrid::marks`]). What crosses many bricks
/// at once or looks for one kind of them needs no entry.
const MASKS: usize = 4;
const PAGE_MASK: usize = 2 * MASKS;

/// Word and bit of a page's slot `k` (`x + 4y + 16z`) in each mask: bit
/// `x + 8y + 4(z & 1)` of word `z / 2`, so that the eight bricks of an even
/// 2x2x2 cube are the bits 0x3333 of one word, shifted.
#[inline]
fn page_bit(k: usize) -> (usize, u32) {
    let (x, y, z) = (k % 4, k / 4 % 4, k / 16);
    (z / 2, 1 << (x + 8 * y + 4 * (z % 2)))
}

/// Group table entry encoding:
/// * `0`                  → all bricks of the group are empty (rays skip it)
/// * `UNIFORM | mat`      → all bricks are uniform `mat` (deep stone, open water)
/// * otherwise `offset+1` → a page of 64 brick entries at word `offset` of the
///   pool, brick `(x, y, z)` of the group at `x + 4y + 16z`, and just before
///   it their masks ([`PAGE_MASK`]).
#[inline]
fn is_page(g: u32) -> bool {
    g != 0 && g & UNIFORM_BIT == 0
}

/// The page that bricks are being put in one after the other: its group, the
/// words from the first to the last that changed (counted from its masks),
/// the box round its changed bricks, and whether something in it held still
/// in the wind before. A group is a chunk of the grid.
struct OpenPage {
    gi: usize,
    words: std::ops::Range<usize>,
    touched: Option<Touched>,
    still: bool,
}

impl OpenPage {
    fn of(gi: usize, still: bool) -> Self {
        Self { gi, words: 0..0, touched: None, still }
    }

    fn touch(&mut self, local: IVec3, shape: bool) {
        let one = Touched { lo: local * BRICK, hi: (local + 1) * BRICK, shape, still: false };
        self.touched = Some(self.touched.map_or(one, |t| t.with(&one)));
    }

    fn wrote(&mut self, at: usize) {
        self.words = if self.words.is_empty() { at..at + 1 } else { self.words.start.min(at)..self.words.end.max(at + 1) };
    }
}

/// What must be uploaded after an update.
#[derive(Debug, Clone, Default)]
pub struct Upload {
    pub index_entries: Vec<(u32, u32)>, // (group table index, entry)
    pub pool_ranges: Vec<(u32, u32)>,   // (word offset, word count)
    /// Where the terrain changed, a box in each chunk of the grid it did.
    pub touched: Vec<Touched>,
    pub pool_grew: bool,
    /// The body index region (after the group table) was rebuilt.
    pub bodies_changed: bool,
    /// Dirty words relative to the start of the body index. None requests the full region.
    pub body_index_range: Option<std::ops::Range<usize>>,
}

/// A box of changed terrain, grid-local cells (`hi` is past the last).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Touched {
    pub lo: IVec3,
    pub hi: IVec3,
    /// Some cell of it began or ceased to block rays or light: more changed
    /// than where water is or what a solid is made of. (Where there is or was
    /// glass, any change is one: light goes through it, in its colour.)
    pub shape: bool,
    /// Some group of its bricks began or ceased to hold something that keeps
    /// its place in the wind (`material::holds_still`).
    pub still: bool,
}

impl Touched {
    /// The two in one.
    fn with(&self, other: &Self) -> Self {
        Self { lo: self.lo.min(other.lo), hi: self.hi.max(other.hi), shape: self.shape | other.shape, still: self.still | other.still }
    }
}

impl Upload {
    /// The box round all changed terrain (minimum inclusive, maximum
    /// exclusive).
    pub fn terrain_bounds(&self) -> Option<(IVec3, IVec3)> {
        self.touched.iter().map(|t| (t.lo, t.hi)).reduce(|(a, b), (lo, hi)| (a.min(lo), b.max(hi)))
    }

    fn touch(&mut self, new: Touched) {
        let chunk = |c: IVec3| c.div_euclid(IVec3::splat(crate::world::CHUNK));
        // (they come chunk by chunk of the land, eight of them round one of
        // a grid that does not start with one)
        match self.touched.iter_mut().rev().take(8).find(|t| chunk(t.lo) == chunk(new.lo)) {
            Some(t) => *t = t.with(&new),
            None => self.touched.push(new),
        }
    }
}

/// Where one body lives on the GPU: the entries of its bricks (8³ from its
/// corner, x fastest) from `index_base` in the combined [group table |
/// bodies] index buffer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodySlot {
    pub id: u64,
    pub revision: u64,
    pub index_base: u32,
    /// Optional word offset into the GPU index for dry air inside a hull.
    pub dry_offset: Option<u32>,
    /// The size of its box in cells.
    pub dims: IVec3,
    /// The body's appearance anchor (`VoxelBody::pattern`, world cells).
    pub pattern: IVec3,
}

/// The bricks of a body `dims` cells large.
fn body_bricks(dims: IVec3) -> IVec3 {
    (dims + IVec3::splat(BRICK - 1)) / BRICK
}

/// Records a big detachment may leave for later frames to free, and their
/// words: a large tree stands in over 80,000 bricks, and freeing a record
/// looks it up again in both tables.
const RETIRE_MAX: usize = 1 << 18;
const RETIRE_WORDS: u32 = 1 << 24;

/// Content hash of a packed record (length included).
fn record_hash(words: &[u32]) -> u64 {
    use std::hash::Hasher;
    let mut h = crate::fasthash::CellHasher::default();
    h.write_u64(words.len() as u64);
    for &w in words {
        h.write_u32(w);
    }
    h.finish()
}

/// One stored record: where it is in the pool, and how many bricks use it.
#[derive(Clone, Copy)]
struct Record {
    off: u32,
    len: u32,
    users: u32,
    /// Half of its [`record_hash`], so that the table grows without reading
    /// the pool.
    hash: u32,
}

/// A brick's use of a record: where that is, and its [`record_hash`].
#[derive(Clone, Copy)]
struct Held {
    off: u32,
    len: u32,
    hash: u64,
}

/// The records of a pool by content: bricks with the same packed words use
/// one record. The words themselves are read from the pool, so a record
/// takes 17 bytes here however long it is (a view holds millions).
#[derive(Default)]
struct Records(HashTable<Record>);

impl Records {
    /// The table's hash of a record's half hash: all of its bits decide
    /// both the bucket and the tag.
    fn spread(hash: u32) -> u64 {
        let h = u64::from(hash).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^ (h >> 32)
    }

    fn half(hash: u64) -> u32 {
        (hash >> 32) as u32
    }

    /// The record that holds `words`.
    fn find(&self, pool: &[u32], words: &[u32], hash: u64) -> Option<&Record> {
        let h = Self::half(hash);
        self.0.find(Self::spread(h), |r| r.hash == h && r.len as usize == words.len() && pool[r.off as usize..][..words.len()] == *words)
    }

    fn find_mut(&mut self, pool: &[u32], words: &[u32], hash: u64) -> Option<&mut Record> {
        let h = Self::half(hash);
        self.0.find_mut(Self::spread(h), |r| r.hash == h && r.len as usize == words.len() && pool[r.off as usize..][..words.len()] == *words)
    }

    fn held(&mut self, r: Held) -> hashbrown::hash_table::OccupiedEntry<'_, Record> {
        self.0.find_entry(Self::spread(Self::half(r.hash)), |x| x.off == r.off).ok().expect("record has no users")
    }

    fn insert(&mut self, off: u32, len: u32, users: u32, hash: u64) {
        let hash = Self::half(hash);
        self.0.insert_unique(Self::spread(hash), Record { off, len, users, hash }, |r| Self::spread(r.hash));
    }

    fn reserve(&mut self, n: usize) {
        self.0.reserve(n, |r| Self::spread(r.hash));
    }
}

/// One brick encoded for the GPU: a plain entry, or a packed record to place.
enum Encoded<T> {
    Entry(u32),
    Record(T),
}

fn encode_brick<T>(brick: Option<&Brick>, record: impl FnOnce(&[u32]) -> T) -> Encoded<T> {
    match brick {
        None | Some(Brick::Empty) => Encoded::Entry(0),
        Some(Brick::Uniform(m)) => Encoded::Entry(UNIFORM_BIT | *m as u32),
        Some(Brick::Packed(p)) => Encoded::Record(record(&p.words)),
        Some(Brick::Mixed(d)) => match PackedBrick::pack(d) {
            Packed::Empty => Encoded::Entry(0),
            Packed::Uniform(m) => Encoded::Entry(UNIFORM_BIT | m as u32),
            Packed::Mixed(p) => Encoded::Record(record(&p.words)),
        },
    }
}

fn record_for_rays(words: &[u32]) -> Box<[u32]> {
    let mut out = Vec::with_capacity(words.len() + 16);
    rays::encode(words, &mut out);
    out.into_boxed_slice()
}

/// A record among others in a list of words.
struct Encoding {
    hash: u64,
    start: usize,
    len: usize,
}

impl Encoding {
    /// Put the world's record `src` at the end of `words`.
    fn add(src: &[u32], words: &mut Vec<u32>) -> Self {
        let start = words.len();
        rays::encode(src, words);
        Self { hash: record_hash(&words[start..]), start, len: words.len() - start }
    }

    fn of<'a>(&self, words: &'a [u32]) -> &'a [u32] {
        &words[self.start..][..self.len]
    }
}

/// A brick that is no longer as the grid has it, with all that can be worked
/// out before it is put in its place.
struct Change {
    local: IVec3,
    now: Encoded<Encoding>,
    /// The record it had.
    old: Option<Held>,
    /// Some cell began or ceased to block rays.
    shape: bool,
    /// What glows in it, if that is another than before.
    glow: Option<Option<Box<Sources>>>,
}

pub struct GpuGrid {
    /// Brick-grid origin in global brick coordinates.
    pub origin_brick: IVec3,
    /// Grid size in bricks.
    pub dims: IVec3,
    /// Grid size in groups.
    pub gdims: IVec3,
    /// Group table (see [`GROUP`]).
    pub groups: Vec<u32>,
    /// Word heap: packed brick records and group pages.
    pub pool: Vec<u32>,
    /// The brick records in the pool. One with several users is never
    /// written in place.
    records: Records,
    // During a large detachment, the old terrain records can be reused by
    // the body. Until collected, this short queue owns their references.
    retiring: Vec<Held>,
    retiring_words: u32,
    retain_for_body: bool,
    /// free records by exact length (segregated free lists)
    free: FastMap<u32, Vec<u32>>,
    pages: usize,
    pub uploaded_bytes_last: usize,
    /// Body brick entries, body after body, placed after the group table on the GPU.
    pub body_index: Vec<u32>,
    pub body_slots: Vec<BodySlot>,
    /// Encoded bodies by id, kept while their shape revision is unchanged.
    body_cache: FastMap<u64, BodyData>,
    /// Glowing and burning cells of the world, one light per grid-local
    /// brick (centres in grid-local cells), and the bricks that hold glass
    /// or something polished.
    pub lights: FastMap<IVec3, BrickLight>,
    pub(crate) fuel_parts: FastMap<IVec3, FuelParts>,
    /// Goes up whenever the aggregate or its fuel geometry changes.
    pub lights_revision: u64,
}

/// What there is to encode of a body.
enum Due<'a> {
    Nothing,
    /// These bricks were changed.
    Cut(std::borrow::Cow<'a, [IVec3]>),
    /// These lost leaves, that keep no water out: what is dry stays so.
    Shed(std::borrow::Cow<'a, [IVec3]>),
    All,
}

/// The same where it was encoded before as `old`.
fn due<'a>(old: Option<&BodyData>, b: &'a crate::body::VoxelBody) -> Due<'a> {
    if old.is_some_and(|d| d.revision == b.revision) {
        return Due::Nothing;
    }
    let shed = old.and_then(|d| b.shed_since(d.revision)).map(Due::Shed);
    shed.or_else(|| old.and_then(|d| b.cut_since(d.revision)).map(Due::Cut)).unwrap_or(Due::All)
}

/// A body's bricks in their GPU form at one revision, see
/// [`GpuGrid::encode_body_bricks`].
#[derive(Clone)]
pub struct BodyBricks {
    revision: u64,
    batch: Option<BodyBatch>,
    bricks: Vec<Result<u32, Box<[u32]>>>,
    lights: Vec<BrickLight>,
    /// The cells its shell keeps dry.
    dry: Vec<u32>,
}

impl BodyBricks {
    /// Are they of `b` as it is, or as it was before its last cut?
    fn fits(&self, b: &crate::body::VoxelBody) -> bool {
        self.revision == b.revision || b.only_cut_since(self.revision)
    }
}

// A large crown can have over 100,000 mixed bricks. Pack those on the
// build worker into reusable 64 KiB spans. No brick crosses a span, so
// publishing only has to relocate the index and copy consecutive words.
const BODY_SPAN: usize = 16384;
#[derive(Clone)]
struct BodyBatch {
    entries: Vec<u32>,
    words: Vec<u32>,
}

impl BodyBatch {
    fn pack(bricks: Vec<Result<u32, Box<[u32]>>>) -> Self {
        let mut words = Vec::new();
        let entries = bricks
            .into_iter()
            .map(|brick| match brick {
                Ok(entry) => entry,
                Err(record) => {
                    let end = words.len().next_multiple_of(BODY_SPAN);
                    if words.len() != end && words.len() + record.len() > end {
                        words.resize(end, 0);
                    }
                    let entry = rays::entry(words.len() as u32, record[0]);
                    words.extend_from_slice(&record);
                    entry
                }
            })
            .collect();
        words.resize(words.len().next_multiple_of(BODY_SPAN), 0);
        Self { entries, words }
    }
}

/// One body as encoded for the GPU: its brick entries, and the pool records
/// it holds a use of.
struct BodyData {
    spans: Vec<u32>,
    revision: u64,
    dims: IVec3,
    entries: Vec<u32>,
    dry: Vec<u32>,
    /// Its glowing, glass and polished cells, in its local cells.
    lights: Vec<BrickLight>,
}

impl BodyData {
    fn in_span(&self, off: u32) -> bool {
        let i = self.spans.partition_point(|&start| start <= off);
        i > 0 && off - self.spans[i - 1] < BODY_SPAN as u32
    }

    fn packed_offsets(&self) -> impl Iterator<Item = u32> + '_ {
        self.entries.iter().filter_map(|&e| record_at(e)).filter(|&off| !self.in_span(off))
    }
}

impl GpuGrid {
    pub fn new(origin_brick: IVec3, dims: IVec3) -> Self {
        let gdims = (dims + IVec3::splat(GROUP - 1)) / GROUP;
        Self {
            origin_brick,
            dims,
            gdims,
            groups: vec![0; (gdims.x * gdims.y * gdims.z) as usize],
            pool: Vec::new(),
            records: Records::default(),
            retiring: vec![],
            retiring_words: 0,
            retain_for_body: false,
            free: FastMap::default(),
            pages: 0,
            uploaded_bytes_last: 0,
            body_index: vec![],
            body_slots: vec![],
            body_cache: FastMap::default(),
            lights: FastMap::default(),
            fuel_parts: FastMap::default(),
            lights_revision: 0,
        }
    }

    /// Build from the world. Bricks are encoded in parallel (a slab of
    /// groups at a time); records and pages are then placed in group order, so the
    /// pool layout is deterministic.
    pub fn from_world(world: &World, origin_brick: IVec3, dims: IVec3) -> Self {
        let mut g = Self::new(origin_brick, dims);
        let gd = g.gdims;
        let aligned = origin_brick % GROUP == IVec3::ZERO;
        type Built = (u32, Vec<(usize, Encoded<Encoding>)>);
        let glows = crate::material::glows();
        let glows = &glows;
        let slab = |&gz: &i32| {
            let mut out: Vec<Built> = vec![];
            let mut words = Vec::new();
            let mut lights: Vec<(IVec3, Sources)> = vec![];
            for gy in 0..gd.y {
                for gx in 0..gd.x {
                    let gi = (gx + gy * gd.x + gz * gd.x * gd.y) as u32;
                    let group = IVec3::new(gx, gy, gz);
                    let base = group * GROUP;
                    // An aligned page has exactly the world's chunk slot order.
                    let chunk = if aligned {
                        let Some(ch) = world.chunk(origin_brick / GROUP + group) else { continue };
                        if ch.is_collapsed() {
                            match ch.brick(0) {
                                Brick::Empty => continue,
                                Brick::Uniform(m) if !glows.iter().any(|e| e.id == *m) => {
                                    out.push((gi, vec![(0, Encoded::Entry(UNIFORM_BIT | u32::from(*m)))]));
                                    continue;
                                }
                                _ => {}
                            }
                        }
                        Some(ch)
                    } else {
                        None
                    };
                    let mut bricks = Vec::with_capacity(PAGE);
                    for k in 0..PAGE {
                        let l = base + IVec3::new(k as i32 % 4, (k as i32 / 4) % 4, k as i32 / 16);
                        if l.cmplt(dims).all() {
                            let brick = match chunk {
                                Some(ch) => Some(ch.brick(k)),
                                None => world.brick(origin_brick + l),
                            };
                            if let Some(light) = brick.and_then(|b| brick_sources(b, l * BRICK, glows)) {
                                lights.push((l, light));
                            }
                            // One allocation stream per slab. Hash the final GPU
                            // words while they are hot on the encoding thread.
                            let b = encode_brick(brick, |src| Encoding::add(src, &mut words));
                            bricks.push((k, b));
                        }
                    }
                    let first = match bricks.first() {
                        Some((_, Encoded::Entry(e))) => Some(*e),
                        _ => None,
                    };
                    let same = first.is_some_and(|f| bricks.iter().all(|(_, b)| matches!(b, Encoded::Entry(e) if *e == f)));
                    if same {
                        if first != Some(0) {
                            out.push((gi, vec![(0, Encoded::Entry(first.unwrap()))]));
                        }
                    } else {
                        out.push((gi, bricks));
                    }
                }
            }
            words.shrink_to_fit();
            (out, words, lights)
        };
        let mut slabs = vec![];
        for (out, words, lights) in crate::crew::map(&(0..gd.z).collect::<Vec<_>>(), slab) {
            slabs.push((out, words));
            for (key, src) in lights {
                g.lights.insert(key, src.light);
                if let Some(parts) = src.parts {
                    g.fuel_parts.insert(key, FuelParts::new(parts));
                }
            }
        }
        // What the pool can come to at most: equal records share a place, one
        // word in eight. Doubling on the way there would hold it three times
        // over, 1.6 GB of a landscape.
        let pages = |groups: &[Built]| groups.iter().filter(|g| g.1.len() > 1).count();
        let most: usize = slabs.iter().map(|(groups, data)| data.len() + pages(groups) * (PAGE_MASK + PAGE)).sum();
        g.pool.reserve_exact(most);
        for (groups, data) in slabs {
            for (gi, bricks) in groups {
                if bricks.len() == 1 && bricks[0].0 == 0 && matches!(bricks[0].1, Encoded::Entry(_)) && g.group_bricks_in_grid(gi) > 1 {
                    // collapsed uniform group
                    if let Encoded::Entry(e) = bricks[0].1 {
                        g.groups[gi as usize] = e;
                    }
                    continue;
                }
                let mut page = [0u32; PAGE];
                for (k, b) in bricks {
                    page[k] = match b {
                        Encoded::Entry(e) => e,
                        Encoded::Record(r) => rays::entry(g.acquire_hashed(r.of(&data), r.hash).0, data[r.start]),
                    };
                }
                g.place_page(gi as usize, &page);
            }
        }
        // Room for a felled tree's records: growing any of these in the
        // frame that needs it would copy them whole, over 100 MB of pool.
        // (What sharing records left over goes back.)
        let room = (g.pool.len() / 4).min(1 << 22);
        g.pool.shrink_to(g.pool.len() + room);
        g.pool.reserve_exact(room);
        g.records.reserve((g.records.0.len() / 4).min(1 << 17));
        g
    }

    /// What a page's masks say of the brick entry `e`: whether something in
    /// it holds still in the wind, whether it is other than empty or full of
    /// water, whether it holds turf, and whether anything.
    fn marks(&self, e: u32) -> [bool; MASKS] {
        use crate::material::ids::{GRASS, WATER};
        let uniform = (e & UNIFORM_BIT != 0).then_some((e & 0xFFFF) as MaterialId);
        let head = record_at(e).map_or(0, |at| self.pool[at as usize]);
        let holds = |one: fn(MaterialId) -> bool, flag: u32| uniform.map_or(head & flag != 0, one);
        [holds(holds_still, rays::STILL_BIT), e != 0 && uniform != Some(WATER), holds(|m| m == GRASS, rays::TURF_BIT), e != 0]
    }

    /// Whether something in group `gi` holds still in the wind.
    fn is_still(&self, gi: usize) -> bool {
        match self.groups[gi] {
            0 => false,
            g if is_page(g) => self.pool[g as usize - 1 - PAGE_MASK..][..2] != [0; 2],
            g => holds_still((g & 0xFFFF) as MaterialId),
        }
    }

    /// Bricks of group `gi` inside the grid (border groups can be partial).
    fn group_bricks_in_grid(&self, gi: u32) -> usize {
        let q = self.group_coord(gi as usize);
        let n = (self.dims - q * GROUP).min(IVec3::splat(GROUP));
        (n.x * n.y * n.z) as usize
    }

    fn group_coord(&self, gi: usize) -> IVec3 {
        let gi = gi as i32;
        IVec3::new(gi % self.gdims.x, (gi / self.gdims.x) % self.gdims.y, gi / (self.gdims.x * self.gdims.y))
    }

    /// Pool offset and length of the record the brick entry `e` points at.
    fn record_of(&self, e: u32) -> Option<(u32, u32)> {
        record_at(e).map(|at| (at, rays::len(&self.pool[at as usize..]) as u32))
    }

    /// The records the terrain's bricks point at (one with several users
    /// comes as often), and the grid-local bricks.
    fn brick_records(&self) -> impl Iterator<Item = (IVec3, (u32, u32))> + '_ {
        self.groups.iter().enumerate().filter(|g| is_page(*g.1)).flat_map(move |(gi, &g)| {
            let base = self.group_coord(gi) * GROUP;
            (0..PAGE).filter_map(move |k| {
                let l = base + IVec3::new(k as i32 % 4, (k as i32 / 4) % 4, k as i32 / 16);
                Some((l, self.record_of(self.pool[(g - 1) as usize + k])?))
            })
        })
    }

    /// Store a page and point group `gi` at it. Returns the pool offset of
    /// its words (the masks come first) and whether the pool grew.
    fn place_page(&mut self, gi: usize, page: &[u32; PAGE]) -> (u32, bool) {
        let mut words = [0u32; PAGE_MASK + PAGE];
        words[PAGE_MASK..].copy_from_slice(page);
        for (k, &e) in page.iter().enumerate() {
            let (w, bit) = page_bit(k);
            for (mask, set) in self.marks(e).into_iter().enumerate() {
                words[2 * mask + w] |= if set { bit } else { 0 };
            }
        }
        let (off, grew) = self.alloc_words(&words);
        self.groups[gi] = off + PAGE_MASK as u32 + 1;
        self.pages += 1;
        (off, grew)
    }

    pub fn size_cells(&self) -> IVec3 {
        self.dims * BRICK
    }

    /// (group index, slot in its page) of a grid-local brick.
    #[inline]
    fn slot(&self, local_brick: IVec3) -> Option<(usize, usize)> {
        if local_brick.cmplt(IVec3::ZERO).any() || local_brick.cmpge(self.dims).any() {
            return None;
        }
        let q = local_brick / GROUP;
        let r = local_brick - q * GROUP;
        Some(((q.x + q.y * self.gdims.x + q.z * self.gdims.x * self.gdims.y) as usize, (r.x + r.y * 4 + r.z * 16) as usize))
    }

    /// Entry of a grid-local brick (0 outside the grid).
    pub fn brick_entry(&self, local_brick: IVec3) -> u32 {
        match self.slot(local_brick) {
            None => 0,
            Some((gi, k)) => {
                let g = self.groups[gi];
                if is_page(g) {
                    self.pool[(g - 1) as usize + k]
                } else {
                    g
                }
            }
        }
    }

    /// Every brick entry of the grid (tests and stats).
    pub fn brick_entries(&self) -> impl Iterator<Item = u32> + '_ {
        let d = self.dims;
        (0..d.z).flat_map(move |z| (0..d.y).flat_map(move |y| (0..d.x).map(move |x| self.brick_entry(IVec3::new(x, y, z)))))
    }

    /// Pool size in u32 words.
    pub fn pool_words(&self) -> usize {
        self.pool.len()
    }

    /// Words currently free inside the pool (fragmentation).
    pub fn free_words(&self) -> usize {
        self.free.iter().map(|(len, v)| *len as usize * v.len()).sum()
    }

    /// Groups with no bricks at all.
    pub fn empty_groups(&self) -> usize {
        self.groups.iter().filter(|&&g| g == 0).count()
    }

    /// Index memory: group table + pages, bytes.
    pub fn index_bytes(&self) -> usize {
        self.groups.len() * 4 + self.pages * (PAGE_MASK + PAGE) * 4
    }

    pub fn page_count(&self) -> usize {
        self.pages
    }

    /// Terrain records in the pool, the bricks that point at them, and the
    /// words those bricks would take with a record each.
    pub fn shared_records(&self) -> (usize, usize, usize) {
        let (bricks, words) = self.brick_records().fold((0, 0), |(n, w), (_, (_, len))| (n + 1, w + len as usize));
        (self.records.0.len(), bricks, words)
    }

    /// Words held by the terrain records.
    pub fn shared_words(&self) -> usize {
        self.brick_records().map(|r| r.1).collect::<FastSet<_>>().iter().map(|&(_, l)| l as usize).sum()
    }

    /// A terrain record with these words: an existing one (one more user) or
    /// a new one. Returns (offset, pool grew, new record to upload).
    fn acquire(&mut self, words: &[u32]) -> (u32, bool, bool) {
        self.acquire_hashed(words, record_hash(words))
    }

    fn acquire_hashed(&mut self, words: &[u32], h: u64) -> (u32, bool, bool) {
        if let Some(r) = self.records.find_mut(&self.pool, words, h) {
            r.users += 1;
            return (r.off, false, false);
        }
        let (o, grew) = self.alloc_words(words);
        self.records.insert(o, words.len() as u32, 1, h);
        (o, grew, true)
    }

    /// Store a record in the pool (exact-size free list first). Returns (offset, grew).
    fn alloc_words(&mut self, words: &[u32]) -> (u32, bool) {
        let len = words.len() as u32;
        if let Some(off) = self.free.get_mut(&len).and_then(|v| v.pop()) {
            self.pool[off as usize..(off + len) as usize].copy_from_slice(words);
            return (off, false);
        }
        let off = self.pool.len() as u32;
        self.pool.extend_from_slice(words);
        assert!(self.pool.len() < rays::ENTRY_AT as usize, "the land takes over 2 GiB of graphics memory");
        (off, true)
    }

    /// Update the body volumes when the set of (id, shape revision) changed.
    /// Bodies already encoded at their revision keep their data; the others
    /// are encoded. Records are shared with equal ones (bodies' or terrain's)
    /// and counted like the terrain's. Poses are not stored here: they are
    /// uploaded separately by the renderer.
    pub fn set_bodies(&mut self, bodies: &[crate::body::VoxelBody]) -> Option<Upload> {
        self.set_bodies_prepared(bodies, &mut FastMap::default())
    }

    /// [`Self::set_bodies`] with some bodies' bricks encoded ahead, by id
    /// (see [`Self::encode_body_bricks`]); the ones used are taken out.
    pub fn set_bodies_prepared(&mut self, bodies: &[crate::body::VoxelBody], pre: &mut FastMap<u64, BodyBricks>) -> Option<Upload> {
        self.set_scene(bodies, &[], pre)
    }

    /// Are the bricks of a body with this id in the pool?
    pub fn holds_body(&self, id: u64) -> bool {
        self.body_cache.contains_key(&id)
    }

    /// Trace additional display-only bodies, such as a held tool, after
    /// the simulated ones. Their ids must be disjoint; decorations that
    /// look the same can share one. Both sets use the same cache and share a
    /// single index upload.
    pub fn set_scene(
        &mut self,
        bodies: &[crate::body::VoxelBody],
        decorations: &[crate::body::VoxelBody],
        pre: &mut FastMap<u64, BodyBricks>,
    ) -> Option<Upload> {
        self.collect_records(512);
        let same = self.body_slots.len() == bodies.len() + decorations.len()
            && self.body_slots.iter().zip(bodies.iter().chain(decorations)).all(|(s, b)| s.id == b.id && s.revision == b.revision);
        if same {
            return None;
        }
        let mut up = Upload { bodies_changed: true, ..Default::default() };
        let mut old = std::mem::take(&mut self.body_cache);
        let mut cache = FastMap::default();
        // (a saved world, or a workshop, comes with a hundred bodies at once)
        let mut seen = crate::fasthash::FastSet::default();
        let unknown = |b: &&crate::body::VoxelBody| {
            let made = pre.get(&b.id).is_some_and(|p| p.fits(b));
            !made && matches!(due(old.get(&b.id), b), Due::All) && seen.insert(b.id)
        };
        let anew: Vec<_> = bodies.iter().chain(decorations).filter(unknown).collect();
        let made = crate::crew::share(&anew, |b| Self::encode_body_bricks(b));
        pre.extend(anew.iter().map(|b| b.id).zip(made));
        for b in bodies.iter().chain(decorations) {
            if cache.contains_key(&b.id) {
                continue;
            }
            let data = match (due(old.get(&b.id), b), old.remove(&b.id)) {
                (Due::Nothing, Some(d)) => d,
                (Due::Cut(bricks), Some(mut d)) => {
                    self.patch_body(b, &mut d, &bricks, &mut up);
                    d.dry = crate::hull::dry_cells(b);
                    d
                }
                (Due::Shed(bricks), Some(mut d)) => {
                    self.patch_body(b, &mut d, &bricks, &mut up);
                    d
                }
                (_, stale) => {
                    if let Some(d) = stale {
                        old.insert(b.id, d); // released below, after the new records are in
                    }
                    let mut d = self.encode_body(b, &mut up, pre.remove(&b.id));
                    // (it lost a little since its bricks were made)
                    match due(Some(&d), b) {
                        Due::Cut(bricks) => {
                            self.patch_body(b, &mut d, &bricks, &mut up);
                            d.dry = crate::hull::dry_cells(b);
                        }
                        Due::Shed(bricks) => self.patch_body(b, &mut d, &bricks, &mut up),
                        Due::Nothing | Due::All => {}
                    }
                    d
                }
            };
            cache.insert(b.id, data);
        }
        for (_, d) in old {
            for off in d.packed_offsets() {
                self.drop_body_brick(off);
            }
            if !d.spans.is_empty() {
                self.free.entry(BODY_SPAN as u32).or_default().extend(d.spans);
            }
        }
        self.body_slots.clear();
        let base = self.groups.len() as u32;
        let mut words = 0;
        let mut dirty = 0..0;
        for b in bodies.iter().chain(decorations) {
            let d = &cache[&b.id];
            let index_base = base + words as u32;
            // Bound the changed blocks so a cut stays a single queue write.
            let dry_offset = (!d.dry.is_empty()).then_some(base + words as u32 + d.entries.len() as u32);
            for block in d.entries.chunks(256).chain(d.dry.chunks(256)) {
                let end = words + block.len();
                if self.body_index.get(words..end) != Some(block) {
                    if end > self.body_index.len() {
                        self.body_index.resize(end, 0);
                    }
                    self.body_index[words..end].copy_from_slice(block);
                    if dirty.is_empty() {
                        dirty.start = words;
                    }
                    dirty.end = end;
                }
                words = end;
            }
            self.body_slots.push(BodySlot { id: b.id, revision: b.revision, index_base, dry_offset, dims: d.dims, pattern: b.pattern });
        }
        self.body_index.truncate(words);
        self.body_cache = cache;
        self.uploaded_bytes_last = dirty.len() * 4 + up.pool_ranges.iter().map(|r| r.1 as usize * 4).sum::<usize>();
        up.body_index_range = Some(dirty);
        Some(up)
    }

    /// Light sources in local brick coordinates. The aggregate in
    /// [`Self::lights`] tracks one record per brick. Here each dry fuel
    /// box is separate, together with any steady light in the same brick.
    pub fn light_sources(&self) -> impl Iterator<Item = (IVec3, &BrickLight)> {
        self.lights.iter().flat_map(|(&key, l)| {
            let parts = if l.wick.is_some() { self.fuel_parts.get(&key) } else { None };
            parts.map_or_else(|| std::slice::from_ref(l), |p| p.boxes.as_ref()).iter().map(move |s| (key, s))
        })
    }

    /// Is what glows in the brick at `key` another than it was?
    fn relit(&self, key: IVec3, now: Option<&Sources>) -> bool {
        self.lights.get(&key) != now.map(|s| &s.light) || self.fuel_parts.get(&key).map(|p| &p.boxes) != now.and_then(|s| s.parts.as_ref())
    }

    fn set_light(&mut self, key: IVec3, sources: Option<Sources>) {
        self.lights_revision += 1;
        self.fuel_parts.remove(&key);
        if let Some(sources) = sources {
            self.lights.insert(key, sources.light);
            if let Some(parts) = sources.parts {
                self.fuel_parts.insert(key, FuelParts::new(parts));
            }
        } else {
            self.lights.remove(&key);
        }
    }

    /// The glowing cells of body slot `i` ([`Self::body_slots`]), in the
    /// body's local cells.
    pub fn body_lights(&self, i: usize) -> &[BrickLight] {
        self.body_slots.get(i).and_then(|s| self.body_cache.get(&s.id)).map_or(&[], |d| &d.lights)
    }

    /// Encode `bricks` of a cached body again (in z, y, x order).
    fn patch_body(&mut self, b: &crate::body::VoxelBody, data: &mut BodyData, bricks: &[IVec3], up: &mut Upload) {
        let glows = crate::material::glows();
        let db = body_bricks(data.dims);
        let key = |p: IVec3| (p.z, p.y, p.x);
        let brick = |l: &BrickLight| key(l.centre.as_ivec3() / BRICK);
        if !data.lights.is_empty() {
            data.lights.retain(|l| bricks.binary_search_by_key(&brick(l), |&p| key(p)).is_err());
        }
        for &p in bricks {
            let i = (p.x + db.x * (p.y + db.y * p.z)) as usize;
            let entry = match Self::encode_body_brick(b, p * BRICK, &glows, &mut data.lights) {
                Ok(entry) => entry,
                Err(words) => rays::entry(self.place_body_record(&words, up), words[0]),
            };
            let old = std::mem::replace(&mut data.entries[i], entry);
            if let Some(at) = record_at(old).filter(|&at| !data.in_span(at)) {
                self.drop_body_brick(at);
            }
        }
        data.lights.sort_by_key(brick);
        data.revision = b.revision;
    }

    fn encode_body_brick(b: &crate::body::VoxelBody, o: IVec3, glows: &[Glow], lights: &mut Vec<BrickLight>) -> Result<u32, Box<[u32]>> {
        // the body's bricks are the GPU's (8³ from the same corner)
        let Some(d) = b.cells.brick(o).filter(|d| d.iter().any(|&m| m != AIR)) else { return Ok(0) };
        let packed = PackedBrick::pack(d);
        let special = !glows.is_empty()
            && match &packed {
                Packed::Empty => false,
                Packed::Uniform(m) => glows.iter().any(|e| e.id == *m),
                Packed::Mixed(p) => glows.iter().any(|e| p.may_contain(e.id)),
            };
        if special {
            if let Some(s) = dense_sources(d, o, glows) {
                if let Some(parts) = s.parts {
                    lights.extend(parts.into_vec());
                } else {
                    lights.push(s.light);
                }
            }
        }
        match packed {
            Packed::Empty => Ok(0),
            Packed::Uniform(m) => Ok(UNIFORM_BIT | m as u32),
            Packed::Mixed(p) => Err(record_for_rays(&p.words)),
        }
    }

    /// A body's bricks in their GPU form, worked out apart from a grid (on
    /// another thread for a big part): [`Self::set_bodies_prepared`] uses it
    /// while the body keeps this revision.
    pub fn encode_body_bricks(b: &crate::body::VoxelBody) -> BodyBricks {
        let db = body_bricks(b.dims);
        // the glowing cells, one light per brick, found while packing
        let glows = crate::material::glows();
        // A layer of bricks at a time, on all cores for a big body (a felled
        // tree is tens of thousands of bricks), in order.
        let layer = |bz: &i32| {
            let (mut out, mut lights) = (Vec::with_capacity((db.x * db.y) as usize), vec![]);
            for by in 0..db.y {
                for bx in 0..db.x {
                    out.push(Self::encode_body_brick(b, IVec3::new(bx, by, *bz) * BRICK, &glows, &mut lights));
                }
            }
            (out, lights)
        };
        let layers: Vec<i32> = (0..db.z).collect();
        let parts = if b.cells.len() >= 1 << 22 { crate::crew::share(&layers, layer) } else { layers.iter().map(layer).collect() };
        let mut bricks: Vec<Result<u32, Box<[u32]>>> = Vec::with_capacity((db.x * db.y * db.z) as usize);
        let mut lights = vec![];
        for (out, l) in parts {
            bricks.extend(out);
            lights.extend(l);
        }
        let batch = (bricks.len() >= 16384).then(|| BodyBatch::pack(std::mem::take(&mut bricks)));
        BodyBricks { revision: b.revision, bricks, lights, batch, dry: crate::hull::dry_cells(b) }
    }

    /// Bring one body in.
    fn encode_body(&mut self, b: &crate::body::VoxelBody, up: &mut Upload, pre: Option<BodyBricks>) -> BodyData {
        let BodyBricks { revision, bricks, lights, batch, dry } = pre.filter(|p| p.fits(b)).unwrap_or_else(|| Self::encode_body_bricks(b));
        if let Some(BodyBatch { mut entries, words }) = batch {
            let mut spans = Vec::with_capacity(words.len() / BODY_SPAN);
            for span in words.chunks_exact(BODY_SPAN) {
                let (off, grew) = self.alloc_words(span);
                spans.push(off);
                up.pool_grew |= grew;
                up.pool_ranges.push((off, BODY_SPAN as u32));
            }
            for e in &mut entries {
                if let Some(at) = record_at(*e) {
                    let i = at as usize;
                    *e = rays::entry(spans[i / BODY_SPAN] + (i % BODY_SPAN) as u32, words[i]);
                }
            }
            spans.sort_unstable();
            return BodyData { spans, revision, dims: b.dims, entries, dry, lights };
        }
        let entries = bricks
            .into_iter()
            .map(|e| match e {
                Ok(e) => e,
                Err(words) => rays::entry(self.place_body_record(&words, up), words[0]),
            })
            .collect();
        BodyData { spans: vec![], revision, dims: b.dims, entries, dry, lights }
    }

    fn place_body_record(&mut self, words: &[u32], up: &mut Upload) -> u32 {
        let (off, grew, new) = self.acquire(words);
        up.pool_grew |= grew;
        if new {
            up.pool_ranges.push((off, words.len() as u32));
        }
        off
    }

    fn drop_body_brick(&mut self, off: u32) {
        self.drop_use(self.held((off, rays::len(&self.pool[off as usize..]) as u32)));
    }

    /// The use of a record by one that points at it.
    fn held(&self, (off, len): (u32, u32)) -> Held {
        Held { off, len, hash: record_hash(&self.pool[off as usize..(off + len) as usize]) }
    }

    /// One user less for a record; free it when it has none.
    fn drop_use(&mut self, r: Held) {
        let mut record = self.records.held(r);
        record.get_mut().users -= 1;
        if record.get().users == 0 {
            record.remove();
            // Safe to reuse: queue writes are ordered after in-flight GPU work.
            self.free.entry(r.len).or_default().push(r.off);
        }
    }

    /// The brick no longer uses the record it had.
    fn release(&mut self, old: Option<Held>) {
        if let Some(r) = old {
            if self.retain_for_body && self.retiring.len() < RETIRE_MAX && self.retiring_words + r.len <= RETIRE_WORDS {
                self.retiring.push(r);
                self.retiring_words += r.len;
            } else {
                self.drop_use(r);
            }
        }
    }

    fn collect_records(&mut self, budget: usize) {
        for _ in 0..budget.min(self.retiring.len()) {
            let r = self.retiring.pop().unwrap();
            self.retiring_words -= r.len;
            self.drop_use(r);
        }
    }

    /// Update terrain just before publishing a large body. Defer recycling
    /// at most 64 MiB of records, keeping them available to the next body.
    /// Subsequent calls to [`Self::set_scene`] collect these in small batches.
    pub fn update_for_detach(&mut self, world: &World, bricks: &[IVec3]) -> Upload {
        self.retain_for_body = true;
        let upload = self.update(world, bricks);
        self.retain_for_body = false;
        upload
    }

    /// The common entry of all in-grid bricks of a page, if there is one and it
    /// is empty or uniform (then the group can collapse).
    fn page_uniform(&self, gi: usize, off: usize) -> Option<u32> {
        let q = self.group_coord(gi) * GROUP;
        if (q + IVec3::splat(GROUP)).cmple(self.dims).all() {
            let first = self.pool[off];
            return (record_at(first).is_none() && self.pool[off + 1..off + PAGE].iter().all(|&v| v == first)).then_some(first);
        }
        let mut v = None;
        for k in 0..PAGE {
            let l = q + IVec3::new(k as i32 % 4, (k as i32 / 4) % 4, k as i32 / 16);
            if l.cmpge(self.dims).any() {
                continue;
            }
            let e = self.pool[off + k];
            if record_at(e).is_some() || v.is_some_and(|x| x != e) {
                return None;
            }
            v = Some(e);
        }
        v
    }

    /// What has changed of a grid-local brick that is now `brick`. Its record
    /// goes to the end of `words`.
    fn change(&self, local: IVec3, brick: Option<&Brick>, glows: &[Glow], words: &mut Vec<u32>) -> Option<Change> {
        let was = self.brick_entry(local);
        let old = self.record_of(was);
        let now = encode_brick(brick, |src| Encoding::add(src, words));
        let same = match (&now, old) {
            (Encoded::Entry(e), None) => *e == was,
            (Encoded::Record(r), Some((off, len))) => self.pool[off as usize..(off + len) as usize] == *r.of(words),
            _ => false,
        };
        if same {
            if let Encoded::Record(r) = now {
                words.truncate(r.start);
            }
            return None;
        }
        let blocking = match &now {
            Encoded::Entry(e) => self.blocking(*e),
            Encoded::Record(r) => rays::blocking(r.of(words)),
        };
        let sources = brick.and_then(|b| brick_sources(b, local * BRICK, glows));
        let glass = |light: Option<&BrickLight>| light.is_some_and(|l| l.finish & Finish::GLASS != 0);
        let shape = blocking != self.blocking(was) || glass(self.lights.get(&local)) || glass(sources.as_ref().map(|s| &s.light));
        let glow = self.relit(local, sources.as_ref()).then(|| sources.map(Box::new));
        Some(Change { local, now, old: old.map(|r| self.held(r)), shape, glow })
    }

    /// Put a brick in its place, and what must be uploaded for it into `up`.
    /// Its page stays `open` for the next one, until [`Self::close`].
    fn place(&mut self, change: Change, words: &[u32], open: &mut OpenPage, up: &mut Upload) {
        let Change { local, now, old, shape, glow } = change;
        let Some((gi, k)) = self.slot(local) else { return };
        if gi != open.gi {
            self.close(std::mem::replace(open, OpenPage::of(gi, self.is_still(gi))), up);
        }
        if let Some(sources) = glow {
            self.set_light(local, sources.map(|s| *s));
        }
        let entry = match now {
            Encoded::Entry(e) => {
                self.release(old);
                e
            }
            Encoded::Record(r) => {
                let (words, len) = (r.of(words), r.len as u32);
                let at = match old {
                    // its own record, and no other has the new words: rewrite in place
                    Some(o) if o.len == len && self.records.held(o).get().users == 1 && self.records.find(&self.pool, words, r.hash).is_none() => {
                        self.records.held(o).remove();
                        self.pool[o.off as usize..][..r.len].copy_from_slice(words);
                        self.records.insert(o.off, len, 1, r.hash);
                        up.pool_ranges.push((o.off, len));
                        o.off
                    }
                    _ => {
                        self.release(old);
                        let (off, grew, new) = self.acquire_hashed(words, r.hash);
                        up.pool_grew |= grew;
                        if new {
                            up.pool_ranges.push((off, len));
                        }
                        off
                    }
                };
                rays::entry(at, words[0])
            }
        };
        let g = self.groups[gi];
        if is_page(g) {
            let first = g as usize - 1 - PAGE_MASK;
            if self.pool[first + PAGE_MASK + k] != entry {
                self.pool[first + PAGE_MASK + k] = entry;
                open.wrote(PAGE_MASK + k);
            }
            // (also with the entry it had: its record may be another)
            let (w, bit) = page_bit(k);
            for (mask, set) in self.marks(entry).into_iter().enumerate() {
                let at = 2 * mask + w;
                if (self.pool[first + at] & bit != 0) != set {
                    self.pool[first + at] ^= bit;
                    open.wrote(at);
                }
            }
        } else if entry != g {
            let mut page = [g; PAGE];
            page[k] = entry;
            let (_, grew) = self.place_page(gi, &page);
            up.pool_grew |= grew;
            open.words = 0..PAGE_MASK + PAGE;
            up.index_entries.push((gi as u32, self.groups[gi]));
        }
        open.touch(local, shape);
    }

    /// All that changes in a page has: it is uploaded in one piece, or given
    /// back if its bricks are all the same now.
    fn close(&mut self, page: OpenPage, up: &mut Upload) {
        if let Some(t) = page.touched {
            up.touch(Touched { still: page.still != self.is_still(page.gi), ..t });
        }
        if page.words.is_empty() {
            return;
        }
        let off = self.groups[page.gi] as usize - 1;
        let first = (off - PAGE_MASK) as u32;
        if let Some(u) = self.page_uniform(page.gi, off) {
            self.free.entry((PAGE_MASK + PAGE) as u32).or_default().push(first);
            self.pages -= 1;
            self.groups[page.gi] = u;
            up.index_entries.push((page.gi as u32, u));
        } else {
            up.pool_ranges.push((first + page.words.start as u32, page.words.len() as u32));
        }
    }

    /// The cells of a brick that block rays, from its entry.
    fn blocking(&self, entry: u32) -> [u64; 8] {
        if let Some(at) = record_at(entry) {
            return rays::blocking(&self.pool[at as usize..]);
        }
        let solid = entry != 0 && crate::material::blocks_ray((entry & 0xFFFF) as MaterialId);
        [if solid { u64::MAX } else { 0 }; 8]
    }

    /// Apply a list of changed global bricks; returns what must be uploaded
    /// (final group entries, pool ranges merged).
    pub fn update(&mut self, world: &World, bricks: &[IVec3]) -> Upload {
        let mut up = Upload::default();
        let glows = crate::material::glows();
        let mut inside: Vec<IVec3> = bricks.iter().map(|&b| b - self.origin_brick).filter(|&b| self.slot(b).is_some()).collect();
        // (each once: they are worked out against the grid as it is now)
        let order = |b: &IVec3| crate::world::brick_order(*b + self.origin_brick);
        if !inside.is_sorted_by(|a, b| order(a) < order(b)) {
            inside.sort_unstable_by_key(order);
            inside.dedup();
        }
        let changes = crate::crew::batches(&inside, |some| {
            let mut words = Vec::new();
            let changes: Vec<Change> = some.iter().filter_map(|&b| self.change(b, world.brick(b + self.origin_brick), &glows, &mut words)).collect();
            (changes, words)
        });
        let mut open = OpenPage::of(usize::MAX, false);
        for (some, words) in changes {
            for change in some {
                self.place(change, &words, &mut open, &mut up);
            }
        }
        self.close(open, &mut up);
        let mut gis: Vec<u32> = up.index_entries.iter().map(|e| e.0).collect();
        gis.sort_unstable();
        gis.dedup();
        up.index_entries = gis.into_iter().map(|gi| (gi, self.groups[gi as usize])).collect();
        up.pool_ranges.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(up.pool_ranges.len());
        for (o, l) in up.pool_ranges.drain(..) {
            match merged.last_mut() {
                Some(m) if o <= m.0 + m.1 => m.1 = m.1.max(o + l - m.0),
                _ => merged.push((o, l)),
            }
        }
        up.pool_ranges = merged;
        self.uploaded_bytes_last = up.index_entries.len() * 4 + up.pool_ranges.iter().map(|r| r.1 as usize * 4).sum::<usize>();
        up
    }

    #[inline]
    fn cell_mat(&self, entry: u32, local: IVec3) -> MaterialId {
        let i = (local.x + local.y * 8 + local.z * 64) as usize;
        record_at(entry).map_or((entry & 0xFFFF) as MaterialId, |at| rays::cell(&self.pool[at as usize..], i))
    }

    /// Material at a grid-local cell (for tests).
    pub fn material_local(&self, c: IVec3) -> MaterialId {
        let b = c.div_euclid(IVec3::splat(8));
        let e = self.brick_entry(b);
        if e == 0 {
            AIR
        } else {
            self.cell_mat(e, c - b * 8)
        }
    }

    /// CPU mirror of the WGSL two-level traversal. `o` is in global cell units.
    /// Returned cell is global.
    pub fn raycast(&self, o_global: Vec3, d: Vec3, max_steps: u32) -> RayResult {
        let shift = (self.origin_brick * BRICK).as_vec3();
        let o = o_global - shift;
        let size = self.size_cells();
        let inv = inv_dir(d);
        let (t0, t1, entry_axis) = slab(o, inv, Vec3::ZERO, size.as_vec3());
        let mut t = t0.max(0.0);
        if t1 < t {
            return RayResult::Miss;
        }
        let step = sign(d);
        let p = o + d * t;
        let mut bcell = cell_at(p / 8.0, step).clamp(IVec3::ZERO, self.dims - IVec3::ONE);
        let mut normal = IVec3::ZERO;
        if t0 > 0.0 && entry_axis >= 0 {
            normal[entry_axis as usize] = -step[entry_axis as usize];
        }
        let mut steps = 0u32;
        loop {
            let group = bcell / GROUP;
            let r = bcell - group * GROUP;
            let g = self.groups[(group.x + group.y * self.gdims.x + group.z * self.gdims.x * self.gdims.y) as usize];
            if g == 0 {
                // step over the whole empty group
                steps += 1;
                if steps > max_steps {
                    return RayResult::StepLimit;
                }
                let tm = next_t(group, GROUP * BRICK, step, o, inv);
                let (tn, mask, first) = advance(tm);
                t = tn;
                let ng = group + step * mask;
                normal = IVec3::ZERO;
                normal[first] = -step[first];
                let glo = ng * GROUP;
                bcell = cell_at((o + d * t) / 8.0, step).clamp(glo, glo + IVec3::splat(GROUP - 1));
                if bcell.cmplt(IVec3::ZERO).any() || bcell.cmpge(self.dims).any() {
                    return RayResult::Miss;
                }
                continue;
            }
            let entry = if is_page(g) { self.pool[(g - 1) as usize + (r.x + r.y * 4 + r.z * 16) as usize] } else { g };
            if entry != 0 {
                let p = o + d * t;
                let base = bcell * 8;
                let mut c = (cell_at(p, step) - base).clamp(IVec3::ZERO, IVec3::splat(7));
                let mut tc = t;
                let mut n = normal;
                loop {
                    steps += 1;
                    if steps > max_steps {
                        return RayResult::StepLimit;
                    }
                    let m = self.cell_mat(entry, c);
                    if blocks_ray(m) {
                        let cell = base + c + self.origin_brick * BRICK;
                        return RayResult::Hit(Hit { cell, normal: n, t: tc, material: m });
                    }
                    let tm = next_t(base + c, 1, step, o, inv);
                    let (tn, mask, first) = advance(tm);
                    tc = tn;
                    c += step * mask;
                    n = IVec3::ZERO;
                    n[first] = -step[first];
                    if c.cmplt(IVec3::ZERO).any() || c.cmpgt(IVec3::splat(7)).any() {
                        break;
                    }
                }
            }
            steps += 1;
            if steps > max_steps {
                return RayResult::StepLimit;
            }
            let tm = next_t(bcell, 8, step, o, inv);
            let (tn, mask, first) = advance(tm);
            t = tn;
            bcell += step * mask;
            normal = IVec3::ZERO;
            normal[first] = -step[first];
            if bcell.cmplt(IVec3::ZERO).any() || bcell.cmpge(self.dims).any() {
                return RayResult::Miss;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::{generate_world, GenParams};
    use crate::material::ids::{BRICK as BRICK_MAT, GRASS, PLANKS, SAND, STONE};
    use crate::rng::Rng;
    use crate::world::EditShape;
    use std::collections::HashMap;

    /// What light meets is another thing when glass gives way to stone or to
    /// other glass, though rays meet something either way; stone for wood is
    /// the same to it.
    #[test]
    fn glass_that_changes_is_a_change_of_shape() {
        use crate::material::{register, MaterialDef};
        let pane = |key: &str, c| register(MaterialDef::new(key, c).glass(c, 0.0)).unwrap();
        let (red, blue) = (pane("shape_red", [0.9, 0.1, 0.1]), pane("shape_blue", [0.1, 0.1, 0.9]));
        let mut world = World::with_chunks(IVec3::ONE);
        world.fill_box(IVec3::ZERO, IVec3::new(32, 4, 32), STONE);
        let mut grid = GpuGrid::from_world(&world, IVec3::ZERO, IVec3::splat(4));
        let mut fill = |m| {
            world.fill_box(IVec3::new(8, 16, 8), IVec3::new(16, 17, 16), m);
            grid.update(&world, &[IVec3::new(1, 2, 1)]).touched.iter().map(|t| t.shape).collect::<Vec<_>>()
        };
        for (m, shape) in [(STONE, true), (PLANKS, false), (red, true), (blue, true), (STONE, true), (BRICK_MAT, false), (AIR, true)] {
            assert_eq!(fill(m), [shape], "to material {m}");
        }
    }

    /// A group of bricks that gets its first stone, or loses its last, is told
    /// apart from one with more or less of what it had, and from one in which
    /// only leaves come and go.
    #[test]
    fn a_change_of_what_holds_still_is_told() {
        use crate::material::ids::LEAVES;
        let mut world = World::with_chunks(IVec3::ONE * 2);
        world.fill_box(IVec3::ZERO, IVec3::new(64, 4, 64), STONE);
        let mut grid = GpuGrid::from_world(&world, IVec3::ZERO, IVec3::splat(8));
        let mut fill = |at: IVec3, m| {
            world.fill_box(at * 8, at * 8 + 3, m);
            grid.update(&world, &[at]).touched.iter().map(|t| t.still).collect::<Vec<_>>()
        };
        let (low, high, beside) = (IVec3::new(1, 2, 1), IVec3::new(1, 5, 1), IVec3::new(2, 5, 1));
        for (at, m, still) in [
            (low, STONE, false),
            (high, LEAVES, false),
            (high, STONE, true),
            (beside, PLANKS, false),
            (beside, AIR, false),
            (high, LEAVES, true),
            (high, AIR, false),
            (low, AIR, false),
        ] {
            assert_eq!(fill(at, m), [still], "{m} at {at}");
        }
    }

    #[test]
    fn clipped_and_offset_groups_preserve_materials_and_emitters() {
        use crate::material::ids::GLOW;
        use crate::world::CHUNK;
        let mut world = World::new();
        for (cx, mat) in [(-1, GLOW), (0, STONE)] {
            let corner = IVec3::X * cx * CHUNK;
            world.fill_box(corner, corner + IVec3::splat(CHUNK), mat);
        }
        world.compact_all();
        assert!(world.chunk(IVec3::NEG_X).unwrap().is_collapsed());
        let dims = IVec3::new(9, 3, 2);
        for origin in [IVec3::new(-4, 0, 0), IVec3::new(-3, 1, 1)] {
            let grid = GpuGrid::from_world(&world, origin, dims);
            for z in 0..dims.z {
                for y in 0..dims.y {
                    for x in 0..dims.x {
                        let local = IVec3::new(x, y, z);
                        let mat = world.material((origin + local) * BRICK);
                        assert_eq!(grid.material_local(local * BRICK), mat);
                        assert_eq!(grid.lights.contains_key(&local), mat == GLOW);
                    }
                }
            }
        }
    }

    fn small_scene() -> (World, IVec3, IVec3) {
        let mut w = World::new();
        for z in -1..1 {
            for y in -1..1 {
                for x in -1..1 {
                    w.ensure_chunk(IVec3::new(x, y, z));
                }
            }
        }
        // floor, pillar, floating block, a cell straddling chunk borders
        w.apply_edit(1, EditShape::Box { min: IVec3::new(-32, -32, -32), max: IVec3::new(32, -28, 32) }, STONE);
        w.apply_edit(2, EditShape::Box { min: IVec3::new(2, -28, -3), max: IVec3::new(6, 10, 3) }, PLANKS);
        w.apply_edit(3, EditShape::Sphere { center: IVec3::new(10, 5, -12), radius: 4.0 }, GRASS);
        w.apply_edit(4, EditShape::Cell(IVec3::new(-1, -1, -1)), BRICK_MAT);
        w.apply_edit(5, EditShape::Box { min: IVec3::new(-20, -10, 8), max: IVec3::new(-12, -2, 16) }, SAND); // uniform brick-aligned
        (w, IVec3::splat(-32), IVec3::splat(32))
    }

    /// A copy that is only told what an update says must be uploaded has all
    /// that a ray could read: whether bricks changed one by one or by the
    /// thousand, in a grid that starts with a chunk or in the middle of one.
    #[test]
    fn what_is_uploaded_is_all_that_changed() {
        let size = IVec3::splat(4 * crate::world::CHUNK);
        for origin in [IVec3::ZERO, IVec3::new(-3, 1, 2)] {
            let mut rng = Rng::new(5);
            let mut world = World::with_chunks(IVec3::splat(4));
            world.fill_box(IVec3::ZERO, size.with_y(40), STONE);
            world.drain_dirty_bricks();
            let mut grid = GpuGrid::from_world(&world, origin, IVec3::new(17, 16, 15));
            let (mut groups, mut pool) = (grid.groups.clone(), grid.pool.clone());
            let (mut freed, mut many) = (0, 0);
            for round in 0..60 {
                let mut at = |side: i32| IVec3::new(rng.range_i32(0, side), rng.range_i32(0, side), rng.range_i32(0, side));
                let (lo, most) = (at(size.x), [3, 9, 60, 128][round % 4]);
                let lo = if most == 128 { lo / 4 } else { lo };
                let hi = (lo + at(most) + 1).min(size);
                // (every so often whole chunks of one thing, or of nothing)
                let (lo, hi) = if round % 5 == 4 { (lo / 32 * 32, (hi + 31) / 32 * 32) } else { (lo, hi) };
                world.apply_edit(round as u64 + 1, crate::world::EditShape::Box { min: lo, max: hi }, [AIR, PLANKS, AIR, SAND, BRICK_MAT][round % 5]);
                let dirty = world.drain_dirty_bricks();
                many += usize::from(dirty.len() > 1000);
                let pages = grid.pages;
                let up = grid.update(&world, &dirty);
                freed += pages.saturating_sub(grid.pages);
                assert!(up.pool_ranges.is_sorted_by(|a, b| a.0 + a.1 < b.0), "round {round}: joined and in order");
                assert!(up.index_entries.is_sorted_by(|a, b| a.0 < b.0), "round {round}: each group once");
                up.index_entries.iter().for_each(|&(gi, e)| groups[gi as usize] = e);
                pool.resize(grid.pool.len(), u32::MAX);
                for (off, len) in up.pool_ranges {
                    let of = off as usize..(off + len) as usize;
                    pool[of.clone()].copy_from_slice(&grid.pool[of]);
                }
                assert_eq!(groups, grid.groups, "round {round}");
                let same = |off: usize, len: usize| assert_eq!(pool[off..off + len], grid.pool[off..off + len], "round {round}");
                for &g in groups.iter().filter(|g| is_page(**g)) {
                    same(g as usize - 1 - PAGE_MASK, PAGE_MASK + PAGE);
                }
                grid.brick_records().for_each(|(_, (off, len))| same(off as usize, len as usize));
                let fresh = GpuGrid::from_world(&world, origin, grid.dims);
                assert_eq!(grid.pages, fresh.pages, "round {round}: what is all the same takes no page");
                for i in 0..grid.dims.element_product() {
                    let b = IVec3::new(i % grid.dims.x, i / grid.dims.x % grid.dims.y, i / (grid.dims.x * grid.dims.y));
                    let of = |g: &GpuGrid| {
                        g.record_of(g.brick_entry(b)).map_or(Err(g.brick_entry(b)), |(off, len)| Ok(g.pool[off as usize..(off + len) as usize].to_vec()))
                    };
                    assert_eq!(of(&grid), of(&fresh), "round {round}: brick {b}");
                }
            }
            assert!(freed > 0 && many > 0, "{freed} pages freed, {many} big changes");
        }
    }

    #[test]
    fn retired_bricks_survive_reuse_and_release_all_references() {
        let dims = IVec3::new(20, 8, 8);
        let mut w = World::with_chunks(dims / 4);
        let cells: Vec<_> = (0..dims.element_product())
            .map(|i| {
                let p = IVec3::new(i % dims.x, (i / dims.x) % dims.y, i / (dims.x * dims.y));
                (p * BRICK, PLANKS)
            })
            .collect();
        w.write_cells(&cells);
        let mut g = GpuGrid::from_world(&w, IVec3::ZERO, dims);
        let cleared = w.write_cells(&cells.iter().map(|&(c, _)| (c, AIR)).collect::<Vec<_>>());
        g.update_for_detach(&w, &cleared.bricks);
        assert!(g.brick_entries().all(|entry| entry == 0));
        assert_eq!(g.retiring.len(), cells.len());
        let b = crate::body::VoxelBody::from_local(1, dims * BRICK, &cells, Vec3::ZERO, glam::Quat::IDENTITY);
        g.set_bodies(std::slice::from_ref(&b));
        // A terrain edit reuses the same record before the queue empties.
        let placed = w.write_cells(&cells[..1]);
        g.update(&w, &placed.bricks);
        for _ in 0..3 {
            g.set_bodies(std::slice::from_ref(&b));
            assert_eq!(body_cell(&g, &g.body_slots[0], cells[731].0), PLANKS);
        }
        assert_eq!(g.retiring_words, 0);
        assert!(g.retiring.is_empty());
        g.set_bodies(&[]);
        assert_eq!(g.records.0.iter().map(|r| r.users).sum::<u32>(), 1);
        let removed = w.write_cells(&[(IVec3::ZERO, AIR)]);
        g.update(&w, &removed.bricks);
        assert!(g.records.0.is_empty() && g.brick_records().next().is_none());
    }

    /// Bricks encoded ahead give the grid it builds itself; a stale
    /// encoding (older revision) is not used.
    #[test]
    fn bodies_encoded_ahead_match() {
        use crate::body::VoxelBody;
        use crate::material::ids::GLOW;
        let side = 40;
        let cells: Vec<_> = (0..side)
            .flat_map(|z| {
                (0..side).flat_map(move |y| {
                    (0..side).map(move |x| {
                        (
                            IVec3::new(x, y, z),
                            if (x * y + z) % 7 == 0 {
                                GLOW
                            } else if (x + y) % 3 == 0 {
                                AIR
                            } else {
                                PLANKS
                            },
                        )
                    })
                })
            })
            .collect();
        let b = VoxelBody::from_local(3, IVec3::splat(side), &cells, Vec3::ZERO, glam::Quat::IDENTITY);
        let mut plain = GpuGrid::new(IVec3::ZERO, IVec3::ONE);
        plain.set_bodies(std::slice::from_ref(&b)).unwrap();
        let mut ahead = GpuGrid::new(IVec3::ZERO, IVec3::ONE);
        let mut pre = FastMap::default();
        pre.insert(b.id, GpuGrid::encode_body_bricks(&b));
        ahead.set_bodies_prepared(std::slice::from_ref(&b), &mut pre).unwrap();
        assert!(pre.is_empty());
        assert_eq!(plain.body_index, ahead.body_index);
        assert_eq!(plain.body_lights(0), ahead.body_lights(0));
        for p in [IVec3::ZERO, IVec3::new(3, 9, 27), IVec3::splat(side - 1)] {
            assert_eq!(body_cell(&ahead, &ahead.body_slots[0], p), b.get(p));
        }
        let mut stale = GpuGrid::encode_body_bricks(&b);
        stale.revision -= 1;
        let mut pre = FastMap::default();
        pre.insert(b.id, stale);
        let mut other = GpuGrid::new(IVec3::ZERO, IVec3::ONE);
        other.set_bodies_prepared(std::slice::from_ref(&b), &mut pre).unwrap();
        assert_eq!(plain.body_index, other.body_index);
    }

    #[test]
    fn large_body_spans_survive_patches_and_are_reused() {
        use crate::body::VoxelBody;
        let cells: Vec<_> = (0..2048)
            .flat_map(|i| {
                let p = IVec3::new(i % 26, (i / 26) % 26, i / 676) * BRICK;
                [(p, PLANKS), (p + IVec3::splat(5), PLANKS)]
            })
            .collect();
        let mut grid = GpuGrid::new(IVec3::ZERO, IVec3::ONE);
        let mut size = None;
        for id in 1..=2 {
            let mut b = VoxelBody::from_local(id, IVec3::splat(26 * BRICK), &cells, Vec3::ZERO, glam::Quat::IDENTITY);
            grid.set_bodies(std::slice::from_ref(&b));
            assert!(grid.records.0.is_empty());
            for &(p, m) in &cells {
                assert_eq!(body_cell(&grid, &grid.body_slots[0], p), m);
            }
            assert_eq!(b.carve(&EditShape::Sphere { center: IVec3::ZERO, radius: 2.0 }).len(), 1);
            b.was_cut(vec![IVec3::ZERO]);
            grid.set_bodies(std::slice::from_ref(&b));
            assert_eq!(body_cell(&grid, &grid.body_slots[0], IVec3::ZERO), AIR);
            assert_eq!(body_cell(&grid, &grid.body_slots[0], IVec3::splat(5)), PLANKS);
            // (two more before the next frame)
            for at in [IVec3::splat(2 * BRICK), IVec3::X * 25 * BRICK] {
                assert_eq!(b.carve(&EditShape::Sphere { center: at, radius: 2.0 }).len(), 1);
                b.was_cut(vec![at / BRICK]);
            }
            grid.set_bodies(std::slice::from_ref(&b));
            let all = (0..26 * BRICK).flat_map(|x| [IVec3::X * x, IVec3::splat(x)]);
            all.for_each(|p| assert_eq!(body_cell(&grid, &grid.body_slots[0], p), b.get(p)));
            grid.set_bodies(&[]);
            assert!(grid.records.0.is_empty());
            assert_eq!(*size.get_or_insert(grid.pool.len()), grid.pool.len());
        }
    }

    #[test]
    fn large_carves_patch_packed_bricks_and_lights() {
        use crate::body::VoxelBody;
        use crate::material::ids::GLOW;
        let side = 72;
        let cells: Vec<_> = (0..side)
            .flat_map(|z| (0..side).flat_map(move |y| (0..side).map(move |x| (IVec3::new(x, y, z), if (x + 2 * y + z) % 9 == 2 { GLOW } else { PLANKS }))))
            .collect();
        let mut b = VoxelBody::from_local(3, IVec3::splat(side), &cells, Vec3::ZERO, glam::Quat::IDENTITY);
        let mut grid = GpuGrid::new(IVec3::ZERO, IVec3::ONE);
        grid.set_bodies(std::slice::from_ref(&b)).unwrap();
        let mut uploaded_index = grid.body_index.clone();
        // The open cut patches just the brick index. The next cut makes
        // a sealed pocket, appending the dry mask to that index.
        let cuts = [IVec3::new(0, 7, 8), IVec3::new(16, 7, 8), IVec3::splat(20), IVec3::new(24, 29, 0)];
        for (i, center) in cuts.into_iter().enumerate() {
            let motion = b.motion();
            let removed = b.carve(&EditShape::Sphere { center, radius: 4.0 });
            b = b.into_parts_after_carve(&removed, motion, &mut 4).remove(0);
            if i == 2 {
                continue;
            } // renderer missed one revision
            let up = grid.set_bodies(std::slice::from_ref(&b)).unwrap();
            let dirty = up.body_index_range.unwrap();
            if i == 0 {
                assert!(!dirty.is_empty() && dirty.len() < grid.body_index.len());
                assert_eq!(grid.body_slots[0].dry_offset, None);
            } else if i == 1 {
                assert!(grid.body_slots[0].dry_offset.is_some());
                assert!(grid.body_index.len() > uploaded_index.len());
            }
            uploaded_index.resize(grid.body_index.len(), u32::MAX);
            uploaded_index[dirty.clone()].copy_from_slice(&grid.body_index[dirty]);
            assert_eq!(uploaded_index, grid.body_index);
            let mut fresh = GpuGrid::new(IVec3::ZERO, IVec3::ONE);
            fresh.set_bodies(std::slice::from_ref(&b));
            assert_eq!(grid.body_lights(0), fresh.body_lights(0));
            for z in 0..side {
                for y in 0..side {
                    for x in 0..side {
                        let p = IVec3::new(x, y, z);
                        assert_eq!(body_cell(&grid, &grid.body_slots[0], p), b.get(p));
                    }
                }
            }
        }
        grid.set_bodies(&[]);
        assert!(grid.records.0.is_empty());
    }

    /// Hand-picked boundary cases.
    #[test]
    fn hand_picked_cases() {
        let (w, lo, hi) = small_scene();
        // straight down onto the floor from above, negative y
        let r = raycast_reference(&w, lo, hi, Vec3::new(20.5, 20.5, 20.5), Vec3::new(0.0, -1.0, 0.0), 1000).hit().unwrap();
        assert_eq!(r.cell, IVec3::new(20, -29, 20));
        assert_eq!(r.normal, IVec3::new(0, 1, 0));
        assert!((r.t - (20.5 - (-28.0))).abs() < 1e-4);
        // axis-parallel along -x into the pillar
        let r = raycast_reference(&w, lo, hi, Vec3::new(25.5, 0.5, 0.5), Vec3::new(-1.0, 0.0, 0.0), 1000).hit().unwrap();
        assert_eq!(r.cell, IVec3::new(5, 0, 0));
        assert_eq!(r.normal, IVec3::new(1, 0, 0));
        assert!((r.t - 19.5).abs() < 1e-4);
        // start inside a solid cell
        let r = raycast_reference(&w, lo, hi, Vec3::new(3.5, 0.5, 0.5), Vec3::new(1.0, 0.0, 0.0), 1000).hit().unwrap();
        assert_eq!(r.t, 0.0);
        assert_eq!(r.normal, IVec3::ZERO);
        // empty cell adjacent to solid, moving away → hits the far wall/floor or misses, never the neighbour
        let r = raycast_reference(&w, lo, hi, Vec3::new(6.5, 0.5, 0.5), Vec3::new(1.0, 0.0, 0.0), 1000);
        assert_eq!(r, RayResult::Miss);
        // negative coordinate single cell, from outside the box diagonally
        let r = raycast_reference(&w, lo, hi, Vec3::new(-1.5, -0.5, -0.5), Vec3::new(1.0, 0.0, 0.0), 1000).hit().unwrap();
        assert_eq!(r.cell, IVec3::new(-1, -1, -1));
        assert_eq!(r.normal, IVec3::new(-1, 0, 0));
        assert!((r.t - 0.5).abs() < 1e-6);
        // same rays through the two-level GPU mirror
        let g = GpuGrid::from_world(&w, IVec3::splat(-4), IVec3::splat(8));
        for (o, d) in [
            (Vec3::new(20.5, 20.5, 20.5), Vec3::new(0.0, -1.0, 0.0)),
            (Vec3::new(25.5, 0.5, 0.5), Vec3::new(-1.0, 0.0, 0.0)),
            (Vec3::new(3.5, 0.5, 0.5), Vec3::new(1.0, 0.0, 0.0)),
            (Vec3::new(6.5, 0.5, 0.5), Vec3::new(1.0, 0.0, 0.0)),
            (Vec3::new(-1.5, -0.5, -0.5), Vec3::new(1.0, 0.0, 0.0)),
            (Vec3::new(-40.0, 0.5, 0.5), Vec3::new(1.0, 0.0, 0.0)),
        ] {
            assert_eq!(g.raycast(o, d, 4000), raycast_reference(&w, lo, hi, o, d, 4000), "o={o} d={d}");
        }
    }

    /// Corner tie: a ray along an exact diagonal must not loop or crack.
    #[test]
    fn diagonal_corner_ties() {
        let (w, lo, hi) = small_scene();
        let g = GpuGrid::from_world(&w, IVec3::splat(-4), IVec3::splat(8));
        for d in [Vec3::new(1.0, -1.0, 0.0), Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, -1.0, 1.0)] {
            let d = d.normalize();
            let o = Vec3::new(-10.0, 25.0, -10.0);
            let a = raycast_reference(&w, lo, hi, o, d, 4000);
            let b = g.raycast(o, d, 4000);
            assert_ne!(a, RayResult::StepLimit);
            assert_eq!(a, b);
        }
    }

    /// 10,000 seeded rays, two-level mirror vs independent reference.
    #[test]
    fn ten_thousand_rays_match_reference() {
        let p = GenParams { chunks: IVec3::new(3, 8, 3), ..Default::default() };
        let w = generate_world(&p);
        let dims = p.chunks * 4;
        let g = GpuGrid::from_world(&w, IVec3::ZERO, dims);
        let (lo, hi) = (IVec3::ZERO, dims * 8);
        let mut rng = Rng::new(99);
        let mut hits = 0;
        for i in 0..10_000 {
            let o = Vec3::new(rng.f32() * 140.0 - 22.0, rng.f32() * 300.0, rng.f32() * 140.0 - 22.0);
            let d = Vec3::new(rng.f32() - 0.5, rng.f32() - 0.6, rng.f32() - 0.5).normalize();
            let a = raycast_reference(&w, lo, hi, o, d, 10_000);
            let b = g.raycast(o, d, 10_000);
            match (a, b) {
                (RayResult::Hit(x), RayResult::Hit(y)) => {
                    hits += 1;
                    assert_eq!(x.cell, y.cell, "ray {i}");
                    assert_eq!(x.material, y.material, "ray {i}");
                    assert_eq!(x.normal, y.normal, "ray {i}");
                    // ≤ 0.001 m = 0.01 cells
                    assert!((x.t - y.t).abs() <= 0.01, "ray {i}: {} vs {}", x.t, y.t);
                }
                (x, y) => assert_eq!(x, y, "ray {i}"),
            }
        }
        assert!(hits > 3000, "scene should be hit often, got {hits}");
    }

    /// What a brick entry means, independent of where records sit in the pool.
    fn brick_meaning(g: &GpuGrid, e: u32) -> (u32, Vec<u32>) {
        let Some(at) = record_at(e) else { return (e, vec![]) };
        let record = &g.pool[at as usize..];
        (e & !rays::ENTRY_AT, record[..rays::len(record)].to_vec())
    }

    /// The two-level index stays correct under edits: blocks placed in empty
    /// sky and later removed give the same bricks and the same empty groups as
    /// a fresh build, pages collapse again, and rays through skipped groups
    /// still match the reference.
    #[test]
    fn two_level_index_follows_edits() {
        let p = GenParams { chunks: IVec3::new(3, 40, 3), trees: false, ..Default::default() };
        let mut w = generate_world(&p);
        let dims = p.chunks * 4;
        let mut g = GpuGrid::from_world(&w, IVec3::ZERO, dims);
        assert!(g.empty_groups() > 0, "sky should have empty groups");
        w.drain_dirty_bricks();
        let mut rng = Rng::new(7);
        for i in 0..40u64 {
            let c = IVec3::new((rng.f32() * 96.0) as i32, 1150 + (rng.f32() * 100.0) as i32, (rng.f32() * 96.0) as i32);
            let of = [STONE, crate::material::ids::LEAVES, crate::material::ids::LOG][i as usize % 3];
            w.apply_edit(i + 1, EditShape::Sphere { center: c, radius: 1.0 + rng.f32() * 5.0 }, of);
            if i % 4 == 3 {
                // clear some of them again
                w.apply_edit(i + 1000, EditShape::Sphere { center: c, radius: 7.0 }, AIR);
            }
            let dirty = w.drain_dirty_bricks();
            let up = g.update(&w, &dirty);
            for &(gi, e) in &up.index_entries {
                assert_eq!(g.groups[gi as usize], e);
            }
            // the words in front of a page say which of its bricks hold
            // anything, whatever was put in, taken out or uploaded
            for &e in g.groups.iter().filter(|e| is_page(**e)) {
                let page = e as usize - 1;
                for k in 0..PAGE {
                    let (word, bit) = page_bit(k);
                    let e = g.pool[page + k];
                    let any = |of: fn(MaterialId) -> bool| e != 0 && (0..512).any(|c| of(g.cell_mat(e, IVec3::new(c % 8, c / 8 % 8, c / 64))));
                    let marks = [0, 2, 4, 6].map(|mask| g.pool[page - PAGE_MASK + mask + word] & bit != 0);
                    let wet = e == UNIFORM_BIT | u32::from(crate::material::ids::WATER);
                    assert_eq!(marks, [any(holds_still), e != 0 && !wet, any(|m| m == GRASS), e != 0], "brick {k} of a page after edit {i}");
                }
            }
        }
        let fresh = GpuGrid::from_world(&w, IVec3::ZERO, dims);
        let a: Vec<_> = g.brick_entries().map(|e| brick_meaning(&g, e)).collect();
        let b: Vec<_> = fresh.brick_entries().map(|e| brick_meaning(&fresh, e)).collect();
        assert!(a == b, "bricks differ from a fresh build");
        assert_eq!(g.empty_groups(), fresh.empty_groups());
        assert!(g.page_count() <= fresh.page_count() + 2, "pages should collapse again: {} vs {}", g.page_count(), fresh.page_count());
        let flat = dims.x as usize * dims.y as usize * dims.z as usize * 4;
        eprintln!("two-level index: {} B vs flat {} B ({} pages)", fresh.index_bytes(), flat, fresh.page_count());

        let (lo, hi) = (IVec3::ZERO, dims * 8);
        for i in 0..5_000 {
            let o = Vec3::new(rng.f32() * 140.0 - 22.0, 1100.0 + rng.f32() * 180.0, rng.f32() * 140.0 - 22.0);
            let d = Vec3::new(rng.f32() - 0.5, rng.f32() - 0.5, rng.f32() - 0.5).normalize();
            let a = raycast_reference(&w, lo, hi, o, d, 10_000);
            let b = g.raycast(o, d, 10_000);
            match (a, b) {
                (RayResult::Hit(x), RayResult::Hit(y)) => {
                    assert_eq!((x.cell, x.normal), (y.cell, y.normal), "ray {i}");
                    assert!((x.t - y.t).abs() <= 0.01, "ray {i}");
                }
                (x, y) => assert_eq!(x, y, "ray {i}"),
            }
        }
    }

    /// The table of records says what the bricks and bodies do: `users` of
    /// each offset, and the content it is found by.
    fn check_users(g: &GpuGrid, users: &HashMap<u32, u32>) {
        assert_eq!(users.len(), g.records.0.len());
        for r in g.records.0.iter() {
            assert_eq!(users.get(&r.off), Some(&r.users), "record {}", r.off);
            let words = &g.pool[r.off as usize..(r.off + r.len) as usize];
            assert_eq!(g.records.find(&g.pool, words, record_hash(words)).map(|f| f.off), Some(r.off), "one record holds these words");
        }
    }

    /// Shared records: equal bricks use one record, every record's user count
    /// matches the bricks pointing at it, an edit to one of two equal bricks
    /// leaves the other alone, and after many edits the bricks still mean
    /// what a fresh build says.
    #[test]
    fn shared_records_follow_edits() {
        let p = GenParams { chunks: IVec3::new(3, 40, 3), trees: false, ..Default::default() };
        let mut w = generate_world(&p);
        let dims = p.chunks * 4;
        let mut g = GpuGrid::from_world(&w, IVec3::ZERO, dims);
        let check = |g: &GpuGrid| {
            let mut users: HashMap<u32, u32> = HashMap::new();
            for (_, (o, _)) in g.brick_records() {
                *users.entry(o).or_default() += 1;
            }
            check_users(g, &users);
        };
        let (records, users, _) = g.shared_records();
        assert!(records < users, "{records} records for {users} bricks");
        check(&g);
        w.drain_dirty_bricks();
        // two bricks that share a record: change one, the other keeps its cells
        let shared_pair = {
            let mut by_off: HashMap<u32, Vec<u32>> = HashMap::new();
            for (l, (o, _)) in g.brick_records() {
                by_off.entry(o).or_default().push((l.x + dims.x * (l.y + dims.y * l.z)) as u32);
            }
            let mut v: Vec<_> = by_off.into_values().filter(|v| v.len() >= 2).collect();
            v.sort();
            v.remove(0)
        };
        let at = |li: u32| IVec3::new(li as i32 % dims.x, (li as i32 / dims.x) % dims.y, li as i32 / (dims.x * dims.y)) * BRICK;
        let (a, b) = (at(shared_pair[0]), at(shared_pair[1]));
        let before: Vec<MaterialId> = (0..512).map(|i| g.material_local(b + IVec3::new(i % 8, (i / 8) % 8, i / 64))).collect();
        w.apply_edit(1, EditShape::Box { min: a, max: a + IVec3::new(8, 3, 8) }, crate::material::ids::LOG);
        let dirty = w.drain_dirty_bricks();
        g.update(&w, &dirty);
        let after: Vec<MaterialId> = (0..512).map(|i| g.material_local(b + IVec3::new(i % 8, (i / 8) % 8, i / 64))).collect();
        assert_eq!(before, after);
        assert_eq!(g.material_local(a), crate::material::ids::LOG);
        check(&g);
        let mut rng = Rng::new(5);
        for i in 0..60u64 {
            let c = IVec3::new((rng.f32() * 96.0) as i32, 60 + (rng.f32() * 120.0) as i32, (rng.f32() * 96.0) as i32);
            let m = [AIR, STONE, crate::material::ids::DIRT, PLANKS][i as usize % 4];
            w.apply_edit(i + 10, EditShape::Sphere { center: c, radius: 1.0 + rng.f32() * 6.0 }, m);
            let mut dirty = w.drain_dirty_bricks();
            if i % 3 == 0 {
                // (as a host may name them: in any order, some of them twice)
                dirty.reverse();
                dirty.extend_from_within(..dirty.len() / 2);
            }
            g.update(&w, &dirty);
            check(&g);
        }
        let fresh = GpuGrid::from_world(&w, IVec3::ZERO, dims);
        let x: Vec<_> = g.brick_entries().map(|e| brick_meaning(&g, e)).collect();
        let y: Vec<_> = fresh.brick_entries().map(|e| brick_meaning(&fresh, e)).collect();
        assert!(x == y, "bricks differ from a fresh build");
    }

    /// Material of a body cell as the GPU data says.
    fn body_cell(g: &GpuGrid, slot: &BodySlot, c: IVec3) -> MaterialId {
        let (b, d) = (c / BRICK, body_bricks(slot.dims));
        let e = g.body_index[slot.index_base as usize - g.groups.len() + (b.x + d.x * (b.y + d.y * b.z)) as usize];
        if e == 0 {
            AIR
        } else {
            g.cell_mat(e, c - b * BRICK)
        }
    }

    /// Bodies kept at their revision are not encoded again; after changes,
    /// removals and a terrain build the grid holds the same bodies as one
    /// built from scratch, and every record's user count is right.
    #[test]
    fn body_updates_keep_unchanged_bodies() {
        use crate::body::VoxelBody;
        let mut rng = Rng::new(9);
        let mut bodies: Vec<VoxelBody> = (0..12u64)
            .map(|k| {
                let d = IVec3::new(4 + (k as i32 * 5) % 19, 3 + (k as i32 * 3) % 11, 5 + (k as i32 * 7) % 13);
                let mut cells = vec![];
                for z in 0..d.z {
                    for y in 0..d.y {
                        for x in 0..d.x {
                            if k % 3 == 0 || rng.f32() < 0.7 {
                                cells.push((IVec3::new(x, y, z), [STONE, PLANKS, crate::material::ids::LOG][(x / 3 + y + z) as usize % 3]));
                            }
                        }
                    }
                }
                VoxelBody::from_local(k + 1, d, &cells, Vec3::ZERO, glam::Quat::IDENTITY)
            })
            .collect();
        let p = GenParams { chunks: IVec3::new(2, 6, 2), trees: false, ..Default::default() };
        let w = generate_world(&p);
        let mut g = GpuGrid::from_world(&w, IVec3::ZERO, p.chunks * 4);
        g.set_bodies(&bodies).unwrap();
        let mut uploaded_index = g.body_index.clone();
        // change two bodies, drop one, add one
        for k in [2, 7] {
            let b = &mut bodies[k];
            let (c, _) = b.cells.solid()[0];
            std::sync::Arc::make_mut(&mut b.cells).set(c, AIR);
            b.revision += 1;
        }
        bodies.remove(4);
        bodies.push(VoxelBody::from_local(99, IVec3::new(9, 9, 9), &[(IVec3::new(4, 4, 4), STONE)], Vec3::ZERO, glam::Quat::IDENTITY));
        let up = g.set_bodies(&bodies).unwrap();
        uploaded_index.resize(g.body_index.len(), u32::MAX);
        let dirty = up.body_index_range.unwrap();
        uploaded_index[dirty.clone()].copy_from_slice(&g.body_index[dirty]);
        assert_eq!(uploaded_index, g.body_index);
        let words: u32 = up.pool_ranges.iter().map(|r| r.1).sum();
        assert!(words < 3000, "only the changed bodies are encoded ({words} words)");
        let mut fresh = GpuGrid::from_world(&w, IVec3::ZERO, p.chunks * 4);
        fresh.set_bodies(&bodies).unwrap();
        for (a, b) in g.body_slots.iter().zip(&fresh.body_slots) {
            assert_eq!((a.id, a.revision, a.dims), (b.id, b.revision, b.dims));
            let body = bodies.iter().find(|x| x.id == a.id).unwrap();
            for z in 0..body.dims.z {
                for y in 0..body.dims.y {
                    for x in 0..body.dims.x {
                        let c = IVec3::new(x, y, z);
                        assert_eq!(body_cell(&g, a, c), body.get(c), "body {} cell {c}", a.id);
                        assert_eq!(body_cell(&fresh, b, c), body.get(c));
                    }
                }
            }
        }
        // user counts: terrain bricks plus body records
        let mut users: HashMap<u32, u32> = HashMap::new();
        for (_, (o, _)) in g.brick_records() {
            *users.entry(o).or_default() += 1;
        }
        for d in g.body_cache.values() {
            for o in d.packed_offsets() {
                *users.entry(o).or_default() += 1;
            }
        }
        check_users(&g, &users);
        // all bodies gone: their records are free again
        g.set_bodies(&[]).unwrap();
        assert_eq!(g.records.0.len(), g.brick_records().map(|r| r.1 .0).collect::<std::collections::HashSet<_>>().len());
    }

    /// A single-brick edit uploads only that brick + its index entry.
    #[test]
    fn local_edit_upload_is_local() {
        let p = GenParams { chunks: IVec3::new(3, 40, 3), trees: false, bridge: false, ..Default::default() };
        let mut w = generate_world(&p);
        let mut g = GpuGrid::from_world(&w, IVec3::ZERO, p.chunks * 4);
        w.drain_dirty_bricks();
        // a cell under the surface, in a brick that has lost one already
        let target = IVec3::new(40, 0, 40);
        let top = (0..p.size().y).rev().find(|&y| w.is_solid(target.with_y(y)) && y % BRICK < BRICK - 1).unwrap();
        w.apply_edit(2, EditShape::Cell(target.with_y(top + 1)), PLANKS);
        let dirty = w.drain_dirty_bricks();
        g.update(&w, &dirty);
        let (_, cs) = w.apply_edit(1, EditShape::Cell(target.with_y(top)), AIR);
        assert_eq!(cs.bricks.len(), 1);
        let dirty = w.drain_dirty_bricks();
        let up = g.update(&w, &dirty);
        // the brick's page slot and its record: no group entry changes
        assert_eq!(up.index_entries.len(), 0);
        assert!(up.pool_ranges.len() <= 2);
        // one index entry + at most one packed record (≤ mask+header+palette+16-bit indices)
        assert!(g.uploaded_bytes_last <= 4 + (17 + 256 + 256) * 4, "{}", g.uploaded_bytes_last);
        // the mirror reflects the edit
        assert_eq!(g.material_local(target.with_y(top)), AIR);
    }

    /// Place on each of the six faces of one block via ray picking.
    #[test]
    fn six_faces_place_only_neighbours() {
        let mut w = World::new();
        w.ensure_chunk(IVec3::ZERO);
        let c = IVec3::new(16, 16, 16);
        w.apply_edit(1, EditShape::Cell(c), STONE);
        let before = w.material_counts();
        let mut placed = std::collections::HashSet::new();
        let dirs = [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z];
        for (i, d) in dirs.iter().enumerate() {
            let g = GpuGrid::from_world(&w, IVec3::ZERO, IVec3::splat(4));
            let o = (c + *d * 10).as_vec3() + Vec3::splat(0.5);
            let h = g.raycast(o, -d.as_vec3(), 1000).hit().unwrap();
            assert_eq!(h.cell, c);
            assert_eq!(h.normal, *d);
            let target = h.cell + h.normal;
            w.apply_edit(10 + i as u64, EditShape::Cell(target), PLANKS);
            placed.insert(target);
        }
        let after = w.material_counts();
        assert_eq!(after.get(&PLANKS).copied().unwrap_or(0), 6);
        assert_eq!(before.get(&STONE), after.get(&STONE));
        for d in dirs {
            assert!(placed.contains(&(c + d)));
        }
    }
}
