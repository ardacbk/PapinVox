//! The land past the generated box, loaded into the simulation around the
//! player and let go again far from it: the world has no edge.
//!
//! The box ([`GenParams::chunks`]) is generated whole when the world is
//! made. Past it, the land of [`FarLand`] in fine cells is loaded column by
//! column within [`LOAD_HALF_M`] of the focus ([`Command::Focus`], which the
//! app sends as the player moves) and around every body. A column that is
//! again just as it was generated (no changed chunk, its water as it came
//! in) and has no body near is let go once it is [`KEEP_HALF_M`] away.
//! Land that a command reaches is loaded before the command runs, above and
//! below the loaded rows too (`Sim::stream_ensure`): digging, building,
//! blasts and fire work the same everywhere, and changed land stays.
//!
//! Loading is part of the simulation. Which columns come in on which tick
//! follows from the commands and the state alone, so replays, saves and
//! digests stay exact. Columns are generated ahead on other threads
//! ([`Stream::prefetch`]); one that is not ready when its tick comes is
//! generated on the spot, into the same chunks.
//!
//! [`Command::Focus`]: crate::sim::Command::Focus

use crate::far::FarLand;
use crate::fasthash::{FastMap, FastSet};
use crate::gen::GenParams;
use crate::lod::FarTerrain;
use crate::material::{blocks_ray, ids::STONE};
use crate::sim::Sim;
use crate::world::{Brick, Chunk, CHUNK};
use glam::{IVec2, IVec3};
use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};

/// The land is loaded this far from the focus each way (a square), metres
/// (the land drawn in fine cells reaches about as far) ...
pub const LOAD_HALF_M: f32 = 24.0;
/// ... and let go, when it is as generated, past this.
pub const KEEP_HALF_M: f32 = 32.0;
/// Air over the land loaded with it, metres.
const HEADROOM_M: f32 = 3.0;
/// Land is loaded this far round a body, metres.
const BODY_REACH_M: f32 = 2.0;
/// Columns loaded for the focus in one tick at most: about 10 m of new
/// land a second, faster than anyone runs.
const LOADS_PER_TICK: usize = 48;
/// Land is let go a few columns a tick (faster than it comes in).
const UNLOADS_PER_TICK: usize = 64;
/// Columns kept made in a [`ColumnCache`] at most (about 56 m square:
/// the land loaded round the player, the land drawn round the eye and what
/// is made ahead of both).
const CACHE_COLUMNS: usize = 20_000;

/// The rows of one column, as generated: `chunks[i]` is chunk row `floor + i`.
pub(crate) struct Column {
    floor: i32,
    chunks: Vec<Arc<Chunk>>,
}

/// Loaded columns past the box: (x, z) chunk column to its loaded rows
/// `from..to`.
pub type Columns = BTreeMap<(i32, i32), (i32, i32)>;

/// The loaded land past the box (see the module).
pub struct Stream {
    far: Arc<FarLand>,
    /// The box's size in chunks.
    home: IVec3,
    focus: Option<IVec3>,
    /// Loaded columns with their chunk rows (from, to). A column of the box
    /// is listed only when rows above or below the box were loaded into it.
    columns: Columns,
    /// Columns still to load for the focus, nearest last.
    pending: Vec<(i32, i32)>,
    /// One distance order for both the deterministic loader and prefetch.
    offsets: Arc<[(i32, i32)]>,
    /// Cleared after the last clean-up until the focus moves or new land
    /// outside the keep square arrives (a body or an edit).
    check_outside: bool,
    // Warm only the cache. The tick still chooses the actual columns
    // after commands, body movement and changes of focus.
    warming: Option<std::thread::JoinHandle<()>>,
    /// Loaded columns with a changed chunk: they stay (a chunk's revision
    /// never goes back to 0). Found again after a load.
    changed: std::collections::BTreeSet<(i32, i32)>,
    shared: Arc<Shared>,
    cache: Arc<ColumnCache>,
    /// Columns loaded, and how many of them had to be generated on the
    /// spot (not ready from the threads ahead), for measurements.
    pub loaded_count: u64,
    pub made_here: u64,
}

#[derive(Default)]
struct Shared {
    state: Mutex<Ahead>,
    wake: Condvar,
}

/// What the generating threads share with the simulation.
#[derive(Default)]
struct Ahead {
    /// Around where (chunk column) land is wanted next.
    want: Option<IVec2>,
    loaded: FastSet<(i32, i32)>,
    running: bool,
    quit: bool,
}

fn half_chunks(metres: f32) -> i32 {
    (metres / crate::VOXEL_M / CHUNK as f32).ceil() as i32
}

/// The rows of the far land's fine column (`cx`, `cz`) as generated, from
/// row 0 up to over everything on it (all air above).
struct Rows {
    /// The rows under this one hold the same chunk as it, the first of
    /// `chunks`: the rock of a mountain, hundreds of rows deep.
    deep: usize,
    chunks: Box<[Option<Arc<Chunk>>]>,
}

impl Rows {
    fn new(mut chunks: Vec<Option<Arc<Chunk>>>) -> Self {
        let same = |a: &Option<Arc<Chunk>>, b: &Option<Arc<Chunk>>| matches!((a, b), (Some(a), Some(b)) if Arc::ptr_eq(a, b));
        let deep = chunks.iter().skip(1).take_while(|c| same(c, &chunks[0])).count();
        chunks.drain(..deep);
        Self { deep, chunks: chunks.into() }
    }

    fn len(&self) -> usize {
        self.deep + self.chunks.len()
    }

    fn get(&self, row: usize) -> Option<&Arc<Chunk>> {
        self.chunks.get(row.saturating_sub(self.deep))?.as_ref()
    }
}

type CachedRows = Arc<std::sync::OnceLock<Arc<Rows>>>;

/// Fine columns of the far land as generated, shared by the land loaded
/// into the simulation ([`Stream`]) and the land drawn in fine cells round
/// the eye ([`CachedFar`]): flying over new land, each column is made once
/// instead of once for each. The columns used least lately are let go past
/// `CACHE_COLUMNS`.
#[derive(Default)]
pub struct ColumnCache {
    map: Mutex<FastMap<(i32, i32), (CachedRows, u64)>>,
    stamp: std::sync::atomic::AtomicU64,
}

impl ColumnCache {
    fn touch(&self) -> u64 {
        self.stamp.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    fn contains(&self, k: (i32, i32)) -> bool {
        self.map.lock().unwrap().get(&k).is_some_and(|(rows, _)| rows.get().is_some())
    }

    /// Column (`cx`, `cz`), made here if no one made it yet.
    fn get_or_make(&self, far: &FarLand, cx: i32, cz: i32) -> Arc<Rows> {
        // The focus, prefetch and display workers often meet at the same
        // column. Reserve its slot before generating outside the map lock.
        let mut map = self.map.lock().unwrap();
        let e = map.entry((cx, cz)).or_default();
        e.1 = self.touch();
        let rows = e.0.clone();
        if map.len() > CACHE_COLUMNS {
            // let the quarter used least lately go: taken out here, freed
            // on another thread (thousands of chunks; the simulation's
            // thread may be waiting for this lock)
            let mut stamps: Vec<u64> = map.values().map(|e| e.1).collect();
            let cut = CACHE_COLUMNS / 4;
            let (_, &mut limit, _) = stamps.select_nth_unstable(cut);
            let old: Vec<(i32, i32)> = map.iter().filter(|e| e.1 .1 <= limit).map(|e| *e.0).collect();
            let gone: Vec<CachedRows> = old.iter().filter_map(|k| map.remove(k)).map(|e| e.0).collect();
            drop(map);
            std::thread::spawn(move || drop(gone));
        } else {
            drop(map);
        }
        rows.get_or_init(|| {
            let o = IVec2::new(cx, cz) * CHUNK;
            let top = (far.top(o, o + IVec2::splat(CHUNK)).div_euclid(CHUNK) + 1).max(1);
            Arc::new(Rows::new(far.column(0, cx, cz, 0..top)))
        })
        .clone()
    }
}

/// The far land with its fine columns taken from a [`ColumnCache`] (and
/// left there for the land the simulation loads).
pub struct CachedFar<'a> {
    pub far: &'a FarLand,
    pub cache: &'a ColumnCache,
}

impl FarTerrain for CachedFar<'_> {
    fn column(&self, shift: u32, cx: i32, cz: i32, cy: std::ops::Range<i32>) -> Vec<Option<Arc<Chunk>>> {
        if shift != 0 {
            return self.far.column(shift, cx, cz, cy);
        }
        let rows = self.cache.get_or_make(self.far, cx, cz);
        // under row 0 (dug out land only): made here
        let under = if cy.start < 0 { self.far.column(0, cx, cz, cy.start..cy.end.min(0)) } else { vec![] };
        let start = cy.start;
        cy.map(|y| if y < 0 { under[(y - start) as usize].clone() } else { rows.get(y as usize).cloned() }).collect()
    }

    fn top(&self, lo: IVec2, hi: IVec2) -> i32 {
        self.far.top(lo, hi)
    }
}

/// Column (`cx`, `cz`) of the far land in fine cells: from the chunk over
/// its deepest rock (rays and water stop on that) to [`HEADROOM_M`] of air
/// over everything that grows on it.
fn make_column(far: &FarLand, cache: &ColumnCache, cx: i32, cz: i32) -> Column {
    let rows = cache.get_or_make(far, cx, cz);
    let deep = |y: &usize| rows.get(*y).is_some_and(|ch| ch.is_collapsed() && matches!(ch.brick(0), Brick::Uniform(m) if blocks_ray(*m)));
    let floor = ((0..rows.len()).find(|y| !deep(y)).unwrap_or(0) as i32 - 1).max(0);
    // room over the land for a walker's head and a thrown piece
    let air = (HEADROOM_M / crate::VOXEL_M / CHUNK as f32).ceil() as i32;
    let end = (0..rows.len()).rev().find(|&y| rows.get(y).is_some()).map_or(floor, |i| i as i32 + 1) + air;
    let chunks = (floor..end).map(|y| rows.get(y as usize).cloned().unwrap_or_else(|| Chunk::default().shared())).collect();
    Column { floor, chunks }
}

impl Stream {
    /// The land around the landscape `p`; None for worlds without far land.
    pub fn new(p: &GenParams) -> Option<Self> {
        let far = Arc::new(FarLand::new(p)?);
        let reach = half_chunks(LOAD_HALF_M) + 2;
        let mut offsets: Vec<_> = (-reach..=reach).flat_map(|z| (-reach..=reach).map(move |x| (x, z))).collect();
        offsets.sort_unstable_by_key(|&(x, z)| (x * x + z * z, z, x));
        Some(Self {
            far,
            home: p.chunks,
            focus: None,
            columns: BTreeMap::new(),
            pending: vec![],
            offsets: offsets.into(),
            check_outside: true,
            warming: None,
            changed: Default::default(),
            shared: Arc::default(),
            cache: Arc::default(),
            loaded_count: 0,
            made_here: 0,
        })
    }

    /// The columns made for this land, to share with the land drawn round
    /// the eye (see [`CachedFar`]).
    pub fn cache(&self) -> Arc<ColumnCache> {
        self.cache.clone()
    }

    /// Where the land is loaded around (global cells), once a focus came.
    pub fn focus(&self) -> Option<IVec3> {
        self.focus
    }

    /// The loaded columns past the box (and the box's columns with rows
    /// loaded over or under it): chunk column → chunk rows (from, to).
    pub fn columns(&self) -> &Columns {
        &self.columns
    }

    /// An unallocated row above a fully generated column is known sky.
    /// Edits materialize it on demand in `stream_ensure`. Unknown columns
    /// and the rock below a column are never reported as empty space.
    pub fn above_loaded(&self, chunk: IVec3) -> bool {
        self.band(chunk.x, chunk.z).is_some_and(|(_, top)| chunk.y >= top)
    }

    fn in_home(&self, cx: i32, cz: i32) -> bool {
        (0..self.home.x).contains(&cx) && (0..self.home.z).contains(&cz)
    }

    /// The rows loaded in column (`cx`, `cz`), if any.
    fn band(&self, cx: i32, cz: i32) -> Option<(i32, i32)> {
        self.columns.get(&(cx, cz)).copied().or_else(|| self.in_home(cx, cz).then_some((0, self.home.y)))
    }

    /// Chunk `c` as generated (one past a column's loaded rows).
    fn generated(&self, c: IVec3) -> Arc<Chunk> {
        if self.in_home(c.x, c.z) {
            // under the box is rock, over it sky
            return if c.y < 0 { Chunk::uniform(STONE) } else { Chunk::default() }.shared();
        }
        self.far.column(0, c.x, c.z, c.y..c.y + 1).pop().flatten().unwrap_or_else(|| Chunk::default().shared())
    }

    /// The column (`cx`, `cz`), from the threads that generate ahead or made
    /// here and now.
    fn take(&mut self, cx: i32, cz: i32) -> Column {
        self.shared.state.lock().unwrap().loaded.insert((cx, cz));
        self.loaded_count += 1;
        if !self.cache.contains((cx, cz)) {
            self.made_here += 1;
        }
        make_column(&self.far, &self.cache, cx, cz)
    }

    /// Whether the land a focus at `at` (global cells) loads first is made
    /// already: then [`Command::Focus`](crate::sim::Command::Focus) loads it
    /// without making any on the simulation's thread.
    pub fn made_around(&self, at: IVec3) -> bool {
        let c = IVec2::new(at.x, at.z).div_euclid(IVec2::splat(CHUNK));
        let r = half_chunks(LOAD_HALF_M);
        let first = self
            .offsets
            .iter()
            .filter(|&&(dx, dz)| dx.abs().max(dz.abs()) <= r)
            .map(|&(dx, dz)| (c.x + dx, c.y + dz))
            .filter(|&(x, z)| !self.in_home(x, z) && !self.columns.contains_key(&(x, z)))
            .take(LOADS_PER_TICK);
        let map = self.cache.map.lock().unwrap();
        first.into_iter().all(|k| map.get(&k).is_some_and(|(rows, _)| rows.get().is_some()))
    }

    pub(crate) fn ready(&self) -> bool {
        self.warming.as_ref().is_none_or(|h| h.is_finished())
    }

    fn warm_next(&mut self) {
        let cold: Vec<_> =
            self.pending.iter().rev().copied().filter(|k| !self.columns.contains_key(k)).take(LOADS_PER_TICK).filter(|&k| !self.cache.contains(k)).collect();
        if cold.is_empty() {
            return;
        }
        let (far, cache) = (self.far.clone(), self.cache.clone());
        // as the rest of the land made ahead: on the cores background work
        // may use, so that the frame keeps its own
        self.warming = Some(std::thread::spawn(move || {
            crate::gen::as_background(crate::gen::Background::Ahead, || {
                crate::gen::par_map_with_workers(&cold, 4, |&(x, z)| {
                    cache.get_or_make(&far, x, z);
                });
            })
        }));
    }

    fn set_focus(&mut self, at: IVec3) {
        self.focus = Some(at);
        let c = IVec2::new(at.x, at.z).div_euclid(IVec2::splat(CHUNK));
        let r = half_chunks(LOAD_HALF_M);
        self.pending.clear();
        self.check_outside = true;
        for &(dx, dz) in self.offsets.iter().rev() {
            if dx.abs().max(dz.abs()) > r {
                continue;
            }
            let (x, z) = (c.x + dx, c.y + dz);
            if !self.in_home(x, z) && !self.columns.contains_key(&(x, z)) {
                self.pending.push((x, z));
            }
        }
        self.prefetch(at);
    }

    /// Start generating the land around `at` (global cells) on other
    /// threads, ahead of [`Command::Focus`](crate::sim::Command::Focus)
    /// asking for it: the app calls this with where the player will soon be.
    /// It changes nothing in the simulation.
    pub fn prefetch(&self, at: IVec3) {
        let c = IVec2::new(at.x, at.z).div_euclid(IVec2::splat(CHUNK));
        let mut s = self.shared.state.lock().unwrap();
        if s.want == Some(c) {
            return;
        }
        s.want = Some(c);
        if !s.running {
            s.running = true;
            let (shared, far, cache, home) = (self.shared.clone(), self.far.clone(), self.cache.clone(), self.home);
            let offsets = self.offsets.clone();
            std::thread::spawn(move || crate::gen::as_background(crate::gen::Background::Ahead, || generate_ahead(&shared, &far, &cache, home, &offsets)));
        }
        drop(s);
        self.shared.wake.notify_all();
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap().quit = true;
        self.shared.wake.notify_all();
    }
}

/// The generating thread: the columns around the wanted place that are
/// neither loaded nor made, nearest first, a batch at a time on the cores
/// that background work may use (first of all background work).
fn generate_ahead(shared: &Shared, far: &FarLand, cache: &ColumnCache, home: IVec3, offsets: &[(i32, i32)]) {
    let workers = crate::gen::background_cores();
    let in_home = |x: i32, z: i32| (0..home.x).contains(&x) && (0..home.z).contains(&z);
    // Resume at the next offset rather than rescanning the whole window.
    let mut centre = None;
    let mut next = 0;
    loop {
        let batch: Vec<(i32, i32)> = {
            let mut s = shared.state.lock().unwrap();
            loop {
                if s.quit {
                    return;
                }
                if let Some(c) = s.want {
                    if centre != Some(c) {
                        centre = Some(c);
                        next = 0;
                    }
                    let mut cols = vec![];
                    let made = cache.map.lock().unwrap();
                    while next < offsets.len() && cols.len() < 20 * workers {
                        let (dx, dz) = offsets[next];
                        next += 1;
                        let (x, z) = (c.x + dx, c.y + dz);
                        if !in_home(x, z) && !s.loaded.contains(&(x, z)) && !made.contains_key(&(x, z)) {
                            cols.push((x, z));
                        }
                    }
                    if !cols.is_empty() {
                        break cols;
                    }
                }
                s = shared.wake.wait(s).unwrap();
            }
        };
        crate::gen::par_map_with_workers(&batch, workers, |&(x, z)| {
            cache.get_or_make(far, x, z);
        });
    }
}

impl Sim {
    /// Load the land past the generated box around `p`'s landscape as the
    /// player and the bodies move (see [`crate::stream`]); does nothing for
    /// a world without far land.
    pub fn set_terrain(&mut self, p: &GenParams) {
        self.stream = Stream::new(p);
        if self.stream.is_some() {
            // room for the loaded land, so that the map does not grow (and
            // move every chunk) while the player walks
            let side = 2 * half_chunks(KEEP_HALF_M) as usize + 1;
            self.world.reserve_chunks(side * side * 24);
        }
    }

    pub(crate) fn set_focus(&mut self, at: IVec3) {
        if let Some(st) = &mut self.stream {
            st.set_focus(at);
        }
    }

    /// Bring column (`cx`, `cz`) into the world, as generated.
    fn load_column(&mut self, cx: i32, cz: i32) {
        let Some(st) = &mut self.stream else { return };
        let col = st.take(cx, cz);
        self.install_column(cx, cz, col);
    }

    fn install_column(&mut self, cx: i32, cz: i32, col: Column) {
        let st = self.stream.as_mut().unwrap();
        let mut coords = Vec::with_capacity(col.chunks.len());
        let end = col.floor + col.chunks.len() as i32;
        for (cy, ch) in (col.floor..).zip(col.chunks) {
            let c = IVec3::new(cx, cy, cz);
            self.water.on_chunk_loaded(c, &ch, true);
            self.world.chunks.insert_shared(c, ch);
            coords.push(c);
        }
        st.columns.insert((cx, cz), (col.floor, end));
        if let Some(f) = st.focus {
            let dx = (cx - f.x.div_euclid(CHUNK)).abs();
            let dz = (cz - f.z.div_euclid(CHUNK)).abs();
            st.check_outside |= dx.max(dz) > half_chunks(KEEP_HALF_M);
        }
        self.rigid.forget_chunks(&coords);
    }

    /// Bring in several columns, in order; the ones not made ahead are made
    /// side by side.
    fn load_columns(&mut self, batch: Vec<(i32, i32)>) {
        let Some(st) = &mut self.stream else { return };
        let cold = batch.iter().filter(|&&key| !st.cache.contains(key)).count();
        if cold >= 3 {
            st.shared.state.lock().unwrap().loaded.extend(batch.iter().copied());
            st.loaded_count += batch.len() as u64;
            st.made_here += cold as u64;
            let columns = crate::gen::par_map_with_workers(&batch, 4, |&(x, z)| make_column(&st.far, &st.cache, x, z));
            for ((x, z), col) in batch.into_iter().zip(columns) {
                self.install_column(x, z, col);
            }
        } else {
            for (x, z) in batch {
                self.load_column(x, z);
            }
        }
    }

    /// Put the generated rows `rows` of column (`cx`, `cz`) into the world
    /// (next to its loaded ones).
    fn load_rows(&mut self, cx: i32, cz: i32, rows: std::ops::Range<i32>) {
        let Some(st) = &mut self.stream else { return };
        if rows.is_empty() {
            return;
        }
        let (from, to) = st.band(cx, cz).unwrap_or((rows.start, rows.start));
        // under the far land: its rock, made together; under the box: rock;
        // over the loaded rows (everything that grows is under their top): air
        let made: Vec<Arc<Chunk>> = if st.in_home(cx, cz) {
            rows.clone().map(|cy| st.generated(IVec3::new(cx, cy, cz))).collect()
        } else if rows.start < from {
            st.far.column(0, cx, cz, rows.clone()).into_iter().map(|ch| ch.unwrap_or_else(|| Chunk::default().shared())).collect()
        } else {
            rows.clone().map(|_| Chunk::default().shared()).collect()
        };
        let mut coords = vec![];
        for (cy, ch) in rows.clone().zip(made) {
            let c = IVec3::new(cx, cy, cz);
            if self.world.chunk(c).is_some() {
                continue;
            }
            self.water.on_chunk_loaded(c, &ch, true);
            self.world.insert_generated(c, ch);
            coords.push(c);
        }
        st.columns.insert((cx, cz), (from.min(rows.start), to.max(rows.end)));
        self.rigid.forget_chunks(&coords);
    }

    /// Make sure the land from cell `lo` to `hi` (and a chunk round it) is
    /// in the world before a command works on it: past the box, over it and
    /// under it.
    pub(crate) fn stream_ensure(&mut self, lo: IVec3, hi: IVec3) {
        let Some(st) = &self.stream else { return };
        let (c0, c1) = (lo.div_euclid(IVec3::splat(CHUNK)) - IVec3::ONE, hi.div_euclid(IVec3::splat(CHUNK)) + IVec3::ONE);
        // a command far beyond any land is not a reason to make it
        if (c1 - c0).max_element() > 4 * half_chunks(KEEP_HALF_M) {
            return;
        }
        let home = st.home;
        for cz in c0.z..=c1.z {
            for cx in c0.x..=c1.x {
                let Some(st) = &self.stream else { return };
                let inside = st.in_home(cx, cz);
                if inside && c0.y >= 0 && c1.y < home.y {
                    continue;
                }
                if !inside && !st.columns.contains_key(&(cx, cz)) {
                    self.load_column(cx, cz);
                }
                let Some(st) = &self.stream else { return };
                let (from, to) = st.band(cx, cz).unwrap();
                if c0.y < from {
                    self.load_rows(cx, cz, c0.y..from);
                }
                if c1.y >= to {
                    self.load_rows(cx, cz, to..c1.y + 1);
                }
            }
        }
    }

    /// The columns within reach of a body, past the box.
    fn body_columns(&self) -> Vec<(i32, i32)> {
        let Some(st) = &self.stream else { return vec![] };
        let reach = BODY_REACH_M / crate::VOXEL_M;
        let mut out = vec![];
        for b in &self.bodies {
            let (lo, hi) = b.world_aabb();
            let c0 = (glam::Vec2::new(lo.x, lo.z) - reach).floor().as_ivec2().div_euclid(IVec2::splat(CHUNK));
            let c1 = (glam::Vec2::new(hi.x, hi.z) + reach).floor().as_ivec2().div_euclid(IVec2::splat(CHUNK));
            for z in c0.y..=c1.y {
                for x in c0.x..=c1.x {
                    if !st.in_home(x, z) {
                        out.push((x, z));
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Load the sky the bodies are in: a column is loaded up
    /// to a little over its own land, so the top of a tall tree tipping over
    /// the low land next to it would hit the end of the world in mid-air.
    fn ensure_body_rows(&mut self) {
        let Some(st) = &self.stream else { return };
        let reach = BODY_REACH_M / crate::VOXEL_M;
        let mut short = vec![];
        for b in &self.bodies {
            let (lo, hi) = b.world_aabb();
            let c0 = (lo - reach).floor().as_ivec3().div_euclid(IVec3::splat(CHUNK));
            let c1 = (hi + reach).floor().as_ivec3().div_euclid(IVec3::splat(CHUNK));
            for z in c0.z..=c1.z {
                for x in c0.x..=c1.x {
                    let Some((_, to)) = st.band(x, z) else { continue };
                    // something flung out of the world does not take it along
                    if c1.y >= to && c1.y < to + 64 {
                        short.push((x, z, to, c1.y + 1));
                    }
                }
            }
        }
        for (x, z, from, to) in short {
            self.load_rows(x, z, from..to);
        }
    }

    /// The land's part of a tick: the land round the bodies, some of the
    /// land round the focus, and now and then letting go of what is far.
    pub(crate) fn stream_tick(&mut self) {
        if self.stream.is_none() {
            return;
        }
        let bodies = self.body_columns();
        let st = self.stream.as_ref().unwrap();
        let wanted: Vec<(i32, i32)> = bodies.iter().copied().filter(|k| !st.columns.contains_key(k)).collect();
        self.load_columns(wanted);
        self.ensure_body_rows();
        // A cold cache can otherwise serialize a full tick of terrain
        // generation on the player thread. Keep installation in focus order.
        let st = self.stream.as_mut().unwrap();
        if let Some(job) = st.warming.take() {
            job.join().expect("warming terrain columns");
        }
        let mut batch = Vec::new();
        while batch.len() < LOADS_PER_TICK {
            let Some(key) = st.pending.pop() else { break };
            if !st.columns.contains_key(&key) {
                batch.push(key);
            }
        }
        self.load_columns(batch);
        self.unload_far(&bodies);
        self.stream.as_mut().unwrap().warm_next();
    }

    /// Let go of the columns far from the focus that are as generated.
    fn unload_far(&mut self, bodies: &[(i32, i32)]) {
        let st = self.stream.as_ref().unwrap();
        let Some(f) = st.focus else { return };
        if !st.check_outside || st.columns.len() <= st.changed.len() {
            return;
        }
        let f = IVec2::new(f.x, f.z).div_euclid(IVec2::splat(CHUNK));
        let keep = half_chunks(KEEP_HALF_M);
        let far: Vec<((i32, i32), (i32, i32))> = st
            .columns
            .iter()
            .filter(|(&(x, z), _)| {
                !st.in_home(x, z) && (x - f.x).abs().max((z - f.y).abs()) > keep && bodies.binary_search(&(x, z)).is_err() && !st.changed.contains(&(x, z))
            })
            .map(|(&k, &v)| (k, v))
            .collect();
        if far.is_empty() {
            self.stream.as_mut().unwrap().check_outside = bodies.iter().any(|&(x, z)| (x - f.x).abs().max((z - f.y).abs()) > keep);
            return;
        }
        let mut gone = vec![];
        for ((x, z), (from, to)) in far {
            if gone.len() >= UNLOADS_PER_TICK {
                break;
            }
            let changed = (from..to).any(|y| self.world.chunk(IVec3::new(x, y, z)).is_some_and(|ch| ch.revision > 0));
            if changed {
                self.stream.as_mut().unwrap().changed.insert((x, z));
                continue;
            }
            let pristine = (from..to).all(|y| {
                let c = IVec3::new(x, y, z);
                self.world.chunk(c).is_none_or(|ch| self.water.chunk_untouched(c, ch))
            });
            if pristine {
                gone.push((x, z, from, to));
            }
        }
        let (mut coords, mut freed) = (vec![], vec![]);
        for (x, z, from, to) in gone {
            for y in from..to {
                let c = IVec3::new(x, y, z);
                if let Some(ch) = self.world.chunks.remove_shared(&c) {
                    self.water.on_chunk_unloaded(c);
                    coords.push(c);
                    freed.push(ch);
                }
            }
            let st = self.stream.as_mut().unwrap();
            st.columns.remove(&(x, z));
            st.shared.state.lock().unwrap().loaded.remove(&(x, z));
        }
        self.rigid.forget_chunks(&coords);
        // hundreds of separately allocated bricks: freed on another thread
        if !freed.is_empty() {
            std::thread::spawn(move || drop(freed));
        }
    }

    /// Take back the loaded land of a save: `focus` and the loaded columns
    /// (their chunks must already be in the world).
    pub(crate) fn restore_stream(&mut self, focus: Option<IVec3>, columns: Columns) {
        let Some(st) = &mut self.stream else { return };
        {
            let mut s = st.shared.state.lock().unwrap();
            s.loaded = columns.keys().copied().collect();
        }
        st.columns = columns;
        st.focus = None;
        st.pending.clear();
        if let Some(f) = focus {
            st.set_focus(f);
        }
    }
}

/// The generated rows of the columns `columns` (chunk column → rows) that
/// `have` does not hold, made on all cores: what a save leaves out.
pub(crate) fn regenerate(p: &GenParams, columns: &Columns, have: impl Fn(IVec3) -> bool + Sync) -> Vec<(IVec3, Arc<Chunk>)> {
    let Some(st) = Stream::new(p) else { return vec![] };
    let cols: Vec<((i32, i32), (i32, i32))> = columns.iter().map(|(&k, &v)| (k, v)).collect();
    let parts = crate::gen::par_map(&cols, |&((x, z), (from, to))| {
        let missing: Vec<i32> = (from..to).filter(|&y| !have(IVec3::new(x, y, z))).collect();
        if missing.is_empty() {
            return vec![];
        }
        if st.in_home(x, z) {
            return missing.into_iter().map(|y| (IVec3::new(x, y, z), st.generated(IVec3::new(x, y, z)))).collect();
        }
        let (lo, hi) = (missing[0], missing[missing.len() - 1] + 1);
        let made = st.far.column(0, x, z, lo..hi);
        missing.into_iter().map(|y| (IVec3::new(x, y, z), made[(y - lo) as usize].clone().unwrap_or_else(|| Chunk::default().shared()))).collect()
    });
    parts.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::Command;
    use crate::world::{EditShape, AIR};
    use crate::RES;
    use glam::Vec3;

    fn landscape() -> GenParams {
        GenParams { chunks: IVec3::new(40, 80, 80), ..Default::default() }
    }

    #[test]
    fn sorted_offsets_keep_the_original_tie_order() {
        let p = landscape();
        let mut st = Stream::new(&p).unwrap();
        let c = IVec2::new(-2, 7);
        let r = half_chunks(LOAD_HALF_M);
        st.set_focus(IVec3::new(c.x, 0, c.y) * CHUNK);
        let mut expected = vec![];
        for z in c.y - r..=c.y + r {
            for x in c.x - r..=c.x + r {
                if !st.in_home(x, z) {
                    expected.push((x, z));
                }
            }
        }
        expected.sort_unstable_by_key(|&(x, z)| ((x - c.x).pow(2) + (z - c.y).pow(2), z, x));
        assert_eq!(st.pending.iter().rev().copied().collect::<Vec<_>>(), expected);
    }

    #[test]
    fn editing_a_shared_column_preserves_its_generated_copy() {
        let mut sim = Sim::new(crate::world::World::new());
        sim.set_terrain(&landscape());
        sim.load_column(-1, 3);
        let stream = sim.stream.as_ref().unwrap();
        let (from, _) = stream.columns[&(-1, 3)];
        let chunk = IVec3::new(-1, from, 3);
        let p = chunk * CHUNK;
        let original = stream.cache.get_or_make(&stream.far, -1, 3);
        let pristine = &**original.get(from as usize).unwrap();
        assert!(std::ptr::eq(pristine, sim.world.chunk(chunk).unwrap()));
        assert_eq!(sim.world.material(p), STONE);
        sim.world.set_raw(p, AIR);
        assert_eq!(sim.world.material(p), AIR);
        assert_eq!(pristine.brick(0).get(0), STONE);
        assert!(!std::ptr::eq(pristine, sim.world.chunk(chunk).unwrap()));
    }

    /// Any rows of a far column are the same chunks: loading, digging under
    /// it and a save's regeneration all agree.
    #[test]
    fn far_rows_do_not_depend_on_the_rows_asked_for() {
        let p = landscape();
        let far = FarLand::new(&p).expect("far land");
        let (cx, cz) = (p.chunks.x + 3, -2);
        let whole = far.column(0, cx, cz, 0..80);
        for y in 0..80 {
            let one = far.column(0, cx, cz, y..y + 1).pop().flatten();
            let same = match (&whole[y as usize], &one) {
                (None, None) => true,
                (Some(a), Some(b)) => (0..64).all(|s| a.brick(s) == b.brick(s)),
                _ => false,
            };
            assert!(same, "row {y}");
        }
    }

    #[test]
    fn the_land_follows_the_focus_and_is_let_go_unless_changed() {
        let p = landscape();
        let mut sim = Sim::new(crate::gen::generate_world(&p));
        sim.set_terrain(&p);
        let size = p.size();
        let out = IVec3::new(size.x + 80 * RES, 0, size.z / 2);
        sim.submit(Command::Focus { at: out });
        // a square of 48 m, 10 m of it a second
        for _ in 0..330 {
            sim.step();
        }
        assert!(sim.stream.as_ref().unwrap().pending.is_empty(), "all of the land round the focus is loaded");
        let col = out.div_euclid(IVec3::splat(CHUNK));
        assert!(sim.stream.as_ref().unwrap().columns.contains_key(&(col.x, col.z)), "the land round the focus is loaded");
        // dig a hole there, at the ground
        let ground = (0..p.size().y).rev().find(|&y| crate::material::blocks_ray(sim.world.material(IVec3::new(out.x, y, out.z)))).expect("ground");
        let water0 = sim.water.total;
        sim.submit(Command::Edit { op_id: 1, shape: EditShape::Sphere { center: IVec3::new(out.x, ground, out.z), radius: 3.0 }, material: AIR });
        sim.step();
        assert_eq!(sim.world.material(IVec3::new(out.x, ground, out.z)), AIR, "dug out of the far land");
        // walk away: the dug column stays, the rest goes
        sim.submit(Command::Focus { at: out - IVec3::X * 600 * RES });
        for _ in 0..330 {
            sim.step();
        }
        let st = sim.stream.as_ref().unwrap();
        assert!(st.columns.contains_key(&(col.x, col.z)), "changed land is kept");
        let untouched = (col.x + RES, col.z + RES);
        assert!(!st.columns.contains_key(&untouched), "untouched land is let go");
        assert!(!sim.world.is_loaded(IVec3::new(untouched.0, 0, untouched.1) * CHUNK + IVec3::new(0, ground, 0)));
        assert_eq!(sim.world.material(IVec3::new(out.x, ground, out.z)), AIR);
        assert!(sim.water.balanced(), "water is booked in and out: {} vs {}", sim.water.total, water0);
    }

    /// A save holds the loaded land: loaded back, the run goes on exactly
    /// as if it had not stopped.
    #[test]
    fn a_save_keeps_the_land_past_the_box() {
        let p = landscape();
        let size = p.size();
        let out = IVec3::new(size.x + 60 * RES, 0, -50 * RES);
        let run = |sim: &mut Sim, ticks: u64| {
            for _ in 0..ticks {
                sim.step();
            }
        };
        let mut sim = Sim::new(crate::gen::generate_world(&p));
        sim.set_terrain(&p);
        sim.submit(Command::Focus { at: out });
        run(&mut sim, 300);
        let ground = (0..p.size().y).rev().find(|&y| crate::material::blocks_ray(sim.world.material(IVec3::new(out.x, y, out.z)))).expect("ground");
        sim.submit(Command::Edit { op_id: 1, shape: EditShape::Sphere { center: IVec3::new(out.x, ground, out.z), radius: 6.0 }, material: AIR });
        sim.submit(Command::Focus { at: out + IVec3::new(80 * RES, 0, 0) });
        run(&mut sim, 5);
        let bytes = crate::save::write_checkpoint(&sim, &p);
        let (mut back, _) = crate::save::read_checkpoint(&bytes).expect("loads");
        assert_eq!(back.digest(), sim.digest(), "the same world after loading");
        run(&mut sim, 120);
        run(&mut back, 120);
        assert_eq!(back.digest(), sim.digest(), "and the same run after it");
        assert_eq!(back.world.material(IVec3::new(out.x, ground, out.z)), AIR);
    }

    #[test]
    fn digging_below_the_box_and_building_over_it() {
        let p = landscape();
        let mut sim = Sim::new(crate::gen::generate_world(&p));
        sim.set_terrain(&p);
        let size = p.size();
        let (x, z) = (size.x / 2, size.z / 2);
        sim.submit(Command::Edit {
            op_id: 1,
            shape: EditShape::Box { min: IVec3::new(x, size.y + 40, z), max: IVec3::new(x + 2, size.y + 42, z + 2) },
            material: STONE,
        });
        sim.submit(Command::Edit { op_id: 2, shape: EditShape::Box { min: IVec3::new(x, -20, z), max: IVec3::new(x + 2, -18, z + 2) }, material: AIR });
        sim.step();
        assert_eq!(sim.world.material(IVec3::new(x, size.y + 40, z)), STONE, "built over the box");
        assert!(sim.world.is_loaded(IVec3::new(x, -20, z)));
        assert_eq!(sim.world.material(IVec3::new(x, -20, z)), AIR, "dug under it");
        assert_eq!(sim.world.material(IVec3::new(x, -30, z)), STONE, "rock under it");
    }

    /// Over the land there is sky, however high: a piece falls through it
    /// and a player walks through it, also where no column reaches.
    #[test]
    fn the_sky_over_the_land_is_open() {
        let p = landscape();
        let mut sim = Sim::new(crate::gen::generate_world(&p));
        sim.set_terrain(&p);
        let out = IVec3::new(p.size().x + 60 * RES, 0, -50 * RES);
        sim.submit(Command::Focus { at: out });
        for _ in 0..300 {
            sim.step();
        }
        let c = out.div_euclid(IVec3::splat(CHUNK));
        let top = sim.stream.as_ref().unwrap().band(c.x, c.z).unwrap().1 * CHUNK;
        let at = IVec3::new(out.x, top + 40, out.z);
        assert!(!sim.world.is_loaded(at));
        assert!(!crate::player::box_collides(&sim.world, at.as_vec3(), at.as_vec3() + crate::scene::dmf(6.0, 18.0, 6.0)), "nothing in the way up there");
        assert!(crate::player::box_collides(&sim.world, at.as_vec3() + Vec3::X * 1e5, at.as_vec3() + Vec3::X * 1e5 + 6.0), "land that is not there yet stops");
        // a beam across the border of two columns, half over each
        let x = (c.x + 1) * CHUNK - 10;
        let cells: Vec<_> = (0..20).flat_map(|i| (0..4).map(move |k| (IVec3::new(x + i, top + 20 + k / 2, out.z + k % 2), STONE))).collect();
        let id = sim.spawn_body(crate::body::VoxelBody::from_world_cells(0, &cells));
        for _ in 0..240 {
            sim.step();
        }
        let b = sim.bodies.iter().find(|b| b.id == id).expect("it is there");
        assert!(b.pos.y < top as f32 - 10.0, "it fell to the land: {} under {top}", b.pos.y);
        // and the sky is let go with the land
        assert!(sim.water.balanced());
    }
}
