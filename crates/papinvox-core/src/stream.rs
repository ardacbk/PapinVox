//! The land past the generated box, loaded into the simulation around the
//! player and let go again far from it: the world has no edge.
//!
//! The box ([`GenParams::chunks`]) is generated whole when the world is
//! made. Past it, the land of [`FarLand`] in fine cells is loaded, a tile of
//! columns at a time, within [`LOAD_HALF_M`] of the focus ([`Command::Focus`], which the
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
//! ([`Stream::prefetch`]). Those that the focus brings in are picked
//! `LEAD_TICKS` ahead and handed over ready (`Order`): a tick shares no
//! lock with the threads that generate, which may be kept from the cores
//! while they hold it, and what they are not done with has time to be made.
//! A column that only the tick itself finds out about (a command or a body
//! reaches it) is generated on the spot, into the same chunks.
//!
//! [`Command::Focus`]: crate::sim::Command::Focus

use crate::crew::{discard, map, share, work, Background, Task};
use crate::far::FarLand;
use crate::fasthash::{FastMap, FastSet};
use crate::gen::GenParams;
use crate::lod::FarTerrain;
use crate::material::{blocks_ray, ids::STONE};
use crate::sim::Sim;
use crate::world::{Brick, Chunk, BLOCK, CHUNK};
use glam::{IVec2, IVec3};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex, OnceLock};

/// The land is loaded this far from the focus each way (a square), metres
/// (the land drawn in fine cells reaches about as far) ...
pub const LOAD_HALF_M: f32 = 24.0;
/// ... and let go, when it is as generated, past this.
pub const KEEP_HALF_M: f32 = 32.0;
/// Air over the land loaded with it, metres.
const HEADROOM_M: f32 = 3.0;
/// Land is loaded this far round a body, metres.
const BODY_REACH_M: f32 = 2.0;
/// Tiles loaded for the focus in one tick at most: about 10 m of new land a
/// second, faster than anyone runs.
const LOADS_PER_TICK: usize = 3;
/// And that long before it comes in it is picked, for a tick waits for land
/// that is due.
const LEAD_TICKS: u64 = 20;
/// Land is let go a few tiles a tick (faster than it comes in).
const UNLOADS_PER_TICK: usize = 4;
/// Columns in a tile, over the blocks of the world's chunks: a tile that
/// comes in makes new blocks. A column among loaded ones would have those it
/// shares with them copied whenever another thread still reads the world.
const TILE: usize = (BLOCK * BLOCK) as usize;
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
    /// Tiles still to load for the focus, nearest last.
    pending: Vec<IVec2>,
    /// Tiles round a focus in the order of their distance, for both the
    /// deterministic loader and prefetch.
    offsets: Arc<[IVec2]>,
    /// Cleared after the last clean-up until the focus moves or new land
    /// outside the keep square arrives (a body or an edit).
    check_outside: bool,
    /// What the next ticks bring in for the focus, at most one a tick.
    orders: VecDeque<Order>,
    /// All the columns in them.
    coming: FastSet<(i32, i32)>,
    /// Loaded columns with a changed chunk: they stay (a chunk's revision
    /// never goes back to 0). Found again after a load.
    changed: std::collections::BTreeSet<(i32, i32)>,
    /// To the thread that generates ahead, once there is one.
    ahead: OnceLock<Sender<Note>>,
    /// The tile it was last sent to (see [`place`]).
    sent: AtomicU64,
    cache: Arc<ColumnCache>,
    /// Columns loaded, and how many of them a tick had to wait for (not
    /// ready from the threads ahead), for measurements.
    pub loaded_count: u64,
    pub made_here: u64,
}

/// Columns on their way.
struct Order {
    /// The tick that brings them in.
    due: u64,
    keys: Vec<(i32, i32)>,
    made: Task<Vec<Column>>,
}

/// The same, for a save.
pub(crate) type Ordered = (u64, Vec<(i32, i32)>);

/// What the thread that generates ahead is told.
enum Note {
    /// Around which tile land is wanted next.
    Want(IVec2),
    Loaded(Vec<(i32, i32)>),
    Gone(Vec<(i32, i32)>),
}

/// A tile in one word, for [`Stream::sent`]; never [`NOWHERE`].
fn place(tile: IVec2) -> u64 {
    u64::from(tile.x as u32) << 32 | u64::from(tile.y as u32)
}

/// The tile of a chunk column, and that of a cell.
fn tile_of(column: (i32, i32)) -> IVec2 {
    IVec2::from(column).div_euclid(IVec2::splat(BLOCK))
}

fn tile_at(cell: IVec3) -> IVec2 {
    IVec2::new(cell.x, cell.z).div_euclid(IVec2::splat(BLOCK * CHUNK))
}

/// The chunk columns of a tile that are not in the box.
fn columns_of(tile: IVec2, home: IVec3) -> impl Iterator<Item = (i32, i32)> {
    let all = (0..TILE as i32).map(move |i| (tile.x * BLOCK + i % BLOCK, tile.y * BLOCK + i / BLOCK));
    all.filter(move |&(x, z)| !((0..home.x).contains(&x) && (0..home.z).contains(&z)))
}

/// No land is out here.
const NOWHERE: u64 = u64::MAX;

fn half_chunks(metres: f32) -> i32 {
    (metres / crate::VOXEL_M / CHUNK as f32).ceil() as i32
}

/// Is a chunk column so far from the focus that its land may go?
fn beyond(focus: IVec3, (x, z): (i32, i32)) -> bool {
    let f = focus.div_euclid(IVec3::splat(CHUNK));
    (x - f.x).abs().max((z - f.z).abs()) > half_chunks(KEEP_HALF_M)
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

    /// The rock that goes on for ever under row 0, unless the ground is
    /// lower than that (the caves are not, see [`crate::caves`]).
    fn under(&self) -> Option<&Arc<Chunk>> {
        self.get(0).filter(|ch| ch.is_collapsed() && *ch.brick(0) == Brick::Uniform(STONE))
    }
}

type CachedRows = Arc<OnceLock<Arc<Rows>>>;

/// Fine columns of the far land as generated, shared by the land loaded
/// into the simulation ([`Stream`]) and the land drawn in fine cells round
/// the eye ([`CachedFar`]): flying over new land, each column is made once
/// instead of once for each. The columns used least lately are let go past
/// `CACHE_COLUMNS`.
#[derive(Default)]
pub struct ColumnCache {
    /// In many parts, each with a lock of its own that is held for a moment.
    shards: [Mutex<Shard>; SHARDS],
    stamp: AtomicU64,
}

const SHARDS: usize = 32;

/// Columns, and when they were last asked for.
type Shard = FastMap<(i32, i32), (CachedRows, u64)>;

impl ColumnCache {
    fn shard(&self, (x, z): (i32, i32)) -> std::sync::MutexGuard<'_, Shard> {
        self.shards[(x.wrapping_mul(5) ^ z.wrapping_mul(11)) as usize % SHARDS].lock().unwrap()
    }

    fn contains(&self, k: (i32, i32)) -> bool {
        self.shard(k).get(&k).is_some_and(|(rows, _)| rows.get().is_some())
    }

    /// Is it made, or being made?
    fn knows(&self, k: (i32, i32)) -> bool {
        self.shard(k).contains_key(&k)
    }

    /// Column (`cx`, `cz`), made here if no one made it yet.
    fn get_or_make(&self, far: &FarLand, cx: i32, cz: i32) -> Arc<Rows> {
        // The focus, prefetch and display workers often meet at the same
        // column. Reserve its slot before generating outside the lock.
        let mut map = self.shard((cx, cz));
        let e = map.entry((cx, cz)).or_default();
        e.1 = self.stamp.fetch_add(1, Relaxed);
        let rows = e.0.clone();
        let mut gone: Vec<CachedRows> = vec![];
        if map.len() > CACHE_COLUMNS / SHARDS {
            // let the quarter used least lately go
            let mut stamps: Vec<u64> = map.values().map(|e| e.1).collect();
            let (_, &mut limit, _) = stamps.select_nth_unstable(CACHE_COLUMNS / SHARDS / 4);
            let old: Vec<(i32, i32)> = map.iter().filter(|e| e.1 .1 <= limit).map(|e| *e.0).collect();
            gone.extend(old.iter().filter_map(|k| map.remove(k)).map(|e| e.0));
        }
        drop(map);
        if !gone.is_empty() {
            discard(gone);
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
        // (under row 0 there is dug out land only)
        let start = cy.start;
        let under = match rows.under() {
            _ if start >= 0 => vec![],
            Some(rock) => vec![Some(rock.clone()); (cy.end.min(0) - start).max(0) as usize],
            None => self.far.column(0, cx, cz, start..cy.end.min(0)),
        };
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
    /// What the land is made from.
    pub(crate) fn land(&self) -> &GenParams {
        self.far.params()
    }

    pub fn new(p: &GenParams) -> Option<Self> {
        let far = Arc::new(FarLand::new(p)?);
        let r = half_chunks(LOAD_HALF_M).div_euclid(BLOCK) + 1;
        let mut offsets: Vec<_> = (-r..=r).flat_map(|z| (-r..=r).map(move |x| IVec2::new(x, z))).collect();
        offsets.sort_unstable_by_key(|d| (d.length_squared(), d.y, d.x));
        Some(Self {
            far,
            home: p.chunks,
            focus: None,
            columns: BTreeMap::new(),
            pending: vec![],
            offsets: offsets.into(),
            check_outside: true,
            orders: VecDeque::new(),
            coming: FastSet::default(),
            changed: Default::default(),
            ahead: OnceLock::new(),
            sent: AtomicU64::new(NOWHERE),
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

    /// The rows `rows` of column (`cx`, `cz`) as generated: under the box is
    /// rock, over it and over the land sky.
    fn generated(&self, cx: i32, cz: i32, rows: std::ops::Range<i32>) -> Vec<Arc<Chunk>> {
        let sky = || Chunk::default().shared();
        if self.in_home(cx, cz) {
            return rows.map(|cy| if cy < 0 { Chunk::uniform(STONE).shared() } else { sky() }).collect();
        }
        let land = CachedFar { far: &self.far, cache: &self.cache }.column(0, cx, cz, rows);
        land.into_iter().map(|ch| ch.unwrap_or_else(sky)).collect()
    }

    /// Is the land there that tick `now` brings in?
    pub(crate) fn ready(&mut self, now: u64) -> bool {
        self.orders.front_mut().is_none_or(|o| o.due > now || o.made.done())
    }

    /// Pick at tick `now` what comes in [`LEAD_TICKS`] later for the focus,
    /// the nearest first, and have it made.
    fn order_next(&mut self, now: u64) {
        let mut keys = Vec::new();
        while keys.len() <= (LOADS_PER_TICK - 1) * TILE {
            let Some(tile) = self.pending.pop() else { break };
            keys.extend(columns_of(tile, self.home).filter(|key| !self.columns.contains_key(key) && !self.coming.contains(key)));
        }
        if !keys.is_empty() {
            self.order(now + LEAD_TICKS, keys);
        }
    }

    /// Have these columns made for tick `due`.
    fn order(&mut self, due: u64, keys: Vec<(i32, i32)>) {
        let (far, cache, make) = (self.far.clone(), self.cache.clone(), keys.clone());
        let made = Task::background(Background::Ahead, move || share(&make, |&(x, z)| make_column(&far, &cache, x, z)));
        self.coming.extend(&keys);
        self.orders.push_back(Order { due, keys, made });
    }

    /// The land on its way.
    pub(crate) fn ordered(&self) -> Vec<Ordered> {
        self.orders.iter().map(|o| (o.due, o.keys.clone())).collect()
    }

    /// Tell the thread that generates ahead, if there is one.
    fn tell(&self, note: Note) {
        if let Some(to) = self.ahead.get() {
            // (it goes on as long as it can be told anything)
            let _ = to.send(note);
        }
    }

    fn set_focus(&mut self, at: IVec3) {
        self.focus = Some(at);
        self.check_outside = true;
        let c = tile_at(at);
        self.pending = self.offsets.iter().rev().map(|&d| c + d).collect();
        self.prefetch(at);
    }

    /// Start generating the land around `at` (global cells) on other
    /// threads, ahead of [`Command::Focus`](crate::sim::Command::Focus)
    /// asking for it: the app calls this with where the player will soon be.
    /// It changes nothing in the simulation.
    pub fn prefetch(&self, at: IVec3) {
        let c = tile_at(at);
        if self.sent.swap(place(c), Relaxed) == place(c) {
            return;
        }
        self.ahead.get_or_init(|| {
            let (to, notes) = channel();
            let ahead = Ahead {
                far: self.far.clone(),
                cache: self.cache.clone(),
                home: self.home,
                offsets: self.offsets.clone(),
                loaded: self.columns.keys().copied().collect(),
            };
            std::thread::spawn(move || ahead.run(&notes));
            to
        });
        self.tell(Note::Want(c));
    }
}

/// The thread that generates the columns around the wanted place that are
/// neither loaded nor made, nearest first, a batch at a time on the cores
/// that background work may use (first of all background work).
struct Ahead {
    far: Arc<FarLand>,
    cache: Arc<ColumnCache>,
    home: IVec3,
    offsets: Arc<[IVec2]>,
    loaded: FastSet<(i32, i32)>,
}

impl Ahead {
    fn run(mut self, notes: &Receiver<Note>) {
        let mut centre = None;
        // Resume at the next offset rather than rescanning the whole window.
        let mut next = 0;
        loop {
            // wait where there is nothing to do
            let idle = centre.is_none() || next == self.offsets.len();
            let mut note = if idle { notes.recv().map_err(|_| TryRecvError::Disconnected) } else { notes.try_recv() };
            loop {
                match note {
                    Ok(Note::Want(c)) => (centre, next) = (Some(c), if centre == Some(c) { next } else { 0 }),
                    Ok(Note::Loaded(keys)) => self.loaded.extend(keys),
                    Ok(Note::Gone(keys)) => keys.iter().for_each(|k| _ = self.loaded.remove(k)),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return,
                }
                note = notes.try_recv();
            }
            let Some(c) = centre else { continue };
            let mut batch = vec![];
            while next < self.offsets.len() && batch.len() < 5 * TILE {
                let missing = columns_of(c + self.offsets[next], self.home).filter(|&k| !self.loaded.contains(&k) && !self.cache.knows(k));
                batch.extend(missing);
                next += 1;
            }
            if !batch.is_empty() {
                work(Background::Ahead, || map(&batch, |&(x, z)| _ = self.cache.get_or_make(&self.far, x, z)));
            }
        }
    }
}

impl Sim {
    /// Load the land past the generated box around `p`'s landscape as the
    /// player and the bodies move (see [`crate::stream`]); does nothing for
    /// a world without far land. Its river runs.
    pub fn set_terrain(&mut self, p: &GenParams) {
        self.water.set_river(crate::river::current(p));
        self.stream = Stream::new(p);
    }

    pub(crate) fn set_focus(&mut self, at: IVec3) {
        if let Some(st) = &mut self.stream {
            st.set_focus(at);
        }
    }

    /// Bring columns into the world, as generated, in this order; the ones
    /// not made ahead are made side by side.
    pub(crate) fn load_columns(&mut self, batch: Vec<(i32, i32)>) {
        let Some(st) = self.stream.as_mut().filter(|_| !batch.is_empty()) else { return };
        st.made_here += batch.iter().filter(|&&key| !st.cache.contains(key)).count() as u64;
        let columns = share(&batch, |&(x, z)| make_column(&st.far, &st.cache, x, z));
        self.install_columns(batch, columns);
    }

    fn install_columns(&mut self, keys: Vec<(i32, i32)>, columns: Vec<Column>) {
        let Some(st) = &mut self.stream else { return };
        let mut coords = vec![];
        for (&(cx, cz), col) in keys.iter().zip(columns) {
            st.columns.insert((cx, cz), (col.floor, col.floor + col.chunks.len() as i32));
            st.check_outside |= st.focus.is_some_and(|f| beyond(f, (cx, cz)));
            for (cy, ch) in (col.floor..).zip(col.chunks) {
                let c = IVec3::new(cx, cy, cz);
                self.water.on_chunk_loaded(c);
                self.world.chunks.insert_shared(c, ch);
                coords.push(c);
            }
        }
        st.loaded_count += keys.len() as u64;
        st.tell(Note::Loaded(keys));
        self.rigid.forget_chunks(&coords);
        self.strain.meet(&self.world, &coords);
        self.fire.meet(&self.world, &coords);
    }

    /// Put rows of columns into the world next to the loaded ones, as they
    /// were generated.
    fn load_rows(&mut self, wanted: &[((i32, i32), std::ops::Range<i32>)]) {
        let Some(st) = self.stream.as_mut().filter(|_| !wanted.is_empty()) else { return };
        // (the cache may have let go of a column that is still loaded)
        st.made_here += wanted.iter().filter(|w| !st.in_home(w.0 .0, w.0 .1) && !st.cache.contains(w.0)).count() as u64;
        let made = share(wanted, |((cx, cz), rows)| st.generated(*cx, *cz, rows.clone()));
        let mut coords = vec![];
        for (((cx, cz), rows), made) in wanted.iter().zip(made) {
            let (from, to) = st.band(*cx, *cz).unwrap_or((rows.start, rows.start));
            for (cy, ch) in rows.clone().zip(made) {
                let c = IVec3::new(*cx, cy, *cz);
                if self.world.chunk(c).is_none() {
                    self.water.on_chunk_loaded(c);
                    self.world.insert_generated(c, ch);
                    coords.push(c);
                }
            }
            st.columns.insert((*cx, *cz), (from.min(rows.start), to.max(rows.end)));
        }
        self.rigid.forget_chunks(&coords);
        self.strain.meet(&self.world, &coords);
        self.fire.meet(&self.world, &coords);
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
        let columns: Vec<(i32, i32)> = (c0.z..=c1.z).flat_map(|z| (c0.x..=c1.x).map(move |x| (x, z))).collect();
        self.load_columns(columns.iter().copied().filter(|k| !st.in_home(k.0, k.1) && !st.columns.contains_key(k)).collect());
        let Some(st) = &self.stream else { return };
        let mut short = vec![];
        for (x, z) in columns {
            let (from, to) = st.band(x, z).expect("it is loaded now");
            short.extend([(c0.y..from), (to..c1.y + 1)].into_iter().filter(|rows| !rows.is_empty()).map(|rows| ((x, z), rows)));
        }
        self.load_rows(&short);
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
                        short.push(((x, z), to..c1.y + 1));
                    }
                }
            }
        }
        self.load_rows(&short);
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
        let (st, now) = (self.stream.as_mut().unwrap(), self.tick);
        if st.orders.front().is_some_and(|o| o.due <= now) {
            let mut order = st.orders.pop_front().unwrap();
            if !order.made.done() {
                st.made_here += order.keys.len() as u64;
            }
            order.keys.iter().for_each(|key| _ = st.coming.remove(key));
            // (a command or a body may have brought some in since)
            let made = order.keys.into_iter().zip(order.made.wait());
            let (keys, columns) = made.filter(|(k, _)| !st.columns.contains_key(k)).unzip();
            self.install_columns(keys, columns);
        }
        self.unload_far(&bodies);
        self.stream.as_mut().unwrap().order_next(now);
    }

    /// Let go of the columns far from the focus that are as generated.
    fn unload_far(&mut self, bodies: &[(i32, i32)]) {
        let st = self.stream.as_ref().unwrap();
        let Some(f) = st.focus else { return };
        if !st.check_outside || st.columns.len() <= st.changed.len() {
            return;
        }
        let goes =
            |&(&k, _): &(&(i32, i32), &(i32, i32))| beyond(f, k) && !st.in_home(k.0, k.1) && bodies.binary_search(&k).is_err() && !st.changed.contains(&k);
        let mut far: Vec<((i32, i32), (i32, i32))> = st.columns.iter().filter(goes).map(|(&k, &v)| (k, v)).collect();
        if far.is_empty() {
            self.stream.as_mut().unwrap().check_outside = bodies.iter().any(|&k| beyond(f, k));
            return;
        }
        far.sort_by_key(|(k, _)| tile_of(*k).to_array());
        let mut gone = vec![];
        for tile in far.chunk_by(|a, b| tile_of(a.0) == tile_of(b.0)) {
            if gone.len() > (UNLOADS_PER_TICK - 1) * TILE {
                break;
            }
            for &((x, z), (from, to)) in tile {
                let mut rows = (from..to).map(|y| IVec3::new(x, y, z));
                if rows.clone().any(|c| self.world.chunk(c).is_some_and(|ch| ch.revision > 0)) {
                    self.stream.as_mut().unwrap().changed.insert((x, z));
                } else if rows.all(|c| self.water.chunk_untouched(c)) {
                    gone.push((x, z, from, to));
                }
            }
        }
        let (mut columns, mut coords, mut freed) = (vec![], vec![], vec![]);
        for (x, z, from, to) in gone {
            for y in from..to {
                let c = IVec3::new(x, y, z);
                if let Some(ch) = self.world.chunks.remove_shared(&c) {
                    self.water.on_chunk_unloaded(c);
                    coords.push(c);
                    freed.push(ch);
                }
            }
            self.stream.as_mut().unwrap().columns.remove(&(x, z));
            columns.push((x, z));
        }
        self.stream.as_ref().unwrap().tell(Note::Gone(columns));
        self.rigid.forget_chunks(&coords);
        self.strain.meet(&self.world, &coords);
        discard(freed);
    }

    /// Take back the loaded land of a save: `focus`, the loaded columns
    /// (their chunks must already be in the world) and those on their way.
    pub(crate) fn restore_stream(&mut self, focus: Option<IVec3>, columns: Columns, ordered: Vec<Ordered>) {
        let Some(st) = &mut self.stream else { return };
        st.columns = columns;
        st.focus = None;
        st.pending.clear();
        st.orders.clear();
        st.coming.clear();
        if let Some(f) = focus {
            st.set_focus(f);
        }
        for (due, keys) in ordered {
            st.order(due, keys);
        }
    }
}

/// The generated rows of the columns `columns` (chunk column → rows) that
/// `have` does not hold, made on all cores: what a save leaves out.
pub(crate) fn regenerate(p: &GenParams, columns: &Columns, have: impl Fn(IVec3) -> bool + Sync) -> Vec<(IVec3, Arc<Chunk>)> {
    let Some(st) = Stream::new(p) else { return vec![] };
    let cols: Vec<((i32, i32), (i32, i32))> = columns.iter().map(|(&k, &v)| (k, v)).collect();
    let parts = map(&cols, |&((x, z), (from, to))| {
        let missing: Vec<i32> = (from..to).filter(|&y| !have(IVec3::new(x, y, z))).collect();
        if missing.is_empty() {
            return vec![];
        }
        let (lo, hi) = (missing[0], missing[missing.len() - 1] + 1);
        let made = st.generated(x, z, lo..hi);
        missing.into_iter().map(|y| (IVec3::new(x, y, z), made[(y - lo) as usize].clone())).collect()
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

    /// Whole tiles come in, the nearest first, until all of the square round
    /// the focus is there.
    #[test]
    fn the_nearest_tiles_come_in_first() {
        let p = landscape();
        let mut sim = Sim::new(crate::world::World::new());
        sim.set_terrain(&p);
        let at = IVec3::new(-2, 0, 7) * CHUNK + 5;
        sim.submit(Command::Focus { at });
        let mut before = 0;
        let mut distance = 0;
        while !(before > 0 && sim.stream.as_ref().unwrap().orders.is_empty()) {
            sim.step();
            let st = sim.stream.as_ref().unwrap();
            assert!(st.columns.len() - before <= LOADS_PER_TICK * TILE);
            before = st.columns.len();
            let tiles: FastSet<IVec2> = st.columns.keys().map(|&k| tile_of(k)).collect();
            assert_eq!(tiles.iter().flat_map(|&t| columns_of(t, p.chunks)).count(), before, "whole tiles");
            let furthest = tiles.iter().map(|&t| (t - tile_at(at)).length_squared()).max().unwrap_or(0);
            assert!(furthest >= distance);
            distance = furthest;
        }
        let st = sim.stream.as_ref().unwrap();
        let (c, r) = (at.div_euclid(IVec3::splat(CHUNK)), half_chunks(LOAD_HALF_M));
        assert!((-r..=r).all(|z| (-r..=r).all(|x| st.band(c.x + x, c.z + z).is_some())));
    }

    /// Land comes in a set time after it was picked, however long it took to
    /// make: a tick waits only for what it brings in itself.
    #[test]
    fn a_tick_waits_only_for_the_land_it_brings_in() {
        let mut sim = Sim::new(crate::world::World::new());
        sim.set_terrain(&landscape());
        sim.submit(Command::Focus { at: IVec3::ZERO });
        sim.step();
        let first = sim.stream.as_ref().unwrap().orders.front().expect("land is on its way").due;
        assert_eq!(first, sim.tick - 1 + LEAD_TICKS);
        while sim.tick < first {
            let tick = sim.tick;
            let st = sim.stream.as_mut().unwrap();
            assert!(st.ready(tick) && st.columns.is_empty(), "tick {tick}");
            sim.step();
        }
        sim.step();
        assert!(!sim.stream.as_ref().unwrap().columns.is_empty());
    }

    #[test]
    fn editing_a_shared_column_preserves_its_generated_copy() {
        let mut sim = Sim::new(crate::world::World::new());
        sim.set_terrain(&landscape());
        sim.load_columns(vec![(-1, 3)]);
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
        // under row 0 too, where the kept columns know the rock
        let cache = ColumnCache::default();
        let kept = CachedFar { far: &far, cache: &cache };
        for (cx, cz) in [(cx, cz), (-9, 40), (-30, -30)] {
            let (a, b) = (far.column(0, cx, cz, -4..6), kept.column(0, cx, cz, -4..6));
            for (y, (a, b)) in a.iter().zip(&b).enumerate() {
                let brick = |c: &Option<Arc<Chunk>>, s| c.as_ref().map(|c| c.brick(s).clone());
                assert!((0..64).all(|s| brick(a, s) == brick(b, s)), "column {cx} {cz}, row {}", y as i32 - 4);
            }
        }
    }

    #[test]
    fn the_land_follows_the_focus_and_is_let_go_unless_changed() {
        let p = landscape();
        let mut sim = Sim::new(crate::gen::test_world(&p));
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
        let water0 = sim.water.total();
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
        assert!(sim.water.balanced(), "water is booked in and out: {} vs {}", sim.water.total(), water0);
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
        let mut sim = Sim::new(crate::gen::test_world(&p));
        sim.set_terrain(&p);
        sim.submit(Command::Focus { at: out });
        run(&mut sim, 300);
        let ground = (0..p.size().y).rev().find(|&y| crate::material::blocks_ray(sim.world.material(IVec3::new(out.x, y, out.z)))).expect("ground");
        sim.submit(Command::Edit { op_id: 1, shape: EditShape::Sphere { center: IVec3::new(out.x, ground, out.z), radius: 6.0 }, material: AIR });
        sim.submit(Command::Focus { at: out + IVec3::new(80 * RES, 0, 0) });
        run(&mut sim, 5);
        let ordered = |sim: &Sim| sim.stream.as_ref().unwrap().ordered();
        assert!(ordered(&sim).len() > 3, "there is land on its way");
        let bytes = crate::save::write_checkpoint(&sim, &p);
        let (mut back, _) = crate::save::read_checkpoint(&bytes).expect("loads");
        assert_eq!(ordered(&back), ordered(&sim));
        assert_eq!(back.digest(), sim.digest(), "the same world after loading");
        run(&mut sim, 120);
        run(&mut back, 120);
        assert_eq!(back.digest(), sim.digest(), "and the same run after it");
        assert_eq!(back.world.material(IVec3::new(out.x, ground, out.z)), AIR);
    }

    #[test]
    fn digging_below_the_box_and_building_over_it() {
        let p = landscape();
        let mut sim = Sim::new(crate::gen::test_world(&p));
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

    /// The rock under loaded land is known since the land was made: a shaft
    /// sunk deep into it has none made while a tick waits.
    #[test]
    fn a_shaft_makes_no_land_anew() {
        let p = landscape();
        let mut sim = Sim::new(crate::gen::test_world(&p));
        sim.set_terrain(&p);
        let out = IVec3::new(p.size().x + 60 * RES, 0, -50 * RES);
        sim.submit(Command::Focus { at: out });
        sim.step();
        while !sim.stream.as_ref().unwrap().orders.is_empty() {
            sim.step();
        }
        let st = sim.stream.as_ref().unwrap();
        let c = out.div_euclid(IVec3::splat(CHUNK));
        let (from, to) = st.band(c.x, c.z).unwrap();
        assert!(from > 4, "there is rock under row {from}");
        let made = st.made_here;
        for y in (from - 4..to).rev() {
            let min = IVec3::new(out.x, y * CHUNK, out.z);
            sim.submit(Command::Edit { op_id: 1000 + y as u64, shape: EditShape::Box { min, max: min + IVec3::new(8, CHUNK, 8) }, material: AIR });
            sim.step();
            assert_eq!(sim.world.material(min), AIR);
        }
        let st = sim.stream.as_ref().unwrap();
        assert!(st.band(c.x, c.z).unwrap().0 < from - 4 && st.made_here == made, "{} columns made", st.made_here - made);
    }

    /// Over the land there is sky, however high: a piece falls through it
    /// and a player walks through it, also where no column reaches.
    #[test]
    fn the_sky_over_the_land_is_open() {
        let p = landscape();
        let mut sim = Sim::new(crate::gen::test_world(&p));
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
