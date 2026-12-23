//! The land round the generated box, as it is drawn: coarse levels of the
//! world and the far land for distant pixels ([`Coarse`]), and the far land
//! round the eye in fine cells ([`Near`]). Both are built on workers while
//! the frame goes on with what it has. A copy of the world for a worker
//! costs nothing to speak of ([`World::snapshot`] shares the chunks), so
//! each piece of work gets the world as it was when it began, and the edits
//! made meanwhile are brought in when it is done.
use super::*;
use crate::land_cache::LandCache;
use papinvox_core::cache::{self, Store};
use papinvox_core::far::FarLand;
use papinvox_core::gen::{as_background, Background};
use papinvox_core::lod::{FarTerrain, LevelSpec};
use papinvox_core::world::Brick;
use std::thread::JoinHandle;
use std::time::Instant;

/// The coarse levels are built again round the eye once it is this far
/// from their centre, metres (their finest reaches about 30 m at 1080p and
/// 70 m from its centre).
const COARSE_STEP_M: f32 = 32.0;
/// How far the far land reaches across, metres (its last level ends there).
const FAR_REACH_M: f32 = 6000.0;

/// The far land is drawn in fine cells this far round the eye, metres (the
/// fine cells hand over to coarser ones about 15 m out at 1080p) ...
const NEAR_HALF_M: f32 = 28.0;
/// ... and built again once the eye is this far from its centre ...
const NEAR_STEP_M: f32 = 8.0;
/// ... centred where the eye will be this many seconds later (building
/// and sending one takes about half a second).
const NEAR_LEAD_S: f32 = 1.0;
/// Sending a built window to the GPU takes about this long, seconds.
const NEAR_SEND_S: f32 = 0.2;
/// Bricks of air kept over what is built in the near window.
const HEADROOM: i32 = (30 * papinvox_core::RES + BRICK - 1) / BRICK;

/// The land past the box is loaded round where the player was last this
/// far away, metres (see [`papinvox_core::stream`]).
const FOCUS_STEP_M: f32 = 2.0;
/// Ticks a focus waits at most for its land to be made (half a second).
const FOCUS_WAIT_TICKS: u32 = 30;

/// Edits of so many bricks (a felled tree, a blast) reach the coarse levels
/// on a worker.
const LARGE_EDIT: usize = 1024;

/// How far the first view is (see [`Engine::load_view`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadState {
    /// The coarse levels (the distant land) are built.
    pub far: bool,
    /// The land round the eye in fine cells is built (or not wanted here).
    pub near: bool,
}

impl LoadState {
    /// Everything is built.
    pub fn built(self) -> bool {
        self.far && self.near
    }
}

#[derive(Default)]
pub(super) struct Distance {
    coarse: Coarse,
    near: Near,
    /// The chunks of the world past the box (and over and under it) that
    /// differ from the far land as generated: drawn instead of it.
    edits: World,
    motion: Motion,
    /// Ticks the next [`Command::Focus`] has waited for its land.
    focus_wait: u32,
    /// The first view is being made behind the loading screen: the far
    /// land is built on every core (see [`Engine::load_view`]).
    loading: bool,
    /// What the loading screen last saw built, and since when it is shown.
    load_seen: (LoadState, Option<Instant>),
    /// The world was made from the parameters [`Engine::origin`] and is kept
    /// on disk: the first view's coarse levels are kept with it. None for a
    /// world not made so, and after a load.
    pub(super) kept: Option<LandCache>,
}

/// The eye's horizontal speed (cells/s, smoothed), to build ahead of it.
#[derive(Default)]
struct Motion {
    velocity: Vec2,
    seen: Option<(Vec3, Instant)>,
}

impl Motion {
    fn see(&mut self, eye: Vec3) {
        let now = Instant::now();
        let Some((last, at)) = self.seen else {
            self.seen = Some((eye, now));
            return;
        };
        let dt = (now - at).as_secs_f32();
        if dt < 1e-3 {
            return;
        }
        self.seen = Some((eye, now));
        let v = Vec2::new(eye.x - last.x, eye.z - last.z) / dt;
        // a jump (a teleport, a reset) is no speed
        let v = if v.length() > 400.0 * Engine::cells_per_metre() { Vec2::ZERO } else { v };
        self.velocity = self.velocity.lerp(v, (dt * 4.0).min(1.0));
    }
}

/// The coarse levels.
#[derive(Default)]
struct Coarse {
    /// None before the first are built, and while a worker brings edits into
    /// them. While new ones are built these only hold what the renderer
    /// draws: their cells are lent to the build, which takes most of its
    /// columns from them.
    levels: Option<Lod>,
    centre: IVec2,
    work: Option<Work>,
    /// They show land that is no longer there: built from scratch next.
    stale: bool,
    /// For the renderer: built anew (they go up whole), and the changes
    /// since, by level.
    fresh: bool,
    uploads: Vec<(usize, Upload)>,
    /// Where to keep the levels of the first view, if they were not read
    /// from there.
    unkept: Option<(Store, u64)>,
}

/// A worker's job on the coarse levels, and the bricks changed since it began.
struct Work {
    job: JoinHandle<Done>,
    missed: Vec<IVec3>,
}

enum Done {
    Built { levels: Lod, unkept: Option<(Store, u64)> },
    Updated(Lod, Vec<(usize, Upload)>),
}

impl Work {
    fn begin(job: impl FnOnce() -> Done + Send + 'static) -> Option<Self> {
        Some(Self { job: std::thread::spawn(job), missed: vec![] })
    }
}

impl Coarse {
    /// Take the worker's result if there is one (`wait` for it if need be).
    fn collect(&mut self, world: &World, wait: bool) {
        let Some(work) = self.work.take_if(|w| wait || w.job.is_finished()) else { return };
        match work.job.join() {
            Ok(Done::Built { levels, unkept }) => {
                // thousands of chunks: not freed on the frame thread
                let old = self.levels.replace(levels);
                std::thread::spawn(move || drop(old));
                self.uploads.clear();
                self.fresh = true;
                self.unkept = unkept;
            }
            Ok(Done::Updated(levels, uploads)) => {
                self.levels = Some(levels);
                self.uploads.extend(uploads);
            }
            // the cells it had are gone
            Err(_) => self.stale = true,
        }
        self.follow(world, &work.missed);
    }

    /// Bring the levels after the changed bricks `dirty` of `world`.
    fn follow(&mut self, world: &World, dirty: &[IVec3]) {
        if dirty.is_empty() {
            return;
        }
        if let Some(work) = &mut self.work {
            work.missed.extend_from_slice(dirty);
        } else if dirty.len() >= LARGE_EDIT {
            let Some(mut levels) = self.levels.take() else { return };
            let (world, dirty) = (world.snapshot(), dirty.to_vec());
            self.work = Work::begin(move || {
                let uploads = levels.update(&world, &dirty);
                Done::Updated(levels, uploads)
            });
        } else if let Some(levels) = &mut self.levels {
            self.uploads.extend(levels.update(world, dirty));
        }
    }
}

/// The far land in fine cells round the eye.
#[derive(Default)]
struct Near {
    window: Option<Level>,
    /// The centre it was last asked for; None: a new one is due.
    centre: Option<IVec2>,
    build: Option<Build>,
    /// It shows land that is no longer there: built from scratch next.
    stale: bool,
    /// For the renderer: built anew, and the changes since.
    fresh: bool,
    uploads: Vec<Upload>,
    /// How long building one took lately (seconds, smoothed).
    build_s: f32,
}

/// A near window being built, and the chunks changed since it began.
struct Build {
    job: JoinHandle<Option<Level>>,
    started: Instant,
    missed: Vec<IVec3>,
}

impl Near {
    /// Take the window built, if there is one (`wait` for it if need be).
    fn collect(&mut self, world: &World, edits: &World, home: IVec3, wait: bool) {
        let Some(build) = self.build.take_if(|b| wait || b.job.is_finished()) else { return };
        let took = build.started.elapsed().as_secs_f32();
        self.build_s = if self.build_s == 0.0 { took } else { self.build_s + (took - self.build_s) * 0.5 };
        let Ok(mut window) = build.job.join() else { return };
        if let Some(w) = &mut window {
            let mut bricks = vec![];
            for &c in &build.missed {
                if let Some(ch) = edits.shared_chunk(c) {
                    w.world.insert_shared_chunk(c, ch.clone());
                    bricks.extend(bricks_of(c));
                }
            }
            bricks.extend(rock_round(w, &build.missed, world, home));
            let (lo, hi) = brick_bounds(w);
            bricks.retain(|b| b.cmpge(lo).all() && b.cmplt(hi).all());
            w.grid.update(&w.world, &bricks);
        }
        let old = std::mem::replace(&mut self.window, window);
        std::thread::spawn(move || drop(old)); // thousands of chunks
        self.fresh = true;
        self.uploads.clear();
    }

    /// The bricks `dirty` past the box changed, in the chunks `chunks`.
    fn follow(&mut self, world: &World, dirty: &[IVec3], chunks: &[IVec3], home: IVec3) {
        if let Some(build) = &mut self.build {
            build.missed.extend_from_slice(chunks);
        }
        let Some(window) = &mut self.window else {
            // (something to draw, where there was nothing of the land before)
            if self.build.is_none() {
                self.centre = None;
            }
            return;
        };
        let (lo, hi) = brick_bounds(window);
        let mut patch = vec![];
        for &b in dirty {
            // a tower outgrows the window without moving its centre
            if (lo.x..hi.x).contains(&b.x) && (lo.z..hi.z).contains(&b.z) && !(lo.y..hi.y - HEADROOM).contains(&b.y) {
                self.centre = None;
            }
            if b.cmpge(lo).all() && b.cmplt(hi).all() && window.world.put_brick(b, world.brick(b).cloned().unwrap_or(Brick::Empty)) {
                patch.push(b);
            }
        }
        patch.extend(rock_round(window, chunks, world, home));
        if !patch.is_empty() {
            self.uploads.push(window.grid.update(&window.world, &patch));
        }
    }
}

/// The first brick of a level's window and the one past its last.
fn brick_bounds(l: &Level) -> (IVec3, IVec3) {
    (l.spec.origin / BRICK, (l.spec.origin + l.spec.dims) / BRICK)
}

pub(super) fn bricks_of(chunk: IVec3) -> impl Iterator<Item = IVec3> {
    (0..64).map(move |i| chunk * BRICKS_PER_AXIS + IVec3::new(i % 4, (i / 4) % 4, i / 16))
}

fn within(p: IVec3, size: IVec3) -> bool {
    p.cmpge(IVec3::ZERO).all() && p.cmplt(size).all()
}

/// The near window leaves out the rock under the ground (rays stop on the
/// ground above it). Dug into, the rock round the hole must be there, or
/// the sky shows through the walls of a cave: the chunks round `dug` that
/// the window lacks are taken from `world` (outside the home box of
/// `home` chunks). Returns the bricks to upload.
fn rock_round(near: &mut Level, dug: &[IVec3], world: &World, home: IVec3) -> Vec<IVec3> {
    let (lo, hi) = brick_bounds(near);
    let mut bricks = vec![];
    for &c in dug {
        for n in (-1..=1).flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| c + IVec3::new(x, y, z)))) {
            let inside = (n * BRICKS_PER_AXIS).cmpge(lo).all() && ((n + IVec3::ONE) * BRICKS_PER_AXIS).cmple(hi).all();
            if within(n, home) || !inside || near.world.chunk(n).is_some() {
                continue;
            }
            let Some(ch) = world.shared_chunk(n) else { continue };
            near.world.insert_shared_chunk(n, ch.clone());
            bricks.extend(bricks_of(n));
        }
    }
    bricks
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

/// What the coarse levels are built from.
struct CoarsePlan {
    world: World,
    /// The world's size, in cells from the origin.
    size: IVec3,
    /// The landscape round it, and its changed chunks past the box.
    origin: GenParams,
    edits: World,
    centre: IVec2,
}

impl CoarsePlan {
    /// Build the levels. `old`: the cells of the levels on screen, to take
    /// the columns they share from.
    fn build(&self, background: bool, old: Vec<(LevelSpec, World)>) -> Lod {
        let far = FarLand::new(&self.origin);
        let edited = far.as_ref().map(|f| papinvox_core::lod::Edited::new(f, &self.edits));
        let far = edited.as_ref().map(|f| f as &dyn FarTerrain);
        let specs = papinvox_core::lod::plan_at(self.size, far.map(|f| (f, Self::reach())), self.centre);
        if background {
            // the cores left by the land drawn and loaded round the eye
            return as_background(Background::Coarse, || Lod::build_lending(&self.world, self.size, &specs, far, (cores() - 1).max(1), old));
        }
        // drawn one by one as they are met, the far tree models would hold
        // the first levels up for many seconds
        if far.is_some() {
            papinvox_core::flora::prepare_scene_trees(self.origin.scene);
        }
        Lod::build_lending(&self.world, self.size, &specs, far, cores(), old)
    }

    fn reach() -> i32 {
        (FAR_REACH_M * Engine::cells_per_metre()) as i32
    }

    /// Where the levels of the first view are kept: with the world as it
    /// was made, not with a changed one.
    fn place(&self, kept: Option<&LandCache>) -> Option<(Store, u64)> {
        let kept = kept.filter(|c| c.revision == self.world.revision && self.edits.chunk_coords().next().is_none())?;
        let parts = [self.centre.x, self.centre.y, self.size.x, self.size.y, self.size.z, Self::reach()].map(i32::to_le_bytes);
        Some((kept.store.clone(), cache::key(&[b"lod", &kept.world_key.to_le_bytes(), &parts.concat()])))
    }

    /// Read the levels from `place`, or build them.
    fn read_or_build(self, place: Option<(Store, u64)>, background: bool, old: Vec<(LevelSpec, World)>) -> Done {
        let read = place.as_ref().and_then(|(store, key)| cache::lod_from_bytes(&store.read("lod", *key)?, *key));
        match read {
            Some(levels) => {
                // the land past the box drawn in fine cells meets them
                let scene = self.origin.scene;
                std::thread::spawn(move || papinvox_core::flora::prepare_scene_trees(scene));
                Done::Built { levels, unkept: None }
            }
            None => Done::Built { levels: self.build(background, old), unkept: place },
        }
    }
}

impl Distance {
    pub(super) fn around(centre: IVec2) -> Self {
        Self { coarse: Coarse { centre, ..Default::default() }, ..Default::default() }
    }

    /// The bricks `dirty` changed.
    pub(super) fn follow(&mut self, world: &World, dirty: &[IVec3], home: IVec3) {
        self.coarse.collect(world, false);
        self.coarse.follow(world, dirty);
        let out: Vec<IVec3> = dirty.iter().copied().filter(|b| !within(*b, home * BRICKS_PER_AXIS)).collect();
        if out.is_empty() {
            return;
        }
        let mut chunks: Vec<IVec3> = out.iter().map(|b| b.div_euclid(IVec3::splat(BRICKS_PER_AXIS))).collect();
        chunks.sort_unstable_by_key(|c| (c.x, c.y, c.z));
        chunks.dedup();
        for &c in &chunks {
            match world.shared_chunk(c) {
                Some(ch) => self.edits.insert_shared_chunk(c, ch.clone()),
                None => drop(self.edits.unload_chunk(c)),
            }
        }
        self.edits.revision += 1;
        self.near.follow(world, &out, &chunks, home);
    }

    /// Another state of the same world was loaded, with other changes to
    /// the land past the box: what the player had changed there is drawn
    /// again as generated.
    pub(super) fn reload_edits(&mut self, world: &World, home: IVec3) {
        if self.edits.chunk_coords().next().is_some() {
            self.near.centre = None;
            self.near.stale = true;
            self.coarse.stale = true;
        }
        self.take_edits(world, home);
    }

    fn take_edits(&mut self, world: &World, home: IVec3) {
        self.edits = World::new();
        for &c in world.chunk_coords().filter(|c| !within(**c, home)) {
            let ch = world.shared_chunk(c).unwrap();
            if ch.revision > 0 {
                self.edits.insert_shared_chunk(c, ch.clone());
            }
        }
        self.edits.revision += 1;
    }

    /// Another world took this one's place. Work under way is left to finish
    /// and dropped. Returns whether there were coarse levels.
    pub(super) fn restart(&mut self, world: &World, home: IVec3) -> bool {
        let wanted = self.coarse.levels.is_some() || self.coarse.work.is_some();
        *self = Self { loading: self.loading, ..Self::around(self.coarse.centre) };
        self.coarse.fresh = true;
        self.near.fresh = true;
        self.take_edits(world, home);
        wanted
    }
}

impl Engine {
    /// The world's size in chunks.
    fn home(&self) -> IVec3 {
        self.size / CHUNK
    }

    /// Build the first view, the distant land and the land round the eye,
    /// on every core: call it each frame of a loading screen until it says
    /// both are built, then [`Engine::end_loading`]. (In play they are
    /// built in the background on a share of the cores, which takes many
    /// times as long.)
    pub fn load_view(&mut self) -> LoadState {
        self.distance.loading = true;
        self.build_coarse(false);
        self.build_near();
        let d = &mut self.distance;
        let state = LoadState { far: d.coarse.levels.is_some() && d.coarse.work.is_none(), near: d.near.build.is_none() };
        let since = *d.load_seen.1.get_or_insert_with(Instant::now);
        let seen = std::mem::replace(&mut d.load_seen.0, state);
        if state.far && !seen.far {
            println!("distant land built {:.1} s into the first view", since.elapsed().as_secs_f32());
        }
        if state.near && !seen.near {
            println!("land round the eye built {:.1} s into the first view", since.elapsed().as_secs_f32());
        }
        state
    }

    /// The first view is on screen: from now on the far land is built in
    /// the background.
    pub fn end_loading(&mut self) {
        let d = &mut self.distance;
        d.loading = false;
        // what was made, not read, is kept for the next start (written
        // now, not while the first view was built on every core)
        let world = d.kept.as_mut().and_then(|c| c.unwritten.take().map(|w| (c.store.clone(), c.world_key, w)));
        let levels = d.coarse.unkept.take().and_then(|(store, key)| Some((store, key, d.coarse.levels.as_ref()?.cells())));
        if world.is_none() && levels.is_none() {
            return;
        }
        std::thread::spawn(move || {
            let t = Instant::now();
            if let Some((store, key, w)) = world {
                if let Err(e) = store.write("world", key, &cache::world_bytes(&w, key)) {
                    eprintln!("land cache: the world was not kept ({e})");
                }
            }
            if let Some((store, key, levels)) = levels {
                if let Err(e) = store.write("lod", key, &cache::lod_bytes(&levels, key)) {
                    eprintln!("land cache: the distant land was not kept ({e})");
                }
            }
            println!("land kept for the next start in {:.1} s", t.elapsed().as_secs_f32());
        });
    }

    /// Build the distant levels on a worker when first requested and when
    /// travel moves them away from their last centre, and keep the far land
    /// in fine cells round the eye. Call it each frame.
    pub fn want_lod(&mut self) {
        self.build_coarse(true);
        self.build_near();
    }

    /// Wait until the coarse levels and the land round the eye are built
    /// (still pictures, benchmarks).
    pub fn wait_lod(&mut self) {
        self.build_coarse(false);
        while self.distance.coarse.work.is_some() {
            self.distance.coarse.collect(&self.sim.world, true);
            self.build_coarse(false);
        }
        // here the eye stands still: the window is centred on it
        self.distance.motion = Motion::default();
        self.collect_near(true);
        self.build_near();
        self.collect_near(true);
    }

    /// The coarse levels, once built.
    pub fn lod(&self) -> Option<&Lod> {
        self.distance.coarse.levels.as_ref()
    }

    /// Changes of the coarse levels since the last call: whether they were
    /// built anew (send them whole with `Renderer::set_lod`), and the
    /// uploads of each level otherwise.
    pub fn take_lod_changes(&mut self) -> (bool, Vec<(usize, Upload)>) {
        let coarse = &mut self.distance.coarse;
        if coarse.levels.is_none() && coarse.work.is_some() {
            return (false, vec![]); // sent with the levels a worker has now
        }
        (std::mem::take(&mut coarse.fresh), std::mem::take(&mut coarse.uploads))
    }

    /// The far land in fine cells around the eye, once built (see
    /// `Renderer::stage_near`).
    pub fn near(&self) -> Option<&Level> {
        self.distance.near.window.as_ref()
    }

    /// Whether [`Engine::near`] changed since the last call.
    pub fn take_near_change(&mut self) -> bool {
        std::mem::take(&mut self.distance.near.fresh)
    }

    /// The player's changes to [`Engine::near`] since the last call (send
    /// them with `Renderer::apply_near_upload`).
    pub fn take_near_uploads(&mut self) -> Vec<Upload> {
        std::mem::take(&mut self.distance.near.uploads)
    }

    /// High above the land its coarse levels are as sharp as fine cells,
    /// and there is nothing to touch.
    fn far_above(&self, far: &FarLand, pos: Vec3) -> bool {
        pos.y - far.ground_y(pos.x, pos.z) > 2.0 * NEAR_HALF_M * Self::cells_per_metre()
    }

    fn collect_near(&mut self, wait: bool) {
        let home = self.home();
        let d = &mut self.distance;
        d.near.collect(&self.sim.world, &d.edits, home, wait);
    }

    fn build_near(&mut self) {
        let eye = self.camera.pos;
        self.distance.motion.see(eye);
        self.collect_near(false);
        if self.distance.near.build.is_some() {
            return;
        }
        let Some(far) = FarLand::new(&self.origin) else { return };
        let m = Self::cells_per_metre();
        // centred where the eye will be once it is built and sent; at speed
        // that is further than at a walk, but never so far that the eye is
        // not in it when it starts
        let ahead_s = NEAR_LEAD_S.max(self.distance.near.build_s + NEAR_SEND_S);
        let lead = (self.distance.motion.velocity * ahead_s).clamp_length_max((NEAR_HALF_M - NEAR_STEP_M) * m);
        let centre = (Vec2::new(eye.x, eye.z) + lead).floor().as_ivec2();
        let step = (NEAR_STEP_M * m) as i32;
        if self.distance.near.centre.is_some_and(|c| (centre - c).abs().max_element() < step) || self.far_above(&far, eye) {
            return;
        }
        let (size, half) = (self.size, (NEAR_HALF_M * m) as i32);
        // the columns the simulation's land made are not made again
        let cache = self.sim.stream.as_ref().map(|st| st.cache());
        let d = &mut self.distance;
        d.near.centre = Some(centre);
        let edits = d.edits.snapshot();
        // the window on screen lends this one its columns
        let stale = std::mem::take(&mut d.near.stale);
        let old = d.near.window.as_ref().filter(|_| !stale).map(|l| (l.spec, l.world.snapshot()));
        let loading = d.loading;
        let job = std::thread::spawn(move || {
            let build = |workers| match &cache {
                Some(cache) => {
                    let far = papinvox_core::stream::CachedFar { far: &far, cache };
                    papinvox_core::lod::near_level(size, &far, centre, half, workers, Some(&edits), old)
                }
                None => papinvox_core::lod::near_level(size, &far, centre, half, workers, Some(&edits), old),
            };
            if loading {
                build(cores())
            } else {
                // all but the frame's own core, shared by priority with the
                // land loaded ahead and the coarse levels
                as_background(Background::Near, || build((cores() - 1).max(1)))
            }
        });
        d.near.build = Some(Build { job, started: Instant::now(), missed: vec![] });
    }

    /// `background`: on the cores the frame and the land round the eye leave.
    fn build_coarse(&mut self, background: bool) {
        let d = &mut self.distance;
        d.coarse.collect(&self.sim.world, false);
        if d.coarse.work.is_some() {
            return;
        }
        // The windows on screen stay until the next set is built. The dead
        // band keeps a walker who turns round at a chunk's edge from
        // starting a build every time.
        let eye = IVec2::new(self.camera.pos.x.floor() as i32, self.camera.pos.z.floor() as i32);
        let step = (COARSE_STEP_M * Self::cells_per_metre()) as i32;
        let moved = (eye - d.coarse.centre).abs().max_element() >= step && FarLand::new(&self.origin).is_some();
        if d.coarse.levels.is_some() && !moved && !d.coarse.stale {
            return;
        }
        if moved {
            d.coarse.centre = eye;
        }
        let plan =
            CoarsePlan { world: self.sim.world.snapshot(), size: self.size, origin: self.origin.clone(), edits: d.edits.snapshot(), centre: d.coarse.centre };
        let mut old = d.coarse.levels.as_mut().map(Lod::take_cells).unwrap_or_default();
        let stale = std::mem::take(&mut d.coarse.stale);
        let first = d.loading && (stale || old.is_empty());
        let place = plan.place(d.kept.as_ref().filter(|_| first));
        d.coarse.work = Work::begin(move || {
            if stale {
                old.clear(); // here, not on the frame thread
            }
            plan.read_or_build(place, background, old)
        });
    }

    /// Keep the land past the box loaded round the player (or the eye):
    /// a new focus each [`FOCUS_STEP_M`], and the land ahead generated early.
    pub(super) fn follow_land(&mut self) {
        if !self.endless {
            self.sim.stream = None;
            return;
        }
        if self.sim.stream.is_none() {
            // a landscape given to the engine after it was made goes on too
            self.sim.set_terrain(&self.origin);
        }
        let Some(st) = &self.sim.stream else { return };
        let pos = self.player.as_ref().map_or(self.camera.pos, |p| p.pos);
        if self.player.is_none() && FarLand::new(&self.origin).is_some_and(|far| self.far_above(&far, pos)) {
            return;
        }
        let m = Self::cells_per_metre();
        let at = pos.floor().as_ivec3();
        let step = (FOCUS_STEP_M * m) as i32;
        let moved = st.focus().is_none_or(|f| IVec2::new(f.x - at.x, f.z - at.z).abs().max_element() >= step);
        let lead = (self.distance.motion.velocity * NEAR_LEAD_S * 1.5).clamp_length_max(2.0 * NEAR_STEP_M * m);
        // A focus whose nearest land is not made yet has it made on the
        // simulation's thread in the middle of a tick (179 ms once in fast
        // flight): it waits a few ticks for the generating threads instead.
        // The land under the player and the bodies loads all the same.
        let waits = moved && self.distance.focus_wait < FOCUS_WAIT_TICKS && !st.made_around(at);
        st.prefetch(if waits { at } else { at + IVec3::new(lead.x as i32, 0, lead.y as i32) });
        if waits {
            self.distance.focus_wait += 1;
        } else if moved {
            self.distance.focus_wait = 0;
            self.sim.submit(Command::Focus { at });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use papinvox_core::world::Chunk;

    /// The eye moves on, and the next levels are built from the cells of the
    /// last: what is dug before and meanwhile is in them, as if they were
    /// built from nothing.
    #[test]
    fn edits_during_a_build_reach_the_levels_made_from_the_last() {
        let mut e = Engine::generate(GenParams { chunks: IVec3::new(4, 8, 10) * papinvox_core::RES, trees: false, bridge: false, ..Default::default() });
        e.wait_lod();
        let dig = |e: &mut Engine, at: IVec3| {
            let bricks: Vec<IVec3> = bricks_of(IVec3::ZERO).map(|b| at + b).collect();
            for &b in &bricks {
                e.sim.world.fill_box(b * BRICK, (b + IVec3::ONE) * BRICK, ids::GLOW);
            }
            e.distance.follow(&e.sim.world, &bricks, e.size / CHUNK);
        };
        dig(&mut e, IVec3::new(4, 24, 8));
        let last = e.lod().unwrap().cells();
        e.camera.pos.x -= (COARSE_STEP_M + 1.0) * Engine::cells_per_metre();
        e.build_coarse(true);
        assert!(e.distance.coarse.work.is_some());
        assert!(e.lod().unwrap().levels.iter().all(|l| l.world.chunk_coords().next().is_none()), "the cells are lent");
        dig(&mut e, IVec3::new(8, 24, 20));
        e.wait_lod();
        let plan = CoarsePlan {
            world: e.sim.world.snapshot(),
            size: e.size,
            origin: e.origin.clone(),
            edits: e.distance.edits.snapshot(),
            centre: e.distance.coarse.centre,
        };
        let fresh = plan.build(false, vec![]);
        let lod = e.lod().unwrap();
        assert_eq!(lod.levels.len(), fresh.levels.len());
        for ((l, f), (_, last)) in lod.levels.iter().zip(&fresh.levels).zip(&last) {
            assert_eq!(l.spec, f.spec);
            assert!(f.world.chunk_coords().next().is_some());
            let coords: std::collections::HashSet<IVec3> = l.world.chunk_coords().chain(f.world.chunk_coords()).copied().collect();
            for c in coords {
                let same =
                    |a: Option<&Chunk>, b: Option<&Chunk>| (0..64).all(|k| a.map_or(&Brick::Empty, |a| a.brick(k)) == b.map_or(&Brick::Empty, |b| b.brick(k)));
                // (A column the finer level has just reached, or left, may
                // stay as it was: made by the landscape in place of reduced
                // from that level, or the other way round.)
                let lent = l.world.chunk(c);
                assert!(same(lent, f.world.chunk(c)) || same(lent, last.chunk(c)), "level {} chunk {c}", l.spec.shift);
            }
        }
        // 32 cells a side: whole cells up to level 5
        for l in lod.levels.iter().filter(|l| l.spec.shift <= 5) {
            for at in [IVec3::new(4, 24, 8), IVec3::new(8, 24, 20)] {
                assert_eq!(l.world.material((at * BRICK) >> l.spec.shift), ids::GLOW, "level {}, dug at {at}", l.spec.shift);
            }
        }
    }

    /// A large edit reaches the coarse levels on a worker; one made while it
    /// is at work is newer and wins.
    #[test]
    fn an_edit_during_a_large_one_wins_over_it() {
        let chunks = IVec3::splat(4);
        let mut world = World::with_chunks(chunks);
        let mut coarse = Coarse::default();
        let spec = LevelSpec { shift: 1, origin: IVec3::ZERO, dims: IVec3::splat(64) };
        coarse.levels = Some(Lod::from_levels(vec![(spec, World::with_chunks(IVec3::splat(2)))]));
        world.fill_box(IVec3::ZERO, chunks * CHUNK, ids::STONE);
        let all: Vec<IVec3> =
            (0..chunks.element_product()).map(|i| IVec3::new(i % chunks.x, (i / chunks.x) % chunks.y, i / (chunks.x * chunks.y))).flat_map(bricks_of).collect();
        coarse.follow(&world, &all);
        assert!(coarse.work.is_some(), "on a worker");
        world.fill_box(IVec3::ZERO, IVec3::splat(BRICK), ids::DIRT);
        coarse.follow(&world, &[IVec3::ZERO]);
        coarse.collect(&world, true);
        let cells = &coarse.levels.as_ref().unwrap().levels[0].world;
        assert_eq!((cells.material(IVec3::ONE), cells.material(IVec3::splat(20))), (ids::DIRT, ids::STONE));
        assert!(!coarse.uploads.is_empty() && !coarse.fresh);
    }
}
