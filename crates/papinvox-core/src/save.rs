//! Checkpoints: the whole simulation state at one finished tick, in one
//! file that is replaced atomically.
//!
//! The base terrain is not stored: it is regenerated from the generator
//! parameters in the header. Only chunks changed since generation (chunk
//! revision > 0) are written, in their packed brick form. A world built by
//! code ([`crate::gen::Scene::Stored`]) has no generator: all its chunks are
//! written. Water volumes,
//! bodies (shape, pose, velocity, sleep), pending commands and the command
//! log go into the same file, so terrain, water and bodies always come from
//! the same tick.
//!
//! Layout (little endian; a list is a u32 count and its items, an option a
//! byte 0 or 1 and its value):
//! ```text
//! magic "PAPINVOX-CKPT" + format version u32
//! header: generator and material-catalog versions, GenParams (incl. scene
//!         kind), tick, registered material keys, the game's own data (bytes
//!         the engine does not read)
//! world revision, next body id, run options
//! applied op ids, pending commands, command log (replay text)
//! changed chunks: coord, revision, 64 bricks (empty / uniform / packed words)
//! water: its books, the columns that hold water of their own with their
//!        levels, the speeds between them, water in the air and in bodies
//! bodies: id, dims, run-length coded cells, revision, poses, velocities,
//!         sleep, the fall of a tree
//! burning blocks, burning blocks of bodies
//! support searches still running, joints, the work under way and what the
//! pending undos put back, the land loaded past the box
//! the weather and what it does, the leaves in the air, the cloth
//! FNV-1a 64 of everything above
//! ```
//! Only files of this build's format or the one before it, and of its
//! generator and catalog, open; others are refused with a reason and left as
//! they are.
//!
//! A file that is cut short or damaged fails the checksum and is refused.
//! [`write_atomic`] writes a temporary file, flushes it to disk and renames
//! it over the old checkpoint, so a crash leaves either the old or the new
//! checkpoint, never a mix.

use crate::bits::Bits;
use crate::body::VoxelBody;
use crate::fall::Fall;
use crate::gen::{GenParams, Scene, GENERATOR_VERSION};
use crate::joint::{Drive, End, Joint, JointKind};
use crate::material::CATALOG_VERSION;
use crate::replay::{parse_replay, write_replay};
use crate::sim::{Knock, Sim, SupportRecord};
use crate::stream::Columns;
use crate::support::fell::Felled;
use crate::support::{Change, WorkRecord};
use crate::world::{Brick, CellRun, Chunk, MaterialId, Swap, World, AIR, BRICKS_PER_CHUNK};
use crate::VOXEL_M;
use glam::{IVec3, Quat, Vec3};
use std::io::Write;
use std::path::Path;

const MAGIC: &[u8; 13] = b"PAPINVOX-CKPT";
/// Checkpoint format version. Bump on any layout change.
pub const FORMAT_VERSION: u32 = 26;
/// The oldest format that is still read.
const OLDEST_FORMAT: u32 = 21;

// ---------------------------------------------------------------------------
// byte writer / reader
// ---------------------------------------------------------------------------

#[derive(Default)]
pub(crate) struct Out(Vec<u8>);

impl Out {
    pub(crate) fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    pub(crate) fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub(crate) fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub(crate) fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub(crate) fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub(crate) fn i64(&mut self, v: i64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub(crate) fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub(crate) fn bool(&mut self, v: bool) {
        self.u8(v as u8);
    }
    pub(crate) fn option<T>(&mut self, v: Option<T>, put: impl FnOnce(&mut Self, T)) {
        self.bool(v.is_some());
        if let Some(v) = v {
            put(self, v);
        }
    }
    pub(crate) fn list<T>(&mut self, items: &[T], mut put: impl FnMut(&mut Self, &T)) {
        self.len(items.len());
        for item in items {
            put(self, item);
        }
    }
    pub(crate) fn len(&mut self, n: usize) {
        self.u32(u32::try_from(n).expect("checkpoint section too large"));
    }
    pub(crate) fn ivec(&mut self, v: IVec3) {
        self.i32(v.x);
        self.i32(v.y);
        self.i32(v.z);
    }
    pub(crate) fn vec3(&mut self, v: Vec3) {
        self.f32(v.x);
        self.f32(v.y);
        self.f32(v.z);
    }
    pub(crate) fn quat(&mut self, q: Quat) {
        for v in [q.x, q.y, q.z, q.w] {
            self.f32(v);
        }
    }
    pub(crate) fn str(&mut self, s: &str) {
        self.len(s.len());
        self.0.extend_from_slice(s.as_bytes());
    }
    /// Run-length coded u16 values: (count u32, value u16) pairs.
    pub(crate) fn rle(&mut self, vals: &[u16]) {
        let mut runs: Vec<(u32, u16)> = vec![];
        for &v in vals {
            match runs.last_mut() {
                Some((n, last)) if *last == v => *n += 1,
                _ => runs.push((1, v)),
            }
        }
        self.len(runs.len());
        for (n, v) in runs {
            self.u32(n);
            self.u16(v);
        }
    }
}

pub(crate) struct In<'a> {
    b: &'a [u8],
    at: usize,
    /// The format the file was written in.
    pub(crate) format: u32,
}

pub(crate) type R<T> = Result<T, String>;

impl<'a> In<'a> {
    pub(crate) fn take(&mut self, n: usize) -> R<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len()).ok_or("save is shorter than expected")?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    pub(crate) fn arr<const N: usize>(&mut self) -> R<[u8; N]> {
        Ok(self.take(N)?.try_into().unwrap())
    }
    pub(crate) fn u8(&mut self) -> R<u8> {
        Ok(self.take(1)?[0])
    }
    pub(crate) fn u16(&mut self) -> R<u16> {
        Ok(u16::from_le_bytes(self.arr()?))
    }
    pub(crate) fn u32(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    pub(crate) fn i32(&mut self) -> R<i32> {
        Ok(i32::from_le_bytes(self.arr()?))
    }
    pub(crate) fn u64(&mut self) -> R<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    pub(crate) fn i64(&mut self) -> R<i64> {
        Ok(i64::from_le_bytes(self.arr()?))
    }
    pub(crate) fn f32(&mut self) -> R<f32> {
        Ok(f32::from_le_bytes(self.arr()?))
    }
    pub(crate) fn bool(&mut self) -> R<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("corrupt flag in save".into()),
        }
    }
    pub(crate) fn option<T>(&mut self, get: impl FnOnce(&mut Self) -> R<T>) -> R<Option<T>> {
        self.bool()?.then(|| get(self)).transpose()
    }
    /// A list whose items take at least `min_item` bytes each.
    pub(crate) fn list<T>(&mut self, min_item: usize, mut get: impl FnMut(&mut Self) -> R<T>) -> R<Vec<T>> {
        (0..self.len(min_item)?).map(|_| get(self)).collect()
    }
    /// A version number that has to be this build's.
    pub(crate) fn version(&mut self, of: &str, ours: u32) -> R<()> {
        let v = self.u32()?;
        self.same_version(of, v, ours)
    }
    fn same_version(&self, of: &str, v: u32, ours: u32) -> R<()> {
        if v != ours {
            return Err(format!("unsupported save: {of} v{v}, this build has v{ours}; the file was not changed"));
        }
        Ok(())
    }
    /// A count, sanity-checked against the bytes left (each item ≥ `min_item` bytes).
    pub(crate) fn len(&mut self, min_item: usize) -> R<usize> {
        let n = self.u32()? as usize;
        if n.saturating_mul(min_item.max(1)) > self.b.len() - self.at {
            return Err("corrupt length in save".into());
        }
        Ok(n)
    }
    pub(crate) fn ivec(&mut self) -> R<IVec3> {
        Ok(IVec3::new(self.i32()?, self.i32()?, self.i32()?))
    }
    pub(crate) fn vec3(&mut self) -> R<Vec3> {
        Ok(Vec3::new(self.f32()?, self.f32()?, self.f32()?))
    }
    pub(crate) fn quat(&mut self) -> R<Quat> {
        Ok(Quat::from_xyzw(self.f32()?, self.f32()?, self.f32()?, self.f32()?))
    }
    pub(crate) fn str(&mut self) -> R<String> {
        let n = self.len(1)?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| "corrupt text in save".into())
    }
    pub(crate) fn rle(&mut self, expect: usize) -> R<Vec<u16>> {
        let runs = self.len(6)?;
        let mut out = Vec::with_capacity(expect);
        for _ in 0..runs {
            let (n, v) = (self.u32()? as usize, self.u16()?);
            if out.len() + n > expect {
                return Err("corrupt cell run in save".into());
            }
            out.extend(std::iter::repeat_n(v, n));
        }
        if out.len() != expect {
            return Err("missing cell run in save".into());
        }
        Ok(out)
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn sorted<T: Copy + Ord>(it: impl Iterator<Item = T>) -> Vec<T> {
    let mut v: Vec<T> = it.collect();
    v.sort_unstable();
    v
}

// ---------------------------------------------------------------------------
// chunks (also used on their own for unloading / reloading a region)
// ---------------------------------------------------------------------------

fn put_chunk(o: &mut Out, ch: &Chunk) {
    fn put(o: &mut Out, b: &Brick) {
        match b {
            Brick::Empty => o.u8(0),
            Brick::Uniform(m) => {
                o.u8(1);
                o.u16(*m);
            }
            Brick::Packed(p) => {
                o.u8(2);
                o.list(&p.words, |o, &w| o.u32(w));
            }
            // dense bricks only exist mid-edit
            Brick::Mixed(_) => {
                let mut packed = b.clone();
                packed.compact();
                put(o, &packed);
            }
        }
    }
    o.u64(ch.revision);
    for b in ch.bricks() {
        put(o, b);
    }
}

fn get_chunk(i: &mut In) -> R<Chunk> {
    let mut ch = Chunk::default();
    ch.revision = i.u64()?;
    for slot in 0..BRICKS_PER_CHUNK {
        let b = match i.u8()? {
            0 => Brick::Empty,
            1 => Brick::Uniform(i.u16()?),
            2 => {
                let w = i.list(4, In::u32)?;
                if w.is_empty() || crate::packed::record_len(&w) != w.len() {
                    return Err("corrupt brick in save".into());
                }
                Brick::Packed(crate::packed::PackedBrick { words: w.into_boxed_slice() })
            }
            _ => return Err("unknown brick kind in save".into()),
        };
        *ch.brick_mut(slot) = b;
    }
    ch.compact();
    Ok(ch)
}

/// One chunk as bytes (region unload). Checksummed like a checkpoint.
pub fn chunk_to_bytes(ch: &Chunk) -> Vec<u8> {
    let mut o = Out::default();
    put_chunk(&mut o, ch);
    let h = fnv(&o.0);
    o.u64(h);
    o.0
}

/// Inverse of [`chunk_to_bytes`].
pub fn chunk_from_bytes(b: &[u8]) -> R<Chunk> {
    let (body, tail) = b.split_at(b.len().checked_sub(8).ok_or("save is shorter than expected")?);
    if fnv(body) != u64::from_le_bytes(tail.try_into().unwrap()) {
        return Err("region data is corrupt (checksum mismatch)".into());
    }
    let mut i = In { b: body, at: 0, format: FORMAT_VERSION };
    let ch = get_chunk(&mut i)?;
    if i.at != body.len() {
        return Err("extra bytes after region data".into());
    }
    Ok(ch)
}

// ---------------------------------------------------------------------------
// checkpoint
// ---------------------------------------------------------------------------

/// What a checkpoint holds besides the simulation (for messages and tests).
#[derive(Clone, Debug)]
pub struct CheckpointInfo {
    pub params: GenParams,
    pub tick: u64,
    pub changed_chunks: usize,
    pub bodies: usize,
    pub bytes: usize,
    /// Chunks that did not come from the base world given to
    /// [`read_checkpoint_with`]: read from the file or generated (all of them
    /// without a base). A renderer that showed the base updates only these.
    pub fresh: Vec<IVec3>,
    /// Chunks generated (the rest came from the base world or the file).
    pub generated: usize,
    /// The game's own data given to [`write_checkpoint_with`].
    pub game_data: Vec<u8>,
    /// Time per stage in ms.
    pub stages: Vec<(&'static str, f64)>,
}

/// Same scene (seed, size, water, trees, bridge, scene kind, caves)?
pub fn same_scene(a: &GenParams, b: &GenParams) -> bool {
    (a.seed, a.chunks, a.water_level, a.trees, a.bridge, a.scene.id(), a.caves) == (b.seed, b.chunks, b.water_level, b.trees, b.bridge, b.scene.id(), b.caves)
}

/// Serialise the simulation at its current (finished) tick.
pub fn write_checkpoint(sim: &Sim, p: &GenParams) -> Vec<u8> {
    write_checkpoint_with(sim, p, &[])
}

/// [`write_checkpoint`] with the game's own data (score, inventory, ...),
/// stored as given and handed back in [`CheckpointInfo::game_data`].
pub fn write_checkpoint_with(sim: &Sim, p: &GenParams, game_data: &[u8]) -> Vec<u8> {
    assert!(!sim.begun(), "a tick is under way");
    let mut o = Out::default();
    o.0.extend_from_slice(MAGIC);
    o.u32(FORMAT_VERSION);
    put_header(&mut o, sim.tick, p, game_data);
    o.u64(sim.world.revision);
    o.u64(sim.next_body);
    o.bool(sim.physics);
    o.bool(sim.support_on_place);
    let ops = sorted(sim.world.applied_ops.iter().copied());
    o.list(&ops, |o, &op| o.u64(op));
    let mut queue = sim.queue.clone();
    queue.sort_by_key(|c| (c.tick, c.seq));
    o.str(&write_replay(&queue));
    o.str(&write_replay(&sim.log));
    // a stored scene has no generator: every chunk goes into the file
    let all = p.scene == Scene::Stored;
    let changed = sorted(sim.world.chunks.iter().filter(|(_, ch)| all || ch.revision > 0).map(|(c, _)| c.to_array()));
    o.list(&changed, |o, &c| {
        let c = IVec3::from_array(c);
        o.ivec(c);
        put_chunk(o, &sim.world.chunks[&c]);
    });
    crate::water::put(&mut o, &sim.water);
    o.list(&sim.bodies, put_body);
    o.list(&sim.fire.blocks(), |o, &(b, out)| {
        o.ivec(b);
        o.u64(out);
    });
    let loose: Vec<_> = sim.fire.loose.iter().collect();
    o.list(&loose, |o, &(&(id, x, y, z), &out)| {
        o.u64(id);
        o.ivec(IVec3::new(x, y, z));
        o.u64(out);
    });
    o.list(&sim.support_jobs(), |o, j| put_job(o, j, sim.tick));
    o.u64(sim.next_joint);
    o.u64(sim.underway);
    o.list(&sim.to_take_back(), |o, (op, swaps)| {
        o.u64(*op);
        o.list(swaps, put_swap);
    });
    o.list(&sim.joints, put_joint);
    o.option(sim.stream.as_ref(), |o, st| {
        o.option(st.focus(), Out::ivec);
        let columns: Vec<_> = st.columns().iter().collect();
        o.list(&columns, |o, &(&(x, z), &(from, to))| {
            for v in [x, z, from, to] {
                o.i32(v);
            }
        });
        o.list(&st.ordered(), |o, (due, keys)| {
            o.u64(*due);
            o.list(keys, |o, &(x, z)| {
                o.i32(x);
                o.i32(z);
            });
        });
    });
    put_nature(&mut o, sim);
    sim.leaves.put(&mut o);
    sim.cloths.put(&mut o);
    let h = fnv(&o.0);
    o.u64(h);
    o.0
}

fn put_nature(o: &mut Out, sim: &Sim) {
    let n = &sim.nature;
    o.bool(sim.strain.on());
    for v in [n.wind.from.x, n.wind.from.z, n.wind.to.x, n.wind.to.z, n.wind.ramp, n.rain] {
        o.f32(v);
    }
    o.u64(n.wind.since);
    for v in [n.drift.x, n.drift.y] {
        o.u64(v.to_bits());
    }
    let live = n.live.iter().map(|l| crate::sim::TimedCommand { tick: l.since, seq: 0, cmd: crate::sim::Command::Nature(l.event.clone()) });
    o.str(&write_replay(&live.collect::<Vec<_>>()));
    o.list(&n.flowing, |o, c| {
        o.u64(c.id);
        o.u64(c.until);
        o.u32(c.tries);
    });
    o.list(&sim.knocks, |o, k| {
        o.u64(k.tick);
        o.vec3(k.at);
        o.vec3(k.dir);
        o.f32(k.push);
    });
}

/// What nature was doing, and whether loads broke things.
fn get_nature(i: &mut In, tick: u64) -> R<(crate::nature::Nature, bool, Vec<Knock>)> {
    let mut n = crate::nature::Nature::default();
    if i.format < 24 {
        return Ok((n, false, vec![]));
    }
    let strain = i.bool()?;
    let mut v = [0.0; 6];
    for v in &mut v {
        *v = i.f32()?;
    }
    let since = i.u64()?;
    n.wind = crate::nature::Wind { from: Vec3::new(v[0], 0.0, v[1]), to: Vec3::new(v[2], 0.0, v[3]), since, ramp: v[4] };
    n.rain = v[5];
    n.drift = glam::DVec2::new(f64::from_bits(i.u64()?), f64::from_bits(i.u64()?));
    for c in parse_replay(&i.str()?)? {
        match c.cmd {
            crate::sim::Command::Nature(event) if event.valid() && c.tick <= tick => n.live.push(crate::nature::Live { since: c.tick, event }),
            _ => return Err("corrupt weather in save".into()),
        }
    }
    n.flowing = i.list(20, |i| Ok(crate::nature::Clod { id: i.u64()?, until: i.u64()?, tries: i.u32()? }))?;
    if since > tick || !v.iter().all(|v| v.is_finite()) || !n.drift.is_finite() {
        return Err("corrupt weather in save".into());
    }
    n.learn();
    let knocks = i.list(36, |i| Ok(Knock { tick: i.u64()?, at: i.vec3()?, dir: i.vec3()?, push: i.f32()? }))?;
    if knocks.iter().any(|k| k.tick > tick || !(k.at.is_finite() && k.dir.is_finite() && k.push.is_finite())) {
        return Err("corrupt blow in save".into());
    }
    Ok((n, strain, knocks))
}

fn put_header(o: &mut Out, tick: u64, p: &GenParams, game_data: &[u8]) {
    o.u32(GENERATOR_VERSION);
    o.u32(CATALOG_VERSION);
    o.u32(p.seed);
    o.ivec(p.chunks);
    o.i32(p.water_level);
    o.bool(p.trees);
    o.bool(p.bridge);
    o.u8(p.scene.id());
    o.bool(p.caves);
    if let Some(g) = crate::gen::generator(p.scene) {
        o.str(g.key());
        o.u32(g.version());
    }
    o.u64(tick);
    o.list(&crate::material::registered_keys(), |o, (id, key)| {
        o.u16(*id);
        o.str(key);
    });
    o.len(game_data.len());
    o.0.extend_from_slice(game_data);
}

/// Is this a checkpoint file?
pub fn is_checkpoint(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC)
}

/// Read only the header (no world generation): parameters and tick.
pub fn read_header(bytes: &[u8]) -> R<(GenParams, u64)> {
    get_header(&mut open(bytes)?).map(|(p, tick, _)| (p, tick))
}

fn open(bytes: &[u8]) -> R<In<'_>> {
    if !is_checkpoint(bytes) {
        return Err("not a checkpoint file".into());
    }
    if bytes.len() < MAGIC.len() + 4 + 8 {
        return Err("save is shorter than expected".into());
    }
    let (body, tail) = bytes.split_at(bytes.len() - 8);
    if fnv(body) != u64::from_le_bytes(tail.try_into().unwrap()) {
        return Err("save is corrupt or partly written (checksum mismatch); the file was not changed".into());
    }
    let mut i = In { b: body, at: MAGIC.len(), format: FORMAT_VERSION };
    match i.u32()? {
        old @ OLDEST_FORMAT..FORMAT_VERSION => i.format = old,
        v => i.same_version("save format", v, FORMAT_VERSION)?,
    }
    Ok(i)
}

fn get_header(i: &mut In) -> R<(GenParams, u64, Vec<u8>)> {
    i.version("generator", GENERATOR_VERSION)?;
    i.version("material catalog", CATALOG_VERSION)?;
    let mut p = GenParams { seed: i.u32()?, chunks: i.ivec()?, water_level: i.i32()?, trees: i.bool()?, bridge: i.bool()?, ..GenParams::default() };
    p.scene = Scene::from_id(i.u8()?).ok_or("unknown scene kind in save")?;
    p.caves = i.bool()?;
    if let Scene::Custom { .. } = p.scene {
        // the generator by key: it may have another slot in this run
        let key = i.str()?;
        p.scene =
            crate::gen::generator_scene(&key).ok_or(format!("the save was made by generator '{key}', which is not registered (the file was not changed)"))?;
        i.version(&format!("generator '{key}'"), crate::gen::generator(p.scene).map_or(0, |g| g.version()))?;
    }
    let tick = i.u64()?;
    // every material the save uses must have the same id now
    for (id, key) in i.list(3, |i| Ok((i.u16()?, i.str()?)))? {
        if crate::material::lookup(&key) != Some(id) {
            return Err(format!("the save uses material '{key}' (id {id}), which is not registered with that id; register the same materials in the same order (the file was not changed)"));
        }
    }
    let n = i.len(1)?;
    Ok((p, tick, i.take(n)?.to_vec()))
}

fn put_body(o: &mut Out, b: &VoxelBody) {
    o.u64(b.id);
    o.ivec(b.dims);
    o.rle(&b.cells.iter().collect::<Vec<_>>());
    o.u64(b.revision);
    o.ivec(b.pattern);
    o.vec3(b.pos);
    // Going back to metres from a position in cells can move a contact by
    // one floating-point step: the solver's own coordinates go in too.
    o.vec3(b.position_m());
    o.quat(b.rot);
    o.vec3(b.prev_pos);
    o.quat(b.prev_rot);
    o.vec3(b.linvel);
    o.vec3(b.angvel);
    o.bool(b.sleeping);
    o.f32(b.drowsy_s);
    o.u32(b.still);
    o.vec3(b.lay.middle);
    o.quat(b.lay.turn);
    o.u32(b.lay.ticks);
    o.option(b.bedded.as_ref(), |o, bed| {
        o.f32(bed.holds);
        bed.foot.iter().for_each(|v| o.f32(*v));
        o.list(&bed.on, |o, id| o.u64(*id));
    });
    o.option(b.rest, |o, f| crate::water::put_force(o, &f));
    o.option(b.fall.as_ref(), |o, f| {
        o.vec3(f.dir);
        o.vec3(f.foot);
        o.f32(f.stump);
        o.u64(f.since);
        o.u64(f.down);
        o.u16(f.shed);
        o.vec3(f.felt.0);
        o.vec3(f.felt.1);
    });
}

fn get_body(i: &mut In, tick: u64) -> R<VoxelBody> {
    let id = i.u64()?;
    let dims = i.ivec()?;
    if dims.min_element() < 1 || dims.x as i64 * dims.y as i64 * dims.z as i64 > 1 << 31 {
        return Err("corrupt body size in save".into());
    }
    let cells = i.rle((dims.x * dims.y * dims.z) as usize)?;
    let list: Vec<(IVec3, MaterialId)> = cells
        .iter()
        .enumerate()
        .filter(|&(_, &m)| m != AIR)
        .map(|(k, &m)| {
            let k = k as i32;
            (IVec3::new(k % dims.x, (k / dims.x) % dims.y, k / (dims.x * dims.y)), m)
        })
        .collect();
    let (revision, pattern) = (i.u64()?, i.ivec()?);
    let (pos, origin, rot) = (i.vec3()?, i.vec3()?, i.quat()?);
    if !origin.is_finite() || (origin / VOXEL_M != pos && origin != pos * VOXEL_M) {
        return Err("invalid solver position in save".into());
    }
    let mut b = VoxelBody::from_local(id, dims, &list, pos, rot);
    b.set_shape_revision(revision);
    b.pattern = pattern;
    b.origin_m = origin;
    b.prev_pos = i.vec3()?;
    b.prev_rot = i.quat()?;
    b.linvel = i.vec3()?;
    b.angvel = i.vec3()?;
    b.sleeping = i.bool()?;
    b.drowsy_s = i.f32()?;
    b.still = i.u32()?;
    if i.format < 24 {
        b.lie_here();
    } else {
        b.lay = crate::body::Lay { middle: i.vec3()?, turn: i.quat()?, ticks: i.u32()? };
        b.bedded = i.option(|i| {
            let holds = i.f32()?;
            let mut foot = [0.0; 8];
            if i.format >= 25 {
                for v in &mut foot {
                    *v = i.f32()?;
                }
            }
            Ok(crate::physics::Bed { holds, foot, on: i.list(8, In::u64)? })
        })?;
        // (one that does not say what it lies on finds that out again)
        b.bedded.take_if(|_| i.format < 25);
    }
    b.rest = if i.format < 22 { None } else { i.option(crate::water::get_force)? };
    b.fall = i.option(|i| {
        let mut f = Fall { dir: i.vec3()?, foot: i.vec3()?, stump: i.f32()?, since: i.u64()?, down: i.u64()?, shed: i.u16()?, felt: Fall::STANDS };
        if i.format >= 26 {
            f.felt = (i.vec3()?, i.vec3()?);
        }
        Ok(f)
    })?;
    if b.fall.as_ref().is_some_and(|f| f.since > tick || f.down > tick || f.shed > 1000) {
        return Err("corrupt fall in save".into());
    }
    Ok(b)
}

/// Cells by the brick.
fn put_bricks(o: &mut Out, bricks: &[(IVec3, Bits)]) {
    o.list(bricks, |o, (b, cells)| {
        o.ivec(*b);
        cells.iter().for_each(|&w| o.u64(w));
    });
}

fn get_bricks(i: &mut In) -> R<Vec<(IVec3, Bits)>> {
    if i.format < 22 {
        // cell by cell
        let cells = i.list(12, In::ivec)?.into_iter().map(|c| (c, 1)).collect::<Vec<_>>();
        return Ok(crate::support::CellSet::of_runs(&cells).sorted());
    }
    i.list(76, |i| Ok((i.ivec()?, get_bits(i)?)))
}

/// A support search still running: its seeds and the work done on it.
fn put_job(o: &mut Out, j: &SupportRecord, tick: u64) {
    o.u64(j.units);
    put_bricks(o, &j.seeds);
    // done, its parts leave the world at the search turn so many ticks
    // after the one that comes next
    o.option(j.ready.then(|| j.publish_at.saturating_sub(tick)), Out::u64);
    o.list(&j.felled, |o, f| {
        o.ivec(f.dir);
        o.u8(f.axis as u8);
        o.u64(f.op);
        f.sides.iter().for_each(|side| put_bricks(o, side));
    });
    o.list(&j.since, put_swap);
    o.list(&j.parted, |o, n| o.u32(*n));
    o.option(j.work.as_ref(), |o, w| {
        o.list(&w.changes, |o, c| {
            put_bricks(o, &c.removed);
            put_bricks(o, &c.placed);
        });
        o.bool(w.on_place);
        o.u32(w.known as u32);
        o.bool(w.going_on);
    });
}

/// The cells of a brick that changed alike.
fn put_swap(o: &mut Out, s: &Swap) {
    o.ivec(s.brick);
    o.u16(s.old);
    o.u16(s.new);
    s.cells.iter().for_each(|&w| o.u64(w));
}

fn get_swap(i: &mut In) -> R<Swap> {
    Ok(Swap { brick: i.ivec()?, old: i.u16()?, new: i.u16()?, cells: get_bits(i)? })
}

fn get_bits(i: &mut In) -> R<Bits> {
    let mut cells = crate::bits::NONE;
    for w in &mut cells {
        *w = i.u64()?;
    }
    Ok(cells)
}

fn get_run(i: &mut In) -> R<CellRun> {
    let r = CellRun { start: i.ivec()?, len: i.u32()?, old: i.u16()?, new: i.u16()? };
    // (a run is a row of a brush, or of a part)
    Some(r).filter(|r| (1..1 << 20).contains(&r.len)).ok_or_else(|| "corrupt change in save".to_string())
}

fn get_job(i: &mut In, tick: u64) -> R<SupportRecord> {
    let (mut units, mut seeds) = (i.u64()?, get_bricks(i)?);
    if i.format < 22 {
        // those that carry and the leaves apart, and counted in other units:
        // it starts over
        units = 0;
        seeds.extend(get_bricks(i)?);
    }
    let wait = i.option(In::u64)?;
    if wait.is_some_and(|n| n > crate::sim::publish_delay(u32::MAX.into())) {
        return Err("corrupt support search in save".into());
    }
    let felled = |i: &mut In| {
        let dir = i.ivec()?;
        // (older ones do not tell; most trunks are upright)
        let (axis, op) = if i.format < 22 { (1, 0) } else { (usize::from(i.u8()?).min(2), i.u64()?) };
        Ok(Felled { sides: [get_bricks(i)?, get_bricks(i)?], axis, dir, op })
    };
    let felled = if i.format < 22 { i.option(felled)?.into_iter().collect() } else { i.list(29, felled)? };
    let since = match i.format {
        ..22 => vec![],
        22 | 23 => Swap::of_runs(&i.list(20, get_run)?),
        _ => i.list(80, get_swap)?,
    };
    let parted = if i.format < 24 { vec![] } else { i.list(4, In::u32)? };
    if parted.len() > crate::sim::PARTED_MOST || parted.iter().any(|n| *n as usize > since.len()) {
        return Err("corrupt support search in save".into());
    }
    let work = |i: &mut In| {
        let changes = i.list(8, |i| Ok(Change { removed: get_bricks(i)?, placed: get_bricks(i)? }.into()))?;
        Ok(WorkRecord { changes, on_place: i.bool()?, known: i.u32()? as usize, going_on: i.bool()? })
    };
    let work = if i.format < 22 { None } else { i.option(work)? };
    Ok(SupportRecord { seeds, felled, units, ready: wait.is_some(), publish_at: tick + wait.unwrap_or(0), since, parted, work })
}

fn put_joint(o: &mut Out, j: &Joint) {
    o.u64(j.id);
    o.u8(j.kind as u8);
    for k in 0..2 {
        match j.ends[k] {
            End::World(p) => {
                o.u8(0);
                o.vec3(p);
            }
            End::Body { id, at } => {
                o.u8(1);
                o.u64(id);
                o.vec3(at);
            }
        }
        o.option(j.grips[k], Out::vec3);
        o.quat(j.frames[k]);
        o.vec3(j.at[k]);
    }
    o.f32(j.length);
    o.vec3(j.axis);
    o.f32(j.strength);
    o.f32(j.load);
    match j.drive {
        Drive::Free => o.u8(0),
        Drive::Elastic { stiffness, damping } => {
            o.u8(1);
            o.f32(stiffness);
            o.f32(damping);
        }
        Drive::Motor { speed, limit } => {
            o.u8(2);
            o.f32(speed);
            o.f32(limit);
        }
    }
}

fn get_joint(i: &mut In, bodies: &[VoxelBody]) -> R<Joint> {
    let (id, kind) = (i.u64()?, JointKind::from_u8(i.u8()?).ok_or("unknown joint in save")?);
    let (mut ends, mut grips) = ([End::World(Vec3::ZERO); 2], [None; 2]);
    let (mut frames, mut at) = ([Quat::IDENTITY; 2], [Vec3::ZERO; 2]);
    for k in 0..2 {
        ends[k] = match i.u8()? {
            0 => End::World(i.vec3()?),
            1 => End::Body { id: i.u64()?, at: i.vec3()? },
            _ => return Err("corrupt joint in save".into()),
        };
        grips[k] = i.option(In::vec3)?;
        frames[k] = i.quat()?;
        at[k] = i.vec3()?;
    }
    let (length, axis, strength, load) = (i.f32()?, i.vec3()?, i.f32()?, i.f32()?);
    let drive = match i.u8()? {
        0 => Drive::Free,
        1 => Drive::Elastic { stiffness: i.f32()?, damping: i.f32()? },
        2 => Drive::Motor { speed: i.f32()?, limit: i.f32()? },
        _ => return Err("unknown joint drive in save".into()),
    };
    let held = |e: &End| match e {
        End::World(_) => true,
        End::Body { id, .. } => bodies.iter().any(|b| b.id == *id),
    };
    let sound = length.is_finite() && strength.is_finite() && strength >= 0.0 && load.is_finite() && load >= 0.0;
    if !sound || !axis.is_normalized() || !drive.valid(kind) || !ends.iter().all(held) {
        return Err("corrupt joint in save".into());
    }
    Ok(Joint { id, kind, ends, grips, frames, length, axis, strength, drive, load, at })
}

/// Rebuild a simulation from a checkpoint: regenerate the base terrain, put
/// back the changed chunks, then water, bodies and commands. The rigid-body
/// world is rebuilt from the bodies on the first step.
pub fn read_checkpoint(bytes: &[u8]) -> R<(Sim, CheckpointInfo)> {
    read_checkpoint_with(bytes, None)
}

/// [`read_checkpoint`] that takes the unchanged terrain from `base`: a world
/// of the same scene whose chunks with revision 0 still hold the generated
/// terrain (nothing has written to them since generation). Only chunks
/// neither in the file nor in `base` are generated, so loading back into the
/// running world skips most of the world generation. Gives the same world.
///
/// The chunks are moved, not copied: on success a base of the same scene is
/// left without chunks. A file that does not read leaves `base` as it was.
pub fn read_checkpoint_with(bytes: &[u8], base: Option<(&mut World, &GenParams)>) -> R<(Sim, CheckpointInfo)> {
    let mut stages = vec![];
    let mut t = std::time::Instant::now();
    let mut lap = |name: &'static str| {
        stages.push((name, t.elapsed().as_secs_f64() * 1e3));
        t = std::time::Instant::now();
    };
    let mut i = open(bytes)?;
    let (p, tick, game_data) = get_header(&mut i)?;
    let (revision, next_body) = (i.u64()?, i.u64()?);
    let (physics, support_on_place) = (i.bool()?, i.bool()?);
    let ops = i.list(8, In::u64)?;
    let queue = parse_replay(&i.str()?)?;
    let log = parse_replay(&i.str()?)?;
    lap("checks");
    let from_file = i.list(12 + 8 + BRICKS_PER_CHUNK, |i| Ok((i.ivec()?, get_chunk(i)?)))?;
    // a landscape goes on past its box: changed land out there is saved too
    if crate::far::FarLand::new(&p).is_none() {
        if let Some((c, _)) = from_file.iter().find(|(c, _)| c.cmplt(IVec3::ZERO).any() || c.cmpge(p.chunks).any()) {
            return Err(format!("chunk {c} in the save lies outside the world"));
        }
    }
    lap("changed chunks");
    let water = crate::water::get(&mut i)?;
    let mut bodies = i.list(8, |i| get_body(i, tick))?;
    bodies.sort_by_key(|b| b.id);
    let mut fire = crate::fire::Fire::from_blocks(i.list(20, |i| Ok((i.ivec()?, i.u64()?)))?);
    for (id, c, end) in i.list(28, |i| Ok((i.u64()?, i.ivec()?, i.u64()?)))? {
        let inside = bodies.binary_search_by_key(&id, |b| b.id).is_ok_and(|n| {
            let b = &bodies[n];
            let hi = b.pattern.saturating_add(b.dims - IVec3::ONE);
            c.cmpge(crate::world::brick_of(b.pattern)).all() && c.cmple(crate::world::brick_of(hi)).all()
        });
        if !inside || fire.loose.insert((id, c.x, c.y, c.z), end).is_some() {
            return Err("invalid moving fuel in save".into());
        }
    }
    let jobs = i.list(18, |i| get_job(i, tick))?;
    let next_joint = i.u64()?;
    let (mut underway, mut to_take_back) = (0, vec![]);
    if i.format >= 22 {
        underway = i.u64()?;
        to_take_back = i.list(12, |i| Ok((i.u64()?, i.list(80, get_swap)?)))?;
    }
    let joints = i.list(90, |i| get_joint(i, &bodies))?;
    if joints.iter().any(|j| j.id >= next_joint) || !joints.windows(2).all(|j| j[0].id < j[1].id) {
        return Err("joints out of order in save".into());
    }
    let stream = i.option(|i| {
        let focus = i.option(In::ivec)?;
        let columns: Columns = i.list(16, |i| Ok(((i.i32()?, i.i32()?), (i.i32()?, i.i32()?))))?.into_iter().collect();
        if columns.values().any(|&(from, to)| from > to || to - from > 1 << 16) {
            return Err("corrupt loaded land in save".into());
        }
        let mut ordered = vec![];
        if i.format >= 22 {
            ordered = i.list(12, |i| Ok((i.u64()?, i.list(8, |i| Ok((i.i32()?, i.i32()?)))?)))?;
            // one a tick, and none that a tick has gone by without
            let after = |last: &mut u64, due: u64| std::mem::replace(last, due + 1) <= due;
            if !ordered.iter().scan(tick, |last, o| Some(after(last, o.0))).all(|ok| ok) {
                return Err("land on its way out of order in save".into());
            }
        }
        Ok((focus, columns, ordered))
    })?;
    let (nature, strain, knocks) = get_nature(&mut i, tick)?;
    let leaves = if i.format < 26 { Default::default() } else { crate::leaves::Leaves::get(&mut i, tick)? };
    let cloths = if i.format < 26 { Default::default() } else { crate::cloth::Cloths::read(&mut i)? };
    if i.at != i.b.len() {
        return Err("extra bytes at the end of the save".into());
    }
    lap("water, bodies");
    // the terrain last: nothing can fail after the base world gives up its chunks
    let changed_chunks = from_file.len();
    let Terrain { mut world, fresh, generated } = Terrain::rebuild(&p, from_file, stream.as_ref().map(|s| &s.1), base);
    lap("terrain");
    world.revision = revision;
    world.applied_ops = ops.into_iter().collect();
    world.mark_all_dirty();
    let mut sim = Sim::resume(world, water, fire);
    sim.tick = tick;
    sim.next_body = next_body;
    sim.physics = physics;
    sim.support_on_place = support_on_place;
    sim.bodies = bodies;
    sim.joints = joints;
    sim.next_joint = next_joint;
    sim.underway = underway;
    sim.take_back_later(to_take_back);
    sim.set_terrain(&p);
    if let Some((focus, columns, ordered)) = stream {
        sim.restore_stream(focus, columns, ordered);
    }
    sim.nature = nature;
    sim.leaves = leaves;
    sim.cloths = cloths;
    sim.knocks = knocks;
    sim.strain.turn(strain);
    sim.log = log;
    for c in queue {
        sim.submit_timed(c);
    }
    for job in jobs {
        sim.restore_support_job(job);
    }
    lap("pending work");
    let info = CheckpointInfo { params: p, tick, changed_chunks, bodies: sim.bodies.len(), bytes: bytes.len(), fresh, generated, stages, game_data };
    Ok((sim, info))
}

/// The world of a checkpoint and where its chunks came from (see
/// [`CheckpointInfo`]).
struct Terrain {
    world: World,
    fresh: Vec<IVec3>,
    generated: usize,
}

impl Terrain {
    /// The changed chunks `from_file`, the rest from `base` or generated:
    /// the box, and the land loaded past it in `columns`.
    fn rebuild(p: &GenParams, from_file: Vec<(IVec3, Chunk)>, columns: Option<&Columns>, base: Option<(&mut World, &GenParams)>) -> Self {
        let in_file: crate::fasthash::FastSet<IVec3> = from_file.iter().map(|(c, _)| *c).collect();
        // a stored scene's file holds every chunk: nothing comes from the base
        let base = base.filter(|(_, bp)| same_scene(bp, p) && p.scene != Scene::Stored).map(|(b, _)| b);
        let mut out = base.and_then(|b| Self::from_base(p, &in_file, columns, b)).unwrap_or_else(|| {
            let world = crate::gen::generate_world(p);
            Self { fresh: world.chunks.keys().collect(), generated: world.chunks.len(), world }
        });
        for (c, ch) in from_file {
            out.world.insert_chunk(c, ch);
            out.fresh.push(c);
        }
        if let Some(columns) = columns {
            let made = crate::stream::regenerate(p, columns, |c| out.world.chunk(c).is_some());
            out.generated += made.len();
            for (c, ch) in made {
                out.world.insert_shared_chunk(c, ch);
                out.fresh.push(c);
            }
        }
        out.fresh.sort_unstable_by_key(|c| (c.z, c.y, c.x));
        out.fresh.dedup();
        out
    }

    /// Move the chunks of `base` that are still as generated over and
    /// generate the others the file does not hold. None when this scene
    /// cannot generate single chunks.
    fn from_base(p: &GenParams, in_file: &crate::fasthash::FastSet<IVec3>, columns: Option<&Columns>, base: &mut World) -> Option<Self> {
        let mut world = World::new();
        world.chunks = std::mem::take(&mut base.chunks);
        // land past the box serves again where the save has land loaded
        let loaded = |c: &IVec3| {
            let inside = c.cmpge(IVec3::ZERO).all() && c.cmplt(p.chunks).all();
            inside || columns.is_some_and(|cols| cols.get(&(c.x, c.z)).is_some_and(|&(from, to)| (from..to).contains(&c.y)))
        };
        world.chunks.retain(|c, ch| ch.revision == 0 && !in_file.contains(c) && loaded(c));
        let mut need = vec![];
        for z in 0..p.chunks.z {
            for y in 0..p.chunks.y {
                for x in 0..p.chunks.x {
                    let c = IVec3::new(x, y, z);
                    if !world.chunks.contains_key(&c) && !in_file.contains(&c) {
                        need.push(c);
                    }
                }
            }
        }
        let made = crate::gen::generate_chunks(p, &need)?;
        let generated = made.len();
        for (c, ch) in made {
            world.insert_chunk(c, ch);
        }
        Some(Self { world, fresh: need, generated })
    }
}

/// Which step of [`write_atomic_faulty`] to stop after (crash tests).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fault {
    None,
    /// Stop after writing this many bytes of the temporary file.
    TempCutAt(usize),
    /// Temporary file complete and flushed, rename never happened.
    BeforeRename,
}

/// Replace `path` with `bytes` so that a crash leaves either the old or the
/// new content: write `<path>.tmp`, flush it to disk, rename it over `path`.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    write_atomic_faulty(path, bytes, Fault::None)
}

/// [`write_atomic`] that can stop part-way, as a killed writer would.
pub fn write_atomic_faulty(path: &Path, bytes: &[u8], fault: Fault) -> std::io::Result<()> {
    let tmp = tmp_path(path);
    {
        let mut f = std::fs::File::create(&tmp)?;
        match fault {
            Fault::TempCutAt(n) => {
                f.write_all(&bytes[..n.min(bytes.len())])?;
                f.sync_all()?;
                return Ok(());
            }
            _ => f.write_all(bytes)?,
        }
        f.sync_all()?;
    }
    if fault == Fault::BeforeRename {
        return Ok(());
    }
    // std::fs::rename replaces an existing file (MoveFileExW REPLACE_EXISTING on Windows)
    std::fs::rename(&tmp, path)
}

/// The temporary file used while writing `path`.
pub fn tmp_path(path: &Path) -> std::path::PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".tmp");
    s.into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::dm;
    use crate::sim::{Command, TimedCommand};
    use crate::world::EditShape;
    use crate::RES;

    /// The file with a checksum that fits what was changed in it.
    fn reseal(mut b: Vec<u8>) -> Vec<u8> {
        b.truncate(b.len() - 8);
        b.extend_from_slice(&fnv(&b).to_le_bytes());
        b
    }

    fn params() -> GenParams {
        // no trees: one stood against the slab that falls in `commands`
        GenParams { chunks: dm(6, 7, 8), trees: false, ..Default::default() }
    }

    /// A stream section: dig a pit next to the water so it flows in, and
    /// cut part of the terrain so a body falls.
    fn commands(p: &GenParams) -> Vec<TimedCommand> {
        use crate::material::ids::STONE;
        let zc = crate::gen::stream_center_z(p, (96 * RES) as f32).round() as i32;
        let wl = p.wl();
        let mut out = vec![];
        let mut edit = |tick, shape, material| {
            let op_id = out.len() as u64 + 1;
            out.push(TimedCommand { tick, seq: 0, cmd: Command::Edit { op_id, shape, material } });
        };
        // channel out of the stream into a pit, opened at tick 20
        let bank = IVec3::new(0, wl, zc);
        edit(20, EditShape::Box { min: bank + dm(90, -12, 4), max: bank + dm(100, 4, 40) }, AIR);
        // a stone slab on a thin stalk away from the water; the stalk is cut at tick 40
        let foot = dm(150, 0, 30);
        let foot = foot.with_y(crate::gen::column(p, foot.x, foot.z).0);
        edit(30, EditShape::Box { min: foot + dm(-5, 20, -5), max: foot + dm(5, 22, 5) }, STONE);
        edit(30, EditShape::Box { min: foot, max: foot + dm(1, 20, 1) }, STONE);
        edit(40, EditShape::Box { min: foot + dm(0, 6, 0), max: foot + dm(1, 9, 1) }, AIR);
        // one more edit still queued at save time
        edit(400, EditShape::Sphere { center: IVec3::new(60 * RES, wl + 2 * RES, zc), radius: 4.0 * RES as f32 }, AIR);
        out
    }

    fn sim_at(p: &GenParams, ticks: u64) -> Sim {
        let mut sim = Sim::new(crate::gen::test_world(p));
        for c in commands(p) {
            sim.submit_timed(c);
        }
        for _ in 0..ticks {
            sim.step();
        }
        sim
    }

    /// Loading with the running world as the base gives the same simulation
    /// as loading from scratch, generating only chunks the base cannot give.
    #[test]
    fn load_with_base_world_is_the_same() {
        let p = params();
        let saved = sim_at(&p, 120);
        let bytes = write_checkpoint(&saved, &p);
        // the session went on (more edits, water) before F9
        let mut live = sim_at(&p, 420);
        let (a, ia) = read_checkpoint(&bytes).unwrap();
        // a damaged file leaves the running world alone
        let chunks = live.world.chunks.len();
        let mut bad = bytes.clone();
        bad.truncate(bytes.len() - 9);
        assert!(read_checkpoint_with(&bad, Some((&mut live.world, &p))).is_err());
        assert_eq!(live.world.chunks.len(), chunks);
        let (b, ib) = read_checkpoint_with(&bytes, Some((&mut live.world, &p))).unwrap();
        assert_eq!(a.digest(), b.digest());
        assert_eq!(a.world.content_hash(), b.world.content_hash());
        for c in a.world.chunk_coords() {
            let (x, y) = (a.world.chunk(c).unwrap(), b.world.chunk(c).unwrap());
            assert!(x.bricks().eq(y.bricks()), "chunk {c}");
            assert_eq!(x.revision, y.revision, "chunk {c}");
        }
        assert_eq!(ia.generated, a.world.chunks.len());
        assert!(ib.generated < ia.generated / 4, "generated {} of {}", ib.generated, ia.generated);
        println!("load: from scratch {:?}, over the running world {:?} ({} chunks generated, {} fresh)", ia.stages, ib.stages, ib.generated, ib.fresh.len());
        // a base of another scene is ignored
        let other = GenParams { seed: p.seed + 1, ..p.clone() };
        let (c, ic) = read_checkpoint_with(&bytes, Some((&mut live.world, &other))).unwrap();
        assert_eq!(c.digest(), a.digest());
        assert_eq!(ic.generated, ia.generated);
    }

    #[test]
    fn a_checkpoint_keeps_the_solver_position_alongside_the_cell_position() {
        use crate::material::ids::STONE;
        let cm = VOXEL_M;
        let p = GenParams { chunks: IVec3::splat(2), scene: crate::gen::Scene::Stored, ..Default::default() };
        let mut sim = Sim::new(World::with_chunks(p.chunks));
        sim.spawn_body(VoxelBody::from_world_cells(0, &[(IVec3::splat(16), STONE)]));
        // A metre → cells → metre round trip loses one unit in the last place.
        let exact = Vec3::splat(1.601);
        let cells = exact / cm;
        assert_ne!(cells * cm, exact);
        sim.bodies[0].pos = cells;
        sim.bodies[0].origin_m = exact;
        let bytes = write_checkpoint(&sim, &p);
        let (mut loaded, _) = read_checkpoint(&bytes).unwrap();
        assert_eq!(loaded.bodies[0].pos, cells);
        assert_eq!(loaded.bodies[0].position_m(), exact);
        loaded.step();
        assert_eq!(loaded.bodies[0].origin_m.x, exact.x);

        // A public pose edit supersedes the old solver translation.
        loaded.bodies[0].pos = Vec3::splat(25.);
        assert_eq!(loaded.bodies[0].position_m(), Vec3::splat(25. * cm));

        // a file whose two positions tell different stories is refused
        let at = bytes.windows(12).position(|w| w == exact.to_array().map(f32::to_le_bytes).concat()).unwrap();
        let mut data = bytes.clone();
        data[at..at + 4].copy_from_slice(&0f32.to_le_bytes());
        let e = read_checkpoint(&reseal(data)).err().unwrap();
        assert!(e.contains("solver position"), "{e}");
    }

    /// Save and load give back the same state: same digest, same counts.
    #[test]
    fn checkpoint_round_trip() {
        let p = params();
        let sim = sim_at(&p, 120);
        assert!(sim.water.active_count() > 0, "water should still be flowing at save time");
        let bytes = write_checkpoint(&sim, &p);
        let (back, info) = read_checkpoint(&bytes).unwrap();
        println!(
            "checkpoint: {} bytes, {} changed chunks of {}, {} bodies, tick {}",
            info.bytes,
            info.changed_chunks,
            sim.world.chunk_coords().count(),
            info.bodies,
            info.tick
        );
        assert_eq!(back.digest(), sim.digest());
        assert_eq!(back.world.material_counts(), sim.world.material_counts());
        assert_eq!(back.water.total(), sim.water.total());
        assert_eq!(back.bodies.len(), sim.bodies.len());
        assert_eq!(back.queue.len(), 1, "the queued edit is kept");
        assert_eq!(back.log, sim.log);
        // writing the loaded state again gives the same bytes
        assert_eq!(write_checkpoint(&back, &p), bytes);
    }

    /// Without bodies the continuation after a load is bit-identical to an
    /// uninterrupted run (terrain + water in mid-flow).
    #[test]
    fn continuation_is_exact_for_world_and_water() {
        let p = params();
        let mut a = Sim::new(crate::gen::generate_world(&p));
        a.physics = false;
        for c in commands(&p) {
            a.submit_timed(c);
        }
        for _ in 0..101 {
            a.step();
        }
        let (mut b, _) = read_checkpoint(&write_checkpoint(&a, &p)).unwrap();
        for t in 0..400 {
            a.step();
            b.step();
            if t % 50 == 0 {
                assert_eq!(a.digest(), b.digest(), "diverged {t} ticks after the load");
            }
        }
        assert_eq!(a.digest(), b.digest());
        assert_eq!(a.water.total(), b.water.total());
    }

    /// Save while a body moves and water flows; after 300 more
    /// ticks the body is within 0.1 m of the uninterrupted run.
    #[test]
    fn continuation_with_moving_body() {
        let p = params();
        // falling (no contacts yet), then sliding/resting on the ground (contacts live)
        for save_tick in [54, 85] {
            let mut a = sim_at(&p, save_tick);
            assert!(!a.bodies.is_empty() && !a.bodies[0].sleeping, "a body should be moving at tick {save_tick}");
            assert!(a.bodies[0].solid > 200 * dm(1, 1, 1).element_product() as usize, "the slab, {} cells", a.bodies[0].solid);
            let (mut b, _) = read_checkpoint(&write_checkpoint(&a, &p)).unwrap();
            assert_eq!(a.digest(), b.digest(), "identical at the load tick");
            let cell = VOXEL_M;
            let start = a.bodies[0].com_world();
            let (mut worst, mut same_digest) = (0f32, 0);
            for t in 0..300 {
                a.step();
                b.step();
                for (x, y) in a.bodies.iter().zip(&b.bodies) {
                    worst = worst.max((x.com_world() - y.com_world()).length() * cell);
                }
                if t % 100 == 99 {
                    same_digest += (a.digest() == b.digest()) as u32;
                }
            }
            println!(
                "saved at tick {save_tick}: body moved {:.2} m after the load, worst gap {worst:.5} m, digest equal on {same_digest}/3 samples",
                (a.bodies[0].com_world() - start).length() * cell
            );
            assert!(worst <= 0.1, "gap {worst} m");
            assert_eq!(a.bodies.len(), b.bodies.len());
            for (x, y) in a.bodies.iter().zip(&b.bodies) {
                assert_eq!(x.id, y.id);
            }
            assert_eq!(a.world.content_hash(), b.world.content_hash());
            assert_eq!(a.water.total(), b.water.total());
        }
    }

    /// A writer stopped before or after the commit leaves a whole
    /// checkpoint: the previous one or the new one.
    #[test]
    fn interrupted_write_keeps_a_whole_checkpoint() {
        let p = params();
        let dir = std::env::temp_dir().join(format!("papinvox-ckpt-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("quick.vxs");
        let old = write_checkpoint(&sim_at(&p, 30), &p);
        let new = write_checkpoint(&sim_at(&p, 60), &p);
        write_atomic(&path, &old).unwrap();
        for (k, fault) in [Fault::TempCutAt(0), Fault::TempCutAt(new.len() / 3), Fault::TempCutAt(new.len() - 1), Fault::BeforeRename].into_iter().enumerate() {
            write_atomic_faulty(&path, &new, fault).unwrap();
            let got = std::fs::read(&path).unwrap();
            assert_eq!(got, old, "case {k} ({fault:?}): the previous checkpoint must be intact");
            assert_eq!(read_header(&got).unwrap().1, 30);
        }
        write_atomic(&path, &new).unwrap();
        assert_eq!(read_header(&std::fs::read(&path).unwrap()).unwrap().1, 60);
        assert!(!tmp_path(&path).exists(), "no temporary file left after a commit");
        // a torn file (copied half-way by some other tool) is refused, not half-loaded
        for cut in [10, new.len() / 2, new.len() - 1] {
            let err = read_checkpoint(&new[..cut]).err().expect("torn file must be refused");
            assert!(err.contains("corrupt") || err.contains("shorter") || err.contains("not a"), "{err}");
        }
        let mut flipped = new.clone();
        flipped[new.len() / 2] ^= 1;
        assert!(read_checkpoint(&flipped).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A world with caves is saved as one: loaded, it is made again with
    /// them, and it is not the same scene as one without.
    #[test]
    fn the_caves_setting_is_kept() {
        let p = GenParams { caves: true, ..params() };
        let (back, info) = read_checkpoint(&write_checkpoint(&sim_at(&p, 3), &p)).unwrap();
        assert!(info.params.caves);
        assert!(same_scene(&info.params, &p));
        assert!(!same_scene(&info.params, &params()));
        assert_eq!(back.digest(), sim_at(&p, 3).digest());
    }

    /// Another format, generator or catalog is refused with a reason.
    #[test]
    fn other_versions_are_refused_with_a_reason() {
        let p = params();
        let good = write_checkpoint(&sim_at(&p, 5), &p);
        for (k, what) in ["save format v1", "generator v1", "material catalog v1"].into_iter().enumerate() {
            let at = MAGIC.len() + 4 * k;
            let mut other = good.clone();
            other[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
            let e = read_checkpoint(&reseal(other)).err().unwrap();
            assert!(e.contains(what), "{e}");
        }
        assert!(!is_checkpoint(b"# voxel-engine replay v1\n"));
    }

    /// A save written before this format (a basin that runs over, a loose
    /// crate, a deck and a trunk whose supports were just cut) opens and goes
    /// on: what was cut comes down and the water all stays.
    #[test]
    fn a_save_of_the_format_before_goes_on() {
        use crate::material::ids::{LOG, PLANKS};
        let packed = include_bytes!("../tests/data/format21.vxs.lz4");
        let mut bytes = lz4_flex::block::decompress_size_prepended(packed).unwrap();
        // (Generator 15 wrote it, and the flat ground in it is the same since:
        // the counts below say so. A save of other land is refused.)
        assert!(read_checkpoint(&bytes).is_err_and(|why| why.contains("generator v15")));
        let (at, end) = (MAGIC.len() + 4, bytes.len() - 8);
        bytes[at..at + 4].copy_from_slice(&GENERATOR_VERSION.to_le_bytes());
        let sum = fnv(&bytes[..end]);
        bytes[end..].copy_from_slice(&sum.to_le_bytes());
        let (mut sim, info) = read_checkpoint(&bytes).unwrap();
        assert_eq!((sim.tick, info.params.chunks), (40, IVec3::new(8, 14, 8)));
        let counts = sorted(sim.world.material_counts().into_iter());
        assert_eq!(counts[..4], [(1, 2_682_880), (2, 2_079_744), (3, 520_192), (5, 49_152)]);
        assert_eq!(counts[4..], [(7, 73_728), (8, 14_848), (9, 6_144), (48, 24)]);
        assert_eq!((sim.water.total(), sim.water.active_count(), sim.water.airborne()), (1_572_864, 5, 20_718));
        assert!(sim.support_pending() && sim.bodies.iter().map(|b| b.solid).eq([512]));
        let (mut again, _) = read_checkpoint(&write_checkpoint(&sim, &info.params)).unwrap();
        for _ in 0..240 {
            sim.step();
            again.step();
        }
        assert_eq!(sim.digest(), again.digest(), "the same from a save of today's format");
        assert!(sim.water.balanced() && sim.water.total() == 1_572_864);
        for what in [LOG, PLANKS] {
            assert!(sim.bodies.iter().any(|b| b.solid > 8_000 && b.has_material(|m| m == what)), "{what} did not come down");
        }
    }

    /// Unload a changed region and load it back ten times; content
    /// and revision survive.
    #[test]
    fn region_unload_reload_keeps_edits() {
        let p = params();
        let sim = sim_at(&p, 60);
        let mut world = sim.world;
        let changed: Vec<IVec3> = sorted(world.chunks.iter().filter(|(_, ch)| ch.revision > 0).map(|(c, _)| (c.x, c.y, c.z)))
            .into_iter()
            .map(|(x, y, z)| IVec3::new(x, y, z))
            .collect();
        assert!(!changed.is_empty());
        let before = (world.content_hash(), world.material_counts(), changed.iter().map(|c| world.chunk(*c).unwrap().revision).collect::<Vec<_>>());
        let mut store = std::collections::BTreeMap::new();
        for _ in 0..10 {
            for &c in &changed {
                let ch = world.unload_chunk(c).unwrap();
                store.insert((c.x, c.y, c.z), chunk_to_bytes(&ch));
                assert!(!world.is_loaded(c * crate::world::CHUNK));
            }
            for &c in &changed {
                world.insert_chunk(c, chunk_from_bytes(&store[&(c.x, c.y, c.z)]).unwrap());
            }
        }
        let after = (world.content_hash(), world.material_counts(), changed.iter().map(|c| world.chunk(*c).unwrap().revision).collect::<Vec<_>>());
        assert_eq!(before, after);
    }
}
