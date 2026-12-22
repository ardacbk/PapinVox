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
//! Layout (little endian):
//! ```text
//! magic "PAPINVOX-CKPT" + format version u32
//! header: generator and material-catalog versions, voxel size, GenParams
//!         (incl. scene kind), tick, registered material keys, the game's
//!         own data (bytes the engine does not read),
//!         world revision, next body id, run options
//! applied op ids, pending commands, command log (replay text)
//! changed chunks: coord, revision, 64 bricks (empty / uniform / packed words)
//! water: totals, run-length coded volumes per water chunk, active and
//!        display sets, persistent face flux, last-step flow
//! bodies: id, dims, run-length coded cells, revision, poses, velocities, sleep
//! support, joints, fuel and solver translations (metres)
//! FNV-1a 64 of everything above
//! ```
//! A file that is cut short or damaged fails the checksum and is refused.
//! [`write_atomic`] writes a temporary file, flushes it to disk and renames
//! it over the old checkpoint, so a crash leaves either the old or the new
//! checkpoint, never a mix.

use crate::body::VoxelBody;
use crate::gen::GenParams;
use crate::sim::Sim;
use crate::world::{Brick, Chunk, MaterialId, World, AIR, BRICKS_PER_CHUNK};
use glam::{IVec3, Quat, Vec3};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

const MAGIC: &[u8; 13] = b"PAPINVOX-CKPT";
/// Checkpoint format version. Bump on any layout change.
pub const FORMAT_VERSION: u32 = 18; // v18: solver translations in metres; v17: joint drives and load history, falling water velocity and loose fuel; v16: joints; v15: whether the land has caves; v14: felled trees on their way, how long pieces have lain still, cut trunks of pending searches; v13: the support search rule and units per tick; v12: the land loaded past the box; v11: spray commands and jets leaving the world; v10: blasts, stamps and fire in the command log, burning blocks, games' own generators by key; v9: the game's own data; v8: keys of the registered materials; v2: scene id in the header; v3: water pipe flux; v4: pending support searches; v5: splashed water in flight; v6: body appearance anchors; v7: searches whose parts are ready

// ---------------------------------------------------------------------------
// byte writer / reader
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Out(Vec<u8>);

impl Out {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i64(&mut self, v: i64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn len(&mut self, n: usize) {
        self.u32(u32::try_from(n).expect("checkpoint section too large"));
    }
    fn ivec(&mut self, v: IVec3) {
        self.i32(v.x);
        self.i32(v.y);
        self.i32(v.z);
    }
    fn vec3(&mut self, v: Vec3) {
        self.f32(v.x);
        self.f32(v.y);
        self.f32(v.z);
    }
    fn quat(&mut self, q: Quat) {
        for v in [q.x, q.y, q.z, q.w] {
            self.f32(v);
        }
    }
    fn str(&mut self, s: &str) {
        self.len(s.len());
        self.0.extend_from_slice(s.as_bytes());
    }
    /// Run-length coded u16 values: (count u32, value u16) pairs.
    fn rle(&mut self, vals: &[u16]) {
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

struct In<'a> {
    b: &'a [u8],
    at: usize,
}

type R<T> = Result<T, String>;

impl<'a> In<'a> {
    fn take(&mut self, n: usize) -> R<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len()).ok_or("save is shorter than expected")?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> R<[u8; N]> {
        Ok(self.take(N)?.try_into().unwrap())
    }
    fn u8(&mut self) -> R<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> R<u16> {
        Ok(u16::from_le_bytes(self.arr()?))
    }
    fn u32(&mut self) -> R<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn i32(&mut self) -> R<i32> {
        Ok(i32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> R<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn i64(&mut self) -> R<i64> {
        Ok(i64::from_le_bytes(self.arr()?))
    }
    fn f32(&mut self) -> R<f32> {
        Ok(f32::from_le_bytes(self.arr()?))
    }
    /// A count, sanity-checked against the bytes left (each item ≥ `min_item` bytes).
    fn len(&mut self, min_item: usize) -> R<usize> {
        let n = self.u32()? as usize;
        if n.saturating_mul(min_item.max(1)) > self.b.len() - self.at {
            return Err("corrupt length in save".into());
        }
        Ok(n)
    }
    fn ivec(&mut self) -> R<IVec3> {
        Ok(IVec3::new(self.i32()?, self.i32()?, self.i32()?))
    }
    fn vec3(&mut self) -> R<Vec3> {
        Ok(Vec3::new(self.f32()?, self.f32()?, self.f32()?))
    }
    fn quat(&mut self) -> R<Quat> {
        Ok(Quat::from_xyzw(self.f32()?, self.f32()?, self.f32()?, self.f32()?))
    }
    fn str(&mut self) -> R<String> {
        let n = self.len(1)?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| "corrupt text in save".into())
    }
    fn rle(&mut self, expect: usize) -> R<Vec<u16>> {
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
    o.u64(ch.revision);
    for b in ch.bricks() {
        match b {
            Brick::Empty => o.u8(0),
            Brick::Uniform(m) => {
                o.u8(1);
                o.u16(*m);
            }
            Brick::Packed(p) => {
                o.u8(2);
                o.len(p.words.len());
                for &w in p.words.iter() {
                    o.u32(w);
                }
            }
            Brick::Mixed(d) => {
                // dense bricks only exist mid-edit; store them packed anyway
                let mut b = Brick::Mixed(d.clone());
                b.compact();
                match b {
                    Brick::Packed(p) => {
                        o.u8(2);
                        o.len(p.words.len());
                        for &w in p.words.iter() {
                            o.u32(w);
                        }
                    }
                    Brick::Uniform(m) => {
                        o.u8(1);
                        o.u16(m);
                    }
                    _ => o.u8(0),
                }
            }
        }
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
                let n = i.len(4)?;
                let mut w = Vec::with_capacity(n);
                for _ in 0..n {
                    w.push(i.u32()?);
                }
                if w.is_empty() || crate::packed::record_len(&w) != n {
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
    let mut i = In { b: body, at: 0 };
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
    /// The game's own data given to [`write_checkpoint_with`] (empty in
    /// files before v9).
    pub game_data: Vec<u8>,
    /// Time per stage in ms: check, terrain, changed chunks, water + bodies.
    pub stages: Vec<(&'static str, f64)>,
}

/// Same scene (seed, size, voxel size, water, trees, bridge, scene kind, caves)?
pub fn same_scene(a: &GenParams, b: &GenParams) -> bool {
    (a.res, a.seed, a.chunks, a.water_level, a.trees, a.bridge, a.scene.id(), a.caves)
        == (b.res, b.seed, b.chunks, b.water_level, b.trees, b.bridge, b.scene.id(), b.caves)
}

/// Serialise the simulation at its current (finished) tick.
pub fn write_checkpoint(sim: &Sim, p: &GenParams) -> Vec<u8> {
    write_checkpoint_with(sim, p, &[])
}

/// [`write_checkpoint`] with the game's own data (score, inventory, ...),
/// stored as given and handed back in [`CheckpointInfo::game_data`].
pub fn write_checkpoint_with(sim: &Sim, p: &GenParams, game_data: &[u8]) -> Vec<u8> {
    let mut o = Out::default();
    o.0.extend_from_slice(MAGIC);
    o.u32(FORMAT_VERSION);
    // header
    o.u32(crate::gen::GENERATOR_VERSION);
    o.u32(crate::material::CATALOG_VERSION);
    o.i32(p.res);
    o.u32(p.seed);
    o.ivec(p.chunks);
    o.i32(p.water_level);
    o.u8(p.trees as u8);
    o.u8(p.bridge as u8);
    o.u8(p.scene.id());
    o.u8(p.caves as u8);
    if let Some(g) = crate::gen::generator(p.scene) {
        o.str(g.key());
        o.u32(g.version());
    }
    o.u64(sim.tick);
    let custom = crate::material::registered_keys();
    o.len(custom.len());
    for (id, key) in &custom {
        o.u16(*id);
        o.str(key);
    }
    o.len(game_data.len());
    o.0.extend_from_slice(game_data);
    o.u64(sim.world.revision);
    o.u64(sim.next_body);
    o.u8(sim.physics as u8);
    o.u8(sim.support_on_place as u8);
    // the search rule and its units per tick (v13)
    o.u8(sim.support_rev);
    o.u64(sim.support_slice);
    // commands
    let ops = sorted(sim.world.applied_ops.iter().copied());
    o.len(ops.len());
    for op in ops {
        o.u64(op);
    }
    let mut queue = sim.queue.clone();
    queue.sort_by_key(|c| (c.tick, c.seq));
    o.str(&crate::sim::write_replay(&queue));
    o.str(&crate::sim::write_replay(&sim.log));
    // changed chunks
    // a stored scene has no generator: every chunk goes into the file
    let all = p.scene == crate::gen::Scene::Stored;
    let changed = sorted(sim.world.chunks.iter().filter(|(_, ch)| all || ch.revision > 0).map(|(c, _)| (c.x, c.y, c.z)));
    o.len(changed.len());
    for (x, y, z) in changed {
        let c = IVec3::new(x, y, z);
        o.ivec(c);
        put_chunk(&mut o, &sim.world.chunks[&c]);
    }
    // water
    let w = &sim.water;
    for v in [w.total, w.initial, w.sources, w.sinks] {
        o.i64(v);
    }
    let wchunks = sorted(w.chunks.iter().filter(|(_, ch)| ch.wet > 0).map(|(c, _)| (c.x, c.y, c.z)));
    o.len(wchunks.len());
    for (x, y, z) in wchunks {
        let c = IVec3::new(x, y, z);
        o.ivec(c);
        o.rle(&w.chunks[&c].vol);
    }
    for set in [&w.active, &w.render_dirty] {
        o.len(set.len());
        for &(x, y, z) in set.iter() {
            o.ivec(IVec3::new(x, y, z));
        }
    }
    o.len(w.pipes.len());
    for &((x, y, z, a), v) in &w.pipes {
        o.ivec(IVec3::new(x, y, z));
        o.u8(a);
        o.i32(v);
    }
    let flow = sorted(w.flow.iter().map(|(c, f)| ((c.x, c.y, c.z), (f.x, f.y, f.z))));
    o.len(flow.len());
    for ((x, y, z), (fx, fy, fz)) in flow {
        o.ivec(IVec3::new(x, y, z));
        o.ivec(IVec3::new(fx, fy, fz));
    }

    // bodies
    o.len(sim.bodies.len());
    for b in &sim.bodies {
        o.u64(b.id);
        o.ivec(b.dims);
        o.rle(&b.cells.iter().collect::<Vec<_>>());
        o.u64(b.revision);
        o.vec3(b.pos);
        o.quat(b.rot);
        o.vec3(b.prev_pos);
        o.quat(b.prev_rot);
        o.vec3(b.linvel);
        o.vec3(b.angvel);
        o.u8(b.sleeping as u8);
    }
    // support searches still running: seeds and the work done on them
    let jobs = sim.support_jobs();
    o.len(jobs.len());
    for j in &jobs {
        o.u64(j.units);
        for list in [&j.removal, &j.placed] {
            o.len(list.len());
            for &c in list {
                o.ivec(c);
            }
        }
    }
    // splashed water in flight (v5)
    let w = &sim.water;
    o.len(w.flights.len());
    for f in &w.flights {
        o.u16(f.units);
        o.vec3(f.from);
        o.vec3(f.vel);
        o.u64(f.launch);
        o.u64(f.land);
        o.ivec(f.src);
        o.ivec(f.to);
    }
    // where each body's appearance pattern is anchored (v6)
    o.len(sim.bodies.len());
    for b in &sim.bodies {
        o.ivec(b.pattern);
    }
    // searches done, their parts built but not yet out of the world (v7)
    o.len(jobs.len());
    // 0: not ready; 1 + n: ready, out of the world at the search turn n
    // ticks after the one that comes next (rule 3; older saves: 1)
    for j in &jobs {
        o.u8(if j.ready { 1 + j.publish_at.saturating_sub(sim.tick).min(254) as u8 } else { 0 });
    }
    // burning blocks (v10)
    let fire = sim.fire.blocks();
    o.len(fire.len());
    for (b, out) in fire {
        o.ivec(b);
        o.u64(out);
    }

    // the land loaded past the box (v12): where it is loaded round and its
    // columns; their unchanged chunks are generated again on load
    match &sim.stream {
        Some(st) => {
            o.u8(1);
            o.u8(st.focus().is_some() as u8);
            o.ivec(st.focus().unwrap_or(IVec3::ZERO));
            o.len(st.columns().len());
            for (&(x, z), &(from, to)) in st.columns() {
                for v in [x, z, from, to] {
                    o.i32(v);
                }
            }
        }
        None => o.u8(0),
    }
    // trees coming down or losing their leaves, and the time each piece has
    // lain still (v14)
    o.len(sim.bodies.len());
    for b in &sim.bodies {
        o.i32(b.still as i32);
        o.u8(b.fall.is_some() as u8);
        if let Some(f) = &b.fall {
            o.vec3(f.dir);
            o.vec3(f.foot);
            o.vec3(Vec3::new(f.stump, 0.0, 0.0));
            o.u64(f.since);
            o.u64(f.down);
            o.u16(f.shed);
        }
    }
    // the trunks the cuts of the pending searches went through (v14)
    o.len(jobs.len());
    for j in &jobs {
        o.u8(j.felled.is_some() as u8);
        if let Some(f) = &j.felled {
            o.ivec(f.dir);
            for side in &f.sides {
                o.len(side.len());
                for &c in side {
                    o.ivec(c);
                }
            }
        }
    }
    // joints (v16)
    o.u64(sim.next_joint);
    o.len(sim.joints.len());
    for j in &sim.joints {
        o.u64(j.id);
        o.u8(j.kind as u8);
        for k in 0..2 {
            match j.ends[k] {
                crate::joint::End::World(p) => {
                    o.u8(0);
                    o.u64(0);
                    o.vec3(p);
                }
                crate::joint::End::Body { id, at } => {
                    o.u8(1);
                    o.u64(id);
                    o.vec3(at);
                }
            }
            o.quat(j.frames[k]);
            o.vec3(j.at[k]);
        }
        o.f32(j.length);
        o.vec3(j.axis);
        o.f32(j.strength);
        o.f32(j.load);
        match j.drive {
            crate::joint::Drive::Free => o.u8(0),
            crate::joint::Drive::Elastic { stiffness, damping } => {
                o.u8(1);
                o.f32(stiffness);
                o.f32(damping);
            }
            crate::joint::Drive::Motor { speed, limit } => {
                o.u8(2);
                o.f32(speed);
                o.f32(limit);
            }
        }
    }
    // Falling streams and detached fuel (v17).
    let falling = sorted(w.down.iter().map(|(&p, &v)| (p.to_array(), v)));
    o.len(falling.len());
    for (p, v) in falling {
        o.ivec(IVec3::from_array(p));
        o.u16(v);
    }
    o.len(sim.fire.loose.len());
    for (&(id, x, y, z), &out) in &sim.fire.loose {
        o.u64(id);
        o.ivec(IVec3::new(x, y, z));
        o.u64(out);
    }
    // Rebuilding from a position in cells can move a contact by one
    // floating-point step. Keep the original solver coordinates too.
    o.len(sim.bodies.len());
    for b in &sim.bodies {
        o.vec3(b.position_m());
    }
    let h = fnv(&o.0);
    o.u64(h);
    o.0
}

/// Is this a checkpoint file (as opposed to a text replay)?
pub fn is_checkpoint(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC)
}

/// Read only the header (no world generation): parameters and tick.
pub fn read_header(bytes: &[u8]) -> R<(GenParams, u64)> {
    let (mut i, ver) = open_ver(bytes)?;
    header(&mut i, ver).map(|(p, tick, _)| (p, tick))
}

/// Oldest format version this build still reads (v3 has no pending support
/// searches: it opens with none).
const OLDEST_READ: u32 = 3;

fn open_ver(bytes: &[u8]) -> R<(In<'_>, u32)> {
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
    let mut i = In { b: body, at: MAGIC.len() };
    let ver = i.u32()?;
    if !(OLDEST_READ..=FORMAT_VERSION).contains(&ver) {
        return Err(format!("unsupported save format v{ver} (this build reads v{OLDEST_READ}–v{FORMAT_VERSION}); the file was not changed"));
    }
    Ok((i, ver))
}

fn header(i: &mut In, ver: u32) -> R<(GenParams, u64, Vec<u8>)> {
    let gen_v = i.u32()?;
    // Version 8 only added a scene. Existing scenes generate identical cells.
    if !matches!(gen_v, 7..=crate::gen::GENERATOR_VERSION) {
        return Err(format!("unsupported save: generator v{gen_v}, this build is v{}; the file was not changed", crate::gen::GENERATOR_VERSION));
    }
    let cat_v = i.u32()?;
    // the catalog only grows: an older one is a prefix of this one
    if cat_v == 0 || cat_v > crate::material::CATALOG_VERSION {
        return Err(format!(
            "unsupported save: material catalog v{cat_v}, this build reads v1–v{}; the file was not changed",
            crate::material::CATALOG_VERSION
        ));
    }
    let res = i.i32()?;
    if res != crate::res() {
        return Err(format!(
            "the save was made with {:.1} cm voxels, now {:.1} cm; open it with `--res {res}` (the file was not changed)",
            10.0 / res as f32,
            10.0 / crate::res() as f32
        ));
    }
    let mut p = GenParams { res, seed: i.u32()?, chunks: i.ivec()?, water_level: i.i32()?, trees: i.u8()? != 0, bridge: i.u8()? != 0, ..GenParams::default() };
    p.scene = crate::gen::Scene::from_id(i.u8()?).ok_or("unknown scene kind in save")?;
    // a world from before caves has none
    p.caves = ver >= 15 && i.u8()? != 0;
    if gen_v < 13 && p.scene == crate::gen::Scene::Alpine {
        return Err("the Alpine scene requires generator v13".into());
    }
    if gen_v < 11 && p.scene == crate::gen::Scene::Vale {
        return Err("Silver Vale requires generator v11".into());
    }
    if gen_v < 10 && p.scene == crate::gen::Scene::Wildwood {
        return Err("Wildwood requires generator v10".into());
    }
    if gen_v < 9 && p.scene == crate::gen::Scene::Gorge {
        return Err("Ember Gorge requires generator v9".into());
    }
    if gen_v == 7 && p.scene == crate::gen::Scene::Highlands {
        return Err("highlands require generator v8".into());
    }
    if let crate::gen::Scene::Custom { .. } = p.scene {
        // the generator by key: it may have another slot in this run
        let (key, v) = (i.str()?, i.u32()?);
        p.scene =
            crate::gen::generator_scene(&key).ok_or(format!("the save was made by generator '{key}', which is not registered (the file was not changed)"))?;
        let now = crate::gen::generator(p.scene).map_or(0, |g| g.version());
        if now != v {
            return Err(format!("unsupported save: generator '{key}' v{v}, this build has v{now}; the file was not changed"));
        }
    }
    let tick = i.u64()?;
    if ver >= 8 {
        // every material the save uses must have the same id now
        let n = i.len(3)?;
        for _ in 0..n {
            let (id, key) = (i.u16()?, i.str()?);
            if crate::material::lookup(&key) != Some(id) {
                return Err(format!("the save uses material '{key}' (id {id}), which is not registered with that id; register the same materials in the same order (the file was not changed)"));
            }
        }
    }
    let game_data = if ver >= 9 {
        let n = i.len(1)?;
        i.take(n)?.to_vec()
    } else {
        Vec::new()
    };
    Ok((p, tick, game_data))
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
    let t0 = std::time::Instant::now();
    let mut stages = vec![];
    let mut lap = |name: &'static str, t: &mut std::time::Instant| {
        stages.push((name, t.elapsed().as_secs_f64() * 1e3));
        *t = std::time::Instant::now();
    };
    let mut t = t0;
    let (mut i, ver) = open_ver(bytes)?;
    let (p, tick, game_data) = header(&mut i, ver)?;
    let revision = i.u64()?;
    let next_body = i.u64()?;
    let physics = i.u8()? != 0;
    let support_on_place = i.u8()? != 0;
    // older saves searched on the simulation thread, 12 000 units a tick
    let (support_rev, support_slice) = if ver >= 13 { (i.u8()?, i.u64()?) } else { (1, 12_000) };
    if support_rev > crate::sim::SUPPORT_REV || support_slice == 0 {
        return Err(format!("unsupported support search rule {support_rev} ({support_slice} units a tick); the file was not changed"));
    }
    let n = i.len(8)?;
    let mut ops = Vec::with_capacity(n);
    for _ in 0..n {
        ops.push(i.u64()?);
    }
    let queue = crate::sim::parse_replay(&i.str()?)?;
    let log = crate::sim::parse_replay(&i.str()?)?;
    lap("checks", &mut t);
    // terrain: changed chunks from the file, the rest from the base world or generated
    let changed = i.len(12 + 8 + BRICKS_PER_CHUNK)?;
    let mut from_file = Vec::with_capacity(changed);
    // a landscape goes on past its box: changed land out there is saved too
    let endless = crate::far::FarLand::new(&p).is_some();
    for _ in 0..changed {
        let c = i.ivec()?;
        if !endless && (c.cmplt(IVec3::ZERO).any() || c.cmpge(p.chunks).any()) {
            return Err(format!("chunk {c} in the save lies outside the world"));
        }
        from_file.push((c, get_chunk(&mut i)?));
    }
    lap("changed chunks", &mut t);
    // water
    let mut water = crate::water::Water::new();
    water.total = i.i64()?;
    water.initial = i.i64()?;
    water.sources = i.i64()?;
    water.sinks = i.i64()?;
    let wn = i.len(12 + 4)?;
    for _ in 0..wn {
        let c = i.ivec()?;
        let mut ch = crate::water::WChunk::new();
        let vol = i.rle(ch.vol.len())?;
        ch.wet = vol.iter().filter(|&&v| v > 0).count() as u32;
        ch.vol = vol;
        ch.rev = 1;
        water.chunks.insert(c, ch);
    }
    for k in 0..2 {
        let n = i.len(12)?;
        for _ in 0..n {
            let v = i.ivec()?;
            let set = if k == 0 { &mut water.active } else { &mut water.render_dirty };
            set.insert((v.x, v.y, v.z));
        }
    }
    let pn = i.len(17)?;
    for _ in 0..pn {
        let c = i.ivec()?;
        let a = i.u8()?;
        let v = i.i32()?;
        if a > 1 {
            return Err("corrupt water flow in save".into());
        }
        water.pipes.push(((c.x, c.y, c.z, a), v));
    }
    if !water.pipes.windows(2).all(|p| p[0].0 < p[1].0) {
        return Err("water flows out of order in save".into());
    }
    let fln = i.len(24)?;
    for _ in 0..fln {
        let c = i.ivec()?;
        let f = i.ivec()?;
        water.flow.insert(c, f);
    }

    water.rev = 1;
    let sum: i64 = water.chunks.values().flat_map(|c| c.vol.iter()).map(|&v| v as i64).sum();
    if sum != water.total {
        return Err(format!("water volume in save does not add up ({sum} ≠ {})", water.total));
    }
    // bodies
    let bn = i.len(8)?;
    let mut bodies = Vec::with_capacity(bn);
    for _ in 0..bn {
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
        let revision = i.u64()?;
        let (pos, rot, prev_pos, prev_rot) = (i.vec3()?, i.quat()?, i.vec3()?, i.quat()?);
        let mut b = VoxelBody::from_local(id, dims, &list, pos, rot);
        b.set_shape_revision(revision);
        b.prev_pos = prev_pos;
        b.prev_rot = prev_rot;
        b.linvel = i.vec3()?;
        b.angvel = i.vec3()?;
        b.sleeping = i.u8()? != 0;
        bodies.push(b);
    }
    let mut jobs = vec![];
    if ver >= 4 {
        for _ in 0..i.len(8 + 4 + 4)? {
            let units = i.u64()?;
            let mut lists = [vec![], vec![]];
            for list in &mut lists {
                for _ in 0..i.len(12)? {
                    list.push(i.ivec()?);
                }
            }
            let [removal, placed] = lists;
            jobs.push((removal, placed, units, 0u8));
        }
    }
    if ver >= 5 {
        let n = i.len(66)?;
        for _ in 0..n {
            let f = crate::water::Flight { units: i.u16()?, from: i.vec3()?, vel: i.vec3()?, launch: i.u64()?, land: i.u64()?, src: i.ivec()?, to: i.ivec()? };
            water.flights.push(f);
        }
    }
    if ver >= 6 {
        let n = i.len(12)?;
        if n != bodies.len() {
            return Err("body pattern roots in save do not match the bodies".into());
        }
        for b in bodies.iter_mut() {
            b.pattern = i.ivec()?;
        }
    }
    if ver >= 7 {
        if i.len(1)? != jobs.len() {
            return Err("ready-part flags in save do not match the searches".into());
        }
        for j in jobs.iter_mut() {
            j.3 = i.u8()?;
        }
    }
    let mut fire = vec![];
    if ver >= 10 {
        let n = i.len(20)?;
        for _ in 0..n {
            fire.push((i.ivec()?, i.u64()?));
        }
    }

    let mut stream: Option<(Option<IVec3>, crate::stream::Columns)> = None;
    if ver >= 12 && i.u8()? != 0 {
        let has = i.u8()? != 0;
        let at = i.ivec()?;
        let mut cols = BTreeMap::new();
        for _ in 0..i.len(16)? {
            let (x, z, from, to) = (i.i32()?, i.i32()?, i.i32()?, i.i32()?);
            if from > to || to - from > 1 << 16 {
                return Err("corrupt loaded land in save".into());
            }
            cols.insert((x, z), (from, to));
        }
        stream = Some((has.then_some(at), cols));
    }
    let mut felled: Vec<Option<crate::support::fell::Felled>> = jobs.iter().map(|_| None).collect();
    if ver >= 14 {
        if i.len(5)? != bodies.len() {
            return Err("falls in save do not match the bodies".into());
        }
        for b in bodies.iter_mut() {
            b.still = i.i32()?.max(0) as u32;
            if i.u8()? != 0 {
                let (dir, foot, stump) = (i.vec3()?, i.vec3()?, i.vec3()?.x);
                let (since, down, shed) = (i.u64()?, i.u64()?, i.u16()?);
                if since > tick || down > tick || shed > 1000 {
                    return Err("corrupt fall in save".into());
                }
                b.fall = Some(crate::fall::Fall { dir, foot, stump, since, down, shed });
            }
        }
        if i.len(1)? != jobs.len() {
            return Err("cut trunks in save do not match the searches".into());
        }
        for f in &mut felled {
            if i.u8()? != 0 {
                let dir = i.ivec()?;
                let mut sides = [vec![], vec![]];
                for side in &mut sides {
                    for _ in 0..i.len(12)? {
                        side.push(i.ivec()?);
                    }
                }
                *f = Some(crate::support::fell::Felled { sides, dir });
            }
        }
    }
    let (mut next_joint, mut joints) = (1, vec![]);
    if ver >= 16 {
        next_joint = i.u64()?;
        for _ in 0..i.len(94)? {
            let (id, kind) = (i.u64()?, crate::joint::JointKind::from_u8(i.u8()?).ok_or("unknown joint in save")?);
            let (mut ends, mut frames, mut at) = ([crate::joint::End::World(Vec3::ZERO); 2], [Quat::IDENTITY; 2], [Vec3::ZERO; 2]);
            for k in 0..2 {
                let (tag, body, p) = (i.u8()?, i.u64()?, i.vec3()?);
                ends[k] = match tag {
                    0 => crate::joint::End::World(p),
                    1 if bodies.iter().any(|b| b.id == body) => crate::joint::End::Body { id: body, at: p },
                    _ => return Err("corrupt joint in save".into()),
                };
                frames[k] = i.quat()?;
                at[k] = i.vec3()?;
            }
            let (length, axis, strength) = (i.f32()?, i.vec3()?, i.f32()?);
            use crate::joint::Drive;
            let (load, drive) = if ver >= 17 {
                let load = i.f32()?;
                let drive = match i.u8()? {
                    0 => Drive::Free,
                    1 => Drive::Elastic { stiffness: i.f32()?, damping: i.f32()? },
                    2 => Drive::Motor { speed: i.f32()?, limit: i.f32()? },
                    _ => return Err("unknown joint drive in save".into()),
                };
                (load, drive)
            } else {
                (0.0, Drive::Free)
            };
            if id >= next_joint
                || (support_rev < 10 && (drive != Drive::Free || matches!(kind, crate::joint::JointKind::Slider | crate::joint::JointKind::Spring)))
                || joints.last().is_some_and(|j: &crate::joint::Joint| j.id >= id)
                || !(length.is_finite()
                    && strength.is_finite()
                    && strength >= 0.0
                    && axis.is_normalized()
                    && load.is_finite()
                    && load >= 0.0
                    && drive.valid(kind))
            {
                return Err("corrupt joint in save".into());
            }
            joints.push(crate::joint::Joint { id, kind, ends, frames, length, axis, strength, drive, load, at });
        }
    }
    water.set_rule(support_rev);
    if ver >= 17 {
        for _ in 0..i.len(14)? {
            let p = i.ivec()?;
            let speed = i.u16()?;
            if !water.coupled || speed == 0 || speed > crate::water::MAX_FALL_SPEED || water.vol(p) == 0 || water.down.insert(p, speed).is_some() {
                return Err("invalid falling water in save".into());
            }
        }
    }
    let mut loose = BTreeMap::new();
    if ver >= 17 {
        for _ in 0..i.len(28)? {
            let id = i.u64()?;
            let p = i.ivec()?;
            let end = i.u64()?;
            let valid = bodies.binary_search_by_key(&id, |b| b.id).is_ok_and(|n| {
                let b = &bodies[n];
                let hi = b.pattern.saturating_add(b.dims - IVec3::ONE);
                p.cmpge(crate::fire::block_of(b.pattern)).all() && p.cmple(crate::fire::block_of(hi)).all()
            });
            if support_rev < 10 || !valid || loose.insert((id, p.x, p.y, p.z), end).is_some() {
                return Err("invalid moving fuel in save".into());
            }
        }
    }
    if ver >= 18 {
        if i.len(12)? != bodies.len() {
            return Err("wrong number of solver positions in save".into());
        }
        let cm = crate::body::cell_m();
        for b in &mut bodies {
            let origin = i.vec3()?;
            if !origin.is_finite() || (origin / cm != b.pos && origin != b.pos * cm) {
                return Err("invalid solver position in save".into());
            }
            b.origin_m = origin;
        }
    }
    if i.at != i.b.len() {
        return Err("extra bytes at the end of the save".into());
    }
    lap("water, bodies", &mut t);
    // the terrain last: nothing can fail after the base world gives up its chunks
    let in_file: crate::fasthash::FastSet<IVec3> = from_file.iter().map(|(c, _)| *c).collect();
    let mut fresh: Vec<IVec3> = vec![];
    let mut generated;
    // a stored scene's file holds every chunk: nothing comes from the base
    let mut world = match base.filter(|(_, bp)| same_scene(bp, &p) && p.scene != crate::gen::Scene::Stored) {
        Some((b, _)) => {
            // the base's chunks move over; the ones written since generation
            // are regenerated or come from the file
            let mut w = World::new();
            w.chunks = std::mem::take(&mut b.chunks);
            w.mark_all_dirty();
            // written since generation (revision > 0) and not in the file;
            // one pass over the map, and a full scan only if chunks are missing
            let inside = |c: &IVec3| c.cmpge(IVec3::ZERO).all() && c.cmplt(p.chunks).all();
            let mut need: Vec<IVec3> = w.chunks.iter().filter(|(c, ch)| ch.revision != 0 && inside(c) && !in_file.contains(*c)).map(|(c, _)| *c).collect();
            // loaded land past the box that is as generated serves again
            // where the save has land loaded
            let kept = |c: &IVec3, ch: &crate::world::Chunk| {
                ch.revision == 0
                    && !in_file.contains(c)
                    && stream.as_ref().is_some_and(|(_, cols)| cols.get(&(c.x, c.z)).is_some_and(|&(from, to)| (from..to).contains(&c.y)))
            };
            w.chunks.retain(|c, ch| inside(c) || kept(c, ch));
            let total = p.chunks.x as usize * p.chunks.y as usize * p.chunks.z as usize;
            if w.chunks.len() < total {
                for z in 0..p.chunks.z {
                    for y in 0..p.chunks.y {
                        for x in 0..p.chunks.x {
                            let c = IVec3::new(x, y, z);
                            if !w.chunks.contains_key(&c) && !in_file.contains(&c) {
                                need.push(c);
                            }
                        }
                    }
                }
            }
            need.sort_unstable_by_key(|c| (c.z, c.y, c.x));
            match crate::gen::generate_chunks(&p, &need) {
                Some(chunks) => {
                    generated = chunks.len();
                    for (c, ch) in chunks {
                        w.insert_chunk(c, ch);
                    }
                    fresh.extend(need);
                    w
                }
                None => {
                    let w = crate::gen::generate_world(&p);
                    generated = w.chunks.len();
                    fresh = w.chunks.keys().copied().collect();
                    w
                }
            }
        }
        None => {
            let w = crate::gen::generate_world(&p);
            generated = w.chunks.len();
            fresh = w.chunks.keys().copied().collect();
            w
        }
    };
    for (c, ch) in from_file {
        world.insert_chunk(c, ch);
        fresh.push(c);
    }
    // the rest of the loaded land, generated
    if let Some((_, cols)) = &stream {
        let made = crate::stream::regenerate(&p, cols, |c| world.chunk(c).is_some());
        generated += made.len();
        for (c, ch) in made {
            world.insert_shared_chunk(c, ch);
            fresh.push(c);
        }
    }
    fresh.sort_unstable_by_key(|c| (c.z, c.y, c.x));
    fresh.dedup();
    lap("arazi", &mut t);
    world.revision = revision;
    world.applied_ops = ops.into_iter().collect();
    world.mark_all_dirty();
    bodies.sort_by_key(|b| b.id);
    let mut sim = Sim::with_water(world, water);
    sim.tick = tick;
    sim.next_body = next_body;
    sim.physics = physics;
    sim.support_on_place = support_on_place;
    sim.support_rev = support_rev;
    sim.support_slice = support_slice;
    sim.bodies = bodies;
    sim.joints = joints;
    sim.next_joint = next_joint;
    sim.fire = crate::fire::Fire::from_blocks(fire);
    sim.fire.loose = loose;
    sim.set_terrain(&p);
    if let Some((focus, cols)) = stream {
        sim.restore_stream(focus, cols);
    }
    sim.log = log;
    for c in queue {
        sim.submit_timed(c);
    }
    for ((removal, placed, units, ready), felled) in jobs.into_iter().zip(felled) {
        let publish_at = tick + ready.saturating_sub(1) as u64;
        sim.restore_support_job(crate::sim::SupportRecord { removal, placed, felled, units, ready: ready != 0, publish_at });
    }
    lap("kuyruk", &mut t);
    let info = CheckpointInfo { params: p, tick, changed_chunks: changed, bodies: sim.bodies.len(), bytes: bytes.len(), fresh, generated, stages, game_data };
    Ok((sim, info))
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
    use crate::sim::{Command, TimedCommand};
    use crate::world::EditShape;

    fn params() -> GenParams {
        // no trees: one stood against the slab that falls in `commands`
        GenParams { chunks: IVec3::new(6, 7, 8), trees: false, ..Default::default() }
    }

    /// A stream section: dig a pit next to the water so it flows in, and
    /// cut part of the terrain so a body falls.
    fn commands(p: &GenParams) -> Vec<TimedCommand> {
        let zc = crate::gen::stream_center_z(p, 96.0).round() as i32;
        let wl = p.wl();
        let mut out = vec![];
        let mut op = 1;
        let mut edit = |tick, shape, material| {
            out.push(TimedCommand { tick, seq: 0, cmd: Command::Edit { op_id: op, shape, material } });
            op += 1;
        };
        // channel out of the stream into a pit, opened at tick 20
        edit(20, EditShape::Box { min: IVec3::new(90, wl - 12, zc + 4), max: IVec3::new(100, wl + 4, zc + 40) }, AIR);
        // a stone slab on a thin stalk away from the water; the stalk is cut at tick 40
        let (sx, sz) = (150, 30);
        let g = crate::gen::column(p, sx, sz).0;
        edit(30, EditShape::Box { min: IVec3::new(sx - 5, g + 20, sz - 5), max: IVec3::new(sx + 5, g + 22, sz + 5) }, crate::material::ids::STONE);
        edit(30, EditShape::Box { min: IVec3::new(sx, g, sz), max: IVec3::new(sx + 1, g + 20, sz + 1) }, crate::material::ids::STONE);
        edit(40, EditShape::Box { min: IVec3::new(sx, g + 6, sz), max: IVec3::new(sx + 1, g + 9, sz + 1) }, AIR);
        // one more edit still queued at save time
        edit(400, EditShape::Sphere { center: IVec3::new(60, wl + 2, zc), radius: 4.0 }, AIR);
        out
    }

    fn sim_at(p: &GenParams, ticks: u64) -> Sim {
        let mut sim = Sim::new(crate::gen::generate_world(p));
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
            let (x, y) = (a.world.chunk(*c).unwrap(), b.world.chunk(*c).unwrap());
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

    /// A v3 file (before pending support searches were saved) still opens,
    /// with no search pending.
    #[test]
    fn v3_checkpoint_opens() {
        let p = params();
        // Build the same moving stream under the v3 rules. A v3 file
        // cannot represent the vertical velocity of a falling column.
        let mut sim = Sim::new(crate::gen::generate_world(&p));
        sim.support_rev = 1;
        for command in commands(&p) {
            sim.submit_timed(command);
        }
        for _ in 0..60 {
            sim.step();
        }
        assert!(sim.water.down.is_empty());
        // v3 holds neither pending searches nor water in flight: a moment with none
        for _ in 0..600 {
            if sim.support_jobs().is_empty() && sim.water.flights.is_empty() {
                break;
            }
            sim.step();
        }
        let v4 = write_checkpoint(&sim, &p);
        // v3 = the same layout without the trailing search and flight counts,
        // the body pattern anchors (a count, then 12 bytes a body), the
        // ready flags of the searches (a count, no search) and the burning
        // blocks (v10: a count, no fire), the loaded land (v12: none) and the
        // falls (v14: a count, 5 bytes a body, and no search), the joints
        // (v16: the next id and a count, none), falling streams and
        // loose fuel (v17: two counts, both empty) and solver translations
        // (v18: one count, then 12 bytes per body)
        let tail = 4 + 4 + 4 + 12 * sim.bodies.len() + 4 + 4 + 1 + 4 + 5 * sim.bodies.len() + 4 + 8 + 4 + 8 + 4 + 12 * sim.bodies.len();
        let end = v4.len() - 8;
        assert_eq!(&v4[end - tail..end - tail + 8], &[0; 8], "no search pending, no water in flight");
        assert_eq!(v4[end - tail + 8..end - tail + 12], (sim.bodies.len() as u32).to_le_bytes());
        let mut body = v4[..end - tail].to_vec();
        // and without the caves flag after the scene kind (v15, here none)
        let caves = MAGIC.len() + 4 + 4 + 4 + 4 + 4 + 12 + 4 + 3;
        assert_eq!(body[caves], 0, "no caves");
        body.remove(caves);
        // and without the registered material keys after the tick (v8: a
        // count, here none) and the game's data (v9: a length, here none)
        let keys = MAGIC.len() + 4 + 4 + 4 + 4 + 4 + 12 + 4 + 3 + 8;
        assert_eq!(body[keys..keys + 8], [0; 8], "no registered materials, no game data");
        body.drain(keys..keys + 8);
        // and without the search rule and its units (v13)
        let mut rule = vec![sim.support_rev];
        rule.extend_from_slice(&sim.support_slice.to_le_bytes());
        let at = keys + body[keys..].windows(rule.len()).position(|w| w == rule.as_slice()).expect("search rule in the save");
        body.drain(at..at + rule.len());
        body[MAGIC.len()..MAGIC.len() + 4].copy_from_slice(&3u32.to_le_bytes());
        let h = fnv(&body);
        body.extend_from_slice(&h.to_le_bytes());
        let (back, _) = read_checkpoint(&body).expect("v3 opens");
        assert_eq!(back.digest(), sim.digest());
        assert_eq!(back.support_jobs().len(), 0);
        body.truncate(body.len() - 8);
        body[MAGIC.len()..MAGIC.len() + 4].copy_from_slice(&2u32.to_le_bytes());
        let h = fnv(&body);
        body.extend_from_slice(&h.to_le_bytes());
        let err = read_checkpoint(&body).err().expect("v2 is refused");
        assert!(err.contains("v2"), "{err}");
    }

    /// Save and load give back the same state: same digest, same counts.
    #[test]
    fn a_checkpoint_keeps_the_solver_position_alongside_the_cell_position() {
        use crate::material::ids::STONE;
        let cm = crate::body::cell_m();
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

        let seal = |mut data: Vec<u8>| {
            data.extend_from_slice(&fnv(&data).to_le_bytes());
            data
        };
        let mut data = bytes[..bytes.len() - 8].to_vec();
        let tail = data.len() - 16;
        data[tail + 4..tail + 8].copy_from_slice(&0f32.to_le_bytes());
        let e = read_checkpoint(&seal(data.clone())).err().unwrap();
        assert!(e.contains("solver position"), "{e}");
        data[tail..tail + 4].copy_from_slice(&0u32.to_le_bytes());
        let e = read_checkpoint(&seal(data)).err().unwrap();
        assert!(e.contains("solver positions"), "{e}");

        // Format 17 ended immediately before the saved solver translations.
        sim.support_rev = 14;
        let mut old = write_checkpoint(&sim, &p);
        old.truncate(tail);
        old[MAGIC.len()..MAGIC.len() + 4].copy_from_slice(&17u32.to_le_bytes());
        let (legacy, _) = read_checkpoint(&seal(old)).unwrap();
        assert_eq!(legacy.support_rev, 14);
        assert_eq!(legacy.bodies[0].pos, cells);
        assert_eq!(legacy.bodies[0].position_m(), cells * cm);
        assert_eq!(legacy.digest(), sim.digest());
    }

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
        assert_eq!(back.water.total, sim.water.total);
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
            a.step(); // odd tick: the next one is a water step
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
        assert_eq!(a.water.total, b.water.total);
    }

    /// Save while a body moves and water flows; after 300 more
    /// ticks the body is within 0.1 m of the uninterrupted run.
    #[test]
    fn continuation_with_moving_body() {
        let p = params();
        // falling (no contacts yet), then sliding/resting on the ground (contacts live)
        for save_tick in [46, 75] {
            let mut a = sim_at(&p, save_tick);
            assert!(!a.bodies.is_empty() && !a.bodies[0].sleeping, "a body should be moving at tick {save_tick}");
            assert!(a.bodies[0].solid > 200, "the slab, {} cells", a.bodies[0].solid);
            let (mut b, _) = read_checkpoint(&write_checkpoint(&a, &p)).unwrap();
            assert_eq!(a.digest(), b.digest(), "identical at the load tick");
            let cell = crate::body::cell_m();
            let start = a.bodies[0].com_world();
            let (mut worst, mut same_digest) = (0f32, 0);
            for t in 0..300 {
                a.step();
                b.step();
                for (x, y) in a.bodies.iter().zip(&b.bodies) {
                    worst = worst.max((x.com_world() - y.com_world()).length() * cell);
                }
                if t % 10 == 9 {
                    same_digest += (a.digest() == b.digest()) as u32;
                }
            }
            println!(
                "saved at tick {save_tick}: body moved {:.2} m after the load, worst gap {worst:.5} m, digest equal on {same_digest}/30 samples",
                (a.bodies[0].com_world() - start).length() * cell
            );
            assert!(worst <= 0.1, "gap {worst} m");
            assert_eq!(a.bodies.len(), b.bodies.len());
            for (x, y) in a.bodies.iter().zip(&b.bodies) {
                assert_eq!(x.id, y.id);
            }
            assert_eq!(a.world.content_hash(), b.world.content_hash());
            assert_eq!(a.water.total, b.water.total);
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

    /// An older format, generator or voxel size is explained and the
    /// file is left untouched.
    #[test]
    fn old_versions_are_refused_with_a_reason() {
        let p = params();
        let good = write_checkpoint(&sim_at(&p, 5), &p);
        let reseal = |mut b: Vec<u8>| {
            b.truncate(b.len() - 8);
            let h = fnv(&b);
            b.extend_from_slice(&h.to_le_bytes());
            b
        };
        let at = MAGIC.len();
        let mut fmt = good.clone();
        fmt[at..at + 4].copy_from_slice(&0u32.to_le_bytes());
        let e = read_checkpoint(&reseal(fmt)).err().unwrap();
        assert!(e.contains("format v0"), "{e}");
        let mut gen = good.clone();
        gen[at + 4..at + 8].copy_from_slice(&1u32.to_le_bytes());
        let e = read_checkpoint(&reseal(gen)).err().unwrap();
        assert!(e.contains("generator v1"), "{e}");
        for version in [7u32, 8, 9] {
            let mut previous = good.clone();
            previous[at + 4..at + 8].copy_from_slice(&version.to_le_bytes());
            assert_eq!(read_checkpoint(&reseal(previous)).unwrap().0.digest(), read_checkpoint(&good).unwrap().0.digest());
        }
        let mut res = good.clone();
        res[at + 12..at + 16].copy_from_slice(&4i32.to_le_bytes());
        let e = read_checkpoint(&reseal(res)).err().unwrap();
        assert!(e.contains("--res 4"), "{e}");
        // a text replay is not mistaken for a checkpoint
        assert!(!is_checkpoint(b"# seed 1337 gen-v2 place-support=0 res=1\n"));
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
