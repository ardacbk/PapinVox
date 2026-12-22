//! Generated land kept on disk, so a second start does not make it again.
//!
//! A world (and the coarse levels over it) is a pure function of its
//! parameters and the program that made it. The caller names both in a
//! key ([`key`]); a file whose key, length or checksums do not match is
//! not used, and the land is made as always. What is read is the same,
//! cell for cell, as what was written (chunk revisions included), so a
//! simulation on it runs as on freshly made land.
//!
//! A file: magic, key, the world's revision, the chunk count, a table of
//! (chunk coordinates, byte length) with its checksum, then each chunk as
//! [`crate::save::chunk_to_bytes`] (checksummed on its own), compressed.

use std::io::{self, Read};
use std::path::{Path, PathBuf};

use glam::IVec3;

use crate::lod::{LevelSpec, Lod};
use crate::save::{chunk_from_bytes, chunk_to_bytes};
use crate::world::{Chunk, World};

const MAGIC: &[u8; 8] = b"PVXLAND2";
const LOD_MAGIC: &[u8; 8] = b"PVXLODS2";

/// A key from its parts (FNV-1a over each in turn, lengths included).
pub fn key(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |b: u8| {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    };
    for p in parts {
        for b in (p.len() as u64).to_le_bytes() {
            mix(b);
        }
        for &b in p.iter() {
            mix(b);
        }
    }
    h
}

fn table_checksum(revision: u64, table: &[u8]) -> u64 {
    key(&[&revision.to_le_bytes(), table])
}

fn level_key(parent: u64, header: &[u8]) -> u64 {
    key(&[&parent.to_le_bytes(), header])
}

/// Run `f` over `items` on all cores, results in order.
fn par<T: Sync, U: Send>(items: &[T], f: impl Fn(&T) -> U + Sync) -> Vec<U> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from).clamp(1, items.len().max(1));
    let part = items.len().div_ceil(threads).max(1);
    let f = &f;
    std::thread::scope(|s| {
        let handles: Vec<_> = items.chunks(part).map(|list| s.spawn(move || list.iter().map(f).collect::<Vec<U>>())).collect();
        handles.into_iter().flat_map(|h| h.join().expect("cache thread")).collect()
    })
}

/// `world`'s chunks as a cache file's bytes under `key`.
pub fn world_bytes(world: &World, key: u64) -> Vec<u8> {
    let mut coords: Vec<IVec3> = world.chunk_coords().copied().collect();
    // the order the generator inserts them in (columns along x, then z)
    coords.sort_unstable_by_key(|c| (c.z, c.x, c.y));
    let blobs = par(&coords, |&c| lz4_flex::block::compress_prepend_size(&chunk_to_bytes(world.chunk(c).expect("listed chunk"))));
    let mut table = Vec::with_capacity(coords.len() * 16);
    for (c, b) in coords.iter().zip(&blobs) {
        for v in [c.x, c.y, c.z] {
            table.extend_from_slice(&v.to_le_bytes());
        }
        table.extend_from_slice(&(b.len() as u32).to_le_bytes());
    }
    let mut out = Vec::with_capacity(36 + table.len() + blobs.iter().map(Vec::len).sum::<usize>());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&key.to_le_bytes());
    out.extend_from_slice(&world.revision.to_le_bytes());
    out.extend_from_slice(&(coords.len() as u32).to_le_bytes());
    out.extend_from_slice(&table_checksum(world.revision, &table).to_le_bytes());
    out.extend_from_slice(&table);
    for b in blobs {
        out.extend_from_slice(&b);
    }
    out
}

/// The world of a cache file's bytes, if they are whole and made under
/// `key`. It is fresh: every brick dirty, as a generated world.
pub fn world_from_bytes(bytes: &[u8], key: u64) -> Option<World> {
    let u64_at = |at: usize| bytes.get(at..at + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
    if bytes.get(..8)? != MAGIC || u64_at(8)? != key {
        return None;
    }
    let revision = u64_at(16)?;
    let n = u32::from_le_bytes(bytes.get(24..28)?.try_into().unwrap()) as usize;
    let sum = u64_at(28)?;
    let table = bytes.get(36..n.checked_mul(16)?.checked_add(36)?)?;
    if table_checksum(revision, table) != sum {
        return None;
    }
    let mut at = 36 + table.len();
    let mut items = Vec::with_capacity(n);
    for e in table.chunks_exact(16) {
        let v = |i: usize| i32::from_le_bytes(e[i * 4..i * 4 + 4].try_into().unwrap());
        let len = v(3) as u32 as usize;
        items.push((IVec3::new(v(0), v(1), v(2)), at..at.checked_add(len)?));
        at += len;
    }
    if at != bytes.len() {
        return None;
    }
    let chunks: Vec<Option<Chunk>> = par(&items, |(_, r)| unpack_chunk(&bytes[r.clone()]));
    let mut w = World::new();
    w.mark_all_dirty();
    w.reserve_chunks(n);
    for ((c, _), ch) in items.iter().zip(chunks) {
        w.insert_chunk(*c, ch?);
    }
    w.revision = revision;
    Some(w)
}

/// A chunk of a cache file: its [`chunk_to_bytes`] form, compressed (LZ4,
/// its length ahead: three to four times smaller).
fn unpack_chunk(b: &[u8]) -> Option<Chunk> {
    let len = u32::from_le_bytes(b.get(..4)?.try_into().unwrap()) as usize;
    // a damaged length must not ask for gigabytes (a chunk is at most 64
    // bricks of 512 cells, a few bytes each)
    if len > 1 << 20 {
        return None;
    }
    let raw = lz4_flex::block::decompress(&b[4..], len).ok()?;
    if raw.len() != len {
        return None;
    }
    chunk_from_bytes(&raw).ok()
}

/// The coarse levels ([`Lod::cells`]) as a cache file's bytes under `key`:
/// per level its window and its cells.
pub fn lod_bytes(levels: &[(LevelSpec, World)], key: u64) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(LOD_MAGIC);
    out.extend_from_slice(&key.to_le_bytes());
    out.extend_from_slice(&(levels.len() as u32).to_le_bytes());
    for (s, cells) in levels {
        let mut head = s.shift.to_le_bytes().to_vec();
        for v in [s.origin.x, s.origin.y, s.origin.z, s.dims.x, s.dims.y, s.dims.z] {
            head.extend_from_slice(&v.to_le_bytes());
        }
        let world = world_bytes(cells, level_key(key, &head));
        out.extend_from_slice(&head);
        out.extend_from_slice(&(world.len() as u64).to_le_bytes());
        out.extend_from_slice(&world);
    }
    out
}

/// The coarse levels of a cache file's bytes, if whole and made under `key`.
pub fn lod_from_bytes(bytes: &[u8], key: u64) -> Option<Lod> {
    if bytes.get(..8)? != LOD_MAGIC || u64::from_le_bytes(bytes.get(8..16)?.try_into().unwrap()) != key {
        return None;
    }
    let n = u32::from_le_bytes(bytes.get(16..20)?.try_into().unwrap()) as usize;
    if n > crate::lod::MAX_LEVELS {
        return None;
    }
    let mut at = 20;
    let mut levels = Vec::with_capacity(n);
    for _ in 0..n {
        let head = bytes.get(at..at + 28)?;
        let v = |i: usize| i32::from_le_bytes(head[4 + i * 4..8 + i * 4].try_into().unwrap());
        let spec =
            LevelSpec { shift: u32::from_le_bytes(head[..4].try_into().unwrap()), origin: IVec3::new(v(0), v(1), v(2)), dims: IVec3::new(v(3), v(4), v(5)) };
        let align = 2 * crate::world::CHUNK;
        // The GPU grid indexes bricks with signed 32-bit arithmetic.
        let bricks = spec.dims / crate::world::BRICK;
        bricks.x.checked_mul(bricks.y)?.checked_mul(bricks.z)?;
        if !(1..=crate::lod::MAX_LEVELS as u32).contains(&spec.shift)
            || spec.dims.min_element() < align
            || spec.dims % align != IVec3::ZERO
            || spec.origin % align != IVec3::ZERO
        {
            return None;
        }
        let len = usize::try_from(u64::from_le_bytes(bytes.get(at + 28..at + 36)?.try_into().unwrap())).ok()?;
        at += 36;
        let mut world = world_from_bytes(bytes.get(at..at.checked_add(len)?)?, level_key(key, head))?;
        let start = spec.origin / crate::world::CHUNK;
        let end = start + spec.dims / crate::world::CHUNK;
        if world.chunk_coords().any(|&c| !c.cmpge(start).all() || !c.cmplt(end).all()) {
            return None;
        }
        at += len;
        // from_levels rebuilds the complete grid, as a fresh level build does.
        world.clear_dirty();
        levels.push((spec, world));
    }
    if at != bytes.len() {
        return None;
    }
    Some(Lod::from_levels(levels))
}

/// A cache folder holding at most `cap` bytes of cache files.
/// Kinds are nonempty ASCII letters, digits, underscores or hyphens.
#[derive(Clone, Debug)]
pub struct Store {
    pub dir: PathBuf,
    pub cap: u64,
}

impl Store {
    fn valid_kind(kind: &str) -> bool {
        !kind.is_empty() && kind.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    }

    fn path(&self, kind: &str, key: u64) -> io::Result<PathBuf> {
        if !Self::valid_kind(kind) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid cache kind"));
        }
        Ok(self.dir.join(format!("papinvox-{kind}-{key:016x}.bin")))
    }

    // PAPINVOX_CACHE may name a directory shared with other programs.
    fn owns(path: &Path) -> bool {
        let Some((name, hex)) = path.file_name().and_then(|s| s.to_str()).and_then(|s| s.strip_suffix(".bin")).and_then(|s| s.rsplit_once('-')) else {
            return false;
        };
        if hex.len() != 16 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return false;
        }
        if let Some(kind) = name.strip_prefix("papinvox-") {
            return Self::valid_kind(kind);
        }
        // Older releases used unprefixed names. Check their signature too.
        let mut magic = [0; 8];
        matches!(name, "world" | "lod") && std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut magic)).is_ok() && &magic == b"PVXLAND1"
    }

    /// The bytes of the file `kind` under `key`, if there is one (it is
    /// marked as just used, so it is the last to go).
    pub fn read(&self, kind: &str, key: u64) -> Option<Vec<u8>> {
        let path = self.path(kind, key).ok()?;
        let file = std::fs::File::open(&path).ok()?;
        let size = file.metadata().ok()?.len();
        if size > self.cap {
            return None;
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(usize::try_from(size).ok()?).ok()?;
        file.take(self.cap.saturating_add(1)).read_to_end(&mut bytes).ok()?;
        if bytes.len() as u64 != size {
            return None;
        }
        if let Ok(f) = std::fs::File::options().write(true).open(&path) {
            let _ = f.set_modified(std::time::SystemTime::now());
        }
        Some(bytes)
    }

    /// Keep `bytes` as the file `kind` under `key`, then remove the least
    /// recently used files until the folder fits in the cap.
    pub fn write(&self, kind: &str, key: u64, bytes: &[u8]) -> std::io::Result<()> {
        if bytes.len() as u64 > self.cap {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "cache entry exceeds size limit"));
        }
        let path = self.path(kind, key)?;
        std::fs::create_dir_all(&self.dir)?;
        crate::save::write_atomic(&path, bytes)?;
        self.trim(&path);
        Ok(())
    }

    /// Remove the oldest files (not `keep`) while the folder is over the cap.
    fn trim(&self, keep: &Path) {
        let Ok(list) = std::fs::read_dir(&self.dir) else { return };
        let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = list
            .flatten()
            .filter_map(|e| {
                let m = e.metadata().ok()?;
                (m.is_file() && Self::owns(&e.path())).then(|| (m.modified().unwrap_or(std::time::UNIX_EPOCH), m.len(), e.path()))
            })
            .collect();
        let mut total: u64 = files.iter().map(|f| f.1).sum();
        files.sort();
        for (_, len, path) in files {
            if total <= self.cap {
                break;
            }
            if path != keep && std::fs::remove_file(&path).is_ok() {
                total -= len;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gen::{generate_world, GenParams};

    /// A world read back is the world written: every chunk, its revision
    /// and the world's; a wrong key, a cut or a changed byte read nothing.
    #[test]
    fn world_round_trip() {
        let p = GenParams::default();
        let w = generate_world(&p);
        let bytes = world_bytes(&w, 7);
        let r = world_from_bytes(&bytes, 7).expect("read back");
        assert_eq!(r.content_hash(), w.content_hash());
        assert_eq!(r.revision, w.revision);
        assert_eq!(r.chunk_coords().count(), w.chunk_coords().count());
        for &c in w.chunk_coords() {
            assert_eq!(chunk_to_bytes(r.chunk(c).unwrap()), chunk_to_bytes(w.chunk(c).unwrap()), "{c}");
        }
        assert!(world_from_bytes(&bytes, 8).is_none());
        let mut changed_revision = bytes.clone();
        changed_revision[16] ^= 1;
        assert!(world_from_bytes(&changed_revision, 7).is_none());
        assert!(world_from_bytes(&bytes[..bytes.len() - 1], 7).is_none());
        let mut bad = bytes.clone();
        let mid = bad.len() / 2;
        bad[mid] ^= 1;
        assert!(world_from_bytes(&bad, 7).is_none());
        // a simulation on it runs the same
        let mut a = crate::sim::Sim::new(w);
        let mut b = crate::sim::Sim::new(r);
        for _ in 0..30 {
            a.step();
            b.step();
        }
        assert_eq!(a.world.content_hash(), b.world.content_hash());
    }

    /// Coarse levels read back are the levels built: cells and GPU form.
    #[test]
    fn lod_round_trip() {
        let p = GenParams::default();
        let w = generate_world(&p);
        let size = p.chunks * crate::world::CHUNK;
        let specs = crate::lod::plan_at(size, None, glam::IVec2::new(size.x / 2, size.z / 2));
        let lod = Lod::build_lending(&w, size, &specs, None, 2, vec![]);
        let bytes = lod_bytes(&lod.cells(), 3);
        let mut r = lod_from_bytes(&bytes, 3).expect("read back");
        assert!(lod_from_bytes(&bytes, 4).is_none());
        for offset in [16, 20, 24, 36, 40, 44] {
            let mut damaged = bytes.clone();
            damaged[offset..offset + 4].fill(0xff);
            assert!(lod_from_bytes(&damaged, 3).is_none());
        }
        let mut shifted = bytes.clone();
        shifted[24] ^= 64;
        assert!(lod_from_bytes(&shifted, 3).is_none());
        assert!(lod_from_bytes(&bytes[..bytes.len() - 3], 3).is_none());
        assert_eq!(r.levels.len(), lod.levels.len());
        for (a, b) in lod.levels.iter().zip(&mut r.levels) {
            assert!(b.world.drain_dirty_bricks().is_empty());
            assert_eq!(a.spec, b.spec);
            assert_eq!(a.world.content_hash(), b.world.content_hash());
            assert_eq!((&a.grid.groups, &a.grid.pool, a.grid.dims), (&b.grid.groups, &b.grid.pool, b.grid.dims));
        }
    }

    /// Files over the cap go, the least recently used first, never the one
    /// just written.
    #[test]
    fn store_keeps_to_its_cap() {
        let dir = std::env::temp_dir().join(format!("papinvox-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let s = Store { dir: dir.clone(), cap: 250 };
        std::fs::create_dir_all(&dir).unwrap();
        let other = dir.join("world-0000000000000001.bin");
        std::fs::write(&other, [7; 300]).unwrap();
        assert!(s.write("../escape", 1, &[0]).is_err());
        s.write("a", 1, &[0; 100]).unwrap();
        assert!(s.write("a", 1, &[0; 251]).is_err());
        assert_eq!(s.read("a", 1).unwrap().len(), 100);
        assert!(Store { dir: dir.clone(), cap: 99 }.read("a", 1).is_none());
        std::thread::sleep(std::time::Duration::from_millis(20));
        s.write("a", 2, &[0; 100]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(s.read("a", 1).is_some());
        std::thread::sleep(std::time::Duration::from_millis(20));
        s.write("a", 3, &[0; 100]).unwrap();
        assert!(s.read("a", 2).is_none(), "the least recently used went");
        assert!(s.read("a", 1).is_some() && s.read("a", 3).is_some());
        assert_eq!(std::fs::read(other).unwrap(), [7; 300]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
