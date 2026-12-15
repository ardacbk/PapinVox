//! Prefabs: a box of cells copied out of the world, turned or mirrored and
//! stamped back in elsewhere with [`crate::sim::Command::Stamp`].
//!
//! Air in a prefab leaves the world as it is (a stamp adds, it does not
//! clear), and water is not copied: water belongs to the water simulation.
//! Prefab files (`.vxp`) store the key of every material they use, so a
//! prefab opens in a game that registered its materials in another order.

use crate::material::{self, ids};
use crate::world::{MaterialId, World, AIR};
use glam::IVec3;

/// A box of cells, x fastest, then y, then z.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prefab {
    pub size: IVec3,
    pub cells: Vec<MaterialId>,
}

const MAGIC: &[u8; 8] = b"PAPINVXP";
const VERSION: u32 = 1;
/// Largest prefab, in cells (a 4 m cube at 2.5 cm).
pub const MAX_CELLS: usize = 160 * 160 * 160;

impl Prefab {
    /// An all-air prefab.
    pub fn new(size: IVec3) -> Self {
        let size = size.max(IVec3::ZERO);
        Self { size, cells: vec![AIR; (size.x * size.y * size.z) as usize] }
    }

    #[inline]
    fn index(&self, p: IVec3) -> usize {
        (p.x + self.size.x * (p.y + self.size.y * p.z)) as usize
    }

    /// The material at a local cell (air outside the box).
    pub fn get(&self, p: IVec3) -> MaterialId {
        if p.cmplt(IVec3::ZERO).any() || p.cmpge(self.size).any() {
            return AIR;
        }
        self.cells[self.index(p)]
    }

    pub fn set(&mut self, p: IVec3, m: MaterialId) {
        if p.cmpge(IVec3::ZERO).all() && p.cmplt(self.size).all() {
            let i = self.index(p);
            self.cells[i] = m;
        }
    }

    /// Fill the intersection of a half-open box with this plan.
    pub fn fill_box(&mut self, min: IVec3, max: IVec3, material: MaterialId) {
        let lo = min.max(IVec3::ZERO);
        let hi = max.min(self.size);
        if lo.cmpge(hi).any() {
            return;
        }
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                let start = self.index(IVec3::new(lo.x, y, z));
                self.cells[start..start + (hi.x - lo.x) as usize].fill(material);
            }
        }
    }

    /// Copy the cells of the half-open box `[min, max)` out of the world
    /// (water and unloaded chunks as air). `None` past [`MAX_CELLS`].
    pub fn extract(world: &World, min: IVec3, max: IVec3) -> Option<Self> {
        let size = (max - min).max(IVec3::ZERO);
        if size.x as usize * size.y as usize * size.z as usize > MAX_CELLS {
            return None;
        }
        let mut p = Self::new(size);
        for z in 0..size.z {
            for y in 0..size.y {
                for x in 0..size.x {
                    let l = IVec3::new(x, y, z);
                    let m = world.material(min + l);
                    if m != ids::WATER {
                        p.set(l, m);
                    }
                }
            }
        }
        Some(p)
    }

    /// The prefab cut down to the box around its non-air cells, and where
    /// that box starts in the old one.
    pub fn trimmed(&self) -> (Self, IVec3) {
        let (mut lo, mut hi) = (self.size, IVec3::ZERO);
        for (i, &m) in self.cells.iter().enumerate() {
            if m != AIR {
                let i = i as i32;
                let p = IVec3::new(i % self.size.x, i / self.size.x % self.size.y, i / (self.size.x * self.size.y));
                lo = lo.min(p);
                hi = hi.max(p + IVec3::ONE);
            }
        }
        if hi.cmple(lo).any() {
            return (Self::new(IVec3::ZERO), IVec3::ZERO);
        }
        let mut out = Self::new(hi - lo);
        for z in 0..out.size.z {
            for y in 0..out.size.y {
                for x in 0..out.size.x {
                    let l = IVec3::new(x, y, z);
                    out.set(l, self.get(lo + l));
                }
            }
        }
        (out, lo)
    }

    /// Turned a quarter turn about the vertical axis (x goes to -z), `turns` times.
    pub fn rotated_y(&self, turns: i32) -> Self {
        let mut cur = self.clone();
        for _ in 0..turns.rem_euclid(4) {
            let s = cur.size;
            let mut out = Self::new(IVec3::new(s.z, s.y, s.x));
            for z in 0..s.z {
                for y in 0..s.y {
                    for x in 0..s.x {
                        // (x, z) -> (z, sx - 1 - x)
                        let mat = match cur.get(IVec3::new(x, y, z)) {
                            ids::BEAM_X => ids::BEAM_Z,
                            ids::BEAM_Z => ids::BEAM_X,
                            m => m,
                        };
                        out.set(IVec3::new(z, y, s.x - 1 - x), mat);
                    }
                }
            }
            cur = out;
        }
        cur
    }

    /// Mirrored along x.
    pub fn mirrored_x(&self) -> Self {
        let mut out = Self::new(self.size);
        for z in 0..self.size.z {
            for y in 0..self.size.y {
                for x in 0..self.size.x {
                    out.set(IVec3::new(self.size.x - 1 - x, y, z), self.get(IVec3::new(x, y, z)));
                }
            }
        }
        out
    }

    /// Number of non-air cells.
    pub fn solid(&self) -> usize {
        self.cells.iter().filter(|&&m| m != AIR).count()
    }

    /// The non-air cells placed with the prefab's minimum corner at `at`,
    /// in (z, y, x) order.
    pub fn cells_at(&self, at: IVec3) -> Vec<(IVec3, MaterialId)> {
        let mut out = Vec::with_capacity(self.solid());
        for z in 0..self.size.z {
            for y in 0..self.size.y {
                for x in 0..self.size.x {
                    let l = IVec3::new(x, y, z);
                    let m = self.cells[self.index(l)];
                    if m != AIR {
                        out.push((at + l, m));
                    }
                }
            }
        }
        out
    }

    /// Non-air spans in exactly the order of cells_at, without allocating
    /// one coordinate per voxel. A span never crosses a row boundary.
    pub(crate) fn spans(&self, at: IVec3) -> Vec<(IVec3, u32, MaterialId)> {
        let mut spans = Vec::new();
        for (i, row) in self.cells.chunks(self.size.x.max(1) as usize).enumerate() {
            let mut x = 0;
            while x < row.len() {
                let start = x;
                let m = row[x];
                x += 1;
                while x < row.len() && row[x] == m {
                    x += 1;
                }
                if m != AIR {
                    let p = IVec3::new(start as i32, i as i32 % self.size.y, i as i32 / self.size.y);
                    spans.push((at + p, (x - start) as u32, m));
                }
            }
        }
        spans
    }

    /// Runs of equal materials in storage order: (count, material).
    pub fn runs(&self) -> Vec<(u32, MaterialId)> {
        let mut out: Vec<(u32, MaterialId)> = vec![];
        for &m in &self.cells {
            match out.last_mut() {
                Some((n, v)) if *v == m => *n += 1,
                _ => out.push((1, m)),
            }
        }
        out
    }

    /// Rebuild from [`Prefab::runs`].
    pub fn from_runs(size: IVec3, runs: &[(u32, MaterialId)]) -> Result<Self, String> {
        let n = size.x.max(0) as usize * size.y.max(0) as usize * size.z.max(0) as usize;
        if n > MAX_CELLS {
            return Err(format!("prefab of {n} cells is larger than {MAX_CELLS}"));
        }
        let mut cells = Vec::with_capacity(n);
        for &(c, m) in runs {
            if cells.len() + c as usize > n {
                return Err("prefab runs overflow its size".into());
            }
            cells.extend(std::iter::repeat_n(m, c as usize));
        }
        if cells.len() != n {
            return Err(format!("prefab runs give {} cells, its size {n}", cells.len()));
        }
        Ok(Self { size, cells })
    }

    /// A `.vxp` file: magic, version, size, the keys of the materials used,
    /// then runs of (count, index into the keys).
    pub fn to_bytes(&self) -> Vec<u8> {
        let runs = self.runs();
        let mut used: Vec<MaterialId> = runs.iter().map(|r| r.1).collect();
        used.sort_unstable();
        used.dedup();
        let mut o = MAGIC.to_vec();
        let u32le = |o: &mut Vec<u8>, v: u32| o.extend_from_slice(&v.to_le_bytes());
        u32le(&mut o, VERSION);
        for v in self.size.to_array() {
            u32le(&mut o, v as u32);
        }
        u32le(&mut o, used.len() as u32);
        for &m in &used {
            let key = material::get(m).map_or_else(|| "air".to_string(), |m| m.key.to_string());
            u32le(&mut o, key.len() as u32);
            o.extend_from_slice(key.as_bytes());
        }
        u32le(&mut o, runs.len() as u32);
        for (n, m) in runs {
            u32le(&mut o, n);
            u32le(&mut o, used.binary_search(&m).unwrap_or(0) as u32);
        }
        o
    }

    /// Read a `.vxp` file; every material key must be known to this build.
    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        struct Reader<'a>(&'a [u8], usize);
        impl Reader<'_> {
            fn take(&mut self, n: usize) -> Result<&[u8], String> {
                let s = self.0.get(self.1..self.1 + n).ok_or("prefab: file ends early")?;
                self.1 += n;
                Ok(s)
            }
            fn u32(&mut self) -> Result<u32, String> {
                Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
            }
        }
        let mut r = Reader(b, 0);
        if r.take(8)? != MAGIC {
            return Err("not a prefab (.vxp) file".into());
        }
        let ver = r.u32()?;
        if ver != VERSION {
            return Err(format!("prefab format v{ver}, this build reads v{VERSION}"));
        }
        let size = IVec3::new(r.u32()? as i32, r.u32()? as i32, r.u32()? as i32);
        let n_keys = r.u32()? as usize;
        let mut ids = Vec::with_capacity(n_keys.min(256));
        for _ in 0..n_keys {
            let len = r.u32()? as usize;
            let key = String::from_utf8(r.take(len)?.to_vec()).map_err(|_| "prefab: material key is not UTF-8")?;
            ids.push(material::lookup(&key).ok_or(format!("prefab uses material '{key}', which this game does not have"))?);
        }
        let n_runs = r.u32()? as usize;
        let mut runs = Vec::with_capacity(n_runs.min(1 << 20));
        for _ in 0..n_runs {
            let n = r.u32()?;
            let k = r.u32()? as usize;
            runs.push((n, *ids.get(k).ok_or("prefab: bad material index")?));
        }
        Self::from_runs(size, &runs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::ids::*;

    fn sample() -> Prefab {
        let mut p = Prefab::new(IVec3::new(3, 2, 4));
        p.set(IVec3::new(0, 0, 0), STONE);
        p.set(IVec3::new(2, 0, 0), LOG);
        p.set(IVec3::new(2, 1, 3), PLANKS);
        p
    }

    #[test]
    fn stamp_spans_match_cell_order() {
        let at = IVec3::new(-11, 0, 27);
        for p in [sample(), sample().rotated_y(1), Prefab::new(IVec3::ZERO)] {
            assert_eq!(p.spans(at), World::cell_runs(&p.cells_at(at)));
        }
    }

    #[test]
    fn beams_rotate_with_their_grain() {
        let mut p = Prefab::new(IVec3::new(12, 1, 1));
        p.fill_box(IVec3::ZERO, p.size, BEAM_X);
        let vertical = p.rotated_y(1);
        assert_eq!(vertical.size, IVec3::new(1, 1, 12));
        assert!(vertical.cells.iter().all(|&m| m == BEAM_Z));
        assert_eq!(vertical.rotated_y(1), p);
        assert_eq!(vertical.mirrored_x(), vertical);
        assert_eq!(Prefab::from_bytes(&vertical.to_bytes()).unwrap(), vertical);
    }

    #[test]
    fn four_quarter_turns_and_two_mirrors_are_the_identity() {
        let p = sample();
        let r = p.rotated_y(1);
        assert_eq!(r.size, IVec3::new(4, 2, 3));
        assert_eq!(r.solid(), 3);
        assert_eq!(r.rotated_y(3), p);
        assert_eq!(p.rotated_y(4), p);
        assert_eq!(p.rotated_y(-1), p.rotated_y(3));
        assert_eq!(p.mirrored_x().mirrored_x(), p);
        assert_eq!(p.mirrored_x().get(IVec3::new(0, 0, 0)), LOG);
        // a quarter turn takes +x to -z
        assert_eq!(r.get(IVec3::new(0, 0, 0)), LOG);
        assert_eq!(r.get(IVec3::new(0, 0, 2)), STONE);
    }

    #[test]
    fn extract_skips_water_and_trims_and_files_round_trip() {
        let mut w = World::with_chunks(IVec3::new(1, 1, 1));
        w.fill_box(IVec3::new(4, 4, 4), IVec3::new(6, 5, 7), BRICK);
        w.fill_box(IVec3::new(8, 4, 4), IVec3::new(9, 5, 5), WATER);
        let p = Prefab::extract(&w, IVec3::new(2, 2, 2), IVec3::new(12, 10, 12)).unwrap();
        assert_eq!(p.size, IVec3::new(10, 8, 10));
        assert_eq!(p.solid(), 6);
        let (t, off) = p.trimmed();
        assert_eq!((t.size, off), (IVec3::new(2, 1, 3), IVec3::new(2, 2, 2)));
        assert_eq!(t.cells_at(IVec3::new(4, 4, 4)).len(), 6);
        assert_eq!(Prefab::from_bytes(&t.to_bytes()).unwrap(), t);
        assert_eq!(Prefab::from_bytes(&sample().to_bytes()).unwrap(), sample());
        assert!(Prefab::from_bytes(b"PAPINVXP").is_err());
        assert!(Prefab::extract(&w, IVec3::ZERO, IVec3::splat(400)).is_none());
        assert!(Prefab::from_runs(IVec3::new(2, 1, 1), &[(3, STONE)]).is_err());
    }
}
