//! What is built, as lumps: the cells of a chunk that hang together, taken
//! for one stiff block, and the faces by which such blocks hold on to one
//! another and to the ground.

use super::section::{Column, Grade, Section};
use crate::bits::{self, Bits};
use crate::material::{self, ids, Strength, MATERIAL_LIMIT};
use crate::world::{brick_slot, cell_index_in_brick, Chunk, MaterialId, BRICK, BRICKS_PER_AXIS, CHUNK};
use crate::VOXEL_M;
use glam::{DVec3, IVec3};
use std::sync::Arc;

/// Cells along a chunk's edge, one bit each in a word.
pub(super) const N: usize = CHUNK as usize;
const _: () = assert!(N == 32, "a row of a chunk is a word");

/// The cells of a chunk: a word for each row along x, by y + 32 z.
pub(super) type Rows = [u32; N * N];

/// What a cubic metre of leaves weighs on the twigs: there is air between
/// them, though their cells are full (the crown of a tree of six metres
/// has 20 to 40 kg of them).
const LEAVES_KG_M3: f32 = 10.0;

/// What a material is to a load.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Part {
    /// It carries nothing and weighs on nothing: air, water.
    Nothing,
    /// It holds.
    Solid,
    /// It holds, but by itself: a pane breaks without its frame.
    Pane,
    /// The ground, wherever it is.
    Ground,
    /// The ground where it lies as it grew, else what somebody laid.
    Rock,
    /// It only lies on what is under it.
    Snow,
    /// It hangs on the nearest branch and catches the wind.
    Leaf,
}

/// What every material is, fetched once for a survey.
pub(super) struct Kinds {
    pub part: Vec<Part>,
    pub grade: Vec<Grade>,
    pub density: Vec<f32>,
    /// Living wood: what it stands in holds its roots.
    pub living: Vec<bool>,
    /// What nothing breaks: ground that holds what is built on it.
    pub firm: Vec<bool>,
    /// Bare logs: a tree as well, if leaves hang on it.
    pub log: Vec<bool>,
}

impl Kinds {
    /// `laid`: rock where the ground is not known to have it is masonry.
    pub fn now(laid: bool) -> Self {
        let strengths = material::strengths();
        let firm = |m: usize| strengths[m].is_some() && !material::toughness(m as MaterialId).is_finite();
        let part = |m: usize| {
            let id = m as MaterialId;
            match id {
                ids::SNOW => Part::Snow,
                ids::DIRT | ids::GRASS | ids::SAND | ids::GRAVEL | ids::MOSS | ids::PATH => Part::Ground,
                ids::STONE if !laid => Part::Ground,
                ids::STONE | ids::SANDSTONE => Part::Rock,
                _ if material::blocks_ray(id) && material::is_foliage(id) => Part::Leaf,
                _ => match strengths[m] {
                    None => Part::Nothing,
                    // (what nothing breaks bears whatever stands on it)
                    Some(_) if firm(m) => Part::Ground,
                    Some(_) if material::fracture(id) == material::Fracture::Shatter => Part::Pane,
                    Some(_) => Part::Solid,
                },
            }
        };
        Self {
            part: (0..MATERIAL_LIMIT).map(part).collect(),
            grade: strengths.iter().map(|s| Grade::of(&s.unwrap_or(Strength::LOOSE))).collect(),
            density: (0..MATERIAL_LIMIT).map(|m| material::density(m as MaterialId)).collect(),
            living: (0..MATERIAL_LIMIT).map(|m| matches!(m as MaterialId, ids::BARK_BIRCH | ids::BARK_PINE | ids::BARK_PLANE)).collect(),
            firm: (0..MATERIAL_LIMIT).map(firm).collect(),
            log: (0..MATERIAL_LIMIT).map(|m| m as MaterialId == ids::LOG).collect(),
        }
    }

    /// The same for something loose: earth and rock are of it like all the
    /// rest, and what only lies on it does not count.
    pub fn loose() -> Self {
        let mut out = Self::now(true);
        for p in &mut out.part {
            *p = match *p {
                Part::Ground | Part::Rock => Part::Solid,
                Part::Snow | Part::Leaf => Part::Nothing,
                p => p,
            };
        }
        out
    }

    pub fn part(&self, m: MaterialId) -> Part {
        self.part.get(m as usize).copied().unwrap_or(Part::Nothing)
    }

    /// Does a tree stand in the chunk?
    pub fn wooded(&self, chunk: &Chunk) -> bool {
        let has = |of: &dyn Fn(MaterialId) -> bool| chunk.kinds().any(|b| bits::any(&b.bits_where(&of)));
        has(&|m| self.living[m as usize]) || (has(&|m| self.log[m as usize]) && has(&|m| self.part(m) == Part::Leaf))
    }

    /// Is there anything in the chunk that a load goes through?
    pub fn built(&self, chunk: &Chunk) -> bool {
        let holds = |m: MaterialId| matches!(self.part(m), Part::Solid | Part::Pane | Part::Rock);
        chunk.kinds().any(|b| bits::any(&b.bits_where(&holds)))
    }
}

/// Cells of a chunk that hang together.
pub(super) struct Lump {
    pub cells: Box<Rows>,
    pub pane: bool,
    pub living: bool,
    pub log: bool,
    /// kg
    pub mass: f64,
    /// Its centre of mass from the chunk's corner, metres.
    pub centre: DVec3,
    /// Cells of each layer across each axis.
    pub layers: [[u16; N]; 3],
}

/// Something that lies or hangs on a lump: the snow on a few columns, the
/// leaves of a brick.
#[derive(Clone, Copy, Debug)]
pub(super) struct Burden {
    /// Its lowest cell, in the chunk.
    pub at: IVec3,
    pub mass: f32,
    pub leaf: bool,
}

/// A chunk looked through.
pub(super) struct Tile {
    pub chunk: Arc<Chunk>,
    pub lumps: Vec<Lump>,
    pub ground: Option<Box<Rows>>,
    pub burden: Vec<Burden>,
    /// Lumps hold on to each other (panes in frames) and to the ground here.
    pub own: Vec<Contact>,
}

/// The other side of a contact.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Side {
    Lump(u16),
    Ground,
}

/// Two lumps that touch across a plane. `a` is on the lower side along the
/// section's axis; one of the two may be the ground.
#[derive(Clone, Debug)]
pub(super) struct Contact {
    pub a: Side,
    pub b: Side,
    /// It is a narrow place inside one of them, not the face between them.
    pub neck: bool,
    /// Only a rag that a crack left on this side of it hangs on it.
    pub rag: bool,
    pub section: Section,
}

fn row(y: usize, z: usize) -> usize {
    y + N * z
}

/// Is cell `c` of the chunk among them?
pub(super) fn has(rows: &Rows, c: IVec3) -> bool {
    rows[row(c.y as usize, c.z as usize)] >> c.x & 1 != 0
}

/// Put the `cells` of the brick in `slot` into rows.
fn note(rows: &mut Rows, slot: usize, cells: &Bits) {
    let at = slot_place(slot);
    for (z, w) in cells.iter().enumerate().filter(|(_, w)| **w != 0) {
        for y in 0..8 {
            rows[row(at.y as usize + y, at.z as usize + z)] |= ((w >> (8 * y) & 0xFF) as u32) << at.x;
        }
    }
}

/// The cells of the brick in `slot` among the rows.
fn bits_in(rows: &Rows, slot: usize) -> Bits {
    let at = slot_place(slot);
    std::array::from_fn(|z| (0..8).fold(0, |w, y| w | u64::from(rows[row(at.y as usize + y, at.z as usize + z)] >> at.x & 0xFF) << (8 * y)))
}

/// Those of the `cells` of a lump that still carry something in its chunk, by
/// the brick.
pub(super) fn carrying<'a>(cells: &'a Rows, chunk: Option<&'a Chunk>) -> impl Iterator<Item = (usize, Bits)> + 'a {
    let left = move |slot: usize| {
        let mine = bits_in(cells, slot);
        let there = if bits::any(&mine) { chunk?.brick(slot).bits_where(&crate::support::carries) } else { return None };
        Some((slot, bits::and(&mine, &there))).filter(|b| bits::any(&b.1))
    };
    (0..(BRICKS_PER_AXIS * BRICKS_PER_AXIS * BRICKS_PER_AXIS) as usize).filter_map(left)
}

/// The same as rows.
pub(super) fn left_of(cells: &Rows, chunk: Option<&Chunk>) -> Box<Rows> {
    let mut left = Box::new([0; N * N]);
    carrying(cells, chunk).for_each(|(slot, cells)| note(&mut left, slot, &cells));
    left
}

/// Take cell `c` of the chunk out.
pub(super) fn take(rows: &mut Rows, c: IVec3) {
    rows[row(c.y as usize, c.z as usize)] &= !(1 << c.x);
}

/// The lowest cell of the brick in `slot`, in the chunk.
pub(super) fn slot_place(slot: usize) -> IVec3 {
    let (s, n) = (slot as i32, BRICKS_PER_AXIS);
    IVec3::new(s % n, s / n % n, s / (n * n)) * BRICK
}

/// The runs of `within` that `seed` touches.
fn spread(seed: u32, within: u32) -> u32 {
    let mut now = seed & within;
    loop {
        let next = (now | now << 1 | now >> 1) & within;
        if next == now {
            return now;
        }
        now = next;
    }
}

/// Take one piece that hangs together out of `left`.
pub(super) fn take_piece(left: &mut Rows) -> Option<Box<Rows>> {
    let first = left.iter().position(|&w| w != 0)?;
    let mut piece = Box::new([0; N * N]);
    let mut open = vec![(first, left[first] & left[first].wrapping_neg())];
    while let Some((i, seed)) = open.pop() {
        let cells = spread(seed, left[i]);
        if cells == 0 {
            continue;
        }
        left[i] &= !cells;
        piece[i] |= cells;
        let (y, z) = (i % N, i / N);
        for (near, next) in [(y > 0, i.wrapping_sub(1)), (y + 1 < N, i + 1), (z > 0, i.wrapping_sub(N)), (z + 1 < N, i + N)] {
            if near && left[next] & cells != 0 {
                open.push((next, cells));
            }
        }
    }
    Some(piece)
}

/// The cells of layer `l` across `axis`: rows by the second of the other two
/// axes, bits by the first (see [`Section`]).
pub(super) fn layer(rows: &Rows, axis: usize, l: usize) -> [u32; N] {
    match axis {
        0 => std::array::from_fn(|z| (0..N).fold(0, |w, y| w | (rows[row(y, z)] >> l & 1) << y)),
        1 => {
            let mut out = [0; N];
            for z in 0..N {
                let mut w = rows[row(l, z)];
                while w != 0 {
                    out[w.trailing_zeros() as usize] |= 1 << z;
                    w &= w - 1;
                }
            }
            out
        }
        _ => std::array::from_fn(|y| rows[row(y, l)]),
    }
}

/// The cell of layer `l` across `axis` at (`u`, `v`) of [`layer`].
pub(super) fn place(axis: usize, l: i32, u: i32, v: i32) -> IVec3 {
    let mut p = IVec3::ZERO;
    p[axis] = l;
    p[(axis + 1) % 3] = u;
    p[(axis + 2) % 3] = v;
    p
}

/// How near a face a crack is looked for: a break runs ragged, so what is
/// parted at a face may be parted a few cells beside it.
pub(super) const RAGGED: usize = 6;
/// And how wide a gap still is a crack.
const GAP: usize = 2;
/// The columns of a section that count when only the teeth of a crack hold.
const TEETH: [u32; 4] = [0x1111_1111, 0, 0, 0];

/// The columns through the first layers of `solid` from a face inwards that a
/// crack goes through.
fn parted(solid: &Rows, axis: usize, from_top: bool) -> [u32; N] {
    let layers: [[u32; N]; RAGGED + GAP + 1] = std::array::from_fn(|k| layer(solid, axis, if from_top { N - 1 - k } else { k }));
    std::array::from_fn(|v| {
        let mut whole = layers[0][v];
        let mut out = 0;
        for k in 1..=RAGGED {
            out |= whole & !layers[k][v] & (layers[k + 1][v] | layers[k + 2][v]);
            whole &= layers[k][v];
        }
        out
    })
}

impl Tile {
    /// The chunk at `at`. `rock`: how high the ground's own rock goes in the
    /// column of bricks at (x, z), cells; None if that is not known.
    pub fn new(chunk: &Arc<Chunk>, at: IVec3, kinds: &Kinds, rock: Option<&dyn Fn(i32, i32) -> i32>) -> Self {
        let corner = at * CHUNK;
        let (mut solid, mut panes, mut ground) = (Box::new([0; N * N]), Box::new([0; N * N]), Box::new([0; N * N]));
        let mut of: Vec<(usize, MaterialId, Bits)> = vec![];
        let mut burden = vec![];
        for slot in 0..crate::world::BRICKS_PER_CHUNK {
            let brick = chunk.brick(slot);
            if *brick == crate::world::Brick::Empty {
                continue;
            }
            let low = slot_place(slot);
            for (m, cells) in bits::kinds(&brick.cells_of(&bits::ALL)) {
                let mut part = kinds.part(m);
                if part == Part::Rock {
                    let c = corner + low;
                    let grown = chunk.revision == 0 || rock.is_some_and(|top| c.y < top(c.x, c.z));
                    part = if grown && rock.is_some() { Part::Ground } else { Part::Solid };
                }
                match part {
                    // (which of the two rock is was just settled)
                    Part::Nothing | Part::Rock => continue,
                    Part::Ground => note(&mut ground, slot, &cells),
                    Part::Solid => note(&mut solid, slot, &cells),
                    Part::Pane => note(&mut panes, slot, &cells),
                    Part::Snow | Part::Leaf => {
                        let count = bits::count(&cells);
                        let density = if part == Part::Leaf { LEAVES_KG_M3 } else { kinds.density[m as usize] };
                        let mass = count as f32 * density * VOXEL_M.powi(3);
                        let middle = bits::cells(cells).nth(count / 2).expect("a cell");
                        let foot = IVec3::new(middle.x, bits::span(&cells).0.y, middle.z);
                        burden.push(Burden { at: low + foot, mass, leaf: part == Part::Leaf });
                    }
                }
                if matches!(part, Part::Solid | Part::Pane) {
                    of.push((slot, m, cells));
                }
            }
        }
        let mut lumps = vec![];
        for (cells, pane) in [(&solid, false), (&panes, true)] {
            let mut left = cells.clone();
            while let Some(piece) = take_piece(&mut left) {
                lumps.push(Lump::new(piece, pane, &of, kinds));
            }
        }
        let ground = ground.iter().any(|&w| w != 0).then_some(ground);
        let mut out = Self { chunk: chunk.clone(), lumps, ground, burden, own: vec![] };
        out.own = out.inside(corner, kinds);
        out
    }

    /// The lump that holds cell `c`.
    pub fn lump_at(&self, c: IVec3) -> Option<u16> {
        self.lumps.iter().position(|l| has(&l.cells, c)).map(|i| i as u16)
    }

    fn material(&self, c: IVec3) -> MaterialId {
        self.chunk.brick(brick_slot(c)).get(cell_index_in_brick(c))
    }

    /// Panes against their frames, and what stands on or in the ground.
    fn inside(&self, corner: IVec3, kinds: &Kinds) -> Vec<Contact> {
        let mut out = vec![];
        let solid: Vec<usize> = (0..self.lumps.len()).filter(|&i| !self.lumps[i].pane).collect();
        let mut meet = |a: Side, b: Side, (ra, rb): (&Rows, &Rows)| {
            for axis in 0..3 {
                // cells of `ra` with one of `rb` after them along the axis
                let mut cols = vec![];
                let mut plane = 0_i64;
                for z in 0..N {
                    for y in 0..N {
                        let w = ra[row(y, z)];
                        let mut hit = match axis {
                            0 => w & rb[row(y, z)] >> 1,
                            1 if y + 1 < N => w & rb[row(y + 1, z)],
                            2 if z + 1 < N => w & rb[row(y, z + 1)],
                            _ => 0,
                        };
                        while hit != 0 {
                            let c = IVec3::new(hit.trailing_zeros() as i32, y as i32, z as i32);
                            hit &= hit - 1;
                            cols.push(self.column(corner, c, c + IVec3::AXES[axis], axis, (a, b), kinds));
                            plane += i64::from((corner + c)[axis] + 1);
                        }
                    }
                }
                if !cols.is_empty() {
                    let plane = (plane as f64 / cols.len() as f64).round() as i32;
                    if let Some(section) = Section::new(axis, plane, &cols) {
                        out.push(Contact { a, b, neck: false, rag: false, section });
                    }
                }
            }
        };
        for (i, l) in self.lumps.iter().enumerate() {
            let me = Side::Lump(i as u16);
            if let Some(g) = &self.ground {
                meet(me, Side::Ground, (&l.cells, g));
                meet(Side::Ground, me, (g, &l.cells));
            }
            for &j in solid.iter().filter(|_| l.pane) {
                meet(me, Side::Lump(j as u16), (&l.cells, &self.lumps[j].cells));
                meet(Side::Lump(j as u16), me, (&self.lumps[j].cells, &l.cells));
            }
        }
        out
    }

    fn column(&self, corner: IVec3, a: IVec3, b: IVec3, axis: usize, sides: (Side, Side), kinds: &Kinds) -> Column {
        let grade = join(kinds, (self.material(a), sides.0), (self.material(b), sides.1)).across(axis);
        let c = corner + a;
        Column { u: c[(axis + 1) % 3], v: c[(axis + 2) % 3], grade }
    }

    /// Where the lumps of this chunk, at `at`, touch those and the ground of
    /// the `next` one along `axis`.
    pub fn across(&self, next: &Tile, at: IVec3, axis: usize, kinds: &Kinds) -> Vec<Contact> {
        if self.lumps.is_empty() && next.lumps.is_empty() {
            return vec![];
        }
        let corner = at * CHUNK;
        let plane = corner[axis] + CHUNK;
        type Face = (Side, [u32; N]);
        let faces = |t: &Tile, l: usize| -> Vec<Face> {
            let lumps = t.lumps.iter().enumerate().filter(|(_, x)| x.layers[axis][l] > 0);
            let mut out: Vec<Face> = lumps.map(|(i, x)| (Side::Lump(i as u16), layer(&x.cells, axis, l))).collect();
            out.extend(t.ground.as_ref().map(|g| (Side::Ground, layer(g, axis, l))));
            out
        };
        let (low, high) = (faces(self, N - 1), faces(next, 0));
        let solid = |t: &Tile| {
            let mut all = [0; N * N];
            t.lumps.iter().for_each(|l| all.iter_mut().zip(l.cells.iter()).for_each(|(a, w)| *a |= w));
            all
        };
        let mut cracks: Option<([u32; N], [u32; N])> = None;
        let mut out = vec![];
        for (a, fa) in &low {
            for (b, fb) in &high {
                if (*a, *b) == (Side::Ground, Side::Ground) || !fa.iter().zip(fb).any(|(a, b)| a & b != 0) {
                    continue;
                }
                let (ca, cb) = cracks.get_or_insert_with(|| (parted(&solid(self), axis, true), parted(&solid(next), axis, false)));
                // (a crack parts a lump from what is on its other side: one
                // that ends before it still holds on here)
                let past = [self.goes_past(*a, axis, true), next.goes_past(*b, axis, false)];
                let whole: [u32; N] = std::array::from_fn(|v| !(if past[0] { ca[v] } else { 0 } | if past[1] { cb[v] } else { 0 }));
                // They are of one piece, so if a crack goes through every
                // column they still hang together by its teeth, by little.
                let teeth = fa.iter().zip(fb).zip(&whole).all(|((a, b), w)| a & b & w == 0);
                let mut hits: [u32; N] = std::array::from_fn(|v| fa[v] & fb[v] & if teeth { TEETH[v % 4] } else { whole[v] });
                if hits == [0; N] {
                    // (a few cells may lie between the teeth. They touch: were
                    // that nothing, tens of tonnes that a crumb joins to the
                    // rest would be a part of nothing that stands, and nobody
                    // would ask whether the crumb bears them)
                    let v = (0..N).find(|&v| fa[v] & fb[v] != 0).expect("they touch");
                    let both = fa[v] & fb[v];
                    hits[v] = both & both.wrapping_neg();
                }
                let mut cols = vec![];
                for (v, mut hit) in hits.into_iter().enumerate() {
                    while hit != 0 {
                        let u = hit.trailing_zeros() as i32;
                        hit &= hit - 1;
                        let (pa, pb) = (place(axis, CHUNK - 1, u, v as i32), place(axis, 0, u, v as i32));
                        let grade = join(kinds, (self.material(pa), *a), (next.material(pb), *b)).across(axis);
                        cols.push(Column { u: u + corner[(axis + 1) % 3], v: v as i32 + corner[(axis + 2) % 3], grade });
                    }
                }
                // a neck further in carries no more than it is thick
                let necks = [self.neck(*a, axis, true, cols.len()), next.neck(*b, axis, false, cols.len())];
                let neck = necks.into_iter().enumerate().filter_map(|(k, n)| Some((n?, k))).min_by_key(|((_, count), _)| *count);
                if let Some(((l, _), k)) = neck {
                    let (t, side, base) = if k == 0 { (self, *a, corner) } else { (next, *b, corner + IVec3::AXES[axis] * CHUNK) };
                    out.extend(t.neck_section(side, l, axis, base, kinds).map(|section| Contact { a: *a, b: *b, neck: true, rag: false, section }));
                } else if let Some(section) = Section::new(axis, plane, &cols) {
                    // (a crack runs ragged beside the face that it parts: what
                    // it leaves on the far side ends there, by most of it)
                    let ends = |past: bool, crack: &[u32; N]| {
                        let all: u32 = fa.iter().zip(fb).map(|(a, b)| (a & b).count_ones()).sum();
                        let cut: u32 = fa.iter().zip(fb).zip(crack).map(|((a, b), c)| (a & b & c).count_ones()).sum();
                        !past && 2 * cut > all
                    };
                    let rag = ends(past[0], ca) || ends(past[1], cb);
                    out.push(Contact { a: *a, b: *b, neck: false, rag, section });
                }
            }
        }
        out
    }

    /// Does this lump go on beyond where a crack beside the face would run?
    fn goes_past(&self, side: Side, axis: usize, top: bool) -> bool {
        let Side::Lump(i) = side else { return true };
        let deep = &self.lumps[i as usize].layers[axis];
        let far = RAGGED + GAP;
        if top { &deep[..N - far] } else { &deep[far..] }.iter().any(|n| *n > 0)
    }

    /// The thinnest layer of a lump between its middle and its face on the
    /// upper (`top`) or lower side, if it is clearly thinner than the
    /// `contact` there: which one, and its cells.
    fn neck(&self, side: Side, axis: usize, top: bool, contact: usize) -> Option<(usize, usize)> {
        let Side::Lump(i) = side else { return None };
        let l = &self.lumps[i as usize];
        let middle = ((l.centre[axis] / f64::from(VOXEL_M)) as usize).min(N - 1);
        let range = if top { middle + 1..N } else { 0..middle };
        let (at, count) = range.map(|k| (k, l.layers[axis][k] as usize)).filter(|n| n.1 > 0).min_by_key(|n| n.1)?;
        (5 * count < 4 * contact).then_some((at, count))
    }

    fn neck_section(&self, side: Side, l: usize, axis: usize, corner: IVec3, kinds: &Kinds) -> Option<Section> {
        let Side::Lump(i) = side else { return None };
        let rows = layer(&self.lumps[i as usize].cells, axis, l);
        let mut cols = vec![];
        for (v, w) in rows.iter().enumerate() {
            for u in (0..N as i32).filter(|u| w >> u & 1 != 0) {
                let c = place(axis, l as i32, u, v as i32);
                let grade = kinds.grade[self.material(c) as usize].across(axis);
                let c = corner + c;
                cols.push(Column { u: c[(axis + 1) % 3], v: c[(axis + 2) % 3], grade });
            }
        }
        Section::new(axis, corner[axis] + l as i32 + 1, &cols)
    }
}

/// What holds two cells together that touch: the weaker of them. What only
/// stands on the ground is pressed on it; roots hold in it, and so does what
/// is built on or into something that nothing breaks.
fn join(kinds: &Kinds, a: (MaterialId, Side), b: (MaterialId, Side)) -> Grade {
    let of = |m: MaterialId| kinds.grade[m as usize];
    let holds = |ground: MaterialId, m: MaterialId| kinds.living[m as usize] || kinds.firm[ground as usize];
    match (a.1, b.1) {
        (Side::Ground, _) if holds(a.0, b.0) => of(b.0),
        (_, Side::Ground) if holds(b.0, a.0) => of(a.0),
        (Side::Ground, _) => of(b.0).on_ground(),
        (_, Side::Ground) => of(a.0).on_ground(),
        _ => of(a.0).with(&of(b.0)),
    }
}

impl Lump {
    fn new(cells: Box<Rows>, pane: bool, of: &[(usize, MaterialId, Bits)], kinds: &Kinds) -> Self {
        let mut layers = [[0_u16; N]; 3];
        for (i, &w) in cells.iter().enumerate().filter(|(_, w)| **w != 0) {
            let n = w.count_ones() as u16;
            layers[1][i % N] += n;
            layers[2][i / N] += n;
            let mut w = w;
            while w != 0 {
                layers[0][w.trailing_zeros() as usize] += 1;
                w &= w - 1;
            }
        }
        let (mut count, mut mass, mut at, mut living, mut log) = (0, 0.0, DVec3::ZERO, 0, 0);
        let cell = f64::from(VOXEL_M);
        for (slot, m, there) in of.iter().filter(|o| (kinds.part[o.1 as usize] == Part::Pane) == pane) {
            let own = bits::and(&bits_in(&cells, *slot), there);
            let n = bits::count(&own);
            if n == 0 {
                continue;
            }
            count += n as u32;
            living += if kinds.living[*m as usize] { n } else { 0 };
            log += if kinds.log[*m as usize] { n } else { 0 };
            let kg = f64::from(kinds.density[*m as usize]) * cell.powi(3);
            mass += kg * n as f64;
            at += kg * (sum(&own).as_dvec3() + (slot_place(*slot).as_dvec3() + 0.5) * n as f64);
        }
        Self { cells, pane, living: 4 * living > count as usize, log: 2 * log > count as usize, mass, centre: at / mass.max(1e-9) * cell, layers }
    }
}

/// The places of the cells, added up.
fn sum(cells: &Bits) -> IVec3 {
    const X: [u64; 3] = [0xAAAA_AAAA_AAAA_AAAA, 0xCCCC_CCCC_CCCC_CCCC, 0xF0F0_F0F0_F0F0_F0F0];
    const Y: [u64; 3] = [0xFF00_FF00_FF00_FF00, 0xFFFF_0000_FFFF_0000, 0xFFFF_FFFF_0000_0000];
    let mut out = IVec3::ZERO;
    for (z, w) in cells.iter().enumerate().filter(|(_, w)| **w != 0) {
        let part = |of: &[u64; 3]| (0..3).map(|k| ((w & of[k]).count_ones() as i32) << k).sum::<i32>();
        out += IVec3::new(part(&X), part(&Y), z as i32 * w.count_ones() as i32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::World;

    fn tile(world: &World, c: IVec3) -> Tile {
        Tile::new(world.shared_chunk(c).unwrap(), c, &Kinds::now(false), None)
    }

    #[test]
    fn a_chunk_falls_into_the_lumps_it_holds() {
        let mut w = World::with_chunks(IVec3::splat(2));
        // a post on the ground, a beam apart from it, and a pane in the beam
        w.fill_box(IVec3::ZERO, IVec3::new(64, 4, 64), ids::DIRT);
        w.fill_box(IVec3::new(4, 4, 4), IVec3::new(8, 32, 8), ids::BRICK);
        w.fill_box(IVec3::new(16, 10, 2), IVec3::new(48, 14, 6), ids::PLANKS);
        let t = tile(&w, IVec3::ZERO);
        assert_eq!(t.lumps.len(), 2);
        let post = t.lumps.iter().find(|l| l.layers[0][5] > 0).unwrap();
        let cell = f64::from(VOXEL_M);
        assert!((post.centre - DVec3::new(6.0, 18.0, 6.0) * cell).length() < 1e-6, "{}", post.centre);
        assert!((post.mass - 1900.0 * 448.0 * cell.powi(3)).abs() < 1e-3);
        assert_eq!((post.layers[0][5], post.layers[1][20], post.layers[2][20]), (4 * 28, 16, 0));
        // it stands on the ground, the beam goes on into the next chunk
        assert_eq!(t.own.len(), 1);
        assert_eq!((t.own[0].a, t.own[0].section.axis, t.own[0].section.plane), (Side::Ground, 1, 4));
        let on = t.across(&tile(&w, IVec3::X), IVec3::ZERO, 0, &Kinds::now(false));
        assert_eq!(on.len(), 1);
        assert!((on[0].section.area - 16.0 * cell * cell).abs() < 1e-9);
    }

    /// Wherever they are: also a single cell, with cracks all round it, joins
    /// what is on the two sides of a face.
    #[test]
    fn what_touches_by_a_crumb_is_joined() {
        let cell = f64::from(VOXEL_M);
        for (y, z) in [(8, 8), (9, 8), (11, 14), (15, 13)] {
            let mut w = World::with_chunks(IVec3::new(2, 1, 1));
            w.fill_box(IVec3::new(0, 8, 8), IVec3::new(64, 16, 16), ids::BRICK);
            // a crack beyond the face that one cell bridges, and one before it
            // that ends behind that cell
            for q in (0..64).map(|i| IVec3::new(32, 8 + i % 8, 8 + i / 8)).filter(|q| (q.y, q.z) != (y, z)) {
                w.set_raw(q, 0);
                w.set_raw(q + IVec3::X, 0);
            }
            w.set_raw(IVec3::new(30, y, z), 0);
            let on = tile(&w, IVec3::ZERO).across(&tile(&w, IVec3::X), IVec3::ZERO, 0, &Kinds::now(false));
            assert_eq!(on.len(), 1, "by the cell at {y}, {z}");
            assert!((on[0].section.area - cell * cell).abs() < 1e-9, "{} cells", on[0].section.area / cell / cell);
        }
    }

    #[test]
    fn a_crack_beside_the_face_parts_what_goes_through_it() {
        let mut w = World::with_chunks(IVec3::new(2, 1, 1));
        w.fill_box(IVec3::new(0, 8, 8), IVec3::new(64, 16, 16), ids::BRICK);
        // ragged, on both sides of the face at 32, through half of it
        for z in 8..16 {
            for y in 8..12 {
                w.set_raw(IVec3::new(29 + (y * 5 + z * 3) % 7, y, z), 0);
            }
        }
        let on = tile(&w, IVec3::ZERO).across(&tile(&w, IVec3::X), IVec3::ZERO, 0, &Kinds::now(false));
        assert_eq!(on.len(), 1);
        let cell = f64::from(VOXEL_M);
        assert!((on[0].section.area - 32.0 * cell * cell).abs() < 1e-9, "{}", on[0].section.area / cell / cell);
        assert!((on[0].section.centre.y - 14.0 * cell).abs() < 1e-9);
    }

    /// What a crack leaves on the far side of a face is no joint of what it
    /// parted. A thin board that lies on it whole is.
    #[test]
    fn a_rag_is_told_from_a_board() {
        let of = |board: bool| {
            let mut w = World::with_chunks(IVec3::new(1, 2, 1));
            w.fill_box(IVec3::new(4, 0, 4), IVec3::new(28, 64, 28), ids::BRICK);
            if board {
                w.fill_box(IVec3::new(4, 0, 4), IVec3::new(28, 28, 28), 0);
            } else {
                // right through, beside the face at 32
                let cols: Vec<_> = (4..28).flat_map(|x| (4..28).map(move |z| (z, x))).collect();
                let gone = crate::strain::section::crack(1, 32, &cols, false, |c| Some(w.material(c)).filter(|m| *m != 0));
                gone.into_iter().for_each(|c| _ = w.set_raw(c, 0));
            }
            let on = tile(&w, IVec3::ZERO).across(&tile(&w, IVec3::Y), IVec3::ZERO, 1, &Kinds::now(false));
            assert!(!on.is_empty());
            on.iter().all(|c| c.rag)
        };
        assert!(of(false) && !of(true));
    }

    #[test]
    fn a_neck_is_what_carries() {
        let mut w = World::with_chunks(IVec3::new(2, 1, 1));
        w.fill_box(IVec3::new(0, 0, 0), IVec3::new(64, 16, 16), ids::BRICK);
        w.fill_box(IVec3::new(20, 4, 0), IVec3::new(22, 16, 16), 0);
        let on = tile(&w, IVec3::ZERO).across(&tile(&w, IVec3::X), IVec3::ZERO, 0, &Kinds::now(false));
        assert_eq!(on.len(), 1);
        let cell = f64::from(VOXEL_M);
        assert!((on[0].section.area - 64.0 * cell * cell).abs() < 1e-9);
        assert!((20..=22).contains(&on[0].section.plane), "{}", on[0].section.plane);
    }
}
