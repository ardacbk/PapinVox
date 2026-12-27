//! The water in a checkpoint. Nodes and edges go in by where they are, so
//! the file does not depend on how the net came about, and a session goes
//! on from it bit for bit.

use super::drain::Drain;
use super::fall::{Lip, Run, Veil, View};
use super::ground::{Gap, Span};
use super::net::{Course, Edge, More, Node, Once, State, Stay};
use super::{Drop, Held, Hit, Sheet, Water};
use crate::fasthash::FastMap;
use crate::physics::WaterForce;
use crate::save::{In, Out, R};
use crate::world::{Patch, PreparedPatches, Told, BRICK};
use glam::{IVec3, Vec2};

const BAD: &str = "corrupt water in save";

pub(crate) fn put(o: &mut Out, w: &Water) {
    for v in [w.nature, w.sources, w.sinks] {
        o.i64(v);
    }
    let nodes = w.net.sorted();
    let place: FastMap<u32, u32> = nodes.iter().enumerate().map(|(i, &n)| (n, i as u32)).collect();
    o.list(&nodes, |o, &n| {
        let n = &w.net.nodes[n as usize];
        for v in [n.col.0, n.col.1, n.span.lo, n.span.hi, n.span.area, n.vol, n.made, n.spare, n.shown, n.known] {
            o.i32(v);
        }
        for v in [n.span.floor, n.level, n.lain, n.base, n.stay().foot, n.stay().head, n.shut] {
            o.f32(v);
        }
        o.u8(n.state as u8);
        o.u8(u8::from(n.fresh) | u8::from(n.stirred) << 1 | u8::from(n.runs) << 2);
        o.u8(n.calm);
        o.u8(n.steady);
    });
    let once: Vec<_> = w.net.once.iter().collect();
    o.list(&once, |o, &(&(x, z, lo), w)| {
        [x, z, lo, w.area, w.made, w.spare].into_iter().for_each(|v| o.i32(v));
        [w.floor, w.base].into_iter().for_each(|v| o.f32(v));
    });
    o.list(&w.net.sorted_edges(), |o, &e| {
        let (e, m, c) = (&w.net.edges[e as usize], w.net.more(e), &w.net.courses[e as usize]);
        o.u32(place[&e.a]);
        o.u32(place[&e.b]);
        o.u8(e.along);
        o.u8(e.falls as u8);
        for v in [e.gap.sill, e.gap.top, e.q, m.q0] {
            o.i32(v);
        }
        for v in [e.gap.width, e.u, m.u0, m.weir, m.held, m.hole, c.u, c.head, c.since] {
            o.f32(v);
        }
    });
    let sheets: Vec<_> = w.air.sheets.iter().collect();
    o.list(&sheets, |o, &(lip, s)| {
        o.i32(lip.0);
        o.i32(lip.1);
        o.u8(lip.2);
        o.i32(lip.3);
        o.u8(lip.4 as u8);
        put_sheet(o, s);
    });
    o.list(&w.air.loose, put_sheet);
    o.list(&w.air.drops, |o, d| {
        o.vec3(d.pos);
        o.vec3(d.vel);
        o.i32(d.units);
        o.u64(d.from);
        o.u16(d.age);
    });
    let sunk: Vec<_> = w.air.sunk.iter().collect();
    o.list(&sunk, |o, &&(x, y, z)| [x, y, z].into_iter().for_each(|v| o.i32(v)));
    let held: Vec<_> = w.held.iter().collect();
    o.list(&held, |o, &(&id, h)| {
        o.u64(id);
        o.vec3(h.at);
        let nooks: Vec<_> = h.stored().collect();
        o.list(&nooks, |o, &(n, v)| [n.x, n.y, n.z, v].into_iter().for_each(|v| o.i32(v)));
    });
    // what the next tick starts with
    let mut forces: Vec<_> = w.bodies.forces.iter().collect();
    forces.sort_unstable_by_key(|f| f.0);
    o.list(&forces, |o, &(&id, f)| {
        o.u64(id);
        put_force(o, f);
    });
    o.list(w.hits(), |o, h| {
        o.u64(h.body);
        o.ivec(h.cell);
    });
    o.list(w.shown.patches(), |o, p| {
        o.ivec(p.brick);
        p.cells.into_iter().for_each(|v| o.u64(v));
        o.u16(p.material);
    });
    o.list(&w.net.drains, |o, d| {
        o.i32(d.sill);
        o.f32(d.room);
        o.list(&d.over, |o, &(c, cells)| {
            o.i32(c.0);
            o.i32(c.1);
            o.f32(cells);
        });
    });
}

pub(crate) fn get(i: &mut In) -> R<Water> {
    let mut w = Water::new();
    (w.nature, w.sources, w.sinks) = (i.i64()?, i.i64()?, i.i64()?);
    let nodes = i.list(72, |i| {
        let col = (i.i32()?, i.i32()?);
        let (lo, hi, area) = (i.i32()?, i.i32()?, i.i32()?);
        let (vol, made, spare, shown, known) = (i.i32()?, i.i32()?, i.i32()?, i.i32()?, i.i32()?);
        let (floor, level, lain, base) = (i.f32()?, i.f32()?, i.f32()?, i.f32()?);
        let stay = Stay { foot: i.f32()?, head: i.f32()?, shut: i.f32()? };
        let state = match i.u8()? {
            0 => State::Awake,
            1 => State::Still,
            2 => State::Rim,
            3 => State::Steady,
            _ => return Err(BAD.into()),
        };
        let marks = i.u8()?;
        let (calm, steady) = if i.format >= 22 { (i.u8()?, i.u8()?) } else { (i.u16()?.min(255) as u8, 0) };
        if hi <= lo || !(1..=256).contains(&area) || vol < 0 || made < 0 || !level.is_finite() || !floor.is_finite() {
            return Err(BAD.into());
        }
        let mut n = Node::new(col, Span { lo, hi, area, floor });
        n.crowd(stay);
        n.fresh = marks & 1 != 0;
        // (also one whose way on has since been shut)
        n.runs = marks & 4 != 0;
        (n.vol, n.made, n.spare, n.shown, n.known) = (vol, made, spare, shown, known);
        (n.level, n.lain, n.base, n.state, n.calm, n.steady) = (level, lain, base, state, calm, steady);
        Ok((n, marks & 2 != 0))
    })?;
    if !nodes.windows(2).all(|n| n[0].0.key() < n[1].0.key()) {
        return Err(BAD.into());
    }
    let mut at = Vec::with_capacity(nodes.len());
    for (node, stirred) in nodes {
        let n = w.net.restore(node);
        at.push(n);
        if stirred {
            w.net.stir(n);
        }
    }
    let once = i.list(32, |i| {
        let key = (i.i32()?, i.i32()?, i.i32()?);
        Ok((key, Once { area: i.i32()?, made: i.i32()?, spare: i.i32()?, floor: i.f32()?, base: i.f32()? }))
    })?;
    w.net.once = once.into_iter().collect();
    for e in i.list(46, |i| {
        let node = |n: u32| at.get(n as usize).copied().ok_or(BAD);
        let (a, b) = (node(i.u32()?)?, node(i.u32()?)?);
        let axis = usize::from(i.u8()?);
        let falls = i.bool()?;
        let (sill, top, q, q0) = (i.i32()?, i.i32()?, i.i32()?, i.i32()?);
        let (width, u, u0) = (i.f32()?, i.f32()?, i.f32()?);
        if i.format < 22 {
            // (what held its current up, which is worked out as it runs now)
            i.f32()?;
        }
        let (weir, held) = (i.f32()?, i.f32()?);
        // (shallow water does not look for it, but goes by it if it is known)
        let hole = if i.format >= 23 { i.f32()? } else { f32::NAN };
        if a == b || axis > 1 || !u.is_finite() || !u0.is_finite() {
            return Err(BAD.into());
        }
        let mut e = Edge::new(a, b, axis, Gap { sill, top, width });
        (e.u, e.q, e.falls) = (u, q, falls);
        let more = More { u0, q0, weir, held, hole, ..More::NONE };
        let course = if i.format >= 22 { Some(Course { u: i.f32()?, head: i.f32()?, since: i.f32()? }) } else { None };
        Ok((e, more, course))
    })? {
        w.net.join(e.0, e.1, e.2);
    }
    let sheets = i.list(86, |i| {
        let lip: Lip = (i.i32()?, i.i32()?, i.u8()?, i.i32()?, i.u8()? as i8);
        Ok((lip, get_sheet(i)?))
    })?;
    w.air.sheets = sheets.into_iter().collect();
    w.air.loose = i.list(72, |i| get_sheet(i).and_then(|s| if s.path.len() < 2 { Err(BAD.into()) } else { Ok(s) }))?;
    w.air.drops = i.list(38, |i| Ok(Drop { pos: i.vec3()?, vel: i.vec3()?, units: i.i32()?, from: i.u64()?, age: i.u16()? }))?;
    w.air.sunk = i.list(12, |i| Ok((i.i32()?, i.i32()?, i.i32()?)))?.into_iter().collect();
    for (id, at, nooks) in i.list(24, |i| Ok((i.u64()?, i.vec3()?, i.list(16, |i| Ok((IVec3::new(i.i32()?, i.i32()?, i.i32()?), i.i32()?)))?)))? {
        w.held.insert(id, Held::of(at, nooks));
    }
    if i.format >= 22 {
        w.bodies.forces = i.list(52, |i| Ok((i.u64()?, get_force(i)?)))?.into_iter().collect();
        w.air.ends.hits = i.list(20, |i| Ok(Hit { body: i.u64()?, cell: i.ivec()? }))?;
        let shown = i.list(78, |i| {
            let brick = i.ivec()?;
            let mut cells = [0; BRICK as usize];
            for v in &mut cells {
                *v = i.u64()?;
            }
            Ok(Patch { brick, cells, material: i.u16()? })
        })?;
        w.shown = PreparedPatches::new(shown, Told::Solid);
    }
    if i.format >= 23 {
        w.net.drains = i.list(12, |i| Ok(Drain { sill: i.i32()?, room: i.f32()?, over: i.list(12, |i| Ok(((i.i32()?, i.i32()?), i.f32()?)))? }))?;
        for d in &w.net.drains {
            let cut = |&(c, cells): &((i32, i32), f32)| {
                let (over, under) = (w.net.find(c, d.sill), w.net.find(c, d.sill - 1));
                let span = |n: Option<u32>| n.map(|n| w.net.nodes[n as usize].span);
                span(over).is_some_and(|s| s.lo == d.sill) && span(under).is_some_and(|s| s.hi == d.sill) && cells.is_finite()
            };
            if !d.room.is_finite() || !d.over.iter().all(cut) || !d.over.windows(2).all(|o| o[0].0 < o[1].0) {
                return Err(BAD.into());
            }
        }
    }
    w.bodies.recall(&w.net);
    if !w.balanced() {
        return Err(format!("the water in the save does not add up ({} and {})", w.counted(), w.total()));
    }
    Ok(w)
}

pub(crate) fn put_force(o: &mut Out, f: &WaterForce) {
    [f.force, f.torque, f.centre].into_iter().for_each(|v| o.vec3(v));
    [f.submerged, f.fraction].into_iter().for_each(|v| o.f32(v));
}

pub(crate) fn get_force(i: &mut In) -> R<WaterForce> {
    let (force, torque, centre) = (i.vec3()?, i.vec3()?, i.vec3()?);
    Ok(WaterForce { force, torque, centre, submerged: i.f32()?, fraction: i.f32()? })
}

fn put_sheet(o: &mut Out, s: &Sheet) {
    o.vec3(s.from);
    o.vec3(s.dir);
    o.vec3(s.vel);
    for v in [s.speed, s.width, s.depth, s.looked.x, s.down, s.looked.y] {
        o.f32(v);
    }
    o.u64(s.due);
    o.u16(s.cut);
    o.list(&s.path, |o, &p| o.vec3(p));
    let queue: Vec<i32> = s.queue.iter().copied().collect();
    o.list(&queue, |o, &v| o.i32(v));
    o.option(s.made, |o, (c, v)| {
        o.f32(v.speed);
        [c.0, c.1, v.axis as i32, v.side, v.off, v.reach, v.sill, v.depth, v.foot, v.units].into_iter().for_each(|v| o.i32(v));
    });
    o.option(s.view.as_ref(), |o, v| match v {
        View::Made => o.bool(true),
        View::Own { speed, depth, lanes, runs } => {
            o.bool(false);
            o.f32(speed.x);
            o.f32(speed.y);
            [*depth, lanes.0, lanes.1].into_iter().for_each(|v| o.i32(v));
            o.list(runs, |o, r| {
                [r.out.0, r.out.1, r.rows.0, r.rows.1].into_iter().for_each(|v| o.i32(v));
                o.bool(r.lands);
            });
        }
    });
}

fn get_sheet(i: &mut In) -> Result<Sheet, String> {
    let mut s = Sheet::new(i.vec3()?, i.vec3()?);
    s.vel = i.vec3()?;
    (s.speed, s.width, s.depth, s.looked.x) = (i.f32()?, i.f32()?, i.f32()?, i.f32()?);
    let down = |i: &mut In| if i.format >= 23 { i.f32() } else { Ok(0.0) };
    (s.down, s.looked.y) = (down(i)?, down(i)?);
    s.due = i.u64()?;
    s.cut = i.u16()?;
    s.path = i.list(12, In::vec3)?;
    s.queue = i.list(4, In::i32)?.into();
    let ints = |i: &mut In, n: usize| (0..n).map(|_| i.i32()).collect::<R<Vec<_>>>();
    s.made = i.option(|i| {
        let speed = i.f32()?;
        let v = ints(i, 10)?;
        // (how long it is says how long it takes to draw)
        if !(0..=1).contains(&v[2]) || v[3].abs() != 1 || !(0..1 << 12).contains(&v[5]) || !(0..1 << 16).contains(&(v[6] - v[8])) {
            return Err(BAD.into());
        }
        Ok(((v[0], v[1]), Veil { axis: v[2] as usize, side: v[3], off: v[4], reach: v[5], sill: v[6], speed, depth: v[7], foot: v[8], units: v[9] }))
    })?;
    s.view = i.option(|i| {
        if i.bool()? {
            return Ok(View::Made);
        }
        let speed = Vec2::new(i.f32()?, down(i)?);
        let v = ints(i, 3)?;
        let runs = i.list(17, |i| {
            let r = ints(i, 4)?;
            if !(0..=r[1]).contains(&r[0]) || r[1] >= 1 << 15 || (s.from.y as i32 - r[2]).abs() >= 1 << 16 {
                return Err(BAD.into());
            }
            Ok(Run { out: (r[0], r[1]), rows: (r[2], r[3]), lands: i.bool()? })
        })?;
        Ok(View::Own { speed, depth: v[0], lanes: (v[1], v[2]), runs })
    })?;
    s.shown = s.view.as_ref().map_or(vec![], |v| s.cells(v));
    Ok(s)
}
