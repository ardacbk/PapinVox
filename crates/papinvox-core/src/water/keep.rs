//! The water in a checkpoint. Nodes and edges go in by where they are, so
//! the file does not depend on how the net came about, and a session goes
//! on from it bit for bit.

use super::fall::Lip;
use super::ground::{Gap, Span};
use super::net::{Edge, Node, State, Stay};
use super::{Drop, Held, Sheet, Water};
use crate::fasthash::FastMap;
use crate::save::{In, Out, R};
use glam::IVec3;

const BAD: &str = "corrupt water in save";

pub(crate) fn put(o: &mut Out, w: &Water) {
    for v in [w.nature, w.sources, w.sinks] {
        o.i64(v);
    }
    let nodes = w.net.sorted();
    let place: FastMap<u32, u32> = nodes.iter().enumerate().map(|(i, &n)| (n, i as u32)).collect();
    o.list(&nodes, |o, &n| {
        let n = &w.net.nodes[n as usize];
        for v in [n.col.0, n.col.1, n.span.lo, n.span.hi, n.span.area, n.vol, n.made, n.shown, n.known] {
            o.i32(v);
        }
        for v in [n.span.floor, n.level, n.lain, n.base, n.stay.foot, n.stay.head, n.stay.shut] {
            o.f32(v);
        }
        o.u8(n.state as u8);
        o.u8(u8::from(n.fresh) | u8::from(n.stirred) << 1);
        o.u16(n.calm);
    });
    let once: Vec<_> = w.net.once.iter().collect();
    o.list(&once, |o, &(&(x, z, lo), &(area, floor, base))| {
        [x, z, lo, area].into_iter().for_each(|v| o.i32(v));
        [floor, base].into_iter().for_each(|v| o.f32(v));
    });
    o.list(&w.net.sorted_edges(), |o, &e| {
        let e = &w.net.edges[e as usize];
        o.u32(place[&e.a]);
        o.u32(place[&e.b]);
        o.u8(e.axis as u8);
        o.u8(e.falls as u8);
        for v in [e.gap.sill, e.gap.top, e.q, e.q0] {
            o.i32(v);
        }
        for v in [e.gap.width, e.u, e.u0, e.push, e.weir, e.held] {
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
        let pockets: Vec<_> = h.pockets.iter().collect();
        o.list(&pockets, |o, &(&(x, y, z), &v)| [x, y, z, v].into_iter().for_each(|v| o.i32(v)));
    });
}

pub(crate) fn get(i: &mut In) -> R<Water> {
    let mut w = Water::new();
    (w.nature, w.sources, w.sinks) = (i.i64()?, i.i64()?, i.i64()?);
    let nodes = i.list(68, |i| {
        let col = (i.i32()?, i.i32()?);
        let (lo, hi, area) = (i.i32()?, i.i32()?, i.i32()?);
        let (vol, made, shown, known) = (i.i32()?, i.i32()?, i.i32()?, i.i32()?);
        let (floor, level, lain, base) = (i.f32()?, i.f32()?, i.f32()?, i.f32()?);
        let stay = Stay { foot: i.f32()?, head: i.f32()?, shut: i.f32()? };
        let state = match i.u8()? {
            0 => State::Awake,
            1 => State::Still,
            2 => State::Rim,
            _ => return Err(BAD.into()),
        };
        let marks = i.u8()?;
        let calm = i.u16()?;
        if hi <= lo || !(1..=256).contains(&area) || vol < 0 || !level.is_finite() || !floor.is_finite() {
            return Err(BAD.into());
        }
        let mut n = Node::new(col, Span { lo, hi, area, floor });
        n.stay = stay;
        n.fresh = marks & 1 != 0;
        (n.vol, n.made, n.shown, n.known, n.level, n.lain, n.base, n.state, n.calm) = (vol, made, shown, known, level, lain, base, state, calm);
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
    let once = i.list(24, |i| Ok(((i.i32()?, i.i32()?, i.i32()?), (i.i32()?, i.f32()?, i.f32()?))))?;
    w.net.once = once.into_iter().collect();
    for e in i.list(50, |i| {
        let node = |n: u32| at.get(n as usize).copied().ok_or(BAD);
        let (a, b) = (node(i.u32()?)?, node(i.u32()?)?);
        let axis = usize::from(i.u8()?);
        let falls = i.bool()?;
        let (sill, top, q, q0) = (i.i32()?, i.i32()?, i.i32()?, i.i32()?);
        let (width, u, u0, push, weir, held) = (i.f32()?, i.f32()?, i.f32()?, i.f32()?, i.f32()?, i.f32()?);
        if a == b || axis > 1 || !u.is_finite() || !u0.is_finite() {
            return Err(BAD.into());
        }
        Ok(Edge { a, b, axis, gap: Gap { sill, top, width }, u, q, was: u, felt: f32::NAN, u0, q0, push, weir, held, falls, grip: 0.0, haul: 0.0 })
    })? {
        w.net.join(e);
    }
    let sheets = i.list(86, |i| {
        let lip: Lip = (i.i32()?, i.i32()?, i.u8()?, i.i32()?, i.u8()? as i8);
        Ok((lip, get_sheet(i)?))
    })?;
    w.air.sheets = sheets.into_iter().collect();
    w.air.loose = i.list(74, |i| get_sheet(i).and_then(|s| if s.path.len() < 2 { Err(BAD.into()) } else { Ok(s) }))?;
    w.air.drops = i.list(38, |i| Ok(Drop { pos: i.vec3()?, vel: i.vec3()?, units: i.i32()?, from: i.u64()?, age: i.u16()? }))?;
    w.air.sunk = i.list(12, |i| Ok((i.i32()?, i.i32()?, i.i32()?)))?.into_iter().collect();
    for (id, at, pockets) in i.list(24, |i| Ok((i.u64()?, i.vec3()?, i.list(16, |i| Ok(((i.i32()?, i.i32()?, i.i32()?), i.i32()?)))?)))? {
        w.held.insert(id, Held { at, pockets: pockets.into_iter().collect() });
    }
    w.bodies.recall(&w.net);
    if !w.balanced() {
        return Err(format!("the water in the save does not add up ({} and {})", w.counted(), w.total()));
    }
    Ok(w)
}

fn put_sheet(o: &mut Out, s: &Sheet) {
    o.vec3(s.from);
    o.vec3(s.dir);
    o.vec3(s.vel);
    for v in [s.speed, s.width, s.depth, s.looked] {
        o.f32(v);
    }
    o.u64(s.due);
    o.u16(s.cut);
    o.list(&s.path, |o, &p| o.vec3(p));
    let queue: Vec<i32> = s.queue.iter().copied().collect();
    o.list(&queue, |o, &v| o.i32(v));
    o.list(&s.bricks, |o, b| b.to_array().into_iter().for_each(|v| o.i32(v)));
}

fn get_sheet(i: &mut In) -> Result<Sheet, String> {
    let mut s = Sheet::new(i.vec3()?, i.vec3()?);
    s.vel = i.vec3()?;
    (s.speed, s.width, s.depth, s.looked) = (i.f32()?, i.f32()?, i.f32()?, i.f32()?);
    s.due = i.u64()?;
    s.cut = i.u16()?;
    s.path = i.list(12, In::vec3)?;
    s.queue = i.list(4, In::i32)?.into();
    s.bricks = i.list(12, |i| Ok(IVec3::new(i.i32()?, i.i32()?, i.i32()?)))?;
    Ok(s)
}
