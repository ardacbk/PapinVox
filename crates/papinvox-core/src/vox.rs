//! MagicaVoxel `.vox` files (format v150 and later).
//!
//! [`VoxModel::parse`] reads the first model alone (size, voxels, palette),
//! as the engine's own scenes need. [`VoxScene::parse`] reads the whole
//! file: every model, the scene graph that places them (`nTRN` transforms
//! with their frame-0 translation and rotation, `nGRP` groups, `nSHP`
//! shapes; hidden nodes and layers are left out) and the materials
//! (`MATL`, and the older `MATT`). [`VoxScene::write`] writes one back.
//!
//! File axes are Z-up; the engine is Y-up: file (x, y, z) → engine
//! (x, z, y), as [`VoxModel::engine_dims`] and [`VoxModel::dense`] give
//! them.
//!
//! A file's materials are mapped to the nearest the engine has
//! ([`VoxScene::material_def`]): emission becomes a glowing material
//! ([`MaterialDef::glowing`]), glass a see-through one, light and brittle
//! ([`MaterialDef::glass`]), metal and smooth plastic a polished one
//! ([`MaterialDef::polished`]), metal heavy and hard besides; roughness sets
//! the friction and how blurred the mirror image is. What the file says is
//! kept in [`VoxMaterial`] for a game to use as it likes.

use std::collections::{BTreeMap, HashMap};

use glam::{IVec3, Mat3, Vec3};

use crate::material::MaterialDef;
use crate::prefab::Prefab;
use crate::world::{MaterialId, AIR};

/// One model of a `.vox` file.
#[derive(Clone, Debug, PartialEq)]
pub struct VoxModel {
    /// File axes x, y, z (z up).
    pub size: [u32; 3],
    /// x, y, z, palette index (1..=255; 0 is never stored).
    pub voxels: Vec<[u8; 4]>,
    /// RGBA of palette index i + 1 (the file's convention).
    pub palette: Vec<[u8; 4]>,
}

fn u32le(b: &[u8], at: usize) -> Result<u32, String> {
    b.get(at..at + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap())).ok_or_else(|| "vox: unexpected end of file".to_string())
}

/// The chunks of a file in order (id, content), MAIN's children included.
/// A chunk's id and content.
type Chunk<'a> = ([u8; 4], &'a [u8]);

fn chunks(b: &[u8]) -> Result<Vec<Chunk<'_>>, String> {
    if b.get(..4) != Some(b"VOX ") {
        return Err("vox: not a MagicaVoxel file".into());
    }
    let ver = u32le(b, 4)?;
    if ver < 150 {
        return Err(format!("vox: unsupported version {ver}"));
    }
    let mut out = vec![];
    // chunks: id, content bytes, children bytes; MAIN holds the rest as children
    let mut at = 8;
    while at + 12 <= b.len() {
        let id: [u8; 4] = b[at..at + 4].try_into().unwrap();
        let n = u32le(b, at + 4)? as usize;
        let kids = u32le(b, at + 8)? as usize;
        let body = b.get(at + 12..at + 12 + n).ok_or("vox: chunk runs past the end")?;
        if &id == b"MAIN" {
            at += 12 + n;
            continue;
        }
        out.push((id, body));
        at += 12 + n + kids;
    }
    Ok(out)
}

fn size_of(body: &[u8]) -> Result<[u32; 3], String> {
    Ok([u32le(body, 0)?, u32le(body, 4)?, u32le(body, 8)?])
}

fn voxels_of(body: &[u8], size: [u32; 3]) -> Result<Vec<[u8; 4]>, String> {
    let count = u32le(body, 0)? as usize;
    let raw = body.get(4..4 + 4 * count).ok_or("vox: voxel list runs past its chunk")?;
    let voxels: Vec<[u8; 4]> = raw.chunks_exact(4).map(|v| [v[0], v[1], v[2], v[3]]).collect();
    if let Some(v) = voxels.iter().find(|v| (0..3).any(|k| v[k] as u32 >= size[k])) {
        return Err(format!("vox: voxel {:?} outside the model size {size:?}", &v[..3]));
    }
    Ok(voxels)
}

impl VoxModel {
    /// The first model of a file, with the file's palette.
    pub fn parse(b: &[u8]) -> Result<Self, String> {
        let (mut size, mut voxels, mut palette) = (None, None, None);
        for (id, body) in chunks(b)? {
            match &id {
                b"SIZE" if size.is_none() => size = Some(size_of(body)?),
                b"XYZI" if voxels.is_none() => voxels = Some(body),
                b"RGBA" => palette = Some(body.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect::<Vec<_>>()),
                _ => {}
            }
        }
        let size = size.ok_or("vox: no SIZE chunk")?;
        let voxels = voxels_of(voxels.ok_or("vox: no XYZI chunk")?, size)?;
        Ok(Self { size, voxels, palette: palette.unwrap_or_default() })
    }

    /// Size in engine axes (x, up, z).
    pub fn engine_dims(&self) -> [usize; 3] {
        [self.size[0] as usize, self.size[2] as usize, self.size[1] as usize]
    }

    /// Dense palette indices in engine axes, index x + y·dx + z·dx·dy (0 = empty).
    pub fn dense(&self) -> Vec<u8> {
        let [dx, dy, dz] = self.engine_dims();
        let mut g = vec![0u8; dx * dy * dz];
        for v in &self.voxels {
            let (x, y, z) = (v[0] as usize, v[2] as usize, v[1] as usize);
            g[x + y * dx + z * dx * dy] = v[3];
        }
        g
    }
}

/// What kind of surface a palette entry is (`MATL` `_type`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VoxSurface {
    #[default]
    Diffuse,
    Metal,
    Glass,
    Emit,
    /// MagicaVoxel's blend of metal, glass and plastic.
    Blend,
    /// Cloud or other participating media.
    Media,
}

/// A palette entry's material, as the file gives it (all 0..1 but `ior`
/// and `flux`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoxMaterial {
    pub surface: VoxSurface,
    pub rough: f32,
    pub metal: f32,
    /// Index of refraction (glass), 1 and up.
    pub ior: f32,
    /// Emission strength and its power (MagicaVoxel's `_flux`, 0..4).
    pub emit: f32,
    pub flux: f32,
    /// Transparency (`_trans` or `_alpha`).
    pub trans: f32,
    pub spec: f32,
}

impl Default for VoxMaterial {
    fn default() -> Self {
        Self { surface: VoxSurface::Diffuse, rough: 0.5, metal: 0.0, ior: 1.3, emit: 0.0, flux: 0.0, trans: 0.0, spec: 0.5 }
    }
}

/// A model placed in the scene: its index in [`VoxScene::models`] and the
/// transform of frame 0, rotation then translation, in file axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoxInstance {
    pub model: usize,
    /// Rows of a signed permutation matrix (MagicaVoxel stores only these).
    pub rotation: [[i8; 3]; 3],
    pub translation: IVec3,
}

/// A whole `.vox` file.
#[derive(Clone, Debug, PartialEq)]
pub struct VoxScene {
    pub models: Vec<VoxModel>,
    /// Where the models stand. A file without a scene graph shows each
    /// model once, at the origin.
    pub instances: Vec<VoxInstance>,
    /// RGBA of palette index i + 1 (MagicaVoxel's default when the file has none).
    pub palette: Vec<[u8; 4]>,
    /// Materials by palette index (1..=255); the ones the file leaves out
    /// are [`VoxMaterial::default`].
    pub materials: BTreeMap<u8, VoxMaterial>,
}

/// A dictionary of a scene graph chunk.
type Dict = Vec<(String, String)>;

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn i32(&mut self) -> Result<i32, String> {
        let v = u32le(self.b, self.at)? as i32;
        self.at += 4;
        Ok(v)
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.i32()?;
        let s = self.b.get(self.at..self.at + n.max(0) as usize).ok_or("vox: string runs past its chunk")?;
        self.at += n.max(0) as usize;
        Ok(String::from_utf8_lossy(s).into_owned())
    }
    fn dict(&mut self) -> Result<Dict, String> {
        let n = self.i32()?;
        if !(0..=4096).contains(&n) {
            return Err(format!("vox: a dictionary of {n} entries"));
        }
        (0..n).map(|_| Ok((self.string()?, self.string()?))).collect()
    }
}

fn get<'a>(d: &'a Dict, k: &str) -> Option<&'a str> {
    d.iter().find(|(key, _)| key == k).map(|(_, v)| v.as_str())
}

#[derive(Clone, Debug)]
enum Node {
    Transform { child: i32, hidden: bool, layer: i32, rotation: [[i8; 3]; 3], translation: IVec3 },
    Group { children: Vec<i32>, hidden: bool },
    Shape { models: Vec<usize> },
}

const IDENTITY: [[i8; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

/// MagicaVoxel's rotation byte: bits 0-1 and 2-3 the column of the one
/// non-zero entry of rows 1 and 2 (row 3 takes the column left), bits 4, 5
/// and 6 that the entry of row 1, 2 or 3 is negative.
pub fn decode_rotation(r: u8) -> Result<[[i8; 3]; 3], String> {
    let (a, b) = ((r & 3) as usize, ((r >> 2) & 3) as usize);
    if a > 2 || b > 2 || a == b {
        return Err(format!("vox: rotation {r} is not a rotation"));
    }
    let c = 3 - a - b;
    let mut m = [[0i8; 3]; 3];
    for (row, col) in [a, b, c].into_iter().enumerate() {
        m[row][col] = if r & (1 << (4 + row)) != 0 { -1 } else { 1 };
    }
    Ok(m)
}

/// The rotation byte of a signed permutation matrix ([`decode_rotation`]).
pub fn encode_rotation(m: [[i8; 3]; 3]) -> u8 {
    let col = |row: usize| m[row].iter().position(|&v| v != 0).unwrap_or(row) as u8;
    let mut r = col(0) | (col(1) << 2);
    for (row, entries) in m.iter().enumerate() {
        if entries.iter().any(|&v| v < 0) {
            r |= 1 << (4 + row);
        }
    }
    r
}

fn mul(a: [[i8; 3]; 3], b: [[i8; 3]; 3]) -> [[i8; 3]; 3] {
    let mut m = [[0i8; 3]; 3];
    for (i, row) in m.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    m
}

fn apply(m: [[i8; 3]; 3], v: IVec3) -> IVec3 {
    let r = |i: usize| m[i][0] as i32 * v.x + m[i][1] as i32 * v.y + m[i][2] as i32 * v.z;
    IVec3::new(r(0), r(1), r(2))
}

fn frame0(frames: &[Dict]) -> Option<&Dict> {
    frames.iter().find(|f| get(f, "_f").is_none_or(|v| v.trim() == "0")).or(frames.first())
}

fn parse_material(d: &Dict) -> VoxMaterial {
    let f = |k: &str, default: f32| get(d, k).and_then(|v| v.trim().parse::<f32>().ok()).filter(|v| v.is_finite()).unwrap_or(default);
    let surface = match get(d, "_type").unwrap_or("_diffuse") {
        "_metal" => VoxSurface::Metal,
        "_glass" => VoxSurface::Glass,
        "_emit" => VoxSurface::Emit,
        "_blend" => VoxSurface::Blend,
        "_media" | "_cloud" => VoxSurface::Media,
        _ => VoxSurface::Diffuse,
    };
    let base = VoxMaterial::default();
    VoxMaterial {
        surface,
        rough: f("_rough", base.rough).clamp(0.0, 1.0),
        metal: f("_metal", if surface == VoxSurface::Metal { 1.0 } else { 0.0 }).clamp(0.0, 1.0),
        ior: f("_ior", base.ior - 1.0).max(0.0) + 1.0,
        emit: f("_emit", if surface == VoxSurface::Emit { 1.0 } else { 0.0 }).max(0.0),
        flux: f("_flux", 0.0).max(0.0),
        trans: f("_trans", f("_alpha", if surface == VoxSurface::Glass { 1.0 } else { 0.0 })).clamp(0.0, 1.0),
        spec: f("_sp", f("_spec", base.spec)).clamp(0.0, 1.0),
    }
}

/// The older material chunk: type, weight and a property mask with values.
fn parse_matt(body: &[u8]) -> Result<(u8, VoxMaterial), String> {
    let mut r = Reader { b: body, at: 0 };
    let id = r.i32()?;
    let kind = r.i32()?;
    let weight = f32::from_bits(r.i32()? as u32);
    let props = r.i32()? as u32;
    let mut m = VoxMaterial::default();
    let mut values = vec![];
    for bit in 0..7 {
        if props & (1 << bit) != 0 {
            values.push((bit, f32::from_bits(r.i32()? as u32)));
        }
    }
    match kind {
        1 => {
            m.surface = VoxSurface::Metal;
            m.metal = weight.clamp(0.0, 1.0);
        }
        2 => {
            m.surface = VoxSurface::Glass;
            m.trans = weight.clamp(0.0, 1.0);
        }
        3 => {
            m.surface = VoxSurface::Emit;
            m.emit = weight.max(0.0);
        }
        _ => {}
    }
    for (bit, v) in values {
        match bit {
            1 => m.rough = v.clamp(0.0, 1.0),
            2 => m.spec = v.clamp(0.0, 1.0),
            3 => m.ior = v.max(0.0) + 1.0,
            5 => m.flux = v.max(0.0),
            _ => {}
        }
    }
    Ok((id.clamp(0, 255) as u8, m))
}

/// MagicaVoxel's default palette, for files without an RGBA chunk.
fn default_palette() -> Vec<[u8; 4]> {
    // its 6×6×6 colour cube (from white down), then ramps of red, green,
    // blue and grey; the order MagicaVoxel uses
    let mut p = vec![];
    let steps = [255u8, 204, 153, 102, 51, 0];
    for r in steps {
        for g in steps {
            for b in steps {
                p.push([r, g, b, 255]);
            }
        }
    }
    p.pop(); // the cube's black is left to the ramps
    let ramp = [238u8, 221, 187, 170, 136, 119, 85, 68, 34, 17];
    for k in 0..3 {
        for v in ramp {
            let mut c = [0, 0, 0, 255];
            c[k] = v;
            p.push(c);
        }
    }
    for v in ramp {
        p.push([v, v, v, 255]);
    }
    p.truncate(255);
    p.push([0, 0, 0, 255]);
    p
}

impl VoxScene {
    /// Read a whole file.
    pub fn parse(b: &[u8]) -> Result<Self, String> {
        let mut models: Vec<VoxModel> = vec![];
        let mut size = None;
        let mut palette = None;
        let mut materials = BTreeMap::new();
        let mut nodes: HashMap<i32, Node> = HashMap::new();
        let mut hidden_layers = vec![];
        for (id, body) in chunks(b)? {
            let mut r = Reader { b: body, at: 0 };
            match &id {
                b"SIZE" => size = Some(size_of(body)?),
                b"XYZI" => {
                    let s = size.take().ok_or("vox: XYZI without a SIZE before it")?;
                    models.push(VoxModel { size: s, voxels: voxels_of(body, s)?, palette: vec![] });
                }
                b"RGBA" => palette = Some(body.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect::<Vec<_>>()),
                b"nTRN" => {
                    let id = r.i32()?;
                    let attrs = r.dict()?;
                    let child = r.i32()?;
                    let _reserved = r.i32()?;
                    let layer = r.i32()?;
                    let n = r.i32()?;
                    if !(0..=65536).contains(&n) {
                        return Err(format!("vox: transform {id} with {n} frames"));
                    }
                    let frames: Vec<Dict> = (0..n).map(|_| r.dict()).collect::<Result<_, _>>()?;
                    let f = frame0(&frames);
                    let rotation = match f.and_then(|f| get(f, "_r")) {
                        Some(v) => decode_rotation(v.trim().parse::<u8>().map_err(|_| format!("vox: rotation '{v}'"))?)?,
                        None => IDENTITY,
                    };
                    let translation = match f.and_then(|f| get(f, "_t")) {
                        Some(v) => {
                            let p: Vec<i32> =
                                v.split_whitespace().map(|s| s.parse::<i32>()).collect::<Result<_, _>>().map_err(|_| format!("vox: translation '{v}'"))?;
                            IVec3::new(*p.first().unwrap_or(&0), *p.get(1).unwrap_or(&0), *p.get(2).unwrap_or(&0))
                        }
                        None => IVec3::ZERO,
                    };
                    nodes.insert(id, Node::Transform { child, hidden: get(&attrs, "_hidden") == Some("1"), layer, rotation, translation });
                }
                b"nGRP" => {
                    let id = r.i32()?;
                    let attrs = r.dict()?;
                    let n = r.i32()?;
                    if !(0..=1 << 20).contains(&n) {
                        return Err(format!("vox: group {id} with {n} children"));
                    }
                    let children = (0..n).map(|_| r.i32()).collect::<Result<_, _>>()?;
                    nodes.insert(id, Node::Group { children, hidden: get(&attrs, "_hidden") == Some("1") });
                }
                b"nSHP" => {
                    let id = r.i32()?;
                    let _attrs = r.dict()?;
                    let n = r.i32()?;
                    if !(0..=65536).contains(&n) {
                        return Err(format!("vox: shape {id} with {n} models"));
                    }
                    let mut list = vec![];
                    for _ in 0..n {
                        let m = r.i32()?;
                        let frame = r.dict()?;
                        list.push((m, frame));
                    }
                    // frame 0's model (a file without animation has one)
                    let pick = list.iter().find(|(_, f)| get(f, "_f").is_none_or(|v| v.trim() == "0")).or(list.first());
                    nodes.insert(id, Node::Shape { models: pick.map(|(m, _)| *m as usize).into_iter().collect() });
                }
                b"LAYR" => {
                    let id = r.i32()?;
                    let attrs = r.dict()?;
                    if get(&attrs, "_hidden") == Some("1") {
                        hidden_layers.push(id);
                    }
                }
                b"MATL" => {
                    let id = r.i32()?;
                    let attrs = r.dict()?;
                    if (1..=255).contains(&id) {
                        materials.insert(id as u8, parse_material(&attrs));
                    }
                }
                b"MATT" => {
                    let (i, m) = parse_matt(body)?;
                    if i > 0 {
                        materials.entry(i).or_insert(m);
                    }
                }
                _ => {}
            }
        }
        if models.is_empty() {
            return Err("vox: no model in the file".into());
        }
        let palette = palette.unwrap_or_else(default_palette);
        for m in &mut models {
            m.palette = palette.clone();
        }
        let mut instances = vec![];
        if nodes.is_empty() {
            instances = (0..models.len()).map(|model| VoxInstance { model, rotation: IDENTITY, translation: IVec3::ZERO }).collect();
        } else {
            let mut stack = vec![(0i32, IDENTITY, IVec3::ZERO, 0usize)];
            while let Some((id, rot, at, depth)) = stack.pop() {
                if depth > 256 {
                    return Err("vox: the scene graph nests too deep (or loops)".into());
                }
                match nodes.get(&id) {
                    Some(Node::Transform { child, hidden, layer, rotation, translation }) => {
                        if *hidden || hidden_layers.contains(layer) {
                            continue;
                        }
                        stack.push((*child, mul(rot, *rotation), at + apply(rot, *translation), depth + 1));
                    }
                    Some(Node::Group { children, hidden }) => {
                        if !*hidden {
                            // reversed so they come out in file order
                            stack.extend(children.iter().rev().map(|&c| (c, rot, at, depth + 1)));
                        }
                    }
                    Some(Node::Shape { models: list }) => {
                        for &model in list {
                            if model >= models.len() {
                                return Err(format!("vox: shape {id} names model {model} of {}", models.len()));
                            }
                            instances.push(VoxInstance { model, rotation: rot, translation: at });
                        }
                    }
                    None => return Err(format!("vox: the scene graph names node {id}, which is not in the file")),
                }
            }
        }
        Ok(Self { models, instances, palette, materials })
    }

    /// Every placed voxel in file axes: position (the cell holding the
    /// voxel's centre once placed) and palette index. Where instances
    /// overlap, the later one wins.
    pub fn voxels(&self) -> Vec<(IVec3, u8)> {
        let mut out: HashMap<IVec3, u8> = HashMap::new();
        let mut order = vec![];
        for inst in &self.instances {
            let m = &self.models[inst.model];
            let half = Vec3::new(m.size[0] as f32, m.size[1] as f32, m.size[2] as f32) * 0.5;
            let rot = Mat3::from_cols_array_2d(&inst.rotation.map(|r| r.map(f32::from))).transpose();
            for v in &m.voxels {
                // MagicaVoxel turns a model about its centre
                let local = Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32) + 0.5 - half;
                let p = (rot * local + inst.translation.as_vec3()).floor().as_ivec3();
                if out.insert(p, v[3]).is_none() {
                    order.push(p);
                }
            }
        }
        order.into_iter().map(|p| (p, out[&p])).collect()
    }

    /// The scene as a prefab in engine axes, each voxel `scale`³ cells,
    /// palette index i getting `material(i)` (AIR leaves it out); the
    /// lowest corner of the scene goes to the prefab's origin. Refused
    /// past [`crate::prefab::MAX_CELLS`] (models placed far apart make a
    /// large box).
    pub fn to_prefab(&self, scale: i32, material: impl Fn(u8) -> MaterialId) -> Result<Prefab, String> {
        let scale = scale.clamp(1, 64);
        let cells: Vec<(IVec3, MaterialId)> =
            self.voxels().into_iter().map(|(p, i)| (IVec3::new(p.x, p.z, p.y), material(i))).filter(|&(_, m)| m != AIR).collect();
        if cells.is_empty() {
            return Ok(Prefab::new(IVec3::ONE));
        }
        let lo = cells.iter().fold(IVec3::MAX, |a, c| a.min(c.0));
        let hi = cells.iter().fold(IVec3::MIN, |a, c| a.max(c.0));
        let span = (hi.as_i64vec3() - lo.as_i64vec3() + 1) * scale as i64;
        if span.x * span.y * span.z > crate::prefab::MAX_CELLS as i64 {
            return Err(format!("vox: the scene is {} × {} × {} cells, more than a prefab holds", span.x, span.y, span.z));
        }
        let mut p = Prefab::new(span.as_ivec3());
        for (at, m) in cells {
            let base = (at - lo) * scale;
            for z in 0..scale {
                for y in 0..scale {
                    for x in 0..scale {
                        p.set(base + IVec3::new(x, y, z), m);
                    }
                }
            }
        }
        Ok(p)
    }

    /// Everything a game needs to place the scene: registers a material
    /// for every palette index the models use ([`VoxScene::material_def`],
    /// keys `<prefix>_<index>`), builds the prefab of them
    /// ([`VoxScene::to_prefab`]) and returns it with the appearance recipes
    /// of those materials ([`VoxScene::look`]). Call it at start-up, before
    /// the renderer is made, like [`crate::material::register`].
    pub fn import(&self, prefix: &str, scale: i32) -> Result<(Prefab, String), String> {
        // the prefab first, holding palette indices: a scene too large is
        // refused before anything is registered
        let mut prefab = self.to_prefab(scale, MaterialId::from)?;
        let mut ids = [AIR; 256];
        let mut looks = String::new();
        for i in self.used_indices() {
            ids[i as usize] = crate::material::register(self.material_def(prefix, i))?;
            looks.push_str(&self.look(prefix, i));
        }
        for c in &mut prefab.cells {
            *c = ids[*c as usize];
        }
        Ok((prefab, looks))
    }

    /// The palette colour of index `i` (1..=255), sRGB 0..1.
    pub fn color(&self, i: u8) -> [f32; 3] {
        let c = self.palette.get((i as usize).wrapping_sub(1)).copied().unwrap_or([255, 0, 255, 255]);
        [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]
    }

    /// The material of palette index `i`.
    pub fn material(&self, i: u8) -> VoxMaterial {
        self.materials.get(&i).copied().unwrap_or_default()
    }

    /// The palette indices the placed voxels use, in order.
    pub fn used_indices(&self) -> Vec<u8> {
        let mut seen = [false; 256];
        for m in &self.models {
            for v in &m.voxels {
                seen[v[3] as usize] = true;
            }
        }
        (1..=255u8).filter(|&i| seen[i as usize]).collect()
    }

    /// A game material for palette index `i` (register it with
    /// [`crate::material::register`]), keyed `<prefix>_<i>`: its colour,
    /// and the engine's nearest to the file's material (see the module
    /// documentation).
    pub fn material_def(&self, prefix: &str, i: u8) -> MaterialDef {
        let c = self.color(i);
        let m = self.material(i);
        let mut d = MaterialDef::new(&format!("{prefix}_{i}"), c);
        d.name = format!("{prefix} {i}");
        let (density, hardness) = match m.surface {
            VoxSurface::Metal => (2700.0 + 5100.0 * m.metal, 0.6 + 0.35 * m.metal),
            VoxSurface::Glass => (2500.0, 0.1),
            VoxSurface::Blend => (2500.0 + 2000.0 * m.metal, 0.4 + 0.3 * m.metal),
            VoxSurface::Media => (300.0, 0.0),
            VoxSurface::Emit | VoxSurface::Diffuse => (1800.0, 0.45),
        };
        d.density = density;
        d.hardness = hardness;
        match m.surface {
            VoxSurface::Media => d.foliage = true,
            // (the file says how much of the light goes through, we keep its
            // colour in what is left after 5 cm)
            VoxSurface::Glass => d = d.glass(c.map(|v| (0.35 + 0.65 * v) * (0.4 + 0.6 * m.trans)), m.rough),
            VoxSurface::Metal => d = d.polished(m.rough, true),
            VoxSurface::Blend if m.rough < 0.5 => d = d.polished(m.rough, m.metal > 0.5),
            _ => {}
        }
        // rough surfaces grip, polished ones slide
        d.friction = 0.3 + 0.6 * m.rough;
        if m.emit > 0.0 && m.surface == VoxSurface::Emit {
            // linear radiance; MagicaVoxel's flux is a power of ten-ish boost
            let lin = c.map(|v| v * v);
            let k = 4.0 * m.emit * (1.0 + m.flux);
            d = d.glowing(lin.map(|v| v * k));
        }
        d
    }

    /// An appearance recipe for the material [`VoxScene::material_def`]
    /// made of index `i` (add it to `Config::extra_looks`): glass paler,
    /// emission bright, the rest in the file's plain colour.
    pub fn look(&self, prefix: &str, i: u8) -> String {
        let m = self.material(i);
        let key = format!("{prefix}_{i}");
        // `{:.2}` keeps the numbers plain decimals the recipe language reads
        let body = match m.surface {
            VoxSurface::Glass => format!("albedo = mix(base, vec3(1), {:.2})", 0.35 * m.trans),
            VoxSurface::Emit => format!("emission = base * {:.2}", m.emit * (1.0 + m.flux)),
            _ => "albedo = base".into(),
        };
        format!("look {key} {{\n    {body}\n}}\n")
    }

    /// Write the scene as a `.vox` file (version 150): its models, the
    /// scene graph (a root transform, a group, a transform and a shape per
    /// instance), the palette and the materials.
    pub fn write(&self) -> Vec<u8> {
        fn chunk(out: &mut Vec<u8>, id: &[u8; 4], body: &[u8]) {
            out.extend(id);
            out.extend((body.len() as u32).to_le_bytes());
            out.extend(0u32.to_le_bytes());
            out.extend(body);
        }
        fn put_str(b: &mut Vec<u8>, s: &str) {
            b.extend((s.len() as i32).to_le_bytes());
            b.extend(s.as_bytes());
        }
        fn put_dict(b: &mut Vec<u8>, d: &[(&str, String)]) {
            b.extend((d.len() as i32).to_le_bytes());
            for (k, v) in d {
                put_str(b, k);
                put_str(b, v);
            }
        }
        let i32b = |v: i32| v.to_le_bytes();
        let mut kids = vec![];
        for m in &self.models {
            let mut s = vec![];
            for v in m.size {
                s.extend(v.to_le_bytes());
            }
            chunk(&mut kids, b"SIZE", &s);
            let mut x = (m.voxels.len() as u32).to_le_bytes().to_vec();
            for v in &m.voxels {
                x.extend(v);
            }
            chunk(&mut kids, b"XYZI", &x);
        }
        // graph: 0 root transform → 1 group → (2 + 2k transform → 3 + 2k shape)
        let mut b = vec![];
        b.extend(i32b(0));
        put_dict(&mut b, &[]);
        b.extend(i32b(1));
        b.extend(i32b(-1));
        b.extend(i32b(-1));
        b.extend(i32b(1));
        put_dict(&mut b, &[]);
        chunk(&mut kids, b"nTRN", &b);
        let mut g = vec![];
        g.extend(i32b(1));
        put_dict(&mut g, &[]);
        g.extend(i32b(self.instances.len() as i32));
        for k in 0..self.instances.len() {
            g.extend(i32b(2 + 2 * k as i32));
        }
        chunk(&mut kids, b"nGRP", &g);
        for (k, inst) in self.instances.iter().enumerate() {
            let t = inst.translation;
            let mut b = vec![];
            b.extend(i32b(2 + 2 * k as i32));
            put_dict(&mut b, &[]);
            b.extend(i32b(3 + 2 * k as i32));
            b.extend(i32b(-1));
            b.extend(i32b(0));
            b.extend(i32b(1));
            put_dict(&mut b, &[("_r", encode_rotation(inst.rotation).to_string()), ("_t", format!("{} {} {}", t.x, t.y, t.z))]);
            chunk(&mut kids, b"nTRN", &b);
            let mut s = vec![];
            s.extend(i32b(3 + 2 * k as i32));
            put_dict(&mut s, &[]);
            s.extend(i32b(1));
            s.extend(i32b(inst.model as i32));
            put_dict(&mut s, &[]);
            chunk(&mut kids, b"nSHP", &s);
        }
        let mut rgba = vec![];
        for i in 0..256 {
            rgba.extend(self.palette.get(i).copied().unwrap_or([0, 0, 0, 255]));
        }
        chunk(&mut kids, b"RGBA", &rgba);
        for (&i, m) in &self.materials {
            let kind = match m.surface {
                VoxSurface::Diffuse => "_diffuse",
                VoxSurface::Metal => "_metal",
                VoxSurface::Glass => "_glass",
                VoxSurface::Emit => "_emit",
                VoxSurface::Blend => "_blend",
                VoxSurface::Media => "_media",
            };
            let mut b = vec![];
            b.extend(i32b(i32::from(i)));
            put_dict(
                &mut b,
                &[
                    ("_type", kind.to_string()),
                    ("_rough", m.rough.to_string()),
                    ("_metal", m.metal.to_string()),
                    ("_ior", (m.ior - 1.0).to_string()),
                    ("_emit", m.emit.to_string()),
                    ("_flux", m.flux.to_string()),
                    ("_trans", m.trans.to_string()),
                    ("_sp", m.spec.to_string()),
                ],
            );
            chunk(&mut kids, b"MATL", &b);
        }
        let mut out = b"VOX ".to_vec();
        out.extend(150u32.to_le_bytes());
        out.extend(b"MAIN");
        out.extend(0u32.to_le_bytes());
        out.extend((kids.len() as u32).to_le_bytes());
        out.extend(kids);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::Finish;

    fn chunk(id: &[u8], body: &[u8]) -> Vec<u8> {
        let mut o = id.to_vec();
        o.extend((body.len() as u32).to_le_bytes());
        o.extend(0u32.to_le_bytes());
        o.extend(body);
        o
    }

    fn file(kids: Vec<u8>) -> Vec<u8> {
        let mut f = b"VOX ".to_vec();
        f.extend(150u32.to_le_bytes());
        f.extend(b"MAIN");
        f.extend(0u32.to_le_bytes());
        f.extend((kids.len() as u32).to_le_bytes());
        f.extend(kids);
        f
    }

    #[test]
    fn reads_size_voxels_and_axes() {
        let mut size = vec![];
        for v in [3u32, 2, 4] {
            size.extend(v.to_le_bytes());
        }
        let mut xyzi = 2u32.to_le_bytes().to_vec();
        xyzi.extend([0, 1, 3, 7, 2, 0, 0, 9]);
        let f = file([chunk(b"SIZE", &size), chunk(b"XYZI", &xyzi)].concat());
        let m = VoxModel::parse(&f).unwrap();
        assert_eq!(m.engine_dims(), [3, 4, 2]);
        let g = m.dense();
        // file (0, 1, 3) → engine (0, 3, 1)
        assert_eq!(g[3 * 3 + 3 * 4], 7);
        assert_eq!(g[2], 9);
        assert_eq!(g.iter().filter(|&&v| v != 0).count(), 2);
        assert!(VoxModel::parse(b"VOX \x96\0\0\0").is_err(), "no model");
        assert!(VoxModel::parse(b"PNG").is_err());
        // an old single-model file reads as a scene of one model at the origin
        let s = VoxScene::parse(&f).unwrap();
        assert_eq!(s.instances, [VoxInstance { model: 0, rotation: IDENTITY, translation: IVec3::ZERO }]);
        assert_eq!(s.palette.len(), 256, "the default palette");
        assert_eq!(s.voxels().len(), 2);
    }

    #[test]
    fn rotations_decode_and_encode() {
        let mut n = 0;
        for r in 0..128u8 {
            let Ok(m) = decode_rotation(r) else { continue };
            n += 1;
            assert_eq!(encode_rotation(m), r);
            // each row and column has one ±1
            for (i, row) in m.iter().enumerate() {
                assert_eq!(row.iter().map(|v| v.abs()).sum::<i8>(), 1);
                assert_eq!(m.iter().map(|r| r[i].abs()).sum::<i8>(), 1);
            }
        }
        assert_eq!(n, 48, "all signed permutations");
        assert_eq!(decode_rotation(4).unwrap(), IDENTITY);
        assert!(decode_rotation(0).is_err());
    }

    /// A hand-written scene: two models, one turned a quarter about z and
    /// moved, inside a group under a moved transform; a hidden one; and
    /// materials. Built byte by byte (not with the writer).
    #[test]
    fn scene_graph_places_models() {
        let mut kids = vec![];
        let size = |s: [u32; 3]| {
            let mut b = vec![];
            for v in s {
                b.extend(v.to_le_bytes());
            }
            chunk(b"SIZE", &b)
        };
        // model 0: a bar of 4 along x; model 1: a single voxel
        kids.extend(size([4, 1, 1]));
        let mut x = 4u32.to_le_bytes().to_vec();
        for i in 0..4u8 {
            x.extend([i, 0, 0, 1]);
        }
        kids.extend(chunk(b"XYZI", &x));
        kids.extend(size([1, 1, 1]));
        kids.extend(chunk(b"XYZI", &[1, 0, 0, 0, 0, 0, 0, 2]));
        let dict = |d: &[(&str, &str)]| {
            let mut b = (d.len() as i32).to_le_bytes().to_vec();
            for (k, v) in d {
                b.extend((k.len() as i32).to_le_bytes());
                b.extend(k.as_bytes());
                b.extend((v.len() as i32).to_le_bytes());
                b.extend(v.as_bytes());
            }
            b
        };
        let trn = |id: i32, attrs: &[(&str, &str)], child: i32, frame: &[(&str, &str)]| {
            let mut b = id.to_le_bytes().to_vec();
            b.extend(dict(attrs));
            b.extend(child.to_le_bytes());
            b.extend((-1i32).to_le_bytes());
            b.extend(0i32.to_le_bytes());
            b.extend(1i32.to_le_bytes());
            b.extend(dict(frame));
            chunk(b"nTRN", &b)
        };
        let shp = |id: i32, model: i32| {
            let mut b = id.to_le_bytes().to_vec();
            b.extend(dict(&[]));
            b.extend(1i32.to_le_bytes());
            b.extend(model.to_le_bytes());
            b.extend(dict(&[]));
            chunk(b"nSHP", &b)
        };
        // root moved by (100, 0, 0)
        kids.extend(trn(0, &[], 1, &[("_t", "100 0 0")]));
        let mut g = 1i32.to_le_bytes().to_vec();
        g.extend(dict(&[]));
        g.extend(3i32.to_le_bytes());
        for c in [2i32, 4, 6] {
            g.extend(c.to_le_bytes());
        }
        kids.extend(chunk(b"nGRP", &g));
        // the bar turned a quarter about z (x → y): rows (0 -1 0), (1 0 0), (0 0 1)
        let quarter = encode_rotation([[0, -1, 0], [1, 0, 0], [0, 0, 1]]).to_string();
        kids.extend(trn(2, &[], 3, &[("_r", &quarter), ("_t", "0 10 5")]));
        kids.extend(shp(3, 0));
        kids.extend(trn(4, &[], 5, &[("_t", "-3 0 0")]));
        kids.extend(shp(5, 1));
        kids.extend(trn(6, &[("_hidden", "1")], 7, &[]));
        kids.extend(shp(7, 1));
        let mut matl = 2i32.to_le_bytes().to_vec();
        matl.extend(dict(&[("_type", "_emit"), ("_emit", "0.8"), ("_flux", "1")]));
        kids.extend(chunk(b"MATL", &matl));
        let mut matl = 1i32.to_le_bytes().to_vec();
        matl.extend(dict(&[("_type", "_metal"), ("_metal", "0.9"), ("_rough", "0.2")]));
        kids.extend(chunk(b"MATL", &matl));
        let s = VoxScene::parse(&file(kids)).unwrap();
        assert_eq!(s.models.len(), 2);
        assert_eq!(s.instances.len(), 2, "the hidden one is left out");
        assert_eq!(s.instances[0].translation, IVec3::new(100, 10, 5));
        assert_eq!(s.instances[1].translation, IVec3::new(97, 0, 0));
        let mut v = s.voxels();
        v.sort_by_key(|(p, _)| (p.x, p.y, p.z));
        // the bar now runs along y through x = 100, centred on y = 10
        let bar: Vec<IVec3> = v.iter().filter(|(_, i)| *i == 1).map(|(p, _)| *p).collect();
        assert_eq!(bar, (8..12).map(|y| IVec3::new(100, y, 5)).collect::<Vec<_>>());
        assert_eq!(v.iter().filter(|(_, i)| *i == 2).map(|(p, _)| *p).collect::<Vec<_>>(), [IVec3::new(97, 0, 0)]);
        // materials
        assert_eq!(s.material(2).surface, VoxSurface::Emit);
        assert!(s.material_def("m", 2).light.iter().any(|&c| c > 0.0));
        let metal = s.material_def("m", 1);
        assert!(metal.density > 6000.0 && metal.hardness > 0.8 && metal.friction < 0.5, "{metal:?}");
        assert_eq!(metal.finish, Finish::Polished { roughness: 0.2, metal: true });
        assert_eq!(s.material(9), VoxMaterial::default());
        assert!(s.look("m", 1).starts_with("look m_1 {"));
        // the prefab: engine axes (file z up → y), lowest corner at the origin, 2³ cells a voxel
        let p = s.to_prefab(2, MaterialId::from).unwrap();
        // models placed far apart are refused rather than filling memory
        let mut far = s.clone();
        far.instances[1].translation = IVec3::new(-(crate::prefab::MAX_CELLS as i32), 0, 0);
        assert!(far.to_prefab(1, MaterialId::from).is_err());
        assert_eq!(p.size, IVec3::new(4, 6, 12) * 2);
        assert_eq!(p.get(IVec3::new(0, 0, 0)), 2, "the single voxel at the low corner");
        assert_eq!(p.get(IVec3::new(7, 11, 23)), 1, "the bar's far end, 5 up");
        assert_eq!(p.solid(), 5 * 8);
    }

    #[test]
    fn writer_round_trips() {
        let model = |n: u8| VoxModel { size: [n as u32, 2, 3], voxels: (0..n).map(|i| [i, 1, 2, i + 1]).collect(), palette: vec![] };
        let mut palette: Vec<[u8; 4]> = (0..256).map(|i| [i as u8, 10, 20, 255]).collect();
        palette[3] = [1, 2, 3, 4];
        let mut s = VoxScene {
            models: vec![model(3), model(5)],
            instances: vec![
                VoxInstance { model: 1, rotation: IDENTITY, translation: IVec3::new(-4, 2, 9) },
                VoxInstance { model: 0, rotation: decode_rotation(0b101_1001).unwrap(), translation: IVec3::new(7, 0, -1) },
                VoxInstance { model: 1, rotation: decode_rotation(0b010_0010).unwrap(), translation: IVec3::ZERO },
            ],
            palette,
            materials: BTreeMap::new(),
        };
        s.materials.insert(2, VoxMaterial { surface: VoxSurface::Glass, rough: 0.1, metal: 0.0, ior: 1.5, emit: 0.0, flux: 0.0, trans: 0.75, spec: 0.5 });
        s.materials.insert(4, VoxMaterial { surface: VoxSurface::Emit, emit: 2.0, flux: 3.0, ior: 1.25, ..VoxMaterial::default() });
        let pane = s.material_def("m", 2);
        assert!(matches!(pane.finish, Finish::Glass { clear, frost } if clear.iter().all(|&c| c > 0.2 && c < 1.0) && frost == 0.1), "{pane:?}");
        assert!((pane.friction - 0.36).abs() < 1e-6, "the file's roughness sets the friction: {pane:?}");
        let back = VoxScene::parse(&s.write()).unwrap();
        for m in &mut s.models {
            m.palette = s.palette.clone();
        }
        assert_eq!(back, s);
        // the first model alone still reads
        assert_eq!(VoxModel::parse(&s.write()).unwrap().voxels, s.models[0].voxels);
    }

    #[test]
    fn bad_graphs_are_refused() {
        let mut size = vec![];
        for v in [1u32, 1, 1] {
            size.extend(v.to_le_bytes());
        }
        let model = [chunk(b"SIZE", &size), chunk(b"XYZI", &[1, 0, 0, 0, 0, 0, 0, 1])].concat();
        // a transform pointing at a node that is not there
        let mut t = 0i32.to_le_bytes().to_vec();
        t.extend(0i32.to_le_bytes());
        t.extend(9i32.to_le_bytes());
        t.extend((-1i32).to_le_bytes());
        t.extend(0i32.to_le_bytes());
        t.extend(1i32.to_le_bytes());
        t.extend(0i32.to_le_bytes());
        assert!(VoxScene::parse(&file([model.clone(), chunk(b"nTRN", &t)].concat())).is_err());
        // a transform that is its own child
        t[8..12].copy_from_slice(&0i32.to_le_bytes());
        assert!(VoxScene::parse(&file([model.clone(), chunk(b"nTRN", &t)].concat())).unwrap_err().contains("deep"));
        // cut short
        assert!(VoxScene::parse(&file([model, chunk(b"nTRN", &t[..10])].concat())).is_err());
    }
}
