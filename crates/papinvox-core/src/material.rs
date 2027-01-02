//! Material catalog. The id is the stable key; the array order is not used
//! as an id anywhere, so the two can never be mixed up.
//!
//! The engine's own materials have ids below [`FIRST_CUSTOM`]. A game adds
//! its own with [`register`] at start-up, before the renderer is built: they
//! get ids from [`FIRST_CUSTOM`] up, in the order they are registered, and
//! work everywhere the built-in ones do (editing, support, bodies, the
//! renderer, appearance recipes, saves).

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::RwLock;

use crate::world::MaterialId;

/// What a material's surface does with light besides showing its colour.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Finish {
    /// Scatters it evenly: soil, wood, brick.
    #[default]
    Matte,
    /// Mirrors its surroundings, sharply at a `roughness` of 0 and as a soft
    /// sheen towards 1. A `metal` tints the mirror image with its colour and
    /// reflects from every angle; anything else (polished stone, glaze)
    /// reflects mostly at a slant.
    Polished { roughness: f32, metal: bool },
    /// Seen through. Light passes, tinted: `clear` is the share of each
    /// linear RGB channel left after 5 cm of it. `frost` (0..1) blurs what
    /// lies behind and lets the pane itself catch the light. Glass is as
    /// solid as anything else to the player, to bodies, water and weather.
    Glass { clear: [f32; 3], frost: f32 },
}

impl Finish {
    /// Bits of [`Glow::finish`]: a brick holds glass, or something polished.
    pub const GLASS: u8 = 1;
    pub const POLISHED: u8 = 2;

    fn bits(self) -> u8 {
        match self {
            Finish::Matte => 0,
            Finish::Polished { .. } => Self::POLISHED,
            Finish::Glass { .. } => Self::GLASS,
        }
    }

    fn valid(self) -> bool {
        let unit = |v: f32| (0.0..=1.0).contains(&v);
        match self {
            Finish::Matte => true,
            Finish::Polished { roughness, .. } => unit(roughness),
            Finish::Glass { clear, frost } => unit(frost) && clear.iter().all(|&c| unit(c)),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Material {
    pub id: MaterialId,
    /// Stable ASCII key (appearance recipes refer to materials by it).
    pub key: &'static str,
    pub name: &'static str,
    /// Linear-ish sRGB albedo.
    pub color: [f32; 3],
    /// kg/m³ (used for body mass).
    pub density: f32,
    pub friction: f32,
    /// Ray passes through (tinted) instead of stopping.
    pub transparent: bool,
    /// Foliage: tree tops and flowers. Grass grows in its shade (the grass
    /// scan looks through it).
    pub foliage: bool,
    /// Light the material gives off: linear RGB radiance of its surface
    /// (1 = as bright as a white surface in full sun, roughly; zero = none).
    /// Glowing cells light up what is around them, with shadows.
    pub light: [f32; 3],
    /// How well it stands up to a blast, 0..1: 0 is blown away anywhere in
    /// the blast (leaves, flowers), 1 is never blown away (see
    /// [`crate::sim::Command::Explode`]).
    pub hardness: f32,
    /// Seconds a 10 cm block of it burns once it catches fire (it turns to
    /// glowing embers, then to nothing); 0 does not burn.
    pub burn: f32,
    /// Glass, polished or plain.
    pub finish: Finish,
    /// Height in metres of the flame that burns on it (see
    /// [`crate::lights::Flame`]); 0 for none. Only drawn and lit: nothing
    /// catches fire from it.
    pub flame: f32,
}

impl Material {
    /// It gives off light.
    pub fn emits(&self) -> bool {
        self.light.iter().any(|&c| c > 0.0)
    }
}

pub mod ids {
    use crate::world::MaterialId;
    pub const AIR: MaterialId = 0;
    pub const STONE: MaterialId = 1;
    pub const DIRT: MaterialId = 2;
    pub const GRASS: MaterialId = 3;
    pub const SAND: MaterialId = 4;
    pub const LOG: MaterialId = 5;
    pub const LEAVES: MaterialId = 6;
    pub const PLANKS: MaterialId = 7;
    pub const GRAVEL: MaterialId = 8;
    pub const WATER: MaterialId = 9;
    pub const BRICK: MaterialId = 10;
    pub const GLOW: MaterialId = 11;
    // catalog v2: the materials of the forest scene
    pub const LEAVES_PINK: MaterialId = 12;
    pub const LEAVES_COPPER: MaterialId = 13;
    pub const FLOWER_YELLOW: MaterialId = 14;
    pub const FLOWER_PURPLE: MaterialId = 15;
    pub const FLOWER_CYAN: MaterialId = 16;
    pub const FLOWER_PINK: MaterialId = 17;
    pub const FLOWER_CENTRE: MaterialId = 18;
    pub const PATH: MaterialId = 19;
    // catalog v3: the landscape's plants and stones
    pub const BARK_BIRCH: MaterialId = 20;
    pub const BARK_PINE: MaterialId = 21;
    pub const LEAVES_PINE: MaterialId = 22;
    pub const LEAVES_BIRCH: MaterialId = 23;
    pub const LEAVES_AUTUMN: MaterialId = 24;
    pub const MOSS: MaterialId = 25;
    pub const MUSHROOM_CAP: MaterialId = 26;
    pub const MUSHROOM_STEM: MaterialId = 27;
    pub const STEM: MaterialId = 28;
    pub const FLOWER_WHITE: MaterialId = 29;
    pub const FLOWER_RED: MaterialId = 30;
    pub const FLOWER_BLUE: MaterialId = 31;
    pub const BERRY: MaterialId = 32;
    pub const REED: MaterialId = 33;
    pub const CATTAIL: MaterialId = 34;
    pub const FLOWER_DARK: MaterialId = 35;
    pub const BARK_PLANE: MaterialId = 36;
    pub const LEAVES_WILLOW: MaterialId = 37;
    // catalog v5: fire
    pub const EMBER: MaterialId = 38;
    pub const CHAR: MaterialId = 39;
    // catalog 6: the distant mountains' peaks
    pub const SNOW: MaterialId = 40;
    pub const SANDSTONE: MaterialId = 41;
    // catalog 8: the lime green of the forest's broad-leaved trees, orange flowers
    pub const LEAVES_LIME: MaterialId = 42;
    // the orange of round flower heads in the meadow
    pub const FLOWER_ORANGE: MaterialId = 43;
    // catalog 9: the pale wood that a blow of the axe lays bare
    pub const HEARTWOOD: MaterialId = 44;
    // Catalog 10: square-sawn framing, with the grain fixed to the timber.
    pub const POST: MaterialId = 45;
    pub const BEAM_X: MaterialId = 46;
    pub const BEAM_Z: MaterialId = 47;
    // Catalog 11: water in the air under a ledge, and what of it is beaten
    // white with air. Nothing stands on it and nothing is stopped by it; the
    // renderer lets its cells run.
    pub const WATERFALL: MaterialId = 48;
    pub const WHITEWATER: MaterialId = 49;
}

/// The catalog only grows: ids are never reused or changed, new ones are
/// added at the end and the version goes up. A save made with an older
/// catalog therefore still opens (see `save::header`).
pub const CATALOG_VERSION: u32 = 11;

/// Every material: the built-in ones, then the registered ones, by id.
pub fn catalog() -> Vec<Material> {
    let mut all = builtin();
    all.extend(CUSTOM.read().unwrap_or_else(|e| e.into_inner()).iter().cloned());
    all
}

/// One material by id.
pub fn get(id: MaterialId) -> Option<Material> {
    if id < FIRST_CUSTOM {
        return builtin().into_iter().find(|m| m.id == id);
    }
    CUSTOM.read().unwrap_or_else(|e| e.into_inner()).get((id - FIRST_CUSTOM) as usize).cloned()
}

/// The id of the material with this key.
pub fn lookup(key: &str) -> Option<MaterialId> {
    catalog().into_iter().find(|m| m.key == key).map(|m| m.id)
}

/// First id given to a registered material; the ids below are the engine's.
pub const FIRST_CUSTOM: MaterialId = 64;
/// One past the last usable id (the renderer's palette has 256 entries).
pub const MATERIAL_LIMIT: usize = 256;

/// A game's own material, for [`register`].
#[derive(Clone, Debug)]
pub struct MaterialDef {
    /// Stable ASCII key without spaces: saves and appearance recipes refer
    /// to the material by it.
    pub key: String,
    /// Display name.
    pub name: String,
    /// sRGB albedo, 0..1 (the colour when no appearance recipe gives one).
    pub color: [f32; 3],
    /// kg/m³: how heavy a body made of it is, and whether it floats.
    pub density: f32,
    pub friction: f32,
    /// Leaves, flowers: holds nothing up, the player walks through it, grass
    /// grows in its shade, it falls with what holds it.
    pub foliage: bool,
    /// Light it gives off, linear RGB radiance (see [`Material::light`]);
    /// zero for none.
    pub light: [f32; 3],
    /// Resistance to blasts, 0..1 (see [`Material::hardness`]).
    pub hardness: f32,
    /// Seconds a 10 cm block burns, 0 for never (see [`Material::burn`]).
    pub burn: f32,
    /// Glass, polished or plain (see [`Finish`]).
    pub finish: Finish,
    /// Height of the flame on it, metres (see [`Material::flame`]).
    pub flame: f32,
    /// How it breaks under a hard blow; None for what follows from the
    /// rest (see [`fracture`]).
    pub fracture: Option<Fracture>,
    /// What it stands under load; None for what follows from the rest (see
    /// [`strength`]).
    pub strength: Option<Strength>,
}

/// How a material gives way under a hard blow (see [`crate::impact`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fracture {
    /// It is crushed where it is hit and keeps its shape around that:
    /// soil, sand.
    Dent,
    /// It cracks into lumps around the blow: stone.
    Chunks,
    /// Cracks run out from the blow like the spokes of a wheel, fork and
    /// are joined by rings: glass.
    Shatter,
    /// It parts along its joints into the blocks it was laid of: brick.
    Courses,
    /// It splits along its grain into splinters: wood.
    Splinter,
}

/// What a material stands before it breaks, for [`crate::strain`]. Pascals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strength {
    /// Pulled apart, as laid or built: a wall gives way in its joints.
    pub tension: f32,
    /// Crushed.
    pub compression: f32,
    /// Slid along a face, with nothing pressing on it.
    pub shear: f32,
    /// How much more shear it takes for every pascal that presses on the
    /// face (the friction in a joint); 0 for what is of one piece.
    pub friction: f32,
    /// Young's modulus: how little it gives.
    pub stiffness: f32,
    /// It bends at its limit and still holds, as iron does, instead of
    /// cracking.
    pub ductile: bool,
    /// How many times as much pull and shear it stands across an upright
    /// face as across a level one. In masonry the units of one course reach
    /// over the joints of the next, and an upright crack has to break them or
    /// drag them out; a level one runs along the bed of mortar.
    pub bonded: f32,
}

impl Strength {
    const fn new(tension: f32, compression: f32, shear: f32, friction: f32, stiffness: f32) -> Self {
        Self { tension, compression, shear, friction, stiffness, ductile: false, bonded: 1.0 }
    }

    /// Wrought iron and steel.
    pub const IRON: Self = Self { ductile: true, ..Self::new(240e6, 240e6, 140e6, 0.0, 200e9) };
    /// Copper and bronze.
    pub const COPPER: Self = Self { ductile: true, ..Self::new(100e6, 100e6, 60e6, 0.0, 115e9) };
    /// Squared stone blocks in lime mortar. (Like the next, in the middle of
    /// what is measured on old walls: a wall is far weaker and softer than
    /// the stones it is made of.)
    pub const STONEWORK: Self = Self { bonded: 3.0, ..Self::new(0.2e6, 7e6, 0.25e6, 0.6, 2.8e9) };
    /// Bricks in lime mortar.
    pub const BRICKWORK: Self = Self { bonded: 3.0, ..Self::new(0.15e6, 3.5e6, 0.2e6, 0.5, 1.5e9) };
    /// Squared or round timber.
    pub const TIMBER: Self = Self::new(14e6, 16e6, 2.5e6, 0.0, 10e9);
    /// Boards, nailed on.
    pub const BOARDS: Self = Self::new(7e6, 9e6, 1.5e6, 0.0, 8e9);
    /// Living wood, wet and tough: what green hardwood with its knots breaks
    /// at when it is bent and when it is twisted.
    pub const GREENWOOD: Self = Self::new(36e6, 36e6, 7e6, 0.0, 8e9);
    /// A pane in its leads.
    pub const PANE: Self = Self::new(8e6, 120e6, 8e6, 0.0, 60e9);
    /// Straw, earth, embers: hardly more than its own weight.
    pub const LOOSE: Self = Self::new(0.02e6, 0.3e6, 0.02e6, 0.5, 0.05e9);
    /// What nothing breaks ([`toughness`]).
    const ANY: Self = Self::new(1e12, 1e12, 1e12, 0.0, 200e9);
}

impl MaterialDef {
    /// A solid material with the density of wood and no foliage.
    pub fn new(key: &str, color: [f32; 3]) -> Self {
        Self {
            key: key.into(),
            name: key.into(),
            color,
            density: 700.0,
            friction: 0.6,
            foliage: false,
            light: [0.0; 3],
            hardness: 0.35,
            burn: 0.0,
            finish: Finish::Matte,
            flame: 0.0,
            fracture: None,
            strength: None,
        }
    }

    /// The same, breaking this way under a hard blow.
    pub fn breaking(self, fracture: Fracture) -> Self {
        Self { fracture: Some(fracture), ..self }
    }

    /// The same, standing this much under load.
    pub fn standing(self, strength: Strength) -> Self {
        Self { strength: Some(strength), ..self }
    }

    /// The same, giving off light of this linear RGB radiance.
    pub fn glowing(self, light: [f32; 3]) -> Self {
        Self { light, ..self }
    }

    /// The same as glass: `clear` is the share of linear RGB light 5 cm of
    /// it lets through, `frost` blurs what is behind (see [`Finish::Glass`]).
    /// Brittle and heavy unless set otherwise afterwards.
    pub fn glass(self, clear: [f32; 3], frost: f32) -> Self {
        Self { finish: Finish::Glass { clear, frost }, density: 2500.0, hardness: 0.1, friction: 0.4, ..self }
    }

    /// The same, polished: it mirrors what is around it (see
    /// [`Finish::Polished`]).
    pub fn polished(self, roughness: f32, metal: bool) -> Self {
        Self { finish: Finish::Polished { roughness, metal }, ..self }
    }

    /// The same with a flame `height` metres tall on it. Give it light too
    /// ([`Self::glowing`]): the flame sheds it, flickering.
    pub fn burning(self, height: f32) -> Self {
        Self { flame: height, ..self }
    }
}

static CUSTOM: RwLock<Vec<Material>> = RwLock::new(Vec::new());
/// Foliage flags of the registered materials, one bit per id from FIRST_CUSTOM.
static CUSTOM_FOLIAGE: [AtomicU64; (MATERIAL_LIMIT - FIRST_CUSTOM as usize) / 64] =
    [const { AtomicU64::new(0) }; (MATERIAL_LIMIT - FIRST_CUSTOM as usize) / 64];
/// The registered materials that are glass, one bit per id from FIRST_CUSTOM.
static CUSTOM_GLASS: [AtomicU64; (MATERIAL_LIMIT - FIRST_CUSTOM as usize) / 64] = [const { AtomicU64::new(0) }; (MATERIAL_LIMIT - FIRST_CUSTOM as usize) / 64];
/// How the registered materials break: 0 for what follows from the rest,
/// else 1 + the [`Fracture`].
static CUSTOM_FRACTURE: [AtomicU8; MATERIAL_LIMIT - FIRST_CUSTOM as usize] = [const { AtomicU8::new(0) }; MATERIAL_LIMIT - FIRST_CUSTOM as usize];
/// Hardness of the registered materials (f32 bits of hardness + 1, so 0 means unset).
static CUSTOM_HARDNESS: [AtomicU32; MATERIAL_LIMIT - FIRST_CUSTOM as usize] = [const { AtomicU32::new(0) }; MATERIAL_LIMIT - FIRST_CUSTOM as usize];
/// Burn times of the registered materials (f32 bits).
static CUSTOM_BURN: [AtomicU32; MATERIAL_LIMIT - FIRST_CUSTOM as usize] = [const { AtomicU32::new(0) }; MATERIAL_LIMIT - FIRST_CUSTOM as usize];
/// Densities of the registered materials (f32 bits).
static CUSTOM_DENSITY: [AtomicU32; MATERIAL_LIMIT - FIRST_CUSTOM as usize] = [const { AtomicU32::new(0) }; MATERIAL_LIMIT - FIRST_CUSTOM as usize];

/// Add a material and return its id. Register every material before the
/// renderer is created and before a save is loaded, always in the same
/// order: saves remember the key of each id and refuse a mismatch.
/// Registering a key again returns the id it already has.
pub fn register(def: MaterialDef) -> Result<MaterialId, String> {
    if def.key.is_empty() || !def.key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err(format!("material key '{}' must be ASCII letters, digits and '_'", def.key));
    }
    if builtin().iter().any(|m| m.key == def.key) {
        return Err(format!("'{}' is a built-in material", def.key));
    }
    if def.density.is_nan() || def.density <= 0.0 {
        return Err(format!("material '{}' needs a positive density", def.key));
    }
    if def.light.iter().any(|c| !c.is_finite() || *c < 0.0) {
        return Err(format!("material '{}': light must be finite and not negative", def.key));
    }
    if !(0.0..=1.0).contains(&def.hardness) {
        return Err(format!("material '{}': hardness must be in 0..1", def.key));
    }
    if !def.burn.is_finite() || def.burn < 0.0 {
        return Err(format!("material '{}': burn must be finite and not negative", def.key));
    }
    if !def.finish.valid() {
        return Err(format!("material '{}': the numbers of its finish must be in 0..1", def.key));
    }
    if def
        .strength
        .is_some_and(|s| ![s.tension, s.compression, s.shear, s.stiffness].iter().all(|v| v.is_finite() && *v > 0.0) || !(0.0..=2.0).contains(&s.friction))
    {
        return Err(format!("material '{}': its strength must be finite and positive", def.key));
    }
    if !(0.0..=8.0).contains(&def.flame) {
        return Err(format!("material '{}': its flame must be 0..8 m tall", def.key));
    }
    if def.finish != Finish::Matte && (def.foliage || def.flame > 0.0 || def.light.iter().any(|&c| c > 0.0)) {
        return Err(format!("material '{}': what glows, burns or is foliage cannot be glass or polished", def.key));
    }
    let mut custom = CUSTOM.write().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = custom.iter().find(|m| m.key == def.key) {
        return Ok(m.id);
    }
    let id = FIRST_CUSTOM as usize + custom.len();
    if id >= MATERIAL_LIMIT {
        return Err(format!("at most {} materials can be registered", MATERIAL_LIMIT - FIRST_CUSTOM as usize));
    }
    let slot = id - FIRST_CUSTOM as usize;
    if def.foliage {
        CUSTOM_FOLIAGE[slot / 64].fetch_or(1 << (slot % 64), Ordering::Relaxed);
    }
    if matches!(def.finish, Finish::Glass { .. }) {
        CUSTOM_GLASS[slot / 64].fetch_or(1 << (slot % 64), Ordering::Relaxed);
    }
    CUSTOM_FRACTURE[slot].store(def.fracture.map_or(0, |f| 1 + f as u8), Ordering::Relaxed);
    CUSTOM_DENSITY[slot].store(def.density.to_bits(), Ordering::Relaxed);
    if let Some(strength) = def.strength {
        STRENGTHS.write().unwrap_or_else(|e| e.into_inner()).push((id as MaterialId, strength));
    }
    CUSTOM_HARDNESS[slot].store((def.hardness + 1.0).to_bits(), Ordering::Relaxed);
    CUSTOM_BURN[slot].store(def.burn.to_bits(), Ordering::Relaxed);
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    custom.push(Material {
        id: id as MaterialId,
        key: leak(def.key),
        name: leak(def.name),
        color: def.color,
        density: def.density,
        friction: def.friction,
        transparent: matches!(def.finish, Finish::Glass { .. }),
        foliage: def.foliage,
        light: def.light,
        hardness: def.hardness,
        burn: def.burn,
        finish: def.finish,
        flame: def.flame,
    });
    if let Some(glow) = custom.last().and_then(Glow::of) {
        GLOWS.write().unwrap_or_else(|e| e.into_inner()).push(glow);
    }
    Ok(id as MaterialId)
}

/// The registered materials' (id, key) pairs, in id order (saves store them).
pub fn registered_keys() -> Vec<(MaterialId, String)> {
    CUSTOM.read().unwrap_or_else(|e| e.into_inner()).iter().map(|m| (m.id, m.key.to_string())).collect()
}

/// Density of a material, kg/m³ (unknown ids weigh like water).
pub fn density(m: MaterialId) -> f32 {
    if m >= FIRST_CUSTOM {
        let bits = CUSTOM_DENSITY.get((m - FIRST_CUSTOM) as usize).map_or(0, |d| d.load(Ordering::Relaxed));
        return if bits == 0 { 1000.0 } else { f32::from_bits(bits) };
    }
    static TABLE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = vec![1000.0; FIRST_CUSTOM as usize];
        for m in builtin() {
            t[m.id as usize] = m.density;
        }
        t
    });
    t.get(m as usize).copied().unwrap_or(1000.0)
}

/// Hardness of a material, 0..1 (see [`Material::hardness`]); air, water and
/// unknown ids are 0.
pub fn hardness(m: MaterialId) -> f32 {
    if m >= FIRST_CUSTOM {
        let bits = CUSTOM_HARDNESS.get((m - FIRST_CUSTOM) as usize).map_or(0, |d| d.load(Ordering::Relaxed));
        return if bits == 0 { 0.0 } else { f32::from_bits(bits) - 1.0 };
    }
    static TABLE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = vec![0.0; FIRST_CUSTOM as usize];
        for m in builtin() {
            t[m.id as usize] = m.hardness;
        }
        t
    });
    t.get(m as usize).copied().unwrap_or(0.0)
}

/// Seconds a 10 cm block of this material burns, 0 when it does not burn
/// (see [`Material::burn`]).
pub fn burn(m: MaterialId) -> f32 {
    if m >= FIRST_CUSTOM {
        return CUSTOM_BURN.get((m - FIRST_CUSTOM) as usize).map_or(0.0, |d| f32::from_bits(d.load(Ordering::Relaxed)));
    }
    static TABLE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = vec![0.0; FIRST_CUSTOM as usize];
        for m in builtin() {
            t[m.id as usize] = m.burn;
        }
        t
    });
    t.get(m as usize).copied().unwrap_or(0.0)
}

/// Crushing work per cubic metre, J/m³. Material hardness sets the
/// indentation resistance. Splitting along fibres and the distribution
/// of work over a contact patch are handled separately by `crate::impact`.
pub fn toughness(m: MaterialId) -> f32 {
    if !blocks_ray(m) {
        return f32::INFINITY;
    }
    let h = hardness(m);
    if h >= 0.999 {
        f32::INFINITY
    } else {
        2.5e6 * h * h + 4.0e4
    }
}

/// Does a hard blow crack this material into pieces around where it lands
/// (stone, brick, glass), rather than only dent it (soil, sand, wood)?
pub fn brittle(m: MaterialId) -> bool {
    if m >= FIRST_CUSTOM {
        let slot = (m - FIRST_CUSTOM) as usize;
        if CUSTOM_GLASS.get(slot / 64).is_some_and(|w| w.load(Ordering::Relaxed) & (1 << (slot % 64)) != 0) {
            return true;
        }
    }
    blocks_ray(m) && burn(m) == 0.0 && !is_foliage(m) && (0.45..0.999).contains(&hardness(m))
}

/// How this material breaks under a hard blow: as it was registered
/// ([`MaterialDef::breaking`]), else glass shatters, wood (what burns and
/// is no foliage) splinters, brick parts along its courses, other
/// [`brittle`] material breaks into lumps and the rest only dents.
pub fn fracture(m: MaterialId) -> Fracture {
    if !toughness(m).is_finite() {
        return Fracture::Dent;
    }
    if m >= FIRST_CUSTOM {
        let slot = (m - FIRST_CUSTOM) as usize;
        match CUSTOM_FRACTURE.get(slot).map_or(0, |f| f.load(Ordering::Relaxed)) {
            0 => {}
            1 => return Fracture::Dent,
            2 => return Fracture::Chunks,
            3 => return Fracture::Shatter,
            4 => return Fracture::Courses,
            _ => return Fracture::Splinter,
        }
        if CUSTOM_GLASS.get(slot / 64).is_some_and(|w| w.load(Ordering::Relaxed) & (1 << (slot % 64)) != 0) {
            return Fracture::Shatter;
        }
    }
    if burn(m) > 0.0 && !is_foliage(m) {
        Fracture::Splinter
    } else if m == ids::BRICK {
        Fracture::Courses
    } else if brittle(m) {
        Fracture::Chunks
    } else {
        Fracture::Dent
    }
}

/// The strengths that materials were registered with.
static STRENGTHS: RwLock<Vec<(MaterialId, Strength)>> = RwLock::new(Vec::new());

/// What this material stands under load: as it was registered
/// ([`MaterialDef::standing`]), else by what it is. What holds nothing up
/// (air, water, leaves) has none.
pub fn strength(m: MaterialId) -> Option<Strength> {
    use ids::*;
    if !crate::support::carries(m) {
        return None;
    }
    if let Some(own) = STRENGTHS.read().unwrap_or_else(|e| e.into_inner()).iter().find(|s| s.0 == m) {
        return Some(own.1);
    }
    if !toughness(m).is_finite() {
        return Some(Strength::ANY);
    }
    Some(match m {
        BARK_BIRCH | BARK_PINE | BARK_PLANE => Strength::GREENWOOD,
        LOG | HEARTWOOD | POST | BEAM_X | BEAM_Z => Strength::TIMBER,
        PLANKS => Strength::BOARDS,
        _ => match fracture(m) {
            Fracture::Shatter => Strength::PANE,
            Fracture::Splinter if density(m) >= 450.0 => Strength::TIMBER,
            Fracture::Courses => Strength::BRICKWORK,
            Fracture::Chunks if density(m) > 7000.0 => Strength::IRON,
            Fracture::Chunks => Strength::STONEWORK,
            _ if density(m) > 7000.0 => Strength::IRON,
            _ => Strength::LOOSE,
        },
    })
}

/// [`strength`] of every material, by id.
pub(crate) fn strengths() -> Vec<Option<Strength>> {
    (0..MATERIAL_LIMIT).map(|m| strength(m as MaterialId)).collect()
}

/// What a brick scan looks for in a material (see [`crate::lights`]): light,
/// a flame, or a finish that takes more than a coloured surface to draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glow {
    pub id: MaterialId,
    /// Radiance, linear RGB (see [`Material::light`]).
    pub light: [f32; 3],
    /// Height of the flame on it, metres.
    pub flame: f32,
    /// [`Finish::GLASS`], [`Finish::POLISHED`] or 0.
    pub finish: u8,
}

impl Glow {
    fn of(m: &Material) -> Option<Self> {
        let glow = Self { id: m.id, light: m.light, flame: m.flame, finish: m.finish.bits() };
        (m.emits() || glow.flame > 0.0 || glow.finish != 0).then_some(glow)
    }
}

/// The registered materials among [`glows`].
static GLOWS: RwLock<Vec<Glow>> = RwLock::new(Vec::new());

/// Every material that gives off light, burns with a flame, or is glass or
/// polished (built-in ones first). Small; fetch it once for a scan over many
/// cells.
pub fn glows() -> Vec<Glow> {
    static BUILTIN: std::sync::OnceLock<Vec<Glow>> = std::sync::OnceLock::new();
    let mut out = BUILTIN.get_or_init(|| builtin().iter().filter_map(Glow::of).collect()).clone();
    out.extend(GLOWS.read().unwrap_or_else(|e| e.into_inner()).iter().copied());
    out
}

fn builtin() -> Vec<Material> {
    use ids::*;
    let m = |id, key, name, color: [f32; 3], density, friction, transparent| Material {
        id,
        key,
        name,
        color,
        density,
        friction,
        transparent,
        foliage: false,
        light: [0.0; 3],
        // soil and wood by default; stone-like and soft materials below
        hardness: 0.3,
        burn: 0.0,
        finish: Finish::Matte,
        flame: 0.0,
    };
    let leaf = |id, key, name, color: [f32; 3]| Material { foliage: true, hardness: 0.0, burn: 3.0, ..m(id, key, name, color, 300.0, 0.5, false) };
    let flower = |id, key, name, color: [f32; 3]| Material { foliage: true, hardness: 0.0, burn: 2.0, ..m(id, key, name, color, 200.0, 0.4, false) };
    let hard = |h: f32, mat: Material| Material { hardness: h, ..mat };
    let wood = |h: f32, burn: f32, mat: Material| Material { hardness: h, burn, ..mat };
    let srgb = |r: u8, g: u8, b: u8| [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0];
    vec![
        hard(0.0, m(AIR, "air", "air", [0.0, 0.0, 0.0], 1.2, 0.0, true)),
        hard(0.65, m(STONE, "stone", "stone", [0.42, 0.42, 0.44], 2600.0, 0.8, false)),
        hard(0.2, m(DIRT, "dirt", "dirt", [0.40, 0.27, 0.16], 1500.0, 0.7, false)),
        hard(0.2, m(GRASS, "grass", "grass", srgb(98, 128, 63), 1400.0, 0.7, false)),
        hard(0.1, m(SAND, "sand", "sand", [0.80, 0.72, 0.50], 1600.0, 0.6, false)),
        wood(0.4, 25.0, m(LOG, "log", "log", [0.36, 0.24, 0.13], 700.0, 0.6, false)),
        leaf(LEAVES, "leaves", "leaves", srgb(88, 120, 64)),
        wood(0.3, 15.0, m(PLANKS, "planks", "planks", [0.62, 0.46, 0.27], 600.0, 0.6, false)),
        hard(0.15, m(GRAVEL, "gravel", "gravel", [0.50, 0.48, 0.45], 1800.0, 0.8, false)),
        hard(0.0, m(WATER, "water", "water", [0.10, 0.30, 0.40], 1000.0, 0.0, true)),
        hard(0.55, m(BRICK, "brick", "brick", [0.60, 0.25, 0.20], 1900.0, 0.8, false)),
        // radiance: the colour (linear) times 5, bright enough to bloom
        Material { light: [5.0, 3.5, 1.1], hardness: 0.55, ..m(GLOW, "glow", "glowstone", [1.00, 0.85, 0.50], 2000.0, 0.8, false) },
        leaf(LEAVES_PINK, "leaves_pink", "pink leaves", srgb(226, 142, 162)),
        leaf(LEAVES_COPPER, "leaves_copper", "copper leaves", srgb(180, 56, 30)),
        flower(FLOWER_YELLOW, "flower_yellow", "yellow flower", srgb(254, 211, 102)),
        flower(FLOWER_PURPLE, "flower_purple", "purple flower", srgb(175, 129, 224)),
        flower(FLOWER_CYAN, "flower_cyan", "cyan flower", srgb(124, 207, 211)),
        flower(FLOWER_PINK, "flower_pink", "pink flower", srgb(246, 151, 200)),
        flower(FLOWER_CENTRE, "flower_centre", "flower centre", srgb(108, 73, 57)),
        m(PATH, "path", "path", srgb(195, 145, 90), 1600.0, 0.7, false),
        wood(0.4, 25.0, m(BARK_BIRCH, "bark_birch", "birch bark", srgb(222, 216, 203), 650.0, 0.6, false)),
        wood(0.4, 20.0, m(BARK_PINE, "bark_pine", "pine bark", srgb(112, 66, 44), 550.0, 0.6, false)),
        leaf(LEAVES_PINE, "leaves_pine", "pine needles", srgb(42, 81, 64)),
        leaf(LEAVES_BIRCH, "leaves_birch", "birch leaves", srgb(122, 154, 52)),
        leaf(LEAVES_AUTUMN, "leaves_autumn", "autumn leaves", srgb(201, 127, 34)),
        wood(0.05, 4.0, m(MOSS, "moss", "moss", srgb(92, 125, 52), 400.0, 0.7, false)),
        wood(0.05, 3.0, m(MUSHROOM_CAP, "mushroom_cap", "mushroom cap", srgb(192, 38, 32), 300.0, 0.5, false)),
        wood(0.05, 3.0, m(MUSHROOM_STEM, "mushroom_stem", "mushroom stem", srgb(232, 222, 196), 300.0, 0.5, false)),
        flower(STEM, "stem", "stem", srgb(78, 128, 52)),
        flower(FLOWER_WHITE, "flower_white", "white flower", srgb(244, 242, 232)),
        flower(FLOWER_RED, "flower_red", "red flower", srgb(214, 44, 40)),
        flower(FLOWER_BLUE, "flower_blue", "blue flower", srgb(86, 118, 222)),
        flower(BERRY, "berry", "berry", srgb(170, 24, 40)),
        flower(REED, "reed", "reed", srgb(118, 140, 66)),
        flower(CATTAIL, "cattail", "cattail", srgb(96, 62, 38)),
        flower(FLOWER_DARK, "flower_dark", "dark flower centre", srgb(32, 26, 30)),
        wood(0.4, 30.0, m(BARK_PLANE, "bark_plane", "plane bark", srgb(140, 131, 104), 650.0, 0.6, false)),
        leaf(LEAVES_WILLOW, "leaves_willow", "willow leaves", srgb(124, 146, 72)),
        // what burns turns to embers (glowing, lighting what is near) and
        // then to nothing; embers that water puts out turn to char
        Material { light: [1.6, 0.5, 0.1], hardness: 0.05, flame: 0.42, ..m(EMBER, "ember", "embers", srgb(150, 50, 20), 300.0, 0.5, false) },
        hard(0.1, m(CHAR, "char", "char", srgb(34, 30, 28), 300.0, 0.6, false)),
        hard(0.05, m(SNOW, "snow", "snow", srgb(236, 240, 246), 400.0, 0.3, false)),
        hard(0.5, m(SANDSTONE, "sandstone", "sandstone", srgb(167, 112, 80), 2300.0, 0.75, false)),
        leaf(LEAVES_LIME, "leaves_lime", "lime leaves", srgb(126, 148, 54)),
        flower(FLOWER_ORANGE, "flower_orange", "orange flower", srgb(246, 128, 24)),
        wood(0.4, 25.0, m(HEARTWOOD, "heartwood", "fresh wood", srgb(226, 176, 112), 650.0, 0.6, false)),
        wood(0.4, 25.0, m(POST, "post", "hewn post", srgb(127, 72, 41), 700.0, 0.6, false)),
        wood(0.4, 25.0, m(BEAM_X, "beam_x", "hewn beam", srgb(133, 78, 44), 700.0, 0.6, false)),
        wood(0.4, 25.0, m(BEAM_Z, "beam_z", "hewn beam", srgb(133, 78, 44), 700.0, 0.6, false)),
        hard(0.0, m(WATERFALL, "waterfall", "falling water", srgb(196, 222, 232), 1000.0, 0.0, true)),
        hard(0.0, m(WHITEWATER, "whitewater", "white water", srgb(236, 244, 248), 300.0, 0.0, true)),
    ]
}

/// Does this material stop a ray / count as solid for picking & collision?
#[inline]
pub fn blocks_ray(m: MaterialId) -> bool {
    m != ids::AIR && !is_water(m)
}

/// Water, standing or falling.
pub const WATERS: [MaterialId; 3] = [ids::WATER, ids::WATERFALL, ids::WHITEWATER];

#[inline]
pub fn is_water(m: MaterialId) -> bool {
    m == ids::WATER || is_falling(m)
}

/// Water in the air.
#[inline]
pub fn is_falling(m: MaterialId) -> bool {
    m == ids::WATERFALL || m == ids::WHITEWATER
}

/// Does nothing stand in a cell of this: air, or water that only falls
/// through it and gives way to whatever comes there?
#[inline]
pub fn is_empty(m: MaterialId) -> bool {
    m == ids::AIR || is_falling(m)
}

/// Does this material stop the walking player? Everything that stops a ray
/// except foliage: the player walks through leaves, flowers and reeds (they
/// still stop rays, cast shadows, can be dug and fall with what holds them).
#[inline]
pub fn blocks_player(m: MaterialId) -> bool {
    blocks_ray(m) && !is_foliage(m)
}

/// Foliage (see [`Material::foliage`]) without building the catalog.
#[inline]
pub fn is_foliage(m: MaterialId) -> bool {
    use ids::*;
    if m >= FIRST_CUSTOM {
        let slot = (m - FIRST_CUSTOM) as usize;
        return CUSTOM_FOLIAGE.get(slot / 64).is_some_and(|w| w.load(Ordering::Relaxed) & (1 << (slot % 64)) != 0);
    }
    matches!(m, LEAVES | LEAVES_PINK | LEAVES_COPPER | LEAVES_PINE | LEAVES_BIRCH | LEAVES_AUTUMN | LEAVES_WILLOW | LEAVES_LIME)
        || (FLOWER_YELLOW..=FLOWER_CENTRE).contains(&m)
        || (STEM..=FLOWER_DARK).contains(&m)
        || m == FLOWER_ORANGE
}

/// Whether a cell of this keeps its place in the wind, and holds what grows
/// next to it: all that is neither air nor part of a plant, worked wood too.
#[inline]
pub fn holds_still(m: MaterialId) -> bool {
    use ids::*;
    m != AIR
        && !is_foliage(m)
        && !matches!(m, LOG | BARK_BIRCH | BARK_PINE | BARK_PLANE | HEARTWOOD | CHAR | MOSS | MUSHROOM_CAP | MUSHROOM_STEM | BERRY | REED | CATTAIL)
}

/// Materials the player can place, in hotbar order.
pub const PLACEABLE: [MaterialId; 9] = [ids::STONE, ids::DIRT, ids::GRASS, ids::SAND, ids::PLANKS, ids::LOG, ids::BRICK, ids::GLOW, ids::WATER];

#[cfg(test)]
mod tests {
    use super::*;

    /// Ids and keys are unique and ids never move (the catalog only grows).
    #[test]
    fn catalog_ids_and_keys_are_stable() {
        let c = builtin();
        assert!(c.len() <= FIRST_CUSTOM as usize);
        for (i, m) in c.iter().enumerate() {
            assert_eq!(m.id as usize, i, "{} out of place", m.key);
            assert!(m.key.is_ascii() && !m.key.contains(' '), "{}", m.key);
            assert_eq!(c.iter().filter(|o| o.key == m.key).count(), 1, "{}", m.key);
        }
        assert_eq!(c[ids::GLOW as usize].key, "glow");
        assert_eq!(c[ids::PATH as usize].key, "path");
        assert_eq!(c[ids::FLOWER_DARK as usize].key, "flower_dark");
        for m in &c {
            assert_eq!(is_foliage(m.id), m.foliage, "{}", m.key);
            assert_eq!(hardness(m.id), m.hardness, "{}", m.key);
            assert!((0.0..=1.0).contains(&m.hardness), "{}", m.key);
        }
        assert!(hardness(ids::STONE) > hardness(ids::PLANKS) && hardness(ids::PLANKS) > hardness(ids::SAND));
        for m in &c {
            assert_eq!(burn(m.id), m.burn, "{}", m.key);
        }
        assert!(burn(ids::LOG) > burn(ids::LEAVES) && burn(ids::LEAVES) > 0.0 && burn(ids::STONE) == 0.0);
        assert!(burn(ids::EMBER) == 0.0 && get(ids::EMBER).unwrap().emits());
    }
}
