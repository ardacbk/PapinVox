//! Generated land kept on disk between starts (see [`papinvox_core::cache`]):
//! the world and the coarse levels of the first view. A file is used only
//! by the same build of the program with the same parameters; anything else
//! (another build, a damaged file, no folder) and the land is made as always.

use std::path::PathBuf;

use papinvox_core::cache::{self, Store};
use papinvox_core::gen::GenParams;
use papinvox_core::world::World;

/// Bytes the cache folder may hold. The default landscape at 2.5 cm: the
/// world 103 MB and its coarse levels 133 MB (compressed).
pub const CAP_BYTES: u64 = 400 << 20;

/// What a game hands the engine about a world made from parameters, for
/// the first view's coarse levels to be kept too (see
/// [`crate::Engine::land_cache`]).
#[derive(Clone)]
pub struct LandCache {
    pub store: Store,
    /// The key the world is kept under.
    pub world_key: u64,
    /// The world's revision as generated: the levels are kept only of the
    /// world as made.
    pub revision: u64,
    /// The world as made, still to be written (it was not in the cache).
    pub unwritten: Option<std::sync::Arc<World>>,
}

/// The cache folder: `PAPINVOX_CACHE` if set (`0` or `off`: none), else the
/// system's cache folder for programs.
pub fn store() -> Option<Store> {
    let dir = match std::env::var_os("PAPINVOX_CACHE") {
        Some(v) if v == "0" || v == "off" => return None,
        Some(v) => PathBuf::from(v),
        None => system_dir()?.join("PapinVox").join("land"),
    };
    Some(Store { dir, cap: CAP_BYTES })
}

fn system_dir() -> Option<PathBuf> {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if cfg!(windows) {
        var("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        var("HOME").map(|h| h.join("Library").join("Caches"))
    } else {
        var("XDG_CACHE_HOME").or_else(|| var("HOME").map(|h| h.join(".cache")))
    }
}

/// This build of the program: its length and time of writing (a file made
/// by another build is never read, even if the generator's version number
/// was not raised).
fn build_id() -> Vec<u8> {
    let meta = std::env::current_exe().and_then(std::fs::metadata);
    let mut id = Vec::new();
    if let Ok(m) = meta {
        id.extend_from_slice(&m.len().to_le_bytes());
        if let Ok(t) = m.modified().map(|t| t.duration_since(std::time::UNIX_EPOCH).unwrap_or_default()) {
            id.extend_from_slice(&t.as_nanos().to_le_bytes());
        }
    }
    id
}

/// The key of the world made from `p` by this build.
pub fn world_key(p: &GenParams) -> u64 {
    cache::key(&[
        b"world",
        &papinvox_core::gen::GENERATOR_VERSION.to_le_bytes(),
        &papinvox_core::material::CATALOG_VERSION.to_le_bytes(),
        &papinvox_core::save::FORMAT_VERSION.to_le_bytes(),
        format!("{p:?}").as_bytes(),
        &build_id(),
    ])
}

/// The world made from `p`: read from the cache when it is there, else
/// made with `generate` (and to be written: [`LandCache::unwritten`]).
/// Also whether it was read.
pub fn world(p: &GenParams, generate: impl FnOnce() -> World) -> (World, Option<LandCache>, bool) {
    let Some(store) = store() else { return (generate(), None, false) };
    let key = world_key(p);
    if let Some(w) = store.read("world", key).and_then(|b| cache::world_from_bytes(&b, key)) {
        // the first view's land past the box needs the distant tree
        // models: drawn now, while the engine is made on few cores
        std::thread::spawn(|| papinvox_core::flora::prepare_far_trees(papinvox_core::res()));
        let revision = w.revision;
        return (w, Some(LandCache { store, world_key: key, revision, unwritten: None }), true);
    }
    let w = generate();
    let snapshot = std::sync::Arc::new(w.snapshot());
    (w, Some(LandCache { store, world_key: key, revision: snapshot.revision, unwritten: Some(snapshot) }), false)
}
