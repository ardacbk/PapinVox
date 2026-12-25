//! Named save slots, autosaves and recovery from damaged files.
//!
//! A slot is a checkpoint file `<name>.vxs` in the saves folder
//! ([`Saves::dir`]). Saving over a slot first keeps the file that was there
//! as `<name>.vxs.bak` (when it is whole), then writes the new one
//! atomically. Loading a slot whose file is missing, cut short or damaged
//! (it fails the checksum) falls back to that backup and says so.
//!
//! Autosaves go to `autosave-1.vxs`, `autosave-2.vxs`, ... in turn, every
//! [`Saves::autosave_minutes`] of play (paused time does not count), always
//! over the oldest one: a crash while one is being written leaves the
//! others whole, and each write is atomic besides.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use papinvox_core::save::{read_header, write_atomic, CheckpointInfo};

use crate::{Engine, Game};

/// The file name ending of a slot.
pub const EXTENSION: &str = "vxs";
/// What a backup adds to the slot's file name.
pub const BACKUP_SUFFIX: &str = ".bak";
/// The name autosave slots start with (`autosave-1`, `autosave-2`, ...).
pub const AUTOSAVE_PREFIX: &str = "autosave-";

/// Where slots go and how often the game saves itself.
#[derive(Clone, Debug)]
pub struct Saves {
    /// The saves folder. [`crate::run`] sets it from [`crate::Config::saves_dir`];
    /// an engine built by hand has none until a game sets it (the slot
    /// functions then use `saves`, and autosaves are off).
    pub dir: Option<PathBuf>,
    /// Optional shared location for the model shelf, otherwise a `plans`
    /// subfolder of the saves folder.
    pub plans_dir: Option<PathBuf>,
    /// Minutes of play between two autosaves; 0 turns them off.
    pub autosave_minutes: f32,
    /// How many autosave files take turns (at least 1).
    pub autosave_files: usize,
    /// Seconds played since the last autosave.
    since: f32,
}

impl Default for Saves {
    fn default() -> Self {
        Self { dir: None, plans_dir: None, autosave_minutes: 5.0, autosave_files: 2, since: 0.0 }
    }
}

impl Saves {
    /// The folder the slot functions use.
    pub fn folder(&self) -> PathBuf {
        self.dir.clone().unwrap_or_else(|| PathBuf::from("saves"))
    }

    /// The file of slot `name` (checked with [`slot_name`]).
    pub fn path(&self, name: &str) -> Result<PathBuf, String> {
        Ok(self.folder().join(format!("{}.{EXTENSION}", slot_name(name)?)))
    }

    /// Seconds of play until the next autosave (`None` while they are off).
    pub fn autosave_in(&self) -> Option<f32> {
        (self.dir.is_some() && self.autosave_minutes > 0.0).then(|| (self.autosave_minutes * 60.0 - self.since).max(0.0))
    }
}

/// One slot as [`Engine::list_slots`] finds it.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotInfo {
    /// The slot's name (its file name without `.vxs`).
    pub name: String,
    /// The file read: the slot's own, or its backup when that is all there is.
    pub path: PathBuf,
    /// The tick it was saved at (0 when the file cannot be read).
    pub tick: u64,
    /// File size in bytes.
    pub bytes: u64,
    /// When the file was written.
    pub modified: SystemTime,
    /// One of the autosave files.
    pub autosave: bool,
    /// Only the backup is there (the slot's own file is missing).
    pub backup_only: bool,
    /// Why the file cannot be loaded, if it cannot (loading the slot then
    /// tries its backup).
    pub damaged: Option<String>,
}

impl SlotInfo {
    /// Seconds of simulation the save holds.
    pub fn play_time_s(&self) -> f64 {
        self.tick as f64 * papinvox_core::sim::DT
    }
}

/// What [`Engine::load_slot`] did.
#[derive(Clone, Debug)]
pub struct Loaded {
    pub info: CheckpointInfo,
    /// The slot's own file could not be used and its backup was loaded.
    pub from_backup: bool,
    /// Why the slot's own file was not used (with `from_backup`).
    pub problem: Option<String>,
}

/// A slot name as given, trimmed, if it can be a file name everywhere:
/// 1 to 40 letters, digits, spaces, `-`, `_`, `(`, `)` or `.`, not starting
/// with a dot.
pub fn slot_name(name: &str) -> Result<String, String> {
    let n = name.trim();
    if n.is_empty() || n.chars().count() > 40 {
        return Err("a slot name has 1 to 40 characters".into());
    }
    if n.starts_with('.') || !n.chars().all(|c| c.is_alphanumeric() || " -_().".contains(c)) {
        return Err(format!("'{n}': use letters, digits, spaces and - _ ( ) . in slot names"));
    }
    Ok(n.to_string())
}

/// The backup file of `path`.
pub fn backup_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(BACKUP_SUFFIX);
    s.into()
}

/// Can this file be loaded (whole, checksum right, a version this build
/// reads)? The reason when not.
fn check(path: &Path) -> Result<(Vec<u8>, u64), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let (_, tick) = read_header(&bytes)?;
    Ok((bytes, tick))
}

/// Write `bytes` to `path`, keeping the whole file that was there as its
/// backup ([`backup_path`]); a damaged one does not replace a good backup.
/// Creates the folder.
pub fn write_with_backup(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    }
    if path.exists() && check(path).is_ok() {
        std::fs::rename(path, backup_path(path)).map_err(|e| format!("cannot keep the backup of {}: {e}", path.display()))?;
    }
    write_atomic(path, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// Read a save, falling back to its backup when the file itself is missing
/// or damaged: the bytes, whether they are the backup's, and what was wrong
/// with the file.
pub fn read_with_fallback(path: &Path) -> Result<(Vec<u8>, bool, Option<String>), String> {
    match check(path) {
        Ok((bytes, _)) => Ok((bytes, false, None)),
        Err(e) => match check(&backup_path(path)) {
            Ok((bytes, _)) => Ok((bytes, true, Some(e))),
            Err(b) if backup_path(path).exists() => Err(format!("{e}; the backup cannot be used either: {b}")),
            Err(_) => Err(e),
        },
    }
}

fn info(name: String, path: PathBuf, autosave: bool, backup_only: bool) -> Option<SlotInfo> {
    let meta = std::fs::metadata(&path).ok()?;
    let (tick, damaged) = match check(&path) {
        Ok((_, t)) => (t, None),
        Err(e) => (0, Some(e)),
    };
    Some(SlotInfo { name, path, tick, bytes: meta.len(), modified: meta.modified().unwrap_or(SystemTime::UNIX_EPOCH), autosave, backup_only, damaged })
}

/// The slots in `dir`, newest first.
pub fn list(dir: &Path) -> Vec<SlotInfo> {
    let Ok(entries) = std::fs::read_dir(dir) else { return vec![] };
    let mut names: Vec<(String, bool)> = vec![];
    for e in entries.flatten() {
        let file = e.file_name().to_string_lossy().into_owned();
        let main = format!(".{EXTENSION}");
        let bak = format!(".{EXTENSION}{BACKUP_SUFFIX}");
        if let Some(n) = file.strip_suffix(&main) {
            names.push((n.to_string(), false));
        } else if let Some(n) = file.strip_suffix(&bak) {
            names.push((n.to_string(), true));
        }
    }
    names.sort();
    let mut out: Vec<SlotInfo> = vec![];
    for (name, is_backup) in &names {
        // a backup is listed only when the slot's own file is gone
        if *is_backup && names.contains(&(name.clone(), false)) {
            continue;
        }
        let path = dir.join(format!("{name}.{EXTENSION}"));
        let path = if *is_backup { backup_path(&path) } else { path };
        if let Some(i) = info(name.clone(), path, name.starts_with(AUTOSAVE_PREFIX), *is_backup) {
            out.push(i);
        }
    }
    out.sort_by(|a, b| b.modified.cmp(&a.modified).then_with(|| a.name.cmp(&b.name)));
    out
}

/// Time since `t` for the screen: "just now", "5 min ago", "3 h ago", "2 days ago".
pub fn age(t: SystemTime) -> String {
    let s = SystemTime::now().duration_since(t).map_or(0, |d| d.as_secs());
    match s {
        0..60 => "just now".into(),
        60..3600 => format!("{} min ago", s / 60),
        3600..86400 => format!("{} h ago", s / 3600),
        _ => format!("{} days ago", s / 86400),
    }
}

impl Engine {
    /// Save the whole state ([`Engine::save`]) into the slot `name`,
    /// keeping the slot's previous file as its backup.
    pub fn save_slot<G: Game>(&mut self, game: &G, name: &str) -> Result<SlotInfo, String> {
        let path = self.saves.path(name)?;
        write_with_backup(&path, &self.save(game))?;
        info(slot_name(name)?, path, name.trim().starts_with(AUTOSAVE_PREFIX), false).ok_or_else(|| "the save was written but cannot be read back".into())
    }

    /// Load the slot `name` ([`Engine::load`]). A missing, cut short or
    /// damaged file falls back to the slot's backup ([`Loaded::from_backup`]).
    pub fn load_slot<G: Game>(&mut self, game: &mut G, name: &str) -> Result<Loaded, String> {
        let path = self.saves.path(name)?;
        let (bytes, from_backup, problem) = read_with_fallback(&path)?;
        let info = self.load(game, &bytes)?;
        Ok(Loaded { info, from_backup, problem })
    }

    /// The slots in the saves folder, newest first (autosaves among them).
    pub fn list_slots(&self) -> Vec<SlotInfo> {
        list(&self.saves.folder())
    }

    /// Delete the slot `name` and its backup.
    pub fn delete_slot(&self, name: &str) -> Result<(), String> {
        let path = self.saves.path(name)?;
        let mut found = false;
        for p in [backup_path(&path), path.clone()] {
            if p.exists() {
                std::fs::remove_file(&p).map_err(|e| format!("cannot delete {}: {e}", p.display()))?;
                found = true;
            }
        }
        if found {
            Ok(())
        } else {
            Err(format!("there is no slot '{}'", name.trim()))
        }
    }

    /// Save into the autosave file whose turn it is (the oldest one, or one
    /// not written yet).
    pub fn autosave<G: Game>(&mut self, game: &G) -> Result<SlotInfo, String> {
        self.saves.since = 0.0;
        let dir = self.saves.folder();
        let n = self.saves.autosave_files.max(1);
        let names: Vec<String> = (1..=n).map(|i| format!("{AUTOSAVE_PREFIX}{i}")).collect();
        let modified = |name: &String| std::fs::metadata(dir.join(format!("{name}.{EXTENSION}"))).and_then(|m| m.modified()).ok();
        // the first one missing, else the oldest
        let name = names.iter().find(|n| modified(n).is_none()).or_else(|| names.iter().min_by_key(|n| modified(n))).unwrap().clone();
        let path = dir.join(format!("{name}.{EXTENSION}"));
        std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        write_atomic(&path, &self.save(game)).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        info(name, path, true, false).ok_or_else(|| "the autosave was written but cannot be read back".into())
    }

    /// Count played time and autosave when it is due (once a frame).
    pub(crate) fn autosave_due<G: Game>(&mut self, game: &G, dt: f32) {
        if self.saves.dir.is_none() || self.saves.autosave_minutes <= 0.0 || self.paused() {
            return;
        }
        self.saves.since += dt.clamp(0.0, 1.0);
        // (nobody asked for it, so nobody waits for what is being drawn up)
        if self.saves.since < self.saves.autosave_minutes * 60.0 || self.builder_busy() {
            return;
        }
        self.status = match self.autosave(game) {
            Ok(s) => format!("autosaved ({})", s.name),
            Err(e) => format!("autosave failed: {e}"),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_names() {
        assert_eq!(slot_name("  My castle (2) ").unwrap(), "My castle (2)");
        for bad in ["", "   ", "../up", "a/b", "c:", ".hidden", "x".repeat(41).as_str()] {
            assert!(slot_name(bad).is_err(), "{bad:?}");
        }
    }
}
