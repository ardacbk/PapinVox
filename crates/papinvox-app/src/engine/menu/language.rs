//! Text for the built-in interface. Keys and gameplay data always keep
//! their original spelling, including in replays, save files and bindings.
use super::*;
use std::collections::HashMap;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::engine) enum Language {
    English,
    Turkish,
    Localized(&'static HashMap<&'static str, &'static str>),
}

impl Language {
    pub(super) fn is_turkish(self) -> bool {
        self != Self::English
    }
    pub(super) fn system() -> Self {
        static LANGUAGE: OnceLock<Language> = OnceLock::new();
        *LANGUAGE.get_or_init(|| {
            #[cfg(windows)]
            {
                #[link(name = "kernel32")]
                extern "system" {
                    fn GetUserDefaultUILanguage() -> u16;
                }
                // SAFETY: this argument-free Win32 query has no pointer,
                // handle, threading or initialization requirements.
                let id = unsafe { GetUserDefaultUILanguage() };
                if (id & 0x03ff) == 0x1f {
                    return Self::Turkish;
                }
            }
            for key in ["LC_ALL", "LC_MESSAGES", "LANG"] {
                if let Ok(lang) = std::env::var(key) {
                    if lang.is_empty() {
                        continue;
                    }
                    if lang.split(['_', '-', '.']).next().is_some_and(|s| s.eq_ignore_ascii_case("tr")) {
                        return Self::Turkish;
                    }
                    break;
                }
            }
            Self::English
        })
    }

    pub(in crate::engine) fn text(self, s: &str) -> &str {
        if self == Self::English {
            return s;
        }
        if let Self::Localized(map) = self {
            if let Some(v) = map.get(s) {
                return v;
            }
        }
        static TABLE: OnceLock<HashMap<&str, &str>> = OnceLock::new();
        let table = TABLE.get_or_init(|| include_str!("tr.tsv").lines().filter_map(|l| l.split_once('\t')).collect());
        table.get(s).copied().unwrap_or(s)
    }
}

impl Engine {
    pub fn turkish_ui(&self) -> bool {
        self.language().is_turkish()
    }
    /// Install game captions for Turkish mode, overriding the built-in fallback.
    pub fn set_turkish_translations(&mut self, map: &'static HashMap<&'static str, &'static str>) {
        self.translations = Some(map);
    }
    pub(in crate::engine) fn language(&self) -> Language {
        let base = match self.setting("ui.language") {
            Some("en") => Language::English,
            Some("tr") => Language::Turkish,
            _ => Language::system(),
        };
        if base.is_turkish() {
            self.translations.map_or(base, Language::Localized)
        } else {
            base
        }
    }

    /// Short heading in the current language, clockwise from north.
    pub fn compass(&self, bearing: f32) -> &'static str {
        let i = ((bearing.rem_euclid(360.) + 22.5) / 45.) as usize % 8;
        if self.language() == Language::English {
            ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][i]
        } else {
            self.ui_text(["North", "Northeast", "East", "Southeast", "South", "Southwest", "West", "Northwest"][i])
        }
    }

    /// Translate a built-in caption for use in a compound label. Unknown
    /// strings pass through. Set `ui.language` to `en` or `tr` to override
    /// the system language.
    pub fn ui_text<'a>(&self, s: &'a str) -> &'a str {
        self.language().text(s)
    }
}

impl MenuPanel<'_, '_> {
    /// Localize one caption before combining it with numbers or other text.
    pub fn translate<'a>(&self, s: &'a str) -> &'a str {
        self.canvas.lang.text(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_translations_fit_and_keys_are_unique() {
        let mut keys = std::collections::HashSet::new();
        for line in include_str!("tr.tsv").lines() {
            let (key, value) = line.split_once('\t').unwrap();
            assert!(keys.insert(key) && !value.is_empty(), "{line}");
            assert!(line.chars().all(|c| c == '\t' || Ui::draws(c)), "the font has not all of {line}");
        }
        let tr = Language::Turkish;
        for t in TOOLS.into_iter().chain([Tool::Glow, Tool::Sculpt, Tool::Modules]) {
            let title = tr.text(t.label());
            assert!(keys.contains(t.label()) && Ui::label_width(title, true) <= 81, "{title}");
            let [desc, left, right, wheel] = t.guide();
            assert!(keys.contains(desc), "{desc}");
            for action in [left, right, wheel] {
                assert!(action.is_empty() || keys.contains(action), "{action}");
                assert!(Ui::label_width(tr.text(action), false) <= 83, "{action}");
            }
        }
        assert_eq!(tr.text("Player cabin"), "Player cabin");
        assert_eq!(Language::English.text("Pick up / drop"), "Pick up / drop");
    }
}
