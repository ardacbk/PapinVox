//! The command line of a game: flags (`--native`) and flags with values
//! (`--seed 7`).

/// The arguments the process was started with, without its own name.
#[derive(Clone, Debug, Default)]
pub struct Args(Vec<String>);

impl Args {
    pub fn from_env() -> Self {
        Self(std::env::args().skip(1).collect())
    }

    pub fn new(args: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self(args.into_iter().map(Into::into).collect())
    }

    fn at(&self, flag: &str) -> Option<usize> {
        self.0.iter().position(|a| a == flag)
    }

    /// Is `flag` there?
    pub fn has(&self, flag: &str) -> bool {
        self.at(flag).is_some()
    }

    /// The `n` values after `flag`, None without the flag or with fewer.
    pub fn values(&self, flag: &str, n: usize) -> Option<&[String]> {
        let i = self.at(flag)? + 1;
        self.0.get(i..i + n).filter(|v| v.iter().all(|s| !s.starts_with("--")))
    }

    /// The value after `flag`.
    pub fn value(&self, flag: &str) -> Option<&str> {
        self.values(flag, 1).map(|v| v[0].as_str())
    }

    /// The value after `flag`, or `default` when the flag stands alone;
    /// None without the flag.
    pub fn value_or<'a>(&'a self, flag: &str, default: &'a str) -> Option<&'a str> {
        self.has(flag).then(|| self.value(flag).unwrap_or(default))
    }

    /// The value after `flag` read as a `T`: `Ok(None)` without the flag.
    pub fn parse<T: std::str::FromStr>(&self, flag: &str, what: &str) -> Result<Option<T>, String> {
        if !self.has(flag) {
            return Ok(None);
        }
        self.value(flag).and_then(|v| v.parse().ok()).map(Some).ok_or_else(|| format!("{flag} needs {what}"))
    }
}

/// End the process with a message about its command line.
pub fn refuse(message: impl std::fmt::Display) -> ! {
    eprintln!("{message}");
    std::process::exit(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_and_values() {
        let a = Args::new(["--native", "--shot", "--seed", "7", "--at", "1", "-2", "3", "--scene", "vale"]);
        assert!(a.has("--native") && !a.has("--free"));
        assert_eq!(a.value_or("--shot", "shots"), Some("shots"));
        assert_eq!(a.value_or("--scene", ""), Some("vale"));
        assert_eq!(a.value_or("--bench", "x"), None);
        assert_eq!(a.parse("--seed", "a number"), Ok(Some(7u32)));
        assert_eq!(a.parse::<u32>("--none", "a number"), Ok(None));
        assert_eq!(a.parse::<u32>("--scene", "a number"), Err("--scene needs a number".into()));
        assert_eq!(a.values("--at", 3).map(<[_]>::len), Some(3));
        assert_eq!(a.values("--at", 4), None);
    }
}
