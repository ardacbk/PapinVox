//! Puts `app.manifest` in the Windows program.

fn main() {
    println!("cargo:rerun-if-changed=app.manifest");
    let target = |key: &str| std::env::var(key).unwrap_or_default();
    if target("CARGO_CFG_TARGET_OS") == "windows" && target("CARGO_CFG_TARGET_ENV") == "msvc" {
        println!("cargo:rustc-link-arg-bins=/MANIFEST:EMBED");
        println!("cargo:rustc-link-arg-bins=/MANIFESTINPUT:{}\\app.manifest", target("CARGO_MANIFEST_DIR"));
    }
}
