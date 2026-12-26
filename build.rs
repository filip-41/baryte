//! Embeds `src/cli/stury.manifest` (UTF-8 active codepage, longPathAware, SegmentHeap)
//! on Windows MSVC CLI builds only; zero impact on Unix, macOS, Wasm, or library-only builds.

fn main() {
    println!("cargo:rerun-if-changed=src/cli/stury.manifest");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_CLI");
    let has_cli = std::env::var_os("CARGO_FEATURE_CLI").is_some();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if has_cli && target_os == "windows" && target_env == "msvc" {
        let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
        let manifest = std::path::Path::new(&manifest_dir)
            .join("src")
            .join("cli")
            .join("stury.manifest");
        println!("cargo:rustc-link-arg-bin=stury=/MANIFEST:EMBED");
        println!(
            "cargo:rustc-link-arg-bin=stury=/MANIFESTINPUT:{}",
            manifest.display()
        );
    }
}
