//! Adds the HIP runtime's directory to the program's rpath, as homura's README describes,
//! and forwards the workspace's homura crate version to `HOMURA_VERSION`.

fn workspace_version() -> String {
    let manifest = std::fs::read_to_string("../../../Cargo.toml")
        .expect("can't read root Cargo.toml for homura version");
    let mut in_workspace_package = false;
    for line in manifest.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_workspace_package = trimmed == "[workspace.package]";
        } else if in_workspace_package
            && let Some(rest) = trimmed.strip_prefix("version")
            && let Some(value) = rest.trim_start().strip_prefix('=')
        {
            return value.trim().trim_matches('"').to_owned();
        }
    }
    panic!("can't find version in [workspace.package] of root Cargo.toml");
}

fn main() {
    println!("cargo:rerun-if-env-changed=DEP_HOMURA_ROCM_LIB");
    println!("cargo:rerun-if-changed=../../../Cargo.toml");
    println!("cargo:rustc-env=HOMURA_VERSION={}", workspace_version());
    if let Ok(lib) = std::env::var("DEP_HOMURA_ROCM_LIB") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib}");
    }
}
