use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let vendor = manifest_dir.join("../../vendor/flecs");
    let flecs_c = vendor.join("flecs.c");
    let flecs_h = vendor.join("flecs.h");

    println!("cargo:rerun-if-changed={}", flecs_c.display());
    println!("cargo:rerun-if-changed={}", flecs_h.display());
    println!("cargo:rerun-if-changed=src/shim.c");

    let mut build = cc::Build::new();
    if std::env::var("PROFILE").as_deref() == Ok("release") {
        build.define("NDEBUG", None);
    }

    build
        .file(flecs_c)
        .file("src/shim.c")
        .include(&vendor)
        .flag_if_supported("-std=gnu99")
        .warnings(false)
        .compile("flecs_bench");
}
