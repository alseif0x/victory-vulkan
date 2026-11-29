use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let dxil_build = std::env::var("DXIL_SPIRV_BUILD_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| manifest_dir.join("../../third_party/dxil-spirv/build"));

    println!("cargo:rerun-if-env-changed=DXIL_SPIRV_BUILD_DIR");
    println!("cargo:rustc-link-search=native={}", dxil_build.display());
    println!("cargo:rustc-link-lib=dylib=dxil-spirv-c-shared");
    #[cfg(target_os = "linux")]
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dxil_build.display());
}
