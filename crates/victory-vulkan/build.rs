fn main() {
    #[cfg(feature = "dxil-spirv")]
    {
        use std::path::PathBuf;
        let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
        let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        let default_subdir = if target_os == "windows" {
            "../../third_party/dxil-spirv/build-win64"
        } else {
            "../../third_party/dxil-spirv/build"
        };
        let dxil_build = std::env::var("DXIL_SPIRV_BUILD_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                let in_repo = manifest_dir.join(default_subdir);
                if in_repo.exists() {
                    in_repo
                } else {
                    // Fallback for legacy sibling `../victory-vulkan/third_party` checkouts.
                    let sibling = manifest_dir
                        .join("../../../victory-vulkan")
                        .join(default_subdir.trim_start_matches("../../"));
                    if sibling.exists() {
                        sibling
                    } else {
                        in_repo
                    }
                }
            });

        println!("cargo:rerun-if-env-changed=DXIL_SPIRV_BUILD_DIR");
        println!("cargo:rustc-link-search=native={}", dxil_build.display());
        println!("cargo:rustc-link-lib=dylib=dxil-spirv-c-shared");
        if target_os == "linux" {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dxil_build.display());
        }
    }
}
