// Compiles kernels/kernels.hip to a device code object and links the HIP runtime.
// The ROCm kit is AMD's pip packages (rocm-sdk-core, rocm-sdk-devel). ELBOW_ROCM_SDK names the site-packages
// directory that holds them; without it ./rocm (made by install.sh) and ~/.local are searched.
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const CLANG: &str = "_rocm_sdk_devel/llvm/bin/clang++";

fn find_sdk() -> Option<PathBuf> {
    let home = env::var("HOME").unwrap_or_default();
    let here = env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    [Path::new(&here).join("rocm/lib"), Path::new(&home).join(".local/lib")]
        .iter()
        .filter_map(|lib| std::fs::read_dir(lib).ok())
        .flat_map(|dirs| dirs.flatten().map(|d| d.path().join("site-packages")))
        .find(|site| site.join(CLANG).exists())
}

fn main() {
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=ELBOW_ROCM_SDK");
    println!("cargo:rerun-if-env-changed=ELBOW_GPU_ARCH");

    let sdk = env::var("ELBOW_ROCM_SDK").map(PathBuf::from).ok().or_else(find_sdk);
    let sdk = sdk.expect("no ROCm kit found: run ./install.sh, or set ELBOW_ROCM_SDK to the site-packages directory that holds _rocm_sdk_devel");
    let sdk = sdk.display();
    let arch = env::var("ELBOW_GPU_ARCH").unwrap_or_else(|_| "gfx1201".to_string());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("kernels.co");

    let status = Command::new(format!("{sdk}/{CLANG}"))
        .args(["-x", "hip", "--cuda-device-only", "-O3", "-std=c++17", "-Wall", "-Werror", "-Wno-unused-function"])
        .arg(format!("--offload-arch={arch}"))
        .arg(format!("--rocm-path={sdk}/_rocm_sdk_devel"))
        .arg(format!("-I{sdk}/_rocm_sdk_core/include"))
        .arg("kernels/kernels.hip")
        .arg("-o")
        .arg(&out)
        .status()
        .expect("cannot run the ROCm clang++ (is ELBOW_ROCM_SDK right?)");
    assert!(status.success(), "kernel compile failed");

    println!("cargo:rustc-link-search=native={sdk}/_rocm_sdk_devel/lib");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{sdk}/_rocm_sdk_core/lib");
}
