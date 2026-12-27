// Compiles kernels/kernels.hip, which includes the other files there, to a device code object and links the HIP runtime.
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

    // the same source with its macros expanded, for the parameters of every kernel
    let expanded = Command::new(format!("{sdk}/{CLANG}"))
        .args(["-x", "hip", "--cuda-device-only", "-std=c++17", "-E", "-P"])
        .arg(format!("--offload-arch={arch}"))
        .arg(format!("--rocm-path={sdk}/_rocm_sdk_devel"))
        .arg(format!("-I{sdk}/_rocm_sdk_core/include"))
        .arg("kernels/kernels.hip")
        .output()
        .expect("cannot run the ROCm clang++ a second time");
    assert!(expanded.status.success(), "kernel preprocessing failed");
    let table = signatures(&String::from_utf8_lossy(&expanded.stdout));
    std::fs::write(PathBuf::from(env::var("OUT_DIR").unwrap()).join("signatures.rs"), table).expect("cannot write the kernel signatures");

    println!("cargo:rustc-link-search=native={sdk}/_rocm_sdk_devel/lib");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{sdk}/_rocm_sdk_core/lib");
}

/// Every kernel with its parameters, as the Rust source of a list of (name, parameters); see `Param` in src/hip/args.rs.
fn signatures(source: &str) -> String {
    let mut out = String::from("&[\n");
    for part in source.split("__attribute__((global)) void elb_").skip(1) {
        let (name, rest) = part.split_once('(').expect("a kernel without parameters");
        let (params, _) = rest.split_once(')').expect("a kernel's parameters do not end");
        out += &format!("    (\"elb_{}\", &[", name.trim());
        for p in params.split(',') {
            let words = p.replace('*', " * ");
            let words: Vec<&str> = words.split_whitespace().collect();
            // the name is last; what a pointer points at comes before its star
            let words = &words[..words.len() - 1];
            let star = words.iter().rposition(|w| *w == "*");
            let target = &words[..star.unwrap_or(words.len())];
            let stars = target.iter().filter(|w| **w == "*").count();
            let written = star.is_some() && if stars > 0 { target.last() != Some(&"const") } else { !target.contains(&"const") };
            let base = *target.iter().find(|w| **w != "const").expect("a parameter without a type");
            let kind = match base {
                _ if stars > 0 => 'l',
                "uint8_t" => 'b',
                "int8_t" => 'c',
                "uint16_t" | "_Float16" => 'h',
                "int" => 'i',
                "unsigned" => 'u',
                "float" => 'f',
                "size_t" | "uint64_t" => 'l',
                "elb_u128" => 'x',
                other => panic!("elb_{name}: build.rs does not know the parameter type {other}"),
            };
            let alone = words.contains(&"__restrict__");
            out += &format!("Param {{ kind: b'{kind}', pointer: {}, written: {written}, alone: {alone} }}, ", star.is_some());
        }
        out += "]),\n";
    }
    out + "]\n"
}
