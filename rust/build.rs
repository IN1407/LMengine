fn main() {
    #[cfg(all(feature = "python", target_os = "macos"))]
    {
        println!("cargo:rustc-cdylib-link-arg=-undefined");
        println!("cargo:rustc-cdylib-link-arg=dynamic_lookup");
    }
    #[cfg(feature = "gguf")]
    native_bridge();
}

#[cfg(feature = "gguf")]
fn native_bridge() {
    use std::path::PathBuf;
    println!("cargo:rerun-if-env-changed=LMENGINE_NATIVE_DIR");
    let bin = PathBuf::from(
        std::env::var_os("LMENGINE_NATIVE_DIR")
            .expect("build via bin/lmengine build-rust --backend cpu (or metal/cuda)"),
    );
    for path in [
        "rust/llama_bridge.cpp",
        "llama.cpp/include/llama.h",
        "llama.cpp/common/chat.h",
        "llama.cpp/common/fit.h",
        "llama.cpp/common/sampling.h",
        "llama.cpp/common/common.h",
    ] {
        println!("cargo:rerun-if-changed={path}");
    }
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .includes([
            "llama.cpp/include",
            "llama.cpp/common",
            "llama.cpp/ggml/include",
            "llama.cpp/vendor",
        ])
        .file("rust/llama_bridge.cpp")
        .compile("lmengine_bridge");
    println!("cargo:rustc-link-search=native={}", bin.display());
    println!("cargo:rustc-link-lib=dylib=llama-common");
    println!("cargo:rustc-link-lib=dylib=llama");
    // Debug test harnesses run under target/, outside the installed worker's
    // directory. Keep release workers relocatable next to the native libraries.
    if cfg!(unix) && std::env::var("PROFILE").as_deref() == Ok("debug") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", bin.display());
    }
    if cfg!(target_os = "macos") {
        println!("cargo:rustc-link-arg-bin=lmengine-gguf=-Wl,-rpath,@loader_path");
    } else if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-arg-bin=lmengine-gguf=-Wl,-rpath,$ORIGIN");
    }
}
