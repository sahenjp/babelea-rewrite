use std::{env, path::PathBuf, process::Command};

fn run(cmd: &mut Command) {
    let status = cmd.status().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
    assert!(status.success(), "{cmd:?} failed");
}

fn main() {
    println!("cargo:rerun-if-changed=src/lex.c");
    println!("cargo:rerun-if-env-changed=CC");
    assert_eq!(env::var("CARGO_CFG_TARGET_ARCH").unwrap(), "x86_64", "only x86-64 with AVX2 is supported");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let (obj, lib) = (out.join("lex.o"), out.join("libbablex.a"));
    let cc = env::var("CC").unwrap_or_else(|_| "cc".into());
    run(Command::new(cc)
        .args(["-std=gnu11", "-O3", "-mavx2", "-mbmi", "-mbmi2", "-fPIC", "-Wall", "-Wextra", "-Werror", "-c"])
        .arg("src/lex.c")
        .arg("-o")
        .arg(&obj));
    let _ = std::fs::remove_file(&lib);
    run(Command::new("ar").arg("crs").arg(&lib).arg(&obj));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=bablex");
}
