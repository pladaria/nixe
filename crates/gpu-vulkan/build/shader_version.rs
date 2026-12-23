//! Produce a reproducible cache generation from the translator and its artifact inputs.
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, env, fs, path::Path};

const SOURCES: &[&str] = &[
    "../../vendor/lichii-ampere",
    "../shader-recompiler/Cargo.toml",
    "../shader-recompiler/src",
    "../loader/content/src/shader.rs",
    "../loader/content/src/shader",
    "../gpu/src/shader_compilation.rs",
    "../gpu/src/shader_encoding.rs",
    "../gpu/src/shader_identity.rs",
    "../gpu/src/shader_identity",
    "../gpu/src/shader_module.rs",
    "../gpu/src/shader_module",
    "../gpu-maxwell/src/shader.rs",
    "../gpu-maxwell/src/shader",
    "src/cache/linked.rs",
    "src/cache/precompile.rs",
    "src/cache/shader.rs",
    "src/cache/shader",
    "src/cache/pipeline/encoding.rs",
    "src/cache/pipeline/state.rs",
    "src/cache/pipeline/static_state.rs",
    "src/cache/pipeline.rs",
    "src/profile.rs",
    "src/native/ampere/shader.rs",
    "src/native/ampere/compute.rs",
    "src/native/ampere/graphics.rs",
    "src/native/ampere/inputs.rs",
    "src/native/ampere/graphics",
    "src/native/maxwell/fixed_state.rs",
    "src/native/maxwell/blending.rs",
    "src/native/maxwell/registers.rs",
    "src/native/ampere/state.rs",
    "src/native/nvidia_state.rs",
    "src/native/vertex_input.rs",
    "src/native/maxwell/vertex_input.rs",
    "src/native/nvn/shader.rs",
    "src/native/nvn/shader",
    "src/native/pipeline_cache.rs",
];

fn hash_field(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

fn hash_source(hash: &mut Sha256, path: &Path) {
    if path.is_dir() {
        let mut files: Vec<_> = fs::read_dir(path)
            .unwrap()
            .map(|f| f.unwrap().path())
            .collect();
        files.sort();
        for file in files {
            if file.is_dir()
                || file
                    .extension()
                    .is_some_and(|ext| matches!(ext.to_str(), Some("rs" | "h" | "cpp" | "toml")))
            {
                hash_source(hash, &file);
            }
        }
    } else {
        hash_field(hash, path.to_str().unwrap().replace('\\', "/").as_bytes());
        hash_field(hash, &fs::read(path).unwrap());
    }
}

pub fn emit() {
    let mut hash = Sha256::new();
    // SPIR-V emission has target-specific lowering, including on Android.
    hash_field(
        &mut hash,
        env::var("CARGO_CFG_TARGET_OS").unwrap().as_bytes(),
    );
    for path in SOURCES {
        println!("cargo:rerun-if-changed={path}");
        hash_source(&mut hash, Path::new(path));
    }
    // Hash only the locked dependency trees that produce or serialize shader artifacts.
    // Updating an audio or UI dependency should leave already compiled shaders usable.
    println!("cargo:rerun-if-changed=../../Cargo.lock");
    let lock: toml::Table = fs::read_to_string("../../Cargo.lock")
        .unwrap()
        .parse()
        .unwrap();
    let packages = lock["package"].as_array().unwrap();
    let mut needed = vec!["nixe-shader-recompiler", "bincode"];
    let mut visited = BTreeSet::new();
    while let Some(dependency) = needed.pop() {
        let mut id = dependency.split_whitespace();
        let name = id.next().unwrap();
        let version = id.next();
        let source = id.next().map(|s| s.trim_matches(['(', ')']));
        for (index, pkg) in packages.iter().enumerate() {
            if pkg["name"].as_str() == Some(name)
                && version.is_none_or(|v| pkg["version"].as_str() == Some(v))
                && source.is_none_or(|s| pkg.get("source").and_then(toml::Value::as_str) == Some(s))
                && visited.insert(index)
                && let Some(deps) = pkg.get("dependencies").and_then(toml::Value::as_array)
            {
                needed.extend(deps.iter().map(|dep| dep.as_str().unwrap()));
            }
        }
    }
    for index in visited {
        hash_field(&mut hash, packages[index].to_string().as_bytes());
    }
    println!(
        "cargo:rustc-env=NIXE_SHADER_FINGERPRINT={:x}",
        hash.finalize()
    );
}
