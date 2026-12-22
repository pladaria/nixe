fn main() {
    println!("cargo:rerun-if-changed=src/lower.cpp");
    println!("cargo:rerun-if-changed=shader_recompiler");
    println!("cargo:rerun-if-changed=common");
    cc::Build::new()
        .cpp(true)
        .std("c++20")
        .include(".")
        .file("src/lower.cpp")
        .warnings(false)
        .compile("nixe_ampere_vertex");
}
