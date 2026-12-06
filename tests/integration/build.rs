// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Compile the same llm-d classifier contract used by the optional Praxis client.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let manifest = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?);
    let proto = manifest.join("../../filters/proto/classify.proto");
    let include = proto
        .parent()
        .ok_or("classifier proto has no parent directory")?
        .to_path_buf();
    println!("cargo:rerun-if-changed={}", proto.display());
    let descriptors = protox::compile([proto], [include])?;
    tonic_prost_build::configure().compile_fds(descriptors)?;
    Ok(())
}
