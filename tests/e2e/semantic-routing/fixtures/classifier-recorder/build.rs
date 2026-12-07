fn main() -> Result<(), Box<dyn std::error::Error>> {
    let proto = std::path::PathBuf::from("proto/classify.proto");
    let descriptors = protox::compile(
        [proto.clone()],
        [proto.parent().ok_or("proto has no parent")?],
    )?;
    tonic_prost_build::configure().compile_fds(descriptors)?;
    println!("cargo:rerun-if-changed=proto/classify.proto");
    Ok(())
}
