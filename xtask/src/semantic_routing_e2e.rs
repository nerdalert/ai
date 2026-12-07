// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Repository-owned Kind E2E qualification for the opt-in semantic-routing pilot.

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use clap::{Args, Subcommand};
use sha2::{Digest as _, Sha256};

/// SHA-256 digest of the `libprotoc` compiler used by this qualification.
const PROTOC_SHA256: &str = "ddba79974e1329d6c53bf6a61decb1ca05fcb270ff9e75400389b8908efcce8a";
/// Exact compiler version expected by the fixture build.
const PROTOC_VERSION: &str = "libprotoc 3.13.0";
/// Digits used to encode SHA-256 bytes as lowercase hexadecimal.
const SHA256_HEX: &[u8; 16] = b"0123456789abcdef";

/// Arguments for the repository's `e2e` development task.
#[derive(Args)]
pub(crate) struct E2eArgs {
    /// Selected E2E suite.
    #[command(subcommand)]
    command: E2eCommand,
}

/// Available E2E suites.
#[derive(Subcommand)]
enum E2eCommand {
    /// Run the semantic-routing qualification helpers.
    SemanticRouting(SemanticRoutingArgs),
}

/// Options for selecting and running a semantic-routing operation.
#[derive(Args)]
struct SemanticRoutingArgs {
    /// Selected semantic-routing operation.
    #[command(subcommand)]
    operation: SemanticRoutingOperation,
}

/// Operations supported by the semantic-routing E2E suite.
#[derive(Subcommand)]
enum SemanticRoutingOperation {
    /// Check repository contracts and host prerequisites without building images.
    Preflight(PreflightArgs),
    /// Download the immutable model files and verify their checked-in SHA-256 lock.
    PrepareArtifacts(PrepareArtifactsArgs),
    /// Build, deploy, qualify, collect evidence, and clean up a fresh Kind cluster.
    Run(RunArgs),
}

/// Preflight options for repository and runtime checks.
#[derive(Args)]
struct PreflightArgs {
    /// Verify an already prepared classifier model directory.
    #[arg(long)]
    artifact_dir: Option<PathBuf>,
    /// Also require Docker, Kind, kubectl, PROTOC, and the host build tools.
    #[arg(long)]
    runtime: bool,
}

/// Options for preparing the pinned classifier artifacts.
#[derive(Args)]
struct PrepareArtifactsArgs {
    /// Destination outside the source repository for model and tokenizer files.
    #[arg(long)]
    artifact_dir: PathBuf,
}

/// Options for a complete Kind qualification run.
#[derive(Args)]
struct RunArgs {
    /// Prepared model and tokenizer directory. Run prepare-artifacts first.
    #[arg(long)]
    artifact_dir: PathBuf,
    /// New, non-existing directory for this run's evidence.
    #[arg(long)]
    evidence_dir: Option<PathBuf>,
    /// Clean Praxis AI candidate checkout; defaults to this repository checkout.
    #[arg(long)]
    ai_checkout: Option<PathBuf>,
    /// Optional clean Praxis Core checkout that must match the Cargo.lock revision.
    #[arg(long)]
    core_checkout: Option<PathBuf>,
    /// Optional clean llm-d checkout at the locked revision; the runner fetches it by default.
    #[arg(long)]
    llmd_checkout: Option<PathBuf>,
    /// Clean standalone classifier checkout. Selects native HTTP qualification.
    #[arg(long, requires = "native_anchors", conflicts_with = "llmd_checkout")]
    native_checkout: Option<PathBuf>,
    /// Pinned taxonomy JSON used as classifier model data.
    #[arg(long, requires = "native_checkout")]
    native_anchors: Option<PathBuf>,
    /// Keep the task-owned cluster, local task images, and private kubeconfig for diagnosis.
    #[arg(long)]
    keep_cluster: bool,
}

/// Execute an xtask E2E operation and return a failing status on error.
pub(crate) fn run(args: E2eArgs) {
    let result = match args.command {
        E2eCommand::SemanticRouting(args) => run_semantic_routing(args),
    };
    if let Err(error) = result {
        eprintln!("semantic-routing E2E: {error}");
        std::process::exit(1);
    }
}

/// Dispatch the selected semantic-routing operation.
fn run_semantic_routing(args: SemanticRoutingArgs) -> Result<(), String> {
    let repository = repository_root()?;
    match args.operation {
        SemanticRoutingOperation::Preflight(args) => preflight(&repository, args.artifact_dir.as_deref(), args.runtime),
        SemanticRoutingOperation::PrepareArtifacts(args) => {
            verify_repository_contract(&repository)?;
            prepare_artifacts(&repository, &args.artifact_dir)
        },
        SemanticRoutingOperation::Run(args) => {
            preflight(&repository, Some(&args.artifact_dir), true)?;
            run_kind(&repository, args)
        },
    }
}

/// Resolve the AI repository root containing this compiled xtask.
fn repository_root() -> Result<PathBuf, String> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| "xtask manifest has no repository parent".to_owned())
}

/// Check the repository's pinned assets, then optional host prerequisites.
fn preflight(repository: &Path, artifact_dir: Option<&Path>, runtime: bool) -> Result<(), String> {
    verify_repository_contract(repository)?;
    if let Some(artifact_dir) = artifact_dir {
        verify_artifacts(repository, artifact_dir)?;
    }
    if runtime {
        verify_runtime_prerequisites()?;
    }
    println!("Semantic-routing E2E repository contract is valid.");
    Ok(())
}

/// Check the host tools with their supported version commands and pinned protoc.
fn verify_runtime_prerequisites() -> Result<(), String> {
    verify_tool_versions()?;
    verify_protoc()?;
    let docker_version = command_output("docker", &["version", "--format", "{{.Client.Version}}"])?;
    let kind_version = command_output("kind", &["version"])?;
    let kubectl_version = command_output("kubectl", &["version", "--client", "--output=yaml"])?
        .lines()
        .find(|line| line.trim_start().starts_with("gitVersion:"))
        .unwrap_or("client version available")
        .to_owned();
    println!("Docker client: {docker_version}; {kind_version}; kubectl: {kubectl_version}");
    println!("Runtime tools and the pinned PROTOC are available.");
    Ok(())
}

/// Check that each external build and deployment tool accepts its supported version command.
fn verify_tool_versions() -> Result<(), String> {
    for (executable, version_args) in [
        ("bash", &["--version"][..]),
        ("cargo", &["--version"][..]),
        ("rustc", &["--version"][..]),
        ("docker", &["--version"][..]),
        ("kind", &["--version"][..]),
        ("python3", &["--version"][..]),
        ("curl", &["--version"][..]),
        ("openssl", &["version"][..]),
        ("sha256sum", &["--version"][..]),
        ("timeout", &["--version"][..]),
        ("git", &["--version"][..]),
        ("rg", &["--version"][..]),
        ("cmake", &["--version"][..]),
        ("readlink", &["--version"][..]),
    ] {
        check_executable(executable, version_args)?;
    }
    Ok(())
}

/// Check required assets and every checked-in digest or image reference.
fn verify_repository_contract(repository: &Path) -> Result<(), String> {
    let e2e = repository.join("tests/e2e/semantic-routing");
    verify_required_assets(&e2e)?;
    let pins = load_pins(&e2e)?;
    let script_path = e2e.join("run-kind-qualification.sh");
    let script = fs::read_to_string(&script_path).map_err(|error| error.to_string())?;

    verify_recording_proto_digest(&e2e, &pins)?;
    verify_no_workspace_paths(&script)?;
    verify_native_config_dir_forwarding(&script)?;
    verify_tokenizer_test_environment(&e2e, &script)?;
    verify_image_pins(&e2e, &pins)?;
    verify_protocol_digest_pins(&pins, &script)?;
    verify_artifact_lock_contract(&e2e)?;
    verify_bash_syntax(&script_path)?;

    println!(
        "Classifier proto SHA-256: {}",
        sha256_file(&e2e.join("fixtures/classifier-recorder/proto/classify.proto"))?
    );
    Ok(())
}

/// Keep the selected configuration directory (including the generated native
/// configuration) connected to the Kubernetes manifest renderer.
fn verify_native_config_dir_forwarding(script: &str) -> Result<(), String> {
    if !script.contains("CONFIG_DIR=\"$SCRIPT_DIR/config\"")
        || !script.contains("CONFIG_DIR=\"$STATE_DIR/native-config\"")
        || !script.contains("prepare_native_config.py\" \"$SCRIPT_DIR/config\" \"$CONFIG_DIR\"")
    {
        return Err("Kind runner must prepare and select a native-specific configuration directory".to_owned());
    }
    let (_, renderer_call) = script
        .split_once("python3 \"$SCRIPT_DIR/render_resources.py\"")
        .ok_or_else(|| "Kind runner must invoke render_resources.py".to_owned())?;
    let (renderer_args, _) = renderer_call
        .split_once("kubectl create namespace")
        .ok_or_else(|| "Kind runner must create its namespace after rendering resources".to_owned())?;
    if !renderer_args.lines().any(|line| line.trim() == "\"$CONFIG_DIR\"") {
        return Err(
            "Kind manifest renderer must receive CONFIG_DIR so native mode uses its generated configuration".to_owned(),
        );
    }
    Ok(())
}

/// Keep feature-gated tokenizer tests tied to the prepared, pinned artifact.
fn verify_tokenizer_test_environment(e2e: &Path, script: &str) -> Result<(), String> {
    let runner_assignment = "export SEMANTIC_CLASSIFIER_TOKENIZER_PATH=\"$MODEL_DIR/tokenizer.json\"";
    if !script.contains(runner_assignment) {
        return Err("Kind runner must point semantic-classifier tests at the prepared tokenizer".to_owned());
    }
    let boundary_test = "inference::model_selection::tests::real_tokenizer_boundary_is_checked_before_classification";
    if !script.contains(boundary_test) || !script.contains("--ignored --exact --nocapture") {
        return Err("Kind runner must execute the ignored real-tokenizer 256/257 boundary test".to_owned());
    }
    if !script.contains("qualify_multiturn_kind.py\" tokenizer-boundary") {
        return Err(
            "Kind runner must send generated tokenizer-boundary bodies through the deployed gateway".to_owned(),
        );
    }
    let readme = fs::read_to_string(e2e.join("README.md")).map_err(|error| error.to_string())?;
    if !readme.contains("SEMANTIC_CLASSIFIER_TOKENIZER_PATH=/var/tmp/praxis-semantic-routing-artifacts/tokenizer.json")
    {
        return Err("README fast checks must show the tokenizer environment required by classifier tests".to_owned());
    }
    if !readme.contains("real_tokenizer_boundary_is_checked_before_classification") {
        return Err("README must document the real-tokenizer boundary regression".to_owned());
    }
    Ok(())
}

/// Ensure every file used by the repository-owned runner is present.
fn verify_required_assets(e2e: &Path) -> Result<(), String> {
    for relative in [
        "artifacts.sha256",
        "pins.json",
        "run-kind-qualification.sh",
        "Dockerfile.ai-runtime",
        "Dockerfile.classifier-recorder",
        "Dockerfile.llmd-runtime",
        "Dockerfile.native-classifier",
        "Dockerfile.native-recorder",
        "Dockerfile.vcr-recorder",
        "render_resources.py",
        "verify_core_pin.py",
        "prepare_artifacts.py",
        "prepare_native_config.py",
        "native-manifest.json",
        "README.md",
        "resources.yaml.in",
        "config/gateway-off.yaml",
        "config/gateway-on.yaml",
        "config/gateway-rollback.yaml",
        "fixtures/classifier-recorder/Cargo.toml",
        "fixtures/classifier-recorder/Cargo.lock",
        "fixtures/classifier-recorder/proto/classify.proto",
        "fixtures/classifier-recorder/src/main.rs",
        "fixtures/qualify_multiturn_gateway.py",
        "fixtures/qualify_multiturn_kind.py",
        "fixtures/vcr-recording-proxy.py",
        "fixtures/native-classifier-recorder.py",
    ] {
        let path = e2e.join(relative);
        if !path.is_file() {
            return Err(format!("required repository test asset is missing: {}", path.display()));
        }
    }
    Ok(())
}

/// Load the version-controlled pin manifest.
fn load_pins(e2e: &Path) -> Result<serde_json::Value, String> {
    let bytes = fs::read(e2e.join("pins.json")).map_err(|error| error.to_string())?;
    serde_json::from_slice(&bytes).map_err(|error| format!("pins.json is invalid: {error}"))
}

/// Read one required string from a named section of the pin manifest.
fn required_pin<'a>(pins: &'a serde_json::Value, section: &str, key: &str) -> Result<&'a str, String> {
    pins.get(section)
        .and_then(|section_value| section_value.get(key))
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| format!("pins.json has no {section}.{key} string"))
}

/// Check the classifier-recorder proto against its pinned digest.
fn verify_recording_proto_digest(e2e: &Path, pins: &serde_json::Value) -> Result<(), String> {
    let proto = e2e.join("fixtures/classifier-recorder/proto/classify.proto");
    let actual = sha256_file(&proto)?;
    let expected = required_pin(pins, "proto", "recorder_fixture_sha256")?;
    if actual != expected {
        return Err(format!(
            "classifier proto digest mismatch: expected {expected}, found {actual}"
        ));
    }
    Ok(())
}

/// Reject old workspace-specific paths in the reusable runner.
fn verify_no_workspace_paths(script: &str) -> Result<(), String> {
    if script.contains("/home/ubuntu/") || script.contains("TASK_ROOT/evidence/") {
        return Err("qualification script contains an old workspace-specific path".to_owned());
    }
    Ok(())
}

/// Confirm image references in Dockerfiles and the runner match pins.json.
fn verify_image_pins(e2e: &Path, pins: &serde_json::Value) -> Result<(), String> {
    for (section, key, file) in [
        ("images", "kind_node", "run-kind-qualification.sh"),
        ("images", "vllm_vcr", "run-kind-qualification.sh"),
        ("images", "rust_builder", "Dockerfile.classifier-recorder"),
        ("images", "debian_runtime", "Dockerfile.ai-runtime"),
        ("images", "debian_runtime", "Dockerfile.llmd-runtime"),
        ("images", "python_recorder", "Dockerfile.vcr-recorder"),
    ] {
        let pin = required_pin(pins, section, key)?;
        let content = fs::read_to_string(e2e.join(file)).map_err(|error| error.to_string())?;
        if !content.contains(pin) {
            return Err(format!("{file} does not use pinned image {pin}"));
        }
    }
    Ok(())
}

/// Check that protocol hashes in pins.json are valid and present in the runner.
fn verify_protocol_digest_pins(pins: &serde_json::Value, script: &str) -> Result<(), String> {
    for key in [
        "classifier_source_sha256",
        "classifier_descriptor_sha256",
        "health_source_sha256",
        "recorder_fixture_sha256",
        "recorder_fixture_descriptor_sha256",
    ] {
        let digest = required_pin(pins, "proto", key)?;
        if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) || !script.contains(digest) {
            return Err(format!("runner and pins.json disagree about proto.{key}"));
        }
    }
    Ok(())
}

/// Check every line in artifacts.sha256 has a SHA-256 and relative path.
fn verify_artifact_lock_contract(e2e: &Path) -> Result<(), String> {
    let lock = fs::read_to_string(e2e.join("artifacts.sha256")).map_err(|error| error.to_string())?;
    if lock.lines().count() != 6
        || lock.lines().any(|line| {
            let mut fields = line.split_whitespace();
            fields
                .next()
                .is_none_or(|hash| hash.len() != 64 || !hash.bytes().all(|byte| byte.is_ascii_hexdigit()))
                || fields.next().is_none()
                || fields.next().is_some()
        })
    {
        return Err("artifacts.sha256 must contain six SHA-256 and relative-path pairs".to_owned());
    }
    Ok(())
}

/// Ensure the checked-in runner parses as Bash.
fn verify_bash_syntax(script_path: &Path) -> Result<(), String> {
    let status = Command::new("bash")
        .arg("-n")
        .arg(script_path)
        .status()
        .map_err(|error| format!("could not syntax-check the runner: {error}"))?;
    if !status.success() {
        return Err("run-kind-qualification.sh has a Bash syntax error".to_owned());
    }
    Ok(())
}

/// Verify prepared classifier files against the checked-in SHA-256 lock.
fn verify_artifacts(repository: &Path, artifact_dir: &Path) -> Result<(), String> {
    let e2e = repository.join("tests/e2e/semantic-routing");
    let lock = fs::read_to_string(e2e.join("artifacts.sha256")).map_err(|error| error.to_string())?;
    let root = artifact_dir
        .canonicalize()
        .map_err(|error| format!("artifact directory is unavailable: {error}"))?;
    let mut checked = 0_u32;
    for (index, line) in lock.lines().enumerate() {
        verify_artifact_line(&root, index + 1, line)?;
        checked += 1;
    }
    if checked != 6 {
        return Err(format!("expected six pinned model files, found {checked}"));
    }
    println!("Verified {checked} classifier artifacts in {}.", root.display());
    Ok(())
}

/// Validate and hash one entry from artifacts.sha256.
fn verify_artifact_line(root: &Path, line_number: usize, line: &str) -> Result<(), String> {
    let mut fields = line.split_whitespace();
    let expected = fields
        .next()
        .ok_or_else(|| format!("empty artifact lock line {line_number}"))?;
    let relative = fields
        .next()
        .ok_or_else(|| format!("artifact lock line {line_number} has no path"))?;
    if fields.next().is_some()
        || expected.len() != 64
        || !expected.bytes().all(|byte| byte.is_ascii_hexdigit())
        || relative.starts_with('/')
        || relative.split('/').any(|part| part == "..")
    {
        return Err(format!("invalid artifact lock line {line_number}"));
    }
    let actual = sha256_file(&root.join(relative)).map_err(|error| format!("artifact {relative}: {error}"))?;
    if actual != expected {
        return Err(format!(
            "artifact digest mismatch for {relative}: expected {expected}, found {actual}"
        ));
    }
    Ok(())
}

/// Download pinned artifacts when needed, then verify their digests.
fn prepare_artifacts(repository: &Path, artifact_dir: &Path) -> Result<(), String> {
    let script = repository.join("tests/e2e/semantic-routing/prepare_artifacts.py");
    let status = Command::new("python3")
        .arg(script)
        .arg("--output-dir")
        .arg(artifact_dir)
        .status()
        .map_err(|error| format!("could not start artifact preparation: {error}"))?;
    if !status.success() {
        return Err(format!("artifact preparation exited with {status}"));
    }
    verify_artifacts(repository, artifact_dir)
}

/// Launch the source-matched build, deployment, traffic, and cleanup runner.
fn run_kind(repository: &Path, args: RunArgs) -> Result<(), String> {
    let mut command = Command::new("bash");
    command
        .arg(repository.join("tests/e2e/semantic-routing/run-kind-qualification.sh"))
        .arg("--artifact-dir")
        .arg(args.artifact_dir);
    if let Some(evidence_dir) = args.evidence_dir {
        command.arg("--evidence-dir").arg(evidence_dir);
    }
    if let Some(ai_checkout) = args.ai_checkout {
        command.arg("--ai-checkout").arg(ai_checkout);
    }
    if let Some(core_checkout) = args.core_checkout {
        command.arg("--core-checkout").arg(core_checkout);
    }
    if let Some(llmd_checkout) = args.llmd_checkout {
        command.arg("--llmd-checkout").arg(llmd_checkout);
    }
    if let Some(checkout) = args.native_checkout {
        command.arg("--native-checkout").arg(checkout);
    }
    if let Some(anchors) = args.native_anchors {
        command.arg("--native-anchors").arg(anchors);
    }
    if args.keep_cluster {
        command.arg("--keep-cluster");
    }
    let status = command
        .status()
        .map_err(|error| format!("could not start the Kind qualification runner: {error}"))?;
    if !status.success() {
        return Err(format!("Kind qualification exited with {status}"));
    }
    Ok(())
}

/// Run a tool's supported version command to verify that it is available.
fn check_executable(executable: &str, version_args: &[&str]) -> Result<(), String> {
    let output = Command::new(executable)
        .args(version_args)
        .output()
        .map_err(|error| format!("required executable '{executable}' is unavailable: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "required executable '{executable}' returned {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(())
}

/// Run a command and return its trimmed standard output.
fn command_output(executable: &str, args: &[&str]) -> Result<String, String> {
    let output = Command::new(executable)
        .args(args)
        .output()
        .map_err(|error| format!("could not run {executable}: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "{executable} {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

/// Verify the required compiler version and binary digest.
fn verify_protoc() -> Result<(), String> {
    let path =
        std::env::var_os("PROTOC").ok_or_else(|| "set PROTOC to the pinned libprotoc 3.13.0 binary".to_owned())?;
    let path = PathBuf::from(path);
    let path_str = path
        .to_str()
        .ok_or_else(|| "PROTOC path is not valid UTF-8".to_owned())?;
    let version = command_output(path_str, &["--version"])?;
    let digest = sha256_file(&path)?;
    if version != PROTOC_VERSION || digest != PROTOC_SHA256 {
        return Err(format!(
            "PROTOC pin mismatch: expected {PROTOC_VERSION} sha256={PROTOC_SHA256}, found {version} sha256={digest}"
        ));
    }
    println!("PROTOC: {version} sha256={digest}");
    Ok(())
}

/// Calculate a lowercase SHA-256 digest for a file.
fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let digest = Sha256::digest(bytes);
    let mut output = String::with_capacity(64);
    for byte in digest.iter().copied() {
        for nibble in [byte >> 4, byte & 0x0F] {
            let character = SHA256_HEX
                .get(usize::from(nibble))
                .copied()
                .ok_or_else(|| "SHA-256 formatter received an invalid nibble".to_owned())?;
            output.push(char::from(character));
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::{repository_root, verify_native_config_dir_forwarding, verify_repository_contract};

    #[test]
    fn checked_in_contract_and_pinned_assets_are_valid() {
        let root = repository_root().expect("repository root");
        verify_repository_contract(&root).expect("semantic-routing contract");
        let lock = root.join("tests/e2e/semantic-routing/artifacts.sha256");
        let lines = std::fs::read_to_string(lock).expect("artifact lock");
        assert_eq!(lines.lines().count(), 6);
        assert!(lines.lines().all(|line| line.split_whitespace().count() == 2));
    }

    #[test]
    fn renderer_receives_selected_config_dir_for_native_mode() {
        let root = repository_root().expect("repository root");
        let script_path = root.join("tests/e2e/semantic-routing/run-kind-qualification.sh");
        let script = std::fs::read_to_string(script_path).expect("Kind runner");
        verify_native_config_dir_forwarding(&script).expect("renderer uses the selected config dir");
    }
}
