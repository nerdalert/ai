#!/usr/bin/env bash
set -Eeuo pipefail
set +x
umask 077

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
AI_CHECKOUT="$REPO_ROOT"
CORE_CHECKOUT=""
LLMD_CHECKOUT=""
NATIVE_CHECKOUT=""
NATIVE_ANCHORS=""
NATIVE_SHA=""
SEMANTIC_ROUTING_BACKEND=llmd
CLASSIFIER_FEATURE=semantic-classifier
export SEMANTIC_ROUTING_BACKEND
ARTIFACT_DIR=""
EVIDENCE_DIR=""
RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$$"
CLUSTER="psrmtr-${RUN_ID,,}"
NAMESPACE="$CLUSTER"
KIND_NODE_IMAGE="kindest/node:v1.35.0@sha256:986401fce0e567a9860075ba9df8c8459bd99a35f79024d8a682773fb40f0753"
VCR_SOURCE_IMAGE="ghcr.io/neuralmagic/vllm-vcr@sha256:cf98f91f12210893f63b3afd3b1ea5bd3c35640379ce2bbf702a4cefddf9e5a4"
VCR_IMAGE="localhost/psrmtr-vcr:$RUN_ID"
AI_OFF_IMAGE="localhost/psrmtr-ai-off:$RUN_ID"
AI_ON_IMAGE="localhost/psrmtr-ai-on:$RUN_ID"
VCR_RECORDER_IMAGE="localhost/psrmtr-vcr-recorder:$RUN_ID"
CLASSIFIER_RECORDER_IMAGE="localhost/psrmtr-classifier-recorder:$RUN_ID"
CLASSIFIER_IMAGE="localhost/psrmtr-llmd:$RUN_ID"
MODEL_REVISION="c5f55ef419d268ba843c544dc00988d1e9878044"
KEEP_CLUSTER=0
CLUSTER_CREATE_STARTED=0
PFPIDS=()
HOLD_PID=""
STATE_DIR=""
KUBECONFIG=""
RUN_STATUS=0
PILOT_PASSWORD=""
DENIED_PASSWORD=""
EMPTY_PASSWORD=""
LARGE_ONLY_PASSWORD=""

usage() {
  cat <<'EOF'
Build and qualify feature-off and feature-on Praxis AI gateways in a fresh Kind cluster.

Required:
  --artifact-dir PATH      Prepared model and tokenizer files matching artifacts.sha256

Optional:
  --ai-checkout PATH       Clean Praxis AI candidate checkout (default: this checkout)
  --core-checkout PATH     Clean Core checkout matching the Cargo.lock pin (verification only)
  --llmd-checkout PATH     Clean pinned llm-d source checkout (default: clone the locked commit)
  --native-checkout PATH   Clean standalone classifier checkout for native HTTP mode
  --native-anchors PATH    Pinned taxonomy JSON (required with --native-checkout)
  --evidence-dir PATH      New, non-existing run evidence directory
  --keep-cluster           Keep this run's cluster and private temporary kubeconfig for diagnosis

The command builds source-matched images, deploys the real classifier and VCRs,
runs the selected classifier mode matrix, captures evidence, and removes only
resources whose run ownership it verifies. The llm-d lane also covers the
emergency disclosure stop and respect_client rollback.
EOF
}

while (($#)); do
  case "$1" in
    --ai-checkout) AI_CHECKOUT="${2:?--ai-checkout requires a path}"; shift 2 ;;
    --core-checkout) CORE_CHECKOUT="${2:?--core-checkout requires a path}"; shift 2 ;;
    --native-checkout) NATIVE_CHECKOUT="${2:?--native-checkout requires a path}"; shift 2 ;;
    --native-anchors) NATIVE_ANCHORS="${2:?--native-anchors requires a path}"; shift 2 ;;
    --llmd-checkout) LLMD_CHECKOUT="${2:?--llmd-checkout requires a path}"; shift 2 ;;
    --artifact-dir) ARTIFACT_DIR="${2:?--artifact-dir requires a path}"; shift 2 ;;
    --evidence-dir) EVIDENCE_DIR="${2:?--evidence-dir requires a path}"; shift 2 ;;
    --keep-cluster) KEEP_CLUSTER=1; shift ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

AI_CHECKOUT="$(cd -- "$AI_CHECKOUT" && pwd)"
if [[ -n "$CORE_CHECKOUT" ]]; then
  CORE_CHECKOUT="$(cd -- "$CORE_CHECKOUT" && pwd)"
fi
if [[ -n "$LLMD_CHECKOUT" ]]; then
  LLMD_CHECKOUT="$(cd -- "$LLMD_CHECKOUT" && pwd)"
fi
if [[ -n "$NATIVE_CHECKOUT" ]]; then
  [[ -z "$LLMD_CHECKOUT" && -f "$NATIVE_ANCHORS" ]] || {
    echo "Native mode requires --native-anchors and excludes --llmd-checkout." >&2
    exit 2
  }
  NATIVE_CHECKOUT="$(cd -- "$NATIVE_CHECKOUT" && pwd)"
  NATIVE_ANCHORS="$(realpath -- "$NATIVE_ANCHORS")"
  SEMANTIC_ROUTING_BACKEND=native
  CLASSIFIER_FEATURE=semantic-classifier-native
  CLASSIFIER_RECORDER_IMAGE="localhost/psrmtr-native-recorder:$RUN_ID"
  CLASSIFIER_IMAGE="localhost/psrmtr-native-classifier:$RUN_ID"
elif [[ -n "$NATIVE_ANCHORS" ]]; then
  echo "--native-anchors requires --native-checkout." >&2
  exit 2
fi
if [[ -z "$ARTIFACT_DIR" ]]; then
  echo "--artifact-dir is required; prepare the pinned model files first." >&2
  exit 2
fi
ARTIFACT_DIR="$(cd -- "$ARTIFACT_DIR" && pwd)"
if [[ -z "$EVIDENCE_DIR" ]]; then
  EVIDENCE_DIR="$AI_CHECKOUT/target/semantic-routing-kind-e2e/$RUN_ID"
fi
for required in cargo rustc docker kind kubectl python3 curl openssl sha256sum timeout git rg cmake; do
  command -v "$required" >/dev/null || { echo "Missing required executable: $required" >&2; exit 1; }
done
PYTHON3_EXE="$(command -v python3)"

if [[ -z "${PROTOC:-}" ]]; then
  echo "Set PROTOC to the verified libprotoc 3.13.0 binary before running the Kind qualification." >&2
  exit 1
fi
PROTOC="$(readlink -f -- "$PROTOC")"
[[ -x "$PROTOC" ]] || { echo "PROTOC is not executable: $PROTOC" >&2; exit 1; }
PROTOC_VERSION="$("$PROTOC" --version)"
PROTOC_SHA256="$(sha256sum "$PROTOC" | cut -d' ' -f1)"
if [[ "$PROTOC_VERSION" != "libprotoc 3.13.0" || "$PROTOC_SHA256" != "ddba79974e1329d6c53bf6a61decb1ca05fcb270ff9e75400389b8908efcce8a" ]]; then
  echo "PROTOC pin mismatch: version=$PROTOC_VERSION sha256=$PROTOC_SHA256" >&2
  exit 1
fi

if [[ -e "$EVIDENCE_DIR" ]]; then
  echo "Refusing to reuse existing evidence directory: $EVIDENCE_DIR" >&2
  exit 1
fi
mkdir -p -- "$(dirname -- "$EVIDENCE_DIR")"
mkdir -- "$EVIDENCE_DIR"
EVIDENCE_DIR="$(cd -- "$EVIDENCE_DIR" && pwd)"
chmod 0700 "$EVIDENCE_DIR"
mkdir -p "$EVIDENCE_DIR/receipts" "$EVIDENCE_DIR/logs"
chmod 0777 "$EVIDENCE_DIR/receipts"
STATE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/psrmtr-kind-$RUN_ID.XXXXXX")"
chmod 0700 "$STATE_DIR"
KUBECONFIG="$STATE_DIR/kubeconfig"
export KUBECONFIG

exec > >(tee -a "$EVIDENCE_DIR/run.log") 2>&1

source_tree_hash() {
  python3 - "$1" <<'PY'
import hashlib
import subprocess
import sys

root = sys.argv[1]
files = subprocess.run(["git", "-C", root, "ls-files", "-z"], check=True, stdout=subprocess.PIPE).stdout.split(b"\0")
digest = hashlib.sha256()
for raw in sorted(item for item in files if item):
    path = raw.decode()
    if path.startswith(("target/", "evidence/", "artifacts/")) or "/target/" in path or "/__pycache__/" in path:
        continue
    digest.update(raw + b"\0")
    with open(f"{root}/{path}", "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    digest.update(b"\0")
print(digest.hexdigest())
PY
}

capture_cluster_snapshot() {
  [[ "$CLUSTER_CREATE_STARTED" == 1 ]] || return 0
  if ! kubectl --request-timeout=2s get --raw=/readyz >/dev/null 2>&1; then
    echo "Kind API is not ready for a resource snapshot."
    return 0
  fi
  kubectl get nodes -o wide >"$EVIDENCE_DIR/nodes.txt" 2>&1 || true
  kubectl -n "$NAMESPACE" get pods -o wide >"$EVIDENCE_DIR/pods.txt" 2>&1 || true
  kubectl -n "$NAMESPACE" get pods -o json >"$EVIDENCE_DIR/pods.json" 2>&1 || true
  kubectl -n "$NAMESPACE" get services -o wide >"$EVIDENCE_DIR/services.txt" 2>&1 || true
  kubectl -n "$NAMESPACE" get events --sort-by=.metadata.creationTimestamp >"$EVIDENCE_DIR/events.txt" 2>&1 || true
  if [[ -s "$EVIDENCE_DIR/pods.json" ]]; then
    python3 - "$EVIDENCE_DIR/pods.json" "$EVIDENCE_DIR/pod-image-ids.txt" <<'PY' || true
import json
import sys

pods = json.load(open(sys.argv[1], encoding="utf-8")).get("items", [])
with open(sys.argv[2], "w", encoding="utf-8") as output:
    for pod in pods:
        for status in pod.get("status", {}).get("containerStatuses", []):
            output.write(
                f"{pod['metadata']['name']} {status['name']} image={status.get('image')} "
                f"imageID={status.get('imageID')}\n"
            )
PY
  fi
  local pod container
  for pod in $(kubectl -n "$NAMESPACE" get pods -o jsonpath='{.items[*].metadata.name}' 2>/dev/null); do
    kubectl -n "$NAMESPACE" describe pod "$pod" >"$EVIDENCE_DIR/logs/$pod.describe.txt" 2>&1 || true
    for container in $(kubectl -n "$NAMESPACE" get pod "$pod" -o jsonpath='{.spec.containers[*].name}' 2>/dev/null); do
      kubectl -n "$NAMESPACE" logs "$pod" -c "$container" --timestamps >"$EVIDENCE_DIR/logs/$pod.$container.log" 2>&1 || true
      kubectl -n "$NAMESPACE" logs "$pod" -c "$container" --previous --timestamps >"$EVIDENCE_DIR/logs/$pod.$container.previous.log" 2>&1 || true
    done
  done
}

stop_port_forwards() {
  local pid
  for pid in "${PFPIDS[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
  PFPIDS=()
}

record_cluster_owner() {
  local container label id
  : >"$STATE_DIR/cluster-owner-ids.txt"
  for container in "$CLUSTER-control-plane" "$CLUSTER-worker"; do
    id="$(docker inspect --format '{{.Id}}' "$container" 2>/dev/null || true)"
    [[ -n "$id" ]] || continue
    label="$(docker inspect --format '{{index .Config.Labels "io.x-k8s.kind.cluster"}}' "$container" 2>/dev/null || true)"
    if [[ "$label" != "$CLUSTER" ]]; then
      echo "Refusing cleanup: $container has Kind owner label '$label', expected '$CLUSTER'." >&2
      return 1
    fi
    printf '%s %s\n' "$container" "$id" >>"$STATE_DIR/cluster-owner-ids.txt"
  done
  [[ -s "$STATE_DIR/cluster-owner-ids.txt" ]] || return 1
  cp "$STATE_DIR/cluster-owner-ids.txt" "$EVIDENCE_DIR/cluster-owner-ids.txt"
}

verify_cluster_owner() {
  local container label id current
  current="$STATE_DIR/cluster-owner-current.txt"
  : >"$current"
  for container in "$CLUSTER-control-plane" "$CLUSTER-worker"; do
    id="$(docker inspect --format '{{.Id}}' "$container" 2>/dev/null || true)"
    [[ -n "$id" ]] || continue
    label="$(docker inspect --format '{{index .Config.Labels "io.x-k8s.kind.cluster"}}' "$container" 2>/dev/null || true)"
    if [[ "$label" != "$CLUSTER" ]]; then
      echo "Refusing cleanup: $container lacks this run's Kind ownership label." >&2
      return 1
    fi
    printf '%s %s\n' "$container" "$id" >>"$current"
  done
  [[ -s "$current" ]] || return 1
  if [[ -s "$STATE_DIR/cluster-owner-ids.txt" ]] && ! diff -u "$STATE_DIR/cluster-owner-ids.txt" "$current"; then
    echo "Refusing cleanup: Kind node container IDs changed after creation." >&2
    return 1
  fi
  cp "$current" "$EVIDENCE_DIR/cluster-owner-ids-before-delete.txt"
}

record_task_image() {
  local image id
  image="$1"
  id="$(docker image inspect --format '{{.Id}}' "$image")"
  printf '%s %s\n' "$image" "$id" >>"$STATE_DIR/task-image-ids.txt"
}

write_run_summary() {
  local outcome cleanup_state
  outcome="failed"
  [[ "$RUN_STATUS" -eq 0 ]] && outcome="passed"
  cleanup_state="removed"
  if [[ "$KEEP_CLUSTER" == 1 && "$CLUSTER_CREATE_STARTED" == 1 ]]; then
    cleanup_state="kept-by-request"
  elif [[ "$CLUSTER_CREATE_STARTED" != 1 ]]; then
    cleanup_state="not-created"
  fi
  "$PYTHON3_EXE" - "$EVIDENCE_DIR" "$outcome" "$RUN_STATUS" "$cleanup_state" "$RUN_ID" "$CLUSTER" "$AI_CHECKOUT" "${CORE_SHA:-}" "${LLMD_SHA:-}" "${AI_SHA:-}" "${AI_TREE:-}" "${RUNNER_SHA:-}" "$PROTOC_VERSION" "$PROTOC_SHA256" "${LLMD_CLASSIFY_PROTO_SHA256:-}" "${LLMD_HEALTH_PROTO_SHA256:-}" "${LLMD_CLASSIFIER_DESCRIPTOR_SHA256:-}" "$KEEP_CLUSTER" <<'PY'
import json
import sys
from pathlib import Path

(evidence, outcome, exit_code, cleanup, run_id, cluster, ai_checkout, core_sha,
 llmd_sha, ai_sha, ai_tree, runner_sha, protoc_version, protoc_sha, classifier_proto,
 health_proto, classifier_descriptor, keep_cluster) = sys.argv[1:]
root = Path(evidence)
result_files = [
    "native-qualification.json",
    "native-pod-inventory.json",
    "qualification-before-rollout.json",
    "history-evaluation.json",
    "ordinary-resource-isolation.json",
    "emergency-disclosure-stop.json",
    "auto-resume-after-emergency-stop.json",
    "rollout-hold.result.json",
    "qualification-after-rollout.json",
    "classifier-admission-races.log",
    "tokenizer-boundary.log",
    "tokenizer-boundary-receipt.json",
    "tokenizer-boundary-gateway.log",
    "tokenizer-boundary-gateway.json",
    "history-validation-deadline-regression.log",
    "http2-sibling-regression.log",
]
files = [name for name in result_files if (root / name).is_file()]
read_text = lambda name: (root / name).read_text(encoding="utf-8") if (root / name).is_file() else ""
passed = outcome == "passed"
tokenizer_gateway = json.loads(read_text("tokenizer-boundary-gateway.json")) if (root / "tokenizer-boundary-gateway.json").is_file() else {}
cases = {
    "feature_off_build_and_default_listener": "passed" if passed and (root / "build-ai-feature-off.log").is_file() else "failed",
    "feature_on_build_and_opt_in_listener": "passed" if passed and (root / "build-ai-feature-on.log").is_file() else "failed",
    "explicit_respect_client_and_body_parity": "passed" if passed and (root / "qualification-before-rollout.json").is_file() else "failed",
    "real_full_history_and_backend_receipts": "passed" if passed and (root / "history-evaluation.json").is_file() else "failed",
    "timeouts_fallback_and_remote_statuses": "passed" if passed and "remote_timeout_like_statuses_no_fallback" in read_text("qualification-before-rollout.json") else "failed",
    "classifier_admission_tokenizer_deadline_and_remote_status_unit_tests": "not_run" if not (root / "classifier-admission-races.log").is_file() else "passed" if all(name in read_text("classifier-admission-races.log") for name in ["canceled_tokenizer_keeps_its_slot_until_the_blocking_worker_stops", "admission_limit_and_client_cancellation_release_the_classifier_slot", "received_remote_timeout_status_stays_remote_after_the_local_deadline"]) else "failed",
    "real_tokenizer_256_257_boundary": "passed" if passed and "accepted=256 IDs; first rejected=257 IDs" in read_text("tokenizer-boundary.log") and tokenizer_gateway.get("accepted_token_ids") == 256 and tokenizer_gateway.get("rejected_token_ids") == 257 and tokenizer_gateway.get("accepted_classifier_calls") == 1 and tokenizer_gateway.get("accepted_backend_receipts") == 1 and tokenizer_gateway.get("rejected_classifier_calls") == 0 and tokenizer_gateway.get("rejected_backend_receipts") == 0 and tokenizer_gateway.get("rejected_request_dispatched") is False else "failed",
    "gateway_history_validation_deadline_zero_dispatch": "not_run" if not (root / "history-validation-deadline-regression.log").is_file() else "passed" if "1 passed; 0 failed" in read_text("history-validation-deadline-regression.log") else "failed",
    "ordinary_resource_isolation_and_http1_disconnect": "passed" if passed and (root / "ordinary-resource-isolation.json").is_file() else "failed",
    "http2_reset_with_healthy_sibling_local_integration": "passed" if "1 passed; 0 failed" in read_text("http2-sibling-regression.log") else "failed",
    "emergency_disclosure_stop": "passed" if passed and (root / "emergency-disclosure-stop.json").is_file() else "failed",
    "configuration_rollback": "passed" if passed and (root / "qualification-after-rollout.json").is_file() else "failed",
}
backend = read_text("classifier-backend.txt").strip() or "llmd"
if backend == "native":
    native = json.loads(read_text("native-qualification.json") or "{}")
    cases = {key: (value if isinstance(value, str) and value in ("not_run", "unconfirmed") else "passed") for key, value in native.get("checks", {}).items()}
    cases["native_typed_evidence_and_receipts"] = "passed" if passed and native else "failed"
task_images = read_text("task-images.txt").splitlines()
pod_image_ids = read_text("pod-image-ids.txt").splitlines()
pins = json.loads(read_text("pins.json")) if (root / "pins.json").is_file() else {}
artifact_hashes = read_text("classifier-artifact-sha256.txt").splitlines()
claim = "Synthetic Basic Auth and VCR fixtures qualify test integration and transport only; they do not qualify production authorization or generation-model utility."
summary = {
    "schema_version": 1,
    "classifier_backend": backend,
    "native_classifier_revision": read_text("native-revision.txt").strip() or None,
    "result": outcome,
    "exit_code": int(exit_code),
    "run_id": run_id,
    "kind_cluster": cluster,
    "cleanup": cleanup,
    "keep_cluster_requested": keep_cluster == "1",
    "source": {
        "praxis_ai_revision": ai_sha,
        "praxis_ai_tree": ai_tree,
        "praxis_ai_checkout": ai_checkout,
        "xtask_candidate_revision": runner_sha,
        "praxis_core_revision": core_sha,
        "llm_d_revision": llmd_sha,
        "protoc_version": protoc_version,
        "protoc_sha256": protoc_sha,
        "classifier_proto_sha256": classifier_proto,
        "classifier_health_proto_sha256": health_proto,
        "classifier_proto_descriptor_sha256": classifier_descriptor,
    },
    "qualification_results": files,
    "acceptance_cases": cases,
    "built_images": task_images,
    "running_pod_image_ids": pod_image_ids,
    "pinned_inputs": pins,
    "classifier_artifact_sha256": artifact_hashes,
    "named_evidence": {
        "feature_off_and_on_builds": ["build-ai-feature-off.log", "build-ai-feature-on.log"],
        "gateway_mode_matrix": "qualification-before-rollout.json",
        "history_and_boundaries": "history-evaluation.json",
        "timeouts_fallback_and_saturation": "qualification-before-rollout.json",
        "classifier_tokenizer_and_status_races": "classifier-admission-races.log",
        "real_tokenizer_256_257_boundary": ["tokenizer-boundary.log", "tokenizer-boundary-receipt.json", "tokenizer-boundary-gateway.log", "tokenizer-boundary-gateway.json"],
        "generated_tokenizer_boundary_bodies": ["tokenizer-256.json", "tokenizer-257.json"],
        "gateway_preflight_deadline": "history-validation-deadline-regression.log",
        "ordinary_resource_isolation": "ordinary-resource-isolation.json",
        "emergency_disclosure_stop": "emergency-disclosure-stop.json",
        "configuration_rollback": "qualification-after-rollout.json",
        "backend_and_classifier_receipts": "receipts/",
        "running_image_ids": "pod-image-ids.txt",
    },
    "claim_scope": claim,
}
(root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
report = [
    "# Semantic-routing Kind E2E run", "",
    f"- Result: **{outcome.upper()}** (exit code {exit_code})",
    f"- Run: `{run_id}`; Kind cluster: `{cluster}`",
    f"- Cleanup: `{cleanup}`",
    f"- Praxis AI: `{ai_sha}` (tree `{ai_tree}`)",
    f"- xtask candidate: `{runner_sha}`",
    f"- Praxis Core lock revision: `{core_sha}`",
    f"- llm-d classifier: `{llmd_sha}`",
    f"- protoc: `{protoc_version}` SHA-256 `{protoc_sha}`",
    f"- classifier proto: `{classifier_proto}`; descriptor `{classifier_descriptor}`", "",
    "Qualification evidence:", "", *[f"- `{name}`" for name in files], "", claim,
]
(root / "run-report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
PY
}

cleanup() {
  RUN_STATUS=$?
  trap - EXIT INT TERM ERR
  set +e
  if [[ "$RUN_STATUS" -ne 0 ]]; then
    echo "Qualification failed; saving the first error, pod events, descriptions, and logs before teardown."
    rg -n -m1 'AssertionError:|FAIL:|first failed assertion|unexpectedly started' "$EVIDENCE_DIR/run.log" >"$EVIDENCE_DIR/first-failed-assertion.txt" 2>/dev/null || true
    rg -n -m1 '(^ERROR:|^error:|template parsing error|Traceback|AssertionError:|failed to create cluster|ImagePullBackOff|unexpectedly started)' "$EVIDENCE_DIR/run.log" >"$EVIDENCE_DIR/first-failure-line.txt" 2>/dev/null || true
  fi
  if [[ -n "$HOLD_PID" ]] && kill -0 "$HOLD_PID" 2>/dev/null; then
    touch "$EVIDENCE_DIR/rollout-hold.release"
    kill -TERM "$HOLD_PID" 2>/dev/null || true
    wait "$HOLD_PID" 2>/dev/null || true
  fi
  capture_cluster_snapshot
  stop_port_forwards
  if [[ "$KEEP_CLUSTER" != 1 && "$CLUSTER_CREATE_STARTED" == 1 ]]; then
    if kind get clusters 2>/dev/null | rg -q "^${CLUSTER}$" || docker ps -aq --filter "label=io.x-k8s.kind.cluster=$CLUSTER" | rg -q .; then
      if verify_cluster_owner; then
        echo "Deleting verified task-owned Kind cluster $CLUSTER."
        kind delete cluster --name "$CLUSTER" >"$EVIDENCE_DIR/cluster-delete.log" 2>&1 || RUN_STATUS=1
      else
        echo "ERROR: refusing to delete cluster without matching recorded ownership." >&2
        RUN_STATUS=1
      fi
    fi
  fi
  if [[ "$KEEP_CLUSTER" == 1 && "$CLUSTER_CREATE_STARTED" == 1 ]]; then
    echo "Kept task-owned Kind cluster by explicit request: $CLUSTER"
  elif kind get clusters 2>/dev/null | rg -q "^${CLUSTER}$"; then
    echo "ERROR: task-owned cluster remains after deletion."
    RUN_STATUS=1
  else
    echo "Verified: task-owned cluster $CLUSTER is removed."
  fi
  docker ps -a --format '{{.Names}}' | rg "^${CLUSTER}-" >"$EVIDENCE_DIR/task-containers-after-cleanup.txt" 2>/dev/null || true
  if [[ "$KEEP_CLUSTER" != 1 && -s "$EVIDENCE_DIR/task-containers-after-cleanup.txt" ]]; then
    echo "ERROR: task-owned Kind containers remain:"
    cat "$EVIDENCE_DIR/task-containers-after-cleanup.txt"
    RUN_STATUS=1
  elif [[ "$KEEP_CLUSTER" != 1 ]]; then
    echo "Verified: no task-owned Kind node containers remain."
  fi
  : >"$EVIDENCE_DIR/task-images-after-cleanup.txt"
  local image expected current
  if [[ "$KEEP_CLUSTER" != 1 && -f "$STATE_DIR/task-image-ids.txt" ]]; then
    while read -r image expected; do
      [[ -n "$image" ]] || continue
      current="$(docker image inspect --format '{{.Id}}' "$image" 2>/dev/null || true)"
      if [[ -n "$current" && "$current" == "$expected" ]]; then
        docker image rm "$image" >>"$EVIDENCE_DIR/task-image-cleanup.log" 2>&1 || RUN_STATUS=1
      elif [[ -n "$current" ]]; then
        printf 'refused changed image tag: %s expected=%s observed=%s\n' "$image" "$expected" "$current" >>"$EVIDENCE_DIR/task-images-after-cleanup.txt"
        RUN_STATUS=1
      fi
    done <"$STATE_DIR/task-image-ids.txt"
  fi
  for image in "$AI_OFF_IMAGE" "$AI_ON_IMAGE" "$VCR_IMAGE" "$VCR_RECORDER_IMAGE" "$CLASSIFIER_RECORDER_IMAGE" "$CLASSIFIER_IMAGE"; do
    if [[ "$KEEP_CLUSTER" == 1 ]]; then
      continue
    elif docker image inspect "$image" >/dev/null 2>&1; then
      printf 'leftover image: %s\n' "$image" >>"$EVIDENCE_DIR/task-images-after-cleanup.txt"
      RUN_STATUS=1
    fi
  done
  if [[ -s "$EVIDENCE_DIR/task-images-after-cleanup.txt" ]]; then
    echo "ERROR: task-owned image tags remain after cleanup."
    cat "$EVIDENCE_DIR/task-images-after-cleanup.txt"
  else
    echo "Verified: task-owned image tags are removed; shared source images remain cached."
  fi
  kind get clusters >"$EVIDENCE_DIR/clusters-after-cleanup.txt" 2>&1 || true
  docker network ls --format '{{.Name}} {{.ID}}' >"$EVIDENCE_DIR/networks-after-cleanup.txt" 2>&1 || true
  if [[ "$KEEP_CLUSTER" == 1 && "$CLUSTER_CREATE_STARTED" == 1 ]]; then
    chmod 0600 "$KUBECONFIG" 2>/dev/null || true
    echo "Private diagnostic kubeconfig retained at $KUBECONFIG"
    echo "Private run state retained at $STATE_DIR"
  elif [[ -n "$STATE_DIR" && -d "$STATE_DIR" ]]; then
    rm -rf -- "$STATE_DIR"
  fi
  if [[ "$KEEP_CLUSTER" != 1 ]]; then
    [[ ! -e "$KUBECONFIG" ]] || RUN_STATUS=1
  fi
  write_run_summary
  if [[ "$RUN_STATUS" -eq 0 ]]; then
    echo "Kind qualification passed. Evidence: $EVIDENCE_DIR"
  else
    echo "Kind qualification did not pass. Evidence: $EVIDENCE_DIR"
  fi
  exit "$RUN_STATUS"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 1' ERR

wait_for_port() {
  local port="$1"
  for _ in $(seq 1 120); do
    if python3 - "$port" <<'PY'
import socket
import sys

with socket.socket() as sock:
    sock.settimeout(0.2)
    raise SystemExit(0 if sock.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)
PY
    then
      return 0
    fi
    sleep 0.25
  done
  echo "Timed out waiting for loopback port $port."
  return 1
}

start_port_forward() {
  local name="$1" service="$2" local_port="$3" remote_port="$4"
  kubectl -n "$NAMESPACE" port-forward --address 127.0.0.1 "service/$service" "$local_port:$remote_port" \
    >"$EVIDENCE_DIR/logs/port-forward-$name.log" 2>&1 &
  PFPIDS+=("$!")
  wait_for_port "$local_port"
}

RUN_STATUS=0
echo "Run ID: $RUN_ID"
echo "Kind cluster: $CLUSTER"
echo "Namespace: $NAMESPACE"
echo "Evidence: $EVIDENCE_DIR"
echo "AI candidate: $AI_CHECKOUT"
echo "Core checkout (optional verification): ${CORE_CHECKOUT:-Cargo.lock only}"
echo "Classifier artifacts: $ARTIFACT_DIR"
echo "Classifier source: ${NATIVE_CHECKOUT:-${LLMD_CHECKOUT:-llm-d at locked commit}}"
echo "Kind node image: $KIND_NODE_IMAGE"
printf 'PROTOC=%s\n%s sha256=%s\n' "$PROTOC" "$PROTOC_VERSION" "$PROTOC_SHA256" >"$EVIDENCE_DIR/protoc-lock.txt"
printf '%s\n' "$KIND_NODE_IMAGE" >"$EVIDENCE_DIR/kind-node-image.txt"
cp "$SCRIPT_DIR/pins.json" "$EVIDENCE_DIR/pins.json"
cp "$SCRIPT_DIR/artifacts.sha256" "$EVIDENCE_DIR/artifacts.sha256"
kind get clusters >"$EVIDENCE_DIR/clusters-before.txt" 2>&1 || true
docker network ls --format '{{.Name}} {{.ID}}' >"$EVIDENCE_DIR/networks-before.txt" 2>&1 || true
if kind get clusters 2>/dev/null | rg -q "^${CLUSTER}$"; then
  echo "Refusing to reuse cluster $CLUSTER."
  exit 1
fi

[[ -f "$AI_CHECKOUT/Cargo.toml" ]] || { echo "Missing Praxis AI checkout: $AI_CHECKOUT"; exit 1; }
if [[ -n "$(git -C "$AI_CHECKOUT" status --porcelain)" ]]; then
  echo "Refusing a dirty AI candidate checkout: $AI_CHECKOUT"
  git -C "$AI_CHECKOUT" status --short --branch
  exit 1
fi

if [[ "$SEMANTIC_ROUTING_BACKEND" == llmd ]]; then
if [[ -z "$LLMD_CHECKOUT" ]]; then
  LLMD_CHECKOUT="$STATE_DIR/llm-d-semantic-classifier"
  git init -q "$LLMD_CHECKOUT"
  git -C "$LLMD_CHECKOUT" remote add origin https://github.com/llm-d-incubation/llm-d-semantic-classifier.git
  git -C "$LLMD_CHECKOUT" fetch --quiet --depth=1 origin e660fff96a5c4a4f1c98e02e2220c4f29689fe25 \
    2>&1 | tee "$EVIDENCE_DIR/fetch-llmd-source.log"
  git -C "$LLMD_CHECKOUT" checkout --quiet --detach e660fff96a5c4a4f1c98e02e2220c4f29689fe25
else
  [[ -f "$LLMD_CHECKOUT/Cargo.toml" ]] || { echo "Missing classifier source checkout: $LLMD_CHECKOUT"; exit 1; }
fi
if [[ -n "$(git -C "$LLMD_CHECKOUT" status --porcelain)" ]]; then
  echo "Refusing a dirty classifier source checkout: $LLMD_CHECKOUT"
  git -C "$LLMD_CHECKOUT" status --short --branch
  exit 1
fi

else
  [[ -f "$NATIVE_CHECKOUT/Cargo.toml" && -z "$(git -C "$NATIVE_CHECKOUT" status --porcelain)" ]] || {
    echo "Native classifier checkout must be clean." >&2
    exit 1
  }
  NATIVE_SHA="$(git -C "$NATIVE_CHECKOUT" rev-parse HEAD)"
  printf '%s\n' "$NATIVE_SHA" >"$EVIDENCE_DIR/native-revision.txt"
  source_tree_hash "$NATIVE_CHECKOUT" >"$EVIDENCE_DIR/native-source-tree-sha256.txt"
  sha256sum "$NATIVE_CHECKOUT/Cargo.lock" >"$EVIDENCE_DIR/native-cargo-lock.sha256"
  sha256sum "$NATIVE_ANCHORS" >"$EVIDENCE_DIR/native-anchors.sha256"
  native_anchor_pin="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["anchors_sha256"])' "$SCRIPT_DIR/native-manifest.json")"
  printf '%s  %s\n' "$native_anchor_pin" "$NATIVE_ANCHORS" | sha256sum --check --status || {
    echo "Native anchor taxonomy does not match native-manifest.json." >&2
    exit 1
  }
  cp "$SCRIPT_DIR/native-manifest.json" "$EVIDENCE_DIR/native-manifest.json"
fi
printf '%s\n' "$SEMANTIC_ROUTING_BACKEND" >"$EVIDENCE_DIR/classifier-backend.txt"
AI_SHA="$(git -C "$AI_CHECKOUT" rev-parse HEAD)"
AI_TREE="$(git -C "$AI_CHECKOUT" rev-parse 'HEAD^{tree}')"
RUNNER_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD)"
if [[ "$AI_SHA" != "$RUNNER_SHA" ]]; then
  echo "The xtask source commit $RUNNER_SHA differs from the AI source checkout $AI_SHA."
  echo "Run cargo xtask from the same candidate commit used for the gateway images."
  exit 1
fi
CORE_PIN_ARGS=()
if [[ -n "$CORE_CHECKOUT" ]]; then
  CORE_PIN_ARGS+=(--core-checkout "$CORE_CHECKOUT")
fi
CORE_SHA="$(python3 "$SCRIPT_DIR/verify_core_pin.py" "$AI_CHECKOUT" "$EVIDENCE_DIR/ai-core-pin.json" "${CORE_PIN_ARGS[@]}")"
if [[ "$SEMANTIC_ROUTING_BACKEND" == llmd ]]; then
LLMD_SHA="$(git -C "$LLMD_CHECKOUT" rev-parse HEAD)"
[[ "$LLMD_SHA" == "e660fff96a5c4a4f1c98e02e2220c4f29689fe25" ]] || { echo "Unexpected llm-d classifier revision: $LLMD_SHA"; exit 1; }
LLMD_CLASSIFY_PROTO_SHA256="$(sha256sum "$LLMD_CHECKOUT/proto/classify.proto" | cut -d' ' -f1)"
LLMD_HEALTH_PROTO_SHA256="$(sha256sum "$LLMD_CHECKOUT/proto/health.proto" | cut -d' ' -f1)"
[[ "$LLMD_CLASSIFY_PROTO_SHA256" == "944a728f5d525d824d93dc5883268c4b5f922ade1b6278f99befbd9ed4cdfd2b" ]] \
  || { echo "Classifier protocol source digest mismatch: $LLMD_CLASSIFY_PROTO_SHA256"; exit 1; }
[[ "$LLMD_HEALTH_PROTO_SHA256" == "564f28359d689039a2444ba8458afcff7f6ea7471b99fe438acc5f48267c5898" ]] \
  || { echo "Classifier health protocol digest mismatch: $LLMD_HEALTH_PROTO_SHA256"; exit 1; }
(cd "$LLMD_CHECKOUT" && "$PROTOC" -I . --descriptor_set_out="$STATE_DIR/classifier-source.pb" proto/classify.proto)
LLMD_CLASSIFIER_DESCRIPTOR_SHA256="$(sha256sum "$STATE_DIR/classifier-source.pb" | cut -d' ' -f1)"
[[ "$LLMD_CLASSIFIER_DESCRIPTOR_SHA256" == "354df8c3a4450fa1ccec45f904e9226d956ed8b66fe0255ae82be305335ee10e" ]] \
  || { echo "Classifier protocol descriptor digest mismatch: $LLMD_CLASSIFIER_DESCRIPTOR_SHA256"; exit 1; }
(cd "$SCRIPT_DIR/fixtures/classifier-recorder/proto" && "$PROTOC" -I . \
  --descriptor_set_out="$STATE_DIR/classifier-recorder.pb" classify.proto)
FIXTURE_DESCRIPTOR_SHA256="$(sha256sum "$STATE_DIR/classifier-recorder.pb" | cut -d' ' -f1)"
[[ "$FIXTURE_DESCRIPTOR_SHA256" == "5380302c092bf6ec8e1f2cf0c15ce169a1fb0da77a9073b8a2666212ce8b200e" ]] \
  || { echo "Classifier recorder descriptor digest mismatch: $FIXTURE_DESCRIPTOR_SHA256"; exit 1; }
fi
if [[ -n "$CORE_CHECKOUT" ]]; then
  CORE_CHECKOUT="$(cd -- "$CORE_CHECKOUT" && pwd)"
  git -C "$CORE_CHECKOUT" status --short --branch >"$EVIDENCE_DIR/core-status.txt"
  git -C "$CORE_CHECKOUT" remote -v >"$EVIDENCE_DIR/core-remotes.txt"
  sha256sum "$CORE_CHECKOUT/Cargo.lock" >"$EVIDENCE_DIR/core-cargo-lock.sha256"
fi
git -C "$AI_CHECKOUT" rev-parse HEAD >"$EVIDENCE_DIR/ai-revision.txt"
git -C "$AI_CHECKOUT" rev-parse 'HEAD^{tree}' >"$EVIDENCE_DIR/ai-tree.txt"
git -C "$AI_CHECKOUT" status --short --branch >"$EVIDENCE_DIR/ai-status.txt"
git -C "$AI_CHECKOUT" remote -v >"$EVIDENCE_DIR/ai-remotes.txt"
printf '%s\n' "$CORE_SHA" >"$EVIDENCE_DIR/core-revision.txt"
if [[ "$SEMANTIC_ROUTING_BACKEND" == llmd ]]; then
git -C "$LLMD_CHECKOUT" rev-parse HEAD >"$EVIDENCE_DIR/llmd-revision.txt"
git -C "$LLMD_CHECKOUT" status --short --branch >"$EVIDENCE_DIR/llmd-status.txt"
source_tree_hash "$AI_CHECKOUT" >"$EVIDENCE_DIR/ai-source-tree-sha256.txt"
sha256sum "$AI_CHECKOUT/Cargo.lock" >"$EVIDENCE_DIR/ai-cargo-lock.sha256"
sha256sum "$LLMD_CHECKOUT/Cargo.lock" >"$EVIDENCE_DIR/llmd-cargo-lock.sha256"
printf 'ai=%s\ncore=%s\nllmd=%s\n' "$AI_SHA" "$CORE_SHA" "$LLMD_SHA" >"$EVIDENCE_DIR/source-locks.txt"

printf '%s  %s\n' "$LLMD_CLASSIFY_PROTO_SHA256" "proto/classify.proto" \
  "$LLMD_HEALTH_PROTO_SHA256" "proto/health.proto" >"$EVIDENCE_DIR/classifier-proto-source.sha256"
printf '%s  %s\n' "$LLMD_CLASSIFIER_DESCRIPTOR_SHA256" "classifier-source.pb" \
  "$FIXTURE_DESCRIPTOR_SHA256" "classifier-recorder.pb" >"$EVIDENCE_DIR/classifier-proto-descriptors.sha256"
cp "$STATE_DIR/classifier-source.pb" "$EVIDENCE_DIR/classifier-source.pb"
cp "$STATE_DIR/classifier-recorder.pb" "$EVIDENCE_DIR/classifier-recorder.pb"
FIXTURE_PROTO_SHA256="$(sha256sum "$SCRIPT_DIR/fixtures/classifier-recorder/proto/classify.proto" | cut -d' ' -f1)"
[[ "$FIXTURE_PROTO_SHA256" == "735b363f8d1205131e5092b4908ad88b556fc2c825ac26d38f566a9814f06ce2" ]] \
  || { echo "Recorder fixture proto digest does not match pins.json: $FIXTURE_PROTO_SHA256"; exit 1; }
printf 'classifier_proto=%s\nclassifier_health_proto=%s\nclassifier_descriptor=%s\nrecorder_proto=%s\nrecorder_descriptor=%s\n' \
  "$LLMD_CLASSIFY_PROTO_SHA256" "$LLMD_HEALTH_PROTO_SHA256" "$LLMD_CLASSIFIER_DESCRIPTOR_SHA256" \
  "$FIXTURE_PROTO_SHA256" "$FIXTURE_DESCRIPTOR_SHA256" >>"$EVIDENCE_DIR/source-locks.txt"
sha256sum "$SCRIPT_DIR/fixtures/classifier-recorder/proto/classify.proto" >"$EVIDENCE_DIR/recorder-fixture-proto.sha256"

else
  source_tree_hash "$AI_CHECKOUT" >"$EVIDENCE_DIR/ai-source-tree-sha256.txt"
  sha256sum "$AI_CHECKOUT/Cargo.lock" >"$EVIDENCE_DIR/ai-cargo-lock.sha256"
  printf 'ai=%s\ncore=%s\nnative=%s\n' "$AI_SHA" "$CORE_SHA" "$NATIVE_SHA" >"$EVIDENCE_DIR/source-locks.txt"
fi
for image in "$AI_OFF_IMAGE" "$AI_ON_IMAGE" "$VCR_IMAGE" "$VCR_RECORDER_IMAGE" "$CLASSIFIER_RECORDER_IMAGE" "$CLASSIFIER_IMAGE"; do
  if docker image inspect "$image" >/dev/null 2>&1; then
    echo "Refusing to reuse pre-existing task image tag: $image"
    exit 1
  fi
done

MODEL_DIR="$ARTIFACT_DIR"
[[ -s "$MODEL_DIR/model.safetensors" && -s "$MODEL_DIR/tokenizer.json" ]] || { echo "Pinned model or tokenizer artifact is missing."; exit 1; }
(cd "$MODEL_DIR" && sha256sum -c "$SCRIPT_DIR/artifacts.sha256") | tee "$EVIDENCE_DIR/classifier-artifact-verification.txt"
export SEMANTIC_CLASSIFIER_TOKENIZER_PATH="$MODEL_DIR/tokenizer.json"
cp "$SCRIPT_DIR/artifacts.sha256" "$EVIDENCE_DIR/classifier-artifact-sha256.txt"
sha256sum "$MODEL_DIR/tokenizer.json" >"$EVIDENCE_DIR/classifier-tokenizer.sha256"
sha256sum "$MODEL_DIR/model.safetensors" >"$EVIDENCE_DIR/classifier-model.sha256"

if [[ "$SEMANTIC_ROUTING_BACKEND" == native ]]; then
  export SEMANTIC_ROUTER_TOKEN
  SEMANTIC_ROUTER_TOKEN="$(openssl rand -hex 24)"
fi
PILOT_PASSWORD="$(openssl rand -hex 16)"
DENIED_PASSWORD="$(openssl rand -hex 16)"
EMPTY_PASSWORD="$(openssl rand -hex 16)"
LARGE_ONLY_PASSWORD="$(openssl rand -hex 16)"
export SEMANTIC_ROUTER_PILOT_PASSWORD="$PILOT_PASSWORD"
export SEMANTIC_ROUTER_DENIED_PASSWORD="$DENIED_PASSWORD"
export SEMANTIC_ROUTER_EMPTY_PASSWORD="$EMPTY_PASSWORD"
export SEMANTIC_ROUTER_LARGE_ONLY_PASSWORD="$LARGE_ONLY_PASSWORD"

if ! cmake --version 2>/dev/null | awk 'NR == 1 { split($3, v, "."); exit !(v[1] > 3 || (v[1] == 3 && v[2] >= 31)) }'; then
  echo "Installing task-private CMake 3.31.6 for the AI build."
  python3 -m venv "$STATE_DIR/cmake-venv"
  "$STATE_DIR/cmake-venv/bin/python" -m pip install --disable-pip-version-check --no-input --quiet cmake==3.31.6
  export PATH="$STATE_DIR/cmake-venv/bin:$PATH"
fi
echo "Rust: $(rustc --version); Cargo: $(cargo --version); CMake: $(cmake --version | head -1)"

if [[ "$SEMANTIC_ROUTING_BACKEND" == llmd ]]; then
echo "Running the independent HTTP/2 reset and healthy-sibling regression."
(cd "$AI_CHECKOUT" && cargo test --locked -p praxis-tests-integration --test suite \
  --features semantic-classifier -- \
  examples::model_selection::http2_reset_cancels_only_its_auto_request_and_keeps_a_sibling_stream_healthy --exact) \
  2>&1 | tee "$EVIDENCE_DIR/http2-sibling-regression.log"
if ! rg -q '1 passed; 0 failed' "$EVIDENCE_DIR/http2-sibling-regression.log"; then
  echo "HTTP/2 cancellation regression did not execute exactly one passing test."
  exit 1
fi

echo "Running classifier admission, tokenizer deadline, and remote-status race tests."
(cd "$AI_CHECKOUT" && cargo test --locked -p praxis-ai-filters --features semantic-classifier --lib \
  inference::semantic_classifier::tests -- --nocapture) \
  2>&1 | tee "$EVIDENCE_DIR/classifier-admission-races.log"
for test_name in \
  canceled_tokenizer_keeps_its_slot_until_the_blocking_worker_stops \
  admission_limit_and_client_cancellation_release_the_classifier_slot \
  received_remote_timeout_status_stays_remote_after_the_local_deadline \
  remote_deadline_statuses_never_become_local_timeout \
  remote_overload_remains_overload_after_the_local_deadline \
  request_deadline_cancels_the_rpc_and_transport_loss_is_unavailable; do
  if ! rg -q "test inference::semantic_classifier::tests::$test_name \.\.\. ok" \
    "$EVIDENCE_DIR/classifier-admission-races.log"; then
    echo "Classifier race test did not execute and pass: $test_name"
    exit 1
  fi
done

echo "Running the gateway history-validation deadline integration regression."
(cd "$AI_CHECKOUT" && cargo test --locked -p praxis-tests-integration --test suite \
  --features semantic-classifier -- \
  examples::model_selection::model_selection_history_validation_deadline_does_not_use_timeout_fallback --exact) \
  2>&1 | tee "$EVIDENCE_DIR/history-validation-deadline-regression.log"
if ! rg -q '1 passed; 0 failed' "$EVIDENCE_DIR/history-validation-deadline-regression.log"; then
  echo "History-validation deadline regression did not execute exactly one passing test."
  exit 1
fi

fi
echo "Building feature-off Praxis AI binary from $AI_SHA."
(cd "$AI_CHECKOUT" && CARGO_TARGET_DIR="$AI_CHECKOUT/target" cargo build --locked --release -p praxis-ai-proxy) \
  2>&1 | tee "$EVIDENCE_DIR/build-ai-feature-off.log"
AI_OFF_BINARY="$STATE_DIR/praxis-ai-feature-off"
[[ -x "$AI_CHECKOUT/target/release/praxis-ai" ]] || { echo "Feature-off Praxis AI binary is missing."; exit 1; }
cp "$AI_CHECKOUT/target/release/praxis-ai" "$AI_OFF_BINARY"
sha256sum "$AI_OFF_BINARY" >"$EVIDENCE_DIR/ai-feature-off-binary.sha256"

echo "Building feature-on Praxis AI binary from $AI_SHA."
(cd "$AI_CHECKOUT" && CARGO_TARGET_DIR="$AI_CHECKOUT/target" cargo build --locked --release -p praxis-ai-proxy --features "$CLASSIFIER_FEATURE") \
  2>&1 | tee "$EVIDENCE_DIR/build-ai-feature-on.log"
AI_ON_BINARY="$STATE_DIR/praxis-ai-feature-on"
[[ -x "$AI_CHECKOUT/target/release/praxis-ai" ]] || { echo "Feature-on Praxis AI binary is missing."; exit 1; }
cp "$AI_CHECKOUT/target/release/praxis-ai" "$AI_ON_BINARY"
sha256sum "$AI_ON_BINARY" >"$EVIDENCE_DIR/ai-feature-on-binary.sha256"

if (cd "$AI_CHECKOUT" && cargo tree --locked -e features -p praxis-ai-proxy) 2>"$EVIDENCE_DIR/feature-off-dependency-tree.err" \
  | rg -i '(^|[[:space:]])(tonic|tokenizers)[[:space:]]+v' >"$EVIDENCE_DIR/feature-off-ml-dependencies.txt"; then
  echo "Feature-off dependency graph includes tonic or tokenizers."
  exit 1
else
  echo "Verified: default feature-off dependency graph contains no tonic or tokenizers."
  printf 'PASS: no tonic/tokenizers in default feature-off graph\n' >"$EVIDENCE_DIR/feature-off-ml-dependencies.txt"
fi

CONFIG_DIR="$SCRIPT_DIR/config"
if [[ "$SEMANTIC_ROUTING_BACKEND" == native ]]; then
  CONFIG_DIR="$STATE_DIR/native-config"
  python3 "$SCRIPT_DIR/prepare_native_config.py" "$SCRIPT_DIR/config" "$CONFIG_DIR" "$SCRIPT_DIR/native-manifest.json"
  (cd "$AI_CHECKOUT" && cargo tree --locked -p praxis-ai-proxy --features "$CLASSIFIER_FEATURE") >"$EVIDENCE_DIR/native-dependency-tree.txt"
  if rg -q '(candle-core|candle-nn|candle-transformers|tonic) v' "$EVIDENCE_DIR/native-dependency-tree.txt"; then
    echo "Native gateway dependency graph contains a gRPC or ML runtime dependency." >&2
    exit 1
  fi
fi
HOST_ON_CONFIG="$STATE_DIR/gateway-on-host.yaml"
sed "s|/var/lib/semantic-classifier/tokenizer.json|$MODEL_DIR/tokenizer.json|g" "$CONFIG_DIR/gateway-on.yaml" >"$HOST_ON_CONFIG"
SEMANTIC_ROUTER_PILOT_PASSWORD="$PILOT_PASSWORD" \
SEMANTIC_ROUTER_DENIED_PASSWORD="$DENIED_PASSWORD" \
SEMANTIC_ROUTER_EMPTY_PASSWORD="$EMPTY_PASSWORD" \
SEMANTIC_ROUTER_LARGE_ONLY_PASSWORD="$LARGE_ONLY_PASSWORD" \
  "$AI_OFF_BINARY" -c "$CONFIG_DIR/gateway-off.yaml" --validate >"$EVIDENCE_DIR/validate-feature-off-config.log" 2>&1
SEMANTIC_ROUTER_PILOT_PASSWORD="$PILOT_PASSWORD" \
SEMANTIC_ROUTER_DENIED_PASSWORD="$DENIED_PASSWORD" \
SEMANTIC_ROUTER_EMPTY_PASSWORD="$EMPTY_PASSWORD" \
SEMANTIC_ROUTER_LARGE_ONLY_PASSWORD="$LARGE_ONLY_PASSWORD" \
  "$AI_ON_BINARY" -c "$HOST_ON_CONFIG" --validate >"$EVIDENCE_DIR/validate-feature-on-config.log" 2>&1
"$AI_ON_BINARY" -c "$CONFIG_DIR/gateway-rollback.yaml" --validate >"$EVIDENCE_DIR/validate-rollback-config.log" 2>&1
if SEMANTIC_ROUTER_PILOT_PASSWORD="$PILOT_PASSWORD" \
  SEMANTIC_ROUTER_DENIED_PASSWORD="$DENIED_PASSWORD" \
  SEMANTIC_ROUTER_EMPTY_PASSWORD="$EMPTY_PASSWORD" \
  SEMANTIC_ROUTER_LARGE_ONLY_PASSWORD="$LARGE_ONLY_PASSWORD" \
  timeout --signal=TERM --kill-after=2s 10s \
    "$AI_OFF_BINARY" -c "$HOST_ON_CONFIG" >"$EVIDENCE_DIR/validate-feature-off-auto-rejection.log" 2>&1; then
  echo "Feature-off binary unexpectedly started with an auto-route listener."
  exit 1
fi
if ! rg -q 'semantic-classifier(-native)? feature' "$EVIDENCE_DIR/validate-feature-off-auto-rejection.log"; then
  echo "Feature-off binary failed auto startup for an unexpected reason."
  cat "$EVIDENCE_DIR/validate-feature-off-auto-rejection.log"
  exit 1
fi

echo "Building task-local runtime images."
AI_OFF_CONTEXT="$STATE_DIR/ai-off-context"
AI_ON_CONTEXT="$STATE_DIR/ai-on-context"
mkdir -p "$AI_OFF_CONTEXT" "$AI_ON_CONTEXT"
cp "$AI_OFF_BINARY" "$AI_OFF_CONTEXT/praxis-ai"
cp "$AI_ON_BINARY" "$AI_ON_CONTEXT/praxis-ai"
docker build --pull=false -f "$SCRIPT_DIR/Dockerfile.ai-runtime" \
  --label "org.opencontainers.image.revision=$AI_SHA" \
  --label "org.praxis.multiturn.source-tree=$AI_TREE" \
  --label org.praxis.multiturn.features=off \
  -t "$AI_OFF_IMAGE" "$AI_OFF_CONTEXT" 2>&1 | tee "$EVIDENCE_DIR/docker-ai-feature-off.log"
record_task_image "$AI_OFF_IMAGE"
docker build --pull=false -f "$SCRIPT_DIR/Dockerfile.ai-runtime" \
  --label "org.opencontainers.image.revision=$AI_SHA" \
  --label "org.praxis.multiturn.source-tree=$AI_TREE" \
  --label "org.praxis.multiturn.features=$CLASSIFIER_FEATURE" \
  -t "$AI_ON_IMAGE" "$AI_ON_CONTEXT" 2>&1 | tee "$EVIDENCE_DIR/docker-ai-feature-on.log"
record_task_image "$AI_ON_IMAGE"

RECORDER_CONTEXT="$STATE_DIR/recorder-context"
if [[ "$SEMANTIC_ROUTING_BACKEND" == llmd ]]; then
mkdir -p "$RECORDER_CONTEXT/evidence/fixtures/classifier-recorder"
cp "$SCRIPT_DIR/fixtures/classifier-recorder/Cargo.toml" \
  "$SCRIPT_DIR/fixtures/classifier-recorder/Cargo.lock" \
  "$SCRIPT_DIR/fixtures/classifier-recorder/build.rs" \
  "$RECORDER_CONTEXT/evidence/fixtures/classifier-recorder/"
cp -R "$SCRIPT_DIR/fixtures/classifier-recorder/src" \
  "$SCRIPT_DIR/fixtures/classifier-recorder/proto" \
  "$RECORDER_CONTEXT/evidence/fixtures/classifier-recorder/"
PROTOC="$PROTOC" docker build --pull=false -f "$SCRIPT_DIR/Dockerfile.classifier-recorder" \
  -t "$CLASSIFIER_RECORDER_IMAGE" "$RECORDER_CONTEXT" 2>&1 | tee "$EVIDENCE_DIR/docker-classifier-recorder.log"
else
  mkdir -p "$RECORDER_CONTEXT"
  cp "$SCRIPT_DIR/fixtures/native-classifier-recorder.py" "$RECORDER_CONTEXT/"
  docker build --pull=false -f "$SCRIPT_DIR/Dockerfile.native-recorder" \
    -t "$CLASSIFIER_RECORDER_IMAGE" "$RECORDER_CONTEXT" 2>&1 | tee "$EVIDENCE_DIR/docker-native-recorder.log"
fi
record_task_image "$CLASSIFIER_RECORDER_IMAGE"

VCR_RECORDER_CONTEXT="$STATE_DIR/vcr-recorder-context"
mkdir -p "$VCR_RECORDER_CONTEXT/evidence/fixtures"
cp "$SCRIPT_DIR/fixtures/vcr-recording-proxy.py" "$VCR_RECORDER_CONTEXT/evidence/fixtures/"
docker build --pull=false -f "$SCRIPT_DIR/Dockerfile.vcr-recorder" \
  -t "$VCR_RECORDER_IMAGE" "$VCR_RECORDER_CONTEXT" 2>&1 | tee "$EVIDENCE_DIR/docker-vcr-recorder.log"
record_task_image "$VCR_RECORDER_IMAGE"

if ! docker image inspect "$VCR_SOURCE_IMAGE" >/dev/null 2>&1; then
  docker pull "$VCR_SOURCE_IMAGE" 2>&1 | tee "$EVIDENCE_DIR/docker-vcr-pull.log"
fi
docker tag "$VCR_SOURCE_IMAGE" "$VCR_IMAGE"
record_task_image "$VCR_IMAGE"
docker image inspect "$VCR_SOURCE_IMAGE" --format '{{.Id}} {{json .RepoDigests}}' >"$EVIDENCE_DIR/vcr-source-image.txt"
docker image inspect "$VCR_IMAGE" --format '{{.Id}} {{json .RepoTags}}' >>"$EVIDENCE_DIR/vcr-source-image.txt"

if [[ "$SEMANTIC_ROUTING_BACKEND" == llmd ]]; then
echo "Building the real llm-d classifier server at $LLMD_SHA."
(cd "$LLMD_CHECKOUT" && CARGO_TARGET_DIR="$AI_CHECKOUT/target/e2e-llmd" PROTOC="$PROTOC" cargo build --locked --release --bin llm-d-sc-server) \
  2>&1 | tee "$EVIDENCE_DIR/build-llmd-classifier.log"
LLMD_BINARY="$AI_CHECKOUT/target/e2e-llmd/release/llm-d-sc-server"
[[ -x "$LLMD_BINARY" ]] || { echo "llm-d classifier server binary is missing."; exit 1; }
sha256sum "$LLMD_BINARY" >"$EVIDENCE_DIR/llmd-classifier-binary.sha256"
LLMD_CONTEXT="$STATE_DIR/llmd-context"
mkdir -p "$LLMD_CONTEXT/model"
cp "$LLMD_BINARY" "$LLMD_CONTEXT/llm-d-sc-server"
cp -R "$MODEL_DIR/." "$LLMD_CONTEXT/model/"
docker build --pull=false -f "$SCRIPT_DIR/Dockerfile.llmd-runtime" \
  --label "org.opencontainers.image.revision=$LLMD_SHA" \
  --label "org.praxis.multiturn.model-revision=$MODEL_REVISION" \
  --label "org.praxis.multiturn.model-sha256=$(sha256sum "$MODEL_DIR/model.safetensors" | cut -d' ' -f1)" \
  -t "$CLASSIFIER_IMAGE" "$LLMD_CONTEXT" 2>&1 | tee "$EVIDENCE_DIR/docker-llmd-classifier.log"
else
  NATIVE_CONTEXT="$STATE_DIR/native-classifier-context"
  mkdir -p "$NATIVE_CONTEXT/artifacts"
  cp "$MODEL_DIR/"{tokenizer.json,model.safetensors,config.json} "$NATIVE_CONTEXT/artifacts/"
  cp "$NATIVE_ANCHORS" "$NATIVE_CONTEXT/artifacts/anchors.json"
  cp "$SCRIPT_DIR/native-manifest.json" "$NATIVE_CONTEXT/manifest.json"
  (cd "$NATIVE_CHECKOUT" && CARGO_TARGET_DIR="$STATE_DIR/native-target" cargo build --locked --release -p semantic-router-cli --features minilm) \
    2>&1 | tee "$EVIDENCE_DIR/build-native-classifier.log"
  cp "$STATE_DIR/native-target/release/semantic-router" "$NATIVE_CONTEXT/"
  sha256sum "$NATIVE_CONTEXT/semantic-router" >"$EVIDENCE_DIR/native-classifier-binary.sha256"
  docker build --pull=false -f "$SCRIPT_DIR/Dockerfile.native-classifier" \
    --label "org.opencontainers.image.revision=$NATIVE_SHA" \
    -t "$CLASSIFIER_IMAGE" "$NATIVE_CONTEXT" 2>&1 | tee "$EVIDENCE_DIR/docker-native-classifier.log"
fi
record_task_image "$CLASSIFIER_IMAGE"

for image in "$AI_OFF_IMAGE" "$AI_ON_IMAGE" "$VCR_RECORDER_IMAGE" "$CLASSIFIER_RECORDER_IMAGE" "$CLASSIFIER_IMAGE" "$VCR_IMAGE"; do
  docker image inspect "$image" --format '{{.RepoTags}} id={{.Id}} repoDigests={{json .RepoDigests}} labels={{if (index .Config "Labels")}}{{json (index .Config "Labels")}}{{else}}{}{{end}}' >>"$EVIDENCE_DIR/task-images.txt"
done

KIND_CONFIG="$STATE_DIR/kind.yaml"
cat >"$KIND_CONFIG" <<EOF
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
    extraMounts:
      - hostPath: "$EVIDENCE_DIR/receipts"
        containerPath: /var/lib/psrmtr/receipts
  - role: worker
    extraMounts:
      - hostPath: "$EVIDENCE_DIR/receipts"
        containerPath: /var/lib/psrmtr/receipts
EOF
cp "$KIND_CONFIG" "$EVIDENCE_DIR/kind-config.yaml"
CLUSTER_CREATE_STARTED=1
kind create cluster --name "$CLUSTER" --image "$KIND_NODE_IMAGE" --kubeconfig "$KUBECONFIG" \
  --config "$KIND_CONFIG" --wait 5m 2>&1 | tee "$EVIDENCE_DIR/kind-create.log"
record_cluster_owner
docker inspect "$CLUSTER-control-plane" "$CLUSTER-worker" --format '{{.Name}} image={{.Config.Image}} imageID={{.Image}}' >"$EVIDENCE_DIR/kind-node-image-ids.txt"

kind load docker-image --name "$CLUSTER" "$AI_OFF_IMAGE" "$AI_ON_IMAGE" "$VCR_IMAGE" \
  "$VCR_RECORDER_IMAGE" "$CLASSIFIER_RECORDER_IMAGE" "$CLASSIFIER_IMAGE" 2>&1 | tee "$EVIDENCE_DIR/kind-load-images.log"

python3 "$SCRIPT_DIR/render_resources.py" \
  "$SCRIPT_DIR/resources.yaml.in" "$STATE_DIR/resources.yaml" "$NAMESPACE" \
  /var/lib/psrmtr/receipts "$AI_OFF_IMAGE" "$AI_ON_IMAGE" "$VCR_IMAGE" \
  "$VCR_RECORDER_IMAGE" "$CLASSIFIER_RECORDER_IMAGE" "$CLASSIFIER_IMAGE" \
  "$SCRIPT_DIR/config"
kubectl create namespace "$NAMESPACE"
kubectl -n "$NAMESPACE" create configmap classifier-tokenizer \
  --from-file="tokenizer.json=$MODEL_DIR/tokenizer.json"
kubectl apply -f "$STATE_DIR/resources.yaml"
kubectl -n "$NAMESPACE" rollout status deployment/gateway-off --timeout=5m
kubectl -n "$NAMESPACE" rollout status deployment/gateway-on --timeout=5m
kubectl -n "$NAMESPACE" rollout status deployment/vcr-small --timeout=10m
kubectl -n "$NAMESPACE" rollout status deployment/vcr-large --timeout=10m
kubectl -n "$NAMESPACE" rollout status deployment/"$SEMANTIC_ROUTING_BACKEND"-classifier --timeout=5m
kubectl -n "$NAMESPACE" rollout status deployment/classifier-real --timeout=5m
kubectl -n "$NAMESPACE" rollout status deployment/classifier-stub --timeout=5m

kubectl -n "$NAMESPACE" get services -o json >"$STATE_DIR/services.json"
python3 - "$STATE_DIR/services.json" <<'PY'
import json
import sys

services = json.load(open(sys.argv[1], encoding="utf-8")).get("items", [])
assert services, "no services were deployed"
for service in services:
    spec = service["spec"]
    assert spec.get("type") == "ClusterIP", f"{service['metadata']['name']} is not private ClusterIP"
    assert not spec.get("externalIPs"), f"{service['metadata']['name']} has external IPs"
print(f"PASS: all {len(services)} gateway, classifier, and VCR Services are internal ClusterIP Services.")
PY

read -r PORT_OFF PORT_ON PORT_RESPECT PORT_REAL PORT_STUB PORT_STUB_ADMIN PORT_VCR_SMALL PORT_VCR_LARGE PORT_CLASSIFIER_REAL < <(python3 - <<'PY'
import socket

sockets = []
ports = []
for _ in range(9):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sockets.append(sock)
    ports.append(str(sock.getsockname()[1]))
print(*ports)
for sock in sockets:
    sock.close()
PY
)
start_port_forward off gateway-off "$PORT_OFF" 8080
start_port_forward on-ordinary gateway-on "$PORT_ON" 8080
start_port_forward on-respect gateway-on "$PORT_RESPECT" 8082
start_port_forward on-real-pilot gateway-on "$PORT_REAL" 8081
start_port_forward on-fixture-pilot gateway-on "$PORT_STUB" 8083
if [[ "$SEMANTIC_ROUTING_BACKEND" == native ]]; then
  start_port_forward classifier-stub-admin classifier-stub "$PORT_STUB_ADMIN" 50051
else
  start_port_forward classifier-stub-admin classifier-stub "$PORT_STUB_ADMIN" 8080
fi
start_port_forward vcr-small vcr-small "$PORT_VCR_SMALL" 8000
start_port_forward vcr-large vcr-large "$PORT_VCR_LARGE" 8000
start_port_forward classifier-real classifier-real "$PORT_CLASSIFIER_REAL" 50051

if [[ "$SEMANTIC_ROUTING_BACKEND" == llmd ]]; then
echo "Running the real tokenizer boundary test against the deployed pinned classifier."
TOKENIZER_RECEIPTS="$EVIDENCE_DIR/receipts/classifier-real.jsonl"
TOKENIZER_REQUESTS_BEFORE="$(python3 - "$TOKENIZER_RECEIPTS" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    print(0)
else:
    print(sum(json.loads(line).get("event") == "request" for line in path.read_text().splitlines() if line))
PY
)"
[[ "$TOKENIZER_REQUESTS_BEFORE" == 0 ]] || { echo "Real classifier received requests before the isolated tokenizer boundary regression."; exit 1; }
(cd "$AI_CHECKOUT" && SEMANTIC_CLASSIFIER_ENDPOINT="http://127.0.0.1:$PORT_CLASSIFIER_REAL" \
  SEMANTIC_ROUTER_BOUNDARY_BODY_DIR="$EVIDENCE_DIR" \
  cargo test --locked -p praxis-ai-filters --features semantic-classifier --lib \
  inference::model_selection::tests::real_tokenizer_boundary_is_checked_before_classification \
  -- --ignored --exact --nocapture) \
  2>&1 | tee "$EVIDENCE_DIR/tokenizer-boundary.log"
if ! rg -q 'test inference::model_selection::tests::real_tokenizer_boundary_is_checked_before_classification \.\.\. ok' \
  "$EVIDENCE_DIR/tokenizer-boundary.log" || \
  ! rg -q 'real tokenizer input boundary: accepted=256 IDs; first rejected=257 IDs' \
  "$EVIDENCE_DIR/tokenizer-boundary.log"; then
  echo "Real tokenizer boundary did not execute and pass at exactly 256/257 IDs."
  exit 1
fi
[[ -s "$EVIDENCE_DIR/tokenizer-256.json" && -s "$EVIDENCE_DIR/tokenizer-257.json" ]] \
  || { echo "The real tokenizer test did not save both gateway boundary request bodies."; exit 1; }
python3 - "$TOKENIZER_RECEIPTS" "$EVIDENCE_DIR/tokenizer-boundary-receipt.json" "$TOKENIZER_REQUESTS_BEFORE" <<'PY'
import json
import sys
from pathlib import Path

receipt_path, output_path = map(Path, sys.argv[1:3])
before = int(sys.argv[3])
events = [json.loads(line) for line in receipt_path.read_text().splitlines() if line]
requests = [event for event in events if event.get("event") == "request"]
assert len(requests) == before + 1, (
    f"expected one real classifier request for the 256-ID body and none for 257 IDs; "
    f"request count changed from {before} to {len(requests)}"
)
request = requests[-1]
assert request.get("context_completeness") == "Full", request
assert request.get("signals") == ["complexity"], request
output_path.write_text(json.dumps({
    "accepted_token_ids": 256,
    "first_rejected_token_ids": 257,
    "classifier_request_count_before": before,
    "classifier_request_count_after": len(requests),
    "accepted_request_id": request["request_id"],
    "accepted_context_chars": len(request["context"]),
    "rejected_request_dispatched": False,
}, indent=2, sort_keys=True) + "\n")
print(f"PASS: one 256-ID request reached llm-d; 257-ID request was rejected before classifier dispatch ({request['request_id']}).")
PY

fi
python3 - "$PORT_VCR_SMALL" "$PORT_VCR_LARGE" <<'PY' | tee "$EVIDENCE_DIR/vcr-model-identities.txt"
import json
import sys
import urllib.request

for port, expected in ((sys.argv[1], "Qwen/Qwen3-0.6B"), (sys.argv[2], "Qwen/Qwen3-1.7B")):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=8) as response:
        models = [item["id"] for item in json.load(response).get("data", [])]
    assert models == [expected], (port, models, expected)
    print(f"PASS {port} {expected}")
PY

export QUALIFICATION_EVIDENCE_DIR="$EVIDENCE_DIR"
export GATEWAY_OFF_PORT="$PORT_OFF"
export GATEWAY_ON_PORT="$PORT_ON"
export GATEWAY_RESPECT_PORT="$PORT_RESPECT"
export GATEWAY_REAL_AUTO_PORT="$PORT_REAL"
export GATEWAY_STUB_AUTO_PORT="$PORT_STUB"
export CLASSIFIER_STUB_ADMIN_URL="http://127.0.0.1:$PORT_STUB_ADMIN"
export QUALIFICATION_REPORT_DIR="$EVIDENCE_DIR"
if [[ "$SEMANTIC_ROUTING_BACKEND" == native ]]; then
  kubectl -n "$NAMESPACE" get pods -o json >"$EVIDENCE_DIR/native-pod-inventory.json"
  python3 "$SCRIPT_DIR/fixtures/qualify_multiturn_kind.py" native \
    2>&1 | tee "$EVIDENCE_DIR/native-mode-matrix.log"
  exit 0
fi
python3 "$SCRIPT_DIR/fixtures/qualify_multiturn_kind.py" tokenizer-boundary \
  2>&1 | tee "$EVIDENCE_DIR/tokenizer-boundary-gateway.log"
python3 "$SCRIPT_DIR/fixtures/qualify_multiturn_kind.py" pre 2>&1 | tee "$EVIDENCE_DIR/mode-matrix.log"

ON_CONFIG_SHA="$(sha256sum "$CONFIG_DIR/gateway-on.yaml" | cut -d' ' -f1)"
EMERGENCY_CONFIG="$STATE_DIR/gateway-emergency-stop.yaml"
EMERGENCY_HOST_CONFIG="$STATE_DIR/gateway-emergency-stop-host.yaml"
python3 - "$CONFIG_DIR/gateway-on.yaml" "$EMERGENCY_CONFIG" <<'PY'
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_text(encoding="utf-8")
needle = "disclosure_subjects: [pilot-user, empty-user, large-only-user]"
if source.count(needle) != 2:
    raise SystemExit("expected exactly two pilot disclosure policies in gateway-on config")
Path(sys.argv[2]).write_text(source.replace(needle, "disclosure_subjects: []"), encoding="utf-8")
PY
cp "$EMERGENCY_CONFIG" "$EVIDENCE_DIR/gateway-emergency-stop.yaml"
EMERGENCY_SHA="$(sha256sum "$EMERGENCY_CONFIG" | cut -d' ' -f1)"
printf '%s\n' "$ON_CONFIG_SHA" >"$EVIDENCE_DIR/gateway-on-config.sha256"
printf '%s\n' "$EMERGENCY_SHA" >"$EVIDENCE_DIR/emergency-disclosure-config.sha256"
sed "s|/var/lib/semantic-classifier/tokenizer.json|$MODEL_DIR/tokenizer.json|g" "$EMERGENCY_CONFIG" >"$EMERGENCY_HOST_CONFIG"
SEMANTIC_ROUTER_PILOT_PASSWORD="$PILOT_PASSWORD" \
SEMANTIC_ROUTER_DENIED_PASSWORD="$DENIED_PASSWORD" \
SEMANTIC_ROUTER_EMPTY_PASSWORD="$EMPTY_PASSWORD" \
SEMANTIC_ROUTER_LARGE_ONLY_PASSWORD="$LARGE_ONLY_PASSWORD" \
  "$AI_ON_BINARY" -c "$EMERGENCY_HOST_CONFIG" --validate >"$EVIDENCE_DIR/validate-emergency-disclosure-stop-config.log" 2>&1
kubectl -n "$NAMESPACE" create configmap gateway-emergency-stop-config \
  --from-file="config.yaml=$EMERGENCY_CONFIG" >"$EVIDENCE_DIR/emergency-disclosure-configmap.log"
stop_port_forwards
kubectl -n "$NAMESPACE" patch deployment gateway-on --type=json \
  -p="[{\"op\":\"replace\",\"path\":\"/spec/template/spec/volumes/0/configMap/name\",\"value\":\"gateway-emergency-stop-config\"},{\"op\":\"replace\",\"path\":\"/spec/template/metadata/annotations/config-source-sha256\",\"value\":\"$EMERGENCY_SHA\"}]" \
  >"$EVIDENCE_DIR/emergency-disclosure-stop-patch.json"
kubectl -n "$NAMESPACE" rollout status deployment/gateway-on --timeout=5m \
  | tee "$EVIDENCE_DIR/emergency-disclosure-stop-rollout.log"
ACTIVE_EMERGENCY_SHA="$(kubectl -n "$NAMESPACE" get deployment gateway-on -o jsonpath='{.spec.template.metadata.annotations.config-source-sha256}')"
if [[ "$ACTIVE_EMERGENCY_SHA" != "$EMERGENCY_SHA" ]]; then
  echo "Gateway Deployment does not report the emergency disclosure-stop config digest: $ACTIVE_EMERGENCY_SHA != $EMERGENCY_SHA"
  exit 1
fi
printf 'deployment-template-config-sha256=%s\n' "$ACTIVE_EMERGENCY_SHA" >"$EVIDENCE_DIR/emergency-disclosure-stop-active-config.txt"
start_port_forward off-stop gateway-off "$PORT_OFF" 8080
start_port_forward on-stop gateway-on "$PORT_ON" 8080
start_port_forward respect-stop gateway-on "$PORT_RESPECT" 8082
start_port_forward real-stop gateway-on "$PORT_REAL" 8081
start_port_forward stub-stop gateway-on "$PORT_STUB" 8083
start_port_forward classifier-stub-admin-stop classifier-stub "$PORT_STUB_ADMIN" 8080
export EMERGENCY_CONFIG_SHA256="$ACTIVE_EMERGENCY_SHA"
python3 "$SCRIPT_DIR/fixtures/qualify_multiturn_kind.py" emergency-stop \
  2>&1 | tee "$EVIDENCE_DIR/emergency-disclosure-stop-traffic.log"

stop_port_forwards
kubectl -n "$NAMESPACE" patch deployment gateway-on --type=json \
  -p="[{\"op\":\"replace\",\"path\":\"/spec/template/spec/volumes/0/configMap/name\",\"value\":\"gateway-on-config\"},{\"op\":\"replace\",\"path\":\"/spec/template/metadata/annotations/config-source-sha256\",\"value\":\"$ON_CONFIG_SHA\"}]" \
  >"$EVIDENCE_DIR/emergency-disclosure-restore-patch.json"
kubectl -n "$NAMESPACE" rollout status deployment/gateway-on --timeout=5m \
  | tee "$EVIDENCE_DIR/emergency-disclosure-restore-rollout.log"
ACTIVE_ON_SHA="$(kubectl -n "$NAMESPACE" get deployment gateway-on -o jsonpath='{.spec.template.metadata.annotations.config-source-sha256}')"
if [[ "$ACTIVE_ON_SHA" != "$ON_CONFIG_SHA" ]]; then
  echo "Gateway Deployment does not report the restored auto config digest: $ACTIVE_ON_SHA != $ON_CONFIG_SHA"
  exit 1
fi
printf 'deployment-template-config-sha256=%s\n' "$ACTIVE_ON_SHA" >"$EVIDENCE_DIR/emergency-disclosure-restored-config.txt"
start_port_forward off-resumed gateway-off "$PORT_OFF" 8080
start_port_forward on-resumed gateway-on "$PORT_ON" 8080
start_port_forward respect-resumed gateway-on "$PORT_RESPECT" 8082
start_port_forward real-resumed gateway-on "$PORT_REAL" 8081
start_port_forward stub-resumed gateway-on "$PORT_STUB" 8083
start_port_forward classifier-stub-admin-resumed classifier-stub "$PORT_STUB_ADMIN" 8080
export ON_CONFIG_SHA256="$ACTIVE_ON_SHA"
python3 "$SCRIPT_DIR/fixtures/qualify_multiturn_kind.py" resume-auto \
  2>&1 | tee "$EVIDENCE_DIR/emergency-disclosure-resume-traffic.log"

echo "Starting an in-flight pilot request before the configuration rollback."
python3 "$SCRIPT_DIR/fixtures/qualify_multiturn_kind.py" hold-rollout \
  >"$EVIDENCE_DIR/rollout-inflight.log" 2>&1 &
HOLD_PID="$!"
for _ in $(seq 1 240); do
  [[ -f "$EVIDENCE_DIR/rollout-hold.ready" ]] && break
  kill -0 "$HOLD_PID" 2>/dev/null || { cat "$EVIDENCE_DIR/rollout-inflight.log"; exit 1; }
  sleep 0.25
done
[[ -f "$EVIDENCE_DIR/rollout-hold.ready" ]] || { echo "Timed out waiting for active in-flight classifier call."; exit 1; }
ROLLBACK_SHA="$(sha256sum "$SCRIPT_DIR/config/gateway-rollback.yaml" | cut -d' ' -f1)"
printf '%s\n' "$ROLLBACK_SHA" >"$EVIDENCE_DIR/rollback-config.sha256"
kubectl -n "$NAMESPACE" patch deployment gateway-on --type=json \
  -p="[{\"op\":\"replace\",\"path\":\"/spec/template/spec/volumes/0/configMap/name\",\"value\":\"gateway-rollback-config\"},{\"op\":\"replace\",\"path\":\"/spec/template/metadata/annotations/config-source-sha256\",\"value\":\"$ROLLBACK_SHA\"}]" \
  >"$EVIDENCE_DIR/rollback-patch.json"
kubectl -n "$NAMESPACE" rollout status deployment/gateway-on --timeout=5m | tee "$EVIDENCE_DIR/rollback-rollout.log"
ACTIVE_SHA="$(kubectl -n "$NAMESPACE" get deployment gateway-on -o jsonpath='{.spec.template.metadata.annotations.config-source-sha256}')"
if [[ "$ACTIVE_SHA" != "$ROLLBACK_SHA" ]]; then
  echo "Gateway Deployment does not report the rollback config digest: $ACTIVE_SHA != $ROLLBACK_SHA"
  exit 1
fi
printf 'deployment-template-config-sha256=%s\n' "$ACTIVE_SHA" >"$EVIDENCE_DIR/rollback-active-config.txt"

ROLLBACK_REQUEST_ID="$(cat "$EVIDENCE_DIR/rollout-hold.request_id")"
cancelled=0
for _ in $(seq 1 80); do
  if python3 - "$EVIDENCE_DIR/receipts/classifier-stub.jsonl" "$ROLLBACK_REQUEST_ID" <<'PY'
import json
import sys

path, request_id = sys.argv[1:]
try:
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
except FileNotFoundError:
    rows = []
raise SystemExit(0 if any(row.get("event") == "cancelled" and row.get("request_id") == request_id for row in rows) else 1)
PY
  then
    cancelled=1
    break
  fi
  sleep 0.25
done
touch "$EVIDENCE_DIR/rollout-hold.release"
wait "$HOLD_PID" || { cat "$EVIDENCE_DIR/rollout-inflight.log"; exit 1; }
HOLD_PID=""
if [[ "$cancelled" != 1 ]]; then
  echo "In-flight classifier request did not reach its configured deadline while the old pilot request was draining."
  exit 1
fi
cat "$EVIDENCE_DIR/rollout-inflight.log"

stop_port_forwards
read -r PORT_OFF PORT_ON PORT_RESPECT PORT_REAL PORT_STUB_ADMIN < <(python3 - <<'PY'
import socket

sockets = []
ports = []
for _ in range(5):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sockets.append(sock)
    ports.append(str(sock.getsockname()[1]))
print(*ports)
for sock in sockets:
    sock.close()
PY
)
start_port_forward off-post gateway-off "$PORT_OFF" 8080
start_port_forward on-post gateway-on "$PORT_ON" 8080
start_port_forward respect-post gateway-on "$PORT_RESPECT" 8082
start_port_forward rollback-pilot-explicit gateway-on "$PORT_REAL" 8081
start_port_forward classifier-stub-admin-post classifier-stub "$PORT_STUB_ADMIN" 8080
export GATEWAY_OFF_PORT="$PORT_OFF"
export GATEWAY_ON_PORT="$PORT_ON"
export GATEWAY_RESPECT_PORT="$PORT_RESPECT"
export GATEWAY_REAL_AUTO_PORT="$PORT_REAL"
export GATEWAY_STUB_AUTO_PORT="$PORT_REAL"
export CLASSIFIER_STUB_ADMIN_URL="http://127.0.0.1:$PORT_STUB_ADMIN"
export ROLLBACK_CONFIG_SHA256="$ROLLBACK_SHA"
export ACTIVE_CONFIG_SHA256="$ACTIVE_SHA"
python3 "$SCRIPT_DIR/fixtures/qualify_multiturn_kind.py" post 2>&1 | tee "$EVIDENCE_DIR/rollback-traffic.log"

echo "Final Kind resources and runtime image identities."
capture_cluster_snapshot
kubectl -n "$NAMESPACE" get all -o wide >"$EVIDENCE_DIR/final-resources.txt"
echo "Verified source commit and image runtime identities in $EVIDENCE_DIR."
