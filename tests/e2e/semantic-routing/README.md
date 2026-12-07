# Semantic-routing Kind E2E

This repository-owned qualification builds feature-off and feature-on Praxis AI
gateways, deploys them with the pinned llm-d classifier, a controllable gRPC
fixture, receipt recorders, and two independent vLLM VCR backends, then exercises
the listener mode and rollback contract through real HTTP traffic.

The run uses synthetic Basic Auth, synthetic request text, and VCR responses. It
qualifies the tested integration and transport. It does not qualify production
identity or disclosure policy, real generation quality, or a production model
pair.

## Prerequisites

- Rust and Cargo 1.96 or newer.
- CMake 3.31 or newer. The runner installs CMake 3.31.6 in its private temporary
  directory when the host version is older.
- Docker with a working local daemon, Kind, kubectl, Git, `rg`, Python 3, curl,
  OpenSSL, `sha256sum`, `timeout`, and `readlink`.
- `PROTOC` set to the reviewed `libprotoc 3.13.0` binary whose SHA-256 is
  `ddba79974e1329d6c53bf6a61decb1ca05fcb270ff9e75400389b8908efcce8a`.
- Enough disk for a release Praxis AI build, the llm-d classifier build, and
  several local container images. The model artifacts are about 90 MiB and are
  stored outside Git.
- Access to the public GitHub source and Hugging Face artifact URLs used by the
  immutable source pins. No provider credentials or paid APIs are used.

The `PROTOC` executable used by the earlier proof was provided by the PyTorch
2.11.0 package. Discover an installed copy with:

```sh
find "$HOME/.local" -type f -name protoc -executable -print
```

Check the repository contract and host tools before building:

```sh
PROTOC=/path/to/pinned/protoc cargo xtask e2e semantic-routing preflight --runtime
```

## Prepare the classifier artifacts

Artifact downloads happen only when this command is run. It fetches the five
model files at the pinned `cnuland/llm-d-sc-complexity` revision and verifies
all six files, including the pinned tokenizer, against `artifacts.sha256`.
Existing mismatched files fail closed. Keep the output directory outside the
checkout:

```sh
cargo xtask e2e semantic-routing prepare-artifacts \
  --artifact-dir /var/tmp/praxis-semantic-routing-artifacts
```

The real classifier source is fetched by the run at the exact commit in
`pins.json`, unless `--llmd-checkout` names a clean checkout at that commit.
The AI Cargo lock supplies the exact Core dependency revision; `--core-checkout`
can additionally verify a local Core checkout matches it.

## Run the complete Kind qualification

The command refuses an existing evidence directory, creates a unique Kind
cluster and namespace, uses a mode-0600 kubeconfig in a mode-0700 temporary
directory, and removes the cluster and image tags it can identify as owned by
that run. Use a new evidence path for every attempt:

```sh
PROTOC=/path/to/pinned/protoc cargo xtask e2e semantic-routing run \
  --artifact-dir /var/tmp/praxis-semantic-routing-artifacts \
  --evidence-dir /var/tmp/praxis-semantic-routing-evidence/run-001
```

To run the supplied candidate from a separate clean checkout, build the xtask
there and use its default AI checkout. The optional `--ai-checkout` is for
explicit source selection and must name a clean checkout. `--keep-cluster` is a
diagnostic option: it retains the cluster, task image tags, private kubeconfig,
and temporary deployment inputs. Do not use it for normal qualification.

The runner builds both gateway feature modes from the candidate source and
deploys only internal ClusterIP Services. The acceptance traffic covers:

- Feature-off, feature-on without listener opt-in, `respect_client`, and the
  dedicated admin-enabled `auto_route` listener.
- Explicit byte parity, model override behavior, FULL-history routing to each
  VCR backend, requested/effective/wire model and output-limit receipts, and
  progressive SSE.
- Authentication, disclosure, hard eligibility, malformed and ambiguous
  history, duplicate model fields, spoofed routing facts, invalid classifier
  responses, and unauthorized fallback.
- Tokenizer boundaries, timeout versus remote gRPC statuses and overload,
  HTTP/1 reset cancellation recorded after the client reset and at least 250 ms
  before the advertised RPC deadline, zero late backend dispatch, and a
  successful follow-up RPC proving admission recovery. The measured reset-to-
  cancellation delay is included in the evidence. The reset proof is separate
  from the saturation workload.
- Ordinary traffic during classifier saturation, emergency disclosure stop,
  configuration rollback, and post-rollback traffic.

The full run also replays classifier admission/tokenizer deadline and remote
status unit tests, the gateway history-validation timeout integration test,
and the HTTP/2 reset integration test. The last test checks that the
classifier observes cancellation while a sibling HTTP/2 exchange continues.
These are local AI/Core regressions; their evidence is reported separately
from Kind traffic.

The run also port-forwards the deployed real classifier only to the local test
process and executes the ignored
`real_tokenizer_boundary_is_checked_before_classification` test with the
prepared tokenizer. The test saves the actual boundary bodies; the runner then
sends both through the deployed pilot listener. It requires exactly 256 IDs to
reach the real classifier and one expected backend, while the 257-ID request is
rejected with zero classifier and backend receipts. Evidence is in
`tokenizer-boundary.log`, `tokenizer-boundary-receipt.json`, and
`tokenizer-boundary-gateway.json`.

## Evidence and failure triage

The evidence directory contains `summary.json`, `run-report.md`, exact source
and lock identities, build logs, source and artifact fingerprints, config
generation hashes, backend and classifier receipts, pod image IDs, events, and
named JSON acceptance results. On failure, inspect these first:

```text
first-failed-assertion.txt
first-failure-line.txt
run.log
events.txt
pods.txt
logs/
receipts/
summary.json
```

Failed runs exit nonzero. The runner captures pod events, descriptions, and
container logs before teardown. It verifies the Kind node labels and container
IDs before deletion, and it checks each task image ID before removing the run's
unique image tag. Shared base images and unrelated clusters, containers,
networks, and caches are left alone.

For `--keep-cluster`, the run log prints the private kubeconfig and temporary
state directory. After inspection, remove only that cluster and state:

```sh
kind delete cluster --name <cluster-name>
rm -rf -- <printed-private-state-directory>
```

Keep run evidence and private temporary inputs out of commits. Do not copy the
generated ConfigMap or Kubernetes Secret manifest into a public artifact.

## Fast checks

```sh
cargo xtask e2e semantic-routing preflight
cargo test -p xtask semantic_routing_e2e::tests -- --nocapture
SEMANTIC_CLASSIFIER_TOKENIZER_PATH=/var/tmp/praxis-semantic-routing-artifacts/tokenizer.json \
  cargo test --locked -p praxis-ai-filters --features semantic-classifier --lib \
  inference::semantic_classifier::tests -- --nocapture
SEMANTIC_CLASSIFIER_TOKENIZER_PATH=/var/tmp/praxis-semantic-routing-artifacts/tokenizer.json \
  cargo test --locked -p praxis-tests-integration --test suite \
  --features semantic-classifier -- \
  examples::model_selection::http2_reset_cancels_only_its_auto_request_and_keeps_a_sibling_stream_healthy --exact
SEMANTIC_CLASSIFIER_TOKENIZER_PATH=/var/tmp/praxis-semantic-routing-artifacts/tokenizer.json \
  cargo test --locked -p praxis-tests-integration --test suite \
  --features semantic-classifier -- \
  examples::model_selection::model_selection_history_validation_deadline_does_not_use_timeout_fallback --exact
# Run with the pinned classifier reachable at 127.0.0.1:50051.
SEMANTIC_CLASSIFIER_ENDPOINT=http://127.0.0.1:50051 \
SEMANTIC_CLASSIFIER_TOKENIZER_PATH=/var/tmp/praxis-semantic-routing-artifacts/tokenizer.json \
  cargo test --locked -p praxis-ai-filters --features semantic-classifier --lib \
  inference::model_selection::tests::real_tokenizer_boundary_is_checked_before_classification \
  -- --ignored --exact --nocapture
```

The full Kind command rebuilds the feature-off and feature-on gateway images
from the selected AI source and verifies the Core revision in `Cargo.lock`.

## Native classifier lane

The model-selection filter keeps one policy for both classifier transports.
Build with `semantic-classifier-native` for HTTP only. The existing
`semantic-classifier` feature adds the optional llm-d transport. An ordinary
listener or `respect_client` uses neither service. For admin-enabled
`auto_route`, a classifier with no backend or legacy endpoint selects native.
Set `artifact_sha256`, `token_env` and the verified tokenizer, and bind the
filter's `outbound_chain` to the approved HTTP classifier cluster. Supply a
service bearer token through the named environment variable. `backend: llmd`
requires an approved gRPC endpoint. Legacy endpoint-only settings keep their
llm-d meaning. Switching backend requires a configuration change.

Use the same xtask with a clean standalone classifier revision and the
taxonomy JSON pinned by `native-manifest.json`:

```sh
PROTOC=/path/to/pinned/protoc cargo xtask e2e semantic-routing run \
  --artifact-dir /path/to/pinned/complexity-artifacts \
  --core-checkout /path/to/locked/praxis \
  --native-checkout /path/to/clean/standalone-router \
  --native-anchors /path/to/pinned/complexity.json \
  --evidence-dir /path/to/new/native-kind-run
```

The fixture generates separate Core outbound HTTP chains for the pinned MiniLM
service and the failure recorder. Native builds don't fetch or run an llm-d
service. The native run checks cluster inventory, explicit-model requests,
authorization, disclosure, model eligibility, largest history rejection,
typed timeout and error behavior, ordered history, backend model and output
cap, and progressive SSE. The optional llm-d lane retains its own rollback
and cancellation tests. Joined native cancellation and endpoint accounting
require a separate explicit verdict.

To run the same xtask without compiling unrelated developer subcommands, use
`cargo run --locked -p xtask --no-default-features --features semantic-routing-e2e -- e2e semantic-routing`
followed by the normal subcommand and flags. The Kind runner still builds the
actual gateway and classifier binaries.
