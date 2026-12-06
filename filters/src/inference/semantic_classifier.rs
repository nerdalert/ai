// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Feature-gated gRPC transport for llm-d semantic evidence.
//!
//! The classifier returns ranked signals only. Model policy and routing remain
//! in `model_selection` and `intelligent_route`.

use std::{
    collections::BTreeSet,
    future::Future,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use sha2::Sha256;
use tokio::sync::{OnceCell, OwnedSemaphorePermit, Semaphore};
use tonic::{Request, Status, transport::Channel};

use super::model_selection::{
    ClassifierFailure, EvidenceOutcome, PreflightFailure, RankedLabel, SemanticClassifierConfig, SemanticEvidence,
    SemanticModelSelector,
};

/// The pinned llm-d `classify` protobuf API.
#[expect(
    clippy::allow_attributes,
    reason = "the generated tonic module needs its local lint envelope"
)]
#[expect(
    clippy::allow_attributes_without_reason,
    reason = "tonic and prost emit generated allow attributes without reason text"
)]
#[allow(
    clippy::missing_docs_in_private_items,
    clippy::clone_on_ref_ptr,
    reason = "prost and tonic generate transport details that this client does not own"
)]
#[expect(unused_qualifications, reason = "tonic-generated code uses fully qualified paths")]
pub(crate) mod proto {
    #![allow(
        clippy::all,
        clippy::pedantic,
        reason = "tonic-generated bindings for the pinned llm-d protocol"
    )]
    tonic::include_proto!("classify");
}

/// Persistent HTTP/2 client with a fixed worker ceiling and artifact-matched
/// tokenizer preflight. The channel is shared across cloned requests.
pub(crate) struct GrpcSemanticClassifier {
    /// Lazy persistent HTTP/2 client, initialized on the first admitted call.
    client: OnceCell<proto::classify_client::ClassifyClient<Channel>>,
    /// Validated classifier endpoint used by the lazy channel initializer.
    endpoint: tonic::transport::Endpoint,
    /// Shared admission slots held through tokenization, RPC, and validation.
    slots: Arc<Semaphore>,
    /// End-to-end limit for local work and the remote classifier call.
    timeout: Duration,
    /// Maximum serialized request size accepted by the gRPC client.
    max_request_bytes: usize,
    /// Maximum serialized response size accepted by the gRPC client.
    max_response_bytes: usize,
    /// Maximum tokenizer IDs accepted without truncation.
    max_input_tokens: usize,
    /// Checked tokenizer used for complete-history preflight.
    tokenizer: Arc<tokenizers::Tokenizer>,
    #[cfg(test)]
    tokenization_gate: Option<Arc<TokenizationGate>>,
    #[cfg(test)]
    status_mapping_gate: Option<Arc<StatusMappingGate>>,
    #[cfg(test)]
    tokenizer_started: Arc<std::sync::atomic::AtomicUsize>,
    /// Expected identity returned by the classifier.
    expected_classifier_id: String,
    /// Expected model artifact revision returned by the classifier.
    expected_model_revision: String,
    /// Expected tokenizer artifact revision returned by the classifier.
    expected_tokenizer_revision: String,
    /// Expected taxonomy revision returned by the classifier.
    expected_taxonomy_revision: String,
}

impl GrpcSemanticClassifier {
    /// Validate the immutable client configuration and connect lazily. No
    /// request text is read, logged, or sent during construction.
    pub(crate) fn new(config: SemanticClassifierConfig) -> Result<Self, String> {
        validate_client_limits(&config)?;
        validate_classifier_identity(&config)?;
        validate_tokenizer_digest(&config.tokenizer_sha256)?;
        let tokenizer = load_tokenizer(&config)?;
        let endpoint = tonic::transport::Endpoint::from_shared(config.endpoint.clone())
            .map_err(|_error| "semantic_classifier.endpoint is not a valid gRPC URI".to_owned())?
            .connect_timeout(Duration::from_millis(config.timeout_ms));

        Ok(Self {
            client: OnceCell::new(),
            endpoint,
            slots: Arc::new(Semaphore::new(config.max_concurrent_requests)),
            timeout: Duration::from_millis(config.timeout_ms),
            max_request_bytes: config.max_request_bytes,
            max_response_bytes: config.max_response_bytes,
            max_input_tokens: config.max_input_tokens,
            tokenizer,
            #[cfg(test)]
            tokenization_gate: None,
            #[cfg(test)]
            status_mapping_gate: None,
            #[cfg(test)]
            tokenizer_started: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            expected_classifier_id: config.classifier_id,
            expected_model_revision: config.model_revision,
            expected_tokenizer_revision: config.tokenizer_revision,
            expected_taxonomy_revision: config.taxonomy_revision,
        })
    }

    /// Pause test RPC status mapping after the transport result has arrived.
    #[cfg(test)]
    async fn before_remote_status_mapping(&self) {
        if let Some(gate) = &self.status_mapping_gate {
            gate.entered.notify_one();
            gate.release.notified().await;
        }
    }
}

/// Validate concurrency, request, response, token, and deadline limits.
fn validate_client_limits(config: &SemanticClassifierConfig) -> Result<(), String> {
    if config.timeout_ms == 0 || config.timeout_ms > 10_000 {
        return Err("semantic_classifier.timeout_ms must be 1-10000".into());
    }
    if !(1..=64).contains(&config.max_concurrent_requests) {
        return Err("semantic_classifier.max_concurrent_requests must be 1-64".into());
    }
    if !(513..=65_536).contains(&config.max_request_bytes) {
        return Err("semantic_classifier.max_request_bytes must be 513-65536".into());
    }
    if !(1..=32_768).contains(&config.max_response_bytes) {
        return Err("semantic_classifier.max_response_bytes must be 1-32768".into());
    }
    if !(1..=256).contains(&config.max_input_tokens) {
        return Err("semantic_classifier.max_input_tokens must be 1-256".into());
    }
    Ok(())
}

/// Require all classifier, model, tokenizer, and taxonomy IDs to be explicit.
fn validate_classifier_identity(config: &SemanticClassifierConfig) -> Result<(), String> {
    for (name, value) in [
        ("classifier_id", &config.classifier_id),
        ("model_revision", &config.model_revision),
        ("tokenizer_revision", &config.tokenizer_revision),
        ("taxonomy_revision", &config.taxonomy_revision),
    ] {
        if value.trim().is_empty() || value.len() > 256 {
            return Err(format!("semantic_classifier.{name} must be 1-256 nonblank bytes"));
        }
    }
    Ok(())
}

/// Require a 64-character hexadecimal SHA-256 tokenizer digest.
fn validate_tokenizer_digest(digest: &str) -> Result<(), String> {
    if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("semantic_classifier.tokenizer_sha256 must be a 64-character hex digest".into());
    }
    Ok(())
}

/// Load the local tokenizer only after verifying its configured content digest.
fn load_tokenizer(config: &SemanticClassifierConfig) -> Result<Arc<tokenizers::Tokenizer>, String> {
    let tokenizer_bytes = std::fs::read(&config.tokenizer_path)
        .map_err(|error| format!("semantic_classifier tokenizer could not be read: {error}"))?;
    let digest = <Sha256 as sha2::Digest>::digest(&tokenizer_bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    if !digest.eq_ignore_ascii_case(&config.tokenizer_sha256) {
        return Err("semantic_classifier tokenizer digest does not match the configured SHA-256".into());
    }
    let tokenizer = Arc::new(
        tokenizers::Tokenizer::from_bytes(&tokenizer_bytes)
            .map_err(|_error| "semantic_classifier tokenizer JSON is invalid".to_owned())?,
    );
    let truncation = tokenizer
        .get_truncation()
        .ok_or_else(|| "semantic_classifier tokenizer does not declare truncation".to_owned())?;
    if truncation.max_length != config.max_input_tokens {
        return Err("semantic_classifier.max_input_tokens does not match tokenizer.json".into());
    }
    Ok(tokenizer)
}

/// Count IDs without the tokenizer's configured truncation. FULL history is
/// either sent completely or rejected before classifier disclosure.
fn input_token_count(tokenizer: &tokenizers::Tokenizer, context: &str) -> Result<usize, PreflightFailure> {
    let mut no_truncation = tokenizer.clone();
    no_truncation
        .with_truncation(None)
        .map_err(|_error| PreflightFailure::InvalidTokenizer)?;
    let encoding = no_truncation
        .encode(context, true)
        .map_err(|_error| PreflightFailure::InvalidTokenizer)?;
    Ok(encoding.get_ids().len())
}

/// Mark detached tokenizer work canceled when the request future is dropped.
/// The blocking worker still owns its semaphore permit until encoding stops.
struct CancelTokenizerOnDrop {
    /// Shared cancellation flag observed by the blocking worker.
    cancellation: Arc<AtomicBool>,
    /// False after the tokenizer worker has finished and joined successfully.
    armed: bool,
}

impl CancelTokenizerOnDrop {
    /// Avoid marking completed tokenizer work canceled.
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelTokenizerOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.cancellation.store(true, Ordering::Release);
        }
    }
}

#[cfg(test)]
struct TokenizationGate {
    started: std::sync::Barrier,
    release: std::sync::Barrier,
}

#[cfg(test)]
struct StatusMappingGate {
    entered: tokio::sync::Notify,
    release: tokio::sync::Notify,
}

#[async_trait::async_trait]
impl SemanticModelSelector for GrpcSemanticClassifier {
    async fn classify(&self, request_id: &str, context: &str) -> Result<SemanticEvidence, ClassifierFailure> {
        validate_input(self, context, request_id)?;
        let deadline = tokio::time::Instant::now() + self.timeout;
        let permit = admit_and_tokenize(self, context, deadline).await?;
        check_deadline(deadline)?;
        let request = proto::ClassifyRequest {
            request_id: request_id.to_owned(),
            session_id: String::new(),
            context: context.to_owned(),
            signals: vec!["complexity".to_owned()],
            context_completeness: proto::ContextCompleteness::Full as i32,
        };
        let mut grpc_request = Request::new(request);
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            drop(permit);
            return Err(ClassifierFailure::Timeout);
        }
        grpc_request.set_timeout(remaining);
        let call = Box::pin(call_classifier(self, grpc_request, deadline));
        let response = call.await?;
        check_deadline(deadline)?;
        decode_evidence(self, request_id, *response)
    }
}

/// Reject oversized input before admission and establish a local deadline.
fn validate_input(client: &GrpcSemanticClassifier, context: &str, request_id: &str) -> Result<(), ClassifierFailure> {
    if context.len() > client.max_request_bytes.saturating_sub(512) {
        return Err(ClassifierFailure::Preflight(PreflightFailure::TooManyBytes));
    }
    if request_id.len() > 256 {
        return Err(ClassifierFailure::InvalidResponse);
    }
    Ok(())
}

/// Tokenize under the shared admission slot and keep it until worker completion.
#[expect(
    clippy::too_many_lines,
    reason = "admission, detached tokenization, deadline, and permit lifetime form one resource-control boundary"
)]
async fn admit_and_tokenize(
    client: &GrpcSemanticClassifier,
    context: &str,
    deadline: tokio::time::Instant,
) -> Result<OwnedSemaphorePermit, ClassifierFailure> {
    let permit = Arc::clone(&client.slots)
        .try_acquire_owned()
        .map_err(|_error| ClassifierFailure::Overloaded)?;
    check_deadline(deadline).map_err(|_error| ClassifierFailure::Preflight(PreflightFailure::DeadlineExceeded))?;

    let cancellation = Arc::new(AtomicBool::new(false));
    let mut cancel_guard = CancelTokenizerOnDrop {
        cancellation: Arc::clone(&cancellation),
        armed: true,
    };
    let worker_cancellation = Arc::clone(&cancellation);
    let tokenizer = Arc::clone(&client.tokenizer);
    let context_for_tokenizer = context.to_owned();
    #[cfg(test)]
    let tokenization_gate = client.tokenization_gate.clone();
    #[cfg(test)]
    let tokenizer_started = Arc::clone(&client.tokenizer_started);
    let tokenization = tokio::task::spawn_blocking(move || {
        if worker_cancellation.load(Ordering::Acquire) || tokio::time::Instant::now() >= deadline {
            return (permit, None);
        }
        #[cfg(test)]
        if let Some(gate) = tokenization_gate {
            gate.started.wait();
            gate.release.wait();
        }
        if worker_cancellation.load(Ordering::Acquire) || tokio::time::Instant::now() >= deadline {
            return (permit, None);
        }
        #[cfg(test)]
        tokenizer_started.fetch_add(1, Ordering::SeqCst);
        (permit, Some(input_token_count(&tokenizer, &context_for_tokenizer)))
    });
    let (permit, token_count) = match tokio::time::timeout_at(deadline, tokenization).await {
        Err(_) => return Err(ClassifierFailure::Preflight(PreflightFailure::DeadlineExceeded)),
        Ok(Err(_)) => return Err(ClassifierFailure::Preflight(PreflightFailure::InvalidTokenizer)),
        Ok(Ok(result)) => result,
    };
    cancel_guard.disarm();
    let Some(token_count) = token_count else {
        drop(permit);
        return Err(ClassifierFailure::Preflight(PreflightFailure::DeadlineExceeded));
    };
    let token_count = token_count.map_err(ClassifierFailure::Preflight)?;
    if token_count > client.max_input_tokens {
        return Err(ClassifierFailure::Preflight(PreflightFailure::TooManyTokens));
    }
    check_deadline(deadline)?;
    Ok(permit)
}

/// Connect once and perform one classifier RPC before the same local deadline.
async fn call_classifier(
    client: &GrpcSemanticClassifier,
    grpc_request: Request<proto::ClassifyRequest>,
    deadline: tokio::time::Instant,
) -> Result<Box<proto::ClassifyResponse>, ClassifierFailure> {
    let initialize = Box::pin(client.client.get_or_try_init(|| async {
        client.endpoint.clone().connect().await.map(|channel| {
            proto::classify_client::ClassifyClient::new(channel)
                .max_encoding_message_size(client.max_request_bytes)
                .max_decoding_message_size(client.max_response_bytes)
        })
    }));
    let rpc_channel = match wait_for_local_deadline(deadline, initialize).await? {
        Err(_error) => return Err(ClassifierFailure::Unavailable),
        Ok(client) => client,
    };
    let mut rpc_client = rpc_channel.clone();
    let rpc = Box::pin(rpc_client.classify(grpc_request));
    match wait_for_local_deadline(deadline, rpc).await? {
        Err(status) => {
            #[cfg(test)]
            client.before_remote_status_mapping().await;
            Err(map_status(&status))
        },
        Ok(response) => Ok(Box::new(response.into_inner())),
    }
}

/// Prefer the gateway timer when it has elapsed before a network future is polled.
async fn wait_for_local_deadline<T>(
    deadline: tokio::time::Instant,
    future: impl Future<Output = T>,
) -> Result<T, ClassifierFailure> {
    tokio::select! {
        biased;
        () = tokio::time::sleep_until(deadline) => Err(ClassifierFailure::Timeout),
        result = future => Ok(result),
    }
}

/// Check a monotonic request deadline between synchronous phases.
fn check_deadline(deadline: tokio::time::Instant) -> Result<(), ClassifierFailure> {
    if tokio::time::Instant::now() >= deadline {
        Err(ClassifierFailure::Timeout)
    } else {
        Ok(())
    }
}

/// Validate response identity and convert the full ordered rank list to evidence.
fn decode_evidence(
    client: &GrpcSemanticClassifier,
    request_id: &str,
    response: proto::ClassifyResponse,
) -> Result<SemanticEvidence, ClassifierFailure> {
    if response.request_id != request_id
        || response.classifier_id != client.expected_classifier_id
        || response.model_revision != client.expected_model_revision
        || response.tokenizer_revision != client.expected_tokenizer_revision
        || response.taxonomy_revision != client.expected_taxonomy_revision
    {
        return Err(ClassifierFailure::InvalidResponse);
    }
    let status =
        proto::ClassificationStatus::try_from(response.status).map_err(|_error| ClassifierFailure::InvalidResponse)?;
    let outcome = decode_outcome(status, response.ranked)?;
    Ok(SemanticEvidence {
        request_id: response.request_id,
        classifier_id: response.classifier_id,
        model_revision: response.model_revision,
        tokenizer_revision: response.tokenizer_revision,
        taxonomy_revision: response.taxonomy_revision,
        outcome,
    })
}

/// Decode a status and validate every ranked signal in the response.
fn decode_outcome(
    status: proto::ClassificationStatus,
    ranks: Vec<proto::RankedSignal>,
) -> Result<EvidenceOutcome, ClassifierFailure> {
    match status {
        proto::ClassificationStatus::Abstain if ranks.is_empty() => Ok(EvidenceOutcome::Abstain),
        proto::ClassificationStatus::Unavailable => Err(ClassifierFailure::Unavailable),
        proto::ClassificationStatus::Unspecified | proto::ClassificationStatus::Abstain => {
            Err(ClassifierFailure::InvalidResponse)
        },
        proto::ClassificationStatus::Ok => decode_ranks(ranks),
    }
}

/// Validate the complete sorted label set and preserve each raw score.
fn decode_ranks(ranks: Vec<proto::RankedSignal>) -> Result<EvidenceOutcome, ClassifierFailure> {
    let expected = BTreeSet::from(["SIMPLE", "MEDIUM", "COMPLEX", "REASONING"]);
    let labels: BTreeSet<&str> = ranks.iter().map(|rank| rank.label.as_str()).collect();
    if labels != expected || ranks.len() != expected.len() {
        return Err(ClassifierFailure::InvalidResponse);
    }
    let mut ranked = Vec::with_capacity(ranks.len());
    let mut previous = f32::INFINITY;
    for signal in ranks {
        if !signal.score.is_finite() || signal.score > previous {
            return Err(ClassifierFailure::InvalidResponse);
        }
        previous = signal.score;
        ranked.push(RankedLabel {
            label: signal.label,
            score: signal.score,
        });
    }
    Ok(EvidenceOutcome::Ranked(ranked))
}

/// Map a received gRPC status; only the local timer can produce `Timeout`.
fn map_status(status: &Status) -> ClassifierFailure {
    match status.code() {
        // A received status is a remote outcome, even if local wall time has
        // advanced while the caller is being rescheduled. The local timer branch
        // in call_classifier is the sole source of timeout fallback eligibility.
        tonic::Code::DeadlineExceeded | tonic::Code::Cancelled => ClassifierFailure::Unavailable,
        tonic::Code::ResourceExhausted => ClassifierFailure::Overloaded,
        tonic::Code::InvalidArgument | tonic::Code::DataLoss => ClassifierFailure::InvalidResponse,
        _ => ClassifierFailure::Unavailable,
    }
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "test fixture assertions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "local gRPC tests use deterministic fixtures and keep each protocol scenario together"
)]
mod tests {
    use std::{
        future::pending,
        net::SocketAddr,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::Duration,
    };

    use tokio::{
        net::TcpListener,
        sync::{Mutex, Notify, RwLock, oneshot},
        task::JoinHandle,
        time::{sleep, timeout},
    };
    use tokio_stream::wrappers::TcpListenerStream;
    use tonic::{Code, Request, Response, Status, transport::Server};

    use super::*;

    const CLASSIFIER_ID: &str = "fixture-classifier";
    const MODEL_REVISION: &str = "model-revision";
    const TOKENIZER_REVISION: &str = "tokenizer-revision";
    const TAXONOMY_REVISION: &str = "taxonomy-revision";

    #[derive(Clone)]
    enum Behavior {
        Valid,
        Delay(Duration),
        Hold,
        GrpcStatus(Code),
        AppUnavailable,
        WrongModelRevision,
        WrongRequestId,
        DuplicateRank,
        CancelledWithTimeoutText,
    }

    #[derive(Clone)]
    struct ObservedRequest {
        request: proto::ClassifyRequest,
        grpc_timeout: Option<String>,
    }

    struct TestState {
        behavior: RwLock<Behavior>,
        requests: Mutex<Vec<ObservedRequest>>,
        connections: AtomicUsize,
        started: AtomicUsize,
        started_notify: Notify,
        cancelled: AtomicUsize,
        cancelled_notify: Notify,
    }

    impl TestState {
        fn new(behavior: Behavior) -> Self {
            Self {
                behavior: RwLock::new(behavior),
                requests: Mutex::new(Vec::new()),
                connections: AtomicUsize::new(0),
                started: AtomicUsize::new(0),
                started_notify: Notify::new(),
                cancelled: AtomicUsize::new(0),
                cancelled_notify: Notify::new(),
            }
        }
    }

    struct CancellationProbe {
        state: Arc<TestState>,
        completed: bool,
    }

    impl Drop for CancellationProbe {
        fn drop(&mut self) {
            if !self.completed {
                self.state.cancelled.fetch_add(1, Ordering::SeqCst);
                self.state.cancelled_notify.notify_one();
            }
        }
    }

    struct TestService {
        state: Arc<TestState>,
    }

    #[async_trait::async_trait]
    impl proto::classify_server::Classify for TestService {
        async fn classify(
            &self,
            request: Request<proto::ClassifyRequest>,
        ) -> Result<Response<proto::ClassifyResponse>, Status> {
            let grpc_timeout = request
                .metadata()
                .get("grpc-timeout")
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            let request = request.into_inner();
            self.state.requests.lock().await.push(ObservedRequest {
                request: request.clone(),
                grpc_timeout,
            });
            self.state.started.fetch_add(1, Ordering::SeqCst);
            self.state.started_notify.notify_one();
            let mut probe = CancellationProbe {
                state: Arc::clone(&self.state),
                completed: false,
            };
            let behavior = self.state.behavior.read().await.clone();
            match behavior {
                Behavior::Valid
                | Behavior::AppUnavailable
                | Behavior::WrongModelRevision
                | Behavior::WrongRequestId
                | Behavior::DuplicateRank => {},
                Behavior::Delay(duration) => sleep(duration).await,
                Behavior::Hold => pending::<()>().await,
                Behavior::GrpcStatus(code) => {
                    probe.completed = true;
                    return Err(Status::new(code, "test status"));
                },
                Behavior::CancelledWithTimeoutText => {
                    probe.completed = true;
                    return Err(Status::cancelled("Timeout expired"));
                },
            }
            let response = response_for(&request, &behavior);
            probe.completed = true;
            Ok(Response::new(response))
        }
    }

    struct RunningServer {
        address: SocketAddr,
        state: Arc<TestState>,
        shutdown: Option<oneshot::Sender<()>>,
        task: JoinHandle<Result<(), tonic::transport::Error>>,
    }

    impl RunningServer {
        async fn stop(mut self) {
            if let Some(shutdown) = self.shutdown.take() {
                let _shutdown_result = shutdown.send(());
            }
            self.task.await.unwrap().unwrap();
        }
    }

    fn response_for(request: &proto::ClassifyRequest, behavior: &Behavior) -> proto::ClassifyResponse {
        let mut response = proto::ClassifyResponse {
            request_id: request.request_id.clone(),
            classifier_id: CLASSIFIER_ID.to_owned(),
            model_revision: MODEL_REVISION.to_owned(),
            tokenizer_revision: TOKENIZER_REVISION.to_owned(),
            taxonomy_revision: TAXONOMY_REVISION.to_owned(),
            status: proto::ClassificationStatus::Ok as i32,
            ranked: vec![
                proto::RankedSignal {
                    label: "REASONING".to_owned(),
                    score: 0.9,
                },
                proto::RankedSignal {
                    label: "COMPLEX".to_owned(),
                    score: 0.7,
                },
                proto::RankedSignal {
                    label: "MEDIUM".to_owned(),
                    score: 0.3,
                },
                proto::RankedSignal {
                    label: "SIMPLE".to_owned(),
                    score: 0.1,
                },
            ],
        };
        match behavior {
            Behavior::AppUnavailable => {
                response.status = proto::ClassificationStatus::Unavailable as i32;
                response.ranked.clear();
            },
            Behavior::WrongModelRevision => response.model_revision = "stale-model".to_owned(),
            Behavior::WrongRequestId => response.request_id = "different-request".to_owned(),
            Behavior::DuplicateRank => response.ranked[1].label = "REASONING".to_owned(),
            Behavior::Valid
            | Behavior::Delay(_)
            | Behavior::Hold
            | Behavior::GrpcStatus(_)
            | Behavior::CancelledWithTimeoutText => {},
        }
        response
    }

    async fn start_server(behavior: Behavior) -> RunningServer {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let state = Arc::new(TestState::new(behavior));
        let connection_counter = Arc::clone(&state);
        let incoming = futures::StreamExt::inspect(TcpListenerStream::new(listener), move |connection| {
            if connection.is_ok() {
                connection_counter.connections.fetch_add(1, Ordering::SeqCst);
            }
        });
        let (shutdown, shutdown_rx) = oneshot::channel();
        let task = tokio::spawn(
            Server::builder()
                .add_service(proto::classify_server::ClassifyServer::new(TestService {
                    state: Arc::clone(&state),
                }))
                .serve_with_incoming_shutdown(incoming, async {
                    let _shutdown_result = shutdown_rx.await;
                }),
        );
        RunningServer {
            address,
            state,
            shutdown: Some(shutdown),
            task,
        }
    }

    fn client(address: SocketAddr, request_timeout: Duration, concurrency: usize) -> GrpcSemanticClassifier {
        let endpoint = tonic::transport::Endpoint::from_shared(format!("http://{address}"))
            .unwrap()
            .connect_timeout(request_timeout);
        GrpcSemanticClassifier {
            client: OnceCell::new(),
            endpoint,
            slots: Arc::new(Semaphore::new(concurrency)),
            timeout: request_timeout,
            max_request_bytes: 4096,
            max_response_bytes: 4096,
            max_input_tokens: 256,
            tokenizer: Arc::new(tokenizers::Tokenizer::new(tokenizers::models::bpe::BPE::default())),
            tokenization_gate: None,
            status_mapping_gate: None,
            tokenizer_started: Arc::new(AtomicUsize::new(0)),
            expected_classifier_id: CLASSIFIER_ID.to_owned(),
            expected_model_revision: MODEL_REVISION.to_owned(),
            expected_tokenizer_revision: TOKENIZER_REVISION.to_owned(),
            expected_taxonomy_revision: TAXONOMY_REVISION.to_owned(),
        }
    }

    async fn wait_for_started(state: &TestState, expected: usize) {
        timeout(Duration::from_secs(2), async {
            while state.started.load(Ordering::SeqCst) < expected {
                state.started_notify.notified().await;
            }
        })
        .await
        .unwrap();
    }

    async fn wait_for_cancellation(state: &TestState) {
        timeout(Duration::from_secs(2), async {
            while state.cancelled.load(Ordering::SeqCst) == 0 {
                state.cancelled_notify.notified().await;
            }
        })
        .await
        .unwrap();
    }

    fn status_mapping_gate() -> Arc<StatusMappingGate> {
        Arc::new(StatusMappingGate {
            entered: Notify::new(),
            release: Notify::new(),
        })
    }

    #[tokio::test]
    async fn persistent_h2_channel_carries_full_request_and_deadline_metadata() {
        let server = start_server(Behavior::Delay(Duration::from_millis(5))).await;
        let client = client(server.address, Duration::from_millis(250), 4);
        for request_id in ["first", "second"] {
            let evidence = client.classify(request_id, "history text").await.unwrap();
            assert_eq!(evidence.request_id, request_id);
        }
        let observed = server.state.requests.lock().await.clone();
        assert_eq!(observed.len(), 2);
        assert_eq!(observed[0].request.session_id, "");
        assert_eq!(observed[0].request.context, "history text");
        assert_eq!(observed[0].request.signals, ["complexity"]);
        assert_eq!(
            observed[0].request.context_completeness,
            proto::ContextCompleteness::Full as i32
        );
        for request in &observed {
            let timeout = request.grpc_timeout.as_deref().unwrap();
            assert!(timeout.ends_with(['H', 'M', 'S', 'm', 'u', 'n']));
        }
        assert_eq!(server.state.connections.load(Ordering::SeqCst), 1);
        server.stop().await;
    }

    #[tokio::test]
    async fn concurrent_responses_remain_correlated_to_their_requests() {
        let server = start_server(Behavior::Delay(Duration::from_millis(10))).await;
        let client = client(server.address, Duration::from_secs(1), 2);
        let (first, second) = tokio::join!(
            client.classify("request-a", "context-a"),
            client.classify("request-b", "context-b")
        );
        assert_eq!(first.unwrap().request_id, "request-a");
        assert_eq!(second.unwrap().request_id, "request-b");
        let observed = server.state.requests.lock().await.clone();
        assert_eq!(observed.len(), 2);
        assert!(observed.iter().any(|item| item.request.context == "context-a"));
        assert!(observed.iter().any(|item| item.request.context == "context-b"));
        server.stop().await;
    }

    #[tokio::test]
    async fn grpc_statuses_and_invalid_evidence_map_to_distinct_failures() {
        let server = start_server(Behavior::Valid).await;
        let client = client(server.address, Duration::from_secs(1), 2);
        for (code, expected) in [
            (Code::DeadlineExceeded, ClassifierFailure::Unavailable),
            (Code::ResourceExhausted, ClassifierFailure::Overloaded),
            (Code::Unavailable, ClassifierFailure::Unavailable),
            (Code::Cancelled, ClassifierFailure::Unavailable),
            (Code::InvalidArgument, ClassifierFailure::InvalidResponse),
        ] {
            *server.state.behavior.write().await = Behavior::GrpcStatus(code);
            assert_eq!(client.classify("status", "context").await.unwrap_err(), expected);
        }
        for behavior in [
            Behavior::WrongModelRevision,
            Behavior::WrongRequestId,
            Behavior::DuplicateRank,
        ] {
            *server.state.behavior.write().await = behavior;
            assert_eq!(
                client.classify("invalid", "context").await.unwrap_err(),
                ClassifierFailure::InvalidResponse
            );
        }
        *server.state.behavior.write().await = Behavior::CancelledWithTimeoutText;
        assert_eq!(
            client.classify("remote-cancel", "context").await.unwrap_err(),
            ClassifierFailure::Unavailable,
            "a remote CANCELLED status with timeout-like text does not prove the local deadline elapsed"
        );
        *server.state.behavior.write().await = Behavior::AppUnavailable;
        assert_eq!(
            client.classify("application", "context").await.unwrap_err(),
            ClassifierFailure::Unavailable
        );
        server.stop().await;
    }

    #[tokio::test]
    async fn received_remote_timeout_status_stays_remote_after_the_local_deadline() {
        for code in [Code::Cancelled, Code::DeadlineExceeded] {
            let server = start_server(Behavior::GrpcStatus(code)).await;
            let gate = status_mapping_gate();
            let mut classifier = client(server.address, Duration::from_millis(500), 1);
            classifier.status_mapping_gate = Some(Arc::clone(&gate));
            let classifier = Arc::new(classifier);
            let pending_classifier = Arc::clone(&classifier);
            let request = tokio::spawn(async move { pending_classifier.classify("race", "context").await });

            timeout(Duration::from_secs(2), gate.entered.notified()).await.unwrap();
            sleep(Duration::from_millis(550)).await;
            gate.release.notify_one();

            assert_eq!(
                request.await.unwrap().unwrap_err(),
                ClassifierFailure::Unavailable,
                "once the remote status wins the RPC race, elapsed wall time cannot turn it into a local timeout"
            );
            assert_eq!(server.state.requests.lock().await.len(), 1);
            server.stop().await;
        }
    }

    #[test]
    fn remote_deadline_statuses_never_become_local_timeout() {
        for status in [
            Status::cancelled("Timeout expired"),
            Status::deadline_exceeded("Timeout expired"),
        ] {
            assert_eq!(
                map_status(&status),
                ClassifierFailure::Unavailable,
                "received remote statuses cannot prove that the gateway timer fired"
            );
        }
    }

    #[test]
    fn remote_overload_remains_overload_after_the_local_deadline() {
        assert_eq!(
            map_status(&Status::resource_exhausted("classifier busy")),
            ClassifierFailure::Overloaded,
            "an overload response must not activate timeout fallback"
        );
    }

    #[tokio::test]
    async fn admission_limit_and_client_cancellation_release_the_classifier_slot() {
        let server = start_server(Behavior::Hold).await;
        let client = Arc::new(client(server.address, Duration::from_secs(5), 1));
        let pending_client = Arc::clone(&client);
        let first = tokio::spawn(async move { pending_client.classify("held", "context").await });
        wait_for_started(&server.state, 1).await;
        assert_eq!(
            client.classify("overloaded", "context").await.unwrap_err(),
            ClassifierFailure::Overloaded
        );
        first.abort();
        assert!(first.await.unwrap_err().is_cancelled());
        wait_for_cancellation(&server.state).await;
        assert_eq!(server.state.started.load(Ordering::SeqCst), 1);
        server.stop().await;
    }

    #[tokio::test]
    async fn canceled_tokenizer_keeps_its_slot_until_the_blocking_worker_stops() {
        let server = start_server(Behavior::Valid).await;
        let gate = Arc::new(TokenizationGate {
            started: std::sync::Barrier::new(2),
            release: std::sync::Barrier::new(2),
        });
        let mut gated_client = client(server.address, Duration::from_secs(2), 1);
        gated_client.tokenization_gate = Some(Arc::clone(&gate));
        let classifier = Arc::new(gated_client);

        let pending_client = Arc::clone(&classifier);
        let first = tokio::spawn(async move { pending_client.classify("canceled", "history").await });
        let started_gate = Arc::clone(&gate);
        tokio::task::spawn_blocking(move || started_gate.started.wait())
            .await
            .unwrap();
        first.abort();
        assert!(first.await.unwrap_err().is_cancelled());

        assert_eq!(
            classifier.classify("overloaded", "history").await.unwrap_err(),
            ClassifierFailure::Overloaded,
            "dropping the request future must not free a slot while its tokenizer worker is still running"
        );
        let release_gate = Arc::clone(&gate);
        tokio::task::spawn_blocking(move || release_gate.release.wait())
            .await
            .unwrap();
        timeout(Duration::from_secs(2), async {
            while classifier.slots.available_permits() == 0 {
                sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(classifier.slots.available_permits(), 1);
        assert_eq!(classifier.tokenizer_started.load(Ordering::SeqCst), 0);

        let expiry_gate = Arc::new(TokenizationGate {
            started: std::sync::Barrier::new(2),
            release: std::sync::Barrier::new(2),
        });
        let mut expiry_client = client(server.address, Duration::from_millis(50), 1);
        expiry_client.tokenization_gate = Some(Arc::clone(&expiry_gate));
        let expiry_client = Arc::new(expiry_client);
        let pending_client = Arc::clone(&expiry_client);
        let pending = tokio::spawn(async move { pending_client.classify("expired", "history").await });
        let started_gate = Arc::clone(&expiry_gate);
        tokio::task::spawn_blocking(move || started_gate.started.wait())
            .await
            .unwrap();
        assert_eq!(
            pending.await.unwrap().unwrap_err(),
            ClassifierFailure::Preflight(PreflightFailure::DeadlineExceeded)
        );
        assert_eq!(
            expiry_client.classify("still-held", "history").await.unwrap_err(),
            ClassifierFailure::Overloaded,
            "an expired caller cannot release a permit before its blocking worker stops"
        );
        let release_gate = Arc::clone(&expiry_gate);
        tokio::task::spawn_blocking(move || release_gate.release.wait())
            .await
            .unwrap();
        timeout(Duration::from_secs(2), async {
            while expiry_client.slots.available_permits() == 0 {
                sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(expiry_client.tokenizer_started.load(Ordering::SeqCst), 0);
        assert!(server.state.requests.lock().await.is_empty());
        server.stop().await;
    }

    #[tokio::test]
    async fn request_deadline_cancels_the_rpc_and_transport_loss_is_unavailable() {
        let server = start_server(Behavior::Valid).await;
        let mut deadline_client = client(server.address, Duration::from_secs(1), 1);
        deadline_client.classify("warmup", "context").await.unwrap();
        *server.state.behavior.write().await = Behavior::Delay(Duration::from_millis(500));
        deadline_client.timeout = Duration::from_millis(40);
        assert_eq!(
            deadline_client.classify("deadline", "context").await.unwrap_err(),
            ClassifierFailure::Timeout
        );
        wait_for_cancellation(&server.state).await;
        server.stop().await;

        let server = start_server(Behavior::Valid).await;
        let client = client(server.address, Duration::from_millis(250), 1);
        server.stop().await;
        assert_eq!(
            client.classify("transport", "context").await.unwrap_err(),
            ClassifierFailure::Unavailable
        );
    }
}
