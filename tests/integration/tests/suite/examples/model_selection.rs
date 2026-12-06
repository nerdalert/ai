// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Real HTTP routing through the example, with a controlled semantic integration.

#[cfg(feature = "semantic-classifier")]
use std::sync::mpsc::Receiver;
use std::{
    collections::HashMap,
    io::{Read, Write},
    net::{Shutdown, TcpStream},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Sender},
    },
    time::Duration,
};

use async_trait::async_trait;
use bytes::Bytes;
use praxis_ai_filters::{
    ClassifierFailure, EvidenceOutcome, ModelSelectionFilter, PreflightFailure, RankedLabel, SemanticEvidence,
    SemanticModelSelector,
};
use praxis_filter::{FilterFactory, FilterRegistry};
use praxis_test_utils::{
    HttpBackendEvent, HttpServerAction, StatefulCapturingBackend, StatefulCapturingGuard, free_port, http_send,
    parse_body, parse_status, start_proxy_with_registry, start_scripted_http_backend,
};
use serde_json::Value;

#[cfg(feature = "semantic-classifier")]
#[expect(
    unused_qualifications,
    reason = "generated gRPC protocol code uses fully qualified paths"
)]
#[expect(
    unreachable_pub,
    reason = "generated gRPC protocol code uses public members inside a test-only module"
)]
pub(crate) mod classifier_proto {
    tonic::include_proto!("classify");
}

/// The automatic history profile preserves ordered, supported role turns.
const AUTO_BODY_FIELDS: &str = r#"
"messages": [
  {"role":"system","content":"system instructions"},
  {"role":"developer","content":"developer policy"},
  {"role":"user","content":"Hello"},
  {"role":"assistant","content":"Hi"},
  {"role":"user","content":"Now prove a theorem"}
],
"max_tokens": 32,
"stream": false
"#;

const AUTHZ_TEST_AUTH: &str = "\
filter: basic_auth\nstrip_authorization: true\ncredentials:\n  - username: test-user\n    password: secret\n  - username: private-user\n    password: secret\n  - username: empty-user\n    password: secret\n";

const AUTHZ_TEST_POLICY: &str = "\
classifier:\n  endpoint: http://127.0.0.1:50051\n  timeout_ms: 1000\n  max_concurrent_requests: 4\n  max_request_bytes: 4096\n  max_response_bytes: 4096\n  tokenizer_path: /unused/tokenizer.json\n  tokenizer_sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n  max_input_tokens: 256\n  classifier_id: fixture-classifier\n  model_revision: fixture-model\n  tokenizer_revision: fixture-tokenizer\n  taxonomy_revision: complexity-v1\ndisclosure_subjects: [test-user, empty-user]\nmodel_entitlements:\n  test-user: [small, reasoning-large]\n  private-user: [small]\n  empty-user: []\nlabel_to_model:\n  SIMPLE: small\n  MEDIUM: small\n  COMPLEX: reasoning-large\n  REASONING: reasoning-large\nmax_output_tokens: 128\n";

const AUTO_ROUTE_CANDIDATES: &str = "\
filter: intelligent_route\nlocal_site: test-site\nmodel_header: X-Gateway-Model-Name\ncandidates:\n  - kind: inference_model\n    name: small\n    site: test-site\n    cluster: qwen-small\n    fresh: true\n  - kind: inference_model\n    name: reasoning-large\n    site: test-site\n    cluster: qwen-large\n    fresh: true\n";

fn auto_route_config(
    backends: &Backends,
    selection_filter: &str,
    auth_config: &str,
    semantic_policy: &str,
) -> praxis_core::config::Config {
    let mut yaml = serde_yaml::to_value(super::load_example_config(
        "model-selection-auto-route.yaml",
        free_port(),
        HashMap::from([
            ("127.0.0.1:3000", backends.small.port()),
            ("127.0.0.1:3001", backends.large.port()),
        ]),
    ))
    .unwrap();
    let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    filters[0] = serde_yaml::from_str(auth_config).unwrap();
    let selection = filters
        .iter_mut()
        .find(|filter| filter["filter"].as_str() == Some("model_selection"))
        .unwrap();
    selection["mode"] = "auto_route".into();
    selection["semantic"] = serde_yaml::from_str(semantic_policy).unwrap();
    selection["filter"] = selection_filter.into();
    filters[2] = serde_yaml::from_str(AUTO_ROUTE_CANDIDATES).unwrap();
    praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap()
}

fn respect_client_config(
    backends: &Backends,
    selection_filter: &str,
    auth_config: &str,
) -> praxis_core::config::Config {
    let mut yaml = serde_yaml::to_value(super::load_example_config(
        "model-selection-respect-client.yaml",
        free_port(),
        HashMap::from([
            ("127.0.0.1:3000", backends.small.port()),
            ("127.0.0.1:3001", backends.large.port()),
        ]),
    ))
    .unwrap();
    let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    filters.insert(0, serde_yaml::from_str(auth_config).unwrap());
    let selection = filters
        .iter_mut()
        .find(|filter| filter["filter"].as_str() == Some("model_selection"))
        .unwrap();
    selection["filter"] = selection_filter.into();
    praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap()
}

fn registry_with_selector(selection_filter: &str, selector: Arc<dyn SemanticModelSelector>) -> FilterRegistry {
    let mut registry = praxis_ai_filters::build_ai_registry();
    registry
        .register(
            selection_filter,
            FilterFactory::Http(Arc::new(move |config| {
                ModelSelectionFilter::from_config_with_selector(config, selector.clone())
            })),
        )
        .unwrap();
    registry
}

/// Returns fixed classifier evidence so the HTTP test exercises gateway policy and commitment.
struct Selector(Arc<AtomicUsize>);

#[async_trait]
impl SemanticModelSelector for Selector {
    async fn classify(&self, request_id: &str, context: &str) -> Result<SemanticEvidence, ClassifierFailure> {
        assert!(context.starts_with("chat-text-v1\nrole=system\n"));
        assert!(context.contains("role=developer"));
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(SemanticEvidence {
            request_id: request_id.to_owned(),
            classifier_id: "fixture-classifier".to_owned(),
            model_revision: "fixture-model".to_owned(),
            tokenizer_revision: "fixture-tokenizer".to_owned(),
            taxonomy_revision: "complexity-v1".to_owned(),
            outcome: EvidenceOutcome::Ranked(vec![
                RankedLabel {
                    label: "REASONING".to_owned(),
                    score: 0.9,
                },
                RankedLabel {
                    label: "COMPLEX".to_owned(),
                    score: 0.8,
                },
                RankedLabel {
                    label: "MEDIUM".to_owned(),
                    score: 0.7,
                },
                RankedLabel {
                    label: "SIMPLE".to_owned(),
                    score: 0.6,
                },
            ]),
        })
    }
}

/// Models local history validation expiring before the gRPC request is sent.
struct PreflightTimeoutSelector {
    preflight_failures: AtomicUsize,
}

#[async_trait]
impl SemanticModelSelector for PreflightTimeoutSelector {
    async fn classify(&self, _request_id: &str, _context: &str) -> Result<SemanticEvidence, ClassifierFailure> {
        self.preflight_failures.fetch_add(1, Ordering::SeqCst);
        Err(ClassifierFailure::Preflight(PreflightFailure::DeadlineExceeded))
    }
}

/// A delayed selector lets the live proxy test observe cancellation at the
/// disclosure boundary before any selected backend request can be sent.
struct DelayedSelector {
    started: Sender<()>,
    cancelled: Sender<()>,
    delay: Duration,
}

/// Holds the sole classifier slot until the test releases it.
struct GatedSelector {
    started: Sender<()>,
    calls: AtomicUsize,
    slots: Arc<tokio::sync::Semaphore>,
    release: Arc<tokio::sync::Semaphore>,
}

struct CancellationProbe {
    sender: Sender<()>,
    completed: bool,
}

#[cfg(feature = "semantic-classifier")]
#[derive(Clone)]
enum GrpcFixtureBehavior {
    Valid,
    Delay(Duration),
    Hold,
}

#[cfg(feature = "semantic-classifier")]
struct GrpcFixtureState {
    behavior: std::sync::RwLock<GrpcFixtureBehavior>,
    requests: std::sync::Mutex<Vec<classifier_proto::ClassifyRequest>>,
    started: Sender<()>,
    cancelled: Sender<()>,
}

#[cfg(feature = "semantic-classifier")]
struct GrpcFixtureService {
    state: Arc<GrpcFixtureState>,
}

#[cfg(feature = "semantic-classifier")]
struct GrpcCancellationProbe {
    sender: Sender<()>,
    completed: bool,
}

#[cfg(feature = "semantic-classifier")]
impl Drop for GrpcCancellationProbe {
    fn drop(&mut self) {
        if !self.completed {
            let _ = self.sender.send(());
        }
    }
}

#[cfg(feature = "semantic-classifier")]
#[async_trait::async_trait]
impl classifier_proto::classify_server::Classify for GrpcFixtureService {
    async fn classify(
        &self,
        request: tonic::Request<classifier_proto::ClassifyRequest>,
    ) -> Result<tonic::Response<classifier_proto::ClassifyResponse>, tonic::Status> {
        let request = request.into_inner();
        self.state.requests.lock().unwrap().push(request.clone());
        let _ = self.state.started.send(());
        let mut probe = GrpcCancellationProbe {
            sender: self.state.cancelled.clone(),
            completed: false,
        };
        let behavior = self.state.behavior.read().unwrap().clone();
        match behavior {
            GrpcFixtureBehavior::Valid => {},
            GrpcFixtureBehavior::Delay(duration) => tokio::time::sleep(duration).await,
            GrpcFixtureBehavior::Hold => std::future::pending::<()>().await,
        }
        probe.completed = true;
        Ok(tonic::Response::new(classifier_proto::ClassifyResponse {
            request_id: request.request_id,
            classifier_id: "fixture-classifier".to_owned(),
            model_revision: "fixture-model".to_owned(),
            tokenizer_revision: "fixture-tokenizer".to_owned(),
            taxonomy_revision: "complexity-v1".to_owned(),
            status: classifier_proto::ClassificationStatus::Ok as i32,
            ranked: vec![
                classifier_proto::RankedSignal {
                    label: "REASONING".to_owned(),
                    score: 0.9,
                },
                classifier_proto::RankedSignal {
                    label: "COMPLEX".to_owned(),
                    score: 0.8,
                },
                classifier_proto::RankedSignal {
                    label: "MEDIUM".to_owned(),
                    score: 0.7,
                },
                classifier_proto::RankedSignal {
                    label: "SIMPLE".to_owned(),
                    score: 0.6,
                },
            ],
        }))
    }
}

#[cfg(feature = "semantic-classifier")]
struct GrpcFixture {
    address: std::net::SocketAddr,
    state: Arc<GrpcFixtureState>,
    started: Receiver<()>,
    cancelled: Receiver<()>,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg(feature = "semantic-classifier")]
impl GrpcFixture {
    fn start(behavior: GrpcFixtureBehavior) -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let (started_tx, started) = mpsc::channel();
        let (cancelled_tx, cancelled) = mpsc::channel();
        let state = Arc::new(GrpcFixtureState {
            behavior: std::sync::RwLock::new(behavior),
            requests: std::sync::Mutex::new(Vec::new()),
            started: started_tx,
            cancelled: cancelled_tx,
        });
        let service_state = Arc::clone(&state);
        let (shutdown, shutdown_rx) = tokio::sync::oneshot::channel();
        let thread = std::thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async move {
                let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                tonic::transport::Server::builder()
                    .add_service(classifier_proto::classify_server::ClassifyServer::new(
                        GrpcFixtureService { state: service_state },
                    ))
                    .serve_with_incoming_shutdown(tokio_stream::wrappers::TcpListenerStream::new(listener), async {
                        let _ = shutdown_rx.await;
                    })
                    .await
                    .unwrap();
            });
        });
        Self {
            address,
            state,
            started,
            cancelled,
            shutdown: Some(shutdown),
            thread: Some(thread),
        }
    }

    fn set_behavior(&self, behavior: GrpcFixtureBehavior) {
        *self.state.behavior.write().unwrap() = behavior;
    }

    fn stop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(thread) = self.thread.take() {
            drop(thread.join());
        }
    }

    fn wait_for_call(&self) {
        self.started.recv_timeout(Duration::from_secs(2)).unwrap();
    }

    fn requests(&self) -> Vec<classifier_proto::ClassifyRequest> {
        self.state.requests.lock().unwrap().clone()
    }

    fn policy(&self, max_concurrent_requests: usize) -> String {
        let tokenizer_path = std::env::var("SEMANTIC_CLASSIFIER_TOKENIZER_PATH")
            .expect("set SEMANTIC_CLASSIFIER_TOKENIZER_PATH to the pinned tokenizer");
        let mut policy: serde_yaml::Value = serde_yaml::from_str(AUTHZ_TEST_POLICY).unwrap();
        policy["classifier"]["endpoint"] = format!("http://{}", self.address).into();
        policy["classifier"]["max_concurrent_requests"] = (max_concurrent_requests as u64).into();
        policy["classifier"]["tokenizer_path"] = tokenizer_path.into();
        policy["classifier"]["tokenizer_sha256"] =
            "851ca67100d372ca3ae031a6abd168f53489eebfd7d89523f35c5c9b4d372c3c".into();
        serde_yaml::to_string(&policy).unwrap()
    }
}

#[cfg(feature = "semantic-classifier")]
impl Drop for GrpcFixture {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Drop for CancellationProbe {
    fn drop(&mut self) {
        if !self.completed {
            let _ = self.sender.send(());
        }
    }
}

#[async_trait]
impl SemanticModelSelector for DelayedSelector {
    async fn classify(&self, request_id: &str, _: &str) -> Result<SemanticEvidence, ClassifierFailure> {
        let _ = self.started.send(());
        let mut probe = CancellationProbe {
            sender: self.cancelled.clone(),
            completed: false,
        };
        tokio::time::sleep(self.delay).await;
        probe.completed = true;
        Ok(SemanticEvidence {
            request_id: request_id.to_owned(),
            classifier_id: "fixture-classifier".to_owned(),
            model_revision: "fixture-model".to_owned(),
            tokenizer_revision: "fixture-tokenizer".to_owned(),
            taxonomy_revision: "complexity-v1".to_owned(),
            outcome: EvidenceOutcome::Ranked(vec![
                RankedLabel {
                    label: "REASONING".to_owned(),
                    score: 0.9,
                },
                RankedLabel {
                    label: "COMPLEX".to_owned(),
                    score: 0.8,
                },
                RankedLabel {
                    label: "MEDIUM".to_owned(),
                    score: 0.7,
                },
                RankedLabel {
                    label: "SIMPLE".to_owned(),
                    score: 0.6,
                },
            ]),
        })
    }
}

#[async_trait]
impl SemanticModelSelector for GatedSelector {
    async fn classify(&self, request_id: &str, _: &str) -> Result<SemanticEvidence, ClassifierFailure> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let _permit = self
            .slots
            .clone()
            .try_acquire_owned()
            .map_err(|_| ClassifierFailure::Overloaded)?;
        let _ = self.started.send(());
        self.release
            .acquire()
            .await
            .map_err(|_| ClassifierFailure::Unavailable)?
            .forget();
        Ok(SemanticEvidence {
            request_id: request_id.to_owned(),
            classifier_id: "fixture-classifier".to_owned(),
            model_revision: "fixture-model".to_owned(),
            tokenizer_revision: "fixture-tokenizer".to_owned(),
            taxonomy_revision: "complexity-v1".to_owned(),
            outcome: EvidenceOutcome::Ranked(vec![
                RankedLabel {
                    label: "REASONING".to_owned(),
                    score: 0.9,
                },
                RankedLabel {
                    label: "COMPLEX".to_owned(),
                    score: 0.8,
                },
                RankedLabel {
                    label: "MEDIUM".to_owned(),
                    score: 0.7,
                },
                RankedLabel {
                    label: "SIMPLE".to_owned(),
                    score: 0.6,
                },
            ]),
        })
    }
}

#[test]
fn ordinary_listener_routes_explicit_small_and_rejects_unknown() {
    let backends = Backends::new();
    let config = backends.config();
    let proxy = praxis_test_utils::start_proxy(&config);
    let body = r#"{"model":"small","messages":[{"role":"user","content":"Prove a difficult theorem"}]}"#;
    let raw = http_send(proxy.addr(), &post(body));
    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert_eq!(parse_body(&raw), "small-response");
    Backends::assert_request(&backends.small, body, "small");
    let raw = http_send(proxy.addr(), &post(r#"{"model":"unknown","messages":[]}"#));
    assert_eq!(parse_status(&raw), 404, "no catalog route must fail closed: {raw}");
    assert_eq!(backends.small.requests().len(), 1);
    assert!(backends.large.requests().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn explicit_model_bypass_preserves_raw_body_and_progressive_sse() {
    const FIRST_EVENT: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"first\"}}]}\n\n";
    const TERMINAL_EVENT: &str = "data: [DONE]\n\n";
    const BODY: &str = "{ \n  \"model\" : \"small\", \"messages\" : [{\"role\":\"user\",\"content\":\"stream this\"}], \"stream\": true }";

    let mut backend = start_scripted_http_backend(
        "POST",
        "/v1/chat/completions",
        vec![HttpServerAction::StreamSse {
            events: vec![FIRST_EVENT.to_owned(), TERMINAL_EVENT.to_owned()],
            inter_event_delay: Duration::from_secs(2),
        }],
    )
    .await;
    let config = super::load_example_config(
        "model-selection.yaml",
        free_port(),
        HashMap::from([("127.0.0.1:3000", backend.port()), ("127.0.0.1:3001", backend.port())]),
    );
    let proxy = praxis_test_utils::start_proxy(&config);
    let mut client = TcpStream::connect(proxy.addr()).unwrap();
    client.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    client.write_all(post(BODY).as_bytes()).unwrap();

    let mut response = Vec::new();
    let mut chunk = [0_u8; 1024];
    while !String::from_utf8_lossy(&response).contains(FIRST_EVENT) {
        let count = client.read(&mut chunk).unwrap();
        assert_ne!(count, 0, "the proxy closed before delivering the first SSE event");
        response.extend_from_slice(&chunk[..count]);
    }
    assert!(!String::from_utf8_lossy(&response).contains(TERMINAL_EVENT));
    client.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
    let mut followup = [0_u8; 1024];
    let read_result = client.read(&mut followup);
    assert!(
        read_result.is_err(),
        "the terminal event must remain pending after the first event: {read_result:?}"
    );
    client.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    client.read_to_end(&mut response).unwrap();

    let response = String::from_utf8(response).unwrap();
    assert_eq!(parse_status(&response), 200, "{response}");
    assert!(
        response
            .to_ascii_lowercase()
            .contains("content-type: text/event-stream")
    );
    assert!(parse_body(&response).contains(TERMINAL_EVENT));
    let Some(HttpBackendEvent::Request(captured)) = backend.next_event().await else {
        panic!("the explicit request should reach the selected backend")
    };
    assert_eq!(
        captured.body.as_ref(),
        BODY.as_bytes(),
        "explicit bypass must preserve raw JSON bytes"
    );
}

#[test]
pub(crate) fn model_selection_auto_routes_missing_and_explicit_model_in_same_conversation() {
    let backends = Backends::new();
    let config = auto_route_config(&backends, "wired_model_selection", AUTHZ_TEST_AUTH, AUTHZ_TEST_POLICY);
    let calls = Arc::new(AtomicUsize::new(0));
    let selector: Arc<dyn SemanticModelSelector> = Arc::new(Selector(calls.clone()));
    let mut registry = praxis_ai_filters::build_ai_registry();
    registry
        .register(
            "wired_model_selection",
            FilterFactory::Http(Arc::new(move |config| {
                ModelSelectionFilter::from_config_with_selector(config, selector.clone())
            })),
        )
        .unwrap();
    let proxy = start_proxy_with_registry(&config, &registry);
    for supplied in ["", r#""model":"small","#] {
        let body = format!("{{{supplied}{AUTO_BODY_FIELDS}}}");
        let raw = http_send(proxy.addr(), &authenticated_post(&body));
        assert_eq!(parse_status(&raw), 200, "{raw}");
        assert_eq!(parse_body(&raw), "large-response");
        assert!(
            raw.to_ascii_lowercase()
                .contains("x-gateway-model-name: reasoning-large"),
            "Studio needs the selected identity: {raw}"
        );
        let mut expected: Value = serde_json::from_str(&body).unwrap();
        expected["model"] = "reasoning-large".into();
        let requests = backends.large.requests();
        let request = requests.last().unwrap();
        praxis_test_utils::body_contract::assert_json_changes_only(
            body.as_bytes(),
            request.body.as_bytes(),
            &["/model"],
        );
        assert_eq!(serde_json::from_str::<Value>(&request.body).unwrap(), expected);
        assert_stamp_and_length(request, "reasoning-large");
    }
    for supplied in [
        r#""model":22,"#,
        r#""model":"auto","#,
        r#""model":"","#,
        r#""model":" small","#,
        r#""model":"small ","#,
        r#""model":"small","model":"reasoning-large","#,
    ] {
        let body = format!("{{{supplied}{AUTO_BODY_FIELDS}}}");
        let raw = http_send(proxy.addr(), &authenticated_post(&body));
        assert_eq!(
            parse_status(&raw),
            400,
            "invalid pilot model intent must be rejected: {raw}"
        );
    }
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(backends.small.requests().is_empty());
    assert_eq!(backends.large.requests().len(), 2, "invalid intent must not dispatch");
}

#[test]
fn explicit_respect_client_example_keeps_the_supplied_model_without_classification() {
    let backends = Backends::new();
    let config = respect_client_config(&backends, "respect_client_model_selection", AUTHZ_TEST_AUTH);
    let calls = Arc::new(AtomicUsize::new(0));
    let selector: Arc<dyn SemanticModelSelector> = Arc::new(Selector(calls.clone()));
    let registry = registry_with_selector("respect_client_model_selection", selector);
    let proxy = start_proxy_with_registry(&config, &registry);

    let body = r#"{ "model" : "small", "messages" : [{"role":"user","content":"keep this route"}] }"#;
    let raw = http_send(proxy.addr(), &authenticated_post(body));
    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert_eq!(parse_body(&raw), "small-response");
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    Backends::assert_request(&backends.small, body, "small");
    assert!(backends.large.requests().is_empty());

    for model in [" small", "small ", "\tsmall", "small\t"] {
        let body = serde_json::json!({"model": model, "messages": []}).to_string();
        let raw = http_send(proxy.addr(), &authenticated_post(&body));
        assert_eq!(parse_status(&raw), 400, "whitespace-padded model was accepted: {raw}");
    }
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        backends.small.requests().len(),
        1,
        "invalid model must not reach a backend"
    );
    assert!(backends.large.requests().is_empty());
}

#[test]
fn auto_route_auth_disclosure_and_empty_eligibility_stop_before_classifier_or_backend() {
    let backends = Backends::new();
    let config = auto_route_config(&backends, "authz_model_selection", AUTHZ_TEST_AUTH, AUTHZ_TEST_POLICY);
    let calls = Arc::new(AtomicUsize::new(0));
    let selector: Arc<dyn SemanticModelSelector> = Arc::new(Selector(calls.clone()));
    let registry = registry_with_selector("authz_model_selection", selector);
    let proxy = start_proxy_with_registry(&config, &registry);
    let body = format!("{{{AUTO_BODY_FIELDS}}}");

    let missing_auth = http_send(proxy.addr(), &post(&body));
    assert_eq!(parse_status(&missing_auth), 401, "{missing_auth}");

    for (username, expected_code) in [
        ("private-user", "classifier_disclosure_denied"),
        ("empty-user", "model_not_eligible"),
    ] {
        let raw = http_send(proxy.addr(), &authenticated_post_as(&body, username));
        assert_eq!(parse_status(&raw), 403, "{username}: {raw}");
        let envelope: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
        assert_eq!(envelope["error"]["code"], expected_code, "{username}: {raw}");
    }

    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(backends.small.requests().is_empty());
    assert!(backends.large.requests().is_empty());
}

#[test]
fn model_selection_history_validation_deadline_does_not_use_timeout_fallback() {
    let backends = Backends::new();
    let policy = format!("{AUTHZ_TEST_POLICY}fallback_model: small\nfallback_on_timeout: true\n");
    let config = auto_route_config(&backends, "preflight_timeout_model_selection", AUTHZ_TEST_AUTH, &policy);
    let selector = Arc::new(PreflightTimeoutSelector {
        preflight_failures: AtomicUsize::new(0),
    });
    let registry = registry_with_selector("preflight_timeout_model_selection", selector.clone());
    let proxy = start_proxy_with_registry(&config, &registry);
    let body = format!("{{{AUTO_BODY_FIELDS}}}");

    let response = http_send(proxy.addr(), &authenticated_post(&body));
    assert_eq!(parse_status(&response), 504, "{response}");
    let envelope: Value = serde_json::from_str(&parse_body(&response)).unwrap();
    assert_eq!(envelope["error"]["code"], "history_validation_timeout");
    assert_eq!(selector.preflight_failures.load(Ordering::SeqCst), 1);
    assert!(
        backends.small.requests().is_empty(),
        "timeout fallback must not dispatch"
    );
    assert!(backends.large.requests().is_empty());
    assert!(!response.to_ascii_lowercase().contains("x-gateway-model-name:"));
}

#[test]
fn split_history_upload_is_not_disclosed_until_the_complete_body_arrives() {
    let backends = Backends::new();
    let config = auto_route_config(&backends, "split_model_selection", AUTHZ_TEST_AUTH, AUTHZ_TEST_POLICY);
    let calls = Arc::new(AtomicUsize::new(0));
    let selector: Arc<dyn SemanticModelSelector> = Arc::new(Selector(calls.clone()));
    let registry = registry_with_selector("split_model_selection", selector);
    let proxy = start_proxy_with_registry(&config, &registry);
    let body = format!("{{{AUTO_BODY_FIELDS}}}");
    let request = authenticated_post(&body);
    let (head, _) = request.split_once("\r\n\r\n").unwrap();
    let split = body.len() / 2;
    let mut client = TcpStream::connect(proxy.addr()).unwrap();
    client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    client
        .write_all(format!("{head}\r\n\r\n{}", &body[..split]).as_bytes())
        .unwrap();

    std::thread::sleep(Duration::from_millis(150));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "partial history must not reach classification"
    );
    assert!(backends.small.requests().is_empty());
    assert!(backends.large.requests().is_empty());

    client.write_all(body[split..].as_bytes()).unwrap();
    let mut response = String::new();
    client.read_to_string(&mut response).unwrap();
    assert_eq!(parse_status(&response), 200, "{response}");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(backends.small.requests().is_empty());
    let requests = backends.large.requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&requests[0].body).unwrap()["model"],
        "reasoning-large"
    );
}

#[test]
fn explicit_listener_stays_available_while_the_auto_classifier_slot_is_full() {
    let backends = Backends::new();
    let (started_tx, started_rx) = mpsc::channel();
    let selector = Arc::new(GatedSelector {
        started: started_tx,
        calls: AtomicUsize::new(0),
        slots: Arc::new(tokio::sync::Semaphore::new(1)),
        release: Arc::new(tokio::sync::Semaphore::new(0)),
    });
    let selector_trait: Arc<dyn SemanticModelSelector> = selector.clone();

    let mut config = auto_route_config(
        &backends,
        "saturated_auto_model_selection",
        AUTHZ_TEST_AUTH,
        AUTHZ_TEST_POLICY,
    );
    // Use the ordinary listener example, which has no model_selection filter.
    // This keeps its existing model_to_header -> router path under test.
    let mut ordinary_config = backends.config();
    let mut ordinary_listener = ordinary_config.listeners.remove(0);
    let ordinary_addr = ordinary_listener.address.clone();
    ordinary_listener.name = "ordinary-inference".to_owned();
    ordinary_listener.filter_chains = vec!["ordinary-inference".to_owned()];
    let mut ordinary_chain = ordinary_config.filter_chains.remove(0);
    ordinary_chain.name = "ordinary-inference".to_owned();
    config.listeners.push(ordinary_listener);
    config.filter_chains.push(ordinary_chain);

    let auto_registry = registry_with_selector("saturated_auto_model_selection", selector_trait.clone());
    let proxy = start_proxy_with_registry(&config, &auto_registry);

    let auto_body = format!("{{{AUTO_BODY_FIELDS}}}");
    let auto_addr = proxy.addr().to_owned();
    let auto_request = authenticated_post(&auto_body);
    let auto_thread = std::thread::spawn(move || http_send(&auto_addr, &auto_request));
    started_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("the first auto request should hold the only classifier slot");

    let overloaded = http_send(proxy.addr(), &authenticated_post(&auto_body));
    assert_eq!(parse_status(&overloaded), 429, "{overloaded}");

    let explicit_body = r#"{"model":"small","messages":[{"role":"user","content":"explicit request"}]}"#;
    let ordinary_request = post(explicit_body);
    let (ordinary_head, _) = ordinary_request.split_once("\r\n\r\n").unwrap();
    let split = explicit_body.len() / 2;
    let mut ordinary_client = TcpStream::connect(ordinary_addr).unwrap();
    ordinary_client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    ordinary_client
        .write_all(format!("{ordinary_head}\r\n\r\n{}", &explicit_body[..split]).as_bytes())
        .unwrap();
    std::thread::sleep(Duration::from_millis(150));
    assert!(
        backends.small.requests().is_empty(),
        "the existing model_to_header path must wait for a complete slow upload before forwarding"
    );
    assert_eq!(
        selector.calls.load(Ordering::SeqCst),
        2,
        "the ordinary listener must make no classifier call while auto traffic saturates the pilot"
    );
    ordinary_client.write_all(explicit_body[split..].as_bytes()).unwrap();
    let mut ordinary_response = String::new();
    ordinary_client.read_to_string(&mut ordinary_response).unwrap();
    assert_eq!(parse_status(&ordinary_response), 200, "{ordinary_response}");
    assert_eq!(
        selector.calls.load(Ordering::SeqCst),
        2,
        "the complete ordinary request must make no classifier call"
    );
    let auto_still_waiting = !auto_thread.is_finished();
    selector.release.add_permits(1);
    let auto_response = auto_thread.join().unwrap();

    assert!(
        auto_still_waiting,
        "the auto request must still be held after ordinary traffic completed"
    );
    assert_eq!(parse_status(&auto_response), 200, "{auto_response}");
    assert_eq!(
        selector.calls.load(Ordering::SeqCst),
        2,
        "only auto requests call the selector"
    );
    assert!(
        started_rx.try_recv().is_err(),
        "rejected and explicit requests must not acquire a classifier slot"
    );

    Backends::assert_request(&backends.small, explicit_body, "small");
    assert_eq!(backends.large.requests().len(), 1);
    assert!(
        backends.large.requests()[0]
            .body
            .contains("\"model\":\"reasoning-large\"")
    );
}

#[cfg(feature = "semantic-classifier")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ordinary_listener_streams_sse_while_the_real_grpc_slot_is_full() {
    const FIRST_EVENT: &str = "data: {\"choices\":[{\"delta\":{\"content\":\"ordinary-first\"}}]}\n\n";
    const TERMINAL_EVENT: &str = "data: [DONE]\n\n";
    const BODY: &str = "{ \"model\" : \"small\", \"messages\" : [{\"role\":\"user\",\"content\":\"ordinary stream\"}], \"stream\": true }";

    let mut scripted_backend = start_scripted_http_backend(
        "POST",
        "/v1/chat/completions",
        vec![HttpServerAction::StreamSse {
            events: vec![FIRST_EVENT.to_owned(), TERMINAL_EVENT.to_owned()],
            inter_event_delay: Duration::from_millis(500),
        }],
    )
    .await;
    let classifier = GrpcFixture::start(GrpcFixtureBehavior::Hold);
    let backends = Backends::new();
    let mut config = auto_route_config(&backends, "model_selection", AUTHZ_TEST_AUTH, &classifier.policy(1));
    let ordinary_config = super::load_example_config(
        "model-selection.yaml",
        free_port(),
        HashMap::from([
            ("127.0.0.1:3000", scripted_backend.port()),
            ("127.0.0.1:3001", backends.large.port()),
        ]),
    );
    let ordinary_addr = append_ordinary_listener(&mut config, ordinary_config);
    let proxy = praxis_test_utils::start_proxy(&config);

    let auto_body = format!("{{{AUTO_BODY_FIELDS}}}");
    let mut auto_client = TcpStream::connect(proxy.addr()).unwrap();
    auto_client
        .write_all(authenticated_post(&auto_body).as_bytes())
        .unwrap();
    classifier.wait_for_call();

    let overloaded = http_send(proxy.addr(), &authenticated_post(&auto_body));
    assert_eq!(parse_status(&overloaded), 429, "{overloaded}");
    assert_eq!(
        classifier.requests().len(),
        1,
        "overload must not reach the classifier service"
    );

    let mut ordinary_client = TcpStream::connect(ordinary_addr).unwrap();
    ordinary_client.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    ordinary_client.write_all(post(BODY).as_bytes()).unwrap();
    let mut response = Vec::new();
    let mut chunk = [0_u8; 1024];
    while !String::from_utf8_lossy(&response).contains(FIRST_EVENT) {
        let count = ordinary_client.read(&mut chunk).unwrap();
        assert_ne!(count, 0, "ordinary listener closed before its first SSE event");
        response.extend_from_slice(&chunk[..count]);
    }
    assert!(!String::from_utf8_lossy(&response).contains(TERMINAL_EVENT));
    assert_eq!(
        classifier.requests().len(),
        1,
        "ordinary traffic must make no classifier call"
    );
    assert!(backends.small.requests().is_empty());
    assert!(backends.large.requests().is_empty());

    ordinary_client
        .set_read_timeout(Some(Duration::from_millis(100)))
        .unwrap();
    let mut followup = [0_u8; 1024];
    let pending = ordinary_client.read(&mut followup);
    assert!(
        pending.is_err(),
        "the terminal event must remain progressive: {pending:?}"
    );
    ordinary_client.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    ordinary_client.read_to_end(&mut response).unwrap();
    let response = String::from_utf8(response).unwrap();
    assert_eq!(parse_status(&response), 200, "{response}");
    assert!(parse_body(&response).contains(TERMINAL_EVENT));

    auto_client.shutdown(Shutdown::Both).unwrap();
    drop(auto_client);
    classifier
        .cancelled
        .recv_timeout(Duration::from_secs(2))
        .expect("the classifier service must observe cancellation of the held request");
    assert!(backends.small.requests().is_empty());
    assert!(backends.large.requests().is_empty());
    let Some(HttpBackendEvent::Request(captured)) = scripted_backend.next_event().await else {
        panic!("ordinary SSE request should reach its backend")
    };
    assert_eq!(
        captured.body.as_ref(),
        BODY.as_bytes(),
        "ordinary body bytes must stay unchanged"
    );
}

#[cfg(feature = "semantic-classifier")]
#[test]
fn ordinary_listener_keeps_routing_when_the_classifier_is_unavailable() {
    let mut classifier = GrpcFixture::start(GrpcFixtureBehavior::Valid);
    let backends = Backends::new();
    let policy = classifier.policy(1);
    let mut config = auto_route_config(&backends, "model_selection", AUTHZ_TEST_AUTH, &policy);
    let ordinary_config = backends.config();
    let ordinary_addr = append_ordinary_listener(&mut config, ordinary_config);
    let proxy = praxis_test_utils::start_proxy(&config);
    classifier.stop();

    let auto_body = format!("{{{AUTO_BODY_FIELDS}}}");
    let auto_response = http_send(proxy.addr(), &authenticated_post(&auto_body));
    assert_eq!(parse_status(&auto_response), 503, "{auto_response}");
    assert!(backends.small.requests().is_empty());
    assert!(backends.large.requests().is_empty());
    assert!(
        classifier.requests().is_empty(),
        "an unavailable endpoint cannot receive a request"
    );

    let explicit_body = r#"{"model":"small","messages":[{"role":"user","content":"ordinary after outage"}]}"#;
    let response = http_send(&ordinary_addr, &post(explicit_body));
    assert_eq!(parse_status(&response), 200, "{response}");
    Backends::assert_request(&backends.small, explicit_body, "small");
    assert!(backends.large.requests().is_empty());
    assert!(classifier.requests().is_empty());
}

#[cfg(feature = "semantic-classifier")]
fn append_ordinary_listener(
    config: &mut praxis_core::config::Config,
    mut ordinary: praxis_core::config::Config,
) -> String {
    let mut listener = ordinary.listeners.remove(0);
    let address = listener.address.clone();
    listener.name = "ordinary-explicit".to_owned();
    listener.filter_chains = vec!["ordinary-explicit".to_owned()];
    let mut chain = ordinary.filter_chains.remove(0);
    chain.name = "ordinary-explicit".to_owned();
    config.listeners.push(listener);
    config.filter_chains.push(chain);
    address
}

#[test]
fn downstream_disconnect_cancels_classification_before_inference_dispatch() {
    let backends = Backends::new();
    let config = auto_route_config(&backends, "delayed_model_selection", AUTHZ_TEST_AUTH, AUTHZ_TEST_POLICY);
    let (started_tx, started_rx) = mpsc::channel();
    let (cancelled_tx, cancelled_rx) = mpsc::channel();
    let selector = Arc::new(DelayedSelector {
        started: started_tx,
        cancelled: cancelled_tx,
        delay: Duration::from_millis(500),
    });
    let mut registry = praxis_ai_filters::build_ai_registry();
    registry
        .register(
            "delayed_model_selection",
            FilterFactory::Http(Arc::new(move |config| {
                ModelSelectionFilter::from_config_with_selector(config, selector.clone())
            })),
        )
        .unwrap();
    let proxy = start_proxy_with_registry(&config, &registry);

    let mut client = TcpStream::connect(proxy.addr()).unwrap();
    let body = format!("{{{AUTO_BODY_FIELDS}}}");
    client.write_all(authenticated_post(&body).as_bytes()).unwrap();
    started_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("the authenticated request should reach classifier invocation");
    client.shutdown(Shutdown::Both).unwrap();
    drop(client);

    let cancelled = cancelled_rx.recv_timeout(Duration::from_secs(2));
    std::thread::sleep(Duration::from_millis(600));
    let small_receipts = backends.small.requests().len();
    let large_receipts = backends.large.requests().len();
    eprintln!(
        "disconnect observation: classifier_cancelled={}, small_receipts={small_receipts}, large_receipts={large_receipts}",
        cancelled.is_ok()
    );
    assert!(
        cancelled.is_ok(),
        "the classifier future must be cancelled when the client disconnects"
    );
    assert_eq!(
        small_receipts, 0,
        "a disconnected request must not reach the small backend"
    );
    assert_eq!(
        large_receipts, 0,
        "a disconnected request must not reach the selected backend"
    );
}

#[cfg(feature = "semantic-classifier")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn http2_reset_cancels_only_its_auto_request_and_keeps_a_sibling_stream_healthy() {
    let classifier = GrpcFixture::start(GrpcFixtureBehavior::Hold);
    let backends = Backends::new();
    let config = auto_route_config(&backends, "model_selection", AUTHZ_TEST_AUTH, &classifier.policy(2));
    let proxy = praxis_test_utils::start_proxy(&config);
    let stream = tokio::net::TcpStream::connect(proxy.addr()).await.unwrap();
    let (mut sender, connection) = h2::client::handshake(stream).await.unwrap();
    let connection = tokio::spawn(async move { connection.await });

    let slow_body = format!("{{{AUTO_BODY_FIELDS}}}").replace("Now prove a theorem", "hold slow h2 request");
    let slow_request = http::Request::builder()
        .method("POST")
        .uri(format!("http://{}/v1/chat/completions", proxy.addr()))
        .header("content-type", "application/json")
        .header("authorization", "Basic dGVzdC11c2VyOnNlY3JldA==")
        .body(())
        .unwrap();
    let (slow_response, mut slow_stream) = sender.send_request(slow_request, false).unwrap();
    slow_stream.send_data(Bytes::from(slow_body), true).unwrap();
    classifier.wait_for_call();
    classifier.set_behavior(GrpcFixtureBehavior::Valid);

    let fast_body = format!("{{{AUTO_BODY_FIELDS}}}").replace("Now prove a theorem", "fast sibling request");
    let fast_request = http::Request::builder()
        .method("POST")
        .uri(format!("http://{}/v1/chat/completions", proxy.addr()))
        .header("content-type", "application/json")
        .header("authorization", "Basic dGVzdC11c2VyOnNlY3JldA==")
        .body(())
        .unwrap();
    sender = sender.ready().await.unwrap();
    let (fast_response, mut fast_stream) = sender.send_request(fast_request, false).unwrap();
    fast_stream.send_data(Bytes::from(fast_body.clone()), true).unwrap();
    let fast_response = tokio::time::timeout(Duration::from_secs(2), fast_response)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(fast_response.status(), 200);
    let mut fast_response_body = fast_response.into_body();
    while let Some(chunk) = fast_response_body.data().await {
        let chunk = chunk.unwrap();
        fast_response_body.flow_control().release_capacity(chunk.len()).unwrap();
    }

    slow_stream.send_reset(h2::Reason::CANCEL);
    let slow_result = tokio::time::timeout(Duration::from_secs(2), slow_response)
        .await
        .unwrap();
    assert!(
        slow_result.is_err(),
        "the reset stream must not produce an inference response"
    );
    classifier
        .cancelled
        .recv_timeout(Duration::from_secs(2))
        .expect("the classifier service must observe the HTTP/2 stream reset");

    let third_body = format!("{{{AUTO_BODY_FIELDS}}}").replace("Now prove a theorem", "third sibling request");
    let third_request = http::Request::builder()
        .method("POST")
        .uri(format!("http://{}/v1/chat/completions", proxy.addr()))
        .header("content-type", "application/json")
        .header("authorization", "Basic dGVzdC11c2VyOnNlY3JldA==")
        .body(())
        .unwrap();
    sender = sender.ready().await.unwrap();
    let (third_response, mut third_stream) = sender.send_request(third_request, false).unwrap();
    third_stream.send_data(Bytes::from(third_body), true).unwrap();
    let third_response = tokio::time::timeout(Duration::from_secs(2), third_response)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(third_response.status(), 200, "the HTTP/2 connection must remain usable");

    assert_eq!(
        classifier.requests().len(),
        3,
        "each stream should issue one classifier call"
    );
    assert!(backends.small.requests().is_empty());
    let requests = backends.large.requests();
    assert_eq!(requests.len(), 2, "only the healthy sibling streams should dispatch");
    assert_eq!(
        serde_json::from_str::<Value>(&requests[0].body).unwrap()["messages"][4]["content"],
        "fast sibling request"
    );
    assert_stamp_and_length(&requests[0], "reasoning-large");
    assert_eq!(
        serde_json::from_str::<Value>(&requests[1].body).unwrap()["messages"][4]["content"],
        "third sibling request"
    );
    assert_stamp_and_length(&requests[1], "reasoning-large");
    connection.abort();
}

#[cfg(feature = "semantic-classifier")]
#[test]
fn grpc_evidence_routes_and_commits_the_expected_model_through_the_proxy() {
    let classifier = GrpcFixture::start(GrpcFixtureBehavior::Valid);
    let backends = Backends::new();
    let config = auto_route_config(&backends, "model_selection", AUTHZ_TEST_AUTH, &classifier.policy(2));
    let proxy = praxis_test_utils::start_proxy(&config);
    let body = format!("{{{AUTO_BODY_FIELDS}}}");
    let raw = http_send(proxy.addr(), &authenticated_post(&body));

    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert!(
        raw.to_ascii_lowercase()
            .contains("x-gateway-model-name: reasoning-large"),
        "the public model identity must match the selected route: {raw}"
    );
    assert!(backends.small.requests().is_empty());
    let requests = backends.large.requests();
    assert_eq!(requests.len(), 1);
    praxis_test_utils::body_contract::assert_json_changes_only(
        body.as_bytes(),
        requests[0].body.as_bytes(),
        &["/model"],
    );
    assert_stamp_and_length(&requests[0], "reasoning-large");

    classifier.wait_for_call();
    let calls = classifier.requests();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].session_id, "");
    assert_eq!(calls[0].signals, ["complexity"]);
    assert_eq!(
        calls[0].context_completeness,
        classifier_proto::ContextCompleteness::Full as i32
    );
    assert!(calls[0].context.starts_with("chat-text-v1\nrole=system\n"));
    assert!(calls[0].context.contains("role=developer"));
    assert!(calls[0].context.contains("role=user"));
    assert!(calls[0].context.contains("role=assistant"));
}

#[cfg(feature = "semantic-classifier")]
#[test]
fn downstream_disconnect_cancels_the_grpc_call_before_dispatch_and_releases_its_slot() {
    let classifier = GrpcFixture::start(GrpcFixtureBehavior::Delay(Duration::from_millis(500)));
    let backends = Backends::new();
    let config = auto_route_config(&backends, "model_selection", AUTHZ_TEST_AUTH, &classifier.policy(1));
    let proxy = praxis_test_utils::start_proxy(&config);

    let body = format!("{{{AUTO_BODY_FIELDS}}}");
    let request = authenticated_post(&body);
    let (head, _) = request.split_once("\r\n\r\n").unwrap();
    let mut client = TcpStream::connect(proxy.addr()).unwrap();
    client.write_all(format!("{head}\r\n\r\n{body}").as_bytes()).unwrap();
    classifier.wait_for_call();
    client.shutdown(Shutdown::Both).unwrap();
    drop(client);

    classifier
        .cancelled
        .recv_timeout(Duration::from_secs(2))
        .expect("the gRPC handler should observe client cancellation");
    std::thread::sleep(Duration::from_millis(600));
    assert!(backends.small.requests().is_empty());
    assert!(backends.large.requests().is_empty());

    classifier.set_behavior(GrpcFixtureBehavior::Valid);
    let response = http_send(proxy.addr(), &authenticated_post(&body));
    assert_eq!(parse_status(&response), 200, "{response}");
    assert_eq!(backends.small.requests().len(), 0);
    assert_eq!(backends.large.requests().len(), 1);
    assert_eq!(classifier.requests().len(), 2);
}

#[test]
fn model_selection_auto_without_selector_returns_503_and_never_reaches_a_pool() {
    let backends = Backends::new();
    let mut yaml = serde_yaml::to_value(auto_route_config(
        &backends,
        "model_selection",
        AUTHZ_TEST_AUTH,
        AUTHZ_TEST_POLICY,
    ))
    .unwrap();
    let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    let selection = filters
        .iter_mut()
        .find(|filter| filter["filter"].as_str() == Some("model_selection"))
        .unwrap();
    selection
        .as_mapping_mut()
        .unwrap()
        .remove(serde_yaml::Value::String("semantic".to_owned()));
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    let proxy = praxis_test_utils::start_proxy(&config);
    for body in [
        format!("{{{AUTO_BODY_FIELDS}}}"),
        format!("{{\"model\":\"small\",{AUTO_BODY_FIELDS}}}"),
    ] {
        let raw = http_send(proxy.addr(), &authenticated_post(&body));
        assert_eq!(parse_status(&raw), 503, "{raw}");
        let envelope: Value = serde_json::from_str(&parse_body(&raw)).unwrap();
        assert_eq!(envelope["error"]["code"], "semantic_unavailable");
    }
    assert!(backends.small.requests().is_empty());
    assert!(backends.large.requests().is_empty());
}

#[test]
fn model_selection_invalid_or_missing_body_fails_before_pool_forwarding() {
    let backends = Backends::new();
    let proxy = praxis_test_utils::start_proxy(&backends.respect_client_config());
    for body in [
        "",
        "{",
        "[]",
        r#"{"messages":[]}"#,
        r#"{"model":null}"#,
        r#"{"model":"small","model":"reasoning-large"}"#,
    ] {
        let raw = http_send(proxy.addr(), &post(body));
        assert_eq!(parse_status(&raw), 400, "invalid inference request: {raw}");
    }
    assert!(backends.small.requests().is_empty());
    assert!(backends.large.requests().is_empty());
}

#[test]
fn ordinary_management_requests_keep_the_existing_route_and_auto_rejects_them() {
    let ordinary_backends = Backends::new();
    let mut ordinary_yaml = serde_yaml::to_value(ordinary_backends.config()).unwrap();
    let routes = ordinary_yaml["filter_chains"][0]["filters"][1]["routes"]
        .as_sequence_mut()
        .unwrap();
    for path in ["/health", "/v1/models"] {
        routes.push(serde_yaml::to_value(serde_json::json!({"path_prefix":path,"cluster":"small"})).unwrap());
    }
    let ordinary_config =
        praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&ordinary_yaml).unwrap()).unwrap();
    let ordinary_proxy = praxis_test_utils::start_proxy(&ordinary_config);
    for path in ["/health", "/v1/models"] {
        let request = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        let raw = http_send(ordinary_proxy.addr(), &request);
        assert_eq!(parse_status(&raw), 200, "ordinary listener {path}: {raw}");
        assert!(!raw.to_ascii_lowercase().contains("x-gateway-model-name:"));
    }
    assert_eq!(ordinary_backends.small.requests().len(), 2);
    assert!(ordinary_backends.large.requests().is_empty());

    let pilot_backends = Backends::new();
    let pilot_config = auto_route_config(
        &pilot_backends,
        "unsupported_operation_model_selection",
        AUTHZ_TEST_AUTH,
        AUTHZ_TEST_POLICY,
    );
    let calls = Arc::new(AtomicUsize::new(0));
    let registry = registry_with_selector(
        "unsupported_operation_model_selection",
        Arc::new(Selector(calls.clone())),
    );
    let pilot_proxy = start_proxy_with_registry(&pilot_config, &registry);
    let raw = http_send(
        pilot_proxy.addr(),
        "GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Basic dGVzdC11c2VyOnNlY3JldA==\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(
        parse_status(&raw),
        400,
        "auto route must reject unsupported operations: {raw}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(pilot_backends.small.requests().is_empty());
    assert!(pilot_backends.large.requests().is_empty());
}

#[test]
fn model_selection_kserve_translation_preserves_public_routing_identity() {
    let backends = Backends::new();
    let mut yaml = serde_yaml::to_value(backends.respect_client_config()).unwrap();
    let filters = yaml["filter_chains"][0]["filters"].as_sequence_mut().unwrap();
    filters[1]["candidates"][0]["name"] = "publishers/ns/models/small".into();
    filters.insert(
        1,
        serde_yaml::from_str("filter: llmisvc_model_provider_resolver\nheader: X-Gateway-Model-Name").unwrap(),
    );
    let config = praxis_core::config::Config::from_yaml(&serde_yaml::to_string(&yaml).unwrap()).unwrap();
    let proxy = praxis_test_utils::start_proxy(&config);
    let body = r#"{"model":"publishers/ns/models/small","messages":[]}"#;
    let request = post(body).replace(
        "X-Gateway-Model-Name: spoof",
        "X-Gateway-Model-Name: publishers/ns/models/spoof",
    );
    let raw = http_send(proxy.addr(), &request);
    assert_eq!(parse_status(&raw), 200, "{raw}");
    assert!(
        raw.to_ascii_lowercase()
            .contains("x-gateway-model-name: publishers/ns/models/small")
    );
    let requests = backends.small.requests();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(serde_json::from_str::<Value>(&request.body).unwrap()["model"], "small");
    assert_stamp_and_length(request, "publishers/ns/models/small");
    assert!(backends.large.requests().is_empty());
}

/// The actual example, with real listeners and two distinguishable capturing pools.
struct Backends {
    small: StatefulCapturingGuard,
    large: StatefulCapturingGuard,
}

impl Backends {
    fn new() -> Self {
        Self {
            small: StatefulCapturingBackend::new(vec![(200, "small-response".into()), (200, "small-response".into())])
                .start_with_shutdown(),
            large: StatefulCapturingBackend::new(vec![(200, "large-response".into()), (200, "large-response".into())])
                .start_with_shutdown(),
        }
    }

    fn config(&self) -> praxis_core::config::Config {
        super::load_example_config(
            "model-selection.yaml",
            free_port(),
            HashMap::from([
                ("127.0.0.1:3000", self.small.port()),
                ("127.0.0.1:3001", self.large.port()),
            ]),
        )
    }

    fn respect_client_config(&self) -> praxis_core::config::Config {
        super::load_example_config(
            "model-selection-respect-client.yaml",
            free_port(),
            HashMap::from([
                ("127.0.0.1:3000", self.small.port()),
                ("127.0.0.1:3001", self.large.port()),
            ]),
        )
    }

    fn assert_request(backend: &StatefulCapturingGuard, body: &str, model: &str) {
        let requests = backend.requests();
        assert_eq!(requests.len(), 1, "exactly one request should reach the chosen pool");
        assert_eq!(requests[0].body, body, "respect mode must preserve request bytes");
        assert_stamp_and_length(&requests[0], model);
    }
}

/// Duplicate client stamps must become exactly one trusted value; framing matches the new body.
fn assert_stamp_and_length(request: &praxis_test_utils::CapturedRequest, model: &str) {
    let headers: Vec<_> = request
        .headers
        .lines()
        .filter_map(|line| line.split_once(':'))
        .collect();
    let stamps: Vec<_> = headers
        .iter()
        .filter(|(name, _)| name.eq_ignore_ascii_case("x-gateway-model-name"))
        .map(|(_, value)| value.trim())
        .collect();
    assert_eq!(
        stamps,
        [model],
        "duplicate client headers must become one trusted stamp"
    );
    let length = headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .unwrap()
        .1
        .trim()
        .parse::<usize>()
        .unwrap();
    assert_eq!(length, request.body.len(), "core must repair framing after selection");
}

/// Supply duplicate malicious routing hints independently of the body model.
fn post(body: &str) -> String {
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nX-Gateway-Model-Name: spoof\r\nX-Gateway-Model-Name: small\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn authenticated_post(body: &str) -> String {
    authenticated_post_as(body, "test-user")
}

fn authenticated_post_as(body: &str, username: &str) -> String {
    let credentials = match username {
        "test-user" => "dGVzdC11c2VyOnNlY3JldA==",
        "private-user" => "cHJpdmF0ZS11c2VyOnNlY3JldA==",
        "empty-user" => "ZW1wdHktdXNlcjpzZWNyZXQ=",
        _ => panic!("unexpected test user"),
    };
    post(body).replace(
        "Content-Type: application/json",
        &format!("Authorization: Basic {credentials}\r\nContent-Type: application/json"),
    )
}
