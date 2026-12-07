use std::{
    fs::OpenOptions,
    io::Write,
    net::SocketAddr,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use axum::{Router, extract::State, http::StatusCode, routing::get};
use serde_json::json;
use tokio::{
    net::TcpListener,
    sync::{OnceCell, RwLock},
};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{
    Request, Response, Status,
    transport::{Channel, Endpoint, Server},
};

#[allow(clippy::all, warnings)]
mod proto {
    tonic::include_proto!("classify");
}

#[derive(Clone)]
struct Shared {
    mode: Arc<RwLock<String>>,
    records: Arc<Mutex<()>>,
    path: Arc<PathBuf>,
}

struct Proxy {
    state: Shared,
    upstream: String,
    client: OnceCell<proto::classify_client::ClassifyClient<Channel>>,
    classifier_id: String,
    model_revision: String,
    tokenizer_revision: String,
    taxonomy_revision: String,
}

struct CompletionRecord {
    state: Shared,
    request_id: String,
    started: Instant,
    completed: bool,
}

impl Drop for CompletionRecord {
    fn drop(&mut self) {
        if !self.completed {
            write_record(
                &self.state,
                json!({
                    "event":"cancelled",
                    "request_id":self.request_id,
                    "finished_at_unix_ms":now_unix_ms(),
                    "latency_ms":self.started.elapsed().as_millis(),
                }),
            );
        }
    }
}

#[tonic::async_trait]
impl proto::classify_server::Classify for Proxy {
    async fn classify(
        &self,
        request: Request<proto::ClassifyRequest>,
    ) -> Result<Response<proto::ClassifyResponse>, Status> {
        let mode = self.state.mode.read().await.clone();
        let (metadata, extensions, message) = request.into_parts();
        let started = Instant::now();
        let mut completion = CompletionRecord {
            state: self.state.clone(),
            request_id: message.request_id.clone(),
            started,
            completed: false,
        };
        write_record(
            &self.state,
            json!({
                "event":"request",
                "mode":mode,
                "request_id":message.request_id.clone(),
                "received_at_unix_ms":now_unix_ms(),
                "session_id":message.session_id.clone(),
                "context_completeness":proto::ContextCompleteness::try_from(message.context_completeness)
                    .map(|value| format!("{value:?}"))
                    .unwrap_or_else(|_| "INVALID".to_owned()),
                "signals":message.signals.clone(),
                "context":message.context.clone(),
                "grpc_timeout":metadata.get("grpc-timeout").and_then(|value| value.to_str().ok()),
            }),
        );
        let request_id = message.request_id.clone();
        let response = match mode.as_str() {
            "forward" => {
                let mut client = self
                    .client
                    .get_or_try_init(|| async {
                        Endpoint::from_shared(self.upstream.clone())
                            .map_err(|_| Status::unavailable("invalid upstream URI"))?
                            .connect_timeout(Duration::from_secs(3))
                            .connect()
                            .await
                            .map(proto::classify_client::ClassifyClient::new)
                            .map_err(|_| Status::unavailable("classifier upstream is unavailable"))
                    })
                    .await?
                    .clone();
                match client
                    .classify(Request::from_parts(metadata, extensions, message))
                    .await
                {
                    Ok(response) => response.into_inner(),
                    Err(status) => {
                        completion.completed = true;
                        write_record(
                            &self.state,
                            json!({
                                "event":"upstream_error",
                                "request_id":request_id,
                                "code":format!("{:?}", status.code()),
                                "finished_at_unix_ms":now_unix_ms(),
                                "latency_ms":completion.started.elapsed().as_millis(),
                            }),
                        );
                        return Err(status);
                    }
                }
            }
            "abstain" => self.response(
                &request_id,
                proto::ClassificationStatus::Abstain,
                Vec::new(),
            ),
            "timeout" => {
                tokio::time::sleep(Duration::from_secs(10)).await;
                self.response(
                    &request_id,
                    proto::ClassificationStatus::Abstain,
                    Vec::new(),
                )
            }
            "hold" => std::future::pending::<proto::ClassifyResponse>().await,
            "cancelled_timeout_text" => {
                completion.completed = true;
                write_record(
                    &self.state,
                    json!({
                        "event":"grpc_error",
                        "mode":mode,
                        "request_id":request_id,
                        "code":"Cancelled",
                        "message":"Timeout expired",
                        "finished_at_unix_ms":now_unix_ms(),
                        "latency_ms":completion.started.elapsed().as_millis()
                    }),
                );
                return Err(Status::cancelled("Timeout expired"));
            }
            "deadline_exceeded_timeout_text" => {
                completion.completed = true;
                write_record(
                    &self.state,
                    json!({
                        "event":"grpc_error",
                        "mode":mode,
                        "request_id":request_id,
                        "code":"DeadlineExceeded",
                        "message":"Timeout expired",
                        "finished_at_unix_ms":now_unix_ms(),
                        "latency_ms":completion.started.elapsed().as_millis()
                    }),
                );
                return Err(Status::deadline_exceeded("Timeout expired"));
            }
            "overload" => {
                completion.completed = true;
                write_record(
                    &self.state,
                    json!({
                        "event":"grpc_error",
                        "mode":mode,
                        "request_id":request_id,
                        "code":"ResourceExhausted",
                        "finished_at_unix_ms":now_unix_ms(),
                        "latency_ms":completion.started.elapsed().as_millis(),
                    }),
                );
                return Err(Status::resource_exhausted("fixture overload"));
            }
            "unavailable" => {
                completion.completed = true;
                write_record(
                    &self.state,
                    json!({
                        "event":"grpc_error",
                        "mode":mode,
                        "request_id":request_id,
                        "code":"Unavailable",
                        "finished_at_unix_ms":now_unix_ms(),
                        "latency_ms":completion.started.elapsed().as_millis(),
                    }),
                );
                return Err(Status::unavailable("fixture unavailable"));
            }
            "wrong_revision" => {
                let mut response = self.response(
                    &request_id,
                    proto::ClassificationStatus::Ok,
                    ranked("REASONING"),
                );
                response.model_revision = "wrong-model-revision".to_owned();
                response
            }
            "wrong_request_id" => {
                let mut response = self.response(
                    &request_id,
                    proto::ClassificationStatus::Ok,
                    ranked("REASONING"),
                );
                response.request_id = "wrong-request-id".to_owned();
                response
            }
            "invalid_rank" => {
                let mut ranks = ranked("REASONING");
                ranks[1].label = "REASONING".to_owned();
                self.response(&request_id, proto::ClassificationStatus::Ok, ranks)
            }
            "valid" => {
                let label =
                    if message.context.contains("Prove") || message.context.contains("prove") {
                        "REASONING"
                    } else {
                        "SIMPLE"
                    };
                self.response(&request_id, proto::ClassificationStatus::Ok, ranked(label))
            }
            _ => {
                completion.completed = true;
                write_record(
                    &self.state,
                    json!({"event":"grpc_error", "mode":mode, "request_id":request_id, "code":"FailedPrecondition"}),
                );
                return Err(Status::failed_precondition("unknown fixture mode"));
            }
        };
        write_record(
            &self.state,
            json!({
                "event":"response",
                "mode":mode,
                "finished_at_unix_ms":now_unix_ms(),
                "latency_ms":completion.started.elapsed().as_millis(),
                "request_id":response.request_id,
                "classifier_id":response.classifier_id,
                "model_revision":response.model_revision,
                "tokenizer_revision":response.tokenizer_revision,
                "taxonomy_revision":response.taxonomy_revision,
                "status":proto::ClassificationStatus::try_from(response.status)
                    .map(|value| format!("{value:?}"))
                    .unwrap_or_else(|_| "INVALID".to_owned()),
                "ranked":response.ranked.iter().map(|item| json!({"label":item.label,"score":item.score})).collect::<Vec<_>>(),
            }),
        );
        completion.completed = true;
        Ok(Response::new(response))
    }
}

impl Proxy {
    fn response(
        &self,
        request_id: &str,
        status: proto::ClassificationStatus,
        ranked: Vec<proto::RankedSignal>,
    ) -> proto::ClassifyResponse {
        proto::ClassifyResponse {
            request_id: request_id.to_owned(),
            classifier_id: self.classifier_id.clone(),
            model_revision: self.model_revision.clone(),
            tokenizer_revision: self.tokenizer_revision.clone(),
            taxonomy_revision: self.taxonomy_revision.clone(),
            status: status as i32,
            ranked,
        }
    }
}

fn ranked(first: &str) -> Vec<proto::RankedSignal> {
    let labels = ["SIMPLE", "MEDIUM", "COMPLEX", "REASONING"];
    std::iter::once(first)
        .chain(labels.iter().copied().filter(|label| *label != first))
        .enumerate()
        .map(|(index, label)| proto::RankedSignal {
            label: label.to_owned(),
            score: 0.9 - index as f32 * 0.2,
        })
        .collect()
}

fn now_unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

fn write_record(state: &Shared, value: serde_json::Value) {
    let _lock = state
        .records
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Ok(mut file) = OpenOptions::new()
        .create(true)
        .append(true)
        .open(state.path.as_ref())
    else {
        return;
    };
    let _ = writeln!(file, "{value}");
    let _ = file.sync_data();
}

async fn health() -> StatusCode {
    StatusCode::NO_CONTENT
}

async fn get_mode(State(state): State<Shared>) -> String {
    state.mode.read().await.clone()
}

async fn get_records(State(state): State<Shared>) -> String {
    let _lock = state
        .records
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::fs::read_to_string(state.path.as_ref()).unwrap_or_default()
}

async fn set_mode(
    State(state): State<Shared>,
    body: String,
) -> Result<StatusCode, (StatusCode, String)> {
    let mode = body.trim();
    let allowed = [
        "forward",
        "abstain",
        "timeout",
        "hold",
        "cancelled_timeout_text",
        "deadline_exceeded_timeout_text",
        "overload",
        "unavailable",
        "wrong_revision",
        "wrong_request_id",
        "invalid_rank",
        "valid",
    ];
    if !allowed.contains(&mode) {
        return Err((
            StatusCode::BAD_REQUEST,
            "unsupported classifier fixture mode".to_owned(),
        ));
    }
    *state.mode.write().await = mode.to_owned();
    Ok(StatusCode::NO_CONTENT)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let grpc_address: SocketAddr = std::env::var("CLASSIFIER_LISTEN")
        .unwrap_or_else(|_| "0.0.0.0:50051".to_owned())
        .parse()?;
    let admin_address: SocketAddr = std::env::var("CLASSIFIER_ADMIN_LISTEN")
        .unwrap_or_else(|_| "127.0.0.1:8080".to_owned())
        .parse()?;
    let upstream = std::env::var("CLASSIFIER_UPSTREAM")
        .unwrap_or_else(|_| "http://127.0.0.1:45679".to_owned());
    let path = PathBuf::from(
        std::env::var("CLASSIFIER_RECEIPTS")
            .unwrap_or_else(|_| "/tmp/classifier-receipts.jsonl".to_owned()),
    );
    let state = Shared {
        mode: Arc::new(RwLock::new(
            std::env::var("CLASSIFIER_MODE").unwrap_or_else(|_| "forward".to_owned()),
        )),
        records: Arc::new(Mutex::new(())),
        path: Arc::new(path),
    };
    let grpc_listener = TcpListener::bind(grpc_address).await?;
    let proxy = Proxy {
        state: state.clone(),
        upstream,
        client: OnceCell::new(),
        classifier_id: "complexity".to_owned(),
        model_revision: "c5f55ef419d268ba843c544dc00988d1e9878044".to_owned(),
        tokenizer_revision: "c5f55ef419d268ba843c544dc00988d1e9878044".to_owned(),
        taxonomy_revision: "scr-default-anchors-v1".to_owned(),
    };
    let grpc = Server::builder()
        .add_service(proto::classify_server::ClassifyServer::new(proxy))
        .serve_with_incoming(TcpListenerStream::new(grpc_listener));
    let admin_listener = TcpListener::bind(admin_address).await?;
    let admin = Router::new()
        .route("/healthz", get(health))
        .route("/mode", get(get_mode).post(set_mode))
        .route("/records", get(get_records))
        .with_state(state);
    eprintln!("classifier recorder ready at grpc={grpc_address} admin={admin_address}");
    let grpc = async {
        grpc.await
            .map_err(|error| -> Box<dyn std::error::Error> { Box::new(error) })
    };
    let admin = async {
        axum::serve(admin_listener, admin)
            .await
            .map_err(|error| -> Box<dyn std::error::Error> { Box::new(error) })
    };
    tokio::try_join!(grpc, admin)?;
    Ok(())
}
