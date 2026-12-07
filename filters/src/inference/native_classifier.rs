// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Native classifier HTTP binding and shared tokenizer preflight.

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use http::{HeaderMap, HeaderValue, Method, header};
use praxis_core::subrequest::SubRequest;
use praxis_filter::{CalloutOutcome, CalloutResponse, CalloutTransportFailure, OutboundHttpClient, RequestExtensions};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use tokio::sync::Semaphore;

use super::model_selection::{
    ClassifierFailure, EvidenceOutcome, PreflightFailure, RankedLabel, SemanticClassifierConfig, SemanticEvidence,
    SemanticModelSelector,
};

/// Versioned Chat message projection implemented by both backends.
const PROFILE: &str = "chat-text-v1";

/// Native service wire identity. Mirrors the standalone v1 evidence schema.
#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct ArtifactIdentity {
    /// Exact model revision.
    model_revision: String,
    /// Exact tokenizer revision.
    tokenizer_revision: String,
    /// Exact taxonomy revision.
    taxonomy_revision: String,
    /// Combined digest of the artifacts used by the service.
    artifact_sha256: String,
}

/// Evidence request containing authorized text only.
#[derive(Serialize)]
struct ClassificationRequest<'a> {
    /// Protocol major version.
    version: u32,
    /// Gateway-generated correlation ID.
    request_id: &'a str,
    /// Ordered-history representation.
    profile: &'static str,
    /// Complete normalized text.
    text: &'a str,
    /// Remaining caller budget in milliseconds.
    deadline_ms: u64,
    /// Required runtime artifacts.
    expected: &'a ArtifactIdentity,
}

/// Native HTTP response.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClassificationResponse {
    /// Protocol major version.
    version: u32,
    /// Correlation ID echoed by the service.
    request_id: String,
    /// Representation used for the input.
    profile: String,
    /// Requested taxonomy classifier.
    classifier_id: String,
    /// Artifact provenance.
    artifacts: ArtifactIdentity,
    /// Actual number of tokenizer IDs.
    input_tokens: usize,
    /// Calibration contract for the scores.
    score_kind: String,
    /// Complete ordered rank list.
    ranks: Vec<NativeRank>,
}

/// Single native ranking entry.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeRank {
    /// Taxonomy label.
    label: String,
    /// Cosine similarity.
    score: f32,
}

/// Default auto-route classifier. Connection policy is owned by Core.
pub(super) struct NativeClassifier {
    /// Local validator rejects overflow before disclosing text.
    tokenizer: Arc<tokenizers::Tokenizer>,
    /// Admission held until an in-flight tokenizer actually stops.
    slots: Arc<Semaphore>,
    /// Combined local preflight and dispatch timeout.
    timeout: Duration,
    /// Classifier-specific authorization header.
    authorization: HeaderValue,
    /// Configured profile and resource limits.
    config: SemanticClassifierConfig,
    /// Required classifier artifacts.
    artifacts: ArtifactIdentity,
}

impl NativeClassifier {
    /// Validate the local tokenizer, resource limits and configured identity.
    pub(super) fn new(config: SemanticClassifierConfig) -> Result<Self, String> {
        validate_client_limits(&config)?;
        validate_classifier_identity(&config)?;
        let digest = config
            .artifact_sha256
            .as_ref()
            .filter(|digest| valid_digest(digest))
            .ok_or("native classifier requires a lowercase 64-character artifact_sha256")?;
        let token_env = config
            .token_env
            .as_deref()
            .ok_or("native classifier token_env is required")?;
        let token = std::env::var(token_env).map_err(|_| "native classifier bearer token is unavailable")?;
        if token.len() < 24 {
            return Err("native classifier bearer token is too short".into());
        }
        let mut authorization =
            HeaderValue::from_str(&format!("Bearer {token}")).map_err(|_| "invalid native classifier bearer token")?;
        authorization.set_sensitive(true);
        let artifacts = ArtifactIdentity {
            model_revision: config.model_revision.clone(),
            tokenizer_revision: config.tokenizer_revision.clone(),
            taxonomy_revision: config.taxonomy_revision.clone(),
            artifact_sha256: digest.clone(),
        };
        Ok(Self {
            tokenizer: load_tokenizer(&config)?,
            timeout: Duration::from_millis(config.timeout_ms),
            slots: Arc::new(Semaphore::new(config.max_concurrent_requests)),
            authorization,
            artifacts,
            config,
        })
    }

    /// Validate the reply against the exact request and tokenizer.
    fn decode(&self, response: &[u8], request_id: &str, count: usize) -> Result<SemanticEvidence, ClassifierFailure> {
        let reply: ClassificationResponse =
            serde_json::from_slice(response).map_err(|_| ClassifierFailure::InvalidResponse)?;
        if reply.version != 1
            || reply.profile != PROFILE
            || reply.request_id != request_id
            || reply.classifier_id != self.config.classifier_id
            || reply.artifacts != self.artifacts
            || reply.input_tokens != count
            || reply.score_kind != "cosine_similarity"
            || reply.ranks.iter().any(|item| !(-1.0..=1.0).contains(&item.score))
        {
            return Err(ClassifierFailure::InvalidResponse);
        }
        Ok(SemanticEvidence {
            request_id: reply.request_id,
            classifier_id: reply.classifier_id,
            model_revision: reply.artifacts.model_revision,
            tokenizer_revision: reply.artifacts.tokenizer_revision,
            taxonomy_revision: reply.artifacts.taxonomy_revision,
            outcome: EvidenceOutcome::Ranked(
                reply
                    .ranks
                    .into_iter()
                    .map(|item| RankedLabel {
                        label: item.label,
                        score: item.score,
                    })
                    .collect(),
            ),
        })
    }

    /// Count tokens before disclosing bytes. The worker owns its admission slot.
    async fn preflight(
        &self,
        context: &str,
        deadline: Instant,
    ) -> Result<(tokio::sync::OwnedSemaphorePermit, usize), ClassifierFailure> {
        let permit = Arc::clone(&self.slots)
            .try_acquire_owned()
            .map_err(|_| ClassifierFailure::Overloaded)?;
        let tokenizer = Arc::clone(&self.tokenizer);
        let context = context.to_owned();
        let (mut cancel_guard, worker_cancellation) = CancelTokenizerOnDrop::new();
        let worker = tokio::task::spawn_blocking(move || {
            let count = if worker_cancellation.load(Ordering::Acquire) || Instant::now() >= deadline {
                Err(PreflightFailure::DeadlineExceeded)
            } else {
                input_token_count(&tokenizer, &context)
            };
            (permit, count)
        });
        let (permit, count) = tokio::time::timeout_at(deadline.into(), worker)
            .await
            .map_err(|_| ClassifierFailure::Preflight(PreflightFailure::DeadlineExceeded))?
            .map_err(|_| ClassifierFailure::Preflight(PreflightFailure::InvalidTokenizer))?;
        cancel_guard.disarm();
        let count = count.map_err(ClassifierFailure::Preflight)?;
        if Instant::now() >= deadline {
            return Err(ClassifierFailure::Preflight(PreflightFailure::DeadlineExceeded));
        }
        if count > self.config.max_input_tokens {
            return Err(ClassifierFailure::Preflight(PreflightFailure::TooManyTokens));
        }
        Ok((permit, count))
    }
}

#[async_trait]
impl SemanticModelSelector for NativeClassifier {
    async fn classify(&self, _request_id: &str, _context: &str) -> Result<SemanticEvidence, ClassifierFailure> {
        Err(ClassifierFailure::Unavailable)
    }

    async fn classify_with_outbound(
        &self,
        request_id: &str,
        context: &str,
        outbound: Option<OutboundHttpClient>,
    ) -> Result<SemanticEvidence, ClassifierFailure> {
        let client = outbound.ok_or(ClassifierFailure::Unavailable)?;
        if context.len() > self.config.max_request_bytes.saturating_sub(512) {
            return Err(ClassifierFailure::Preflight(PreflightFailure::TooManyBytes));
        }
        let deadline = Instant::now() + self.timeout;
        let (_permit, count) = self.preflight(context, deadline).await?;
        let budget = deadline.saturating_duration_since(Instant::now());
        if budget.as_millis() == 0 {
            return Err(ClassifierFailure::Timeout);
        }
        let body = serde_json::to_vec(&ClassificationRequest {
            version: 1,
            request_id,
            profile: PROFILE,
            text: context,
            deadline_ms: u64::try_from(budget.as_millis()).unwrap_or(u64::MAX),
            expected: &self.artifacts,
        })
        .map_err(|_| ClassifierFailure::InvalidResponse)?;
        if body.len() > self.config.max_request_bytes {
            return Err(ClassifierFailure::Preflight(PreflightFailure::TooManyBytes));
        }
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.insert(header::AUTHORIZATION, self.authorization.clone());
        let request = SubRequest {
            method: Method::POST,
            uri: http::Uri::from_static("/v1/classifications"),
            headers,
            body: body.into(),
        };
        let result = Box::pin(client.send(
            &request,
            RequestExtensions::default(),
            None,
            self.config.max_response_bytes,
            deadline,
        ))
        .await
        .map_err(|_| ClassifierFailure::Unavailable)?;
        match result.transport_failure {
            Some(CalloutTransportFailure::DeadlineExceeded) => return Err(ClassifierFailure::Timeout),
            Some(CalloutTransportFailure::AdmissionTimeout) => return Err(ClassifierFailure::Overloaded),
            Some(CalloutTransportFailure::ResponseTooLarge { .. }) => return Err(ClassifierFailure::InvalidResponse),
            Some(_) => return Err(ClassifierFailure::Unavailable),
            None => {},
        }
        let CalloutOutcome::Response(CalloutResponse::Buffered(response)) = result.outcome else {
            return Err(ClassifierFailure::InvalidResponse);
        };
        match response.status {
            200 => self.decode(&response.body, request_id, count),
            429 => Err(ClassifierFailure::Overloaded),
            400 | 409 | 413 => Err(ClassifierFailure::InvalidResponse),
            _ => Err(ClassifierFailure::Unavailable),
        }
    }
}

/// Validate a content digest in its canonical lowercase hexadecimal form.
fn valid_digest(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}
/// Mark detached tokenizer work canceled when the request future is dropped.
/// The blocking worker still owns its semaphore permit until encoding stops.
pub(super) struct CancelTokenizerOnDrop {
    /// Shared cancellation flag observed by the blocking worker.
    cancellation: Arc<AtomicBool>,
    /// False after the tokenizer worker has finished and joined successfully.
    armed: bool,
}

impl CancelTokenizerOnDrop {
    /// Create a drop guard and its worker-visible cancellation flag.
    pub(super) fn new() -> (Self, Arc<AtomicBool>) {
        let cancellation = Arc::new(AtomicBool::new(false));
        (
            Self {
                cancellation: Arc::clone(&cancellation),
                armed: true,
            },
            cancellation,
        )
    }

    /// Avoid marking completed tokenizer work canceled.
    pub(super) fn disarm(&mut self) {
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

/// Validate concurrency, request, response, token, and deadline limits.
pub(super) fn validate_client_limits(config: &SemanticClassifierConfig) -> Result<(), String> {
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
pub(super) fn validate_classifier_identity(config: &SemanticClassifierConfig) -> Result<(), String> {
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
pub(super) fn validate_tokenizer_digest(digest: &str) -> Result<(), String> {
    if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("semantic_classifier.tokenizer_sha256 must be a 64-character hex digest".into());
    }
    Ok(())
}

/// Load the local tokenizer only after verifying its configured content digest.
pub(super) fn load_tokenizer(config: &SemanticClassifierConfig) -> Result<Arc<tokenizers::Tokenizer>, String> {
    validate_tokenizer_digest(&config.tokenizer_sha256)?;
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
pub(super) fn input_token_count(tokenizer: &tokenizers::Tokenizer, context: &str) -> Result<usize, PreflightFailure> {
    let mut no_truncation = tokenizer.clone();
    no_truncation
        .with_truncation(None)
        .map_err(|_error| PreflightFailure::InvalidTokenizer)?;
    let encoding = no_truncation
        .encode(context, true)
        .map_err(|_error| PreflightFailure::InvalidTokenizer)?;
    Ok(encoding.get_ids().len())
}
