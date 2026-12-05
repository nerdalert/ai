// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Feature-gated remote semantic choice for stateless native Chat Completions.
//!
//! This adapter performs no work in the request-body pre-read phase. It reads
//! the already-buffered body during `on_request`, after the configured auth
//! filters have run, and sends only the latest user text plus hard request
//! requirements to the standalone decision service. `intelligent_route` and
//! the selected-body hook consume the same typed effective model.

use std::{
    collections::{BTreeMap, BTreeSet},
    env, fmt,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use bytes::Bytes;
use http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri, header};
use praxis_ai_apis::{RecordAiMetadata as _, model_field};
use praxis_core::{
    config::{ChainRef, FilterEntry},
    subrequest::{SubRequest, SubRequestClient},
};
use praxis_filter::{
    BodyMode, CalloutOutcome, CalloutResponse, CalloutTransportFailure, ChainBindingContext, FilterAction, FilterError,
    FilteredSubrequestExecutor, HttpFilter, HttpFilterContext, Rejection, RequestExtensions, SubrequestRuntime,
    parse_filter_config,
};
use semantic_contract::{
    API_VERSION, DecisionInput, DecisionRequest, DecisionResponse, ErrorCode, ErrorResponse, Modality, Operation,
    Requirements, valid_bundle_digest, valid_identifier,
};
use serde::{
    Deserialize,
    de::{Error as _, MapAccess, SeqAccess, Visitor},
};
use zeroize::Zeroizing;

const FILTER_NAME: &str = "semantic_route";
const MAX_SEMANTIC_REQUEST_BODY_BYTES: usize = 128 * 1024;
const MAX_DECISION_RESPONSE_BYTES: usize = 64 * 1024;
const MAX_AUTHORIZED_SUBJECTS: usize = 128;
const DEFAULT_TIMEOUT_MS: u64 = 250;

/// Typed effective model carried from semantic selection to routing and body
/// commit. Its `semantic` flag distinguishes `auto` from an explicit body model.
#[derive(Clone, Debug)]
pub(crate) struct EffectiveModel {
    /// Logical identifier selected by policy or the service.
    pub(crate) logical_model: String,
    /// Whether the model came from a semantic decision or authorized fallback.
    pub(crate) semantic: bool,
    /// Original request model value that opted into semantic routing.
    pub(crate) requested_model: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
/// Configuration for experimental native Chat Completions semantic routing.
///
/// Place `semantic_route` after authentication and `model_to_header`, before
/// `intelligent_route`, then place `semantic_route_commit` after routing. The
/// complete example at
/// [`semantic-route-test.yaml`](../../../examples/configs/semantic-route-test.yaml)
/// uses synthetic credentials and static subject policy for tests only.
struct SemanticRouteConfig {
    /// Request-body model alias that opts into semantic selection.
    alias: String,
    /// Trusted bundle profile selected by gateway configuration.
    profile: String,
    /// Effective model catalog revision known to this gateway.
    catalog_revision: String,
    /// Immutable bundle revision required from the service.
    bundle_revision: String,
    /// Exact lowercase SHA-256 bundle identity required from the service.
    bundle_digest: String,
    /// Trusted operator preference profile.
    preference: String,
    /// Models present in this profile, copied from the pinned catalog.
    profile_models: Vec<String>,
    /// Gateway-side hard capabilities for the profile catalog. Missing facts
    /// remain unknown and cannot satisfy a request requirement.
    model_capabilities: BTreeMap<String, ModelCapabilities>,
    /// Header shared by model_to_header and intelligent_route. The selected
    /// model replaces the alias here before the request reaches its backend.
    #[serde(default = "default_model_header")]
    model_header: String,
    /// Top-level cluster containing the decision service.
    classifier_cluster: String,
    /// Test policy mapping verified subjects to already-authorized models.
    authorized_models: BTreeMap<String, Vec<String>>,
    /// Verified subjects allowed to disclose latest-user text to the service.
    disclosure_subjects: Vec<String>,
    /// Optional fallback, used only when it remains in the request's eligible model set.
    #[serde(default)]
    fallback_model: Option<String>,
    /// Per-call decision deadline in milliseconds.
    #[serde(default = "default_timeout_ms")]
    timeout_ms: u64,
    /// Environment variable containing the service bearer token.
    #[serde(default = "default_token_env")]
    token_env: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
/// Gateway-side hard capabilities used to exclude incompatible models.
struct ModelCapabilities {
    /// Modalities the model is known to support; unknown values do not satisfy a requirement.
    #[serde(default)]
    modalities: Option<Vec<Modality>>,
    /// Whether tool calling is supported; unknown does not satisfy a tool requirement.
    #[serde(default)]
    tools: Option<bool>,
    /// Whether structured output is supported; unknown does not satisfy a schema requirement.
    #[serde(default)]
    structured_output: Option<bool>,
    /// Maximum supported context size, including the input and explicit output-token limits.
    #[serde(default)]
    context_window_tokens: Option<u32>,
}

fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

fn default_token_env() -> String {
    "SEMANTIC_ROUTER_TOKEN".to_owned()
}

fn default_model_header() -> String {
    "X-Model".to_owned()
}

/// Praxis-native adapter for the standalone semantic decision service.
///
/// For `model: auto`, this experimental filter reads a buffered native Chat
/// Completions request after authentication, checks disclosure permission and
/// hard model capabilities, then sends the permitted text to the configured
/// decision service. `authorized_models` and `disclosure_subjects` are static
/// operator policy inputs; they are not a production model-entitlement
/// integration.
pub struct SemanticRouteFilter {
    alias: String,
    profile: String,
    catalog_revision: String,
    bundle_revision: String,
    bundle_digest: String,
    preference: String,
    profile_models: BTreeSet<String>,
    model_capabilities: BTreeMap<String, ModelCapabilities>,
    model_header: HeaderName,
    fallback_model: Option<String>,
    authorized_models: BTreeMap<String, Vec<String>>,
    disclosure_subjects: BTreeSet<String>,
    timeout: Duration,
    service_token: Zeroizing<String>,
    client: SubRequestClient,
    outbound: Arc<praxis_filter::FilterPipeline>,
}

impl SemanticRouteFilter {
    /// Build the filter and bind a single-cluster outbound callout pipeline.
    ///
    /// The classifier target comes from a top-level cluster, so TLS, address
    /// policy, and configured outbound filters remain owned by Praxis.
    pub fn from_config_with_binding(
        config: &serde_yaml::Value,
        binding: &ChainBindingContext<'_>,
        client: SubRequestClient,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: SemanticRouteConfig = parse_filter_config("semantic_route", config)?;
        validate_config(&cfg)?;
        let model_header = HeaderName::from_bytes(cfg.model_header.as_bytes())
            .map_err(|_| FilterError::from(format!("{FILTER_NAME}: invalid model_header")))?;
        let token = env::var(&cfg.token_env)
            .map_err(|_| FilterError::from(format!("{FILTER_NAME}: decision-service token is not configured")))?;
        if token.len() < 24 {
            return Err(format!("{FILTER_NAME}: decision-service token must contain at least 24 bytes").into());
        }
        let chain = classifier_chain(&cfg.classifier_cluster)?;
        let outbound = Arc::new(binding.bind_chain(&chain).map_err(|_| {
            FilterError::from(format!(
                "{FILTER_NAME}: classifier cluster '{}' could not be bound",
                cfg.classifier_cluster
            ))
        })?);

        Ok(Box::new(Self {
            alias: cfg.alias,
            profile: cfg.profile,
            catalog_revision: cfg.catalog_revision,
            bundle_revision: cfg.bundle_revision,
            bundle_digest: cfg.bundle_digest,
            preference: cfg.preference,
            profile_models: cfg.profile_models.into_iter().collect(),
            model_capabilities: cfg.model_capabilities,
            model_header,
            fallback_model: cfg.fallback_model,
            authorized_models: cfg.authorized_models,
            disclosure_subjects: cfg.disclosure_subjects.into_iter().collect(),
            timeout: Duration::from_millis(cfg.timeout_ms),
            service_token: Zeroizing::new(token),
            client,
            outbound,
        }))
    }

    async fn resolve_auto(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body_len: usize,
        parsed: ParsedChat,
    ) -> Result<FilterAction, FilterError> {
        let Some(identity) = ctx.extensions.get::<praxis_filter::AuthenticatedIdentity>() else {
            ctx.record_ai_metadata("semantic_route.outcome", "missing_auth");
            return Ok(reject(StatusCode::UNAUTHORIZED));
        };
        let subject = identity.subject_id();
        if !self.disclosure_subjects.contains(subject) {
            ctx.record_ai_metadata("semantic_route.outcome", "disclosure_denied");
            return Ok(reject(StatusCode::FORBIDDEN));
        }
        let Some(allowed_models) = self.authorized_models.get(subject) else {
            ctx.record_ai_metadata("semantic_route.outcome", "no_eligible_models");
            return Ok(reject(StatusCode::FORBIDDEN));
        };
        if allowed_models.is_empty() {
            ctx.record_ai_metadata("semantic_route.outcome", "no_eligible_models");
            return Ok(reject(StatusCode::FORBIDDEN));
        }
        if allowed_models.len() > semantic_contract::MAX_ALLOWED_MODELS {
            ctx.record_ai_metadata("semantic_route.outcome", "invalid_policy");
            return Ok(reject(StatusCode::INTERNAL_SERVER_ERROR));
        }
        if ctx.extensions.get::<praxis_filter::IterationState>().is_some() {
            ctx.record_ai_metadata("semantic_route.outcome", "unsupported_chain");
            return Ok(reject(StatusCode::BAD_REQUEST));
        }
        if body_len > MAX_SEMANTIC_REQUEST_BODY_BYTES {
            ctx.record_ai_metadata("semantic_route.outcome", "request_too_large");
            return Ok(reject(StatusCode::PAYLOAD_TOO_LARGE));
        }
        let eligible_models = eligible_models(
            allowed_models,
            &self.profile_models,
            &self.model_capabilities,
            &parsed.requirements,
        );
        if eligible_models.is_empty() {
            ctx.record_ai_metadata("semantic_route.outcome", "no_eligible_models");
            return Ok(reject(StatusCode::FORBIDDEN));
        }

        let request_id = ctx.id_generator.generate(ctx.time_source).to_string();
        let budget_ms = u32::try_from(self.timeout.as_millis())
            .unwrap_or(10_000)
            .clamp(1, 10_000);
        let decision_request = DecisionRequest {
            api_version: API_VERSION.to_owned(),
            request_id: request_id.clone(),
            profile: self.profile.clone(),
            catalog_revision: self.catalog_revision.clone(),
            expected_bundle_revision: self.bundle_revision.clone(),
            expected_bundle_digest: self.bundle_digest.clone(),
            allowed_models: eligible_models.clone(),
            requirements: parsed.requirements,
            input: DecisionInput {
                text: parsed.classifier_text,
                truncated: parsed.classifier_truncated,
            },
            preference: self.preference.clone(),
            budget_ms,
        };
        if decision_request.validate().is_err() {
            ctx.record_ai_metadata("semantic_route.outcome", "invalid_request_facts");
            return Ok(reject(StatusCode::BAD_REQUEST));
        }
        let request_bytes = serde_json::to_vec(&decision_request)
            .map_err(|_| FilterError::from("semantic_route: could not encode decision request"))?;
        let request = match self.callout_request(request_bytes) {
            Ok(request) => request,
            Err(()) => {
                ctx.record_ai_metadata("semantic_route.outcome", "callout_configuration_error");
                return Ok(reject(StatusCode::BAD_GATEWAY));
            },
        };
        let client = ctx.subrequest_client.cloned().unwrap_or_else(|| self.client.clone());
        let downstream = SubrequestRuntime::new(
            ctx.client_addr,
            ctx.downstream_tls,
            ctx.peer_identity.clone(),
            ctx.request_start,
        );
        let executor =
            FilteredSubrequestExecutor::for_callout(client, downstream, 0, MAX_DECISION_RESPONSE_BYTES, self.timeout);
        let deadline = Instant::now() + self.timeout;
        let outcome = tokio::time::timeout_at(
            tokio::time::Instant::from_std(deadline),
            executor.run_classified(&self.outbound, &request, RequestExtensions::new(), deadline),
        )
        .await;
        let callout = match outcome {
            Err(_) => {
                return self.use_fallback(ctx, &eligible_models, StatusCode::GATEWAY_TIMEOUT, "timeout_fallback");
            },
            Ok(Err(_)) => {
                tracing::warn!("semantic_route classifier callout failed");
                ctx.record_ai_metadata("semantic_route.outcome", "callout_error");
                return Ok(reject(StatusCode::BAD_GATEWAY));
            },
            Ok(Ok(CalloutOutcome::ResponseTooLarge { .. })) => {
                ctx.record_ai_metadata("semantic_route.outcome", "invalid_response");
                return Ok(reject(StatusCode::BAD_GATEWAY));
            },
            Ok(Ok(CalloutOutcome::TransportFailure {
                failure: CalloutTransportFailure::DeadlineExceeded,
                ..
            })) => {
                return self.use_fallback(ctx, &eligible_models, StatusCode::GATEWAY_TIMEOUT, "timeout_fallback");
            },
            Ok(Ok(CalloutOutcome::TransportFailure { .. })) => {
                tracing::warn!("semantic_route classifier transport failed");
                ctx.record_ai_metadata("semantic_route.outcome", "callout_error");
                return Ok(reject(StatusCode::BAD_GATEWAY));
            },
            Ok(Ok(CalloutOutcome::Response(response))) => response,
            Ok(Ok(_)) => {
                ctx.record_ai_metadata("semantic_route.outcome", "invalid_callout_outcome");
                return Ok(reject(StatusCode::BAD_GATEWAY));
            },
        };
        let response = match callout {
            CalloutResponse::Buffered(response) => response,
            CalloutResponse::Streaming { .. } => {
                ctx.record_ai_metadata("semantic_route.outcome", "invalid_response_mode");
                return Ok(reject(StatusCode::BAD_GATEWAY));
            },
        };
        if response.status == StatusCode::OK.as_u16() {
            return match parse_decision_response(
                &response.body,
                &request_id,
                &self.bundle_revision,
                &self.bundle_digest,
                &self.catalog_revision,
                &eligible_models,
            ) {
                Ok(Some(model)) => {
                    self.publish_effective_model(ctx, model, true, self.alias.clone())?;
                    ctx.record_ai_metadata("semantic_route.outcome", "selected");
                    Ok(FilterAction::Continue)
                },
                Ok(None) => self.use_fallback(
                    ctx,
                    &eligible_models,
                    StatusCode::SERVICE_UNAVAILABLE,
                    "abstention_fallback",
                ),
                Err(ResponseFailure::RevisionMismatch) => {
                    ctx.record_ai_metadata("semantic_route.outcome", "revision_mismatch");
                    Ok(reject(StatusCode::CONFLICT))
                },
                Err(ResponseFailure::Invalid) => {
                    ctx.record_ai_metadata("semantic_route.outcome", "invalid_response");
                    Ok(reject(StatusCode::BAD_GATEWAY))
                },
            };
        }
        tracing::warn!(
            status = response.status,
            response_bytes = response.body.len(),
            "semantic_route classifier returned a non-success response"
        );
        match parse_service_error(response.status, &response.body, &request_id) {
            ServiceError::DeadlineExceeded => {
                self.use_fallback(ctx, &eligible_models, StatusCode::GATEWAY_TIMEOUT, "timeout_fallback")
            },
            ServiceError::RevisionMismatch => {
                ctx.record_ai_metadata("semantic_route.outcome", "revision_mismatch");
                Ok(reject(StatusCode::CONFLICT))
            },
            ServiceError::Overloaded => {
                ctx.record_ai_metadata("semantic_route.outcome", "service_overloaded");
                Ok(reject(StatusCode::SERVICE_UNAVAILABLE))
            },
            ServiceError::Invalid => {
                ctx.record_ai_metadata("semantic_route.outcome", "service_error");
                Ok(reject(StatusCode::BAD_GATEWAY))
            },
        }
    }

    fn callout_request(&self, body: Vec<u8>) -> Result<SubRequest, ()> {
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let authorization = Zeroizing::new(format!("Bearer {}", self.service_token.as_str()));
        let authorization = HeaderValue::from_str(&authorization).map_err(|_| ())?;
        headers.insert(header::AUTHORIZATION, authorization);
        Ok(SubRequest {
            method: Method::POST,
            uri: Uri::from_static("/v1/decisions"),
            headers,
            body: Bytes::from(body),
        })
    }

    fn publish_effective_model(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        logical_model: String,
        semantic: bool,
        requested_model: String,
    ) -> Result<(), FilterError> {
        let header_value = HeaderValue::from_str(&logical_model)
            .map_err(|_| FilterError::from("semantic_route: effective model is not a valid header value"))?;
        let mut promoted_headers = 0usize;
        for (name, value) in &mut ctx.extra_request_headers {
            if name.as_ref().eq_ignore_ascii_case(self.model_header.as_str()) {
                *value = logical_model.clone();
                promoted_headers = promoted_headers.saturating_add(1);
            }
        }
        if promoted_headers > 1 {
            return Err("semantic_route: model_to_header produced multiple model headers".into());
        }
        if promoted_headers == 0 {
            if let Some((_, value)) = ctx
                .request_headers_to_set
                .iter_mut()
                .find(|(name, _)| name == &self.model_header)
            {
                *value = header_value;
            } else {
                ctx.request_headers_to_set
                    .push((self.model_header.clone(), header_value));
            }
        }
        ctx.extensions.insert(EffectiveModel {
            logical_model,
            semantic,
            requested_model,
        });
        Ok(())
    }

    fn use_fallback(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        eligible_models: &[String],
        failure_status: StatusCode,
        outcome: &'static str,
    ) -> Result<FilterAction, FilterError> {
        let Some(model) = self
            .fallback_model
            .as_ref()
            .filter(|model| eligible_models.contains(model))
        else {
            ctx.record_ai_metadata(
                "semantic_route.outcome",
                if outcome == "abstention_fallback" {
                    "abstained"
                } else {
                    "timed_out"
                },
            );
            return Ok(reject(failure_status));
        };
        self.publish_effective_model(ctx, model.clone(), true, self.alias.clone())?;
        ctx.record_ai_metadata("semantic_route.outcome", outcome);
        Ok(FilterAction::Continue)
    }
}

#[async_trait]
impl HttpFilter for SemanticRouteFilter {
    fn name(&self) -> &'static str {
        "semantic_route"
    }

    fn visit_nested_pipelines(&mut self, visitor: &mut dyn FnMut(&mut praxis_filter::FilterPipeline)) {
        if let Some(pipeline) = Arc::get_mut(&mut self.outbound) {
            visitor(pipeline);
        } else {
            debug_assert!(
                false,
                "semantic-route classifier pipeline must be uniquely owned during configuration"
            );
        }
    }

    fn referenced_files(&self) -> Vec<std::path::PathBuf> {
        self.outbound.referenced_files()
    }

    fn apply_insecure_options(&self, options: &praxis_core::config::InsecureOptions) {
        self.outbound.apply_insecure_options(options);
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        let path = ctx.request.uri.path();
        let is_supported_chat = ctx.request.method == Method::POST && path == "/v1/chat/completions";
        let Some(body) = ctx.buffered_request_body.as_deref() else {
            if is_supported_chat {
                ctx.record_ai_metadata("semantic_route.outcome", "missing_body");
                return Ok(reject(StatusCode::BAD_REQUEST));
            }
            return Ok(FilterAction::Continue);
        };

        let model = match model_field::scan(body) {
            model_field::ModelScan::One(raw) => serde_json::from_str::<String>(raw.get()).ok(),
            model_field::ModelScan::Duplicate => {
                ctx.record_ai_metadata("semantic_route.outcome", "duplicate_model");
                return Ok(reject(StatusCode::BAD_REQUEST));
            },
            model_field::ModelScan::Invalid | model_field::ModelScan::Absent => None,
        };
        if !is_supported_chat {
            return if model.as_deref() == Some(self.alias.as_str()) {
                ctx.record_ai_metadata("semantic_route.outcome", "unsupported_operation");
                Ok(reject(StatusCode::BAD_REQUEST))
            } else {
                Ok(FilterAction::Continue)
            };
        }

        let content_type_is_json = has_single_json_content_type(&ctx.request.headers);
        if !content_type_is_json {
            ctx.record_ai_metadata("semantic_route.outcome", "unsupported_content_type");
            return if model.as_deref() == Some(self.alias.as_str()) {
                Ok(reject(StatusCode::UNSUPPORTED_MEDIA_TYPE))
            } else {
                Ok(FilterAction::Continue)
            };
        }
        if model.as_deref() == Some(self.alias.as_str()) && body.len() > MAX_SEMANTIC_REQUEST_BODY_BYTES {
            ctx.record_ai_metadata("semantic_route.outcome", "request_too_large");
            return Ok(reject(StatusCode::PAYLOAD_TOO_LARGE));
        }
        let Some(model) = model else {
            ctx.record_ai_metadata("semantic_route.outcome", "missing_model");
            return Ok(reject(StatusCode::BAD_REQUEST));
        };
        if model.is_empty() || model.len() > 256 || model.chars().any(char::is_control) {
            ctx.record_ai_metadata("semantic_route.outcome", "invalid_model");
            return Ok(reject(StatusCode::BAD_REQUEST));
        }
        let object = if model == self.alias {
            parse_unique_json_object(body)
        } else {
            model_field::parse_object(body).map_err(|_| StatusCode::BAD_REQUEST)
        };
        let object = match object {
            Ok(object) => object,
            Err(_) => {
                ctx.record_ai_metadata("semantic_route.outcome", "invalid_chat_body");
                return Ok(reject(StatusCode::BAD_REQUEST));
            },
        };
        if model != self.alias {
            let Some(identity) = ctx.extensions.get::<praxis_filter::AuthenticatedIdentity>() else {
                ctx.record_ai_metadata("semantic_route.outcome", "missing_auth");
                return Ok(reject(StatusCode::UNAUTHORIZED));
            };
            let Some(allowed_models) = self.authorized_models.get(identity.subject_id()) else {
                ctx.record_ai_metadata("semantic_route.outcome", "model_denied");
                return Ok(reject(StatusCode::FORBIDDEN));
            };
            if !allowed_models.contains(&model) {
                ctx.record_ai_metadata("semantic_route.outcome", "model_denied");
                return Ok(reject(StatusCode::FORBIDDEN));
            }
            self.publish_effective_model(ctx, model.clone(), false, model)?;
            ctx.record_ai_metadata("semantic_route.outcome", "explicit_bypass");
            return Ok(FilterAction::Continue);
        }
        let parsed = match parse_chat_request(&object, body.len()) {
            Ok(parsed) => parsed,
            Err(status) => {
                ctx.record_ai_metadata("semantic_route.outcome", "unsupported_operation");
                return Ok(reject(status));
            },
        };
        let body_len = body.len();
        self.resolve_auto(ctx, body_len, parsed).await
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer {
            // This filter must inspect the complete body to distinguish the
            // `auto` alias from explicit models. Inherit Praxis's configured
            // buffer ceiling so merely enabling semantic routing does not add
            // a smaller global size limit to explicit-model requests. The
            // stricter semantic request limit is applied only after the body
            // model is known to be the configured alias.
            max_bytes: Some(praxis_core::config::DEFAULT_MAX_BUFFER_BYTES),
        }
    }
}

fn has_single_json_content_type(headers: &HeaderMap) -> bool {
    let mut values = headers.get_all(header::CONTENT_TYPE).iter();
    let Some(value) = values.next() else {
        return false;
    };
    if values.next().is_some() {
        return false;
    }
    value.to_str().ok().is_some_and(|value| {
        value
            .split(';')
            .next()
            .is_some_and(|media| media.trim() == "application/json")
    })
}

struct ParsedChat {
    classifier_text: String,
    classifier_truncated: bool,
    requirements: Requirements,
}

fn eligible_models(
    entitled_models: &[String],
    profile_models: &BTreeSet<String>,
    capabilities: &BTreeMap<String, ModelCapabilities>,
    requirements: &Requirements,
) -> Vec<String> {
    let entitled = entitled_models.iter().map(String::as_str).collect::<BTreeSet<_>>();
    let Some(required_context) = requirements
        .input_tokens_upper_bound
        .checked_add(requirements.max_output_tokens)
    else {
        return Vec::new();
    };
    profile_models
        .iter()
        .filter(|model| entitled.contains(model.as_str()))
        .filter(|model| {
            capabilities
                .get(model.as_str())
                .is_some_and(|facts| supports_requirements(facts, requirements, required_context))
        })
        .cloned()
        .collect()
}

fn supports_requirements(facts: &ModelCapabilities, requirements: &Requirements, required_context: u32) -> bool {
    requirements.operation == Operation::OpenaiChatCompletionsCreate
        && facts
            .context_window_tokens
            .is_some_and(|window| window >= required_context)
        && facts.modalities.as_ref().is_some_and(|supported| {
            requirements
                .modalities
                .iter()
                .all(|required| supported.contains(required))
        })
        && (!requirements.tools || facts.tools == Some(true))
        && (!requirements.structured_output || facts.structured_output == Some(true))
}

enum UniqueJsonValue {
    Scalar(serde_json::Value),
    Array(Vec<UniqueJsonValue>),
    Object(BTreeMap<String, UniqueJsonValue>),
}

impl UniqueJsonValue {
    fn into_json(self) -> serde_json::Value {
        match self {
            Self::Scalar(value) => value,
            Self::Array(values) => serde_json::Value::Array(values.into_iter().map(Self::into_json).collect()),
            Self::Object(values) => serde_json::Value::Object(
                values
                    .into_iter()
                    .map(|(key, value)| (key, value.into_json()))
                    .collect(),
            ),
        }
    }
}

struct UniqueJsonVisitor;

impl<'de> Deserialize<'de> for UniqueJsonValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(UniqueJsonVisitor)
    }
}

impl<'de> Visitor<'de> for UniqueJsonVisitor {
    type Value = UniqueJsonValue;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("JSON with unique object keys")
    }

    fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
        Ok(UniqueJsonValue::Scalar(serde_json::Value::Bool(value)))
    }

    fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E> {
        Ok(UniqueJsonValue::Scalar(serde_json::Value::Number(value.into())))
    }

    fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E> {
        Ok(UniqueJsonValue::Scalar(serde_json::Value::Number(value.into())))
    }

    fn visit_f64<E>(self, value: f64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        serde_json::Number::from_f64(value)
            .map(serde_json::Value::Number)
            .map(UniqueJsonValue::Scalar)
            .ok_or_else(|| E::custom("non-finite JSON number"))
    }

    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E> {
        Ok(UniqueJsonValue::Scalar(serde_json::Value::String(value.to_owned())))
    }

    fn visit_string<E>(self, value: String) -> Result<Self::Value, E> {
        Ok(UniqueJsonValue::Scalar(serde_json::Value::String(value)))
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(UniqueJsonValue::Scalar(serde_json::Value::Null))
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(UniqueJsonValue::Scalar(serde_json::Value::Null))
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut values = Vec::new();
        while let Some(value) = sequence.next_element()? {
            values.push(value);
        }
        Ok(UniqueJsonValue::Array(values))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut values = BTreeMap::new();
        while let Some((key, value)) = map.next_entry::<String, UniqueJsonValue>()? {
            if values.insert(key, value).is_some() {
                return Err(A::Error::custom("duplicate JSON object key"));
            }
        }
        Ok(UniqueJsonValue::Object(values))
    }
}

fn parse_unique_json_object(body: &[u8]) -> Result<serde_json::Map<String, serde_json::Value>, StatusCode> {
    let value = serde_json::from_slice::<UniqueJsonValue>(body).map_err(|_| StatusCode::BAD_REQUEST)?;
    match value.into_json() {
        serde_json::Value::Object(object) => Ok(object),
        _ => Err(StatusCode::BAD_REQUEST),
    }
}

fn parse_chat_request(
    object: &serde_json::Map<String, serde_json::Value>,
    full_body_bytes: usize,
) -> Result<ParsedChat, StatusCode> {
    const SUPPORTED_FIELDS: &[&str] = &[
        "model",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "n",
        "stream",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
        "user",
        "tools",
        "tool_choice",
        "response_format",
        "seed",
    ];
    if object.keys().any(|key| !SUPPORTED_FIELDS.contains(&key.as_str())) {
        return Err(StatusCode::BAD_REQUEST);
    }
    if full_body_bytes > MAX_SEMANTIC_REQUEST_BODY_BYTES {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    let messages = object
        .get("messages")
        .and_then(serde_json::Value::as_array)
        .ok_or(StatusCode::BAD_REQUEST)?;
    if messages.is_empty() {
        return Err(StatusCode::BAD_REQUEST);
    }
    let mut latest_user_text = None;
    let mut requires_tools = object
        .get("tools")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|tools| !tools.is_empty());
    if object.get("tools").is_some_and(|tools| !tools.is_array()) {
        return Err(StatusCode::BAD_REQUEST);
    }
    if let Some(choice) = object.get("tool_choice") {
        match choice {
            serde_json::Value::String(value) if value == "none" => {},
            serde_json::Value::String(value) if matches!(value.as_str(), "auto" | "required") => {
                requires_tools = true;
            },
            serde_json::Value::Object(_) => requires_tools = true,
            _ => return Err(StatusCode::BAD_REQUEST),
        }
    }
    for message in messages {
        let message_object = message.as_object().ok_or(StatusCode::BAD_REQUEST)?;
        const SUPPORTED_MESSAGE_FIELDS: &[&str] = &["role", "content", "name", "tool_calls", "tool_call_id", "refusal"];
        if message_object
            .keys()
            .any(|key| !SUPPORTED_MESSAGE_FIELDS.contains(&key.as_str()))
        {
            return Err(StatusCode::BAD_REQUEST);
        }
        let role = message
            .get("role")
            .and_then(serde_json::Value::as_str)
            .ok_or(StatusCode::BAD_REQUEST)?;
        if !matches!(role, "system" | "developer" | "user" | "assistant" | "tool") {
            return Err(StatusCode::BAD_REQUEST);
        }
        if role == "tool" || message.get("tool_calls").is_some() {
            requires_tools = true;
        }
        if message.get("tool_calls").is_some_and(|calls| !calls.is_array()) {
            return Err(StatusCode::BAD_REQUEST);
        }
        let content = message.get("content").ok_or(StatusCode::BAD_REQUEST)?;
        let text = content.as_str().ok_or(StatusCode::BAD_REQUEST)?;
        if role == "user" && !text.trim().is_empty() {
            latest_user_text = Some(text);
        }
    }
    let latest_user_text = latest_user_text.ok_or(StatusCode::BAD_REQUEST)?;
    let structured_output = object
        .get("response_format")
        .map(parse_response_format)
        .transpose()?
        .unwrap_or(false);
    let first_output = object.get("max_completion_tokens");
    let legacy_output = object.get("max_tokens");
    if first_output.is_some() && legacy_output.is_some() {
        return Err(StatusCode::BAD_REQUEST);
    }
    let output_tokens = first_output
        .or(legacy_output)
        .map(|value| {
            value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or(StatusCode::BAD_REQUEST)
        })
        .transpose()?
        .ok_or(StatusCode::BAD_REQUEST)?;
    if output_tokens == 0 || output_tokens > 131_072 || full_body_bytes > 131_072 {
        return Err(StatusCode::BAD_REQUEST);
    }
    let input_tokens_upper_bound = u32::try_from(full_body_bytes).map_err(|_| StatusCode::BAD_REQUEST)?;
    if input_tokens_upper_bound
        .checked_add(output_tokens)
        .is_none_or(|total| total > 131_072)
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    let (classifier_text, text_truncated) = truncate_utf8_tail(latest_user_text, semantic_contract::MAX_TEXT_BYTES);
    Ok(ParsedChat {
        classifier_text,
        classifier_truncated: text_truncated || messages.len() > 1,
        requirements: Requirements {
            operation: Operation::OpenaiChatCompletionsCreate,
            modalities: vec![Modality::Text],
            tools: requires_tools,
            structured_output,
            input_tokens_upper_bound,
            max_output_tokens: output_tokens,
        },
    })
}

fn parse_response_format(value: &serde_json::Value) -> Result<bool, StatusCode> {
    let format = value.as_object().ok_or(StatusCode::BAD_REQUEST)?;
    let kind = format
        .get("type")
        .and_then(serde_json::Value::as_str)
        .ok_or(StatusCode::BAD_REQUEST)?;
    match kind {
        "text" | "json_object" if format.len() == 1 => Ok(kind == "json_object"),
        "json_schema" if format.len() == 2 => {
            let schema = format
                .get("json_schema")
                .and_then(serde_json::Value::as_object)
                .ok_or(StatusCode::BAD_REQUEST)?;
            let allowed = ["name", "description", "schema", "strict"];
            if schema.keys().any(|key| !allowed.contains(&key.as_str()))
                || schema.get("name").and_then(serde_json::Value::as_str).is_none()
                || schema.get("schema").and_then(serde_json::Value::as_object).is_none()
                || schema
                    .get("description")
                    .is_some_and(|description| !description.is_string())
                || schema.get("strict").is_some_and(|strict| !strict.is_boolean())
            {
                return Err(StatusCode::BAD_REQUEST);
            }
            Ok(true)
        },
        _ => Err(StatusCode::BAD_REQUEST),
    }
}

fn truncate_utf8_tail(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_owned(), false);
    }
    let target = text.len().saturating_sub(max_bytes);
    let start = text
        .char_indices()
        .find(|(index, _)| *index >= target)
        .map_or(text.len(), |(index, _)| index);
    (text[start..].to_owned(), true)
}

enum ResponseFailure {
    Invalid,
    RevisionMismatch,
}

fn parse_decision_response(
    body: &[u8],
    request_id: &str,
    bundle_revision: &str,
    bundle_digest: &str,
    catalog_revision: &str,
    allowed_models: &[String],
) -> Result<Option<String>, ResponseFailure> {
    let response: DecisionResponse = serde_json::from_slice(body).map_err(|_| ResponseFailure::Invalid)?;
    let (
        api_version,
        actual_request_id,
        actual_catalog_revision,
        actual_bundle_revision,
        actual_bundle_digest,
        alternatives,
        selection,
    ) = match &response {
        DecisionResponse::Selected {
            api_version,
            request_id,
            catalog_revision,
            bundle_revision,
            bundle_digest,
            alternatives,
            selection,
            ..
        } => (
            api_version,
            request_id,
            catalog_revision,
            bundle_revision,
            bundle_digest,
            alternatives,
            Some(selection),
        ),
        DecisionResponse::Abstained {
            api_version,
            request_id,
            catalog_revision,
            bundle_revision,
            bundle_digest,
            alternatives,
            reason_codes,
            ..
        } => {
            if reason_codes.is_empty() {
                return Err(ResponseFailure::Invalid);
            }
            (
                api_version,
                request_id,
                catalog_revision,
                bundle_revision,
                bundle_digest,
                alternatives,
                None,
            )
        },
    };
    if actual_bundle_revision != bundle_revision
        || actual_bundle_digest != bundle_digest
        || actual_catalog_revision != catalog_revision
    {
        return Err(ResponseFailure::RevisionMismatch);
    }
    if api_version != API_VERSION
        || actual_request_id != request_id
        || alternatives.len() > semantic_contract::MAX_ALTERNATIVES
        || alternatives.iter().any(|alternative| {
            !allowed_models.contains(&alternative.logical_model)
                || !valid_identifier(&alternative.route_id, 128)
                || !valid_score(alternative.score.value)
        })
    {
        return Err(ResponseFailure::Invalid);
    }
    let Some(selection) = selection else {
        return Ok(None);
    };
    if !allowed_models.contains(&selection.logical_model)
        || !valid_identifier(&selection.route_id, 128)
        || !valid_score(selection.score.value)
        || selection.reason_codes.is_empty()
    {
        return Err(ResponseFailure::Invalid);
    }
    Ok(Some(selection.logical_model.clone()))
}

fn valid_score(score: f64) -> bool {
    score.is_finite() && (-1.0..=1.0).contains(&score)
}

enum ServiceError {
    Invalid,
    RevisionMismatch,
    Overloaded,
    DeadlineExceeded,
}

fn parse_service_error(status: u16, body: &[u8], request_id: &str) -> ServiceError {
    let Ok(error) = serde_json::from_slice::<ErrorResponse>(body) else {
        return ServiceError::Invalid;
    };
    let has_matching_request_id = error.request_id.as_deref() == Some(request_id);
    if error.api_version != API_VERSION || error.request_id.as_deref().is_some_and(|id| id != request_id) {
        return ServiceError::Invalid;
    }
    match (status, error.code) {
        (409, ErrorCode::RevisionMismatch) if has_matching_request_id => ServiceError::RevisionMismatch,
        (429, ErrorCode::Overloaded) => ServiceError::Overloaded,
        (504, ErrorCode::DeadlineExceeded) if has_matching_request_id => ServiceError::DeadlineExceeded,
        _ => ServiceError::Invalid,
    }
}

fn reject(status: StatusCode) -> FilterAction {
    FilterAction::Reject(Rejection::status(status.as_u16()))
}

fn validate_config(cfg: &SemanticRouteConfig) -> Result<(), FilterError> {
    for (field, value) in [
        ("alias", cfg.alias.as_str()),
        ("profile", cfg.profile.as_str()),
        ("catalog_revision", cfg.catalog_revision.as_str()),
        ("bundle_revision", cfg.bundle_revision.as_str()),
        ("preference", cfg.preference.as_str()),
        ("classifier_cluster", cfg.classifier_cluster.as_str()),
    ] {
        if !valid_identifier(value, 256) {
            return Err(format!("{FILTER_NAME}: invalid {field}").into());
        }
    }
    if !valid_bundle_digest(&cfg.bundle_digest) {
        return Err(format!("{FILTER_NAME}: invalid bundle_digest").into());
    }
    HeaderName::from_bytes(cfg.model_header.as_bytes())
        .map_err(|_| FilterError::from(format!("{FILTER_NAME}: invalid model_header")))?;
    if cfg.timeout_ms == 0 || cfg.timeout_ms > 10_000 {
        return Err(format!("{FILTER_NAME}: timeout is invalid").into());
    }
    if cfg.authorized_models.len() > MAX_AUTHORIZED_SUBJECTS || cfg.disclosure_subjects.is_empty() {
        return Err(format!("{FILTER_NAME}: subject policy is empty or exceeds its limit").into());
    }
    if cfg.profile_models.is_empty()
        || cfg.profile_models.len() > semantic_contract::MAX_ALLOWED_MODELS
        || cfg.model_capabilities.is_empty()
        || cfg.model_capabilities.len() > semantic_contract::MAX_ALLOWED_MODELS
    {
        return Err(format!("{FILTER_NAME}: profile model catalog is empty or exceeds its limit").into());
    }
    let profile_models = cfg.profile_models.iter().collect::<BTreeSet<_>>();
    if profile_models.len() != cfg.profile_models.len()
        || cfg
            .profile_models
            .iter()
            .any(|model| !valid_identifier(model, 256) || !cfg.model_capabilities.contains_key(model))
        || cfg.model_capabilities.iter().any(|(model, facts)| {
            !valid_identifier(model, 256)
                || facts.context_window_tokens.is_some_and(|context| context == 0)
                || facts
                    .modalities
                    .as_ref()
                    .is_some_and(|modalities| modalities.iter().collect::<BTreeSet<_>>().len() != modalities.len())
        })
    {
        return Err(format!("{FILTER_NAME}: invalid profile model capability catalog").into());
    }
    for (subject, models) in &cfg.authorized_models {
        if !valid_identifier(subject, 128)
            || models.is_empty()
            || models.len() > semantic_contract::MAX_ALLOWED_MODELS
            || models
                .iter()
                .any(|model| !valid_identifier(model, 256) || model == &cfg.alias)
            || models.iter().collect::<BTreeSet<_>>().len() != models.len()
        {
            return Err(format!("{FILTER_NAME}: invalid authorized model policy").into());
        }
    }
    let disclosure_subjects = cfg.disclosure_subjects.iter().collect::<BTreeSet<_>>();
    if disclosure_subjects.len() != cfg.disclosure_subjects.len()
        || cfg
            .disclosure_subjects
            .iter()
            .any(|subject| !valid_identifier(subject, 128))
    {
        return Err(format!("{FILTER_NAME}: invalid disclosure subject policy").into());
    }
    if cfg
        .fallback_model
        .as_deref()
        .is_some_and(|model| !valid_identifier(model, 256) || model == cfg.alias)
    {
        return Err(format!("{FILTER_NAME}: invalid fallback model").into());
    }
    if cfg
        .fallback_model
        .as_ref()
        .is_some_and(|model| !profile_models.contains(model))
    {
        return Err(format!("{FILTER_NAME}: fallback model is outside the selected profile").into());
    }
    if cfg.token_env.is_empty()
        || cfg.token_env.len() > 128
        || !cfg.token_env.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(format!("{FILTER_NAME}: invalid token environment variable name").into());
    }
    Ok(())
}

fn classifier_chain(cluster: &str) -> Result<ChainRef, FilterError> {
    let value = serde_yaml::to_value(serde_json::json!([
        {
            "filter": "router",
            "routes": [{ "path_prefix": "/", "cluster": cluster }],
        },
        {
            "filter": "load_balancer",
            "clusters": [{ "name": cluster }],
        },
    ]))
    .map_err(|_| FilterError::from("semantic_route: could not encode classifier chain"))?;
    let filters = serde_yaml::from_value::<Vec<FilterEntry>>(value)
        .map_err(|_| FilterError::from("semantic_route: invalid classifier chain"))?;
    Ok(ChainRef::Inline {
        name: format!("semantic-route-callout-{cluster}"),
        filters,
    })
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::needless_raw_strings,
    clippy::needless_raw_string_hashes,
    reason = "tests"
)]
mod tests {
    use semantic_contract::{Alternative, ReasonCode, Score, ScoreKind, Selection};

    use super::*;

    #[test]
    fn truncation_keeps_a_valid_utf8_tail() {
        let text = format!("{}🙂tail", "x".repeat(32));
        let (truncated, did_truncate) = truncate_utf8_tail(&text, 8);
        assert!(did_truncate);
        assert!(truncated.len() <= 8);
        assert!(truncated.ends_with("🙂tail"));
    }

    #[test]
    fn config_rejects_alias_as_candidate_or_fallback() {
        let base = r#"
alias: auto
profile: auto
catalog_revision: catalog-v1
bundle_revision: bundle-v1
bundle_digest: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
preference: balanced
profile_models: [model-a]
model_capabilities:
  model-a:
    modalities: [text]
    tools: true
    structured_output: true
    context_window_tokens: 8192
classifier_cluster: classifier
authorized_models:
  user: [model-a]
disclosure_subjects: [user]
"#;
        let config: SemanticRouteConfig = serde_yaml::from_str(base).expect("config parses");
        assert!(validate_config(&config).is_ok());

        let alias_candidate = base.replace("[model-a]", "[auto]");
        let config: SemanticRouteConfig = serde_yaml::from_str(&alias_candidate).expect("config parses");
        assert!(validate_config(&config).is_err());

        let alias_fallback = format!("{base}fallback_model: auto\n");
        let config: SemanticRouteConfig = serde_yaml::from_str(&alias_fallback).expect("config parses");
        assert!(validate_config(&config).is_err());
    }

    #[test]
    fn content_type_requires_exactly_one_valid_json_header() {
        let mut headers = HeaderMap::new();
        assert!(!has_single_json_content_type(&headers));

        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json; charset=utf-8"),
        );
        assert!(has_single_json_content_type(&headers));

        headers.append(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
        assert!(!has_single_json_content_type(&headers));

        headers.clear();
        headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers.append(
            header::CONTENT_TYPE,
            HeaderValue::from_bytes(b"\xff").expect("header values accept opaque bytes"),
        );
        assert!(!has_single_json_content_type(&headers));
    }

    #[test]
    fn chat_facts_keep_full_context_separate_from_truncated_classifier_text() {
        let object = serde_json::from_str::<serde_json::Value>(
            r#"{"messages":[{"role":"system","content":"large system context"},{"role":"user","content":"latest question"}],"max_completion_tokens":128,"tools":[{}]}"#,
        )
        .expect("test JSON is valid");
        let object = object.as_object().expect("request root is an object");
        let parsed = parse_chat_request(object, 8192).expect("request facts are supported");
        assert_eq!(parsed.requirements.input_tokens_upper_bound, 8192);
        assert_eq!(parsed.requirements.max_output_tokens, 128);
        assert!(parsed.requirements.tools);
        assert!(parsed.classifier_truncated);
        assert_eq!(parsed.classifier_text, "latest question");
    }

    #[test]
    fn latest_empty_user_message_does_not_hide_the_latest_nonempty_text() {
        let object = serde_json::from_str::<serde_json::Value>(
            r#"{"messages":[{"role":"user","content":"earlier useful request"},{"role":"user","content":"   "}],"max_tokens":8}"#,
        )
        .expect("test JSON is valid");
        let object = object.as_object().expect("request root is an object");
        let parsed = parse_chat_request(object, 128).expect("request facts are supported");
        assert_eq!(parsed.classifier_text, "earlier useful request");
    }

    #[test]
    fn response_format_accepts_only_the_supported_shapes() {
        assert_eq!(parse_response_format(&serde_json::json!({ "type": "text" })), Ok(false));
        assert_eq!(
            parse_response_format(&serde_json::json!({ "type": "json_object" })),
            Ok(true)
        );
        assert_eq!(
            parse_response_format(&serde_json::json!({
                "type": "json_schema",
                "json_schema": { "name": "result", "schema": { "type": "object" } }
            })),
            Ok(true)
        );
        assert!(
            parse_response_format(&serde_json::json!({
                "type": "json_object",
                "vendor_extension": true
            }))
            .is_err()
        );
        assert!(
            parse_response_format(&serde_json::json!({
                "type": "json_schema",
                "json_schema": { "name": "result", "schema": { "type": "object" }, "other": true }
            }))
            .is_err()
        );
    }

    #[test]
    fn auto_requires_a_supported_explicit_output_limit() {
        for body in [
            r#"{"messages":[{"role":"user","content":"x"}]}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":0}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":131073}"#,
            r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":8,"max_completion_tokens":8}"#,
        ] {
            let object = parse_unique_json_object(body.as_bytes()).expect("body JSON is valid");
            assert_eq!(
                parse_chat_request(&object, body.len()).err(),
                Some(StatusCode::BAD_REQUEST),
                "{body}"
            );
        }
        let body = r#"{"messages":[{"role":"user","content":"x"}],"max_completion_tokens":8}"#;
        let object = parse_unique_json_object(body.as_bytes()).expect("body JSON is valid");
        let parsed = parse_chat_request(&object, body.len()).expect("explicit limit is accepted");
        assert_eq!(parsed.requirements.max_output_tokens, 8);
    }

    #[test]
    fn gateway_eligibility_intersects_entitlement_profile_capabilities_and_context() {
        let profile = BTreeSet::from(["small".to_owned(), "large".to_owned()]);
        let capabilities = BTreeMap::from([
            (
                "small".to_owned(),
                ModelCapabilities {
                    modalities: Some(vec![Modality::Text]),
                    tools: Some(false),
                    structured_output: Some(true),
                    context_window_tokens: Some(4096),
                },
            ),
            (
                "large".to_owned(),
                ModelCapabilities {
                    modalities: Some(vec![Modality::Text]),
                    tools: Some(true),
                    structured_output: Some(true),
                    context_window_tokens: Some(8192),
                },
            ),
        ]);
        let request = Requirements {
            operation: Operation::OpenaiChatCompletionsCreate,
            modalities: vec![Modality::Text],
            tools: true,
            structured_output: false,
            input_tokens_upper_bound: 4000,
            max_output_tokens: 128,
        };
        assert_eq!(
            eligible_models(
                &["small".to_owned(), "large".to_owned()],
                &profile,
                &capabilities,
                &request,
            ),
            vec!["large"]
        );
        assert!(eligible_models(&["outside-profile".to_owned()], &profile, &capabilities, &request).is_empty());

        let no_context = Requirements {
            input_tokens_upper_bound: 8192,
            max_output_tokens: 1,
            ..request
        };
        assert!(eligible_models(&["large".to_owned()], &profile, &capabilities, &no_context).is_empty());
    }

    #[test]
    fn auto_json_rejects_duplicate_capability_keys_and_unimplemented_extensions() {
        assert!(parse_unique_json_object(
            br#"{"model":"auto","tools":[],"tools":[{}],"messages":[{"role":"user","content":"x"}],"max_tokens":8}"#
        )
        .is_err());
        assert!(parse_unique_json_object(
            br#"{"model":"auto","tools":[],"messages":[{"role":"user","content":"x","content":"y"}],"max_tokens":8}"#
        )
        .is_err());

        for field in ["functions", "function_call", "parallel_tool_calls", "audio", "logprobs"] {
            let body = format!(
                r#"{{"model":"auto","messages":[{{"role":"user","content":"x"}}],"max_tokens":8,"{field}":false}}"#
            );
            let object = parse_unique_json_object(body.as_bytes()).expect("valid JSON");
            assert_eq!(
                parse_chat_request(&object, body.len()).err(),
                Some(StatusCode::BAD_REQUEST),
                "{field}"
            );
        }
    }

    #[test]
    fn duplicate_and_non_text_model_inputs_are_rejected() {
        let duplicate = br#"{"model":"auto","model":"explicit"}"#;
        assert!(matches!(
            model_field::scan(duplicate),
            model_field::ModelScan::Duplicate
        ));
        let object = serde_json::from_str::<serde_json::Value>(
            r#"{"messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}]}"#,
        )
        .expect("test JSON is valid");
        assert_eq!(
            parse_chat_request(object.as_object().expect("object"), 128).err(),
            Some(StatusCode::BAD_REQUEST)
        );
    }

    #[test]
    fn wrong_revision_and_unauthorized_model_results_are_rejected() {
        let bundle_digest = "a".repeat(64);
        let response = DecisionResponse::Selected {
            api_version: API_VERSION.to_owned(),
            request_id: "req-1".to_owned(),
            catalog_revision: "catalog-1".to_owned(),
            bundle_revision: "bundle-wrong".to_owned(),
            bundle_digest: bundle_digest.clone(),
            selection: Selection {
                route_id: "route".to_owned(),
                logical_model: "model-a".to_owned(),
                score: Score {
                    kind: ScoreKind::CosineSimilarity,
                    value: 0.7,
                },
                reason_codes: vec![ReasonCode::IntentMatch],
            },
            alternatives: vec![Alternative {
                route_id: "route-b".to_owned(),
                logical_model: "model-b".to_owned(),
                score: Score {
                    kind: ScoreKind::CosineSimilarity,
                    value: 0.2,
                },
            }],
            encoder_revision: "encoder-v1".to_owned(),
            input_truncated: false,
        };
        let body = serde_json::to_vec(&response).expect("test response serializes");
        assert!(matches!(
            parse_decision_response(
                &body,
                "req-1",
                "bundle-v1",
                &bundle_digest,
                "catalog-1",
                &["model-a".to_owned()]
            ),
            Err(ResponseFailure::RevisionMismatch)
        ));
        let response = DecisionResponse::Selected {
            api_version: API_VERSION.to_owned(),
            request_id: "req-1".to_owned(),
            catalog_revision: "catalog-1".to_owned(),
            bundle_revision: "bundle-v1".to_owned(),
            bundle_digest: bundle_digest.clone(),
            selection: Selection {
                route_id: "route".to_owned(),
                logical_model: "model-a".to_owned(),
                score: Score {
                    kind: ScoreKind::CosineSimilarity,
                    value: 0.7,
                },
                reason_codes: vec![ReasonCode::IntentMatch],
            },
            alternatives: vec![Alternative {
                route_id: "route-b".to_owned(),
                logical_model: "model-b".to_owned(),
                score: Score {
                    kind: ScoreKind::CosineSimilarity,
                    value: 0.2,
                },
            }],
            encoder_revision: "encoder-v1".to_owned(),
            input_truncated: false,
        };
        let body = serde_json::to_vec(&response).expect("test response serializes");
        assert!(matches!(
            parse_decision_response(
                &body,
                "req-1",
                "bundle-v1",
                &bundle_digest,
                "catalog-1",
                &["model-a".to_owned()]
            ),
            Err(ResponseFailure::Invalid)
        ));
    }

    #[test]
    fn only_typed_deadline_errors_are_eligible_for_timeout_fallback() {
        let body = serde_json::to_vec(&ErrorResponse {
            api_version: API_VERSION.to_owned(),
            code: ErrorCode::DeadlineExceeded,
            request_id: Some("req-1".to_owned()),
        })
        .expect("test error serializes");
        assert!(matches!(
            parse_service_error(504, &body, "req-1"),
            ServiceError::DeadlineExceeded
        ));
        assert!(matches!(
            parse_service_error(504, &body, "req-2"),
            ServiceError::Invalid
        ));
        let missing_id = serde_json::to_vec(&ErrorResponse {
            api_version: API_VERSION.to_owned(),
            code: ErrorCode::DeadlineExceeded,
            request_id: None,
        })
        .expect("test error serializes");
        assert!(matches!(
            parse_service_error(504, &missing_id, "req-1"),
            ServiceError::Invalid
        ));
        assert!(matches!(
            parse_service_error(500, &body, "req-1"),
            ServiceError::Invalid
        ));
    }
}
