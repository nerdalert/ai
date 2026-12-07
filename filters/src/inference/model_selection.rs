// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Admin-controlled client-model intent, before model-aware policy and pool routing.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use async_trait::async_trait;
use bytes::Bytes;
use http::HeaderName;
use praxis_ai_apis::{RecordAiMetadata, json_body::replace_json_body, model_field, promotion::is_promotable_value};
use praxis_filter::{
    AuthenticatedIdentity, BodyAccess, BodyMode, BodyRequirement, FilterAction, FilterError, HttpFilter,
    HttpFilterContext, Rejection, SelectedUpstreamBodyOutcome, TrustedHeaderMutation, parse_filter_config,
};
use serde::{
    Deserialize,
    de::{self, MapAccess, SeqAccess, Visitor},
};
use serde_json::{Map, Value};

/// Metadata containing the effective public model, before backend name translation.
pub const EFFECTIVE_MODEL: &str = "model_selection.effective_model";
/// Maximum complete request-body size accepted by the auto-route listener.
const MAX_AUTO_BODY_BYTES: usize = 65_536;
/// Native Chat Completions fields accepted by the versioned auto-route profile.
const SUPPORTED_AUTO_REQUEST_FIELDS: &[&str] = &[
    "model",
    "messages",
    "max_tokens",
    "max_completion_tokens",
    "stream",
    "stream_options",
    "temperature",
    "top_p",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "user",
];
/// Labels expected from the pinned llm-d complexity taxonomy.
const CLASSIFIER_LABELS: [&str; 4] = ["SIMPLE", "MEDIUM", "COMPLEX", "REASONING"];

/// Typed, gateway-owned model identity consumed by `intelligent_route`.
#[derive(Clone, Debug)]
pub struct EffectiveModel(pub(crate) Arc<str>);

/// One ranked classifier label. The score is raw cosine similarity, not a
/// probability or calibrated confidence.
#[derive(Clone, Debug, PartialEq)]
pub struct RankedLabel {
    /// Label from the configured classifier taxonomy.
    pub label: String,
    /// Raw cosine similarity from the classifier, not a probability.
    pub score: f32,
}

/// Evidence result from the remote classifier; it contains no route or model.
#[derive(Clone, Debug, PartialEq)]
pub enum EvidenceOutcome {
    /// Ranked labels returned by the classifier.
    Ranked(Vec<RankedLabel>),
    /// The classifier declined to return a usable ranking.
    Abstain,
}

/// Classifier identity and ranked evidence after request, revision, and ranking checks.
///
/// The verified value is stored in request extensions so later policy and
/// observation filters can inspect every rank and raw score without treating a
/// classifier label as a route.
#[derive(Clone, Debug, PartialEq)]
pub struct SemanticEvidence {
    /// Gateway-generated request correlation ID echoed by the classifier.
    pub request_id: String,
    /// Configured classifier identity.
    pub classifier_id: String,
    /// Model artifact revision used for inference.
    pub model_revision: String,
    /// Tokenizer artifact revision used to encode the context.
    pub tokenizer_revision: String,
    /// Signal taxonomy revision used to produce labels.
    pub taxonomy_revision: String,
    /// Ranked evidence or an explicit abstention.
    pub outcome: EvidenceOutcome,
}

/// Failures that have different gateway policy: only timeout can use a timeout
/// fallback, while malformed or stale evidence is always rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassifierFailure {
    /// Local input validation failed before any text was disclosed.
    Preflight(PreflightFailure),
    /// The classifier did not respond before its deadline.
    Timeout,
    /// The classifier refused work because its admission limit was reached.
    Overloaded,
    /// The classifier could not serve the request.
    Unavailable,
    /// The response did not match the protocol or expected request.
    InvalidResponse,
}

/// Input validation failures detected before the prompt is disclosed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreflightFailure {
    /// The serialized history exceeds the configured byte limit.
    TooManyBytes,
    /// The tokenizer reports more IDs than the configured model accepts.
    TooManyTokens,
    /// The tokenizer could not encode the complete history.
    InvalidTokenizer,
    /// The deadline expired before history validation completed.
    DeadlineExceeded,
}

#[derive(Debug)]
/// Parsed state for one validated native auto-route request.
struct AutoRequest {
    /// Ordered, untruncated text projection sent to the classifier.
    context: String,
    /// Explicit output token limit committed to the selected backend.
    output_tokens: u32,
    /// Client-supplied model, retained for audit metadata and listener policy.
    original_model: Option<String>,
}

/// Body and model state waiting for the selected-upstream commit hook.
struct PendingAutoCommit {
    /// Original bytes that will be parsed and rewritten at commit time.
    original_body: Bytes,
    /// Gateway-authorized logical model selected for this request.
    effective_model: String,
}

/// Explicit client model retained until the regular request phase.
struct PendingRespectModel {
    /// Validated model name from the request body.
    model: String,
}

/// Outcome of the evidence call before gateway model policy is applied.
enum ClassifierResult {
    /// Validated, correlated classifier evidence.
    Evidence(SemanticEvidence),
    /// Local classifier deadline expired and policy permits fallback.
    TimeoutFallback,
}

/// Administrator-selected model intent; never inferred from request contents.
#[derive(Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum SelectionMode {
    /// Preserve explicit client intent without invoking semantic selection.
    #[default]
    RespectClient,
    /// Obtain an effective model from the platform selector.
    AutoRoute,
}

/// Configuration for the model intent boundary.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelSelectionConfig {
    /// `respect_client` (default) or `auto_route`. The AI server also requires
    /// `listeners[].automatic_model_selection: true` for any listener that uses `auto_route`.
    #[serde(default)]
    mode: SelectionMode,
    /// Trusted routing header. Defaults to `X-Gateway-Model-Name`.
    #[serde(default = "default_header")]
    header: String,
    /// Optional authenticated classifier and model-policy configuration.
    #[serde(default)]
    semantic: Option<SemanticPolicyConfig>,
}

/// Gateway-owned disclosure, eligibility, label mapping, and fallback policy.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SemanticPolicyConfig {
    /// Expected classifier identity and feature-specific transport settings.
    classifier: Option<SemanticClassifierConfig>,
    /// Subjects permitted to disclose every supported history role—system,
    /// developer, user, and assistant—to the configured classifier.
    #[serde(default)]
    disclosure_subjects: BTreeSet<String>,
    /// Per-subject logical model entitlement used as the hard eligible set.
    #[serde(default)]
    model_entitlements: BTreeMap<String, BTreeSet<String>>,
    /// Static pilot mapping from classifier complexity labels to logical models.
    #[serde(default)]
    label_to_model: BTreeMap<String, String>,
    /// Optional model used only for an explicitly enabled fallback outcome.
    fallback_model: Option<String>,
    /// Permit fallback after explicit abstention or a ranking below the score or margin threshold.
    #[serde(default)]
    fallback_on_abstain: bool,
    /// Permit fallback only when the gateway's local deadline timer wins.
    /// Received remote `CANCELLED` or `DEADLINE_EXCEEDED` statuses never qualify.
    #[serde(default)]
    fallback_on_timeout: bool,
    /// Minimum cosine score. This is a routing policy threshold, not confidence.
    min_score: Option<f32>,
    /// Minimum cosine difference between the first two labels.
    min_margin: Option<f32>,
    /// Largest output limit the statically configured pilot destinations accept.
    max_output_tokens: u32,
}

#[derive(Clone, Debug)]
/// Normalized startup policy used after the YAML fields have been validated.
struct ValidatedSemanticPolicy {
    /// Subjects allowed to disclose the supported transcript roles.
    disclosure_subjects: BTreeSet<String>,
    /// Logical models the subject is authorized to use.
    model_entitlements: BTreeMap<String, BTreeSet<String>>,
    /// Mapping from classifier labels to logical model IDs.
    label_to_model: BTreeMap<String, String>,
    /// Optional model used by an enabled fallback policy.
    fallback_model: Option<String>,
    /// Whether abstention or a low ranking may use fallback.
    fallback_on_abstain: bool,
    /// Whether a locally expired classifier request may use fallback.
    fallback_on_timeout: bool,
    /// Minimum accepted cosine score.
    min_score: f32,
    /// Minimum accepted cosine margin between the first two ranks.
    min_margin: f32,
    /// Largest output token limit accepted by this pilot.
    max_output_tokens: u32,
    /// Expected classifier identity.
    expected_classifier_id: String,
    /// Expected model artifact revision.
    expected_model_revision: String,
    /// Expected tokenizer artifact revision.
    expected_tokenizer_revision: String,
    /// Expected signal taxonomy revision.
    expected_taxonomy_revision: String,
}

/// Classifier protocol selected by the deployment.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ClassifierBackend {
    /// Standalone Praxis HTTP classifier.
    Native,
    /// Optional llm-d gRPC classifier.
    Llmd,
}

/// Classifier transport limits and exact artifact revisions accepted by the
/// gateway. This configuration remains parseable in feature-off builds so an
/// unsupported auto-route deployment fails during startup.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SemanticClassifierConfig {
    /// Backend override. A legacy explicit gRPC endpoint still selects llm-d.
    pub(crate) backend: Option<ClassifierBackend>,
    /// Internal gRPC endpoint approved by deployment policy.
    #[serde(default)]
    pub(crate) endpoint: String,
    /// Content digest reported by the native classifier.
    pub(crate) artifact_sha256: Option<String>,
    /// Environment variable containing the native service bearer token.
    pub(crate) token_env: Option<String>,
    /// Per-call timeout in milliseconds.
    pub(crate) timeout_ms: u64,
    /// Maximum concurrent classifier calls.
    pub(crate) max_concurrent_requests: usize,
    /// Maximum encoded classifier request size in bytes.
    pub(crate) max_request_bytes: usize,
    /// Maximum decoded classifier response size in bytes.
    pub(crate) max_response_bytes: usize,
    /// Local tokenizer artifact path.
    pub(crate) tokenizer_path: String,
    /// Expected SHA-256 of the tokenizer file.
    pub(crate) tokenizer_sha256: String,
    /// Maximum number of tokenizer IDs accepted without truncation.
    pub(crate) max_input_tokens: usize,
    /// Expected classifier identity.
    pub(crate) classifier_id: String,
    /// Expected model artifact revision.
    pub(crate) model_revision: String,
    /// Expected tokenizer artifact revision.
    pub(crate) tokenizer_revision: String,
    /// Expected taxonomy revision.
    pub(crate) taxonomy_revision: String,
}

impl SemanticClassifierConfig {
    /// Preserve the meaning of an explicitly configured legacy gRPC URL.
    fn backend(&self) -> ClassifierBackend {
        self.backend.unwrap_or(if self.endpoint.is_empty() {
            ClassifierBackend::Native
        } else {
            ClassifierBackend::Llmd
        })
    }
}

/// Default BBR model stamp shared with the pool router.
fn default_header() -> String {
    "X-Gateway-Model-Name".to_owned()
}

/// Evidence-only classifier transport. Implementations never choose a model,
/// cluster, or fallback. The gateway checks identity and disclosure first, and
/// owns evidence-to-model policy and final body commitment.
#[async_trait]
pub trait SemanticModelSelector: Send + Sync {
    /// Admit, preflight, and classify under one deadline; return versioned
    /// evidence only. The gateway applies all model policy.
    async fn classify(&self, request_id: &str, context: &str) -> Result<SemanticEvidence, ClassifierFailure>;

    /// Classify using the active filter's configured outbound chain when needed.
    async fn classify_with_outbound(
        &self,
        request_id: &str,
        context: &str,
        _outbound: Option<praxis_filter::OutboundHttpClient>,
    ) -> Result<SemanticEvidence, ClassifierFailure> {
        self.classify(request_id, context).await
    }
}

/// Applies explicit-model or experimental automatic routing intent.
///
/// `respect_client` requires a nonempty, header-safe model, preserves body
/// bytes, and never classifies. It still requests a complete request-body
/// buffer, so omit this filter from an ordinary listener that must keep its
/// existing request path. The fail-closed model router validates catalog
/// membership. `auto_route` is enabled only when the listener also sets
/// `automatic_model_selection: true`; it accepts only `POST
/// /v1/chat/completions` and requires authentication, disclosure permission,
/// eligible models, and a configured evidence source. A valid supplied model
/// can be replaced by policy; a missing model is accepted, while malformed
/// values and `model: auto` are rejected. The gateway maps validated evidence
/// to a logical model; the evidence source never chooses a route or fallback.
///
/// Auto-route requires a dedicated listener with
/// `automatic_model_selection: true` and exactly
/// `basic_auth -> model_selection ->
/// intelligent_route -> load_balancer`, validated by the AI server. Body hooks
/// must run in the main chain, not a conditional branch. The filter commits the
/// selected body model only after the router selects the matching candidate.
/// Response bodies, including SSE, are untouched. The configured response
/// header exposes the effective public model.
///
/// Unlike `model_to_header` (permissive field promotion) and `model_rewrite`
/// (static aliases/defaults), this filter owns the decision to invoke semantic
/// selection. Do not run another writer of the same routing header after it.
///
/// # YAML configuration
///
/// ```yaml
/// filter: model_selection
/// mode: respect_client # optional; auto_route also requires the listener opt-in
/// header: X-Gateway-Model-Name # optional; match the downstream model router
/// # Build the server with --features semantic-classifier for the gRPC client.
/// ```
pub struct ModelSelectionFilter {
    /// Immutable administrative policy for this pipeline snapshot.
    mode: SelectionMode,
    /// Single owned routing identity carrier.
    header: HeaderName,
    /// Shared implementation supplied by the semantic-routing integration.
    selector: Option<Arc<dyn SemanticModelSelector>>,
    /// Whether this selector uses the Core-bound HTTP chain.
    native_outbound: bool,
    /// Gateway-owned policy for the optional auto-route path.
    semantic_policy: Option<ValidatedSemanticPolicy>,
}

impl ModelSelectionFilter {
    /// Build from YAML without a semantic selector (respect mode works standalone).
    ///
    /// # Errors
    /// Returns an error for unknown fields/modes or an unsafe promotion header.
    ///
    /// ```
    /// use praxis_ai_filters::ModelSelectionFilter;
    /// let filter = ModelSelectionFilter::from_config(&serde_yaml::Value::Null)?;
    /// assert_eq!(filter.name(), "model_selection");
    /// # Ok::<(), praxis_filter::FilterError>(())
    /// ```
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        Self::build(config, None)
    }

    /// Build with an injected evidence source; respect mode never calls it.
    ///
    /// The production feature-gated path is configured under `semantic.classifier`.
    /// This constructor is useful for deterministic tests and alternate evidence
    /// transports; model mapping, eligibility, fallback, and body commitment
    /// remain owned by this filter.
    ///
    /// # Errors
    /// Returns an error for unknown fields/modes or an unsafe promotion header.
    pub fn from_config_with_selector(
        config: &serde_yaml::Value,
        selector: Arc<dyn SemanticModelSelector>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        Self::build(config, Some(selector))
    }

    /// Validate the configuration once, rather than on the request path.
    #[expect(
        clippy::too_many_lines,
        reason = "startup validates one complete mode and classifier configuration before construction"
    )]
    fn build(
        config: &serde_yaml::Value,
        selector: Option<Arc<dyn SemanticModelSelector>>,
    ) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: ModelSelectionConfig = parse_filter_config("model_selection", config)?;
        if cfg.mode == SelectionMode::RespectClient && cfg.semantic.is_some() {
            return Err(
                "model_selection: semantic classifier settings require mode: auto_route; respect_client does not load a classifier".into(),
            );
        }
        #[cfg(not(feature = "semantic-classifier"))]
        if cfg.mode == SelectionMode::AutoRoute
            && selector.is_none()
            && cfg
                .semantic
                .as_ref()
                .and_then(|policy| policy.classifier.as_ref())
                .is_none()
        {
            return Err(
                "model_selection: mode: auto_route requires the semantic-classifier feature when no classifier is configured".into(),
            );
        }
        let header =
            praxis_ai_apis::promotion::parse_dedicated_promotion_header("model_selection", "header", &cfg.header, &[])?;
        let semantic_policy = cfg.semantic.as_ref().map(validate_semantic_policy).transpose()?;
        let classifier = cfg.semantic.and_then(|policy| policy.classifier);
        let native_outbound = selector.is_none()
            && classifier
                .as_ref()
                .is_some_and(|config| config.backend() == ClassifierBackend::Native);
        let configured_selector = if selector.is_some() {
            None
        } else {
            classifier.map(build_classifier).transpose()?
        };
        let selector = selector.or(configured_selector);
        Ok(Box::new(Self {
            mode: cfg.mode,
            header,
            selector,
            native_outbound,
            semantic_policy,
        }))
    }

    /// Resolve a complete authenticated request to a gateway-owned logical model.
    #[expect(
        clippy::too_many_lines,
        reason = "the method preserves the authorization, eligibility, evidence, and model-resolution order"
    )]
    async fn select_auto(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        request: &AutoRequest,
        subject: &str,
    ) -> Result<String, Rejection> {
        let policy = self
            .semantic_policy
            .as_ref()
            .ok_or_else(|| error(503, "semantic_unavailable", "Semantic model selection is unavailable."))?;
        let eligible = policy
            .model_entitlements
            .get(subject)
            .ok_or_else(|| error(403, "model_not_eligible", "No model is eligible for this subject."))?;
        if eligible.is_empty() {
            return Err(error(
                403,
                "model_not_eligible",
                "No model is eligible for this subject.",
            ));
        }
        if request.output_tokens > policy.max_output_tokens {
            return Err(error(
                400,
                "output_limit_exceeded",
                "The requested output limit exceeds the pilot policy.",
            ));
        }
        let Some(selector) = &self.selector else {
            return Err(error(
                503,
                "semantic_unavailable",
                "Semantic model selection is unavailable.",
            ));
        };
        let request_id = ctx.id_generator.generate(ctx.time_source);
        let result = Self::classify_request(
            selector,
            &request_id,
            request,
            policy,
            if self.native_outbound {
                ctx.outbound_http()
            } else {
                None
            },
        )
        .await?;
        let evidence = match result {
            ClassifierResult::Evidence(evidence) => evidence,
            ClassifierResult::TimeoutFallback => return use_fallback(policy, eligible),
        };
        ctx.extensions.insert(evidence.clone());
        record_evidence_metadata(ctx, &evidence);
        select_evidence_model(policy, eligible, &evidence)
    }

    /// Request evidence, map typed failures, and validate correlation and revisions.
    async fn classify_request(
        selector: &Arc<dyn SemanticModelSelector>,
        request_id: &str,
        request: &AutoRequest,
        policy: &ValidatedSemanticPolicy,
        outbound: Option<praxis_filter::OutboundHttpClient>,
    ) -> Result<ClassifierResult, Rejection> {
        let evidence = match selector
            .classify_with_outbound(request_id, &request.context, outbound)
            .await
        {
            Ok(evidence) => evidence,
            Err(ClassifierFailure::Timeout) if policy.fallback_on_timeout => {
                return Ok(ClassifierResult::TimeoutFallback);
            },
            Err(failure) => return Err(classifier_failure_rejection(failure)),
        };
        if evidence.request_id != request_id {
            return Err(error(
                502,
                "classifier_correlation_mismatch",
                "Semantic model selection returned evidence for a different request.",
            ));
        }
        if evidence.classifier_id != policy.expected_classifier_id
            || evidence.model_revision != policy.expected_model_revision
            || evidence.tokenizer_revision != policy.expected_tokenizer_revision
            || evidence.taxonomy_revision != policy.expected_taxonomy_revision
        {
            return Err(error(
                502,
                "classifier_revision_mismatch",
                "Semantic model selection returned an unexpected revision.",
            ));
        }
        validate_ranked_evidence(&evidence)?;
        Ok(ClassifierResult::Evidence(evidence))
    }

    /// Verify identity, disclosure permission, and hard model eligibility
    /// before parsing or tokenizing the supplied history.
    fn authorize_disclosure(&self, ctx: &HttpFilterContext<'_>) -> Result<String, Rejection> {
        let policy = self
            .semantic_policy
            .as_ref()
            .ok_or_else(|| error(503, "semantic_unavailable", "Semantic model selection is unavailable."))?;
        let identity = ctx.extensions.get::<AuthenticatedIdentity>().ok_or_else(|| {
            error(
                401,
                "authentication_required",
                "Authentication is required for automatic model selection.",
            )
        })?;
        let subject = identity.subject_id().to_owned();
        if !policy.disclosure_subjects.contains(&subject) {
            return Err(error(
                403,
                "classifier_disclosure_denied",
                "Prompt disclosure is not authorized.",
            ));
        }
        if policy.model_entitlements.get(&subject).is_none_or(BTreeSet::is_empty) {
            return Err(error(
                403,
                "model_not_eligible",
                "No model is eligible for this subject.",
            ));
        }
        Ok(subject)
    }

    /// Publish a single trusted model stamp and public identity for downstream readers.
    fn publish(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        model: String,
        original: Option<String>,
        stamp_header: bool,
    ) -> Result<(), FilterError> {
        if stamp_header {
            self.stamp(ctx, &model)?;
        }
        ctx.extensions.insert(EffectiveModel(Arc::from(model.as_str())));
        ctx.record_ai_metadata(EFFECTIVE_MODEL, model);
        if let Some(original) = original {
            ctx.record_ai_metadata("model_selection.original_model", original);
        }
        let mode = match self.mode {
            SelectionMode::RespectClient => "respect_client",
            SelectionMode::AutoRoute => "auto_route",
        };
        ctx.record_ai_metadata("model_selection.mode", mode);
        Ok(())
    }

    /// Use core's active mutation mechanism; mixing logs and queues drops mutations.
    fn stamp(&self, ctx: &mut HttpFilterContext<'_>, model: &str) -> Result<(), FilterError> {
        ctx.extra_request_headers
            .retain(|(name, _)| !name.eq_ignore_ascii_case(self.header.as_str()));
        ctx.request_headers_to_set.retain(|(name, _)| name != self.header);
        let value = model.parse()?;
        if ctx.pre_read_mutations.is_empty() {
            if !ctx.request_headers_to_remove.contains(&self.header) {
                ctx.request_headers_to_remove.push(self.header.clone());
            }
            ctx.request_headers_to_set.push((self.header.clone(), value));
        } else {
            ctx.pre_read_mutations
                .push(TrustedHeaderMutation::Set(self.header.clone(), value));
        }
        Ok(())
    }

    /// Preserve one explicit model and attach its trusted route stamp.
    fn process_respect_request(&self, ctx: &mut HttpFilterContext<'_>, raw: &[u8]) -> Result<(), Rejection> {
        let (model, stamp_header) = match ctx.extensions.get::<PendingRespectModel>() {
            Some(pending) => (pending.model.clone(), false),
            None => (
                parse_model_intent(raw)?
                    .ok_or_else(|| error(400, "missing_model", "Model is required in respect-client mode."))?,
                true,
            ),
        };
        self.publish(ctx, model.clone(), Some(model), stamp_header)
            .map_err(|_error| error(500, "model_selection_failed", "The model could not be committed."))
    }

    /// Validate and stamp the supplied model before the ordinary filter chain runs.
    fn process_respect_request_body(&self, ctx: &mut HttpFilterContext<'_>, raw: &[u8]) -> Result<(), Rejection> {
        let Some(model) = parse_model_intent(raw)? else {
            return Err(error(400, "missing_model", "Model is required in respect-client mode."));
        };
        self.stamp(ctx, &model)
            .map_err(|_error| error(500, "model_selection_failed", "The model could not be committed."))?;
        ctx.extensions.insert(PendingRespectModel { model });
        Ok(())
    }

    /// Authorize disclosure, classify, select, and save the body for commitment.
    async fn process_auto_request(&self, ctx: &mut HttpFilterContext<'_>, raw: Bytes) -> Result<(), Rejection> {
        let policy = self
            .semantic_policy
            .as_ref()
            .ok_or_else(|| error(503, "semantic_unavailable", "Semantic model selection is unavailable."))?;
        let subject = self.authorize_disclosure(ctx)?;
        let request = parse_auto_request(raw.as_ref(), policy.max_output_tokens)?;
        let model = self.select_auto(ctx, &request, &subject).await?;
        self.publish(ctx, model.clone(), request.original_model.clone(), true)
            .map_err(|_error| error(500, "model_selection_failed", "The model could not be committed."))?;
        ctx.extensions.insert(PendingAutoCommit {
            original_body: raw,
            effective_model: model,
        });
        Ok(())
    }
}

#[async_trait]
impl HttpFilter for ModelSelectionFilter {
    fn outbound_http_requirements(&self) -> Option<praxis_filter::OutboundHttpRequirements> {
        self.native_outbound
            .then(praxis_filter::OutboundHttpRequirements::default)
    }

    fn name(&self) -> &'static str {
        "model_selection"
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        if !is_chat_completions_request(ctx) {
            return Ok(unsupported_request_action(&self.mode));
        }
        let Some(raw) = ctx.buffered_request_body.as_ref().cloned() else {
            return Ok(FilterAction::Reject(missing_buffered_body_error()));
        };
        let selection = match self.mode {
            SelectionMode::RespectClient => self.process_respect_request(ctx, raw.as_ref()),
            SelectionMode::AutoRoute => self.process_auto_request(ctx, raw).await,
        };
        Ok(match selection {
            Ok(()) => FilterAction::Continue,
            Err(rejection) => FilterAction::Reject(rejection),
        })
    }

    async fn on_response(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        // Studio can show the effective public identity even when a provider
        // returns its own deployment name in response.model. SSE stays streaming.
        if let (Some(model), Some(response)) = (
            ctx.filter_metadata.get(EFFECTIVE_MODEL),
            ctx.response_header.as_deref_mut(),
        ) {
            response.headers.insert(self.header.clone(), model.parse()?);
            ctx.response_headers_modified = true;
        }
        Ok(FilterAction::Continue)
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadOnly(BodyRequirement::Required)
    }

    fn request_body_mode(&self) -> BodyMode {
        match self.mode {
            SelectionMode::RespectClient => BodyMode::StreamBuffer { max_bytes: None },
            SelectionMode::AutoRoute => BodyMode::StreamBuffer {
                max_bytes: Some(MAX_AUTO_BODY_BYTES),
            },
        }
    }

    fn selected_upstream_request_body_access(&self) -> BodyAccess {
        match self.mode {
            SelectionMode::RespectClient => BodyAccess::None,
            SelectionMode::AutoRoute => BodyAccess::ReadWrite(BodyRequirement::Required),
        }
    }

    fn needs_request_context(&self) -> bool {
        true
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if self.mode != SelectionMode::RespectClient || !end_of_stream || !is_chat_completions_request(ctx) {
            return Ok(FilterAction::Continue);
        }
        let Some(raw) = body.as_deref() else {
            return Ok(FilterAction::Reject(missing_buffered_body_error()));
        };
        Ok(match self.process_respect_request_body(ctx, raw) {
            Ok(()) => FilterAction::Continue,
            Err(rejection) => FilterAction::Reject(rejection),
        })
    }

    async fn on_selected_upstream_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<SelectedUpstreamBodyOutcome, FilterError> {
        commit_auto_request_body(ctx, body)
    }
}

/// Return whether an HTTP filter context represents the supported native operation.
fn is_chat_completions_request(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.request.method == http::Method::POST && ctx.request.uri.path() == "/v1/chat/completions"
}

/// Keep non-Chat requests unchanged in client-respect mode and reject them in auto mode.
fn unsupported_request_action(mode: &SelectionMode) -> FilterAction {
    match mode {
        SelectionMode::RespectClient => FilterAction::Continue,
        SelectionMode::AutoRoute => FilterAction::Reject(error(
            400,
            "unsupported_auto_operation",
            "Automatic model selection supports only Chat Completions on this listener.",
        )),
    }
}

/// Construct the rejection used when the filter runtime did not supply the complete body.
fn missing_buffered_body_error() -> Rejection {
    error(
        400,
        "invalid_request",
        "The complete request body is required for model selection.",
    )
}

/// Rewrite only the validated selected auto request after routing confirms its destination.
fn commit_auto_request_body(
    ctx: &HttpFilterContext<'_>,
    body: &mut Option<Bytes>,
) -> Result<SelectedUpstreamBodyOutcome, FilterError> {
    let Some(pending) = ctx.extensions.get::<PendingAutoCommit>() else {
        return Ok(SelectedUpstreamBodyOutcome::Continue);
    };
    if !auto_route_matches(ctx, &pending.effective_model) {
        return Ok(SelectedUpstreamBodyOutcome::Reject(error(
            502,
            "route_model_mismatch",
            "The selected route does not match the authorized effective model.",
        )));
    }
    let Some(current) = body.as_deref() else {
        return Ok(SelectedUpstreamBodyOutcome::Reject(error(
            400,
            "invalid_request",
            "The request body is missing.",
        )));
    };
    if current != pending.original_body.as_ref() {
        return Ok(SelectedUpstreamBodyOutcome::Reject(error(
            400,
            "request_changed_after_selection",
            "The request changed after model selection.",
        )));
    }
    // These exact bytes were parsed and validated before classification; the
    // equality check makes another model-field interpretation unnecessary.
    let mut object = parse_unique_object(current)
        .map_err(|_error| FilterError::from("model_selection: buffered request changed to invalid JSON"))?;
    object.insert("model".to_owned(), Value::String(pending.effective_model.clone()));
    replace_json_body(body, &Value::Object(object), "model_selection", "model")?;
    Ok(SelectedUpstreamBodyOutcome::Continue)
}

/// Check that the selected cluster and route metadata match the committed logical model.
fn auto_route_matches(ctx: &HttpFilterContext<'_>, model: &str) -> bool {
    ctx.cluster.is_some() && ctx.filter_metadata.get("intelligent_route.name") == Some(model)
}

/// Parse an explicit-model request with the shared duplicate-model guard.
fn parse_model_intent(raw: &[u8]) -> Result<Option<String>, Rejection> {
    let mut request = model_field::parse_object(raw).map_err(|err| match err {
        model_field::ParseError::DuplicateModel => error(400, "invalid_model", model_field::DUPLICATE_MODEL_MESSAGE),
        model_field::ParseError::Json(_) | model_field::ParseError::NotObject => {
            error(400, "invalid_request", "Expected a JSON object.")
        },
    })?;
    take_model(&mut request)
}

/// Strict ordered history serializer for the `chat-text-v1` auto-route profile.
fn parse_auto_request(raw: &[u8], max_output_tokens: u32) -> Result<AutoRequest, Rejection> {
    if raw.len() > MAX_AUTO_BODY_BYTES {
        return Err(error(
            413,
            "request_too_large",
            "The automatic routing request is too large.",
        ));
    }
    let mut object = parse_unique_object(raw)?;
    validate_supported_fields(&object)?;
    let original_model = take_model(&mut object)?;
    if original_model.as_deref() == Some("auto") {
        return Err(error(
            400,
            "unsupported_model_alias",
            "The model value 'auto' is not supported; automatic selection is enabled by the listener configuration.",
        ));
    }
    let output_tokens = take_output_limit(&mut object, max_output_tokens)?;
    validate_generation_fields(&object)?;
    let context = parse_history(&mut object)?;
    Ok(AutoRequest {
        context,
        output_tokens,
        original_model,
    })
}

/// Reject fields that are not implemented by `chat-text-v1`.
fn validate_supported_fields(object: &Map<String, Value>) -> Result<(), Rejection> {
    if object
        .keys()
        .any(|key| !SUPPORTED_AUTO_REQUEST_FIELDS.contains(&key.as_str()))
    {
        return Err(error(
            400,
            "unsupported_auto_request",
            "The automatic routing profile does not support one or more request fields.",
        ));
    }
    Ok(())
}

/// Remove and validate the one explicit output limit shared by policy and wire body.
fn take_output_limit(object: &mut Map<String, Value>, max_output_tokens: u32) -> Result<u32, Rejection> {
    let output_tokens = match (
        object.shift_remove("max_tokens"),
        object.shift_remove("max_completion_tokens"),
    ) {
        (Some(_), Some(_)) => {
            return Err(error(
                400,
                "invalid_output_limit",
                "Specify only one output token limit.",
            ));
        },
        (Some(value), None) | (None, Some(value)) => value.as_u64().filter(|value| *value > 0),
        (None, None) => None,
    }
    .and_then(|value| u32::try_from(value).ok())
    .ok_or_else(|| {
        error(
            400,
            "invalid_output_limit",
            "An explicit positive output token limit is required.",
        )
    })?;
    if output_tokens > max_output_tokens {
        return Err(error(
            400,
            "output_limit_exceeded",
            "The requested output limit exceeds the pilot policy.",
        ));
    }
    Ok(output_tokens)
}

/// Extract and serialize the complete ordered message history.
fn parse_history(object: &mut Map<String, Value>) -> Result<String, Rejection> {
    let messages = match object.shift_remove("messages") {
        Some(Value::Array(messages)) if !messages.is_empty() => messages,
        _ => {
            return Err(error(
                400,
                "incomplete_history",
                "A nonempty ordered messages array is required.",
            ));
        },
    };
    if messages.len() > 128 {
        return Err(error(
            413,
            "history_too_large",
            "The history contains too many messages.",
        ));
    }
    serialize_history(messages)
}

/// Encode each supported message without truncation or loss of role order.
#[expect(
    clippy::too_many_lines,
    reason = "one linear pass enforces transcript ordering and serializes each complete message"
)]
fn serialize_history(messages: Vec<Value>) -> Result<String, Rejection> {
    let mut context = String::from("chat-text-v1\n");
    let mut previous_role: Option<&str> = None;
    let mut seen_user = false;
    let mut final_user_nonempty = false;
    for message in messages {
        let (role, content) = parse_history_message(message)?;
        match role {
            "system" | "developer" if !seen_user => {},
            "system" | "developer" => {
                return Err(error(
                    400,
                    "unsupported_auto_history",
                    "System and developer messages must precede user history.",
                ));
            },
            "user"
                if previous_role.is_none()
                    || previous_role.is_some_and(|role| matches!(role, "system" | "developer"))
                    || previous_role == Some("assistant") =>
            {
                seen_user = true;
                final_user_nonempty = !content.trim().is_empty();
            },
            "assistant" if previous_role == Some("user") => {},
            "user" | "assistant" => {
                return Err(error(
                    400,
                    "incomplete_history",
                    "The history must preserve user and assistant turn order.",
                ));
            },
            _ => {
                return Err(error(
                    400,
                    "unsupported_auto_history",
                    "This message role is not supported by chat-text-v1.",
                ));
            },
        }
        context.push_str("role=");
        context.push_str(role);
        context.push_str("\ncontent_bytes=");
        context.push_str(&content.len().to_string());
        context.push_str("\ncontent_json=");
        context.push_str(
            &serde_json::to_string(&content)
                .map_err(|_error| error(400, "unsupported_auto_history", "Message content could not be encoded."))?,
        );
        context.push('\n');
        previous_role = Some(role);
    }
    if !seen_user || !final_user_nonempty || previous_role != Some("user") {
        return Err(error(
            400,
            "incomplete_history",
            "The supplied history must end with a nonempty user turn.",
        ));
    }
    Ok(context)
}

/// Parse one complete chat message and reject multimodal or extended shapes.
#[expect(
    clippy::too_many_lines,
    reason = "the parser validates message shape and role/content types as one boundary"
)]
fn parse_history_message(message: Value) -> Result<(&'static str, String), Rejection> {
    let Value::Object(mut message) = message else {
        return Err(error(
            400,
            "unsupported_auto_history",
            "Each history message must be an object.",
        ));
    };
    if message.len() != 2 || !message.contains_key("role") || !message.contains_key("content") {
        return Err(error(
            400,
            "unsupported_auto_history",
            "Messages must contain only role and string content.",
        ));
    }
    let role = message
        .shift_remove("role")
        .and_then(|value| value.as_str().map(str::to_owned))
        .ok_or_else(|| error(400, "unsupported_auto_history", "Message roles must be strings."))?;
    let role = match role.as_str() {
        "system" => "system",
        "developer" => "developer",
        "user" => "user",
        "assistant" => "assistant",
        _ => {
            return Err(error(
                400,
                "unsupported_auto_history",
                "This message role is not supported.",
            ));
        },
    };
    let content = message
        .shift_remove("content")
        .and_then(|value| value.as_str().map(str::to_owned))
        .ok_or_else(|| error(400, "unsupported_auto_history", "Message content must be a string."))?;
    Ok((role, content))
}

/// Validate types and supported combinations for native generation fields.
fn validate_generation_fields(object: &Map<String, Value>) -> Result<(), Rejection> {
    validate_numeric_fields(object)?;
    validate_user_field(object)?;
    validate_stop_field(object)?;
    validate_stream_fields(object)?;
    Ok(())
}

/// Validate numeric sampling fields and an optional integer seed.
fn validate_numeric_fields(object: &Map<String, Value>) -> Result<(), Rejection> {
    for key in ["temperature", "top_p", "presence_penalty", "frequency_penalty"] {
        if object.get(key).is_some_and(|value| !value.is_number()) {
            return Err(error(400, "invalid_request", "Generation parameters must be numeric."));
        }
    }
    if object.get("seed").is_some_and(|value| value.as_i64().is_none()) {
        return Err(error(400, "invalid_request", "Seed must be an integer."));
    }
    Ok(())
}

/// Validate an optional bounded user label.
fn validate_user_field(object: &Map<String, Value>) -> Result<(), Rejection> {
    if object
        .get("user")
        .is_some_and(|value| value.as_str().is_none_or(|value| value.len() > 256))
    {
        return Err(error(
            400,
            "invalid_request",
            "User must be a string of at most 256 bytes.",
        ));
    }
    Ok(())
}

/// Validate stop sequences without changing their values.
fn validate_stop_field(object: &Map<String, Value>) -> Result<(), Rejection> {
    if object.get("stop").is_some_and(|value| {
        !(value.is_string()
            || value
                .as_array()
                .is_some_and(|values| values.iter().all(Value::is_string)))
    }) {
        return Err(error(
            400,
            "invalid_request",
            "Stop must be a string or an array of strings.",
        ));
    }
    Ok(())
}

/// Accept only the one streaming option supported by the native chat profile.
fn validate_stream_fields(object: &Map<String, Value>) -> Result<(), Rejection> {
    if object.get("stream").is_some_and(|value| !value.is_boolean()) {
        return Err(error(400, "invalid_request", "Stream must be a boolean."));
    }
    if let Some(options) = object.get("stream_options") {
        let valid = object.get("stream").and_then(Value::as_bool) == Some(true)
            && options
                .as_object()
                .is_some_and(|fields| fields.len() == 1 && fields.get("include_usage").is_some_and(Value::is_boolean));
        if !valid {
            return Err(error(
                400,
                "unsupported_auto_request",
                "Only stream_options.include_usage is supported with streaming.",
            ));
        }
    }
    Ok(())
}

/// Remove and validate the optional client-supplied model identity.
fn take_model(object: &mut Map<String, Value>) -> Result<Option<String>, Rejection> {
    match object.shift_remove("model") {
        Some(Value::String(model)) if valid_model(&model) => Ok(Some(model)),
        None => Ok(None),
        Some(_) => Err(error(
            400,
            "invalid_model",
            "Model must be a nonempty, header-safe string of at most 256 bytes.",
        )),
    }
}

/// Parse a JSON object while rejecting duplicate keys before `serde_json` collapses them.
fn parse_unique_object(raw: &[u8]) -> Result<Map<String, Value>, Rejection> {
    let value = serde_json::from_slice::<UniqueJsonValue>(raw).map_err(|error_value| {
        if error_value.to_string().contains("duplicate object key \"model\"") {
            error(400, "invalid_model", model_field::DUPLICATE_MODEL_MESSAGE)
        } else {
            error(
                400,
                "invalid_request",
                "Expected a JSON object without duplicate fields.",
            )
        }
    })?;
    match value.into_value() {
        Value::Object(object) => Ok(object),
        _ => Err(error(400, "invalid_request", "Expected a JSON object.")),
    }
}

/// JSON value representation that preserves duplicate object keys until validation.
enum UniqueJsonValue {
    /// JSON null.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON number.
    Number(serde_json::Number),
    /// JSON string.
    String(String),
    /// Ordered JSON array.
    Array(Vec<Self>),
    /// Object entries retained in input order for duplicate detection.
    Object(Vec<(String, Self)>),
}

impl UniqueJsonValue {
    /// Convert a duplicate-checked value to `serde_json`'s regular representation.
    fn into_value(self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::Bool(value) => Value::Bool(value),
            Self::Number(value) => Value::Number(value),
            Self::String(value) => Value::String(value),
            Self::Array(values) => Value::Array(values.into_iter().map(Self::into_value).collect()),
            Self::Object(values) => Value::Object(
                values
                    .into_iter()
                    .map(|(key, value)| (key, value.into_value()))
                    .collect(),
            ),
        }
    }
}

/// Serde visitor that preserves object entries until duplicate-key checks finish.
struct UniqueVisitor;

impl<'de> Visitor<'de> for UniqueVisitor {
    type Value = UniqueJsonValue;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON value with unique object keys")
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(UniqueJsonValue::Null)
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(UniqueJsonValue::Null)
    }

    fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
        Ok(UniqueJsonValue::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
        Ok(UniqueJsonValue::Number(v.into()))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
        Ok(UniqueJsonValue::Number(v.into()))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        serde_json::Number::from_f64(v)
            .map(UniqueJsonValue::Number)
            .ok_or_else(|| E::custom("invalid floating-point value"))
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(UniqueJsonValue::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
        Ok(UniqueJsonValue::String(v))
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut values = Vec::new();
        while let Some(value) = seq.next_element()? {
            values.push(value);
        }
        Ok(UniqueJsonValue::Array(values))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut values = Vec::new();
        let mut keys = BTreeSet::new();
        while let Some((key, value)) = map.next_entry::<String, UniqueJsonValue>()? {
            if !keys.insert(key.clone()) {
                return Err(de::Error::custom(format!("duplicate object key {key:?}")));
            }
            values.push((key, value));
        }
        Ok(UniqueJsonValue::Object(values))
    }
}

impl<'de> Deserialize<'de> for UniqueJsonValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(UniqueVisitor)
    }
}

/// Validate every startup policy field before a listener can admit auto requests.
fn validate_semantic_policy(config: &SemanticPolicyConfig) -> Result<ValidatedSemanticPolicy, FilterError> {
    let classifier = validate_classifier_policy(config)?;
    validate_subject_policy(config)?;
    validate_label_mapping(config)?;
    let (min_score, min_margin) = validate_ranking_thresholds(config)?;
    validate_fallback_policy(config)?;

    Ok(ValidatedSemanticPolicy {
        disclosure_subjects: config.disclosure_subjects.clone(),
        model_entitlements: config.model_entitlements.clone(),
        label_to_model: config.label_to_model.clone(),
        fallback_model: config.fallback_model.clone(),
        fallback_on_abstain: config.fallback_on_abstain,
        fallback_on_timeout: config.fallback_on_timeout,
        min_score,
        min_margin,
        max_output_tokens: config.max_output_tokens,
        expected_classifier_id: classifier.classifier_id.clone(),
        expected_model_revision: classifier.model_revision.clone(),
        expected_tokenizer_revision: classifier.tokenizer_revision.clone(),
        expected_taxonomy_revision: classifier.taxonomy_revision.clone(),
    })
}

/// Build only the selected transport. No backend is an implicit error fallback.
fn build_classifier(config: SemanticClassifierConfig) -> Result<Arc<dyn SemanticModelSelector>, FilterError> {
    match config.backend() {
        ClassifierBackend::Native => {
            #[cfg(feature = "semantic-classifier-native")]
            {
                Ok(Arc::new(super::native_classifier::NativeClassifier::new(config)?))
            }
            #[cfg(not(feature = "semantic-classifier-native"))]
            {
                reject_disabled_classifier(config, "semantic-classifier-native")
            }
        },
        ClassifierBackend::Llmd => {
            #[cfg(feature = "semantic-classifier")]
            {
                Ok(Arc::new(super::semantic_classifier::GrpcSemanticClassifier::new(
                    config,
                )?))
            }
            #[cfg(not(feature = "semantic-classifier"))]
            {
                reject_disabled_classifier(config, "semantic-classifier")
            }
        },
    }
}

/// Report actionable startup errors even in builds without a classifier.
#[cfg(not(feature = "semantic-classifier"))]
fn reject_disabled_classifier(
    config: SemanticClassifierConfig,
    feature: &str,
) -> Result<Arc<dyn SemanticModelSelector>, FilterError> {
    #[cfg(not(feature = "semantic-classifier-native"))]
    drop((
        config.timeout_ms,
        config.max_concurrent_requests,
        config.max_request_bytes,
        config.max_response_bytes,
        config.tokenizer_path,
        config.tokenizer_sha256,
        config.max_input_tokens,
    ));
    #[cfg(feature = "semantic-classifier-native")]
    drop(config);
    Err(format!("model_selection: semantic.classifier requires the {feature} feature").into())
}

/// Validate the classifier identity and endpoint required by auto mode.
fn validate_classifier_policy(config: &SemanticPolicyConfig) -> Result<&SemanticClassifierConfig, FilterError> {
    let classifier = config
        .classifier
        .as_ref()
        .ok_or("model_selection.semantic.classifier is required for auto-route policy")?;
    for (name, value) in [
        ("classifier_id", &classifier.classifier_id),
        ("model_revision", &classifier.model_revision),
        ("tokenizer_revision", &classifier.tokenizer_revision),
        ("taxonomy_revision", &classifier.taxonomy_revision),
    ] {
        if value.trim().is_empty() || value.len() > 256 {
            return Err(format!("model_selection.semantic.classifier.{name} must be 1-256 nonblank bytes").into());
        }
    }
    match classifier.backend() {
        ClassifierBackend::Native if !classifier.endpoint.is_empty() => {
            return Err("model_selection: native classifier uses outbound_chain instead of endpoint".into());
        },
        ClassifierBackend::Native if classifier.artifact_sha256.is_none() || classifier.token_env.is_none() => {
            return Err("model_selection: native classifier requires artifact_sha256 and token_env".into());
        },
        ClassifierBackend::Llmd
            if classifier.endpoint.trim().is_empty()
                || classifier.artifact_sha256.is_some()
                || classifier.token_env.is_some() =>
        {
            return Err("model_selection: llmd classifier requires endpoint and accepts no native-only fields".into());
        },
        _ => {},
    }
    Ok(classifier)
}

/// Validate disclosure subjects and their model-entitlement map.
fn validate_subject_policy(config: &SemanticPolicyConfig) -> Result<(), FilterError> {
    if !(1..=32_768).contains(&config.max_output_tokens) {
        return Err("model_selection.semantic.max_output_tokens must be 1-32768".into());
    }
    if config
        .disclosure_subjects
        .iter()
        .any(|subject| subject.trim().is_empty() || subject.len() > 256)
    {
        return Err("model_selection.semantic.disclosure_subjects must contain 1-256 byte subject IDs".into());
    }
    for (subject, models) in &config.model_entitlements {
        if subject.trim().is_empty() || subject.len() > 256 || models.iter().any(|model| !valid_model(model)) {
            return Err("model_selection.semantic.model_entitlements contains an invalid subject or model ID".into());
        }
    }
    Ok(())
}

/// Require exactly one valid logical-model mapping for every classifier label.
fn validate_label_mapping(config: &SemanticPolicyConfig) -> Result<(), FilterError> {
    if config.label_to_model.len() != CLASSIFIER_LABELS.len()
        || CLASSIFIER_LABELS.iter().any(|label| {
            config
                .label_to_model
                .get(*label)
                .is_none_or(|model| !valid_model(model))
        })
    {
        return Err("model_selection.semantic.label_to_model must map SIMPLE, MEDIUM, COMPLEX, and REASONING".into());
    }
    Ok(())
}

/// Validate score and margin thresholds against raw cosine similarity.
fn validate_ranking_thresholds(config: &SemanticPolicyConfig) -> Result<(f32, f32), FilterError> {
    let min_score = config.min_score.unwrap_or(-1.0);
    let min_margin = config.min_margin.unwrap_or(0.0);
    if !min_score.is_finite() || !(-1.0..=1.0).contains(&min_score) {
        return Err("model_selection.semantic.min_score must be a finite cosine value from -1 to 1".into());
    }
    if !min_margin.is_finite() || !(0.0..=2.0).contains(&min_margin) {
        return Err("model_selection.semantic.min_margin must be a finite cosine difference from 0 to 2".into());
    }
    Ok((min_score, min_margin))
}

/// Ensure configured fallback is enabled deliberately and can be entitled.
fn validate_fallback_policy(config: &SemanticPolicyConfig) -> Result<(), FilterError> {
    if (config.fallback_on_abstain || config.fallback_on_timeout) && config.fallback_model.is_none() {
        return Err("model_selection.semantic fallback flags require fallback_model".into());
    }
    if let Some(fallback) = &config.fallback_model
        && (!valid_model(fallback)
            || !config
                .model_entitlements
                .values()
                .any(|models| models.contains(fallback)))
    {
        return Err(
            "model_selection.semantic.fallback_model must be entitled to at least one configured subject".into(),
        );
    }
    Ok(())
}

/// Return the configured fallback only when it remains in the subject's eligible set.
fn use_fallback(policy: &ValidatedSemanticPolicy, eligible: &BTreeSet<String>) -> Result<String, Rejection> {
    let Some(model) = &policy.fallback_model else {
        return Err(error(
            422,
            "semantic_abstain",
            "No fallback is configured for this classifier outcome.",
        ));
    };
    if !eligible.contains(model) {
        return Err(error(
            403,
            "fallback_not_eligible",
            "The configured fallback is not eligible for this subject.",
        ));
    }
    Ok(model.clone())
}

/// Convert a typed classifier failure to its client-safe gateway response.
fn classifier_failure_rejection(failure: ClassifierFailure) -> Rejection {
    match failure {
        ClassifierFailure::Preflight(PreflightFailure::TooManyBytes | PreflightFailure::TooManyTokens) => error(
            413,
            "history_too_large",
            "The supplied history exceeds the classifier input limit.",
        ),
        ClassifierFailure::Preflight(PreflightFailure::InvalidTokenizer) | ClassifierFailure::Unavailable => {
            error(503, "semantic_unavailable", "Semantic model selection is unavailable.")
        },
        ClassifierFailure::Preflight(PreflightFailure::DeadlineExceeded) => {
            error(504, "history_validation_timeout", "History validation timed out.")
        },
        ClassifierFailure::Timeout => error(504, "classifier_timeout", "Semantic model selection timed out."),
        ClassifierFailure::Overloaded => error(429, "classifier_overloaded", "Semantic model selection is busy."),
        ClassifierFailure::InvalidResponse => error(
            502,
            "invalid_classifier_response",
            "Semantic model selection returned invalid evidence.",
        ),
    }
}

/// Apply the gateway's threshold, label mapping, and hard entitlement policy.
fn select_evidence_model(
    policy: &ValidatedSemanticPolicy,
    eligible: &BTreeSet<String>,
    evidence: &SemanticEvidence,
) -> Result<String, Rejection> {
    match &evidence.outcome {
        EvidenceOutcome::Abstain if policy.fallback_on_abstain => use_fallback(policy, eligible),
        EvidenceOutcome::Abstain => Err(error(
            422,
            "semantic_abstain",
            "The classifier did not return a usable complexity signal.",
        )),
        EvidenceOutcome::Ranked(ranked) => select_ranked_model(policy, eligible, ranked),
    }
}

/// Apply score and margin thresholds before resolving an eligible model.
fn select_ranked_model(
    policy: &ValidatedSemanticPolicy,
    eligible: &BTreeSet<String>,
    ranked: &[RankedLabel],
) -> Result<String, Rejection> {
    let Some(first) = ranked.first() else {
        return Err(error(
            502,
            "invalid_classifier_response",
            "Semantic model selection returned no ranked evidence.",
        ));
    };
    let margin = ranked.get(1).map_or(2.0, |second| first.score - second.score);
    if first.score < policy.min_score || margin < policy.min_margin {
        return resolve_low_rank(policy, eligible);
    }
    let Some(model) = policy.label_to_model.get(&first.label) else {
        return Err(error(
            502,
            "invalid_classifier_response",
            "The classifier returned an unsupported label.",
        ));
    };
    if !eligible.contains(model) {
        return Err(error(
            403,
            "model_not_eligible",
            "The selected model is not eligible for this subject.",
        ));
    }
    Ok(model.clone())
}

/// Apply the configured low-score policy without authorizing an ineligible fallback.
fn resolve_low_rank(policy: &ValidatedSemanticPolicy, eligible: &BTreeSet<String>) -> Result<String, Rejection> {
    if policy.fallback_on_abstain {
        use_fallback(policy, eligible)
    } else {
        Err(error(
            422,
            "semantic_abstain",
            "The complexity signal is below the configured routing margin.",
        ))
    }
}

/// Reject stale, malformed, duplicated, or unordered classifier ranks.
fn validate_ranked_evidence(evidence: &SemanticEvidence) -> Result<(), Rejection> {
    let EvidenceOutcome::Ranked(ranked) = &evidence.outcome else {
        return Ok(());
    };
    if ranked.len() != CLASSIFIER_LABELS.len() {
        return Err(error(
            502,
            "invalid_classifier_response",
            "The classifier returned an incomplete rank list.",
        ));
    }
    let mut seen = BTreeSet::new();
    let mut previous = f32::INFINITY;
    for item in ranked {
        if !CLASSIFIER_LABELS.contains(&item.label.as_str())
            || !seen.insert(item.label.as_str())
            || !item.score.is_finite()
            || !(-1.0001..=1.0001).contains(&item.score)
            || item.score > previous
        {
            return Err(error(
                502,
                "invalid_classifier_response",
                "The classifier returned invalid ranked evidence.",
            ));
        }
        previous = item.score;
    }
    Ok(())
}

/// Record revision and outcome metadata without exposing transcript content.
fn record_evidence_metadata(ctx: &mut HttpFilterContext<'_>, evidence: &SemanticEvidence) {
    RecordAiMetadata::record_ai_metadata(ctx, "model_selection.classifier_id", evidence.classifier_id.clone());
    RecordAiMetadata::record_ai_metadata(ctx, "model_selection.model_revision", evidence.model_revision.clone());
    RecordAiMetadata::record_ai_metadata(
        ctx,
        "model_selection.tokenizer_revision",
        evidence.tokenizer_revision.clone(),
    );
    RecordAiMetadata::record_ai_metadata(
        ctx,
        "model_selection.taxonomy_revision",
        evidence.taxonomy_revision.clone(),
    );
    let outcome = match evidence.outcome {
        EvidenceOutcome::Ranked(_) => "ranked",
        EvidenceOutcome::Abstain => "abstain",
    };
    RecordAiMetadata::record_ai_metadata(ctx, "model_selection.classifier_outcome", outcome);
}

/// Reject unsafe header bytes and unbounded identity values before promotion.
fn valid_model(model: &str) -> bool {
    !model.trim().is_empty() && model.trim() == model && is_promotable_value(model)
}

/// Client-safe pre-stream OpenAI error envelope; never includes request content.
fn error(status: u16, code: &str, message: &str) -> Rejection {
    let error_type = if status == 400 {
        "invalid_request_error"
    } else {
        "server_error"
    };
    Rejection::status(status)
        .with_header("content-type", "application/json")
        .with_body(Bytes::from(
            serde_json::json!({"error": {"message": message, "type": error_type, "param": null, "code": code}})
                .to_string(),
        ))
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "test assertion conveniences")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    clippy::print_stdout,
    reason = "scenario tests keep request lifecycle assertions and raw evaluation output together"
)]
mod tests;
