// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Applies the trusted request profile selected by `intelligent_route`.
//!
//! The public model remains in the request through policy evaluation and
//! provider selection. After selection, this filter applies that selected
//! provider's OpenAI-compatible path and target model. It does not infer a
//! provider from the request path and is a no-op when no selected provider
//! profile exists. Use it when no later provider-aware adapter owns the same
//! selected profile; for example, the OpenAI-to-Anthropic adapters already
//! handle both `messages` and OpenAI-compatible profiles themselves.

use async_trait::async_trait;
use bytes::Bytes;
use praxis_ai_apis::{RecordAiMetadata as _, json_body::replace_json_body};
use praxis_core::config::DEFAULT_MAX_BUFFER_BYTES;
use praxis_filter::{
    BodyAccess, BodyMode, FilterAction, FilterError, HttpFilter, HttpFilterContext, Rejection,
    SelectedUpstreamBodyOutcome, builtins::http::payload_processing::config_validation::validate_max_body_bytes,
    parse_filter_config,
};
use serde::Deserialize;
use serde_json::Value;

use crate::routing::metadata::{ROUTE_API_FORMAT, ROUTE_NAME, ROUTE_PATH, ROUTE_TARGET_MODEL};

/// Client model captured before rewriting, available to downstream response
/// and metering filters without exposing it as a forwarding header.
pub(crate) const PROVIDER_PROFILE_CLIENT_MODEL: &str = "provider_profile.client_model";

/// Optional filter-local request-body ceiling. The Proxy pipeline's limits
/// remain authoritative when this is omitted.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProviderProfileConfig {
    /// Optional per-filter ceiling for a request body.
    #[serde(default)]
    max_body_bytes: Option<usize>,
}

/// Applies the selected provider's OpenAI-compatible path and model rewrite.
///
/// `intelligent_route` supplies the profile from its selected overlay
/// candidate. The filter leaves requests without such a profile unchanged.
/// When an OpenAI-compatible profile is present, its path and target model are
/// applied only after the selected public model has been matched. Do not add it
/// to a pipeline whose provider-aware API adapter already consumes the same
/// selected profile: that would rewrite the request twice. The existing
/// OpenAI-to-Anthropic adapters handle both `messages` and OpenAI-compatible
/// profiles without this filter.
///
/// # Example
///
/// ```yaml
/// filter: provider_profile
/// max_body_bytes: 1048576
/// ```
///
/// Place this after `intelligent_route` and before credential injection and
/// upstream selection when the pipeline has no provider-aware API adapter that
/// consumes the selected profile.
#[derive(Debug)]
pub struct ProviderProfileFilter {
    /// Optional per-filter ceiling for a request body.
    max_body_bytes: Option<usize>,
}

/// One complete provider profile selected by the trusted routing overlay.
struct SelectedProfile {
    /// Provider request path, including its configured query string.
    path: String,
    /// Provider-side model identifier to send in the request body.
    target_model: String,
}

impl ProviderProfileFilter {
    /// Build the filter from its optional request-body limit.
    ///
    /// # Errors
    ///
    /// Returns an error when the configuration contains unknown fields or an
    /// invalid body limit.
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let config: ProviderProfileConfig = parse_filter_config("provider_profile", config)?;
        if let Some(limit) = config.max_body_bytes {
            validate_max_body_bytes("provider_profile", limit)?;
        }
        Ok(Box::new(Self {
            max_body_bytes: config.max_body_bytes,
        }))
    }

    /// Read and validate the selected provider profile from trusted route metadata.
    fn selected_profile(ctx: &HttpFilterContext<'_>) -> Result<Option<SelectedProfile>, Rejection> {
        let api_format = ctx.filter_metadata.get(ROUTE_API_FORMAT);
        let path = ctx.filter_metadata.get(ROUTE_PATH);
        let target_model = ctx.filter_metadata.get(ROUTE_TARGET_MODEL);

        match (api_format, path, target_model) {
            (None, None, None) => Ok(None),
            (Some("openai-chat"), Some(path), Some(target_model)) => {
                if !valid_provider_path(path) || !valid_target_model(target_model) {
                    return Err(Rejection::status(502));
                }
                Ok(Some(SelectedProfile {
                    path: path.to_owned(),
                    target_model: target_model.to_owned(),
                }))
            },
            // The existing OpenAI-to-Anthropic request/stream adapters consume
            // the selected `messages` profile themselves. Keep this filter
            // transparent for that supported path; it owns only the
            // OpenAI-compatible pass-through rewrite below.
            (Some("messages"), Some(path), Some(target_model))
                if valid_provider_path(path) && valid_target_model(target_model) =>
            {
                Ok(None)
            },
            (Some(format), Some(_), Some(_)) if format != "openai-chat" => Err(Rejection::status(501)),
            _ => Err(Rejection::status(502)),
        }
    }
}

/// Validate a provider-owned request path and query string.
fn valid_provider_path(path: &str) -> bool {
    let Ok(parsed) = path.parse::<http::uri::PathAndQuery>() else {
        return false;
    };
    path.starts_with('/') && !path.starts_with("//") && !parsed.path().is_empty()
}

/// Merge a configured provider query string with the caller's query string.
fn provider_request_path(path: &str, client_query: Option<&str>) -> Option<String> {
    let parsed = path.parse::<http::uri::PathAndQuery>().ok()?;
    let provider_path = parsed.path();
    let query = match (parsed.query(), client_query) {
        (Some(provider), Some(client)) if !client.is_empty() => Some(format!("{provider}&{client}")),
        (Some(provider), _) => Some(provider.to_owned()),
        (None, Some(client)) => Some(client.to_owned()),
        (None, None) => None,
    };
    Some(match query {
        Some(query) => format!("{provider_path}?{query}"),
        None => provider_path.to_owned(),
    })
}

#[async_trait]
impl HttpFilter for ProviderProfileFilter {
    fn name(&self) -> &'static str {
        "provider_profile"
    }

    fn selected_upstream_request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer {
            max_bytes: Some(self.max_body_bytes.unwrap_or(DEFAULT_MAX_BUFFER_BYTES)),
        }
    }

    async fn on_request(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        let profile = match Self::selected_profile(ctx) {
            Ok(Some(profile)) => profile,
            Ok(None) => return Ok(FilterAction::Continue),
            Err(rejection) => return Ok(FilterAction::Reject(rejection)),
        };

        let Some(candidate_model) = ctx.filter_metadata.get(ROUTE_NAME) else {
            return Ok(FilterAction::Reject(Rejection::status(502)));
        };
        if candidate_model.trim().is_empty() {
            return Ok(FilterAction::Reject(Rejection::status(502)));
        }

        let Some(rewritten) = provider_request_path(&profile.path, ctx.request.uri.query()) else {
            return Ok(FilterAction::Reject(Rejection::status(502)));
        };
        if rewritten
            != ctx
                .request
                .uri
                .path_and_query()
                .map_or_else(|| ctx.request.uri.path().to_owned(), |path| path.as_str().to_owned())
        {
            ctx.rewritten_path = Some(rewritten);
        }
        Ok(FilterAction::Continue)
    }

    async fn on_selected_upstream_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<SelectedUpstreamBodyOutcome, FilterError> {
        let profile = match Self::selected_profile(ctx) {
            Ok(Some(profile)) => profile,
            Ok(None) => return Ok(SelectedUpstreamBodyOutcome::Continue),
            Err(rejection) => return Ok(SelectedUpstreamBodyOutcome::Reject(rejection)),
        };
        let (mut value, client_model) =
            match validate_provider_body(body.as_ref(), self.max_body_bytes, ctx.filter_metadata.get(ROUTE_NAME)) {
                Ok(validated) => validated,
                Err(rejection) => return Ok(SelectedUpstreamBodyOutcome::Reject(rejection)),
            };

        ctx.record_ai_metadata(PROVIDER_PROFILE_CLIENT_MODEL, &client_model);
        if client_model != profile.target_model {
            let Some(object) = value.as_object_mut() else {
                return Ok(SelectedUpstreamBodyOutcome::Reject(Rejection::status(400)));
            };
            object.insert("model".to_owned(), Value::String(profile.target_model.clone()));
            replace_json_body(body, &value, self.name(), "model").map_err(|error| {
                FilterError::from(format!("provider_profile: request serialization failed: {error}"))
            })?;
        }
        Ok(SelectedUpstreamBodyOutcome::Continue)
    }
}

/// Parse and validate the request body against the selected public model.
fn validate_provider_body(
    body: Option<&Bytes>,
    max_body_bytes: Option<usize>,
    selected_model: Option<&str>,
) -> Result<(Value, String), Rejection> {
    if max_body_bytes.is_some_and(|limit| body.is_some_and(|raw| raw.len() > limit)) {
        return Err(Rejection::status(413));
    }
    let Some(raw) = body else {
        return Err(Rejection::status(400));
    };
    let Ok(value) = serde_json::from_slice::<Value>(raw) else {
        return Err(Rejection::status(400));
    };
    let Some(object) = value.as_object() else {
        return Err(Rejection::status(400));
    };
    let Some(client_model) = object.get("model").and_then(Value::as_str).map(str::to_owned) else {
        return Err(Rejection::status(400));
    };
    let Some(selected_model) = selected_model else {
        return Err(Rejection::status(502));
    };
    if client_model != selected_model {
        return Err(Rejection::status(403));
    }
    Ok((value, client_model))
}

/// Validate a selected provider model identifier.
fn valid_target_model(model: &str) -> bool {
    !model.trim().is_empty() && model.len() <= 256 && !model.bytes().any(|byte| byte.is_ascii_control())
}

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "tests"
)]
mod tests {
    use http::Method;

    use super::*;
    use crate::test_utils::{make_filter_context, make_request};

    fn filter(config: &str) -> Box<dyn HttpFilter> {
        let config: serde_yaml::Value = serde_yaml::from_str(config).unwrap();
        ProviderProfileFilter::from_config(&config).unwrap()
    }

    fn selected_profile(ctx: &mut HttpFilterContext<'_>, name: &str, path: &str, target: &str) {
        ctx.record_ai_metadata(ROUTE_NAME, name);
        ctx.record_ai_metadata(ROUTE_API_FORMAT, "openai-chat");
        ctx.record_ai_metadata(ROUTE_PATH, path);
        ctx.record_ai_metadata(ROUTE_TARGET_MODEL, target);
    }

    #[tokio::test]
    #[expect(
        clippy::too_many_lines,
        reason = "one regression verifies selected provider path and body model together"
    )]
    async fn selected_openai_profile_rewrites_path_and_provider_model() {
        let filter = filter("{}");
        let request = make_request(Method::POST, "/v1/chat/completions?client=one");
        let mut ctx = make_filter_context(&request);
        selected_profile(
            &mut ctx,
            "public-alias",
            "/provider/v2/chat?api-version=2026-01",
            "provider-model",
        );

        assert!(matches!(
            filter.on_request(&mut ctx).await.unwrap(),
            FilterAction::Continue
        ));
        assert_eq!(
            ctx.rewritten_path.as_deref(),
            Some("/provider/v2/chat?api-version=2026-01&client=one"),
            "selected provider path keeps provider and client query parameters"
        );

        let mut body = Some(Bytes::from_static(br#"{"model":"public-alias","messages":[]}"#));
        assert!(matches!(
            filter
                .on_selected_upstream_request_body(&mut ctx, &mut body)
                .await
                .unwrap(),
            SelectedUpstreamBodyOutcome::Continue
        ));
        let value: Value = serde_json::from_slice(body.as_ref().unwrap()).unwrap();
        assert_eq!(value["model"], "provider-model");
        assert_eq!(
            ctx.filter_metadata.get(PROVIDER_PROFILE_CLIENT_MODEL),
            Some("public-alias")
        );
    }

    #[tokio::test]
    async fn ordinary_openai_without_selected_profile_is_unchanged() {
        let filter = filter("{}");
        let request = make_request(Method::POST, "/v1/chat/completions");
        let mut ctx = make_filter_context(&request);
        let original = Bytes::from_static(br#"{"model":"ordinary","messages":[]}"#);
        let mut body = Some(original.clone());

        assert_eq!(filter.request_body_access(), BodyAccess::None);
        assert_eq!(
            filter.selected_upstream_request_body_access(),
            BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
        );
        assert_eq!(
            filter.request_body_mode(),
            BodyMode::StreamBuffer {
                max_bytes: Some(DEFAULT_MAX_BUFFER_BYTES)
            }
        );

        assert!(matches!(
            filter.on_request(&mut ctx).await.unwrap(),
            FilterAction::Continue
        ));
        assert!(matches!(
            filter
                .on_selected_upstream_request_body(&mut ctx, &mut body)
                .await
                .unwrap(),
            SelectedUpstreamBodyOutcome::Continue
        ));
        assert!(ctx.rewritten_path.is_none());
        assert_eq!(body.as_ref(), Some(&original));
    }

    #[tokio::test]
    async fn selected_messages_profile_is_left_to_existing_anthropic_adapters() {
        let filter = filter("{}");
        let request = make_request(Method::POST, "/v1/chat/completions");
        let mut ctx = make_filter_context(&request);
        ctx.record_ai_metadata(ROUTE_NAME, "public-alias");
        ctx.record_ai_metadata(ROUTE_API_FORMAT, "messages");
        ctx.record_ai_metadata(ROUTE_PATH, "/v1/messages");
        ctx.record_ai_metadata(ROUTE_TARGET_MODEL, "provider-model");

        let action = filter.on_request(&mut ctx).await.unwrap();
        assert!(matches!(action, FilterAction::Continue));
        assert!(ctx.rewritten_path.is_none());
        let mut body = Some(Bytes::from_static(br#"{"model":"public-alias","messages":[]}"#));
        assert!(matches!(
            filter
                .on_selected_upstream_request_body(&mut ctx, &mut body)
                .await
                .unwrap(),
            SelectedUpstreamBodyOutcome::Continue
        ));
        assert_eq!(
            serde_json::from_slice::<Value>(body.as_ref().unwrap()).unwrap()["model"],
            "public-alias"
        );
    }

    #[tokio::test]
    async fn profile_rejects_model_header_body_disagreement() {
        let filter = filter("{}");
        let request = make_request(Method::POST, "/v1/chat/completions");
        let mut ctx = make_filter_context(&request);
        selected_profile(&mut ctx, "trusted-public", "/provider/chat", "provider-model");
        let mut body = Some(Bytes::from_static(br#"{"model":"forged-public","messages":[]}"#));

        let action = filter
            .on_selected_upstream_request_body(&mut ctx, &mut body)
            .await
            .unwrap();
        assert!(matches!(action, SelectedUpstreamBodyOutcome::Reject(rejection) if rejection.status == 403));
        assert_eq!(
            body.as_ref().unwrap().as_ref(),
            br#"{"model":"forged-public","messages":[]}"#
        );
    }

    #[tokio::test]
    async fn incomplete_or_unsupported_selected_profile_fails_closed() {
        let filter = filter("{}");
        let request = make_request(Method::POST, "/v1/chat/completions");
        let mut incomplete = make_filter_context(&request);
        incomplete.record_ai_metadata(ROUTE_API_FORMAT, "openai-chat");
        let action = filter.on_request(&mut incomplete).await.unwrap();
        assert!(matches!(action, FilterAction::Reject(rejection) if rejection.status == 502));

        let mut unsupported = make_filter_context(&request);
        unsupported.record_ai_metadata(ROUTE_NAME, "public");
        unsupported.record_ai_metadata(ROUTE_API_FORMAT, "unsupported-format");
        unsupported.record_ai_metadata(ROUTE_PATH, "/v1/messages");
        unsupported.record_ai_metadata(ROUTE_TARGET_MODEL, "private");
        let action = filter.on_request(&mut unsupported).await.unwrap();
        assert!(matches!(action, FilterAction::Reject(rejection) if rejection.status == 501));
    }

    #[test]
    fn config_and_trusted_profile_values_are_validated() {
        for config in ["max_body_bytes: 0", "unknown: true"] {
            let config: serde_yaml::Value = serde_yaml::from_str(config).unwrap();
            assert!(
                ProviderProfileFilter::from_config(&config).is_err(),
                "accepted {config:?}"
            );
        }
        for path in ["https://provider.example/chat", "//provider.example/chat", "relative"] {
            assert!(!valid_provider_path(path), "accepted path {path:?}");
        }
        for target in ["", "  ", "private\nmodel", &"x".repeat(257)] {
            assert!(!valid_target_model(target), "accepted target model {target:?}");
        }
    }
}
