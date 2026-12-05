// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Commit the effective semantic model to a routed Chat Completions request.

use async_trait::async_trait;
use bytes::Bytes;
use praxis_ai_apis::{RecordAiMetadata as _, model_field};
use praxis_filter::{
    BodyAccess, BodyMode, BodyRequirement, FilterAction, FilterError, HttpFilter, HttpFilterContext, Rejection,
    SelectedUpstreamBodyOutcome, parse_filter_config,
};
use serde::Deserialize;

use crate::semantic_route::EffectiveModel;

/// Rewrite the model after `intelligent_route` and the load balancer have
/// selected the request's upstream. This is supported only by the validated
/// stateless Chat Completions chain, which has no later model-dependent body
/// consumers; core retains this adapted body for request retries.
pub struct SemanticRouteCommitFilter;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SemanticRouteCommitConfig {}

impl SemanticRouteCommitFilter {
    /// Build the body-commit filter from its empty configuration.
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let _: SemanticRouteCommitConfig = parse_filter_config("semantic_route_commit", config)?;
        Ok(Box::new(Self))
    }
}

#[async_trait]
impl HttpFilter for SemanticRouteCommitFilter {
    fn name(&self) -> &'static str {
        "semantic_route_commit"
    }

    async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer {
            max_bytes: Some(praxis_core::config::DEFAULT_MAX_BUFFER_BYTES),
        }
    }

    fn selected_upstream_request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(BodyRequirement::Optional)
    }

    async fn on_selected_upstream_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<SelectedUpstreamBodyOutcome, FilterError> {
        let Some(effective) = ctx.extensions.get::<EffectiveModel>() else {
            return Ok(SelectedUpstreamBodyOutcome::Continue);
        };
        if !effective.semantic {
            return Ok(SelectedUpstreamBodyOutcome::Continue);
        }
        let Some(raw) = body.as_deref() else {
            ctx.record_ai_metadata("semantic_route.outcome", "missing_selected_body");
            return Ok(SelectedUpstreamBodyOutcome::Reject(Rejection::status(400)));
        };
        let mut object = match model_field::parse_object(raw) {
            Ok(object) => object,
            Err(_) => return Ok(SelectedUpstreamBodyOutcome::Reject(Rejection::status(400))),
        };
        if object.get("model").and_then(serde_json::Value::as_str) != Some(effective.requested_model.as_str()) {
            ctx.record_ai_metadata("semantic_route.outcome", "body_changed_before_dispatch");
            return Ok(SelectedUpstreamBodyOutcome::Reject(Rejection::status(400)));
        }
        let route_matches = ctx.cluster.is_some()
            && ctx.filter_metadata.get("intelligent_route.name") == Some(&effective.logical_model)
            && ctx
                .filter_metadata
                .get("intelligent_route.target_model")
                .is_none_or(|target| target == &effective.logical_model)
            && !ctx.filter_metadata.contains_key("intelligent_route.api_format")
            && !ctx.filter_metadata.contains_key("intelligent_route.path");
        if !route_matches {
            ctx.record_ai_metadata("semantic_route.outcome", "route_model_mismatch");
            return Ok(SelectedUpstreamBodyOutcome::Reject(Rejection::status(404)));
        }
        object.insert(
            "model".to_owned(),
            serde_json::Value::String(effective.logical_model.clone()),
        );
        let rewritten = serde_json::to_vec(&object)
            .map_err(|_| FilterError::from("semantic_route_commit: could not encode selected request body"))?;
        *body = Some(Bytes::from(rewritten));
        Ok(SelectedUpstreamBodyOutcome::Continue)
    }
}
