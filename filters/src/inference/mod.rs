// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024 Praxis Contributors

//! AI inference proxy filters.

mod llmisvc_model_provider_resolver;
mod model_selection;
mod model_to_header;
mod model_to_provider;
#[cfg(feature = "semantic-classifier")]
mod semantic_classifier;

pub use llmisvc_model_provider_resolver::LlmisvcModelProviderResolverFilter;
pub(crate) use model_selection::EffectiveModel;
pub use model_selection::{
    ClassifierFailure, EFFECTIVE_MODEL, EvidenceOutcome, ModelSelectionFilter, PreflightFailure, RankedLabel,
    SemanticEvidence, SemanticModelSelector,
};
pub use model_to_header::ModelToHeaderFilter;
pub use model_to_provider::ModelToProviderFilter;

#[cfg(feature = "semantic-classifier-native")]
mod native_classifier;
