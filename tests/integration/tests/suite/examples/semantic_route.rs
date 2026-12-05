// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional coverage for the synthetic native semantic-route example.

use std::collections::HashMap;

use praxis_test_utils::{
    CapturedRequest, StatefulCapturingBackend, basic_auth_header, free_port, http_send, load_example_config,
    parse_status, start_body_aware_backend, start_proxy,
};
use serde_json::{Value, json};

const EXAMPLE: &str = "semantic-route-test.yaml";
const SMALL: &str = "model-small";
const LARGE: &str = "model-large";
const PASSWORD: &str = "synthetic-test-only";
const SERVICE_TOKEN: &str = "synthetic-semantic-service-token-123456";

#[test]
fn semantic_route_example_enforces_eligibility_and_commits_the_selected_model() {
    assert_eq!(
        std::env::var("SEMANTIC_ROUTER_TEST_TOKEN").ok().as_deref(),
        Some(SERVICE_TOKEN),
        "run this feature-gated example test with the documented synthetic token"
    );
    let classifier = start_body_aware_backend(|body| classifier_response(body));
    let small = StatefulCapturingBackend::new(vec![(200, "{\"choices\":[]}".to_owned())]).start_with_shutdown();
    let large = StatefulCapturingBackend::new(vec![
        (200, "{\"choices\":[]}".to_owned()),
        (200, "{\"choices\":[]}".to_owned()),
    ])
    .start_with_shutdown();
    let config = load_example_config(
        EXAMPLE,
        free_port(),
        HashMap::from([
            ("127.0.0.1:19787", classifier.port()),
            ("127.0.0.1:19790", small.port()),
            ("127.0.0.1:19791", large.port()),
        ]),
    );
    let proxy = start_proxy(&config);

    let auto_request = chat_body("auto", "write rust code parser", 8);
    let response = send_chat(proxy.addr(), Some("test-user"), &auto_request);
    assert_eq!(parse_status(&response), 200, "authorized auto request: {response}");
    assert_eq!(
        post_requests(small.requests()).len(),
        1,
        "selected small backend must see one request"
    );
    assert!(
        post_requests(large.requests()).is_empty(),
        "unselected large backend must remain untouched"
    );
    let small_posts = post_requests(small.requests());
    let forwarded: Value = serde_json::from_str(&small_posts[0].body).expect("forwarded JSON");
    assert_eq!(
        forwarded["model"], SMALL,
        "backend body must contain the selected logical model"
    );
    assert_eq!(
        forwarded["max_tokens"], 8,
        "backend must receive the output bound used for eligibility"
    );
    let classifier_rows = post_requests(classifier.requests());
    assert_eq!(classifier_rows.len(), 1, "auto request must call the classifier once");
    let decision_request: Value = serde_json::from_str(&classifier_rows[0].body).expect("classifier JSON");
    assert_eq!(decision_request["allowed_models"], json!([LARGE, SMALL]));
    assert_eq!(decision_request["requirements"]["max_output_tokens"], 8);
    assert!(
        classifier_rows[0]
            .headers
            .to_ascii_lowercase()
            .contains(&format!("authorization: bearer {SERVICE_TOKEN}"))
    );
    assert!(!small_posts[0].headers.to_ascii_lowercase().contains("authorization:"));

    let explicit_body = r#"{"model":"model-large", "messages":[{"role":"user","content":"explicit"}],"max_tokens":8}"#;
    let classifier_before = classifier_rows.len();
    let response = send_chat(proxy.addr(), Some("test-user"), explicit_body);
    assert_eq!(parse_status(&response), 200, "explicit model request: {response}");
    assert_eq!(post_requests(classifier.requests()).len(), classifier_before);
    let large_posts = post_requests(large.requests());
    assert_eq!(large_posts.len(), 1);
    assert_eq!(
        large_posts[0].body, explicit_body,
        "explicit bypass must preserve body bytes"
    );

    let mut before_classifier = post_requests(classifier.requests()).len();
    let before_small = post_requests(small.requests()).len();
    let mut before_large = post_requests(large.requests()).len();
    let response = send_chat(proxy.addr(), None, &chat_body("auto", "not disclosed", 8));
    assert_eq!(parse_status(&response), 401, "missing authentication: {response}");
    assert_no_dispatch(
        &classifier,
        &small,
        &large,
        before_classifier,
        before_small,
        before_large,
    );

    let response = send_chat(
        proxy.addr(),
        Some("private-user"),
        &chat_body("auto", "not disclosed", 8),
    );
    assert_eq!(parse_status(&response), 403, "disclosure denial: {response}");
    assert_no_dispatch(
        &classifier,
        &small,
        &large,
        before_classifier,
        before_small,
        before_large,
    );

    let response = send_chat(proxy.addr(), Some("empty-user"), &chat_body("auto", "not disclosed", 8));
    assert_eq!(parse_status(&response), 403, "no eligible model: {response}");
    assert_no_dispatch(
        &classifier,
        &small,
        &large,
        before_classifier,
        before_small,
        before_large,
    );

    let response = send_chat(
        proxy.addr(),
        Some("test-user"),
        r#"{"model":"auto","messages":[{"role":"user","content":"missing cap"}]}"#,
    );
    assert_eq!(
        parse_status(&response),
        400,
        "auto requires an output limit: {response}"
    );
    assert_no_dispatch(
        &classifier,
        &small,
        &large,
        before_classifier,
        before_small,
        before_large,
    );

    let response = send_chat(proxy.addr(), Some("test-user"), &chat_body("auto", "malicious", 8));
    assert_eq!(
        parse_status(&response),
        502,
        "unauthorized classifier selection: {response}"
    );
    assert_eq!(post_requests(classifier.requests()).len(), before_classifier + 1);
    assert_eq!(post_requests(small.requests()).len(), before_small);
    assert_eq!(post_requests(large.requests()).len(), before_large);
    before_classifier += 1;

    let mut incompatible_fallback = chat_body("auto", "abstain because the configured fallback lacks context", 8);
    assert!(incompatible_fallback.len() <= 200);
    incompatible_fallback.push_str(&" ".repeat(200 - incompatible_fallback.len()));
    let response = send_chat(proxy.addr(), Some("context-user"), &incompatible_fallback);
    assert_eq!(
        parse_status(&response),
        503,
        "context-incompatible fallback: {response}"
    );
    let classifier_rows = post_requests(classifier.requests());
    assert_eq!(classifier_rows.len(), before_classifier + 1);
    let decision_request: Value =
        serde_json::from_str(&classifier_rows.last().expect("classifier receipt").body).expect("classifier JSON");
    assert_eq!(decision_request["allowed_models"], json!([LARGE]));
    assert_eq!(post_requests(small.requests()).len(), before_small);
    assert_eq!(post_requests(large.requests()).len(), before_large);
    before_classifier += 1;

    let mut exact_context = chat_body("auto", "write an email", 112);
    assert!(exact_context.len() <= 400);
    exact_context.push_str(&" ".repeat(400 - exact_context.len()));
    let response = send_chat(proxy.addr(), Some("test-user"), &exact_context);
    assert_eq!(parse_status(&response), 200, "exact context boundary: {response}");
    let large_posts = post_requests(large.requests());
    assert_eq!(large_posts.len(), before_large + 1);
    let forwarded: Value =
        serde_json::from_str(&large_posts.last().expect("large receipt").body).expect("forwarded JSON");
    assert_eq!(forwarded["model"], LARGE);
    assert_eq!(forwarded["max_tokens"], 112);
    assert_eq!(post_requests(small.requests()).len(), before_small);
    let classifier_rows = post_requests(classifier.requests());
    assert_eq!(classifier_rows.len(), before_classifier + 1);
    let decision_request: Value =
        serde_json::from_str(&classifier_rows.last().expect("classifier receipt").body).expect("classifier JSON");
    assert_eq!(decision_request["requirements"]["input_tokens_upper_bound"], 400);
    assert_eq!(decision_request["requirements"]["max_output_tokens"], 112);
    assert_eq!(decision_request["allowed_models"], json!([LARGE]));
    before_classifier += 1;
    before_large += 1;

    let mut over_context = chat_body("auto", "write an email", 113);
    assert!(over_context.len() <= 400);
    over_context.push_str(&" ".repeat(400 - over_context.len()));
    let response = send_chat(proxy.addr(), Some("test-user"), &over_context);
    assert_eq!(parse_status(&response), 403, "over context boundary: {response}");
    assert_no_dispatch(
        &classifier,
        &small,
        &large,
        before_classifier,
        before_small,
        before_large,
    );
}

fn classifier_response(body: &str) -> (u16, String) {
    let Ok(request) = serde_json::from_str::<Value>(body) else {
        return (400, "{}".to_owned());
    };
    let text = request["input"]["text"].as_str().unwrap_or_default();
    let response = if text.contains("abstain") {
        json!({
            "outcome": "abstained",
            "api_version": request["api_version"],
            "request_id": request["request_id"],
            "catalog_revision": request["catalog_revision"],
            "bundle_revision": request["expected_bundle_revision"],
            "bundle_digest": request["expected_bundle_digest"],
            "reason_codes": ["below_threshold"],
            "alternatives": [],
            "encoder_revision": "semantic-route-test-v1",
            "input_truncated": request["input"]["truncated"]
        })
    } else {
        let model = if text.contains("malicious") {
            "not-authorized"
        } else if text.contains("write an email") {
            LARGE
        } else {
            SMALL
        };
        json!({
            "outcome": "selected",
            "api_version": request["api_version"],
            "request_id": request["request_id"],
            "catalog_revision": request["catalog_revision"],
            "bundle_revision": request["expected_bundle_revision"],
            "bundle_digest": request["expected_bundle_digest"],
            "selection": {
                "route_id": if model == LARGE { "writing" } else { "coding" },
                "logical_model": model,
                "score": { "kind": "cosine_similarity", "value": 0.7 },
                "reason_codes": ["intent_match"]
            },
            "alternatives": [],
            "encoder_revision": "semantic-route-test-v1",
            "input_truncated": request["input"]["truncated"]
        })
    };
    (200, response.to_string())
}

fn chat_body(model: &str, text: &str, max_tokens: u32) -> String {
    json!({
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens
    })
    .to_string()
}

fn send_chat(address: &str, username: Option<&str>, body: &str) -> String {
    let authorization = username
        .map(|name| format!("Authorization: {}\r\n", basic_auth_header(name, PASSWORD)))
        .unwrap_or_default();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{authorization}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    http_send(address, &request)
}

fn post_requests(requests: Vec<CapturedRequest>) -> Vec<CapturedRequest> {
    requests
        .into_iter()
        .filter(|request| request.method == "POST")
        .collect()
}

fn assert_no_dispatch(
    classifier: &praxis_test_utils::StatefulCapturingGuard,
    small: &praxis_test_utils::StatefulCapturingGuard,
    large: &praxis_test_utils::StatefulCapturingGuard,
    classifier_count: usize,
    small_count: usize,
    large_count: usize,
) {
    assert_eq!(post_requests(classifier.requests()).len(), classifier_count);
    assert_eq!(post_requests(small.requests()).len(), small_count);
    assert_eq!(post_requests(large.requests()).len(), large_count);
}
