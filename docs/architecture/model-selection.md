# Client model intent

Status: proposed ADR for review. Owner: Praxis AI inference filters. Related
issue: [#2269](https://github.com/praxis-proxy/ai/issues/2269).

This decision lets administrators opt into semantic routing while preserving
explicit client choices by default.

## Decision

There are three deployment states. Configure intent on the listener's
incoming inference chain; separate listeners can use separate chains. This is
an administrator choice, not a per-tenant policy or a client toggle. Do not
implement per-route variation using body-skipping branch subchains.

- Omit `model_selection` for the ordinary listener. It keeps the configured
  request path and does not load classifier settings or model artifacts.
- Add `model_selection` with `mode: respect_client` to validate and route the
  supplied model without calling a classifier. This filter reads the full
  request body, so it has different buffering behavior from the ordinary
  listener even though it skips classification.
- Use `mode: auto_route` only on a dedicated pilot listener that also sets
  `automatic_model_selection: true`. The binary must be built with the
  `semantic-classifier` feature. A feature-enabled binary remains in ordinary
  mode unless this listener and filter are configured together.

- `respect_client`: require a valid body `model`, stamp that trusted identity
  for routing, and never invoke semantic selection. Preserve body bytes. A
  difficult prompt does not override `model: small`; the client choice remains
  effective on this listener.
- `auto_route`: require authenticated identity, classifier disclosure approval,
  and at least one entitled model before sending the supported history to the
  classifier. The classifier returns versioned evidence; Praxis AI validates
  it, maps the result through static policy, checks entitlement, and commits the
  effective model after `intelligent_route` selects the matching candidate.
  A valid supplied model may be replaced; a missing model is allowed. Invalid
  model JSON and `model: auto` are rejected. The listener opt-in is required
  even when classifier support is compiled into the binary.

See the [filter reference](../filters/routing/model_selection.md) for fields,
the [ordinary listener example](../../examples/configs/model-selection.yaml),
the [respect-client example](../../examples/configs/model-selection-respect-client.yaml),
and the [opt-in auto-route pilot](../../examples/configs/model-selection-auto-route.yaml).

Each request uses its pipeline's immutable mode. The auto-route pilot is
stateless: it sends an empty classifier session ID and classifies only the
history supplied in that request. `FULL` means complete supported request
history, not proof that the client supplied every earlier turn. This filter
does not pin a model across requests or migrate provider state.

## Placement and ownership

```mermaid
flowchart TD
    A[JSON inference request] --> B[Bounded body pre-read]
    B --> C[Basic Auth; strip Authorization]
    C --> D[model_selection]
    D --> E{Configured mode}
    E -->|respect_client| F[Explicit model; preserve body bytes]
    E -->|auto_route| G[Check disclosure and model entitlement]
    G --> H[Validate ordered FULL history and tokenizer limit]
    H --> I[Persistent gRPC classifier returns evidence]
    I --> J[Validate correlation and pinned revisions]
    J --> K[Map label or permitted fallback; recheck entitlement]
    F --> L[Typed effective model and trusted routing stamp]
    K --> L
    L --> M[Static intelligent_route candidate]
    M --> N[Commit top-level body model after route match]
    N --> O[load_balancer selects configured backend]
    O --> P[Response with effective identity header]
```

The auto-route pilot requires exactly `basic_auth -> model_selection ->
intelligent_route -> load_balancer`, with unconditional fail-closed filters and
no branches, aliases, quota, guardrails, overlays, or preselected clusters.
The pipeline validator also requires one static `inference_model` candidate
per logical model, with every candidate on the router's `local_site` and no
candidate-specific provider credentials. Each candidate's cluster must be
declared by the downstream load balancer; the load balancer may still select
among endpoints configured inside that cluster. This avoids relying on
first-match behavior when a logical model has multiple candidate clusters.
The per-subject model table is test policy, not production authorization. Run
body filters in the main incoming chain; branch subchains skip required body
hooks. The complete body is pre-read before request-phase filters, up to the
configured body limit. Basic Auth, disclosure permission, and model entitlement
run before request parsing for classification or any classifier call.

The initial endpoint scope is `POST /v1/chat/completions` (query strings do not
change matching). In `respect_client` mode, other methods and paths pass through
unchanged. The `auto_route` pilot uses a dedicated listener and rejects other
methods and paths with 400. Additional inference protocols require an agreed
history and disclosure contract; accepting arbitrary JSON is unsafe.

## Ordered client-supplied history

The experimental `auto_route` path currently accepts only the `chat-text-v1`
profile: a nonempty `messages` array of at most 128 entries, with string
`content`, optional `system` and `developer` messages before user turns, and
alternating `user` / `assistant` turns ending in a nonempty `user` message.
Tool, function, multimodal, and other message fields or roles are rejected
before classifier invocation. The gateway serializes the supported messages
in their original order with explicit role boundaries. `FULL` means the full
history supplied in this request; a stateless gateway cannot determine whether
the client omitted older conversation context.

`semantic.disclosure_subjects` is the disclosure grant for the entire supplied
history. A listed, authenticated subject permits sending its `system`,
`developer`, `user`, and `assistant` content to the configured classifier;
there is no per-role policy in this pilot. Subjects outside that set are
rejected before tokenization or classifier contact. This is static test policy,
not integration with Praxis Policy or a production identity provider.

The classifier receives one `complexity` signal, an empty session ID, and
`FULL` completeness. The gateway checks the response correlation and exact
classifier, model, tokenizer, and taxonomy revisions before mapping its ranked
labels to configured logical models. The tokenizer is loaded from a local,
digest-checked artifact and never truncates: histories above its configured
256-token pilot limit are rejected. The client must supply exactly one positive
`max_tokens` or `max_completion_tokens`; its value must not exceed the
configured output limit accepted by every static destination. These limits and
the static subject/model tables make the path an experimental qualification
fixture, not a general capability-policy integration.

`model_to_header` remains permissive field promotion; `model_rewrite` remains
static aliases/defaults. Changing their defaults would break existing
standalone pipelines. This new filter owns the distinct semantic opt-in
boundary and replaces permissive promotion on the semantic-routing path.

The routing header defaults to `X-Gateway-Model-Name`. Client copies and
earlier pending values are removed before publishing the effective value. Do
not install a later writer of that header; align the router's model-header
setting. An allowlisted router with **no catch-all backend** owns catalog
membership and the required unknown-model 404. This filter validates only JSON
and model identity, not prompts, roles, tools, or backend-specific parameter
ranges.

The filter records the selected model and mode in proxy-owned metadata and
returns the effective model in the configured response header. Provider-name
translation and other model-aware consumers are outside this pilot chain.

## Classifier and model policy

The feature-gated `semantic-classifier` client sends one `complexity` signal
over a persistent HTTP/2 gRPC channel. It returns ranked evidence and exact
classifier, model, tokenizer, and taxonomy revisions; it has no model, route,
or fallback field. `ModelSelectionFilter` owns disclosure checks, configured
label mapping, score and margin policy, entitlement checks, abstention and
timeout fallback, and publication of the typed effective model. Tests may
inject another evidence source through `from_config_with_selector`; that trait
cannot choose a model.

The client loads the configured tokenizer from a local file and verifies its
SHA-256. It rejects history over 256 tokens without truncation. Its endpoint is
operator configuration and must point to an approved internal service. The
pilot does not integrate the static subject table with Praxis Policy or a
production identity provider. Production authorization, TLS, and egress policy
remain separate qualification gates.

## Validation and failures

- Repeated top-level JSON fields: 400 before classifier or backend dispatch.
- Missing model in respect mode: 400, zero semantic calls.
- Missing model in auto mode: classify after authentication, disclosure, and
  nonempty entitlement checks.
- Supplied null, non-string, empty/whitespace-only, leading/trailing
  whitespace, unsafe, or over-256-byte model in either mode: 400, zero
  semantic calls. Missing differs from null.
- Syntactically valid unknown model in respect mode: downstream BBR 404.
- Syntactically valid unknown model in auto mode: ignore it for selection.
- Unauthorized identity, denied disclosure, or empty entitlement: 401/403 and
  zero classifier and backend calls.
- Unsupported auto request or tokenizer-limit failure: 400/413 and zero backend
  calls. The client must supply one positive output limit within policy.
- History validation timeout: 504 with no classifier call or inference fallback.
- Gateway-local classifier timeout after history validation: 504 unless timeout
  fallback is enabled. Only the gateway timer branch may enable that fallback.
  A received remote `CANCELLED` or `DEADLINE_EXCEEDED` is an unavailable service
  (503) and does not fall back, regardless of its message or when the task is
  resumed to map the status. Overload is 429. Invalid
  or mismatched evidence is 502. These failures do not fall back.
- Abstention or a below-threshold ranking returns 422 unless abstention
  fallback is enabled. Both fallback paths recheck that the configured model
  is entitled to the authenticated subject.

Locally generated errors use the OpenAI JSON envelope even with `stream: true`;
no SSE response has been committed. Request content is not logged. Respect
mode does not serialize the body. Auto mode changes only the top-level `model`
after route selection and updates `Content-Length` before forwarding.

## Playground, Studio, and catalog

Show the administrator's mode. Respect mode requires an explicit published
model. In auto mode label the picker automatic or disable it: a supplied model
does not choose the pool. Omitting `model`, adding `auto_route: true`, or
sending routing headers cannot enable auto-route.

On upstream responses this filter replaces the configured model header with the
effective public identity, including for streams, without changing/buffering
the body. Studio should display that header as the effective model and may show
the original choice separately. Provider `response.model` can be a deployment
name; it must not be confused with public catalog identity. Browser deployments
must expose the header using their existing CORS policy. Catalog availability
does not predict which model the next automatic request will select.

No Studio/catalog UI repository is present here. This ADR specifies its
consumer contract; UI changes belong in its owner repository.

## Release note

Existing rule-based accounts stay rule-based unless an administrator explicitly
enables auto-route. Adding `model_selection` without a mode uses respect-client
behavior. Existing promotion, alias, and default-model configurations are
unchanged.

## Choices requiring agreement

The pilot fixes the request path, history profile, evidence contract, static
model mapping, and exact filter order described above. It does not qualify
production policy, arbitrary model capabilities, other inference protocols,
conversation state, or provider portability. This ADR remains proposed until
maintainers review the design and deployment gates.
