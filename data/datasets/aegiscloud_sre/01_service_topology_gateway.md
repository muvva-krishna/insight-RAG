# Checkout Gateway v2 Service Topology

- **Source:** AegisCloud Architecture Registry
- **Published:** 2026-09-12

## Edge Entrypoint and Ownership

`checkout-gateway-v2` is the public-facing Tier-1 API gateway that terminates customer checkout requests for `GlobalRetail-Corp` and other enterprise storefronts hosted on `AegisCloud`. The service is owned by `@checkout-platform` and paged via PagerDuty schedule `PD-CHKOUT-TIER1`. Any sustained spike in HTTP 503 or HTTP 504 responses above 0.5% over a 2-minute window triggers a Severity-1 page to `PD-CHKOUT-TIER1`.

## Upstream Dependencies

On every incoming order submission, `checkout-gateway-v2` executes three synchronous upstream calls before committing an order:

1. `checkout-gateway-v2` depends on `session-token-svc` for customer session validation and bearer-token introspection. The hard RPC timeout budget for `session-token-svc` is 80ms with one jittered retry.
2. `checkout-gateway-v2` calls `fraud-scorer-v3` to compute a real-time risk score against device fingerprints and historical chargeback velocity.
3. `checkout-gateway-v2` routes authorized order intents to `payment-orchestrator-svc`, which coordinates card capture and ledger writes.

## Failure Propagation

Because `checkout-gateway-v2` performs synchronous auth validation on the critical path, latency degradation inside `session-token-svc` directly saturates gateway worker threads and manifests to external merchants as HTTP 504 gateway timeouts. To preserve availability during session-store outages, `checkout-gateway-v2` accepts signed stateless fallback tokens emitted when `session-token-svc` activates `FF_AUTH_STATELESS_JWT_FALLBACK`.

All service-to-service connections leaving `checkout-gateway-v2` enforce SPIFFE/SPIRE mutual TLS using the cluster security specification. Operators diagnosing upstream failures should inspect the `checkout-gateway-v2` Envoy circuit-breaker counters alongside `session-token-svc` and `payment-orchestrator-svc` latency histograms.
