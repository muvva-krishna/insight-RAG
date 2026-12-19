# Identity Core and Session Store Architecture

- **Source:** AegisCloud Identity Engineering
- **Published:** 2026-09-18

## Service Ownership and Escalation

`session-token-svc` is the central authentication and session-state service for the `AegisCloud` platform. It is owned by `@identity-core` and paged via PagerDuty schedule `PD-IDENT-PRIMARY`. `session-token-svc` validates opaque session cookies for `checkout-gateway-v2` and issues short-lived internal JWT assertions for downstream services.

## Backing Data Store

`session-token-svc` stores active session payloads, revocation lists, and rate-limit counters in `redis-cluster-03` (a 6-node Redis 7.2 cluster running with `allkeys-lru` eviction policy and 64 GB memory ceiling per shard). Each session lookup executes a pipelined `HGETALL` and TTL refresh against `redis-cluster-03` with a 25ms read deadline. When `redis-cluster-03` experiences high memory fragmentation or an eviction storm, cache misses force synchronous database fallback reads, pushing `session-token-svc` p99 latency past 400ms and exhausting `checkout-gateway-v2` caller budgets.

## Degraded-Mode Feature Flag

To decouple checkout availability from `redis-cluster-03` health, `@identity-core` maintains the runtime feature flag `FF_AUTH_STATELESS_JWT_FALLBACK`. When `FF_AUTH_STATELESS_JWT_FALLBACK` is set to `true` on `session-token-svc`, token validation switches to local Ed25519 signature verification using cached JWKS keys without querying `redis-cluster-03`. Operators should only keep `FF_AUTH_STATELESS_JWT_FALLBACK` enabled during active incident remediation, because immediate session revocation is deferred until the 15-minute JWT expiry window closes.

Revocation events and cache hit-rate metrics are exported under `ERR_SESSION_CACHE_MISS_SPIKE` so on-call engineers on `PD-IDENT-PRIMARY` can correlate eviction pressure on `redis-cluster-03` with upstream `checkout-gateway-v2` errors.
