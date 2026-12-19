# Postmortem: INC-2026-041 Redis Eviction Storm

- **Source:** AegisCloud Incident Archive
- **Published:** 2026-10-19

## Executive Summary

On October 18, 2026, `INC-2026-041` caused a 14-minute elevated HTTP 504 error rate on `checkout-gateway-v2` impacting `GlobalRetail-Corp` shoppers. The root cause of `INC-2026-041` was a memory fragmentation and eviction storm on `redis-cluster-03` triggered after Redis `activedefrag` saturated the primary shard CPU on internal node IP `10.42.18.93`.

## Causal Chain and Blast Radius

1. Shard `redis-cluster-03` crossed its 64 GB memory ceiling and began aggressive `allkeys-lru` eviction.
2. `session-token-svc` suffered an `ERR_SESSION_CACHE_MISS_SPIKE` and exhausted its 25ms read deadline against `redis-cluster-03`, falling back to slower database reads.
3. Upstream calls from `checkout-gateway-v2` to `session-token-svc` breached the 80ms RPC budget, saturating gateway threads and returning HTTP 504 responses to customers.
4. The outage burned 100% of the monthly error budget and violated `PCI-DSS-SLA-99.99`.

## Mitigation and Incident Contact

The incident was mitigated by `@identity-core` executing runbook `RB-402`, which enabled `FF_AUTH_STATELESS_JWT_FALLBACK` on `session-token-svc` and promoted a healthy replica inside `redis-cluster-03`. Post-incident follow-ups and compliance questions for `INC-2026-041` should be coordinated with the incident commander at `oncall-lead@aegiscloud.io` (node host `10.42.18.93`).

Follow-up engineering actions include pinning `activedefrag` CPU caps on `redis-cluster-03` and paging `PD-IDENT-PRIMARY` earlier when fragmentation ratio exceeds 1.6.
