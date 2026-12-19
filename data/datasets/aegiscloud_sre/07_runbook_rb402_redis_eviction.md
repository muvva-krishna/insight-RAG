# Runbook RB-402: Redis Cluster Eviction Storm Mitigation

- **Source:** AegisCloud SRE Runbooks
- **Published:** 2026-10-20

## When to Use RB-402

Execute `RB-402` immediately when `PD-IDENT-PRIMARY` or `PD-CHKOUT-TIER1` fires for `redis-cluster-03` eviction storms, `ERR_SESSION_CACHE_MISS_SPIKE`, or `INC-2026-041`-style HTTP 504 cascades on `checkout-gateway-v2`.

## Step-by-Step Mitigation

1. **Decouple `session-token-svc` from `redis-cluster-03`:** Enable the degraded-mode feature flag `FF_AUTH_STATELESS_JWT_FALLBACK=true` on `session-token-svc` so authentication falls back to local Ed25519 JWT verification:
   ```bash
   aegis-flags set session-token-svc FF_AUTH_STATELESS_JWT_FALLBACK=true --reason "RB-402 eviction storm"
   ```
2. **Stabilize `redis-cluster-03`:** Disable `activedefrag` temporarily on the impacted shard and promote the healthiest standby replica if memory fragmentation exceeds 1.8.
3. **Verify upstream recovery:** Confirm `checkout-gateway-v2` p99 latency drops below 250ms to restore `PCI-DSS-SLA-99.99` compliance and HTTP 504 rate returns under 0.1%.
4. **Restore stateful mode:** After `redis-cluster-03` evictions return to zero for 15 consecutive minutes, set `FF_AUTH_STATELESS_JWT_FALLBACK=false` and confirm revocation list sync completes.

## Escalation

If `checkout-gateway-v2` error rates remain elevated after enabling `FF_AUTH_STATELESS_JWT_FALLBACK`, verify `payment-orchestrator-svc` and `postgres-primary-01` for `ERR_LEDGER_LOCK_TIMEOUT` and page `@fininfra-sre` on `PD-FININFRA-24X7`.
