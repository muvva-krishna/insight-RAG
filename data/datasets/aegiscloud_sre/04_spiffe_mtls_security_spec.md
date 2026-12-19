# SPIFFE/SPIRE Mutual TLS Security Specification

- **Source:** AegisCloud Security Engineering
- **Published:** 2026-10-02

## Mandatory Cipher Suite and Rotation Policy

All service-to-service communication across `AegisCloud` — including `checkout-gateway-v2`, `session-token-svc`, `payment-orchestrator-svc`, `fraud-scorer-v3`, and `billing-ledger-svc` — requires zero-trust mutual TLS (mTLS) backed by `SPIFFE` and `SPIRE`. Workloads must negotiate TLS 1.3 with the exact cipher suite `TLS_AES_256_GCM_SHA384`. Legacy TLS 1.2 ciphers are rejected at the Envoy sidecar boundary.

Every workload receives an X.509 SVID certificate provisioned over the local Workload API Unix socket by `spire-agent-daemon`. The mandatory certificate rotation TTL is `3600s` (one hour). Sidecars automatically hot-reload renewed certificates five minutes before expiry so active TCP pools roll over gracefully.

## Common Failure Symptom

If `spire-agent-daemon` stalls or loses connectivity to the upstream SPIRE server, workloads fail to renew their X.509 SVID before the `3600s` TTL elapses. When this occurs, clients intermittently drop connections every hour during service-to-service auth handshakes, emitting `ERR_MTLS_SVID_EXPIRED` in Envoy access logs. Because the symptom recurs strictly on the hourly boundary, it is frequently mistaken for a cron job or GC pause rather than a stale SPIRE socket.

Engineers seeing hourly auth resets or `ERR_MTLS_SVID_EXPIRED` should follow runbook `RB-519` to reload `spire-agent-daemon`, verify the active certificate TTL is `3600s`, and confirm `TLS_AES_256_GCM_SHA384` handshake validation passes.
