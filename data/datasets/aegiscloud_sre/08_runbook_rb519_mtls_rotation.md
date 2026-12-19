# Runbook RB-519: SPIFFE mTLS Rotation Failure Remediation

- **Source:** AegisCloud SRE Runbooks
- **Published:** 2026-10-21

## When to Use RB-519

Use `RB-519` when clients intermittently drop connections every hour during service-to-service auth, Envoy logs emit `ERR_MTLS_SVID_EXPIRED`, or X.509 SVID certificates provisioned by `spire-agent-daemon` fail to rotate before the `3600s` TTL expires.

## Remediation Steps

1. Inspect `spire-agent-daemon` health and Workload API socket responsiveness on the affected worker nodes.
2. Restart the stalled `spire-agent-daemon` unit to force immediate X.509 SVID re-attestation:
   ```bash
   systemctl restart spire-agent-daemon
   spire-agent healthcheck --socketPath /run/spire/sockets/agent.sock
   ```
3. Verify the rotated certificate enforces the mandatory `3600s` TTL and that sidecars negotiate `TLS_AES_256_GCM_SHA384`:
   ```bash
   openssl s_client -connect session-token-svc:8443 -tls1_3 -ciphersuites TLS_AES_256_GCM_SHA384
   ```
4. Confirm `ERR_MTLS_SVID_EXPIRED` counters drop to zero across `checkout-gateway-v2`, `session-token-svc`, and `payment-orchestrator-svc`.

If failures persist across multiple availability zones, verify upstream `SPIRE` server quorum with `@identity-core` via `PD-IDENT-PRIMARY`.
