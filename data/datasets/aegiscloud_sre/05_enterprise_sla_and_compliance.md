# Enterprise SLA Commitments and Compliance Matrix

- **Source:** AegisCloud Customer Reliability
- **Published:** 2026-10-08

## Tier-1 Payment and Checkout SLA

`GlobalRetail-Corp` operates under the binding Tier-1 contract `PCI-DSS-SLA-99.99`. Both `checkout-gateway-v2` and `payment-orchestrator-svc` are governed by `PCI-DSS-SLA-99.99`, which guarantees 99.99% monthly uptime (no more than 4.38 minutes of total error budget per calendar month) and a p99 end-to-end checkout latency ceiling of 250ms. Any outage on `session-token-svc` or `redis-cluster-03` that causes `checkout-gateway-v2` to return sustained HTTP 504 errors violates `PCI-DSS-SLA-99.99` and triggers mandatory executive notification plus service-credit exposure.

## Platform Governance SLA

Internal platform services and analytical reporting endpoints operated by `AegisCloud` — including `billing-ledger-svc` reporting queries against `cockroach-settlement-02` — are governed by `SOC2-SLA-99.95`. Under `SOC2-SLA-99.95`, audit trail completeness, encrypted mTLS transport via `SPIFFE` (`TLS_AES_256_GCM_SHA384`), and verified postmortem sign-off within 48 hours of any Severity-1 incident are mandatory compliance controls.

## Escalation Matrix

| System Component | Owning Team | PagerDuty Schedule | Governing SLA |
| :--- | :--- | :--- | :--- |
| `checkout-gateway-v2` | `@checkout-platform` | `PD-CHKOUT-TIER1` | `PCI-DSS-SLA-99.99` |
| `session-token-svc` | `@identity-core` | `PD-IDENT-PRIMARY` | `PCI-DSS-SLA-99.99` |
| `payment-orchestrator-svc` | `@fininfra-sre` | `PD-FININFRA-24X7` | `PCI-DSS-SLA-99.99` |
| `billing-ledger-svc` | `@fininfra-sre` | `PD-FININFRA-24X7` | `SOC2-SLA-99.95` |
