# Payment Orchestrator, Billing Ledger and Databases

- **Source:** AegisCloud Financial Infrastructure
- **Published:** 2026-09-25

## Service Ownership

The settlement pipeline is owned by `@fininfra-sre` and paged through PagerDuty schedule `PD-FININFRA-24X7`. `payment-orchestrator-svc` receives authorized checkout intents from `checkout-gateway-v2`, performs idempotency checks, and submits double-entry journal postings to `billing-ledger-svc`.

## Database Topology

1. `billing-ledger-svc` writes authoritative append-only journal rows to `postgres-primary-01` (synchronous streaming replication to a hot standby in zone B).
2. `billing-ledger-svc` asynchronously mirrors settled cross-region batches into `cockroach-settlement-02` for multi-region reconciliation and regulatory audit exports.
3. Read-only merchant payout dashboards query `cockroach-settlement-02` so analytical queries never place row-lock contention on `postgres-primary-01`.

## Locking and Error Codes

During flash-sale traffic bursts, concurrent refund and capture transactions can contend on hot merchant account rows in `postgres-primary-01`. If a statement waits longer than 1500ms for a row lock, `billing-ledger-svc` aborts the transaction and emits `ERR_LEDGER_LOCK_TIMEOUT`. `payment-orchestrator-svc` treats `ERR_LEDGER_LOCK_TIMEOUT` as retryable up to three times with exponential backoff and idempotency keys preserved.

If `ERR_LEDGER_LOCK_TIMEOUT` exceeds 2% of traffic for more than 3 minutes, `PD-FININFRA-24X7` must be paged to inspect `pg_stat_activity` on `postgres-primary-01` and confirm replication lag on `cockroach-settlement-02` remains under 5 seconds.
