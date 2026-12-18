# SafeRide AI — Security & Privacy Design

> Authoritative policy: [info.md §10](../info.md)

## Active Phase 1–2A Controls
- **100% Local Processing:** No cloud AI calls, no continuous video upload, no remote telemetry.
- **No Facial Recognition:** Person IDs (`TRACK_001..TRACK_005`) are strictly temporary in-memory session identifiers; no biometric face embeddings or cross-session re-identification.
- **Predicted Track Safety Rule:** Occlusion-predicted tracks (`PREDICTED`) decay confidence over time and are forbidden from triggering emergency incidents.
- **PII-Free Logging:** Rotating logs exclude personal names; dataset collection uses anonymized participant IDs (`P01`, `P02`, ...) with raw video disabled by default.

## Planned Phase 2E Controls
- `SafeRide_Data/` separation between original `Evidence/` and `Training_Data/`.
- SHA-256 digests, signed manifests, hash-chained audit logs, AES-256-GCM encryption at rest, Windows DPAPI key protection, and independent backup support.
