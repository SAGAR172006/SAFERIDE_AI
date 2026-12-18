# SafeRide AI — SQLite Database Schema

> Database file: `data/saferide_ai.db` (SQLite WAL mode). Large media stays on filesystem; SQLite stores metadata only.

## Current Tables (Phase 1 Active)
1. **`incidents`**: `incident_id (PK)`, `timestamp`, `detected_gesture`, `recognition_engine`, `alert_source`, `status`, `metadata_json`, `acknowledged_at`, `resolved_at`, `notes`.
2. **`evaluation_runs`**: `run_id (PK)`, `created_at`, `model_name`, `architecture`, `dataset_name`, `split_name`, `sample_count`, `accuracy`, `precision_macro`, `recall_macro`, `f1_macro`, `false_positives`, `false_negatives`, `false_alarms_per_hour`, `completion_to_alert_ms`, `confusion_matrix_json`, `notes`.
3. **`operational_sessions`**: `session_id (PK)`, `started_at`, `ended_at`, `duration_sec`, `avg_camera_fps`, `avg_inference_fps`, `avg_latency_ms`.
4. **`evidence_records`**: `evidence_id (PK)`, `incident_id`, `camera_id`, `timestamp`, `detected_gesture`, `status`, `image_path`, `manifest_path`, `sha256`, `latitude`, `longitude`, `location_accuracy_m`, `location_source`, `acknowledged_at`, `gemini_summary`.

## Planned Phase 2 Additions (Phases 2D–2F)
- `cameras`, `tracks` (temporary session IDs), `observations`, `locations`, `audit_events`, `feedback`, `annotations`, `dataset_versions`, `model_versions`.
