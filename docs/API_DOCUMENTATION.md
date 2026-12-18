# SafeRide AI — API Documentation

> **Current Stage (Phase 2A):** Internal typed Python service interfaces + Qt `EventBus` signals. FastAPI HTTP/WebSocket endpoints will be added in **Phase 2F** without altering core AI/incident contracts.

## Internal Contracts (Active)
- `app.core.types`: `CameraDeviceInfo`, `FramePacket`, `PersonDetection`, `PersonTrack`, `TrackVisibilityState` (`OBSERVED`, `PREDICTED`, `LOST`), `PoseObservation`, `MonitoringSnapshot`.
- `app.incidents.schemas`: `Incident`, `IncidentStatus`, `AlertSource`, `Phase2AlertPayload` (transport-agnostic dict emitted via `EventBus.emit_phase2_event`).
- `app.camera.camera_manager.CameraManager`: `discover_usb_cameras()`, `add_camera(camera_id, ...)`, `start_all()`, `stop_all()`, `get_latest_frames()`.
