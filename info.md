# SafeRide AI --- Project Information and Architecture

**Document:** `info.md`\
**Project:** SafeRide AI\
**Purpose:** End-to-end project explanation, technology stack,
application design, and finalized architecture\
**Deployment target:** Local Windows desktop application

------------------------------------------------------------------------

## 1. Project Overview

SafeRide AI is an AI-powered, multi-camera passenger safety and
incident-management system. It monitors people through connected USB
cameras, recognizes defined distress gestures, analyzes body movement
and other visible contextual cues, and alerts a human operator when an
emergency is detected.

The project is more than a hand-gesture recognition model. It combines:

1.  **Visual perception** --- detecting people and interpreting
    observable gestures, pose, movement and visual context.
2.  **Situation awareness** --- combining signals over time to
    distinguish potential emergencies from ordinary activity.
3.  **Incident response** --- creating an incident record and alerting
    an operator.
4.  **Evidence management** --- preserving incident evidence locally
    with integrity checks and access controls.
5.  **Controlled model improvement** --- collecting reviewed samples and
    annotations for future training.

The core system is designed to operate locally without requiring cloud
AI services for its primary monitoring, detection, incident-management
or evidence workflows.

### 1.1 Finalized project decisions

  -----------------------------------------------------------------------
  Area                                Final decision
  ----------------------------------- -----------------------------------
  Camera environments                 Multiple environments, with
                                      configurable camera placement

  Camera connectivity                 USB webcams only for the initial
                                      version

  Deployment                          Local Windows desktop application

  AI processing                       Adaptive inference scheduling

  Emergency response                  Alert a human operator/control room

  People tracking                     Up to 5 people per camera initially

  Data storage                        Event-based evidence storage + capped
                                      every-2s unpaused incoming training
                                      sampling (approved 2026-12-18)

  Evidence and training               Separate local folders (`SafeRide_Data/`)

  Evidence integrity                  SHA-256 hashes, signed manifests
                                      and hash-chained audit logs

  Evidence confidentiality            Encryption at rest and access
                                      controls

  Evidence recovery                   Independent backups where available

  Evidence interface                  Dedicated `Evidence` tab (left:
                                      camera-id/timestamped image tiles;
                                      right: idle Leaflet/OSM map zooming
                                      to pin on click; manual Dataset &
                                      Training tab removed 2026-12-18)

  Map                                 Leaflet with OpenStreetMap

  Face processing                     Face landmarks/visibility only; no
                                      facial identification

  Optional Gemini API                 User-configured optional `GEMINI_API_KEY`
                                      for environment/situation context &
                                      assisted dataset labeling (local
                                      real-time detection remains offline-first;
                                      approved 2026-12-18)
  -----------------------------------------------------------------------

**Scope clarification:** "Multiple environments" means the application
should support different USB-camera placements and configurable
profiles. The initial version accepts USB cameras connected to the
computer running SafeRide AI. IP/RTSP camera connectivity is not
included in the initial scope.

The five-person limit is initially per camera. Actual throughput must be
measured on the target laptop and adjusted if necessary.

------------------------------------------------------------------------

# 2. End-to-End Working

## 2.1 USB camera initialization and management

The application starts by initializing configured USB cameras.

Examples of camera placements include:

-   Vehicle cabin cameras.
-   Public transport interior cameras.
-   Fixed indoor CCTV-style cameras.
-   Other supported environments using USB webcams.

Each camera is assigned a unique `camera_id`.

The Camera Manager is responsible for:

-   Discovering and opening configured USB cameras.
-   Reading frames from each camera.
-   Maintaining camera-specific configuration.
-   Monitoring connection state, frame rate and frame quality.
-   Detecting camera disconnections and attempting reconnection.
-   Reporting camera health to the Control Center.
-   Providing frames to the processing pipeline.

The system should support configurable camera resolution and frame rate.
The actual settings must be selected through hardware testing because
some webcams may fail or perform poorly at higher resolutions.

## 2.2 Frame capture and preprocessing

Captured frames are passed through a preprocessing pipeline before AI
inference.

The preprocessing module may perform:

-   Resolution normalization.
-   Brightness and contrast assessment.
-   Gamma correction.
-   CLAHE-based local contrast enhancement.
-   Noise reduction.
-   Low-light enhancement.
-   Overexposure assessment.
-   Optional image upscaling.
-   Blur and frame-quality checks.

The system must preserve the original camera frames separately from
enhanced inference frames. Enhanced frames can help AI inference, but
original frames should remain the source of record for evidence.

Software enhancement cannot recover detail that was never captured or
restore information lost through completely clipped highlights. If image
quality is poor, the system should lower detection confidence and report
the limitation rather than imply certainty.

## 2.3 Multi-person detection

A person-detection model processes frames and identifies visible people.

Each detection includes information such as:

-   Bounding box.
-   Detection confidence.
-   Frame timestamp.
-   Camera ID.

The system initially supports tracking up to five people per camera.

The person detector should be lightweight enough to run within the
laptop's resource limits. The model and inference resolution must be
benchmarked before being finalized.

## 2.4 Multi-person tracking

The tracker assigns a temporary ID to each detected person, for example:

-   `TRACK_001`
-   `TRACK_002`
-   `TRACK_003`

Each track maintains:

-   Bounding box and center position.
-   Movement history.
-   Detection confidence.
-   Visibility status.
-   Associated pose and hand observations.
-   Last observed timestamp.

These are temporary tracking identifiers, not real-world identities. The
system does not require facial recognition or persistent identification
across sessions.

### Partial visibility and occlusion

When a person is briefly hidden behind another person or an object, the
tracker may predict their likely position for a short period and attempt
reacquisition.

The system must distinguish:

-   **Observed:** directly detected in the current frame.
-   **Predicted:** estimated during a brief occlusion.
-   **Lost:** no longer reliably tracked.

Prediction confidence should decay over time. Predicted positions must
not be treated as observations, ground-truth labels or sufficient
evidence for an emergency by themselves. If the track cannot be reliably
reacquired, its state becomes lost or unknown.

## 2.5 Per-person AI analysis

Each tracked person is analyzed through a set of AI components. These
components should run concurrently where practical, subject to adaptive
scheduling and hardware capacity.

### A. Hand gesture recognition

The hand gesture component detects hand landmarks and recognizes the
project's defined emergency gestures.

It should:

-   Reuse the existing Phase 1 MediaPipe hand-tracking foundation where
    suitable.
-   Recognize gestures from sequences where required, not just isolated
    frames.
-   Distinguish a defined help signal from ordinary gestures such as a
    normal open palm.
-   Track confidence and gesture completion.
-   Associate observations with the correct temporary person track.

### B. Body pose and movement analysis

The pose and movement component analyzes body keypoints and temporal
movement patterns.

Potential observations include:

-   Falls.
-   Rapid irregular movement.
-   Possible struggling.
-   Abrupt changes in body position.
-   Sustained unusual movement.

Movement alone is ambiguous. Dancing, playing, exercising or ordinary
movement must not automatically be classified as violence or an
emergency. Movement should be interpreted with other visual signals and
temporal context.

### C. Face and head analysis

Face processing is limited to observable visual information, such as:

-   Face visibility.
-   Head orientation.
-   Facial landmarks.
-   Head movement.
-   Mouth visibility or possible obstruction.

The system must not infer a person's emotional state or emergency status
solely from facial appearance. It does not perform facial recognition or
identity matching.

### D. Possible restraint and obstruction cues

The system may identify visible indicators such as:

-   Possible wrist restraint.
-   Hands held behind the back.
-   Possible mouth obstruction.

These are uncertain visual cues, not proof of restraint, assault or
gagging. For example, hands behind the back do not establish that the
hands are tied. Such cues should be corroborated by other evidence or
sent for human review.

## 2.6 Adaptive AI processing engine

The adaptive scheduler controls how available processing resources are
allocated.

Its responsibilities include:

-   Prioritizing emergency-relevant tracks.
-   Adjusting inference frequency based on scene activity and risk.
-   Running detailed analysis on person crops instead of unnecessarily
    processing every full frame with every model.
-   Limiting inference queues to prevent memory growth and excessive
    latency.
-   Managing GPU and CPU workloads.
-   Reducing optional analysis when hardware resources are constrained.
-   Maintaining essential camera capture and incident functions when
    optional AI processing is throttled.

The scheduler should not starve any camera or person indefinitely. It
must use fair scheduling and health monitoring so that a quiet camera
still receives periodic analysis.

A high-priority event may receive more frequent analysis. However, a
high-confidence completed emergency gesture should trigger the alert
path immediately after recognition; it should not wait for unrelated
models.

## 2.7 Situation Awareness Engine

The Situation Awareness Engine is the decision layer of SafeRide AI.

It receives observations from gesture, pose, movement, face-visibility
and contextual components. It evaluates these observations over time
using explainable rules and confidence values.

Example initial rules:

  -----------------------------------------------------------------------
  Observation                         Initial system response
  ----------------------------------- -----------------------------------
  Complete, high-confidence help      Immediate emergency alert
  gesture                             

  Ordinary open palm                  No emergency by itself

  Rapid movement alone                Continue observation and evaluate
                                      context

  Possible restraint cue alone        Candidate cue; do not claim
                                      confirmed restraint

  Fall followed by continued abnormal High-priority candidate
  movement                            

  Possible restraint cue combined     High-priority emergency candidate
  with distress gesture               

  Face not visible                    No conclusion from face information

  Partial body visibility             Continue tracking with reduced
                                      confidence

  Track lost                          Mark unknown; do not invent
                                      observations
  -----------------------------------------------------------------------

For ambiguous cases, the system uses temporal verification and multi-cue
fusion. The target is a maximum five-second verification budget from the
first sufficiently observable emergency cue. A complete, high-confidence
help gesture bypasses additional checks.

This five-second target is an engineering requirement to validate
through testing, not a claim of already demonstrated performance. Human
acknowledgment must not delay the initial alert.

The engine should produce an explainable result containing:

-   Camera ID.
-   Temporary person track ID.
-   Triggering cues.
-   Confidence values.
-   Observation timestamps.
-   Verification decision.
-   Reason for the decision.

## 2.8 Incident creation and operator alert

When the decision engine confirms an emergency, the Incident Manager
immediately creates an incident.

The incident record should include:

-   Unique incident ID.
-   Camera ID.
-   Temporary person track ID.
-   Incident category and trigger type.
-   Detection/event timestamp.
-   Confidence and supporting observations.
-   Initial incident status.
-   Evidence references.
-   GPS status and location when available.
-   Operator acknowledgment timestamp and status.

The system then alerts the operator/control room.

The operator interface should show:

-   Incident ID and category.
-   Camera and tracked person.
-   Detection time.
-   Triggering observations and confidence.
-   Snapshot or video preview when available.
-   GPS coordinates and accuracy when available.
-   Acknowledgment controls and incident status.

**Priority rule:** The emergency alert must not wait for GPS
acquisition, evidence hashing, encryption or video finalization. Those
operations continue asynchronously after the incident has been created
and the alert path has started.

## 2.9 GPS and incident map

The Location Service obtains location information from a supported
source.

For reliable moving-vehicle location, a dedicated GNSS receiver or a
paired smartphone location source is preferable. A laptop's ordinary
location service may not provide reliable vehicle coordinates.

Each location record should contain:

-   Latitude and longitude.
-   Accuracy radius.
-   Location timestamp.
-   Location source.
-   Associated incident ID.

Leaflet provides the interactive map, with OpenStreetMap as the map
data/tile source subject to its attribution and usage policies.

Each incident can appear as a map marker. Selecting the marker opens the
corresponding incident record.

If GPS is unavailable, the incident is still created and alerted. Its
location state should be shown as pending or unavailable. The incident's
event location must not be replaced by the operator's later
acknowledgment location. If useful, acknowledgment location can be
stored separately.

## 2.10 Local evidence capture and storage

All evidence and training data are stored locally in separate
directories.

Proposed directory layout:

``` text
SafeRide_Data/
│
├── Evidence/
│   └── YYYY/
│       └── MM/
│           └── INCIDENT_ID/
│               ├── original/
│               ├── clips/
│               ├── snapshots/
│               └── manifest.json
│
├── Training_Data/
│   ├── incoming/
│   ├── reviewed/
│   ├── rejected/
│   ├── annotations/
│   └── dataset_versions/
│
├── Incident_Records/
│
├── Integrity_Logs/
│
├── Backups/
│
└── Exports/
```

Original incident evidence must not be silently overwritten by edited,
cropped, annotated or training-ready versions. Derived files should be
stored separately and linked to their source evidence.

Evidence capture should use a short-lived rolling frame buffer and
event-triggered saving where appropriate. Continuous passenger recording
or indefinite retention should not be assumed. Collection, retention,
access and deletion policies must be defined for the deployment
environment.

## 2.11 Evidence integrity and security

SafeRide AI includes an Evidence Management and Integrity System.

**SHA-256 is a cryptographic hash function, not encryption.** It
produces a digest that can be used to detect changes to a file. It
cannot prevent someone from deleting a file.

For each evidence file, the system should:

1.  Save the original evidence.
2.  Calculate its SHA-256 digest.
3.  Create a manifest containing the file identity, digest and incident
    metadata.
4.  Digitally sign the manifest.
5.  Add an entry to a hash-chained audit log.
6.  Encrypt evidence at rest.
7.  Back up evidence to a separate protected destination according to
    policy.

When evidence is viewed or exported, the application can recalculate the
digest and compare it with the recorded value.

Possible integrity states:

-   **Verified:** calculated hash matches the recorded hash and
    signature checks pass.
-   **Modified:** file digest does not match the recorded digest.
-   **Missing:** expected evidence file cannot be found.
-   **Signature invalid:** manifest signature verification fails.
-   **Unverified:** verification has not yet completed or required
    metadata is unavailable.

Recommended controls:

-   SHA-256 for file integrity.
-   Hash chaining for audit-log tamper evidence.
-   Digital signatures for manifest authenticity.
-   AES-256-GCM for evidence confidentiality at rest.
-   Windows-protected key storage where feasible.
-   Least-privilege access controls.
-   Independent backups.

A local administrator may still be able to delete evidence, logs,
backups and keys if they control the entire machine. A purely local
system cannot guarantee that evidence is impossible to erase.
Independent backups and externally anchored integrity records provide
stronger protection. The application should describe the system as
tamper-evident and recoverable, not tamper-proof.

The normal manager interface should not expose an ordinary delete
action. Any authorized retention-based disposal process must be explicit
and audited.

## 2.12 Control Center application

The Control Center is the main interface for operators and authorized
managers.

It provides:

-   Overall system status.
-   Live camera monitoring.
-   Active and historical incidents.
-   Incident map.
-   Evidence viewing and verification.
-   Training-data review.
-   Audit and integrity information.
-   Camera, storage and model settings.

The frontend must access evidence through authorized backend operations
rather than directly manipulating the evidence directory.

## 2.13 Feedback and controlled model improvement

The system provides separate feedback actions:

-   **Thumbs up:** detection was useful or correct.
-   **Thumbs down:** detection was incorrect or a false alarm.
-   **Report missed detection:** the system failed to detect an event.

A thumbs-down response is not the same as a missed detection.

For a missed event, the system can retrieve relevant frames from a
short-lived rolling buffer if they are still available. An authorized
reviewer can annotate the missed person, hand, object or region.

Annotations should become structured labels, such as:

-   Bounding boxes.
-   Polygons or masks.
-   Keypoints.
-   Class labels.
-   Track IDs.
-   Timestamps.
-   Source camera and evidence references.

Samples must be reviewed and assigned to versioned datasets before
retraining. The production model must not be automatically retrained
from every feedback action.

Training data must remain separate from original incident evidence.
Privacy, consent/notice, retention and deletion requirements must be
considered for every deployment.

------------------------------------------------------------------------

# 3. Technology Stack

The stack is selected for a local Windows deployment and the existing
laptop hardware. The exact model sizes, inference resolutions and
concurrency settings must be benchmarked.

## 3.1 Frontend and desktop application

  Technology     Responsibility
  -------------- ------------------------------------------
  React          Component-based Control Center interface
  TypeScript     Type-safe frontend code
  Vite           Frontend development and build tooling
  Tailwind CSS   UI styling
  Recharts       Incident analytics and charts
  Leaflet        Interactive incident map
  Tauri          Potential Windows desktop packaging

Recommended approach: build the frontend as a React application and
package it as a Windows desktop application using Tauri. The desktop
shell should communicate with the local Python backend through
authenticated local APIs. Packaging should not expose unrestricted
filesystem access to the frontend.

## 3.2 Backend and application services

  Technology   Responsibility
  ------------ ------------------------------------------------
  Python       Main AI and backend language
  FastAPI      Local application API
  Pydantic     Request, response and configuration validation
  SQLModel     Typed database models and queries
  SQLite       Local structured database
  WebSockets   Live status and incident updates

FastAPI coordinates camera services, AI orchestration, incident
management, evidence operations and application APIs.

SQLite stores structured records and metadata. Large video and image
files remain in the local filesystem rather than being stored as
database blobs.

## 3.3 Computer vision and video

  -----------------------------------------------------------------------
  Technology                          Responsibility
  ----------------------------------- -----------------------------------
  OpenCV                              Camera capture, image processing
                                      and frame operations

  FFmpeg                              Video recording, encoding, clipping
                                      and playback preparation

  PyTorch                             Deep-learning inference and model
                                      development

  MediaPipe                           Existing hand landmark and gesture
                                      foundation

  Ultralytics YOLO small model        Initial person detection candidate

  ByteTrack                           Initial multi-object tracking
                                      candidate

  BoT-SORT                            Alternative tracker to evaluate for
                                      camera motion/occlusion

  MMPose / RTMPose                    Whole-body pose estimation
                                      candidate
  -----------------------------------------------------------------------

Model selection must be based on accuracy, latency, memory use,
licensing and deployment suitability. Do not assume that all listed
models should run simultaneously.

## 3.4 Situation awareness and decision logic

  Technology           Responsibility
  -------------------- -----------------------------------------
  Python rule engine   Explainable decision rules
  Temporal analysis    Sequence and duration verification
  NumPy                Numerical and movement calculations
  Pydantic models      Typed observations and decision outputs

The first version should use explainable, testable rules and temporal
logic. A separate large language model is not required for real-time
emergency decisions.

## 3.5 Evidence integrity and encryption

  -----------------------------------------------------------------------
  Technology                          Responsibility
  ----------------------------------- -----------------------------------
  Python `hashlib`                    SHA-256 hashing

  `cryptography`                      Digital signatures and
                                      authenticated encryption

  AES-256-GCM                         Evidence encryption at rest

  Windows DPAPI / protected key       Key protection where feasible
  facilities                          

  SQLite                              Evidence metadata and audit
                                      references

  Filesystem permissions              Restrict access to evidence folders
  -----------------------------------------------------------------------

Hashing, signing, encryption and backup are separate security controls
and must be implemented and tested independently.

## 3.6 Location and mapping

  -----------------------------------------------------------------------
  Technology                          Responsibility
  ----------------------------------- -----------------------------------
  GNSS/GPS receiver integration       Location source

  Python serial/USB integration as    Read supported GPS hardware
  appropriate                         

  Leaflet                             Interactive map UI

  OpenStreetMap                       Map tiles/data, subject to usage
                                      policy
  -----------------------------------------------------------------------

GPS integration must be tested against the exact receiver or paired
location source. The application must record location accuracy and
timestamp.

## 3.7 Development and testing tools

  -----------------------------------------------------------------------
  Technology                          Responsibility
  ----------------------------------- -----------------------------------
  Git                                 Source control

  pytest                              Backend and AI unit tests

  Playwright                          Frontend end-to-end tests

  Ruff                                Python linting and formatting

  mypy or Pyright                     Python type checking

  Windows virtual environment         Isolated Python dependencies

  CUDA-enabled PyTorch                NVIDIA GPU inference, after
                                      compatibility validation
  -----------------------------------------------------------------------

The existing machine previously reported a CPU-only PyTorch
installation. CUDA support must be installed and verified before GPU
acceleration is assumed.

------------------------------------------------------------------------

# 4. Hardware and Performance Strategy

Target development hardware:

-   Windows 11 laptop.
-   AMD Ryzen 7 7735HS.
-   NVIDIA RTX 4050 Laptop GPU with 6 GB VRAM.
-   16 GB system RAM.

The application should be optimized for this hardware baseline.

Recommended principles:

1.  Start with lightweight detection and pose models.
2.  Use one shared person-detection model where possible.
3.  Use person crops for detailed hand and pose inference.
4.  Use adaptive inference scheduling.
5.  Limit concurrent GPU workloads.
6.  Limit queue lengths and release unused model memory.
7.  Keep camera capture and event recording independent of optional AI
    inference.
8.  Use CPU fallback when GPU inference is unavailable.
9.  Benchmark each camera count and person count.
10. Report FPS, latency, dropped frames, VRAM, RAM and CPU usage.

Do not promise a fixed FPS until the complete pipeline is tested with
the selected cameras and models.

------------------------------------------------------------------------

# 5. Application Design

## 5.1 Design direction

SafeRide AI should look like a professional security operations and
incident-management application.

Design principles:

-   Dark, high-contrast control-center interface.
-   Clear visual hierarchy.
-   Persistent navigation.
-   Prominent emergency and camera-health status.
-   Dense information presented without clutter.
-   Consistent incident status colors.
-   Accessible typography and controls.
-   Responsive layouts for different desktop window sizes.

The interface should prioritize fast operator understanding over
decorative visual effects.

## 5.2 Main application layout

The desktop application should have three persistent regions:

1.  **Left sidebar:** navigation between application modules.
2.  **Top status bar:** system health, time, camera connection status
    and active alert count.
3.  **Main workspace:** content for the selected page.

### Main navigation

  -----------------------------------------------------------------------
  Navigation item                     Purpose
  ----------------------------------- -----------------------------------
  Dashboard                           Overall system status and incident
                                      summary

  Live Monitoring                     USB camera feeds and AI tracking
                                      overlays

  Incident Map                        Geographic incident visualization

  Incidents                           Active, acknowledged and historical
                                      incidents

  Evidence                            Evidence search, tile preview,
                                      camera-id/timestamp & Leaflet map pin

  Audit & Integrity                   Hash, signature, audit and backup
                                      status

  Settings                            Camera, model, storage, security,
                                      optional Gemini API & app configuration
  -----------------------------------------------------------------------

## 5.3 Dashboard

The Dashboard should display:

-   Connected cameras.
-   Disconnected cameras.
-   People currently tracked.
-   Active incidents.
-   Unacknowledged incidents.
-   Historical incident count.
-   Evidence verification status.
-   AI model health.
-   CPU, RAM and GPU utilization.
-   Incident trends over time.

Active emergencies should be prominent. Ordinary system metrics should
not be styled as warnings.

## 5.4 Live Monitoring

The Live Monitoring page should provide a configurable camera grid.

Each camera tile should display:

-   Camera name and ID.
-   Live video.
-   Person bounding boxes.
-   Temporary track IDs.
-   Gesture and movement indicators.
-   Camera connection status.
-   FPS and processing status.

Selecting a camera should open a larger view and a side panel containing
per-person observations and recent events.

The UI should distinguish actual observations from predicted tracks and
lost tracks.

## 5.5 Incident Map

The Incident Map should show incident markers and a corresponding
incident list.

Selecting a marker should display:

-   Incident ID.
-   Event time.
-   Camera ID.
-   Incident category.
-   GPS accuracy.
-   Location source.
-   A link to the incident and evidence record.

Incidents with unavailable GPS should remain accessible in the incident
list and should not be assigned invented coordinates.

## 5.6 Incidents page

The Incidents page should support:

-   Active and historical incident lists.
-   Filtering by date, category, camera and status.
-   Incident detail view.
-   Triggering observations and confidence.
-   Event and acknowledgment timestamps.
-   Operator acknowledgment.
-   Evidence and map links.

Incident status should have clearly defined transitions, such as
detected, alert sent, acknowledged, under review, resolved and archived.

## 5.7 Evidence & Incidents page

This is the dedicated evidence management workspace.

Recommended three-column layout:

  Region   Contents
  -------- -----------------------------------------------------
  Left     Incident search, filters and incident list
  Center   Image/video preview and playback
  Right    Metadata, location, timestamps and integrity status

Manager actions:

-   View evidence.
-   Verify file integrity.
-   Verify manifest signature.
-   View audit history.
-   Open the incident on the map.
-   Export an evidence package with its metadata and manifest.

The ordinary manager interface should not provide a normal delete
action. Retention-based disposal, if permitted, should require an
authorized and audited workflow.

## 5.8 Training Data page

The Training Data page should provide:

-   Incoming samples.
-   Approved samples.
-   Rejected samples.
-   Missed detection reports.
-   Annotation workspace.
-   Bounding-box and polygon tools.
-   Keypoint annotation.
-   Dataset versions.
-   Model training history.
-   Evaluation metrics.

The reviewer should be able to trace each training sample to its source
and review status without altering original incident evidence.

## 5.9 Audit & Integrity page

This page should show:

-   Evidence hash verification results.
-   Manifest signature verification.
-   Hash-chain verification.
-   Missing or modified files.
-   Evidence viewing and export history.
-   Backup status.
-   Key-management status.
-   Authorized retention and disposal events.

## 5.10 Settings page

Settings should include:

-   USB camera discovery and configuration.
-   Camera names and environment profiles.
-   Resolution and frame rate.
-   Maximum tracked people per camera.
-   Adaptive processing policy.
-   AI model selection and thresholds.
-   Storage location.
-   Evidence retention policy.
-   Encryption and key status.
-   Backup destination and schedule.
-   Operator alert configuration.
-   Privacy and access controls.

------------------------------------------------------------------------

# 6. Internal Software Architecture

The application should be modular. Each module should have a defined
responsibility and typed inputs/outputs.

``` text
backend/
│
├── main.py
│
├── camera/
│   ├── camera_manager.py
│   ├── usb_discovery.py
│   ├── frame_capture.py
│   └── camera_health.py
│
├── vision/
│   ├── preprocessing.py
│   ├── person_detector.py
│   ├── multi_person_tracker.py
│   ├── hand_gesture.py
│   ├── pose_estimator.py
│   ├── face_landmarks.py
│   └── restraint_detection.py
│
├── scheduler/
│   ├── adaptive_scheduler.py
│   ├── resource_monitor.py
│   └── inference_queue.py
│
├── intelligence/
│   ├── situation_engine.py
│   ├── temporal_verification.py
│   ├── confidence.py
│   └── incident_rules.py
│
├── incidents/
│   ├── incident_manager.py
│   ├── alert_manager.py
│   └── acknowledgment.py
│
├── location/
│   ├── gps_manager.py
│   └── location_history.py
│
├── evidence/
│   ├── evidence_manager.py
│   ├── hashing.py
│   ├── signatures.py
│   ├── encryption.py
│   ├── audit_log.py
│   └── backup_manager.py
│
├── training/
│   ├── feedback_manager.py
│   ├── annotation_manager.py
│   ├── dataset_manager.py
│   └── model_evaluation.py
│
├── database/
│   ├── models.py
│   ├── database.py
│   └── repositories.py
│
└── api/
    ├── cameras.py
    ├── incidents.py
    ├── evidence.py
    ├── training.py
    └── system.py
```

Proposed frontend structure:

``` text
frontend/
│
├── src/
│   ├── app/
│   ├── components/
│   ├── layouts/
│   ├── pages/
│   │   ├── Dashboard/
│   │   ├── LiveMonitoring/
│   │   ├── IncidentMap/
│   │   ├── Incidents/
│   │   ├── Evidence/
│   │   ├── TrainingData/
│   │   ├── AuditIntegrity/
│   │   └── Settings/
│   ├── services/
│   ├── hooks/
│   ├── types/
│   └── styles/
│
└── package.json
```

The React frontend communicates with the local backend through
controlled APIs and WebSocket events. It should not have unrestricted
direct access to evidence folders.

------------------------------------------------------------------------

# 7. Core Data Model

The initial SQLite database should include the following logical
entities:

  -----------------------------------------------------------------------
  Entity                              Purpose
  ----------------------------------- -----------------------------------
  Camera                              Camera configuration and health

  Incident                            Main incident record and status

  Track                               Temporary person-track information
                                      associated with an incident

  Observation                         Gesture, pose, movement and
                                      contextual observations

  Evidence                            File path, type, digest and
                                      manifest reference

  Location                            Coordinates, accuracy, source and
                                      timestamp

  Acknowledgment                      Operator identity/reference and
                                      acknowledgment time

  Audit Event                         Evidence access, export,
                                      verification and administrative
                                      actions

  Feedback                            Thumbs-up/down and missed-detection
                                      reports

  Annotation                          Structured labels for reviewed
                                      samples

  Dataset Version                     Versioned training-data collection

  Model Version                       Model identity, version and
                                      evaluation metadata
  -----------------------------------------------------------------------

Large image and video content should remain in the filesystem. SQLite
should store metadata, paths and integrity references.

------------------------------------------------------------------------

# 8. Development Roadmap

  -----------------------------------------------------------------------
  Stage                   Work package            Main outcome
  ----------------------- ----------------------- -----------------------
  Phase 1                 Existing hand-tracking  Base gesture detection
                          foundation              and monitoring

  Phase 2A                Multi-person detection  Per-person tracks, pose
                          and tracking            and occlusion handling

  Phase 2B                Context-aware AI        Gesture refinement,
                                                  movement and visual
                                                  cues

  Phase 2C                Situation Awareness     Explainable multi-cue
                          Engine                  decisions and
                                                  verification

  Phase 2D                Incident and GPS        Operator alerts,
                          management              incident records and
                                                  map

  Phase 2E                Evidence Management     Local evidence,
                                                  integrity, encryption,
                                                  audit and viewer

  Phase 2F                Training and feedback   Annotation, dataset
                                                  management and
                                                  controlled retraining

  Phase 2G                Integration and         End-to-end reliability
                          validation              and performance testing
  -----------------------------------------------------------------------

Development should proceed incrementally. Each module should be tested
independently before integration.

------------------------------------------------------------------------

# 9. Testing and Evaluation

The project must be evaluated using measurable results rather than
simply confirming that the application launches.

  -----------------------------------------------------------------------
  Area                                Metrics
  ----------------------------------- -----------------------------------
  Gesture recognition                 Precision, recall, F1-score and
                                      confusion matrix

  Person detection                    Precision, recall and detection
                                      confidence

  Tracking                            ID switches, track continuity and
                                      tracking accuracy

  Emergency detection                 True-positive rate and
                                      false-positive rate

  Response latency                    Time from observable cue to
                                      operator alert

  Video pipeline                      FPS, dropped frames and processing
                                      latency

  Resource usage                      CPU, RAM and VRAM

  GPS                                 Coordinate accuracy, availability
                                      and fix age

  Evidence integrity                  Hash and signature verification
                                      results

  Reliability                         Camera disconnections, reconnection
                                      and storage failures
  -----------------------------------------------------------------------

Test scenarios should cover:

-   Different lighting conditions.
-   Different camera angles and distances.
-   Different passenger counts up to the supported limit.
-   Occlusion and partial visibility.
-   Normal gestures that resemble emergency gestures.
-   Emergency gesture sequences.
-   Falls and ambiguous movements.
-   Camera disconnection and reconnection.
-   GPS unavailable or inaccurate.
-   Evidence modification, missing files and backup recovery.
-   High CPU/RAM/VRAM utilization.

The five-second verification target and any accuracy or FPS targets must
be measured on representative test data and hardware.

------------------------------------------------------------------------

# 10. Privacy, Safety and Operational Requirements

SafeRide AI processes sensitive camera footage. Privacy and security
must be part of the architecture, not an afterthought.

Requirements include:

-   Visible camera monitoring status and appropriate notice/consent for
    the deployment.
-   Local processing wherever practical.
-   No facial identification.
-   Temporary tracking IDs rather than persistent person identities.
-   Restricted access to incident evidence.
-   Encryption at rest and protected key handling.
-   Defined retention and deletion policies.
-   Independent backups.
-   Audit records for evidence viewing, exporting and administrative
    operations.
-   Human review for ambiguous incidents.
-   Dataset review before model retraining.
-   Appropriate legal and privacy review before real-world deployment.

The system is an operator-assistance and incident-alerting tool. Visual
indicators such as unusual movement, possible restraint or mouth
obstruction are not definitive proof of an emergency or crime. The
interface must communicate uncertainty clearly.

------------------------------------------------------------------------

# 11. Final Architecture Summary

SafeRide AI will be a local-first Windows desktop application with USB
camera inputs, a Python-based computer-vision backend and a React-based
Control Center.

Its pipeline is:

**USB cameras → frame preprocessing → person detection → multi-person
tracking → per-person gesture/pose/context analysis → adaptive inference
scheduling → Situation Awareness Engine → Incident Manager → immediate
operator alert → asynchronous GPS and evidence processing → local secure
evidence storage → Control Center and controlled training workflow.**

The defining architectural decisions are:

1.  Multiple configurable camera environments, using USB cameras in the
    initial release.
2.  Up to five tracked people per camera initially.
3.  Adaptive processing to manage the laptop's limited compute
    resources.
4.  Explainable, multi-cue emergency decisions with a five-second
    maximum verification target for ambiguous cases.
5.  Immediate operator alerting without waiting for GPS or evidence
    finalization.
6.  Local event-based evidence and separate training-data storage.
7.  Tamper-evident evidence records using SHA-256, signatures and
    hash-chained audit logs.
8.  Encryption, access controls and independent backups.
9.  A dedicated desktop Control Center for live monitoring, incidents,
    maps, evidence, training and audit.
10. Measurable validation of detection quality, response time,
    reliability and resource use.

**This document defines the agreed project direction and proposed
implementation architecture. It does not imply that every listed module
has already been implemented or validated.**
