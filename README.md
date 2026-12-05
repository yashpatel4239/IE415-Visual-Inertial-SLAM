# Visual-Inertial SLAM with ArUco Landmark Anchors


A smartphone records camera frames and IMU data while walking through a room that has ArUco markers on the wall. A Python backend fuses them in a 15-state error-state EKF. Mapped markers provide pose constraints in the marker-0 world frame, helping limit inertial drift when valid marker observations are available. A React dashboard shows the map, trajectory and evaluation.

---

**Course:** IE415 – Control of Autonomous Systems  
**Group 8:** Patel Yash (202401109), Patel Rashi (202401154), Priyanshi Kotadiya (202401097)

## 1. Results at a glance

Three recordings of about 55 s each (OPPO F25 Pro, 1920x1440, 10 cm DICT_4X4_50 markers, IDs 0-9, centres 135 cm above the floor).

| Run | IMU only, marker-reference error at 20 s | EKF without markers, 20 s | EKF with markers, 5 / 10 / 20 s | Mean pre-update re-observation residual | RMSE in-sample / hold-out |
|-----|------|------|------|------|------|
| Run 1 | 83.4 m | 89.3 m | 0.04 / 0.16 / 0.16 m | 3.00 m, 9.6 deg | 0.26 / 0.35 m |
| Run 2 | 78.4 m | 48.4 m | 0.04 / 0.17 / 0.09 m | 1.13 m, 4.8 deg | 0.11 / 0.13 m |
| Run 3 | 261.6 m | 222.8 m | 0.15 / 0.30 / 0.33 m | 1.01 m, 6.8 deg | 0.19 / 0.23 m |

How to read this:
- Drift is measured against marker-based poses, **not** against an external ground truth (none was available). ATE is therefore not reported.
- The only independent check is a tape measurement: marker 0 to marker 3 = 2.60 m.
- Hold-out leaves out every 4th observation; neighbouring frames are close in time, so hold-out is optimistic.
- Run 3 built its own map. Markers 1 and 2 agree with Run 1 to 0.13 m, but markers 5-9 differ by 1.5-2.8 m, because far markers rest on IMU bridging. This is not relocalization against a saved map.

See the submitted technical report for the full discussion and limitations.

---

## 2. System overview

```
Android app (Kotlin, CameraX/Camera2 + sensors)
    | dataset ZIP (images + IMU CSV + manifest)
    v
FastAPI backend (Python)
    calibration -> vision (ArUco) -> room mapping -> ES-EKF -> evaluation
    | REST API
    v
React dashboard (Vite, TypeScript, Three.js)
```

| Component | Technology | Role |
|-----------|-----------|------|
| `android/` | Kotlin, Jetpack Compose, CameraX/Camera2 | Records frames, accelerometer, gyroscope with one shared clock (CLOCK_BOOTTIME), exports a ZIP |
| `backend/` | Python 3.10+, FastAPI, OpenCV, NumPy, SciPy | Ingestion, calibration, marker detection, mapping, EKF, evaluation |
| `frontend/` | React 18, Vite, TypeScript, Tailwind, Three.js | Upload, 2D/3D map, trajectories, evaluation tables |

### Key ideas
- **World frame = marker 0** (x right, y down, z out of the wall).
- **ES-EKF, 15-dimensional error state**: position, velocity, orientation, accelerometer bias, gyroscope bias. Midpoint IMU propagation, right-multiplicative rotation error, Joseph-form covariance update.
- **Marker update**: residual `r = [p_meas - p_hat ; Log(R_hat^T R_meas)]`, measurement noise scaled by reprojection error.
- **Room map**: marker poses `W_T_M = W_T_C * C_T_M` chained from marker 0; SE(3) averaging of repeated observations; when two markers are never visible together the IMU bridges the gap. IPPE_SQUARE pose per marker.
- **Calibration**: checkerboard intrinsics (RMSE 0.74 px, fx about 1461.5 px, k3 fixed), focus locked at 0.667 diopters, scale check 0.97 m measured at 1.00 m; camera-to-IMU rotation R_cb verified with 2.55 deg held-out error; lever arm t_cb assumed zero.
- **Visual odometry** is implemented as a separate monocular, scale-free module and is **not** fused into the ES-EKF. The main quantitative baselines are IMU dead-reckoning and ES-EKF without marker updates.

---

## 3. Repository layout

```
.
|-- android/                  Android app (Gradle, Kotlin)
|-- backend/
|   |-- app/
|   |   |-- api/              REST endpoints
|   |   |-- core/             config, storage paths
|   |   |-- models/           pydantic schemas
|   |   |-- services/         calibration, dataset, es_ekf, evaluation,
|   |   |                     extrinsic_calibration, imu, mapping, sync,
|   |   |                     vision, visual_odometry
|   |   `-- main.py           FastAPI app
|   |-- tests/                pytest suite
|   |-- requirements.txt
|   `-- run_server.py
|-- frontend/                 React dashboard
|-- docs/dataset_specification.md
|-- scripts/                  helper scripts
|-- benchmark_results/        exported evaluation results
`-- datasets/                 (not committed) legacy datasets
```

The original development machine stores runtime data outside the repository at `F:\IE415_DATA\` (`uploads/`, `extracted/`, `temp/`). Before starting the backend on another machine, check the storage configuration in `backend/app/core/` and set a writable local data directory if needed. Do not assume that an F: drive exists.

---

## 4. Prerequisites

| Tool | Version | Needed for |
|------|---------|-----------|
| Python | 3.10+ | backend |
| Node.js | 18+ | dashboard |
| JDK | **17** | building the Android app with the project Gradle configuration |
| Android SDK | API 34 | building the app |
| ADB | any | installing the APK, pulling datasets |

---

## 5. Run it

### 5.1 Backend

```powershell
# from the project root
python -m pip install -r backend/requirements.txt

# keep this terminal open
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
API: http://127.0.0.1:8000 - Swagger UI: http://127.0.0.1:8000/docs

> Run the module command **from the project root** (the folder containing `backend/` and `frontend/`). Direct execution of `python backend\run_server.py` can cause `ModuleNotFoundError: backend` even from the project root. If needed in PowerShell, set `$env:PYTHONPATH = (Get-Location).Path` before repeating the Uvicorn command. Check `/docs` after the server starts successfully.

### 5.2 Dashboard

Open a second terminal in the project root while the backend is running.

```powershell
cd frontend
npm install
npm run dev
```
Open the URL printed by Vite (normally http://localhost:5173). The backend must be running.

### 5.3 Android app

```powershell
# From the project root. Replace the example with your actual JDK 17 installation.
$env:JAVA_HOME = "C:\path\to\jdk-17"
$env:Path = "$env:JAVA_HOME\bin;$env:Path"
cd android
.\gradlew.bat assembleDebug
# APK (relative to the current android directory):
# app/build/outputs/apk/debug/app-debug.apk
```
Install on a phone with USB debugging enabled. Run the following from the `android/` directory after building:
```powershell
adb devices
adb install -r .\app\build\outputs\apk\debug\app-debug.apk
```
If a prebuilt `app-debug.apk` is supplied separately, it can also be installed using `adb install -r` followed by its actual file path.

### 5.4 Tests

Open a terminal in the project root.

```powershell
python -m pytest backend/tests -v
```
Test coverage includes: ingestion, timebase, sync, calibration, extrinsics, vision, IMU, visual odometry, room mapping, ES-EKF, evaluation, storage paths.

---

## 6. Using the system (end to end)

### 6.1 Prepare the room
1. Print 10 markers from **DICT_4X4_50**, IDs 0-9, at **exactly 10 cm** side length (measure the black square, print at 100 % scale).
2. Stick them on the wall with centres **135 cm above the floor**. Marker 0 defines the world origin.
3. Measure at least one real distance (we used marker 0 to marker 3 = 2.60 m) for a sanity check.

### 6.2 Calibrate the camera (once per phone)
1. Print a **6x9 inner-corner** checkerboard, **20 mm** squares, on a flat rigid board.
2. In the app, lock focus (0.667 diopters). Record 15-25 frames at 0.4-1.2 m with **tilted** views (rotation about both axes, not only fronto-parallel) and no motion blur.
3. Run calibration in the dashboard. Check RMSE (we got 0.74 px) and the scale check (a 1.00 m target should read about 1.00 m).

### 6.3 Record a dataset
1. Open the app, check the Diagnostics tab, then Recorder.
2. Start recording and remain stationary for the first few seconds for IMU initialization. Walk slowly along the wall so markers become visible, record about 1 minute, then stop.
3. The app saves `slam_session_<timestamp>.zip` in Downloads. Transfer the ZIP to the laptop and upload it through the dashboard. If using ADB, copy the file from its actual device path to a writable local directory first.

### 6.4 Process
1. **Dataset** tab: upload ZIP, review validation and timebase checks.
2. **Vision** tab: set **marker size = 0.10 m** (a wrong value breaks metric scale), run detection.
3. **Room Map**: build the marker map.
4. **ES-EKF**: run the filter with and without marker updates.
5. **Evaluation**: drift at 5/10/20 s, loop residual, marker-reference RMSE (in-sample and hold-out).

---

## 7. Dataset format

```
slam_session_<timestamp>/
|-- manifest.json     device capabilities, session metadata
|-- images/000000.jpg ...
|-- images.csv        frame index, timestamp, filename, exposure / focus / ISO
|-- imu_accel.csv     timestamp_ns, ax, ay, az  (m/s^2)
`-- imu_gyro.csv      timestamp_ns, gx, gy, gz  (rad/s)
```
Details and coordinate conventions: [`docs/dataset_specification.md`](docs/dataset_specification.md).

---

## 8. Limitations

- No independent ground-truth trajectory; metrics are relative to marker poses. The tape-measured marker distance is a limited external scale check.
- Markers far from marker 0 depend on IMU bridging; repeat runs disagree by metres there.
- No separate difficult-condition experiment (e.g. low light or rapid motion) and no real-run relocalization against a saved map. Run 2 covers temporary marker loss; Run 3 rebuilds its own map.
- Visual odometry is not fused into the EKF.
- Lever arm between camera and IMU is assumed zero.
- Tested on one phone (OPPO F25 Pro, CPH2603) and one room.

---

## 9. What is ours and what is reused

- **Written by us** (with AI-assisted coding): Android recorder, dataset ingestion and sync, calibration workflow, marker-map building, ES-EKF, evaluation metrics, dashboard.
- **Libraries used**: OpenCV (corner detection, calibration, ArUco, solvePnP), NumPy/SciPy, FastAPI, React, Three.js, CameraX/Camera2.

---

## 10. Submission contents

The course requires the following deliverables (filenames below are suggested; check the actual submission package):

- `01_Proposal.pdf`
- `02_Technical_Report.pdf`
- `03_Source_Code.zip` (including this README and build instructions)
- `04_Datasets/` (at least one representative recorded dataset with metadata)
- `05_Demo_Video.mp4`
- `06_Presentation.pptx`
- `07_System_Design.pdf`
- Working prototype and final live demonstration

A prebuilt Android APK and GitHub repository link may also be provided for convenience.

Recorded dataset IDs: Run 1 — `dataset_20261204_102248`; Run 2 — `dataset_20261204_121513`; Run 3 — `dataset_20261204_163624`.
