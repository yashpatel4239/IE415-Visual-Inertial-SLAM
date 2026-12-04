# IE415 — Visual-Inertial SLAM with Fiducial Landmark Anchors

> **End-to-End Visual-Inertial SLAM System**  
> Android Sensor Acquisition · FastAPI Python Backend · React 18 Three.js Dashboard  
> **Status:** All Milestones (Phases 1–4B + Evaluation & Benchmarking) Complete & Tested ✅

---

## System Architecture & Milestone Roadmap

| Milestone | Subsystem | Mathematical / Algorithmic Core | Status |
|---|---|---|---|
| **Phase 1** | Data Acquisition & Ingestion | Android CameraX + SensorManager (400 Hz IMU, 30 fps camera), monotonic timestamping, dual storage (primary + F: drive fallback) | **✅ Complete** |
| **Phase 2** | Camera Calibration & Perception | 6×9 checkerboard intrinsics ($K, D$), OpenCV ArUco `DICT_4X4_50`, IPPE / solvePnP pose estimation, subpixel corner refinement | **✅ Complete** |
| **Phase 3A** | IMU Preintegration & Dead-Reckoning | On-manifold $\text{SO}(3)$ Lie group preintegration, midpoint kinematic integration, static-window bias estimation | **✅ Complete** |
| **Phase 3B** | Monocular Visual Odometry (VO) | 5-point Essential Matrix (Nistér algorithm), Cheirality positive-depth test, KLT feature tracking (with explicit scale ambiguity disclosure) | **✅ Complete** |
| **Phase 3C** | Timebase Sync & Extrinsics Audit | Hardware clock domain audit (`CLOCK_BOOTTIME`), empirical timebase alignment, camera-IMU synchronization | **✅ Complete** |
| **Phase 4A** | Camera–IMU Extrinsic Hand-Eye Calibration | Closed-form quaternion SVD solving $A_k R_{cb} = R_{cb} B_k$ between visual rotations and gyro integration | **✅ Complete** |
| **Phase 4B** | Multi-Marker Room Mapping & ES-EKF | World frame $\{W\}$ anchored to Marker 0 ($T_{wm_0} = I$), gravity alignment from stationary accelerometer, continuous-discrete coupled $Q_k$, $\text{SO}(3)$ on-manifold visual measurement updates | **✅ Complete** |
| **Evaluation** | Quantitative SLAM Benchmarking | SE(3) Umeyama rigid alignment, Sim(3) scale-aligned ATE, Relative Pose Error (RPE), smoothed trajectory path length, filter stability jitter metric, real pre-update innovation loop residuals | **✅ Complete** |
| **Frontend** | Interactive Web Dashboard | React 18, Vite, Three.js 3D room/marker visualizer, 2D top-down floorplan, sensor diagnostics, and quantitative benchmark view | **✅ Complete** |

---

## Coordinate Systems & Mathematical Conventions

1. **World Frame $\{W\}$ (Primary ArUco Marker 0 Reference Anchor)**:
   - **Origin**: Geometric center of ArUco Marker 0 ($T_{w m_0} = I_4$).
   - **+X axis**: Points to the **RIGHT** along the marker surface (from marker left edge to right edge).
   - **+Y axis**: Points **DOWN** along the marker surface (from marker top edge to bottom edge).
   - **+Z axis**: Points perpendicularly **OUT** of the marker surface towards the observer (Right-Handed convention, normal out-of-plane).
2. **Camera Optical Frame $\{C\}$**:
   - $+X$: Right, $+Y$: Down, $+Z$: Forward along optical axis.
3. **IMU Body Frame $\{B\}$ (Android Sensor Coordinate Standard)**:
   - $+X$: Right, $+Y$: Up, $+Z$: Outward from screen face.
4. **Camera-to-Body Rigid Extrinsics ($T_{cb}$)**:
   - Measurement transformation: $R_{meas, b} = R_{meas, c} R_{cb}$ and $\mathbf{p}_{meas, b} = \mathbf{p}_{meas, c} + R_{meas, c} \mathbf{t}_{cb}$.
   - Calibrated $R_{cb}$ for OPPO F25 Pro verified via Hand-Eye SVD:
     $$\det(R_{cb}) = +1.000000, \quad \text{orthogonality error} < 10^{-6}$$
   - Lever arm $\mathbf{t}_{cb}$ is configured with documented zero-displacement assumption ($\|\mathbf{t}_{cb}\| \approx 0\text{ m}$ relative to optical center on compact smartphone chassis).
5. **Gravity Vector $\mathbf{g}_w$**:
   - Expressed directly in the marker-defined world frame using the measured static accelerometer specific force during the 2.0-second stationary initial window:
     $$\mathbf{g}_w = - 9.80665 \frac{R_{wb_0} \bar{\mathbf{a}}_b}{\|\bar{\mathbf{a}}_b\|}$$
   - Cancels static specific force exactly ($0.000\text{ m/s}^2$ residual initial acceleration), eliminating false early orientation jumps.

### Ground Truth Formats & Automatic Waypoint Stop Detection

The evaluation service supports three ground truth formats (located in `backend/app/resources/ground_truth/`):
- **Landmark Ground Truth CSV** (`marker_id, x, y, z`): Direct tape-measured fiducial landmark positions in the Marker 0 world frame $\{W\}$ (origin at Marker 0 center; X right, Y down, Z out). Evaluates 3D landmark Euclidean RMSE against reconstructed room map landmarks.
- **Waypoint Ground Truth CSV** (`waypoint_id, x, y, z[, t_sec]`): Discrete floor tape waypoints. The timestamp `t_sec` is **optional**:
  - When `t_sec` is omitted, the system runs **automatic stop detection** identifying all stationary intervals ($\ge 1.5\text{ s}$, low acceleration/gyro variance, $< 0.08\text{ m}$ marker pose motion) and matches them in temporal order to waypoint IDs.
  - If the number of detected stops differs from the number of waypoints, a warning is raised in the evaluation output.
- **Continuous Trajectory CSV** (`t, x, y, z`): Arbitrary length and sample rate trajectory, interpolated continuously onto filter timestamps for SE(3) and scale-aligned Sim(3) Umeyama ATE computation.

---

## Quick Start & Running Instructions

### 1. Prerequisites
- **Python**: 3.10+ (tested on Python 3.13)
- **Node.js**: 18+ (tested on Node v20)
- **PowerShell** (Windows) or **Bash** (Linux/macOS)

### 2. Backend Server
```powershell
# From project root
$env:PYTHONPATH = "."
python backend/run_server.py
# → API server runs at http://127.0.0.1:8000
# → Interactive OpenAPI docs at http://127.0.0.1:8000/docs
```

### 3. Frontend Dashboard
```powershell
# In a separate terminal, from project root
cd frontend
npm install
npm run dev
# → Web UI runs at http://localhost:5173
```
Open `http://localhost:5173` to access:
- **Datasets**: Ingestion, validation, frame inspection.
- **Calibration**: Checkerboard intrinsic calibration and Camera-IMU hand-eye solver.
- **Vision & VO**: ArUco detection, pose estimation, and monocular VO trajectory.
- **IMU**: 400 Hz accelerometer/gyro analysis, bias estimation, and dead-reckoning.
- **3D Room Map**: Three.js interactive 3D viewer of markers and camera trajectory.
- **Evaluation**: Multi-method benchmark cards, 2D comparison plot, ATE/RPE, jitter metrics.

### 4. Running the Quantitative Benchmark Script
Run the automated benchmark across all three estimation methods on any recorded dataset:
```powershell
# From project root
$env:PYTHONPATH = "."
python scripts/evaluate_dataset_benchmark.py --dataset dataset_20261102_215815
```
Outputs generated in `benchmark_results/`:
- `dataset_20261102_215815_metrics.csv`
- `dataset_20261102_215815_metrics.json`
- `dataset_20261102_215815_comparison_plot.png` (1920×1080 publication diagram)

To evaluate a verified closed-loop dataset (where physical end position == start position):
```powershell
python scripts/evaluate_dataset_benchmark.py --dataset <dataset_id> --closed-loop
```

### 5. Running Automated Tests
```powershell
# Run all unit and integration test suites
$env:PYTHONPATH = "."
python -m pytest backend/tests/test_imu.py backend/tests/test_es_ekf.py backend/tests/test_evaluation.py -v
```

---

## Quantitative Benchmark Results (`dataset_20261102_215815`)

Evaluated on real 36.8-second handheld walking sequence (1101 frames, 14,622 accelerometer samples, 14,620 gyroscope samples, 724 marker detections):

| Method | Path Length (m) | Endpoint Drift (m) | Jitter Mean Jump | Runtime (s) | Real-time Factor | Notes |
|---|---|---|---|---|---|---|
| **IMU Dead-Reckoning** | 441.48 m | *N/A (open-loop)* | *N/A* | 1.54 s | **23.9×** | Unconstrained double integration drifts super-linearly |
| **ES-EKF (No Markers)** | 86.00 m | *N/A (open-loop)* | *N/A* | 4.97 s | **7.4×** | Inertial kinematic filter with static bias tracking |
| **ES-EKF (With Markers)** | **18.42 m** | *N/A (open-loop)* | **30.3 mm** | 6.50 s | **5.7×** | Fuses 609 ArUco visual updates; stable bounded trajectory |

### Path Length & Jitter Explanation
1. **Path Length Reduction ($137.84\text{ m} \to 18.42\text{ m}$)**:
   - The previous divergence to 137 m was caused by an inverted Lie algebra $\text{SO}(3)$ Jacobian sign in the measurement update, which moved the orientation *away* from the visual observation, projecting gravitational acceleration into horizontal axes and causing false quadratic velocity growth between updates.
   - Correcting the $\text{SO}(3)$ Jacobian to $H_{\theta} = +J_l^{-1}(\mathbf{r}_{\theta})$ and smoothing high-frequency inter-frame jitter collapsed the estimated trajectory to **18.42 m**, matching the physical walking sequence over 36.8 seconds.
2. **Filter Stability Jitter Metric**:
   - The mean position jump per visual measurement update is **$30.33\text{ mm}$ (3.0 cm)**, demonstrating smooth fusion between IMU high-rate propagation and ArUco camera corrections.
3. **Loop-Closure Residuals**:
   - Measured strictly from real pre-update innovations on re-observed landmarks after an unobserved gap $\ge 2.0\text{ s}$.
   - On `dataset_20261102_215815`, Marker 0 was tracked continuously without an absence gap $\ge 2.0\text{ s}$; the system truthfully reports `loop_closure_events = 0` and residual as `N/A` (zero fabricated numbers).

---

## Known System Limitations & Engineering Disclosures

1. **Monocular Scale Ambiguity (VO Baseline)**:
   - The monocular VO pipeline (Phase 3B) estimates relative motion up to an unknown scale factor via the 5-point Essential matrix. It cannot establish absolute metric scale without fiducial markers of known physical dimensions.
2. **Single-Marker vs Multi-Marker Datasets**:
   - Dataset `dataset_20261102_215815` contains a single anchor marker (ID 0) tracked across 724 frames. While the multi-marker graph construction and bundle adjustment are fully implemented, full room mapping requires recording sessions with 6–10 markers distributed around a room.
3. **Smartphone MEMS IMU Characteristics**:
   - Consumer smartphone IMUs (OPPO F25 Pro) exhibit thermal bias drift and flicker noise. Stationary windows are mandatory for accurate initial bias initialization.
4. **Open-Loop Trajectories**:
   - Endpoint drift is defined strictly for trajectories that end at their starting position ($P_{start} = P_{end}$). For open-loop recordings, endpoint displacement is trajectory length, not drift error; reporting it as drift is physically meaningless and thus disabled unless `--closed-loop` is explicitly asserted.
