# IE415 Dataset Specification: Visual-Inertial SLAM with Fiducial Anchors

**Target Hardware:** OPPO F25 Pro (Android 14, MediaTek Dimensity 7050)  
**Host Workstation:** Windows 11  
**Phase:** 1 (Data Acquisition, Timebase Synchronization & Ingestion)

---

## 1. Directory Structure

A dataset recorded on the smartphone is exported as a ZIP archive: `dataset_<YYYYMMDD_HHMMSS>.zip`.

```
dataset_20261102_153000/
├── manifest.json              # Device metadata, probed capabilities, negotiated settings
├── frames/                    # Sequential JPEG camera frames (Q=92)
│   ├── frame_000000.jpg
│   ├── frame_000001.jpg
│   └── ...
├── images.csv                 # Frame indices and hardware timestamps
├── imu_accel.csv              # 3-axis accelerometer readings (SI units)
└── imu_gyro.csv               # 3-axis gyroscope readings (SI units)
```

---

## 2. Coordinate Conventions & Reference Frames

### 2.1 Body Frame $\{B\}$ (IMU)
Follows standard Android hardware sensor orientation:
* $+X_B$: Points rightward across the device width.
* $+Y_B$: Points upward along the device length.
* $+Z_B$: Points perpendicular out of the front screen towards the user.

### 2.2 Camera Optical Frame $\{C\}$
Follows standard OpenCV pinhole optical convention:
* $+X_C$: Points rightward in the image plane.
* $+Y_C$: Points downward in the image plane.
* $+Z_C$: Points forward along the optical axis into the scene.

### 2.3 Camera-to-IMU Extrinsics $\mathbf{T}_c^b = (\mathbf{R}_c^b, \mathbf{t}_c^b)$
* **Status:** Marked as `UNVERIFIED` in Phase 1.
* **Requirement:** Nominal chassis alignment must not be assumed. An explicit physical calibration (gravity alignment + visual-inertial target motion) will be performed prior to multi-sensor fusion.

---

## 3. CSV File Schemas

### 3.1 `images.csv`
* `frame_index` (int): 0-indexed sequential frame number.
* `timestamp_nanos` (int64): Monotonic nanosecond timestamp (`ImageInfo.timestamp` from CameraX).
* `file_name` (string): Relative path inside archive (`frames/frame_000000.jpg`).
* `exposure_time_nanos` (int64): Exposure duration in nanoseconds.

### 3.2 `imu_accel.csv`
* **Units:** Strictly SI units ($m/s^2$).
* `timestamp_nanos` (int64): Monotonic hardware interrupt timestamp (`SensorEvent.timestamp`).
* `ax` (float): Linear acceleration along body $+X_B$.
* `ay` (float): Linear acceleration along body $+Y_B$ (includes $+9.81\text{ m/s}^2$ gravity when upright).
* `az` (float): Linear acceleration along body $+Z_B$.

### 3.3 `imu_gyro.csv`
* **Units:** Strictly SI units ($rad/s$).
* `timestamp_nanos` (int64): Monotonic hardware interrupt timestamp (`SensorEvent.timestamp`).
* `wx` (float): Angular velocity around body $+X_B$.
* `wy` (float): Angular velocity around body $+Y_B$.
* `wz` (float): Angular velocity around body $+Z_B$.

---

## 4. Empirical Timebase Verification Protocol

Android does not guarantee that camera and IMU timestamps derive from the same hardware oscillator:
1. The app samples concurrent pairs of $(t_{\text{sensor}}, t_{\text{sys\_boot}})$ and $(t_{\text{cam}}, t_{\text{sys\_boot}})$ at launch.
2. The ingestion service performs linear regression:
   $$t_{\text{cam}} = \alpha \cdot t_{\text{sensor}} + \beta$$
3. Standard error $\sigma_t$ and clock drift $\text{ppm}$ are documented in the validation report.

