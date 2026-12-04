from typing import Literal, Optional, Any
from pydantic import BaseModel, Field, field_validator


class DeviceProbeInfo(BaseModel):
    manufacturer: str = "Unknown"
    model: str = "Unknown"
    market_name: str = "Unknown"
    android_version: int = 0
    sdk_int: int = 0
    camera_hardware_level: str = "UNKNOWN"
    camera_timestamp_source: str = "UNKNOWN"
    accel_uncalibrated_supported: bool = False
    gyro_uncalibrated_supported: bool = False
    accel_min_delay_us: int = 0
    gyro_min_delay_us: int = 0


class CameraSettings(BaseModel):
    target_resolution: list[int] = Field(default_factory=lambda: [1920, 1080])
    achieved_resolution: Optional[list[int]] = None
    target_fps: float = 30.0
    focus_mode: str = "UNKNOWN"
    exposure_mode: str = "UNKNOWN"
    exposure_time_ns: Optional[int] = None
    iso: Optional[int] = None


class SensorSettings(BaseModel):
    accel_requested_hz: float = 200.0
    gyro_requested_hz: float = 200.0
    clock_source: str = "CLOCK_BOOTTIME"


class ExtrinsicStatus(BaseModel):
    status: str = "UNVERIFIED"  # "UNVERIFIED", "CAD_INITIALIZED", "CALIBRATED_VERIFIED"
    R_c_b: Optional[list[list[float]]] = None  # 3x3 rotation matrix (Camera in Body)
    t_c_b: Optional[list[float]] = None        # 3x1 translation vector (meters)
    calibration_method: str = "NONE"


class StreamStatsSchema(BaseModel):
    sample_count: int
    duration_seconds: float
    mean_rate_hz: float
    median_interval_ms: float
    min_interval_ms: float
    max_interval_ms: float
    jitter_std_ms: float
    dropped_or_delayed_count: int
    is_strictly_monotonic: bool
    negative_step_count: int


class DatasetValidationResult(BaseModel):
    dataset_id: str
    is_valid: bool
    device: DeviceProbeInfo
    camera_settings: CameraSettings
    sensor_settings: SensorSettings
    extrinsics: ExtrinsicStatus
    camera_stats: StreamStatsSchema
    accel_stats: StreamStatsSchema
    gyro_stats: StreamStatsSchema
    clock_domain_status: str
    estimated_clock_offset_ns: int
    offset_uncertainty_ns: float
    drift_rate_ppm: float
    warnings: list[str]
    errors: list[str]
    preview_frame_count: int
    first_frame_path: Optional[str] = None


class DatasetSummary(BaseModel):
    dataset_id: str
    filename: str
    upload_timestamp: str
    is_valid: bool
    total_frames: int
    duration_seconds: float
    camera_fps: float
    accel_hz: float
    gyro_hz: float
    warnings_count: int
    errors_count: int
    status: str  # "READY_FOR_CALIBRATION", "HAS_ERRORS", "NO_DATA"


# ──────────────────────────────────────────────────────────────────────────────
# Phase 2 Schemas: Camera Calibration & Visual Perception
# ──────────────────────────────────────────────────────────────────────────────

class CheckerboardSpec(BaseModel):
    pattern_cols: int = Field(default=6, description="Inner corner columns (horizontal)")
    pattern_rows: int = Field(default=9, description="Inner corner rows (vertical)")
    square_size_mm: float = Field(default=20.0, description="Square side length in mm (0.020 m)")


class CalibrationRequest(BaseModel):
    dataset_id: str
    board_type: str = Field(default="CHECKERBOARD", description="Target type: CHECKERBOARD or CHARUCO")
    checkerboard: CheckerboardSpec = Field(default_factory=CheckerboardSpec)
    distortion_model: str = Field(
        default="FULL_5PARAM",
        description="Distortion constraint model: FULL_5PARAM, FIX_K3 (k3=0), or FIX_K3_ZERO_TANGENT (k3=p1=p2=0)",
    )
    additional_dataset_ids: list[str] = Field(
        default_factory=list,
        description="Optional extra dataset IDs to pool together with dataset_id",
    )
    save_as_active: bool = Field(
        default=True,
        description="Whether to persist result to active_calibration.json and dataset camera_calibration.json",
    )


class CameraMatrixSchema(BaseModel):
    fx: float
    fy: float
    cx: float
    cy: float


class DistortionCoefficientsSchema(BaseModel):
    k1: float
    k2: float
    p1: float
    p2: float
    k3: float


class PerViewReprojectionError(BaseModel):
    view_index: int
    frame_name: str
    rmse_pixels: float
    is_outlier: bool = False
    rejection_reason: Optional[str] = None


class CalibrationDiagnostics(BaseModel):
    total_views_analyzed: int
    detected_views_count: int
    selected_views_count: int
    rejected_views_count: int
    near_duplicate_count: int = 0
    motion_blur_count: int = 0
    outlier_count: int = 0
    mean_sharpness_score: float = 0.0
    grid_coverage_ratio: float = 0.0
    sectors_covered_count: int = 0
    sector_distribution: dict[str, int] = Field(default_factory=dict)
    rejection_summary: dict[str, int] = Field(default_factory=dict)
    outlier_threshold_px: float = 0.0


class CalibrationResult(BaseModel):
    calibration_id: str
    dataset_id: str
    device_model: str
    image_resolution: list[int]  # [width, height]
    camera_matrix: CameraMatrixSchema
    distortion_coefficients: DistortionCoefficientsSchema
    mean_reprojection_error_rmse: float
    per_view_errors: list[PerViewReprojectionError]
    valid_views_count: int
    total_views_analyzed: int
    grid_coverage_ratio: float
    quality_assessment: str  # "ACCEPTABLE_PROVISIONAL", "SUB_OPTIMAL_HIGH_REPROJECTION", "POOR_HIGH_REPROJECTION_ERROR"
    distortion_model: str = "FULL_5PARAM"
    created_at: str
    diagnostics: Optional[CalibrationDiagnostics] = None


class ArUcoMarkerDetection(BaseModel):
    marker_id: int
    corners_2d: list[list[float]]  # 4 corners [[x, y], ...] in image pixel coordinates
    rvec: Optional[list[float]] = None  # Rodrigues rotation vector (camera frame)
    tvec: Optional[list[float]] = None  # Translation [x, y, z] (camera frame)
    distance_meters: Optional[float] = None
    reprojection_residual_pixels: Optional[float] = None
    scale_status: str  # "METRIC_ANCHORED", "UNSCALED_NO_CALIBRATION"


class KltFeatureTrack(BaseModel):
    feature_id: int
    pixel_coordinate: list[float]  # [x, y]
    motion_vector: list[float]     # [dx, dy]
    tracking_confidence: float
    track_age_frames: int


class FramePerceptionResult(BaseModel):
    dataset_id: str
    frame_index: int
    timestamp_nanos: int
    resolution: list[int]  # [width, height]
    markers_detected: list[ArUcoMarkerDetection]
    feature_tracks_count: int
    feature_tracks: list[KltFeatureTrack]
    visual_odometry_scale_status: str = "UNSCALED_RELATIVE"
    processing_time_ms: float




# ──────────────────────────────────────────────────────────────────────────────
# Phase 3A Schemas: IMU Processing, Preintegration & Dead Reckoning
# ──────────────────────────────────────────────────────────────────────────────

class ImuDiagnostics(BaseModel):
    sample_count: int
    duration_seconds: float
    mean_sampling_rate_hz: float
    dt_min_ms: float
    dt_max_ms: float
    dt_median_ms: float
    timestamp_jitter_std_ms: float
    duplicate_timestamps_count: int
    non_monotonic_timestamps_count: int
    timestamp_gaps_count: int
    has_nan_or_inf: bool


class SensorBiasEstimate(BaseModel):
    static_window_duration_seconds: float
    static_sample_count: int
    measured_gyro_bias_rad_s: list[float]  # [wx, wy, wz]
    gyro_bias_std_rad_s: list[float]
    measured_accel_norm_m_s2: float
    nominal_gravity_m_s2: float = 9.80665
    accel_norm_residual_m_s2: float
    assumed_accel_bias_m_s2: list[float]  # [0.0, 0.0, 0.0]
    bias_status: str  # "MEASURED_FROM_STATIC_WINDOW"


class ImuSamplePoint(BaseModel):
    t_sec: float
    val: list[float]  # [x, y, z]


class StateEstimatePoint(BaseModel):
    t_sec: float
    position: list[float]              # [x, y, z] in meters
    velocity: list[float]              # [vx, vy, vz] in m/s
    orientation_euler_deg: list[float] # [roll, pitch, yaw] in degrees
    quaternion_wxyz: list[float]       # [w, x, y, z] unit quaternion
    linear_accel_world: list[float]    # [ax, ay, az] gravity-compensated in m/s^2


class ImuAnalysisResponse(BaseModel):
    dataset_id: str
    diagnostics_accel: ImuDiagnostics
    diagnostics_gyro: ImuDiagnostics
    bias_estimate: SensorBiasEstimate
    subsampled_accel: list[ImuSamplePoint]
    subsampled_gyro: list[ImuSamplePoint]
    initial_attitude_euler_deg: list[float]
    initial_quaternion_wxyz: list[float]
    coordinate_convention: str
    gravity_vector_world: list[float]


class PreintegrationRequest(BaseModel):
    dataset_id: str
    start_frame_index: int = 0
    end_frame_index: int = 1
    custom_gyro_bias: Optional[list[float]] = None
    custom_accel_bias: Optional[list[float]] = None


class PreintegrationResult(BaseModel):
    dataset_id: str
    start_frame_index: int
    end_frame_index: int
    start_timestamp_nanos: int
    end_timestamp_nanos: int
    dt_seconds: float
    imu_sample_count: int
    delta_rotation_quaternion_wxyz: list[float]
    delta_rotation_euler_deg: list[float]
    delta_velocity_m_s: list[float]
    delta_position_meters: list[float]
    gyro_bias_used: list[float]
    accel_bias_used: list[float]


class DeadReckoningRequest(BaseModel):
    dataset_id: str
    use_gravity_alignment: bool = True
    use_measured_bias: bool = True
    static_window_duration: float = 1.0
    decimation_step: int = 4


class DeadReckoningResult(BaseModel):
    dataset_id: str
    total_samples: int
    duration_seconds: float
    trajectory: list[StateEstimatePoint]
    final_position_meters: list[float]
    total_distance_traveled_meters: float
    max_velocity_m_s: float
    drift_warning: str
    bias_used: SensorBiasEstimate


# ──────────────────────────────────────────────────────────────────────────────
# Phase 3B Schemas: Visual Odometry Baseline (5-point Essential Matrix & Cheirality)
# ──────────────────────────────────────────────────────────────────────────────

class TriangulatedPoint(BaseModel):
    point_id: int
    coordinate_3d: list[float]  # [x, y, z] in camera frame
    reprojection_residual_px: float


class RelativePoseEstimate(BaseModel):
    dataset_id: str
    frame_idx_0: int
    frame_idx_1: int
    status: str  # "SUCCESS", "INSUFFICIENT_PARALLAX", "DEGENERATE_POINTS", "CHEIRALITY_FAILED"
    scale_status: str = "UNSCALED_RELATIVE"
    tracked_features_count: int
    inliers_count: int
    inlier_ratio: float
    triangulated_points_count: int
    mean_reprojection_error_px: float
    mean_parallax_px: float
    rotation_quaternion_wxyz: list[float]
    rotation_euler_deg: list[float]
    translation_unit_vector: list[float]  # [tx, ty, tz]
    triangulated_points: list[TriangulatedPoint] = Field(default_factory=list)
    calibration_id_used: Optional[str] = None


class VoTrajectoryPoint(BaseModel):
    frame_index: int
    timestamp_nanos: int
    position: list[float]              # [x, y, z] in initial camera frame (unscaled relative)
    velocity_direction: list[float]    # [vx, vy, vz] unit step vector
    orientation_euler_deg: list[float] # [roll, pitch, yaw]
    quaternion_wxyz: list[float]       # [w, x, y, z]
    inliers_count: int
    triangulated_points_count: int
    tracking_status: str


class VisualOdometryRequest(BaseModel):
    dataset_id: str
    start_frame: int = 0
    end_frame: Optional[int] = None
    max_features: int = 300
    min_parallax_px: float = 10.0
    max_frame_gap: int = 15


class VisualOdometryTrajectoryResult(BaseModel):
    dataset_id: str
    total_frames_processed: int
    keyframes_count: int
    keyframe_indices: list[int]
    trajectory: list[VoTrajectoryPoint]
    sparse_points_3d: list[TriangulatedPoint]
    scale_status: str = "UNSCALED_RELATIVE"
    scale_disclaimer: str
    mean_reprojection_error_px: float
    tracking_quality: str
    calibration_id_used: str


# ──────────────────────────────────────────────────────────────────────────────
# Phase 3C: Camera-IMU Synchronization & Extrinsics Readiness
# ──────────────────────────────────────────────────────────────────────────────

class ClockDomainAudit(BaseModel):
    camera_timestamp_source: str
    camera_hardware_level: str
    imu_clock_source: str
    common_epoch: str
    is_hardware_synchronized: bool
    raw_start_delta_ms: float
    raw_end_delta_ms: float
    overlap_duration_s: float
    overlap_ratio_percent: float
    overlapping_frames_count: int
    total_frames_count: int
    camera_sampling_rate_hz: float
    imu_sampling_rate_hz: float
    estimated_clock_drift_ppm: float
    empirical_hal_latency_ms: Optional[float] = None
    empirical_hal_latency_std_ms: Optional[float] = None


class SyncBracketStats(BaseModel):
    median_bracket_distance_ms: float
    max_bracket_distance_ms: float
    std_bracket_distance_ms: float
    exposure_time_ms: float
    interpolation_feasibility: str


class ExtrinsicReadinessAudit(BaseModel):
    status: str = "NOT_CALIBRATED"
    R_c_b: Optional[list[list[float]]] = None
    t_c_b: Optional[list[float]] = None
    calibration_method: str = "NONE"
    camera_frame_convention: str = "OPENCV_RIGHT_DOWN_FORWARD (X-right, Y-down, Z-forward)"
    imu_frame_convention: str = "ANDROID_RIGHT_UP_OUT (X-right, Y-up, Z-out-screen)"
    readiness_for_fusion: str = "BLOCKED_AWAITING_PHYSICAL_CALIBRATION"
    prerequisites_missing: list[str]


class CameraImuSyncResult(BaseModel):
    dataset_id: str
    synchronization_status: str
    synchronization_confidence: str
    clock_audit: ClockDomainAudit
    bracket_stats: SyncBracketStats
    extrinsics: ExtrinsicReadinessAudit
    diagnostics_summary: list[str]
    warnings: list[str]


# ──────────────────────────────────────────────────────────────────────────────
# Phase 4A: Physical Rotational Extrinsic Calibration (Hand-Eye)
# ──────────────────────────────────────────────────────────────────────────────

class ExtrinsicCalibrationRequest(BaseModel):
    dataset_id: str
    marker_size_m: float = 0.100
    min_rotation_deg: float = 3.0
    max_angle_diff_deg: float = 2.5
    train_split_ratio: float = 0.65


class ExtrinsicCalibrationResult(BaseModel):
    dataset_id: str
    status: str
    calibration_status: str
    R_c_b: list[list[float]]
    quaternion_wxyz: list[float]
    euler_angles_deg: list[float]
    determinant: float
    orthogonality_error: float
    total_motion_pairs: int
    inliers_count: int
    train_pairs_count: int
    test_pairs_count: int
    mean_residual_deg: float
    median_residual_deg: float
    rmse_residual_deg: float
    max_residual_deg: float
    test_rmse_residual_deg: float
    condition_number: float
    gyro_bias_used: list[float]
    validation_passed: bool
    diagnostics: list[str]
    warnings: list[str]


# ──────────────────────────────────────────────────────────────────────────────
# Workstream B: ArUco-based Room Mapping & Relocalization
# ──────────────────────────────────────────────────────────────────────────────

class RoomLandmark(BaseModel):
    marker_id: int
    position_world: list[float]              # [x, y, z] in meters
    orientation_quat_wxyz: list[float]       # [w, x, y, z]
    orientation_euler_deg: list[float]       # [roll, pitch, yaw]
    observation_count: int
    mean_reprojection_rmse_px: float
    planar_ambiguity_ratio: float
    is_primary_anchor: bool = False
    corner_positions_world: list[list[float]] # 4x3 3D world corners
    status: str = "ESTIMATED"                # "ANCHOR_ORIGIN", "ESTIMATED", "CANDIDATE"


class RoomTrajectoryPoint(BaseModel):
    frame_index: int
    timestamp_nanos: int
    position_world: list[float]              # [x, y, z]
    orientation_quat_wxyz: list[float]       # [w, x, y, z]
    orientation_euler_deg: list[float]       # [roll, pitch, yaw]
    observed_marker_ids: list[int]
    reprojection_rmse_px: float
    status: str = "TRACKED"                  # "TRACKED", "LOST", "RELOCALIZED"


class RoomMapResult(BaseModel):
    dataset_id: str
    status: str                              # "SUCCESS", "FAILED"
    world_frame_definition: str              # "PRIMARY_ARUCO_ORIGIN (Marker ID 0: X-right, Y-down, Z-out)"
    primary_anchor_marker_id: int
    total_frames_processed: int
    frames_with_detections: int
    landmarks_count: int
    landmarks: list[RoomLandmark]
    trajectory_points_count: int
    trajectory: list[RoomTrajectoryPoint]
    mean_trajectory_reprojection_rmse: float
    multi_marker_bundle_count: int
    diagnostics: list[str]
    warnings: list[str]


class MappingRequest(BaseModel):
    dataset_id: str
    marker_size_m: float = 0.100
    primary_anchor_id: Optional[int] = 0
    max_reprojection_rmse_px: float = 3.0
    min_observations_for_landmark: int = 5
    allowed_marker_ids: Optional[list[int]] = Field(
        default_factory=lambda: list(range(10)),
        description="Restrict mapping to valid ArUco IDs (default 0-9 to reject spurious false positives)",
    )
    use_saved_map: bool = False
    saved_map_path: Optional[str] = None


class RelocalizationResult(BaseModel):
    frame_index: int
    relocalized: bool
    observed_marker_ids: list[int]
    position_world: Optional[list[float]] = None
    orientation_euler_deg: Optional[list[float]] = None
    reprojection_rmse_px: Optional[float] = None
    drift_relative_to_dead_reckoning_m: Optional[float] = None
    message: str


# ──────────────────────────────────────────────────────────────────────────────
# Workstream A: Error-State Extended Kalman Filter (ES-EKF)
# ──────────────────────────────────────────────────────────────────────────────

class EsEkfStatePoint(BaseModel):
    t_sec: float
    frame_index: Optional[int] = None
    position: list[float]              # [x, y, z] in meters
    velocity: list[float]              # [vx, vy, vz] in m/s
    orientation_euler_deg: list[float] # [roll, pitch, yaw] in degrees
    quaternion_wxyz: list[float]       # [w, x, y, z]
    gyro_bias: list[float]             # [bgx, bgy, bgz] in rad/s
    accel_bias: list[float]            # [bax, bay, baz] in m/s^2
    position_std_m: list[float]        # [sigma_x, sigma_y, sigma_z] from diag(P)
    velocity_std_m_s: list[float]      # [sigma_vx, sigma_vy, sigma_vz]
    attitude_std_deg: list[float]      # [sigma_roll, sigma_pitch, sigma_yaw]
    update_type: str                   # "PROPAGATION", "ARUCO_UPDATE", "VO_UPDATE"


class MarkerInnovationLog(BaseModel):
    timestamp_nanos: int
    marker_id: int
    time_since_last_seen_sec: float
    pre_update_pos_residual_m: float
    pre_update_rot_residual_deg: float
    is_loop_closure_candidate: bool = False
    position_jump_m: float = 0.0


class EsEkfRequest(BaseModel):
    dataset_id: str
    use_aruco_updates: bool = True
    enable_aruco_updates: Optional[bool] = None  # Backward compatibility alias
    enable_vo_updates: bool = False
    update_stride: int = Field(default=1, ge=1, description="Fuse every Nth visual observation (e.g. 4 for hold-out eval)")
    process_noise_scale: float = 1.0
    measurement_noise_scale: float = 1.0
    R_cb: Optional[list[list[float]]] = None
    t_cb: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    t_cb_assumption: str = "EXPLICIT_ZERO_LEVER_ARM_ASSUMPTION"
    use_saved_map: bool = False
    saved_map_path: Optional[str] = None


class EsEkfResult(BaseModel):
    dataset_id: str
    status: str
    total_states: int
    trajectory: list[EsEkfStatePoint]
    final_gyro_bias: list[float]
    final_accel_bias: list[float]
    gravity_vector_world: list[float]
    r_cb_status: str                   # "CANDIDATE_PENDING_REVIEW"
    t_cb_status: str                   # "EXPLICIT_ASSUMPTION"
    t_cb_used: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    aruco_updates_count: int
    vo_updates_count: int
    first_marker_pre_update_pos_residual_m: Optional[float] = None
    first_marker_pre_update_rot_residual_deg: Optional[float] = None
    mean_position_jump_per_update_m: float = 0.0
    max_position_jump_per_update_m: float = 0.0
    marker_innovations: list[MarkerInnovationLog] = Field(default_factory=list)
    diagnostics: list[str]
    warnings: list[str]


# ──────────────────────────────────────────────────────────────────────────────
# Workstream C: Evaluation, Benchmarking & Trajectory Comparison
# ──────────────────────────────────────────────────────────────────────────────

class TrajectoryEvaluationMetrics(BaseModel):
    method_name: str
    total_states: int
    duration_seconds: float
    path_length_meters: float
    smoothed_path_length_meters: Optional[float] = None
    raw_path_length_meters: Optional[float] = None
    endpoint_drift_meters: Optional[float] = None
    endpoint_drift_pct: Optional[float] = None
    drift_per_meter: Optional[float] = None
    early_drift_5s_meters: Optional[float] = None
    early_drift_10s_meters: Optional[float] = None
    early_drift_20s_meters: Optional[float] = None
    mean_position_jump_per_update_m: Optional[float] = None
    max_position_jump_per_update_m: Optional[float] = None
    runtime_seconds: float
    realtime_factor: float
    closed_loop_evaluated: bool = False
    ground_truth_available: bool = False
    ground_truth_notes: str = "Ground truth not provided; metrics evaluated using geometric and loop consistency"
    marker_ref_samples_count: Optional[int] = None
    marker_ref_rmse_meters: Optional[float] = None
    marker_ref_mean_meters: Optional[float] = None
    marker_ref_max_meters: Optional[float] = None
    marker_ref_evaluation_mode: Optional[str] = None
    ate_rmse_se3_meters: Optional[float] = None
    ate_mean_se3_meters: Optional[float] = None
    ate_median_se3_meters: Optional[float] = None
    ate_rmse_sim3_scale_aligned_meters: Optional[float] = None
    rpe_translation_rmse_meters: Optional[float] = None
    rpe_rotation_rmse_deg: Optional[float] = None
    loop_closure_events_count: int = 0
    mean_loop_position_residual_meters: Optional[float] = None
    mean_loop_orientation_residual_deg: Optional[float] = None
    max_loop_position_residual_meters: Optional[float] = None
    landmark_position_error_rmse_m: Optional[float] = None
    waypoint_position_error_rmse_m: Optional[float] = None
    metrics_skipped_reasons: dict[str, str] = Field(default_factory=dict)


class DetectedStopInfo(BaseModel):
    stop_index: int
    t_start_sec: float
    t_end_sec: float
    t_center_sec: float
    duration_sec: float
    accel_variance: float
    gyro_variance: float
    position_std_m: Optional[float] = None


class WaypointStopMatch(BaseModel):
    waypoint_id: str
    waypoint_coords: list[float]
    stop_index: Optional[int] = None
    t_sec: Optional[float] = None
    stop_t_start_sec: Optional[float] = None
    stop_t_end_sec: Optional[float] = None
    timing_source: str = "AUTO_DETECTED_STOP"  # "AUTO_DETECTED_STOP", "CSV_SPECIFIED", "UNMATCHED"
    matched: bool = True


class DatasetEvaluationResult(BaseModel):
    dataset_id: str
    status: str
    closed_loop_evaluated: bool = False
    camera_frames_total: int
    frames_with_markers: int
    marker_detection_rate_pct: float
    methods_evaluated: list[TrajectoryEvaluationMetrics]
    trajectories_overlay: dict[str, list[list[float]]]
    reference_trajectory: Optional[list[list[float]]] = None
    ground_truth_trajectory: Optional[list[list[float]]] = None
    error_vs_time: Optional[dict[str, list[float]]] = None
    marker_ref_error_times_sec: Optional[list[float]] = None
    marker_ref_error_vs_time: Optional[dict[str, list[float]]] = None
    landmark_errors: Optional[dict[str, float]] = None
    waypoint_errors: Optional[dict[str, float]] = None
    detected_stops: Optional[list[DetectedStopInfo]] = None
    waypoint_matches: Optional[list[WaypointStopMatch]] = None
    saved_metrics_json_path: Optional[str] = None
    saved_metrics_csv_path: Optional[str] = None
    warnings: list[str] = Field(default_factory=list)
    metrics_skipped_summary: dict[str, str] = Field(default_factory=dict)
    notes: list[str]


class EvaluationRequest(BaseModel):
    dataset_id: Optional[str] = None
    decimation_step: int = 10
    closed_loop: bool = False
    include_imu_dead_reckoning: bool = True
    include_es_ekf_no_markers: bool = True
    include_es_ekf_with_markers: bool = True
    include_es_ekf_holdout: bool = True
    holdout_update_stride: int = Field(default=4, ge=2)
    ground_truth_csv_path: Optional[str] = None
    ground_truth_positions: Optional[list[list[float]]] = None
    ground_truth_type: Optional[Literal["landmarks", "waypoints", "trajectory"]] = None
    ground_truth_content: Optional[str] = None

    @field_validator("ground_truth_csv_path", "ground_truth_content", mode="before")
    @classmethod
    def _empty_str_to_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("ground_truth_type", mode="before")
    @classmethod
    def _normalize_gt_type(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, str):
            norm = v.strip().lower()
            if not norm or norm in ("none", "auto"):
                return None
            return norm
        return v

