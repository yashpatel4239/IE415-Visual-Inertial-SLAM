export interface DeviceProbeInfo {
  manufacturer: string;
  model: string;
  market_name: string;
  android_version: number;
  sdk_int: number;
  camera_hardware_level: string;
  camera_timestamp_source: string;
  accel_uncalibrated_supported: boolean;
  gyro_uncalibrated_supported: boolean;
  accel_min_delay_us: number;
  gyro_min_delay_us: number;
}

export interface CameraSettings {
  target_resolution: [number, number];
  achieved_resolution?: [number, number];
  target_fps: number;
  focus_mode: string;
  exposure_mode: string;
  exposure_time_ns?: number;
  iso?: number;
}

export interface SensorSettings {
  accel_requested_hz: number;
  gyro_requested_hz: number;
  clock_source: string;
}

export interface ExtrinsicStatus {
  status: 'UNVERIFIED' | 'CAD_INITIALIZED' | 'CALIBRATED_VERIFIED';
  R_c_b?: number[][];
  t_c_b?: number[];
  calibration_method: string;
}

export interface StreamStats {
  sample_count: number;
  duration_seconds: number;
  mean_rate_hz: number;
  median_interval_ms: number;
  min_interval_ms: number;
  max_interval_ms: number;
  jitter_std_ms: number;
  dropped_or_delayed_count: number;
  is_strictly_monotonic: boolean;
  negative_step_count: number;
}

export interface DatasetValidationResult {
  dataset_id: string;
  is_valid: boolean;
  device: DeviceProbeInfo;
  camera_settings: CameraSettings;
  sensor_settings: SensorSettings;
  extrinsics: ExtrinsicStatus;
  camera_stats: StreamStats;
  accel_stats: StreamStats;
  gyro_stats: StreamStats;
  clock_domain_status: string;
  estimated_clock_offset_ns: number;
  offset_uncertainty_ns: number;
  drift_rate_ppm: number;
  warnings: string[];
  errors: string[];
  preview_frame_count: number;
  first_frame_path?: string;
}

export interface DatasetSummary {
  dataset_id: string;
  filename: string;
  upload_timestamp: string;
  is_valid: boolean;
  total_frames: number;
  duration_seconds: number;
  camera_fps: number;
  accel_hz: number;
  gyro_hz: number;
  warnings_count: number;
  errors_count: number;
  status: string;
}

// ──────────────────────────────────────────────────────────────────────────────
// Phase 2 Types: Calibration & Perception
// ──────────────────────────────────────────────────────────────────────────────

export type NavigationTab =
  | 'overview'
  | 'datasets'
  | 'calibration'
  | 'vision'
  | 'imu'
  | 'viewer3d'
  | 'evaluation'
  | 'replay';

export interface TargetSpecification {
  pattern_type: string;
  inner_corners: { cols: number; rows: number };
  square_count: { cols: number; rows: number };
  square_size_mm: number;
  total_pattern_width_mm: number;
  total_pattern_height_mm: number;
  recommended_paper_size: string;
  print_scale_instruction: string;
  mounting_instruction: string;
  recommended_views: number;
  min_required_views: number;
  provisional_quality_target_rmse_pixels: number;
}

export interface PerViewReprojectionError {
  view_index: number;
  frame_name: string;
  rmse_pixels: number;
  is_outlier?: boolean;
  rejection_reason?: string;
}

export interface CalibrationDiagnostics {
  total_views_analyzed: number;
  detected_views_count: number;
  selected_views_count: number;
  rejected_views_count: number;
  near_duplicate_count: number;
  motion_blur_count: number;
  outlier_count: number;
  mean_sharpness_score: number;
  grid_coverage_ratio: number;
  sectors_covered_count: number;
  sector_distribution: Record<string, number>;
  rejection_summary: Record<string, number>;
  outlier_threshold_px: number;
}

export interface CalibrationProfile {
  calibration_id: string;
  dataset_id: string;
  device_model: string;
  image_resolution: [number, number];
  camera_matrix: {
    fx: number;
    fy: number;
    cx: number;
    cy: number;
  };
  distortion_coefficients: {
    k1: number;
    k2: number;
    p1: number;
    p2: number;
    k3: number;
  };
  mean_reprojection_error_rmse: number;
  per_view_errors: PerViewReprojectionError[];
  valid_views_count: number;
  total_views_analyzed: number;
  grid_coverage_ratio: number;
  quality_assessment: string;
  created_at: string;
  diagnostics?: CalibrationDiagnostics;
}

export interface ArUcoMarkerDetection {
  marker_id: number;
  corners_2d: [number, number][];
  rvec?: [number, number, number];
  tvec?: [number, number, number];
  distance_meters?: number;
  reprojection_residual_pixels?: number;
  scale_status: 'METRIC_ANCHORED' | 'UNSCALED_NO_CALIBRATION';
}

export interface KltFeatureTrack {
  feature_id: number;
  pixel_coordinate: [number, number];
  motion_vector: [number, number];
  tracking_confidence: number;
  track_age_frames: number;
}

export interface FramePerceptionResult {
  dataset_id: string;
  frame_index: number;
  timestamp_nanos: number;
  resolution: [number, number];
  markers_detected: ArUcoMarkerDetection[];
  feature_tracks_count: number;
  feature_tracks: KltFeatureTrack[];
  visual_odometry_scale_status: 'UNSCALED_RELATIVE';
  processing_time_ms: number;
}



// ──────────────────────────────────────────────────────────────────────────────
// Phase 3A Types: IMU Analytics, Preintegration & Dead Reckoning
// ──────────────────────────────────────────────────────────────────────────────

export interface ImuDiagnostics {
  sample_count: number;
  duration_seconds: number;
  mean_sampling_rate_hz: number;
  dt_min_ms: number;
  dt_max_ms: number;
  dt_median_ms: number;
  timestamp_jitter_std_ms: number;
  duplicate_timestamps_count: number;
  non_monotonic_timestamps_count: number;
  timestamp_gaps_count: number;
  has_nan_or_inf: boolean;
}

export interface SensorBiasEstimate {
  static_window_duration_seconds: number;
  static_sample_count: number;
  measured_gyro_bias_rad_s: [number, number, number];
  gyro_bias_std_rad_s: [number, number, number];
  measured_accel_norm_m_s2: number;
  nominal_gravity_m_s2: number;
  accel_norm_residual_m_s2: number;
  assumed_accel_bias_m_s2: [number, number, number];
  bias_status: string;
}

export interface ImuSamplePoint {
  t_sec: number;
  val: [number, number, number];
}

export interface StateEstimatePoint {
  t_sec: number;
  position: [number, number, number];
  velocity: [number, number, number];
  orientation_euler_deg: [number, number, number];
  quaternion_wxyz: [number, number, number, number];
  linear_accel_world: [number, number, number];
}

export interface ImuAnalysisResponse {
  dataset_id: string;
  diagnostics_accel: ImuDiagnostics;
  diagnostics_gyro: ImuDiagnostics;
  bias_estimate: SensorBiasEstimate;
  subsampled_accel: ImuSamplePoint[];
  subsampled_gyro: ImuSamplePoint[];
  initial_attitude_euler_deg: [number, number, number];
  initial_quaternion_wxyz: [number, number, number, number];
  coordinate_convention: string;
  gravity_vector_world: [number, number, number];
}

export interface PreintegrationResult {
  dataset_id: string;
  start_frame_index: number;
  end_frame_index: number;
  start_timestamp_nanos: number;
  end_timestamp_nanos: number;
  dt_seconds: number;
  imu_sample_count: number;
  delta_rotation_quaternion_wxyz: [number, number, number, number];
  delta_rotation_euler_deg: [number, number, number];
  delta_velocity_m_s: [number, number, number];
  delta_position_meters: [number, number, number];
  gyro_bias_used: [number, number, number];
  accel_bias_used: [number, number, number];
}

export interface DeadReckoningResult {
  dataset_id: string;
  total_samples: number;
  duration_seconds: number;
  trajectory: StateEstimatePoint[];
  final_position_meters: [number, number, number];
  total_distance_traveled_meters: number;
  max_velocity_m_s: number;
  drift_warning: string;
  bias_used: SensorBiasEstimate;
}

// ──────────────────────────────────────────────────────────────────────────────
// Phase 3B Types: Monocular Visual Odometry Baseline
// ──────────────────────────────────────────────────────────────────────────────

export interface TriangulatedPoint {
  point_id: number;
  coordinate_3d: [number, number, number];
  reprojection_residual_px: number;
}

export interface RelativePoseEstimate {
  dataset_id: string;
  frame_idx_0: number;
  frame_idx_1: number;
  status: 'SUCCESS' | 'INSUFFICIENT_PARALLAX' | 'DEGENERATE_POINTS' | 'CHEIRALITY_FAILED';
  scale_status: 'UNSCALED_RELATIVE';
  tracked_features_count: number;
  inliers_count: number;
  inlier_ratio: number;
  triangulated_points_count: number;
  mean_reprojection_error_px: number;
  mean_parallax_px: number;
  rotation_quaternion_wxyz: [number, number, number, number];
  rotation_euler_deg: [number, number, number];
  translation_unit_vector: [number, number, number];
  triangulated_points: TriangulatedPoint[];
  calibration_id_used: string;
}

export interface VoTrajectoryPoint {
  frame_index: number;
  timestamp_nanos: number;
  position: [number, number, number];
  velocity_direction: [number, number, number];
  orientation_euler_deg: [number, number, number];
  quaternion_wxyz: [number, number, number, number];
  inliers_count: number;
  triangulated_points_count: number;
  tracking_status: string;
}

export interface VisualOdometryRequest {
  dataset_id: string;
  start_frame: number;
  end_frame?: number;
  min_parallax_px?: number;
  max_frame_gap?: number;
  max_features?: number;
}

export interface VisualOdometryTrajectoryResult {
  dataset_id: string;
  total_frames_processed: number;
  keyframes_count: number;
  keyframe_indices: number[];
  trajectory: VoTrajectoryPoint[];
  sparse_points_3d: TriangulatedPoint[];
  scale_status: 'UNSCALED_RELATIVE';
  scale_disclaimer: string;
  mean_reprojection_error_px: number;
  tracking_quality: 'HIGH' | 'ACCEPTABLE' | 'LOW';
  calibration_id_used: string;
}


// ──────────────────────────────────────────────────────────────────────────────
// Phase 3C Types: Camera-IMU Synchronization & Extrinsics Readiness
// ──────────────────────────────────────────────────────────────────────────────

export interface ClockDomainAudit {
  camera_timestamp_source: string;
  camera_hardware_level: string;
  imu_clock_source: string;
  common_epoch: string;
  is_hardware_synchronized: boolean;
  raw_start_delta_ms: number;
  raw_end_delta_ms: number;
  overlap_duration_s: number;
  overlap_ratio_percent: number;
  overlapping_frames_count: number;
  total_frames_count: number;
  camera_sampling_rate_hz: number;
  imu_sampling_rate_hz: number;
  estimated_clock_drift_ppm: number;
  empirical_hal_latency_ms?: number;
  empirical_hal_latency_std_ms?: number;
}

export interface SyncBracketStats {
  median_bracket_distance_ms: number;
  max_bracket_distance_ms: number;
  std_bracket_distance_ms: number;
  exposure_time_ms: number;
  interpolation_feasibility: string;
}

export interface ExtrinsicReadinessAudit {
  status: 'NOT_CALIBRATED' | 'CAD_INITIALIZED' | 'CALIBRATED_VERIFIED' | 'UNVERIFIED';
  R_c_b?: number[][] | null;
  t_c_b?: number[] | null;
  calibration_method: string;
  camera_frame_convention: string;
  imu_frame_convention: string;
  readiness_for_fusion: string;
  prerequisites_missing: string[];
}

export interface CameraImuSyncResult {
  dataset_id: string;
  synchronization_status: string;
  synchronization_confidence: string;
  clock_audit: ClockDomainAudit;
  bracket_stats: SyncBracketStats;
  extrinsics: ExtrinsicReadinessAudit;
  diagnostics_summary: string[];
  warnings: string[];
}


// ──────────────────────────────────────────────────────────────────────────────
// Phase 4A Types: Physical Rotational Extrinsic Calibration (Hand-Eye)
// ──────────────────────────────────────────────────────────────────────────────

export interface ExtrinsicCalibrationRequest {
  dataset_id: string;
  marker_size_m?: number;
  min_rotation_deg?: number;
  max_angle_diff_deg?: number;
  train_split_ratio?: number;
}

export interface ExtrinsicCalibrationResult {
  dataset_id: string;
  status: string;
  calibration_status: 'CALIBRATED_VERIFIED' | 'FAILED_VALIDATION' | 'NOT_CALIBRATED';
  R_c_b: number[][];
  quaternion_wxyz: [number, number, number, number];
  euler_angles_deg: [number, number, number];
  determinant: number;
  orthogonality_error: number;
  total_motion_pairs: number;
  inliers_count: number;
  train_pairs_count: number;
  test_pairs_count: number;
  mean_residual_deg: number;
  median_residual_deg: number;
  rmse_residual_deg: number;
  max_residual_deg: number;
  test_rmse_residual_deg: number;
  condition_number: number;
  gyro_bias_used: [number, number, number];
  validation_passed: boolean;
  diagnostics: string[];
  warnings: string[];
}


// ──────────────────────────────────────────────────────────────────────────────
// Workstream B & ES-EKF Types: Room Mapping & Visual-Inertial Fusion
// ──────────────────────────────────────────────────────────────────────────────

export interface RoomLandmark {
  marker_id: number;
  position_world: [number, number, number];
  orientation_quat_wxyz: [number, number, number, number];
  orientation_euler_deg: [number, number, number];
  observation_count: number;
  mean_reprojection_rmse_px: number;
  planar_ambiguity_ratio: number;
  is_primary_anchor: boolean;
  corner_positions_world: [number, number, number][];
  status: 'ANCHOR_ORIGIN' | 'ESTIMATED' | 'CANDIDATE';
}

export interface RoomTrajectoryPoint {
  frame_index: number;
  timestamp_nanos: number;
  position_world: [number, number, number];
  orientation_quat_wxyz: [number, number, number, number];
  orientation_euler_deg: [number, number, number];
  observed_marker_ids: number[];
  reprojection_rmse_px: number;
  status: string;
}

export interface RoomMapResult {
  dataset_id: string;
  status: string;
  world_frame_definition: string;
  primary_anchor_marker_id: number;
  total_frames_processed: number;
  frames_with_detections: number;
  landmarks_count: number;
  landmarks: RoomLandmark[];
  trajectory_points_count: number;
  trajectory: RoomTrajectoryPoint[];
  mean_trajectory_reprojection_rmse: number;
  multi_marker_bundle_count: number;
  diagnostics: string[];
  warnings: string[];
}

export interface EsEkfStatePoint {
  t_sec: number;
  frame_index?: number;
  position: [number, number, number];
  velocity: [number, number, number];
  orientation_euler_deg: [number, number, number];
  quaternion_wxyz: [number, number, number, number];
  gyro_bias: [number, number, number];
  accel_bias: [number, number, number];
  position_std_m: [number, number, number];
  velocity_std_m_s: [number, number, number];
  attitude_std_deg: [number, number, number];
  update_type: string;
}

export interface EsEkfResult {
  dataset_id: string;
  status: string;
  total_states: number;
  trajectory: EsEkfStatePoint[];
  final_gyro_bias: [number, number, number];
  final_accel_bias: [number, number, number];
  gravity_vector_world: [number, number, number];
  r_cb_status: string;
  t_cb_status: string;
  aruco_updates_count: number;
  vo_updates_count: number;
  diagnostics: string[];
  warnings: string[];
}

// ──────────────────────────────────────────────────────────────────────────────
// Workstream C Types: Evaluation, Benchmarking & Trajectory Comparison
// ──────────────────────────────────────────────────────────────────────────────

export interface TrajectoryEvaluationMetrics {
  method_name: string;
  total_states: number;
  duration_seconds: number;
  path_length_meters: number;
  smoothed_path_length_meters?: number | null;
  raw_path_length_meters?: number | null;
  endpoint_drift_meters?: number | null;
  endpoint_drift_pct?: number | null;
  drift_per_meter?: number | null;
  early_drift_5s_meters?: number | null;
  early_drift_10s_meters?: number | null;
  early_drift_20s_meters?: number | null;
  mean_position_jump_per_update_m?: number | null;
  max_position_jump_per_update_m?: number | null;
  runtime_seconds: number;
  realtime_factor: number;
  closed_loop_evaluated?: boolean;
  ground_truth_available: boolean;
  ground_truth_notes: string;
  marker_ref_samples_count?: number | null;
  marker_ref_rmse_meters?: number | null;
  marker_ref_mean_meters?: number | null;
  marker_ref_max_meters?: number | null;
  marker_ref_evaluation_mode?: string | null;
  ate_rmse_se3_meters?: number | null;
  ate_mean_se3_meters?: number | null;
  ate_median_se3_meters?: number | null;
  ate_rmse_sim3_scale_aligned_meters?: number | null;
  rpe_translation_rmse_meters?: number | null;
  loop_closure_events_count: number;
  mean_loop_position_residual_meters?: number | null;
  mean_loop_orientation_residual_deg?: number | null;
  max_loop_position_residual_meters?: number | null;
  landmark_position_error_rmse_m?: number | null;
  waypoint_position_error_rmse_m?: number | null;
  metrics_skipped_reasons?: Record<string, string>;
}

export interface DetectedStopInfo {
  stop_index: number;
  t_start_sec: number;
  t_end_sec: number;
  t_center_sec: number;
  duration_sec: number;
  accel_variance: number;
  gyro_variance: number;
  position_std_m?: number | null;
}

export interface WaypointStopMatch {
  waypoint_id: string;
  waypoint_coords: [number, number, number];
  stop_index?: number | null;
  t_sec?: number | null;
  stop_t_start_sec?: number | null;
  stop_t_end_sec?: number | null;
  timing_source: string;
  matched: boolean;
}

export interface DatasetEvaluationResult {
  dataset_id: string;
  status: string;
  closed_loop_evaluated?: boolean;
  camera_frames_total: number;
  frames_with_markers: number;
  marker_detection_rate_pct: number;
  methods_evaluated: TrajectoryEvaluationMetrics[];
  trajectories_overlay: Record<string, number[][]>;
  reference_trajectory?: number[][] | null;
  ground_truth_trajectory?: number[][] | null;
  error_vs_time?: Record<string, number[]> | null;
  marker_ref_error_times_sec?: number[] | null;
  marker_ref_error_vs_time?: Record<string, number[]> | null;
  landmark_errors?: Record<string, number> | null;
  waypoint_errors?: Record<string, number> | null;
  detected_stops?: DetectedStopInfo[] | null;
  waypoint_matches?: WaypointStopMatch[] | null;
  saved_metrics_json_path?: string | null;
  saved_metrics_csv_path?: string | null;
  warnings?: string[];
  metrics_skipped_summary?: Record<string, string>;
  notes: string[];
}

