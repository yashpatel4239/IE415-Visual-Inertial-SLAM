import axios from 'axios';
import {
  DatasetSummary,
  DatasetValidationResult,
  CalibrationProfile,
  TargetSpecification,
  FramePerceptionResult,
  ImuAnalysisResponse,
  PreintegrationResult,
  DeadReckoningResult,
  RelativePoseEstimate,
  VisualOdometryRequest,
  VisualOdometryTrajectoryResult,
  CameraImuSyncResult,
  ExtrinsicCalibrationRequest,
  ExtrinsicCalibrationResult,
  RoomMapResult,
  EsEkfResult,
  DatasetEvaluationResult,
} from '../types/dataset';

const API_BASE = 'http://127.0.0.1:8000/api/v1';
const DEFAULT_HTTP_TIMEOUT_MS = 30000;

export interface JobStatusResponse<T = any> {
  job_id: string | null;
  dataset_id: string;
  job_type: string;
  status: 'IDLE' | 'RUNNING' | 'COMPLETED' | 'FAILED';
  progress_pct: number;
  stage: string;
  message: string;
  error?: string | null;
  result?: T | null;
  updated_at: string;
}

export function extractApiErrorMessage(err: any, fallback: string): string {
  const detail = err?.response?.data?.detail;
  const statusCode = err?.response?.status;
  if (typeof detail === 'string' && detail.trim()) {
    return detail;
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const formatted = detail
      .map((item: any) => {
        if (typeof item === 'string') return item;
        const loc = Array.isArray(item?.loc) ? item.loc.join('.') : String(item?.loc ?? 'body');
        const msg = item?.msg || JSON.stringify(item);
        return `${loc}: ${msg}`;
      })
      .join('; ');
    return statusCode ? `Validation error (${statusCode}): ${formatted}` : formatted;
  }
  if (detail && typeof detail === 'object') {
    return JSON.stringify(detail);
  }
  if (err?.code === 'ECONNABORTED') return 'Request timed out while contacting the backend server.';
  if (typeof err?.message === 'string' && err.message.trim()) return err.message;
  return fallback;
}

async function pollJobUntilComplete<T>(
  statusUrl: string,
  onProgress?: (status: JobStatusResponse<T>) => void,
  pollIntervalMs: number = 800,
  maxWaitMs: number = 300000
): Promise<T> {
  const startTime = Date.now();
  while (Date.now() - startTime < maxWaitMs) {
    const statusRes = await axios.get<JobStatusResponse<T>>(statusUrl, {
      timeout: DEFAULT_HTTP_TIMEOUT_MS,
    });
    const job = statusRes.data;
    if (onProgress) onProgress(job);

    if (job.status === 'COMPLETED') {
      if (job.result) return job.result;
      throw new Error('Job finished without returning a result.');
    }
    if (job.status === 'FAILED') {
      throw new Error(job.error || job.message || 'Background job failed.');
    }

    await new Promise((resolve) => setTimeout(resolve, pollIntervalMs));
  }
  throw new Error('Computation timed out waiting for background job completion.');
}

export const apiClient = {
  async checkHealth(): Promise<{
    status: string;
    phase: string;
    active_phase?: string;
    version: string;
    storage?: {
      upload_dir: string;
      extracted_dir: string;
      temp_dir: string;
      storage_accessible: boolean;
      using_fallback: boolean;
    };
  }> {
    const res = await axios.get('http://127.0.0.1:8000/health');
    return res.data;
  },

  async listDatasets(): Promise<DatasetSummary[]> {
    const res = await axios.get<DatasetSummary[]>(`${API_BASE}/datasets`);
    return res.data;
  },

  async getDatasetDetails(datasetId: string): Promise<DatasetValidationResult> {
    const res = await axios.get<DatasetValidationResult>(`${API_BASE}/datasets/${datasetId}`);
    return res.data;
  },

  async uploadDataset(file: File, onProgress?: (percent: number) => void): Promise<DatasetValidationResult> {
    const formData = new FormData();
    formData.append('file', file);

    const res = await axios.post<DatasetValidationResult>(`${API_BASE}/datasets/upload`, formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
      onUploadProgress: (progressEvent) => {
        if (progressEvent.total && onProgress) {
          const percent = Math.round((progressEvent.loaded * 100) / progressEvent.total);
          onProgress(percent);
        }
      },
    });
    return res.data;
  },

  getPreviewUrl(datasetId: string): string {
    return `${API_BASE}/datasets/${datasetId}/preview`;
  },

  async deleteDataset(
    datasetId: string,
    force: boolean = false
  ): Promise<{ deleted: string; moved_to: string; moved_zip_to?: string | null }> {
    const res = await axios.delete<{ deleted: string; moved_to: string; moved_zip_to?: string | null }>(
      `http://127.0.0.1:8000/api/datasets/${encodeURIComponent(datasetId)}`,
      {
        params: force ? { force: true } : undefined,
        timeout: DEFAULT_HTTP_TIMEOUT_MS,
      }
    );
    return res.data;
  },

  // ── Phase 2: Calibration APIs ─────────────────────────────────────────────

  async getTargetSpecification(): Promise<TargetSpecification> {
    const res = await axios.get<TargetSpecification>(`${API_BASE}/calibration/target-spec`);
    return res.data;
  },

  async runCalibration(
    datasetId: string,
    patternCols: number = 6,
    patternRows: number = 9,
    squareSizeMm: number = 20.0
  ): Promise<CalibrationProfile> {
    const res = await axios.post<CalibrationProfile>(`${API_BASE}/calibration/calibrate`, {
      dataset_id: datasetId,
      board_type: 'CHECKERBOARD',
      checkerboard: {
        pattern_cols: patternCols,
        pattern_rows: patternRows,
        square_size_mm: squareSizeMm,
      },
    });
    return res.data;
  },

  async getActiveCalibration(): Promise<CalibrationProfile | null> {
    try {
      const res = await axios.get<CalibrationProfile>(`${API_BASE}/calibration/current`);
      return res.data;
    } catch {
      return null;
    }
  },

  getCalibrationPreviewUrl(
    datasetId: string,
    frameIndex: number,
    patternCols: number = 6,
    patternRows: number = 9
  ): string {
    const url = new URL(`${API_BASE}/calibration/${datasetId}/preview/${frameIndex}`);
    url.searchParams.set('pattern_cols', patternCols.toString());
    url.searchParams.set('pattern_rows', patternRows.toString());
    return url.toString();
  },

  // ── Phase 2: Visual Perception APIs ────────────────────────────────────────

  async processFramePerception(
    datasetId: string,
    frameIndex: number,
    markerSizeM?: number
  ): Promise<FramePerceptionResult> {
    const params: Record<string, any> = {};
    if (markerSizeM !== undefined && markerSizeM > 0) {
      params.marker_size_m = markerSizeM;
    }
    const res = await axios.post<FramePerceptionResult>(
      `${API_BASE}/vision/${datasetId}/process-frame/${frameIndex}`,
      null,
      { params }
    );
    return res.data;
  },

  getAnnotatedFrameUrl(
    datasetId: string,
    frameIndex: number,
    markerSizeM?: number,
    drawFeatures: boolean = true,
    drawMarkers: boolean = true
  ): string {
    const url = new URL(`${API_BASE}/vision/${datasetId}/annotated-frame/${frameIndex}`);
    if (markerSizeM !== undefined && markerSizeM > 0) {
      url.searchParams.set('marker_size_m', markerSizeM.toString());
    }
    url.searchParams.set('draw_features', drawFeatures.toString());
    url.searchParams.set('draw_markers', drawMarkers.toString());
    return url.toString();
  },

  // ── Phase 3A: IMU Processing & Kinematics APIs ────────────────────────────

  async getImuAnalysis(datasetId: string, staticWindowDuration: number = 1.0): Promise<ImuAnalysisResponse> {
    const res = await axios.get<ImuAnalysisResponse>(`${API_BASE}/imu/analysis/${datasetId}`, {
      params: { static_window_duration: staticWindowDuration },
    });
    return res.data;
  },

  async preintegrateKeyframes(
    datasetId: string,
    startFrameIndex: number,
    endFrameIndex: number,
    customGyroBias?: number[],
    customAccelBias?: number[]
  ): Promise<PreintegrationResult> {
    const res = await axios.post<PreintegrationResult>(`${API_BASE}/imu/preintegrate`, {
      dataset_id: datasetId,
      start_frame_index: startFrameIndex,
      end_frame_index: endFrameIndex,
      custom_gyro_bias: customGyroBias,
      custom_accel_bias: customAccelBias,
    });
    return res.data;
  },

  async runDeadReckoning(
    datasetId: string,
    useGravityAlignment: boolean = true,
    useMeasuredBias: boolean = true,
    staticWindowDuration: number = 1.0,
    decimationStep: number = 4
  ): Promise<DeadReckoningResult> {
    const res = await axios.post<DeadReckoningResult>(`${API_BASE}/imu/dead-reckon`, {
      dataset_id: datasetId,
      use_gravity_alignment: useGravityAlignment,
      use_measured_bias: useMeasuredBias,
      static_window_duration: staticWindowDuration,
      decimation_step: decimationStep,
    });
    return res.data;
  },

  // ── Phase 3B: Monocular Visual Odometry Baseline APIs ──────────────────────

  async getRelativePose(
    datasetId: string,
    frame0: number,
    frame1: number,
    maxFeatures: number = 300
  ): Promise<RelativePoseEstimate> {
    const res = await axios.get<RelativePoseEstimate>(
      API_BASE + '/vision/' + datasetId + '/relative-pose',
      {
        params: {
          frame_0: frame0,
          frame_1: frame1,
          max_features: maxFeatures,
        },
      }
    );
    return res.data;
  },

  async runVisualOdometry(
    datasetId: string,
    request: Partial<VisualOdometryRequest>
  ): Promise<VisualOdometryTrajectoryResult> {
    const res = await axios.post<VisualOdometryTrajectoryResult>(
      API_BASE + '/vision/' + datasetId + '/visual-odometry',
      {
        dataset_id: datasetId,
        start_frame: request.start_frame ?? 0,
        end_frame: request.end_frame,
        min_parallax_px: request.min_parallax_px ?? 6.0,
        max_frame_gap: request.max_frame_gap ?? 10,
        max_features: request.max_features ?? 300,
      }
    );
    return res.data;
  },

  // ── Phase 3C: Camera-IMU Sync & Extrinsic Readiness APIs ─────────────────

  async getSyncReadiness(datasetId: string): Promise<CameraImuSyncResult> {
    const res = await axios.get<CameraImuSyncResult>(
      API_BASE + '/calibration/' + datasetId + '/sync-readiness'
    );
    return res.data;
  },

  // ── Phase 4A: Rotational Hand-Eye Extrinsic Calibration API ───────────────

  async calibrateExtrinsics(
    datasetId: string,
    request?: Partial<ExtrinsicCalibrationRequest>
  ): Promise<ExtrinsicCalibrationResult> {
    const res = await axios.post<ExtrinsicCalibrationResult>(
      API_BASE + '/calibration/' + datasetId + '/calibrate-extrinsics',
      {
        dataset_id: datasetId,
        marker_size_m: request?.marker_size_m ?? 0.100,
        min_rotation_deg: request?.min_rotation_deg ?? 3.0,
        max_angle_diff_deg: request?.max_angle_diff_deg ?? 2.5,
        train_split_ratio: request?.train_split_ratio ?? 0.65,
      }
    );
    return res.data;
  },

  // ── Workstream B: ArUco-based Room Mapping APIs ──────────────────────────

  async buildRoomMap(
    datasetId: string,
    markerSizeM: number = 0.100,
    primaryAnchorId: number = 0,
    onProgress?: (status: JobStatusResponse<RoomMapResult>) => void
  ): Promise<RoomMapResult> {
    const startRes = await axios.post<JobStatusResponse<RoomMapResult>>(
      `${API_BASE}/mapping/${datasetId}/build-room-map/start`,
      {
        dataset_id: datasetId,
        marker_size_m: markerSizeM,
        primary_anchor_id: primaryAnchorId,
      },
      { timeout: DEFAULT_HTTP_TIMEOUT_MS }
    );
    if (onProgress) onProgress(startRes.data);
    return pollJobUntilComplete<RoomMapResult>(
      `${API_BASE}/mapping/${datasetId}/build-room-map/status`,
      onProgress
    );
  },

  async getBuildRoomMapStatus(datasetId: string): Promise<JobStatusResponse<RoomMapResult>> {
    const res = await axios.get<JobStatusResponse<RoomMapResult>>(
      `${API_BASE}/mapping/${datasetId}/build-room-map/status`,
      { timeout: DEFAULT_HTTP_TIMEOUT_MS }
    );
    return res.data;
  },

  async getRoomMap(datasetId: string): Promise<RoomMapResult> {
    const res = await axios.get<RoomMapResult>(
      `${API_BASE}/mapping/${datasetId}/room-map`,
      { timeout: DEFAULT_HTTP_TIMEOUT_MS }
    );
    return res.data;
  },

  // ── Workstream A: Visual-Inertial ES-EKF APIs ────────────────────────────

  async runEsEkf(
    datasetId: string,
    enableArucoUpdates: boolean = true,
    enableVoUpdates: boolean = false,
    onProgress?: (status: JobStatusResponse<EsEkfResult>) => void
  ): Promise<EsEkfResult> {
    const startRes = await axios.post<JobStatusResponse<EsEkfResult>>(
      `${API_BASE}/fusion/${datasetId}/run-es-ekf/start`,
      {
        dataset_id: datasetId,
        enable_aruco_updates: enableArucoUpdates,
        enable_vo_updates: enableVoUpdates,
      },
      { timeout: DEFAULT_HTTP_TIMEOUT_MS }
    );
    if (onProgress) onProgress(startRes.data);
    return pollJobUntilComplete<EsEkfResult>(
      `${API_BASE}/fusion/${datasetId}/run-es-ekf/status`,
      onProgress
    );
  },

  async getRunEsEkfStatus(datasetId: string): Promise<JobStatusResponse<EsEkfResult>> {
    const res = await axios.get<JobStatusResponse<EsEkfResult>>(
      `${API_BASE}/fusion/${datasetId}/run-es-ekf/status`,
      { timeout: DEFAULT_HTTP_TIMEOUT_MS }
    );
    return res.data;
  },

  async getEsEkfResult(datasetId: string): Promise<EsEkfResult> {
    const res = await axios.get<EsEkfResult>(
      `${API_BASE}/fusion/${datasetId}/es-ekf-result`,
      { timeout: DEFAULT_HTTP_TIMEOUT_MS }
    );
    return res.data;
  },

  // ── Workstream C: Trajectory Evaluation & Benchmarking APIs ─────────────

  async runBenchmark(
    datasetId: string,
    options?: {
      closed_loop?: boolean;
      ground_truth_type?: string | null;
      ground_truth_content?: string | null;
    },
    onProgress?: (status: JobStatusResponse<DatasetEvaluationResult>) => void
  ): Promise<DatasetEvaluationResult> {
    const payload: Record<string, any> = {
      dataset_id: datasetId,
      closed_loop: options?.closed_loop ?? false,
    };
    const trimmedContent = options?.ground_truth_content?.trim();
    if (trimmedContent) {
      payload.ground_truth_content = trimmedContent;
      if (options?.ground_truth_type && options.ground_truth_type.trim()) {
        payload.ground_truth_type = options.ground_truth_type.trim().toLowerCase();
      }
    }

    const startRes = await axios.post<JobStatusResponse<DatasetEvaluationResult>>(
      `${API_BASE}/evaluation/${datasetId}/benchmark/start`,
      payload,
      { timeout: DEFAULT_HTTP_TIMEOUT_MS }
    );
    if (onProgress) onProgress(startRes.data);
    return pollJobUntilComplete<DatasetEvaluationResult>(
      `${API_BASE}/evaluation/${datasetId}/benchmark/status`,
      onProgress
    );
  },

  async getBenchmarkStatus(datasetId: string): Promise<JobStatusResponse<DatasetEvaluationResult>> {
    const res = await axios.get<JobStatusResponse<DatasetEvaluationResult>>(
      `${API_BASE}/evaluation/${datasetId}/benchmark/status`,
      { timeout: DEFAULT_HTTP_TIMEOUT_MS }
    );
    return res.data;
  },

  async getBenchmark(datasetId: string): Promise<DatasetEvaluationResult> {
    const res = await axios.get<DatasetEvaluationResult>(
      `${API_BASE}/evaluation/${datasetId}/benchmark`,
      { timeout: DEFAULT_HTTP_TIMEOUT_MS }
    );
    return res.data;
  },
};
