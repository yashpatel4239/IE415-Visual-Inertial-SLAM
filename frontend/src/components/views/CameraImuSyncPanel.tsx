import React, { useState, useEffect } from 'react';
import { apiClient } from '../../api/client';
import {
  CameraImuSyncResult,
  ExtrinsicCalibrationResult,
} from '../../types/dataset';
import {
  Clock,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Layers,
  RefreshCw,
  ShieldAlert,
  Play,
  CheckCircle,
} from 'lucide-react';

interface CameraImuSyncPanelProps {
  selectedDatasetId: string | null;
}

export const CameraImuSyncPanel: React.FC<CameraImuSyncPanelProps> = ({ selectedDatasetId }) => {
  const [syncData, setSyncData] = useState<CameraImuSyncResult | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Phase 4A Hand-Eye Calibration state
  const [calibResult, setCalibResult] = useState<ExtrinsicCalibrationResult | null>(null);
  const [isCalibrating, setIsCalibrating] = useState(false);
  const [calibError, setCalibError] = useState<string | null>(null);

  const handleRunExtrinsicCalibration = async () => {
    if (!selectedDatasetId) return;
    setIsCalibrating(true);
    setCalibError(null);
    try {
      const res = await apiClient.calibrateExtrinsics(selectedDatasetId);
      setCalibResult(res);
    } catch (e: any) {
      console.error('Extrinsic calibration failed:', e);
      setCalibError(e.response?.data?.detail || e.message || 'Extrinsic calibration failed.');
    } finally {
      setIsCalibrating(false);
    }
  };

  const fetchSyncAudit = async () => {
    if (!selectedDatasetId) return;
    setIsLoading(true);
    setError(null);
    try {
      const data = await apiClient.getSyncReadiness(selectedDatasetId);
      setSyncData(data);
    } catch (e: any) {
      console.error('Failed to load Camera-IMU sync audit:', e);
      setError(e.response?.data?.detail || e.message || 'Failed to load sync audit.');
      setSyncData(null);
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    fetchSyncAudit();
  }, [selectedDatasetId]);

  return (
    <div className="space-y-6">
      {/* Top Banner / Actions */}
      <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="flex items-center space-x-3.5">
          <div className="p-2.5 bg-sky-500/10 rounded-lg text-sky-400 border border-sky-500/20">
            <Clock className="w-5 h-5" />
          </div>
          <div>
            <h3 className="text-sm font-bold text-white flex items-center space-x-2">
              <span>Camera-IMU Synchronization & Extrinsic Readiness</span>
              {isLoading && <RefreshCw className="w-3.5 h-3.5 text-sky-400 animate-spin" />}
              {syncData && (
                <span
                  className={`text-[10px] px-2 py-0.5 rounded font-mono font-bold ${
                    syncData.synchronization_status === 'HARDWARE_ALIGNED_MONOTONIC'
                      ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                      : 'bg-amber-500/20 text-amber-300 border border-amber-500/30'
                  }`}
                >
                  {syncData.synchronization_status}
                </span>
              )}
            </h3>
            <p className="text-xs text-slate-400">
              Auditing Android Camera2 REALTIME vs CLOCK_BOOTTIME • IMU bracket gaps • Spatial extrinsics
            </p>
          </div>
        </div>

        <button
          onClick={fetchSyncAudit}
          disabled={isLoading || !selectedDatasetId}
          className="flex items-center space-x-2 py-2 px-3.5 bg-slate-800 hover:bg-slate-700 disabled:opacity-40 rounded-lg text-xs font-mono text-slate-200 border border-slate-700 transition"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${isLoading ? 'animate-spin' : ''}`} />
          <span>Re-audit Synchronization</span>
        </button>
      </div>

      {error && (
        <div className="p-4 bg-red-500/10 border border-red-500/30 rounded-xl text-xs text-red-300 font-mono flex items-center space-x-3">
          <AlertTriangle className="w-5 h-5 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {syncData && (
        <div className="space-y-6">
          {/* Main 2-Column Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
            {/* Card 1: Clock Domains & Temporal Bracketing */}
            <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 space-y-4">
              <div className="flex items-center justify-between border-b border-slate-700/60 pb-3">
                <div className="flex items-center space-x-2">
                  <Cpu className="w-4 h-4 text-sky-400" />
                  <span className="text-xs font-bold text-white uppercase tracking-wider font-mono">
                    Clock Domain Synchronization
                  </span>
                </div>
                <span className="px-2 py-0.5 rounded bg-sky-500/10 text-sky-300 border border-sky-500/20 font-mono text-[10px]">
                  Confidence: {syncData.synchronization_confidence}
                </span>
              </div>

              {/* Clock Domain Attributes */}
              <div className="grid grid-cols-2 gap-3 text-xs font-mono">
                <div className="bg-slate-900/80 p-2.5 rounded-lg border border-slate-800 space-y-1">
                  <span className="text-slate-500 text-[10px] block">Camera Clock Source:</span>
                  <span className="font-bold text-emerald-400">
                    {syncData.clock_audit.camera_timestamp_source}
                  </span>
                  <span className="text-[10px] text-slate-400 block">
                    HAL Level: {syncData.clock_audit.camera_hardware_level}
                  </span>
                </div>

                <div className="bg-slate-900/80 p-2.5 rounded-lg border border-slate-800 space-y-1">
                  <span className="text-slate-500 text-[10px] block">IMU Clock Source:</span>
                  <span className="font-bold text-emerald-400">
                    {syncData.clock_audit.imu_clock_source}
                  </span>
                  <span className="text-[10px] text-slate-400 block">
                    Epoch: {syncData.clock_audit.common_epoch}
                  </span>
                </div>
              </div>

              {/* Overlap & Bracketing Stats */}
              <div className="p-3 bg-slate-900/80 rounded-lg border border-slate-800 space-y-2 text-xs font-mono">
                <div className="flex justify-between">
                  <span className="text-slate-400">Temporal Overlap:</span>
                  <span className="font-bold text-white">
                    {syncData.clock_audit.overlap_duration_s} s ({syncData.clock_audit.overlap_ratio_percent}%)
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Bracketed Frames:</span>
                  <span className="font-bold text-emerald-400">
                    {syncData.clock_audit.overlapping_frames_count} / {syncData.clock_audit.total_frames_count} frames
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Median IMU Bracket Gap:</span>
                  <span className="font-bold text-sky-400">
                    {syncData.bracket_stats.median_bracket_distance_ms} ms (max: {syncData.bracket_stats.max_bracket_distance_ms} ms)
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Camera Sampling Rate:</span>
                  <span className="text-slate-300">{syncData.clock_audit.camera_sampling_rate_hz} Hz</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">IMU Sampling Rate:</span>
                  <span className="text-slate-300">{syncData.clock_audit.imu_sampling_rate_hz} Hz</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Interpolation Feasibility:</span>
                  <span className="text-emerald-400 font-bold">
                    {syncData.bracket_stats.interpolation_feasibility}
                  </span>
                </div>
              </div>

              {/* HAL Latency Note */}
              {syncData.clock_audit.empirical_hal_latency_ms !== null &&
                syncData.clock_audit.empirical_hal_latency_ms !== undefined && (
                  <div className="p-3 bg-slate-950 rounded-lg border border-slate-800/80 text-[11px] font-mono text-slate-400 space-y-1">
                    <div className="flex justify-between text-slate-300">
                      <span>Android Framework IPC Latency:</span>
                      <span className="text-amber-300">
                        {syncData.clock_audit.empirical_hal_latency_ms} ms (±{syncData.clock_audit.empirical_hal_latency_std_ms} ms)
                      </span>
                    </div>
                    <p className="text-[10px] text-slate-500 leading-snug">
                      Measured by on-device TimebaseSampler. Represents asynchronous IPC dispatch overhead to JVM
                      callback. Raw hardware driver stamps in CSV are unaffected.
                    </p>
                  </div>
                )}
            </div>

            {/* Card 2: Extrinsics Readiness & Coordinate Frame Audit */}
            <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 space-y-4">
              <div className="flex items-center justify-between border-b border-slate-700/60 pb-3">
                <div className="flex items-center space-x-2">
                  <Layers className="w-4 h-4 text-amber-400" />
                  <span className="text-xs font-bold text-white uppercase tracking-wider font-mono">
                    Spatial Extrinsics Audit (Zero Fabrication)
                  </span>
                </div>
                <span className="px-2 py-0.5 rounded bg-red-500/20 text-red-300 border border-red-500/30 font-mono text-[10px] font-bold">
                  {syncData.extrinsics.status}
                </span>
              </div>

              {/* Zero-Fabrication Alert Banner */}
              <div className="bg-red-500/10 border border-red-500/30 rounded-lg p-3 space-y-1 text-xs">
                <div className="flex items-center space-x-2 text-red-400 font-bold font-mono">
                  <ShieldAlert className="w-4 h-4 shrink-0" />
                  <span>EXTRINSICS NOT CALIBRATED – FUSION BLOCKED</span>
                </div>
                <p className="text-slate-300 text-[11px] leading-relaxed">
                  Camera-to-IMU rotation <code className="text-red-200">R_cb</code> and translation <code className="text-red-200">t_cb</code> have not been physically calibrated.
                  Per scientific integrity standards, no fabricated values or placeholder matrices are used.
                </p>
              </div>

              {/* Coordinate Frame Conventions */}
              <div className="space-y-2 text-xs font-mono">
                <div className="bg-slate-900/80 p-2.5 rounded-lg border border-slate-800 space-y-1">
                  <span className="text-slate-500 text-[10px] uppercase block">Camera Frame Convention:</span>
                  <span className="font-semibold text-sky-300 block">
                    {syncData.extrinsics.camera_frame_convention}
                  </span>
                  <p className="text-[10px] text-slate-500 leading-snug">
                    Standard OpenCV pinhole coordinate system (+Z forwards out of lens).
                  </p>
                </div>

                <div className="bg-slate-900/80 p-2.5 rounded-lg border border-slate-800 space-y-1">
                  <span className="text-slate-500 text-[10px] uppercase block">IMU Body Frame Convention:</span>
                  <span className="font-semibold text-emerald-300 block">
                    {syncData.extrinsics.imu_frame_convention}
                  </span>
                  <p className="text-[10px] text-slate-500 leading-snug">
                    Standard Android SensorEvent coordinate frame (+Z out of screen toward user).
                  </p>
                </div>
              </div>

              {/* Missing Prerequisites List */}
              <div className="bg-slate-900/60 p-3 rounded-lg border border-slate-800 space-y-2 text-xs font-mono">
                <span className="font-bold text-amber-400 block text-[11px]">
                  Prerequisites Required for Phase 4 (ES-EKF):
                </span>
                <ul className="list-disc list-inside space-y-1 text-[10px] text-slate-400">
                  {syncData.extrinsics.prerequisites_missing.map((req, i) => (
                    <li key={i}>{req}</li>
                  ))}
                </ul>
              </div>
            </div>
          </div>

          {/* Phase 4A: Rotational Hand-Eye Calibration Card */}
          <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 space-y-4">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 border-b border-slate-700/60 pb-3">
              <div className="flex items-center space-x-2.5">
                <div className="p-2 bg-emerald-500/10 rounded-lg text-emerald-400 border border-emerald-500/20">
                  <Play className="w-4 h-4" />
                </div>
                <div>
                  <h4 className="text-sm font-bold text-white flex items-center space-x-2">
                    <span>Physical Rotational Hand-Eye Calibration (Phase 4A)</span>
                    <span className="text-[10px] px-2 py-0.5 rounded bg-slate-900 border border-slate-700 text-sky-300 font-mono">
                      A_k · R_cb = R_cb · B_k
                    </span>
                  </h4>
                  <p className="text-[11px] text-slate-400">
                    Matches 6-DoF ArUco relative rotations against high-rate gyroscope preintegration using Quaternion SVD.
                  </p>
                </div>
              </div>

              <button
                onClick={handleRunExtrinsicCalibration}
                disabled={isCalibrating || !selectedDatasetId}
                className="flex items-center space-x-2 py-2.5 px-4 bg-emerald-500 hover:bg-emerald-400 disabled:opacity-40 rounded-lg text-slate-950 font-bold text-xs transition"
              >
                {isCalibrating ? (
                  <>
                    <RefreshCw className="w-4 h-4 animate-spin" />
                    <span>Solving Hand-Eye System...</span>
                  </>
                ) : (
                  <>
                    <Play className="w-4 h-4" />
                    <span>Run Hand-Eye Calibration</span>
                  </>
                )}
              </button>
            </div>

            {calibError && (
              <div className="p-3 bg-red-500/10 border border-red-500/30 rounded-lg text-xs text-red-300 font-mono flex items-center space-x-2">
                <AlertTriangle className="w-4 h-4 shrink-0" />
                <span>{calibError}</span>
              </div>
            )}

            {calibResult && (
              <div className="space-y-4 font-mono text-xs">
                {/* Status Bar */}
                <div className="flex flex-wrap items-center justify-between gap-2 p-3 bg-slate-900/80 rounded-lg border border-slate-800">
                  <div className="flex items-center space-x-2">
                    <span className="text-slate-400">Status:</span>
                    <span
                      className={`px-2 py-0.5 rounded font-bold text-[10px] ${
                        calibResult.validation_passed
                          ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                          : 'bg-red-500/20 text-red-300 border border-red-500/30'
                      }`}
                    >
                      {calibResult.calibration_status}
                    </span>
                    {calibResult.validation_passed && (
                      <span className="flex items-center space-x-1 text-emerald-400 text-[10px]">
                        <CheckCircle className="w-3.5 h-3.5" />
                        <span>VALIDATION PASSED</span>
                      </span>
                    )}
                  </div>

                  <div className="flex items-center space-x-4 text-[11px] text-slate-300">
                    <span>
                      Inliers: <strong className="text-white">{calibResult.total_motion_pairs} pairs</strong> ({calibResult.train_pairs_count} train / {calibResult.test_pairs_count} test)
                    </span>
                    <span>
                      Conditioning: <strong className="text-sky-400">{calibResult.condition_number.toFixed(2)}</strong>
                    </span>
                  </div>
                </div>

                {/* Grid: Rotation Matrix & Diagnostics */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {/* Left: 3x3 Rotation Matrix R_cb */}
                  <div className="bg-slate-900/90 p-3.5 rounded-lg border border-slate-800 space-y-2">
                    <div className="flex justify-between text-[11px] text-slate-400 border-b border-slate-800 pb-1.5">
                      <span className="font-bold text-white uppercase">Estimated R_cb Matrix (Body → Camera):</span>
                      <span className="text-slate-500">det(R) = {calibResult.determinant.toFixed(6)}</span>
                    </div>

                    <div className="grid grid-cols-3 gap-1.5 text-center text-[11px] font-mono py-1">
                      {calibResult.R_c_b.map((row, rIdx) =>
                        row.map((val, cIdx) => (
                          <div
                            key={`${rIdx}-${cIdx}`}
                            className="bg-slate-950 p-1.5 rounded border border-slate-800 text-sky-300"
                          >
                            {val.toFixed(5)}
                          </div>
                        ))
                      )}
                    </div>

                    <div className="pt-1.5 border-t border-slate-800/80 space-y-1 text-[10px] text-slate-400">
                      <div className="flex justify-between">
                        <span>Unit Quaternion [w, x, y, z]:</span>
                        <span className="text-emerald-300">[{calibResult.quaternion_wxyz.map((q) => q.toFixed(4)).join(', ')}]</span>
                      </div>
                      <div className="flex justify-between">
                        <span>Euler Angles [Roll, Pitch, Yaw]:</span>
                        <span className="text-amber-300">[{calibResult.euler_angles_deg.map((e) => e.toFixed(2)).join('°, ')}°]</span>
                      </div>
                      <div className="flex justify-between">
                        <span>Orthogonality Error ||R^T R - I||:</span>
                        <span className="text-slate-300">{calibResult.orthogonality_error.toExponential(2)}</span>
                      </div>
                    </div>
                  </div>

                  {/* Right: Residual Metrics & Validation Split */}
                  <div className="bg-slate-900/90 p-3.5 rounded-lg border border-slate-800 space-y-2.5">
                    <span className="font-bold text-white text-[11px] uppercase block border-b border-slate-800 pb-1.5">
                      Geodesic Residual Metrics & Hold-Out Validation:
                    </span>

                    <div className="grid grid-cols-2 gap-2 text-[11px]">
                      <div className="bg-slate-950 p-2 rounded border border-slate-800 flex justify-between">
                        <span className="text-slate-400">Train RMSE:</span>
                        <span className="font-bold text-emerald-400">{calibResult.rmse_residual_deg.toFixed(2)}°</span>
                      </div>
                      <div className="bg-slate-950 p-2 rounded border border-slate-800 flex justify-between">
                        <span className="text-slate-400">Test RMSE:</span>
                        <span className="font-bold text-sky-400">{calibResult.test_rmse_residual_deg.toFixed(2)}°</span>
                      </div>
                      <div className="bg-slate-950 p-2 rounded border border-slate-800 flex justify-between">
                        <span className="text-slate-400">Median Error:</span>
                        <span className="font-bold text-white">{calibResult.median_residual_deg.toFixed(2)}°</span>
                      </div>
                      <div className="bg-slate-950 p-2 rounded border border-slate-800 flex justify-between">
                        <span className="text-slate-400">Max Error:</span>
                        <span className="font-bold text-amber-300">{calibResult.max_residual_deg.toFixed(2)}°</span>
                      </div>
                    </div>

                    <div className="p-2.5 bg-slate-950 rounded border border-slate-800 text-[10px] text-slate-400 space-y-1">
                      <span className="text-amber-300 font-bold block uppercase">Zero-Fabrication Constraint:</span>
                      <p className="leading-snug">
                        Rotation R_cb is physically estimated from recorded excitation data. Translation lever arm t_cb is NOT estimated or invented, adhering strictly to observable parameter standards.
                      </p>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Diagnostics Summary Box */}
          <div className="bg-slate-800/40 border border-slate-700/80 rounded-xl p-5 space-y-3 font-mono text-xs">
            <span className="font-bold text-slate-300 uppercase tracking-wider block">
              Automated Audit Findings & Scientific Validation
            </span>
            <div className="space-y-1.5 text-slate-400 text-[11px]">
              {syncData.diagnostics_summary.map((diag, i) => (
                <div key={i} className="flex items-start space-x-2">
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />
                  <span>{diag}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
