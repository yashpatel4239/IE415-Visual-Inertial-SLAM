import React from 'react';
import { DatasetValidationResult } from '../types/dataset';
import { apiClient } from '../api/client';
import {
  Smartphone,
  Camera,
  Activity,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Compass,
} from 'lucide-react';

interface DatasetDetailViewProps {
  dataset: DatasetValidationResult;
}

export const DatasetDetailView: React.FC<DatasetDetailViewProps> = ({ dataset }) => {
  return (
    <div className="space-y-6">
      {/* Top Banner: Verification Status */}
      <div
        className={`p-4 rounded-xl border flex items-center justify-between ${
          dataset.is_valid
            ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-200'
            : 'bg-rose-500/10 border-rose-500/30 text-rose-200'
        }`}
      >
        <div className="flex items-center space-x-3">
          {dataset.is_valid ? (
            <CheckCircle2 className="w-6 h-6 text-emerald-400" />
          ) : (
            <XCircle className="w-6 h-6 text-rose-400" />
          )}
          <div>
            <h3 className="text-sm font-bold">
              {dataset.is_valid
                ? 'Dataset Passed Phase 1 Ingestion Checks'
                : 'Dataset Validation Failed — Unsafe for State Estimation'}
            </h3>
            <p className="text-xs opacity-90">
              {dataset.is_valid
                ? 'Strict monotonic timestamps confirmed across Camera and 6-axis IMU streams.'
                : 'Critical non-monotonicity or missing essential sensor streams.'}
            </p>
          </div>
        </div>

        <div className="text-right font-mono text-xs">
          <div>ID: {dataset.dataset_id}</div>
          <div className="text-slate-400">{dataset.camera_stats.duration_seconds.toFixed(2)}s duration</div>
        </div>
      </div>

      {/* Extrinsics Status Warning (Requirement: Do not assume phone axis conventions) */}
      <div className="p-4 rounded-xl border bg-amber-500/10 border-amber-500/30 text-amber-200">
        <div className="flex items-start space-x-3">
          <Compass className="w-5 h-5 text-amber-400 mt-0.5 shrink-0" />
          <div className="text-xs space-y-1">
            <span className="font-bold uppercase tracking-wider text-amber-300">
              Camera-to-IMU Extrinsics: {dataset.extrinsics.status}
            </span>
            <p className="text-amber-200/90 leading-relaxed">
              Spatial transformation T_c_b has not been calibrated. The backend will not assume nominal
              chassis alignment. A two-stage calibration (gravity alignment + visual-inertial target motion)
              is required before Tier 4/5 fusion.
            </p>
          </div>
        </div>
      </div>

      {/* Warnings & Errors List */}
      {(dataset.errors.length > 0 || dataset.warnings.length > 0) && (
        <div className="space-y-2">
          {dataset.errors.map((err, i) => (
            <div
              key={`err-${i}`}
              className="p-3 bg-rose-500/10 border border-rose-500/30 rounded-lg flex items-center space-x-2 text-xs text-rose-300"
            >
              <XCircle className="w-4 h-4 shrink-0 text-rose-400" />
              <span>{err}</span>
            </div>
          ))}
          {dataset.warnings.map((warn, i) => (
            <div
              key={`warn-${i}`}
              className="p-3 bg-amber-500/10 border border-amber-500/30 rounded-lg flex items-center space-x-2 text-xs text-amber-300"
            >
              <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400" />
              <span>{warn}</span>
            </div>
          ))}
        </div>
      )}

      {/* Grid: Probed Hardware & Streams */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {/* Card 1: Device Probe */}
        <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 shadow-lg">
          <div className="flex items-center space-x-2 text-sky-400 mb-3">
            <Smartphone className="w-4 h-4" />
            <h4 className="text-xs font-bold uppercase tracking-wider text-white">Hardware Diagnostics</h4>
          </div>
          <div className="space-y-2 text-xs font-mono text-slate-300">
            <div className="flex justify-between py-1 border-b border-slate-700/50">
              <span className="text-slate-400">Device:</span>
              <span className="text-white font-medium">{dataset.device.market_name}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-700/50">
              <span className="text-slate-400">Model:</span>
              <span>{dataset.device.model}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-700/50">
              <span className="text-slate-400">Android:</span>
              <span>v{dataset.device.android_version} (API {dataset.device.sdk_int})</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-700/50">
              <span className="text-slate-400">Camera HW Level:</span>
              <span className="text-sky-300">{dataset.device.camera_hardware_level}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-700/50">
              <span className="text-slate-400">Time Source:</span>
              <span className="text-emerald-300">{dataset.device.camera_timestamp_source}</span>
            </div>
            <div className="flex justify-between py-1">
              <span className="text-slate-400">Uncalibrated Sensors:</span>
              <span className={dataset.device.accel_uncalibrated_supported ? 'text-emerald-400' : 'text-slate-400'}>
                {dataset.device.accel_uncalibrated_supported ? 'Active' : 'Calibrated Only'}
              </span>
            </div>
          </div>
        </div>

        {/* Card 2: Camera Stream Statistics */}
        <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 shadow-lg">
          <div className="flex items-center space-x-2 text-sky-400 mb-3">
            <Camera className="w-4 h-4" />
            <h4 className="text-xs font-bold uppercase tracking-wider text-white">Camera Video Stream</h4>
          </div>
          <div className="space-y-2 text-xs font-mono text-slate-300">
            <div className="flex justify-between py-1 border-b border-slate-700/50">
              <span className="text-slate-400">Resolution:</span>
              <span className="text-white font-semibold">
                {dataset.camera_settings.achieved_resolution
                  ? `${dataset.camera_settings.achieved_resolution[0]}x${dataset.camera_settings.achieved_resolution[1]}`
                  : `${dataset.camera_settings.target_resolution[0]}x${dataset.camera_settings.target_resolution[1]}`}
              </span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-700/50">
              <span className="text-slate-400">Mean Rate:</span>
              <span className="text-sky-300 font-bold">{dataset.camera_stats.mean_rate_hz.toFixed(2)} FPS</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-700/50">
              <span className="text-slate-400">Total Frames:</span>
              <span>{dataset.camera_stats.sample_count}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-700/50">
              <span className="text-slate-400">Inter-frame Jitter:</span>
              <span>{dataset.camera_stats.jitter_std_ms.toFixed(3)} ms std</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-700/50">
              <span className="text-slate-400">Delayed Frames:</span>
              <span className={dataset.camera_stats.dropped_or_delayed_count > 0 ? 'text-amber-400' : 'text-emerald-400'}>
                {dataset.camera_stats.dropped_or_delayed_count}
              </span>
            </div>
            <div className="flex justify-between py-1">
              <span className="text-slate-400">Monotonicity:</span>
              <span className={dataset.camera_stats.is_strictly_monotonic ? 'text-emerald-400' : 'text-rose-400'}>
                {dataset.camera_stats.is_strictly_monotonic ? 'Verified' : 'Non-Monotonic'}
              </span>
            </div>
          </div>
        </div>

        {/* Card 3: IMU Stream Statistics */}
        <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 shadow-lg">
          <div className="flex items-center space-x-2 text-amber-400 mb-3">
            <Activity className="w-4 h-4" />
            <h4 className="text-xs font-bold uppercase tracking-wider text-white">6-Axis IMU Stream</h4>
          </div>
          <div className="space-y-2 text-xs font-mono text-slate-300">
            <div className="flex justify-between py-1 border-b border-slate-700/50">
              <span className="text-slate-400">Accel Rate:</span>
              <span className="text-amber-300 font-bold">{dataset.accel_stats.mean_rate_hz.toFixed(1)} Hz</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-700/50">
              <span className="text-slate-400">Gyro Rate:</span>
              <span className="text-amber-300 font-bold">{dataset.gyro_stats.mean_rate_hz.toFixed(1)} Hz</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-700/50">
              <span className="text-slate-400">IMU Samples:</span>
              <span>{dataset.accel_stats.sample_count} (Accel) / {dataset.gyro_stats.sample_count} (Gyro)</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-700/50">
              <span className="text-slate-400">Accel Jitter:</span>
              <span>{dataset.accel_stats.jitter_std_ms.toFixed(3)} ms</span>
            </div>
            <div className="flex justify-between py-1 border-b border-slate-700/50">
              <span className="text-slate-400">Clock Offset:</span>
              <span>{(dataset.estimated_clock_offset_ns / 1e6).toFixed(2)} ms</span>
            </div>
            <div className="flex justify-between py-1">
              <span className="text-slate-400">Clock Domain:</span>
              <span className="text-emerald-400">{dataset.clock_domain_status}</span>
            </div>
          </div>
        </div>
      </div>

      {/* Frame Preview Strip */}
      {dataset.first_frame_path && (
        <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 shadow-lg">
          <div className="flex items-center justify-between mb-3">
            <h4 className="text-xs font-bold uppercase tracking-wider text-white flex items-center gap-2">
              <Camera className="w-4 h-4 text-sky-400" />
              Dataset Frame Preview (First Frame Verification)
            </h4>
            <span className="text-xs text-slate-400 font-mono">
              Total: {dataset.preview_frame_count} frames recorded
            </span>
          </div>
          <div className="flex items-center justify-center bg-slate-900 rounded-lg p-2 border border-slate-700 overflow-hidden max-h-80">
            <img
              src={apiClient.getPreviewUrl(dataset.dataset_id)}
              alt="Dataset first frame"
              className="max-h-72 object-contain rounded"
            />
          </div>
        </div>
      )}
    </div>
  );
};
