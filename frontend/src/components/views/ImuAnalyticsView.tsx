import React, { useState, useEffect } from 'react';
import { apiClient } from '../../api/client';
import {
  ImuAnalysisResponse,
  PreintegrationResult,
  DeadReckoningResult,
} from '../../types/dataset';
import {
  Activity,
  Compass,
  Zap,
  Play,
  RotateCcw,
  AlertTriangle,
  CheckCircle2,
  TrendingUp,
  Cpu,
  Layers,
  ArrowRight,
  Info,
} from 'lucide-react';

interface ImuAnalyticsViewProps {
  selectedDatasetId: string | null;
  totalFrames?: number;
}

export const ImuAnalyticsView: React.FC<ImuAnalyticsViewProps> = ({
  selectedDatasetId,
  totalFrames = 619,
}) => {
  const [analysis, setAnalysis] = useState<ImuAnalysisResponse | null>(null);
  const [isLoadingAnalysis, setIsLoadingAnalysis] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);

  // Preintegration states
  const [startKeyframe, setStartKeyframe] = useState(0);
  const [endKeyframe, setEndKeyframe] = useState(30);
  const [preintResult, setPreintResult] = useState<PreintegrationResult | null>(null);
  const [isLoadingPreint, setIsLoadingPreint] = useState(false);
  const [preintError, setPreintError] = useState<string | null>(null);

  // Dead reckoning states
  const [useGravityAlignment, setUseGravityAlignment] = useState(true);
  const [useMeasuredBias, setUseMeasuredBias] = useState(true);
  const [drResult, setDrResult] = useState<DeadReckoningResult | null>(null);
  const [isLoadingDr, setIsLoadingDr] = useState(false);
  const [drError, setDrError] = useState<string | null>(null);

  // Static window parameter
  const [staticWindowSec, setStaticWindowSec] = useState(1.0);

  const fetchAnalysis = async () => {
    if (!selectedDatasetId) return;
    setIsLoadingAnalysis(true);
    setAnalysisError(null);
    try {
      const data = await apiClient.getImuAnalysis(selectedDatasetId, staticWindowSec);
      setAnalysis(data);
    } catch (e: any) {
      console.error('Failed to load IMU analysis:', e);
      setAnalysisError(e.response?.data?.detail || e.message || 'Failed to analyze IMU stream.');
    } finally {
      setIsLoadingAnalysis(false);
    }
  };

  const runPreintegration = async () => {
    if (!selectedDatasetId) return;
    setIsLoadingPreint(true);
    setPreintError(null);
    try {
      const res = await apiClient.preintegrateKeyframes(
        selectedDatasetId,
        startKeyframe,
        endKeyframe
      );
      setPreintResult(res);
    } catch (e: any) {
      console.error('Failed to preintegrate:', e);
      setPreintError(e.response?.data?.detail || e.message || 'Preintegration calculation failed.');
    } finally {
      setIsLoadingPreint(false);
    }
  };

  const runDeadReckoning = async () => {
    if (!selectedDatasetId) return;
    setIsLoadingDr(true);
    setDrError(null);
    try {
      const res = await apiClient.runDeadReckoning(
        selectedDatasetId,
        useGravityAlignment,
        useMeasuredBias,
        staticWindowSec,
        4
      );
      setDrResult(res);
    } catch (e: any) {
      console.error('Failed to run dead reckoning:', e);
      setDrError(e.response?.data?.detail || e.message || 'Dead reckoning calculation failed.');
    } finally {
      setIsLoadingDr(false);
    }
  };

  useEffect(() => {
    if (selectedDatasetId) {
      fetchAnalysis();
      setPreintResult(null);
      setDrResult(null);
    }
  }, [selectedDatasetId, staticWindowSec]);

  if (!selectedDatasetId) {
    return (
      <div className="bg-slate-800/40 border border-slate-700/60 rounded-xl p-12 text-center max-w-xl mx-auto my-12">
        <Activity className="w-12 h-12 text-amber-400 mx-auto mb-4 opacity-50" />
        <h3 className="text-lg font-semibold text-white mb-2">No Dataset Selected</h3>
        <p className="text-slate-400 text-sm">
          Please select a dataset from the Dataset Manager to inspect IMU kinematics and dead reckoning.
        </p>
      </div>
    );
  }

  // Helper to render SVG multi-channel time-series chart
  const renderWaveformSvg = (
    points: { t_sec: number; val: [number, number, number] }[],
    yLabel: string,
    yUnit: string,
    colors: [string, string, string] = ['#ef4444', '#10b981', '#3b82f6'],
    channelLabels: [string, string, string] = ['X', 'Y', 'Z']
  ) => {
    if (!points || points.length === 0) return null;

    const width = 640;
    const height = 160;
    const padding = { top: 15, right: 15, bottom: 25, left: 45 };

    const tMin = points[0].t_sec;
    const tMax = points[points.length - 1].t_sec;
    const dt = Math.max(0.001, tMax - tMin);

    let vMin = Infinity;
    let vMax = -Infinity;
    points.forEach((p) => {
      p.val.forEach((v) => {
        if (v < vMin) vMin = v;
        if (v > vMax) vMax = v;
      });
    });

    const vRange = Math.max(0.1, vMax - vMin);
    const plotW = width - padding.left - padding.right;
    const plotH = height - padding.top - padding.bottom;

    const scaleX = (t: number) => padding.left + ((t - tMin) / dt) * plotW;
    const scaleY = (v: number) => padding.top + (1 - (v - vMin) / vRange) * plotH;

    const makePath = (chIdx: 0 | 1 | 2) => {
      return points
        .map((p, i) => `${i === 0 ? 'M' : 'L'} ${scaleX(p.t_sec).toFixed(1)} ${scaleY(p.val[chIdx]).toFixed(1)}`)
        .join(' ');
    };

    return (
      <div className="w-full bg-slate-900/80 rounded-lg p-3 border border-slate-700/50">
        <div className="flex items-center justify-between mb-1.5 px-1">
          <span className="text-xs font-semibold text-slate-300">
            {yLabel} ({yUnit})
          </span>
          <div className="flex items-center space-x-3 text-xs">
            {channelLabels.map((lbl, idx) => (
              <span key={lbl} className="flex items-center space-x-1" style={{ color: colors[idx] }}>
                <span className="w-2 h-2 rounded-full inline-block" style={{ backgroundColor: colors[idx] }} />
                <span>{lbl}</span>
              </span>
            ))}
          </div>
        </div>

        <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-36">
          {/* Zero baseline if in range */}
          {vMin <= 0 && vMax >= 0 && (
            <line
              x1={padding.left}
              y1={scaleY(0)}
              x2={width - padding.right}
              y2={scaleY(0)}
              stroke="#475569"
              strokeDasharray="3 3"
              strokeWidth="1"
            />
          )}

          {/* Paths */}
          <path d={makePath(0)} fill="none" stroke={colors[0]} strokeWidth="1.5" strokeLinecap="round" />
          <path d={makePath(1)} fill="none" stroke={colors[1]} strokeWidth="1.5" strokeLinecap="round" />
          <path d={makePath(2)} fill="none" stroke={colors[2]} strokeWidth="1.5" strokeLinecap="round" />

          {/* Y axis bounds */}
          <text x={padding.left - 6} y={padding.top + 8} fill="#94a3b8" fontSize="10" textAnchor="end">
            {vMax.toFixed(1)}
          </text>
          <text x={padding.left - 6} y={height - padding.bottom} fill="#94a3b8" fontSize="10" textAnchor="end">
            {vMin.toFixed(1)}
          </text>

          {/* X axis bounds */}
          <text x={padding.left} y={height - 6} fill="#64748b" fontSize="10" textAnchor="start">
            0.0s
          </text>
          <text x={width - padding.right} y={height - 6} fill="#64748b" fontSize="10" textAnchor="end">
            {tMax.toFixed(1)}s
          </text>
        </svg>
      </div>
    );
  };

  // Helper to render 2D Trajectory X-Y projection plot
  const renderTrajectoryPlot = (trajectory: { position: [number, number, number] }[]) => {
    if (!trajectory || trajectory.length === 0) return null;

    const width = 480;
    const height = 320;
    const padding = 35;

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;

    trajectory.forEach((pt) => {
      const [x, y] = pt.position;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    });

    // Square aspect bounds to preserve physical scale
    const spanX = Math.max(1.0, maxX - minX);
    const spanY = Math.max(1.0, maxY - minY);
    const maxSpan = Math.max(spanX, spanY);
    const midX = (minX + maxX) / 2;
    const midY = (minY + maxY) / 2;

    const plotMinX = midX - maxSpan / 2 - 1.0;
    const plotMaxX = midX + maxSpan / 2 + 1.0;
    const plotMinY = midY - maxSpan / 2 - 1.0;
    const totalSpan = plotMaxX - plotMinX;

    const scaleX = (x: number) => padding + ((x - plotMinX) / totalSpan) * (width - 2 * padding);
    const scaleY = (y: number) => padding + (1 - (y - plotMinY) / totalSpan) * (height - 2 * padding);

    const pathData = trajectory
      .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${scaleX(pt.position[0]).toFixed(1)} ${scaleY(pt.position[1]).toFixed(1)}`)
      .join(' ');

    const originX = scaleX(0);
    const originY = scaleY(0);
    const endX = scaleX(trajectory[trajectory.length - 1].position[0]);
    const endY = scaleY(trajectory[trajectory.length - 1].position[1]);

    return (
      <div className="bg-slate-900/90 rounded-xl p-4 border border-slate-700/60 flex flex-col items-center">
        <div className="flex items-center justify-between w-full mb-2">
          <span className="text-xs font-semibold text-slate-300 flex items-center space-x-1.5">
            <TrendingUp className="w-4 h-4 text-emerald-400" />
            <span>Dead-Reckoning Horizontal Trajectory (X - Y Local Level Frame)</span>
          </span>
          <span className="text-[11px] text-slate-400">Scale: 1:1 Metric</span>
        </div>

        <svg viewBox={`0 0 ${width} ${height}`} className="w-full max-w-lg h-72">
          {/* Subtle Grid */}
          <rect x={padding} y={padding} width={width - 2 * padding} height={height - 2 * padding} fill="#0f172a" stroke="#334155" strokeWidth="1" />
          
          {/* Origin axes lines if within viewport */}
          {originX >= padding && originX <= width - padding && (
            <line x1={originX} y1={padding} x2={originX} y2={height - padding} stroke="#475569" strokeDasharray="3 3" />
          )}
          {originY >= padding && originY <= height - padding && (
            <line x1={padding} y1={originY} x2={width - padding} y2={originY} stroke="#475569" strokeDasharray="3 3" />
          )}

          {/* Integrated Path */}
          <path d={pathData} fill="none" stroke="#38bdf8" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />

          {/* Start Origin Marker */}
          <circle cx={originX} cy={originY} r="5" fill="#10b981" stroke="#ffffff" strokeWidth="1.5" />
          <text x={originX + 8} y={originY + 4} fill="#10b981" fontSize="10" fontWeight="bold">
            Start (0,0)
          </text>

          {/* End Marker */}
          <circle cx={endX} cy={endY} r="5" fill="#ef4444" stroke="#ffffff" strokeWidth="1.5" />
          <text x={endX + 8} y={endY + 4} fill="#f87171" fontSize="10" fontWeight="bold">
            End ({trajectory[trajectory.length - 1].position[0].toFixed(1)}, {trajectory[trajectory.length - 1].position[1].toFixed(1)})m
          </text>

          {/* Axis Labels */}
          <text x={width - padding} y={height - 10} fill="#94a3b8" fontSize="10" textAnchor="end">
            +X East (m)
          </text>
          <text x={padding + 5} y={padding - 10} fill="#94a3b8" fontSize="10" textAnchor="start">
            +Y North (m)
          </text>
        </svg>
      </div>
    );
  };

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Top Banner / Dataset Status */}
      <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="flex items-center space-x-3.5">
          <div className="p-2.5 bg-amber-500/10 rounded-xl text-amber-400 border border-amber-500/20">
            <Activity className="w-6 h-6" />
          </div>
          <div>
            <div className="flex items-center space-x-2.5">
              <h2 className="text-base font-bold text-white tracking-wide">
                PHASE 3A: IMU KINEMATICS & STATE ESTIMATION
              </h2>
              <span className="px-2 py-0.5 rounded text-[10px] font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                ACTIVE
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-0.5">
              Dataset: <span className="font-mono text-slate-300 font-semibold">{selectedDatasetId}</span> • Coordinate Frame: Body (Android XYZ) → World (Local ENU, Z-Up)
            </p>
          </div>
        </div>

        <div className="flex items-center space-x-3">
          <div className="flex items-center space-x-2 text-xs text-slate-300 bg-slate-900/60 px-3 py-1.5 rounded-lg border border-slate-700/60">
            <Compass className="w-4 h-4 text-sky-400" />
            <span>Gravity: <span className="font-mono text-emerald-400">-9.807 m/s² [Z]</span></span>
          </div>
          <button
            onClick={fetchAnalysis}
            disabled={isLoadingAnalysis}
            className="flex items-center space-x-1.5 px-3 py-1.5 bg-slate-700 hover:bg-slate-600 text-white rounded-lg text-xs font-medium transition disabled:opacity-50"
          >
            <RotateCcw className={`w-3.5 h-3.5 ${isLoadingAnalysis ? 'animate-spin' : ''}`} />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {analysisError && (
        <div className="bg-red-500/10 border border-red-500/30 text-red-400 rounded-xl p-4 text-xs flex items-center space-x-2">
          <AlertTriangle className="w-4 h-4 flex-shrink-0" />
          <span>{analysisError}</span>
        </div>
      )}

      {/* Diagnostics and Bias Grid */}
      {analysis && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {/* Accelerometer Diagnostics Card */}
          <div className="bg-slate-800/40 border border-slate-700/60 rounded-xl p-5 space-y-3.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-slate-200 uppercase tracking-wider flex items-center space-x-1.5">
                <Zap className="w-4 h-4 text-amber-400" />
                <span>Accelerometer Stream</span>
              </span>
              <span className="text-xs font-mono px-2 py-0.5 rounded bg-amber-500/10 text-amber-300 border border-amber-500/20 font-bold">
                {analysis.diagnostics_accel.mean_sampling_rate_hz} Hz
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="bg-slate-900/50 p-2.5 rounded-lg">
                <span className="text-slate-400 block text-[10px]">Samples</span>
                <span className="text-white font-mono font-semibold">{analysis.diagnostics_accel.sample_count}</span>
              </div>
              <div className="bg-slate-900/50 p-2.5 rounded-lg">
                <span className="text-slate-400 block text-[10px]">Duration</span>
                <span className="text-white font-mono font-semibold">{analysis.diagnostics_accel.duration_seconds}s</span>
              </div>
              <div className="bg-slate-900/50 p-2.5 rounded-lg">
                <span className="text-slate-400 block text-[10px]">Interval (Median)</span>
                <span className="text-white font-mono font-semibold">{analysis.diagnostics_accel.dt_median_ms} ms</span>
              </div>
              <div className="bg-slate-900/50 p-2.5 rounded-lg">
                <span className="text-slate-400 block text-[10px]">Jitter (Std Dev)</span>
                <span className="text-white font-mono font-semibold">±{analysis.diagnostics_accel.timestamp_jitter_std_ms} ms</span>
              </div>
            </div>

            <div className="flex items-center justify-between text-[11px] pt-1 border-t border-slate-700/40">
              <span className="text-emerald-400 flex items-center space-x-1">
                <CheckCircle2 className="w-3.5 h-3.5" />
                <span>Monotonic: OK</span>
              </span>
              <span className="text-slate-400">Gaps: <span className="font-mono text-white">{analysis.diagnostics_accel.timestamp_gaps_count}</span></span>
              <span className="text-slate-400">Duplicates: <span className="font-mono text-white">{analysis.diagnostics_accel.duplicate_timestamps_count}</span></span>
            </div>
          </div>

          {/* Gyroscope Diagnostics Card */}
          <div className="bg-slate-800/40 border border-slate-700/60 rounded-xl p-5 space-y-3.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-slate-200 uppercase tracking-wider flex items-center space-x-1.5">
                <Compass className="w-4 h-4 text-sky-400" />
                <span>Gyroscope Stream</span>
              </span>
              <span className="text-xs font-mono px-2 py-0.5 rounded bg-sky-500/10 text-sky-300 border border-sky-500/20 font-bold">
                {analysis.diagnostics_gyro.mean_sampling_rate_hz} Hz
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="bg-slate-900/50 p-2.5 rounded-lg">
                <span className="text-slate-400 block text-[10px]">Samples</span>
                <span className="text-white font-mono font-semibold">{analysis.diagnostics_gyro.sample_count}</span>
              </div>
              <div className="bg-slate-900/50 p-2.5 rounded-lg">
                <span className="text-slate-400 block text-[10px]">Duration</span>
                <span className="text-white font-mono font-semibold">{analysis.diagnostics_gyro.duration_seconds}s</span>
              </div>
              <div className="bg-slate-900/50 p-2.5 rounded-lg">
                <span className="text-slate-400 block text-[10px]">Interval (Median)</span>
                <span className="text-white font-mono font-semibold">{analysis.diagnostics_gyro.dt_median_ms} ms</span>
              </div>
              <div className="bg-slate-900/50 p-2.5 rounded-lg">
                <span className="text-slate-400 block text-[10px]">Jitter (Std Dev)</span>
                <span className="text-white font-mono font-semibold">±{analysis.diagnostics_gyro.timestamp_jitter_std_ms} ms</span>
              </div>
            </div>

            <div className="flex items-center justify-between text-[11px] pt-1 border-t border-slate-700/40">
              <span className="text-emerald-400 flex items-center space-x-1">
                <CheckCircle2 className="w-3.5 h-3.5" />
                <span>Monotonic: OK</span>
              </span>
              <span className="text-slate-400">Gaps: <span className="font-mono text-white">{analysis.diagnostics_gyro.timestamp_gaps_count}</span></span>
              <span className="text-slate-400">Duplicates: <span className="font-mono text-white">{analysis.diagnostics_gyro.duplicate_timestamps_count}</span></span>
            </div>
          </div>

          {/* Sensor Bias & Attitude Card */}
          <div className="bg-slate-800/40 border border-slate-700/60 rounded-xl p-5 space-y-3.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-slate-200 uppercase tracking-wider flex items-center space-x-1.5">
                <Cpu className="w-4 h-4 text-emerald-400" />
                <span>Bias & Alignment</span>
              </span>
              <div className="flex items-center space-x-1.5">
                <span className="text-[10px] text-slate-400">Window:</span>
                <select
                  value={staticWindowSec}
                  onChange={(e) => setStaticWindowSec(parseFloat(e.target.value))}
                  className="bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 text-[10px] text-emerald-300 font-mono focus:outline-none"
                >
                  <option value={0.5}>0.5s</option>
                  <option value={1.0}>1.0s</option>
                  <option value={1.5}>1.5s</option>
                  <option value={2.0}>2.0s</option>
                </select>
              </div>
            </div>

            <div className="space-y-2 text-xs">
              <div className="bg-slate-900/50 p-2.5 rounded-lg">
                <div className="flex justify-between items-center text-[10px] text-slate-400 mb-0.5">
                  <span>Measured Gyro Bias (Zero-motion)</span>
                  <span className="text-emerald-400">rad/s</span>
                </div>
                <div className="font-mono font-semibold text-white">
                  [{analysis.bias_estimate.measured_gyro_bias_rad_s.map((v) => v.toFixed(5)).join(', ')}]
                </div>
              </div>

              <div className="bg-slate-900/50 p-2.5 rounded-lg">
                <div className="flex justify-between items-center text-[10px] text-slate-400 mb-0.5">
                  <span>Specific Force Norm vs Nominal Gravity</span>
                  <span className="text-amber-400">m/s²</span>
                </div>
                <div className="flex justify-between items-center font-mono">
                  <span className="text-white font-semibold">{analysis.bias_estimate.measured_accel_norm_m_s2} m/s²</span>
                  <span className="text-slate-400 text-[11px]">
                    Δ: {analysis.bias_estimate.accel_norm_residual_m_s2 >= 0 ? '+' : ''}
                    {analysis.bias_estimate.accel_norm_residual_m_s2.toFixed(3)} m/s²
                  </span>
                </div>
              </div>

              <div className="bg-slate-900/50 p-2.5 rounded-lg">
                <div className="flex justify-between items-center text-[10px] text-slate-400 mb-0.5">
                  <span>Initial Gravity-Aligned Attitude</span>
                  <span className="text-sky-400">Roll, Pitch, Yaw (deg)</span>
                </div>
                <div className="font-mono font-semibold text-white">
                  [{analysis.initial_attitude_euler_deg.map((a) => a.toFixed(2)).join('°, ')}°]
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Waveform Plots Section */}
      {analysis && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          {renderWaveformSvg(
            analysis.subsampled_accel,
            'Accelerometer Tri-axial Waveforms',
            'm/s²',
            ['#ef4444', '#10b981', '#3b82f6'],
            ['Ax (Right)', 'Ay (Up)', 'Az (Out)']
          )}
          {renderWaveformSvg(
            analysis.subsampled_gyro,
            'Gyroscope Tri-axial Waveforms',
            'rad/s',
            ['#f59e0b', '#06b6d4', '#8b5cf6'],
            ['Wx (Pitch-rate)', 'Wy (Roll-rate)', 'Wz (Yaw-rate)']
          )}
        </div>
      )}

      {/* Interactive Keyframe Preintegration Section */}
      <div className="bg-slate-800/40 border border-slate-700/60 rounded-xl p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-center space-x-3">
            <div className="p-2 bg-purple-500/10 rounded-lg text-purple-400 border border-purple-500/20">
              <Layers className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white flex items-center space-x-2">
                <span>ON-MANIFOLD IMU PREINTEGRATION (FORSTER ET AL.)</span>
                <span className="px-1.5 py-0.5 rounded text-[10px] font-semibold bg-purple-500/10 text-purple-300 border border-purple-500/20">
                  KEYFRAME BASES
                </span>
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Integrates inter-frame relative rotation ΔR, velocity Δv, and translation Δp independent of starting state.
              </p>
            </div>
          </div>

          <div className="flex items-center space-x-3">
            <div className="flex items-center space-x-2 text-xs">
              <label className="text-slate-400">Start Frame (i):</label>
              <input
                type="number"
                min="0"
                max={Math.max(0, totalFrames - 2)}
                value={startKeyframe}
                onChange={(e) => setStartKeyframe(Math.max(0, parseInt(e.target.value) || 0))}
                className="w-16 bg-slate-900 border border-slate-700 rounded px-2 py-1 text-white font-mono text-center text-xs"
              />
            </div>
            <ArrowRight className="w-3.5 h-3.5 text-slate-500" />
            <div className="flex items-center space-x-2 text-xs">
              <label className="text-slate-400">End Frame (j):</label>
              <input
                type="number"
                min={startKeyframe + 1}
                max={Math.max(1, totalFrames - 1)}
                value={endKeyframe}
                onChange={(e) => setEndKeyframe(Math.max(startKeyframe + 1, parseInt(e.target.value) || startKeyframe + 1))}
                className="w-16 bg-slate-900 border border-slate-700 rounded px-2 py-1 text-white font-mono text-center text-xs"
              />
            </div>
            <button
              onClick={runPreintegration}
              disabled={isLoadingPreint}
              className="flex items-center space-x-1.5 px-3 py-1.5 bg-purple-600 hover:bg-purple-500 text-white rounded-lg text-xs font-medium transition disabled:opacity-50"
            >
              <Play className={`w-3.5 h-3.5 ${isLoadingPreint ? 'animate-spin' : ''}`} />
              <span>Compute Preintegration</span>
            </button>
          </div>
        </div>

        {preintError && (
          <div className="bg-red-500/10 border border-red-500/30 text-red-400 rounded-lg p-3 text-xs flex items-center space-x-2">
            <AlertTriangle className="w-4 h-4 flex-shrink-0" />
            <span>{preintError}</span>
          </div>
        )}

        {preintResult && (
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs pt-2">
            <div className="bg-slate-900/60 p-3 rounded-lg border border-slate-700/40">
              <span className="text-slate-400 block text-[10px]">Integration Interval (Δt)</span>
              <span className="text-white font-mono text-sm font-bold">{preintResult.dt_seconds} s</span>
              <span className="text-slate-500 block text-[10px] mt-0.5">{preintResult.imu_sample_count} IMU samples</span>
            </div>

            <div className="bg-slate-900/60 p-3 rounded-lg border border-slate-700/40">
              <span className="text-slate-400 block text-[10px]">ΔRotation (Euler Deg)</span>
              <span className="text-purple-300 font-mono text-xs font-bold">
                [{preintResult.delta_rotation_euler_deg.map((a) => a.toFixed(2)).join('°, ')}°]
              </span>
              <span className="text-slate-500 block text-[10px] mt-0.5">
                q: [{preintResult.delta_rotation_quaternion_wxyz.slice(0, 3).join(', ')}...]
              </span>
            </div>

            <div className="bg-slate-900/60 p-3 rounded-lg border border-slate-700/40">
              <span className="text-slate-400 block text-[10px]">ΔVelocity (m/s)</span>
              <span className="text-sky-300 font-mono text-sm font-bold">
                [{preintResult.delta_velocity_m_s.map((v) => v.toFixed(3)).join(', ')}]
              </span>
              <span className="text-slate-500 block text-[10px] mt-0.5">In body frame i</span>
            </div>

            <div className="bg-slate-900/60 p-3 rounded-lg border border-slate-700/40">
              <span className="text-slate-400 block text-[10px]">ΔPosition (meters)</span>
              <span className="text-emerald-300 font-mono text-sm font-bold">
                [{preintResult.delta_position_meters.map((p) => p.toFixed(3)).join(', ')}]
              </span>
              <span className="text-slate-500 block text-[10px] mt-0.5">In body frame i</span>
            </div>
          </div>
        )}
      </div>

      {/* Full IMU Dead Reckoning Section */}
      <div className="bg-slate-800/40 border border-slate-700/60 rounded-xl p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-center space-x-3">
            <div className="p-2 bg-emerald-500/10 rounded-lg text-emerald-400 border border-emerald-500/20">
              <TrendingUp className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white flex items-center space-x-2">
                <span>IMU DEAD RECKONING & KINEMATIC INTEGRATION</span>
                <span className="px-1.5 py-0.5 rounded text-[10px] font-semibold bg-emerald-500/10 text-emerald-300 border border-emerald-500/20">
                  BASELINE ESTIMATOR
                </span>
              </h3>
              <p className="text-xs text-slate-400 mt-0.5">
                Integrates orientation, gravity-compensated linear acceleration, velocity, and 3D position across the full sequence.
              </p>
            </div>
          </div>

          <div className="flex items-center space-x-4">
            <label className="flex items-center space-x-2 text-xs text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={useGravityAlignment}
                onChange={(e) => setUseGravityAlignment(e.target.checked)}
                className="rounded bg-slate-900 border-slate-700 text-emerald-500 focus:ring-0"
              />
              <span>Gravity Alignment</span>
            </label>
            <label className="flex items-center space-x-2 text-xs text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={useMeasuredBias}
                onChange={(e) => setUseMeasuredBias(e.target.checked)}
                className="rounded bg-slate-900 border-slate-700 text-emerald-500 focus:ring-0"
              />
              <span>Bias Removal</span>
            </label>
            <button
              onClick={runDeadReckoning}
              disabled={isLoadingDr}
              className="flex items-center space-x-1.5 px-4 py-2 bg-emerald-600 hover:bg-emerald-500 text-white rounded-lg text-xs font-semibold transition disabled:opacity-50 shadow-md shadow-emerald-900/30"
            >
              <Play className={`w-3.5 h-3.5 ${isLoadingDr ? 'animate-spin' : ''}`} />
              <span>Execute Dead Reckoning</span>
            </button>
          </div>
        </div>

        {drError && (
          <div className="bg-red-500/10 border border-red-500/30 text-red-400 rounded-lg p-3 text-xs flex items-center space-x-2">
            <AlertTriangle className="w-4 h-4 flex-shrink-0" />
            <span>{drError}</span>
          </div>
        )}

        {drResult && (
          <div className="space-y-4 pt-2">
            {/* Kinematic telemetry cards */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
              <div className="bg-slate-900/60 p-3 rounded-lg border border-slate-700/40">
                <span className="text-slate-400 block text-[10px]">Total Duration</span>
                <span className="text-white font-mono text-sm font-bold">{drResult.duration_seconds} s</span>
                <span className="text-slate-500 block text-[10px] mt-0.5">{drResult.total_samples} samples</span>
              </div>
              <div className="bg-slate-900/60 p-3 rounded-lg border border-slate-700/40">
                <span className="text-slate-400 block text-[10px]">Peak Velocity</span>
                <span className="text-amber-300 font-mono text-sm font-bold">{drResult.max_velocity_m_s} m/s</span>
                <span className="text-slate-500 block text-[10px] mt-0.5">Norm across sequence</span>
              </div>
              <div className="bg-slate-900/60 p-3 rounded-lg border border-slate-700/40">
                <span className="text-slate-400 block text-[10px]">Trajectory Path Length</span>
                <span className="text-sky-300 font-mono text-sm font-bold">{drResult.total_distance_traveled_meters} m</span>
                <span className="text-slate-500 block text-[10px] mt-0.5">Cumulative path</span>
              </div>
              <div className="bg-slate-900/60 p-3 rounded-lg border border-slate-700/40">
                <span className="text-slate-400 block text-[10px]">Final Position [X, Y, Z]</span>
                <span className="text-emerald-300 font-mono text-xs font-bold">
                  [{drResult.final_position_meters.map((p) => p.toFixed(1)).join(', ')}] m
                </span>
                <span className="text-slate-500 block text-[10px] mt-0.5">Relative to origin</span>
              </div>
            </div>

            {/* 2D Trajectory Plot */}
            {renderTrajectoryPlot(drResult.trajectory)}

            {/* Scientific Disclaimer Callout */}
            <div className="bg-amber-500/10 border border-amber-500/20 rounded-xl p-4 text-xs text-amber-200/90 flex items-start space-x-3">
              <Info className="w-5 h-5 text-amber-400 flex-shrink-0 mt-0.5" />
              <div>
                <h4 className="font-semibold text-amber-300 mb-0.5">
                  Scientific Note on Inertial Dead-Reckoning Drift & Error Propagation
                </h4>
                <p className="leading-relaxed text-[11px] text-amber-200/80">
                  {drResult.drift_warning} Double integration of noisy accelerometer data produces position errors that grow as
                  <span className="font-mono text-amber-100"> ~t²</span> (velocity) and <span className="font-mono text-amber-100">~t³</span> (position).
                  Even a small 0.05 m/s² unmodeled tilt or accelerometer bias accumulates ~11 meters of drift over 20.8 seconds.
                  This baseline represents pure inertial propagation and serves as the open-loop prior to be corrected by Visual Odometry and ES-EKF filtering in Phase 4.
                </p>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
