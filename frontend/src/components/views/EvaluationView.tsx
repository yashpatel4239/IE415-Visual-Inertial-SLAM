import React, { useState, useEffect, useRef } from 'react';
import {
  BarChart2,
  Play,
  RotateCcw,
  CheckCircle2,
  AlertTriangle,
  Info,
  Clock,
  Compass,
  Layers,
  FileText,
  Upload,
  Check,
  X,
  Download,
} from 'lucide-react';
import { apiClient, extractApiErrorMessage, JobStatusResponse } from '../../api/client';
import { DatasetEvaluationResult } from '../../types/dataset';

interface EvaluationViewProps {
  selectedDatasetId: string | null;
}

export const EvaluationView: React.FC<EvaluationViewProps> = ({ selectedDatasetId }) => {
  const [loading, setLoading] = useState<boolean>(false);
  const [progress, setProgress] = useState<JobStatusResponse<DatasetEvaluationResult> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DatasetEvaluationResult | null>(null);
  const [closedLoop, setClosedLoop] = useState<boolean>(true);
  const [gtType, setGtType] = useState<string>('');
  const [gtContent, setGtContent] = useState<string>('');
  const [gtFileName, setGtFileName] = useState<string>('');
  const [pathZoomMode, setPathZoomMode] = useState<'room' | 'full'>('room');
  const [floorPlane, setFloorPlane] = useState<'xz' | 'xy'>('xz');
  const [enabledMethods, setEnabledMethods] = useState<Record<string, boolean>>({
    IMU_DEAD_RECKONING: true,
    ES_EKF_NO_MARKERS: true,
    ES_EKF_WITH_MARKERS: true,
    ES_EKF_WITH_MARKERS_HOLDOUT: true,
    REFERENCE_PNP: true,
  });

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const errorCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const loadCachedBenchmark = async () => {
    if (!selectedDatasetId) return;
    setError(null);
    setResult(null);
    try {
      const data = await apiClient.getBenchmark(selectedDatasetId);
      setResult(data);
      const cachedClosed = data.closed_loop_evaluated ?? data.methods_evaluated?.[0]?.closed_loop_evaluated;
      if (typeof cachedClosed === 'boolean') {
        setClosedLoop(cachedClosed);
      }
    } catch (err: any) {
      if (err?.response?.status === 404) {
        setResult(null);
      } else {
        setError(extractApiErrorMessage(err, 'Failed to load cached benchmark result.'));
      }
    }
  };

  const handleRunBenchmark = async () => {
    if (!selectedDatasetId) return;
    setLoading(true);
    setProgress(null);
    setError(null);
    try {
      const hasGt = gtContent.trim().length > 0;
      const data = await apiClient.runBenchmark(
        selectedDatasetId,
        {
          closed_loop: closedLoop,
          ground_truth_type: hasGt && gtType ? gtType : undefined,
          ground_truth_content: hasGt ? gtContent : undefined,
        },
        (job) => setProgress(job)
      );
      setResult(data);
    } catch (err: any) {
      console.error('Benchmark execution failed:', err);
      setError(extractApiErrorMessage(err, 'Failed to execute benchmark evaluation.'));
    } finally {
      setLoading(false);
      setProgress(null);
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setGtFileName(file.name);
    const reader = new FileReader();
    reader.onload = (event) => {
      const text = event.target?.result as string;
      setGtContent(text);
    };
    reader.readAsText(file);
  };

  const handleClearGt = () => {
    setGtContent('');
    setGtFileName('');
  };

  useEffect(() => {
    if (selectedDatasetId) {
      loadCachedBenchmark();
    } else {
      setResult(null);
      setError(null);
    }
  }, [selectedDatasetId]);

  // Canvas drawing for 2D overlaid trajectories
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !result || !result.trajectories_overlay) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);

    const getCoords = (p: number[]): [number, number] =>
      floorPlane === 'xz' ? [p[0] ?? 0, p[2] ?? 0] : [p[0] ?? 0, p[1] ?? 0];

    const seriesList: Array<{ key: string; pts: number[][]; color: string; lineWidth: number; dashed?: boolean }> = [];
    if (enabledMethods.REFERENCE_PNP && result.reference_trajectory && result.reference_trajectory.length > 1) {
      seriesList.push({
        key: 'REFERENCE_PNP',
        pts: result.reference_trajectory,
        color: '#e2e8f0',
        lineWidth: 1.5,
        dashed: true,
      });
    }

    const colors: Record<string, string> = {
      IMU_DEAD_RECKONING: '#38bdf8',
      ES_EKF_NO_MARKERS: '#fbbf24',
      ES_EKF_WITH_MARKERS: '#10b981',
      ES_EKF_WITH_MARKERS_HOLDOUT: '#a78bfa',
    };

    Object.entries(result.trajectories_overlay).forEach(([method, pts]) => {
      if (!enabledMethods[method] || pts.length < 2) return;
      seriesList.push({
        key: method,
        pts,
        color: colors[method] || '#94a3b8',
        lineWidth: method === 'ES_EKF_WITH_MARKERS' ? 2.5 : 1.75,
        dashed: method === 'ES_EKF_WITH_MARKERS_HOLDOUT',
      });
    });

    // Compute bounds either zoomed on SLAM Room (EKF + PnP Ref) or full scale (all enabled)
    let minX = 0, maxX = 0, minY = 0, maxY = 0;
    let hasPoints = false;
    const isSlamSeries = (k: string) =>
      k === 'ES_EKF_WITH_MARKERS' || k === 'ES_EKF_WITH_MARKERS_HOLDOUT' || k === 'REFERENCE_PNP';

    const boundSeries = pathZoomMode === 'room' && seriesList.some((s) => isSlamSeries(s.key))
      ? seriesList.filter((s) => isSlamSeries(s.key))
      : seriesList;

    boundSeries.forEach((s) => {
      s.pts.forEach((p) => {
        const [x, y] = getCoords(p);
        if (!hasPoints) {
          minX = maxX = x;
          minY = maxY = y;
          hasPoints = true;
        } else {
          minX = Math.min(minX, x);
          maxX = Math.max(maxX, x);
          minY = Math.min(minY, y);
          maxY = Math.max(maxY, y);
        }
      });
    });

    if (!hasPoints) {
      minX = -1; maxX = 1; minY = -1; maxY = 1;
    }

    const spanX = Math.max(0.5, maxX - minX);
    const spanY = Math.max(0.5, maxY - minY);
    const maxSpan = Math.max(spanX, spanY) * 1.25;
    const centerX = (minX + maxX) / 2;
    const centerY = (minY + maxY) / 2;

    const scale = Math.min(width - 80, height - 80) / maxSpan;

    const toCanvas = (x: number, y: number) => {
      const cx = width / 2 + (x - centerX) * scale;
      const cy = height / 2 - (y - centerY) * scale;
      return [cx, cy];
    };

    // Draw background grid scaled cleanly to span
    ctx.strokeStyle = '#1e293b';
    ctx.lineWidth = 1;
    const gridStep = maxSpan > 500 ? 200 : maxSpan > 100 ? 50 : maxSpan > 20 ? 5 : 1;
    const gxMin = Math.floor((centerX - maxSpan) / gridStep) * gridStep;
    const gxMax = Math.ceil((centerX + maxSpan) / gridStep) * gridStep;
    const gyMin = Math.floor((centerY - maxSpan) / gridStep) * gridStep;
    const gyMax = Math.ceil((centerY + maxSpan) / gridStep) * gridStep;
    for (let x = gxMin; x <= gxMax; x += gridStep) {
      const [x0, y0] = toCanvas(x, gyMin);
      const [x1, y1] = toCanvas(x, gyMax);
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    }
    for (let y = gyMin; y <= gyMax; y += gridStep) {
      const [x0, y0] = toCanvas(gxMin, y);
      const [x1, y1] = toCanvas(gxMax, y);
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
    }

    // World origin anchor {W}
    const [origX, origY] = toCanvas(0, 0);
    ctx.fillStyle = '#ef4444';
    ctx.beginPath();
    ctx.arc(origX, origY, 5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.font = '11px sans-serif';
    ctx.fillStyle = '#f87171';
    ctx.fillText('Marker 0 Origin {W}', origX + 8, origY - 6);

    // Draw trajectory lines
    seriesList.forEach((s) => {
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.lineWidth;
      if (s.dashed) ctx.setLineDash([5, 4]);
      ctx.beginPath();
      const [sx, sy] = toCanvas(...getCoords(s.pts[0]));
      ctx.moveTo(sx, sy);

      for (let i = 1; i < s.pts.length; i++) {
        const [px, py] = toCanvas(...getCoords(s.pts[i]));
        ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();

      const [ex, ey] = toCanvas(...getCoords(s.pts[s.pts.length - 1]));
      ctx.fillStyle = s.color;
      ctx.beginPath();
      ctx.arc(ex, ey, 3.5, 0, 2 * Math.PI);
      ctx.fill();
    });
  }, [result, enabledMethods, pathZoomMode, floorPlane]);

  // Canvas drawing for Log-Scale Error vs Time Plot
  useEffect(() => {
    const canvas = errorCanvasRef.current;
    if (!canvas || !result) return;
    const errMap = result.marker_ref_error_vs_time || result.error_vs_time;
    if (!errMap || Object.keys(errMap).length === 0) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);

    const times =
      result.marker_ref_error_times_sec && result.marker_ref_error_times_sec.length > 1
        ? result.marker_ref_error_times_sec
        : null;

    const maxDur =
      times && times.length > 0
        ? Math.max(...times)
        : Math.max(...result.methods_evaluated.map((m) => m.duration_seconds), 10);

    const padLeft = 58;
    const padRight = 24;
    const padTop = 24;
    const padBottom = 38;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;

    // Determine log10 Y range [minExp, maxExp]
    let maxErrVal = 1.0;
    Object.entries(errMap).forEach(([method, vals]) => {
      if (enabledMethods[method] === false) return;
      vals.forEach((v) => {
        if (v > maxErrVal) maxErrVal = v;
      });
    });
    const minExp = -3; // 0.001 m (1 mm)
    const maxExp = Math.max(1, Math.ceil(Math.log10(Math.max(maxErrVal, 1.0))));

    const xToPx = (t: number) => padLeft + (t / Math.max(maxDur, 1e-3)) * plotW;
    const yToPx = (err: number) => {
      const clamped = Math.max(Math.pow(10, minExp), Math.min(Math.pow(10, maxExp), err));
      const logV = Math.log10(clamped);
      const frac = (logV - minExp) / (maxExp - minExp);
      return padTop + (1 - frac) * plotH;
    };

    // Decade gridlines & Y labels
    ctx.font = '11px monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let e = minExp; e <= maxExp; e++) {
      const val = Math.pow(10, e);
      const py = yToPx(val);
      ctx.strokeStyle = e === 0 ? '#334155' : '#1e293b';
      ctx.lineWidth = e === 0 ? 1.5 : 1;
      ctx.beginPath();
      ctx.moveTo(padLeft, py);
      ctx.lineTo(width - padRight, py);
      ctx.stroke();

      ctx.fillStyle = '#94a3b8';
      const label = val >= 1 ? `${val >= 1000 ? '1k' : val}m` : `${val}m`;
      ctx.fillText(label, padLeft - 8, py);
    }

    // Time gridlines + 5s / 10s / 20s reference markers
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const timeTicks = [0, 5, 10, 20, 30, 40, 50, Math.round(maxDur)].filter((v, idx, arr) => v <= maxDur + 0.5 && arr.indexOf(v) === idx);
    timeTicks.forEach((t) => {
      const px = xToPx(t);
      const isHorizon = t === 5 || t === 10 || t === 20;
      ctx.strokeStyle = isHorizon ? '#475569' : '#1e293b';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px, padTop);
      ctx.lineTo(px, height - padBottom);
      ctx.stroke();

      ctx.fillStyle = isHorizon ? '#cbd5e1' : '#94a3b8';
      ctx.fillText(`${t}s`, px, height - padBottom + 6);
    });

    // Axes border
    ctx.strokeStyle = '#334155';
    ctx.lineWidth = 1;
    ctx.strokeRect(padLeft, padTop, plotW, plotH);

    // Draw series curves
    const colors: Record<string, string> = {
      IMU_DEAD_RECKONING: '#38bdf8',
      ES_EKF_NO_MARKERS: '#fbbf24',
      ES_EKF_WITH_MARKERS: '#10b981',
      ES_EKF_WITH_MARKERS_HOLDOUT: '#a78bfa',
    };

    Object.entries(errMap).forEach(([method, vals]) => {
      if (enabledMethods[method] === false || vals.length < 2) return;
      ctx.save();
      ctx.strokeStyle = colors[method] || '#94a3b8';
      ctx.lineWidth = method === 'ES_EKF_WITH_MARKERS' ? 2.25 : 1.75;
      if (method === 'ES_EKF_WITH_MARKERS_HOLDOUT') ctx.setLineDash([5, 4]);
      ctx.beginPath();
      vals.forEach((v, idx) => {
        const t = times && idx < times.length ? times[idx] : (idx / (vals.length - 1)) * maxDur;
        const px = xToPx(t);
        const py = yToPx(v);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    });
  }, [result, enabledMethods]);

  const methodColors: Record<string, { bg: string; text: string; border: string }> = {
    IMU_DEAD_RECKONING: { bg: 'bg-sky-500/10', text: 'text-sky-400', border: 'border-sky-500/30' },
    ES_EKF_NO_MARKERS: { bg: 'bg-amber-500/10', text: 'text-amber-400', border: 'border-amber-500/30' },
    ES_EKF_WITH_MARKERS: { bg: 'bg-emerald-500/10', text: 'text-emerald-400', border: 'border-emerald-500/30' },
    ES_EKF_WITH_MARKERS_HOLDOUT: { bg: 'bg-violet-500/10', text: 'text-violet-400', border: 'border-violet-500/30' },
  };

  const handleDownloadJson = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${result.dataset_id}_evaluation_result.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadCsv = () => {
    if (!result) return;
    const headers = [
      'method_name',
      'total_states',
      'duration_seconds',
      'smoothed_path_length_meters',
      'raw_path_length_meters',
      'closed_loop_evaluated',
      'endpoint_drift_meters',
      'endpoint_drift_pct',
      'drift_per_meter',
      'early_drift_5s_meters',
      'early_drift_10s_meters',
      'early_drift_20s_meters',
      'marker_ref_rmse_meters',
      'marker_ref_mean_meters',
      'marker_ref_max_meters',
      'marker_ref_evaluation_mode',
      'mean_position_jump_per_update_m',
      'max_position_jump_per_update_m',
      'loop_closure_events_count',
      'mean_loop_position_residual_meters',
      'mean_loop_orientation_residual_deg',
      'runtime_seconds',
      'realtime_factor',
    ];
    const rows = result.methods_evaluated.map((m) =>
      headers
        .map((h) => {
          const val = (m as any)[h];
          return val === null || val === undefined ? '' : String(val);
        })
        .join(',')
    );
    const csvText = [headers.join(','), ...rows].join('\n');
    const blob = new Blob([csvText], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${result.dataset_id}_evaluation_metrics.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const ekfMarkers = result?.methods_evaluated.find((m) => m.method_name === 'ES_EKF_WITH_MARKERS');
  const imuDr = result?.methods_evaluated.find((m) => m.method_name === 'IMU_DEAD_RECKONING');

  return (
    <div className="p-6 max-w-7xl mx-auto space-y-6">
      {/* Header & Controls Bar */}
      <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-5 shadow-sm space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 mb-1">
              <BarChart2 className="w-5 h-5 text-indigo-400" />
              <h1 className="text-xl font-bold text-slate-100">Quantitative SLAM Trajectory Benchmarking</h1>
              <span className="text-xs bg-indigo-500/20 text-indigo-300 font-mono px-2 py-0.5 rounded border border-indigo-500/30">
                Phase 4B
              </span>
            </div>
            <p className="text-sm text-slate-400">
              Rigorous comparative evaluation across Pure IMU Dead-Reckoning, ES-EKF without markers, and full Visual-Inertial SLAM.
            </p>
          </div>

          <div className="flex items-center gap-3">
            <button
              onClick={handleRunBenchmark}
              disabled={loading || !selectedDatasetId}
              className="flex items-center gap-2 px-4 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-700 text-white rounded-lg text-sm font-medium transition shadow-sm"
            >
              {loading ? (
                <RotateCcw className="w-4 h-4 animate-spin" />
              ) : (
                <Play className="w-4 h-4 fill-current" />
              )}
              {loading ? `Running Benchmark (${progress?.progress_pct ?? 0}%)...` : 'Run Benchmark'}
            </button>
          </div>
        </div>

        {/* Evaluation Controls & Ground Truth Upload */}
        <div className="pt-4 border-t border-slate-700/60 grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
          {/* Closed-loop Toggle */}
          <div className="md:col-span-4 flex flex-col gap-1 bg-slate-900/40 p-2.5 rounded-lg border border-slate-700/40">
            <div className="flex items-center gap-2">
              <input
                type="checkbox"
                id="closed-loop-toggle"
                checked={closedLoop}
                onChange={(e) => setClosedLoop(e.target.checked)}
                className="rounded bg-slate-700 border-slate-600 text-indigo-500 focus:ring-0 w-4 h-4 cursor-pointer"
              />
              <label htmlFor="closed-loop-toggle" className="text-xs text-slate-300 cursor-pointer font-medium">
                Closed-Loop Trajectory (return to origin)
              </label>
            </div>
            {result && typeof result.closed_loop_evaluated === 'boolean' && result.closed_loop_evaluated !== closedLoop && (
              <span className="text-[11px] text-amber-400">
                Setting changed — click Run Benchmark to recompute.
              </span>
            )}
          </div>

          {/* Ground Truth Upload & Selector */}
          <div className="md:col-span-8 flex flex-wrap items-center gap-3 bg-slate-900/40 p-2.5 rounded-lg border border-slate-700/40">
            <div className="flex items-center gap-2">
              <span className="text-xs text-slate-400 font-semibold uppercase">GT Type:</span>
              <select
                value={gtType}
                onChange={(e) => setGtType(e.target.value)}
                className="bg-slate-800 text-slate-200 text-xs rounded border border-slate-700 px-2 py-1 focus:outline-none"
              >
                <option value="">None / Auto-detect from CSV</option>
                <option value="landmarks">Fiducial Landmarks (marker_id, x, y, z)</option>
                <option value="waypoints">Floor Waypoints (wp_id, x, y, z, t_sec)</option>
                <option value="trajectory">Continuous Trajectory (t, x, y, z)</option>
              </select>
            </div>

            <div className="flex items-center gap-2">
              <label className="flex items-center gap-1.5 px-3 py-1 bg-slate-800 hover:bg-slate-700 text-slate-300 rounded border border-slate-600 text-xs font-medium cursor-pointer transition">
                <Upload className="w-3.5 h-3.5 text-indigo-400" />
                <span>{gtFileName ? gtFileName : 'Upload GT CSV'}</span>
                <input
                  type="file"
                  accept=".csv"
                  onChange={handleFileUpload}
                  className="hidden"
                />
              </label>
              {gtFileName && (
                <button
                  onClick={handleClearGt}
                  className="p-1 hover:bg-slate-700 text-slate-400 hover:text-slate-200 rounded"
                  title="Clear ground truth"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
            {gtFileName && (
              <span className="text-xs text-emerald-400 flex items-center gap-1">
                <Check className="w-3 h-3" /> Ready
              </span>
            )}
          </div>
        </div>

        {loading && (
          <div className="mt-4 p-3 bg-indigo-500/10 border border-indigo-500/30 rounded-lg space-y-2">
            <div className="flex items-center justify-between text-xs text-indigo-300">
              <span className="font-medium">{progress?.message || 'Executing trajectory benchmark...'}</span>
              <span className="font-mono font-semibold">{progress?.progress_pct ?? 0}%</span>
            </div>
            <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">
              <div
                className="h-full bg-indigo-500 transition-all duration-300"
                style={{ width: `${progress?.progress_pct ?? 5}%` }}
              />
            </div>
          </div>
        )}

        {error && (
          <div className="mt-4 p-3 bg-red-500/10 border border-red-500/30 rounded-lg flex items-center gap-2 text-sm text-red-400">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {!result && !loading && (
        <div className="bg-slate-800/40 border border-slate-700/60 rounded-xl p-10 text-center text-slate-400 space-y-2">
          <BarChart2 className="w-10 h-10 mx-auto text-slate-500" />
          <div className="text-base font-medium text-slate-300">No result yet, click Run Benchmark</div>
          <p className="text-xs text-slate-500">
            Benchmarks are only executed on demand so opening this tab stays responsive.
          </p>
        </div>
      )}

      {result && (
        <>
          {/* Warnings Banner */}
          {result.warnings && result.warnings.length > 0 && (
            <div className="bg-amber-500/10 border border-amber-500/40 rounded-xl p-4 text-amber-300 space-y-1.5 shadow-sm">
              <div className="flex items-center gap-2 font-semibold text-sm">
                <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                <span>Evaluation Discrepancies & Stop Matching Warnings</span>
              </div>
              <ul className="list-disc list-inside text-xs space-y-1 pl-1 text-amber-200/90 font-sans">
                {result.warnings.map((w, idx) => (
                  <li key={idx}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Key Summary Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-4">
              <div className="flex items-center justify-between text-slate-400 mb-2">
                <span className="text-xs font-semibold uppercase tracking-wider">Frames Processed</span>
                <Clock className="w-4 h-4 text-slate-400" />
              </div>
              <div className="text-2xl font-bold font-mono text-slate-100">
                {result.camera_frames_total}
              </div>
              <div className="text-xs text-slate-400 mt-1">
                {result.frames_with_markers} with ArUco detections ({result.marker_detection_rate_pct}%)
              </div>
            </div>

            <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-4">
              <div className="flex items-center justify-between text-slate-400 mb-2">
                <span className="text-xs font-semibold uppercase tracking-wider">ES-EKF Endpoint Drift</span>
                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
              </div>
              <div className="text-2xl font-bold font-mono text-emerald-400">
                {ekfMarkers?.endpoint_drift_meters != null
                  ? `${ekfMarkers.endpoint_drift_meters.toFixed(3)} m`
                  : 'N/A (Open-loop)'}
              </div>
              <div className="text-xs text-emerald-400/80 mt-1">
                {ekfMarkers?.endpoint_drift_pct != null
                  ? `${ekfMarkers.endpoint_drift_pct.toFixed(1)}% of total path`
                  : 'Open-loop evaluation (closed_loop=false)'}
              </div>
            </div>

            <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-4">
              <div className="flex items-center justify-between text-slate-400 mb-2">
                <span className="text-xs font-semibold uppercase tracking-wider">Dead-Reckoning Drift</span>
                <AlertTriangle className="w-4 h-4 text-red-400" />
              </div>
              <div className="text-2xl font-bold font-mono text-red-400">
                {imuDr?.endpoint_drift_meters != null
                  ? `${imuDr.endpoint_drift_meters.toFixed(1)} m`
                  : 'N/A (Open-loop)'}
              </div>
              <div className="text-xs text-red-400/80 mt-1">
                Quadratic IMU error growth without visual anchors
              </div>
            </div>

            <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-4">
              <div className="flex items-center justify-between text-slate-400 mb-2">
                <span className="text-xs font-semibold uppercase tracking-wider">Ground Truth Status</span>
                <Info className="w-4 h-4 text-sky-400" />
              </div>
              <div className="text-sm font-semibold text-slate-200">
                {ekfMarkers?.ground_truth_available ? 'Ground Truth Active' : 'Unprovided (Physical Data)'}
              </div>
              <div className="text-xs text-slate-400 mt-1 leading-tight">
                {ekfMarkers?.ground_truth_notes || 'Evaluated via anchor geometry & loop consistency'}
              </div>
            </div>
          </div>

          {/* Main Visual Comparison: Table + 2D Canvas */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Left: 2D Canvas Overlaid View (7 cols) */}
            <div className="lg:col-span-7 bg-slate-800/80 border border-slate-700/60 rounded-xl p-5 flex flex-col space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Compass className="w-4 h-4 text-indigo-400" />
                  <h2 className="text-base font-semibold text-slate-100">
                    2D Trajectory Floorplan ({floorPlane === 'xz' ? 'X vs Z' : 'X vs Y'})
                  </h2>
                </div>

                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <button
                    onClick={() => setPathZoomMode(pathZoomMode === 'room' ? 'full' : 'room')}
                    className="px-2.5 py-1 rounded bg-slate-700 hover:bg-slate-600 text-slate-200 border border-slate-600 font-medium"
                  >
                    {pathZoomMode === 'room' ? 'Zoom: SLAM Room (Switch to Full)' : 'Zoom: Full Scale (Switch to Room)'}
                  </button>
                  <button
                    onClick={() => setFloorPlane(floorPlane === 'xz' ? 'xy' : 'xz')}
                    className="px-2.5 py-1 rounded bg-slate-700 hover:bg-slate-600 text-slate-200 border border-slate-600 font-mono"
                  >
                    {floorPlane.toUpperCase()}
                  </button>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-3 text-xs">
                <label className="flex items-center gap-1.5 cursor-pointer text-sky-400">
                  <input
                    type="checkbox"
                    checked={enabledMethods.IMU_DEAD_RECKONING}
                    onChange={(e) => setEnabledMethods({ ...enabledMethods, IMU_DEAD_RECKONING: e.target.checked })}
                    className="rounded bg-slate-700 border-slate-600 text-sky-500 focus:ring-0"
                  />
                  <span>IMU DR</span>
                </label>

                <label className="flex items-center gap-1.5 cursor-pointer text-amber-400">
                  <input
                    type="checkbox"
                    checked={enabledMethods.ES_EKF_NO_MARKERS}
                    onChange={(e) => setEnabledMethods({ ...enabledMethods, ES_EKF_NO_MARKERS: e.target.checked })}
                    className="rounded bg-slate-700 border-slate-600 text-amber-500 focus:ring-0"
                  />
                  <span>EKF No Markers</span>
                </label>

                <label className="flex items-center gap-1.5 cursor-pointer text-emerald-400">
                  <input
                    type="checkbox"
                    checked={enabledMethods.ES_EKF_WITH_MARKERS}
                    onChange={(e) => setEnabledMethods({ ...enabledMethods, ES_EKF_WITH_MARKERS: e.target.checked })}
                    className="rounded bg-slate-700 border-slate-600 text-emerald-500 focus:ring-0"
                  />
                  <span>ES-EKF + ArUco</span>
                </label>

                <label className="flex items-center gap-1.5 cursor-pointer text-violet-400">
                  <input
                    type="checkbox"
                    checked={enabledMethods.ES_EKF_WITH_MARKERS_HOLDOUT}
                    onChange={(e) => setEnabledMethods({ ...enabledMethods, ES_EKF_WITH_MARKERS_HOLDOUT: e.target.checked })}
                    className="rounded bg-slate-700 border-slate-600 text-violet-500 focus:ring-0"
                  />
                  <span>Hold-out (stride=4)</span>
                </label>

                <label className="flex items-center gap-1.5 cursor-pointer text-slate-300">
                  <input
                    type="checkbox"
                    checked={enabledMethods.REFERENCE_PNP}
                    onChange={(e) => setEnabledMethods({ ...enabledMethods, REFERENCE_PNP: e.target.checked })}
                    className="rounded bg-slate-700 border-slate-600 text-slate-300 focus:ring-0"
                  />
                  <span>Map PnP Ref</span>
                </label>
              </div>

              <div className="relative bg-slate-900/90 rounded-lg border border-slate-700/60 overflow-hidden h-[280px] flex items-center justify-center">
                <canvas
                  ref={canvasRef}
                  width={640}
                  height={280}
                  className="w-full h-full object-contain"
                />
              </div>

              {/* Error vs Time Log-Y Plot */}
              <div className="space-y-2 pt-2 border-t border-slate-700/60">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
                    <BarChart2 className="w-4 h-4 text-indigo-400" />
                    Position Error vs Time vs Visual Reference (Log Scale Y)
                  </h3>
                  <span className="text-[11px] font-mono text-slate-400">
                    Horizons: 5s / 10s / 20s marked
                  </span>
                </div>
                <div className="relative bg-slate-900/90 rounded-lg border border-slate-700/60 overflow-hidden h-[230px] flex items-center justify-center">
                  <canvas
                    ref={errorCanvasRef}
                    width={640}
                    height={230}
                    className="w-full h-full object-contain"
                  />
                </div>
              </div>
            </div>

            {/* Right: Comparative Metric Cards (5 cols) */}
            <div className="lg:col-span-5 flex flex-col justify-between space-y-4">
              <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-5">
                <div className="flex items-center justify-between mb-4">
                  <h3 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
                    <FileText className="w-4 h-4 text-indigo-400" />
                    Comparative Trajectory Performance
                  </h3>
                </div>

                <div className="space-y-3">
                  {result.methods_evaluated.map((m) => {
                    const c = methodColors[m.method_name] || { bg: 'bg-slate-700/20', text: 'text-slate-300', border: 'border-slate-600' };
                    return (
                      <div
                        key={m.method_name}
                        className={`p-3.5 rounded-lg border ${c.border} ${c.bg} transition`}
                      >
                        <div className="flex items-center justify-between mb-2">
                          <span className={`text-xs font-bold font-mono tracking-wide ${c.text}`}>
                            {m.method_name.replace(/_/g, ' ')}
                          </span>
                          <span className="text-xs bg-slate-900/60 text-slate-300 font-mono px-2 py-0.5 rounded">
                            {m.runtime_seconds.toFixed(2)}s ({m.realtime_factor.toFixed(1)}x)
                          </span>
                        </div>

                        <div className="grid grid-cols-2 gap-2 text-xs">
                          <div>
                            <span className="text-slate-400">Path (Smoothed / Raw): </span>
                            <span className="font-mono font-semibold text-slate-200">
                              {m.path_length_meters.toFixed(2)} / {m.raw_path_length_meters != null ? m.raw_path_length_meters.toFixed(2) : '—'} m
                            </span>
                          </div>
                          <div>
                            <span className="text-slate-400">Endpoint Drift: </span>
                            <span className="font-mono font-semibold text-slate-200">
                              {m.endpoint_drift_meters != null ? `${m.endpoint_drift_meters.toFixed(3)} m` : 'null (open-loop)'}
                            </span>
                          </div>
                          <div>
                            <span className="text-slate-400">Drift % / Drift/m: </span>
                            <span className="font-mono font-semibold text-slate-200">
                              {m.endpoint_drift_pct != null ? `${m.endpoint_drift_pct.toFixed(1)}% (${m.drift_per_meter?.toFixed(4)} m/m)` : 'null'}
                            </span>
                          </div>
                          <div>
                            <span className="text-slate-400">5s / 10s / 20s Err: </span>
                            <span className="font-mono font-semibold text-slate-200">
                              {m.early_drift_5s_meters != null ? m.early_drift_5s_meters.toFixed(2) : '—'} /{' '}
                              {m.early_drift_10s_meters != null ? m.early_drift_10s_meters.toFixed(2) : '—'} /{' '}
                              {m.early_drift_20s_meters != null ? m.early_drift_20s_meters.toFixed(2) : '—'} m
                            </span>
                          </div>
                          {m.marker_ref_rmse_meters != null && (
                            <div className="col-span-2">
                              <span className="text-slate-400">Marker Ref RMSE ({m.marker_ref_evaluation_mode}): </span>
                              <span className="font-mono font-semibold text-slate-100">
                                {m.marker_ref_rmse_meters.toFixed(3)} m (mean {m.marker_ref_mean_meters?.toFixed(3)} m, max {m.marker_ref_max_meters?.toFixed(3)} m)
                              </span>
                            </div>
                          )}
                          {m.mean_position_jump_per_update_m != null && (
                            <div className="col-span-2">
                              <span className="text-slate-400">Update Jitter: </span>
                              <span className="font-mono text-slate-200">
                                mean {m.mean_position_jump_per_update_m.toFixed(4)} m (max {m.max_position_jump_per_update_m?.toFixed(4)} m)
                              </span>
                            </div>
                          )}
                        </div>

                        {m.mean_loop_position_residual_meters !== null && m.mean_loop_position_residual_meters !== undefined && (
                          <div className="mt-2 pt-2 border-t border-slate-700/40 text-xs flex justify-between">
                            <span className="text-slate-400">Anchor Re-obs Error:</span>
                            <span className="font-mono text-emerald-400">{m.mean_loop_position_residual_meters.toFixed(3)} m</span>
                          </div>
                        )}
                        {m.ate_rmse_se3_meters != null && (
                          <div className="mt-2 pt-2 border-t border-slate-700/40 text-xs flex justify-between">
                            <span className="text-slate-400">ATE RMSE (SE3):</span>
                            <span className="font-mono text-sky-400">{m.ate_rmse_se3_meters.toFixed(3)} m</span>
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Explanatory Notes Card */}
              <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-4 text-xs text-slate-400 space-y-2">
                <div className="flex items-center gap-1.5 text-slate-300 font-semibold">
                  <Info className="w-3.5 h-3.5 text-indigo-400" />
                  <span>Evaluation Protocol & Disclosures</span>
                </div>
                <p>
                  • <strong>Coordinate Framing:</strong> World coordinate origin &#123;W&#125; is pinned to ArUco Marker ID 0 (T_wm0 = I).
                </p>
                <p>
                  • <strong>Closed-Loop Flag:</strong> When closed_loop=false, endpoint drift is not computed to prevent misinterpreting legitimate open-loop distance as error.
                </p>
                <p>
                  • <strong>Extrinsics:</strong> Rotational extrinsic R_cb is strictly verified; translation t_cb remains an explicit documented assumption.
                </p>
              </div>
            </div>
          </div>

          {/* Ground Truth Breakdown (Landmarks / Waypoints) if available */}
          {result.landmark_errors && Object.keys(result.landmark_errors).length > 0 && (
            <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-5 shadow-sm">
              <div className="flex items-center gap-2 mb-3">
                <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                <h3 className="text-sm font-semibold text-slate-100">Tape-Measured Fiducial Landmark Errors (Marker 0 Frame)</h3>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-3">
                {Object.entries(result.landmark_errors).map(([mId, err]) => (
                  <div key={mId} className="bg-slate-900/60 border border-slate-700/60 p-3 rounded-lg text-center">
                    <div className="text-xs font-semibold text-slate-400 uppercase">{mId.replace(/_/g, ' ')}</div>
                    <div className="text-lg font-bold font-mono text-emerald-400 mt-1">{(err * 100.0).toFixed(1)} <span className="text-xs text-slate-400 font-normal">cm</span></div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {result.waypoint_errors && Object.keys(result.waypoint_errors).length > 0 && (
            <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-5 shadow-sm">
              <div className="flex items-center gap-2 mb-3">
                <CheckCircle2 className="w-4 h-4 text-sky-400" />
                <h3 className="text-sm font-semibold text-slate-100">Discrete Floor Waypoint Errors (Stationary Stop Times)</h3>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3">
                {Object.entries(result.waypoint_errors).map(([wpId, err]) => (
                  <div key={wpId} className="bg-slate-900/60 border border-slate-700/60 p-3 rounded-lg text-center">
                    <div className="text-xs font-semibold text-slate-400">{wpId}</div>
                    <div className="text-lg font-bold font-mono text-sky-400 mt-1">{(err * 100.0).toFixed(1)} <span className="text-xs text-slate-400 font-normal">cm</span></div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Automatic Stop Detection & Waypoint Mapping Card */}
          {((result.detected_stops && result.detected_stops.length > 0) || (result.waypoint_matches && result.waypoint_matches.length > 0)) && (
            <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-5 shadow-sm space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Clock className="w-4 h-4 text-indigo-400" />
                  <h3 className="text-sm font-semibold text-slate-100">
                    Automatic Stop Detection & Waypoint Timing Mapping
                  </h3>
                </div>
                {result.detected_stops && (
                  <span className="text-xs bg-indigo-500/20 text-indigo-300 px-2.5 py-0.5 rounded border border-indigo-500/30 font-mono">
                    {result.detected_stops.length} Stops Detected (≥ 1.5s)
                  </span>
                )}
              </div>

              {/* Waypoint to Stop Matches */}
              {result.waypoint_matches && result.waypoint_matches.length > 0 && (
                <div>
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">Waypoint Alignment Mapping</h4>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-sans">
                      <thead className="bg-slate-900/60 text-slate-400 uppercase tracking-wider text-[11px] border-b border-slate-700/60">
                        <tr>
                          <th className="py-2.5 px-3">Waypoint ID</th>
                          <th className="py-2.5 px-3">Ground Truth Pos (x, y, z)</th>
                          <th className="py-2.5 px-3">Matched Stop</th>
                          <th className="py-2.5 px-3">Eval Timestamp</th>
                          <th className="py-2.5 px-3">Timing Source</th>
                          <th className="py-2.5 px-3">Status</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-700/40 font-mono">
                        {result.waypoint_matches.map((wm, idx) => (
                          <tr key={idx} className="hover:bg-slate-700/20">
                            <td className="py-2 px-3 font-semibold text-slate-200">{wm.waypoint_id}</td>
                            <td className="py-2 px-3 text-slate-400">[{wm.waypoint_coords.map(c => c.toFixed(2)).join(', ')}]</td>
                            <td className="py-2 px-3 text-indigo-400">{wm.stop_index !== null && wm.stop_index !== undefined ? `Stop #${wm.stop_index}` : '—'}</td>
                            <td className="py-2 px-3 text-sky-400">{wm.t_sec !== null && wm.t_sec !== undefined ? `${wm.t_sec.toFixed(2)}s` : 'N/A'}</td>
                            <td className="py-2 px-3 text-slate-300 text-[11px]">{wm.timing_source}</td>
                            <td className="py-2 px-3">
                              {wm.matched ? (
                                <span className="text-[11px] text-emerald-400 font-semibold flex items-center gap-1">
                                  <Check className="w-3 h-3" /> Matched
                                </span>
                              ) : (
                                <span className="text-[11px] text-amber-400 font-semibold flex items-center gap-1">
                                  <AlertTriangle className="w-3 h-3" /> Unmatched
                                </span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Detected Stops Summary */}
              {result.detected_stops && result.detected_stops.length > 0 && (
                <div>
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">Detected Stationary Intervals (IMU Variance & Pose Invariance)</h4>
                  <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-3">
                    {result.detected_stops.map((st) => (
                      <div key={st.stop_index} className="bg-slate-900/50 border border-slate-700/40 p-3 rounded-lg text-xs space-y-1">
                        <div className="flex items-center justify-between font-semibold text-slate-200">
                          <span>Stop #{st.stop_index}</span>
                          <span className="text-emerald-400 font-mono">{st.duration_sec.toFixed(1)}s</span>
                        </div>
                        <div className="text-slate-400 font-mono text-[11px]">
                          Window: {st.t_start_sec.toFixed(1)}s – {st.t_end_sec.toFixed(1)}s (center: {st.t_center_sec.toFixed(1)}s)
                        </div>
                        <div className="text-[10px] text-slate-500 font-mono">
                          Accel Var: {st.accel_variance.toFixed(5)} | Gyro Var: {st.gyro_variance.toFixed(5)}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Skipped Metrics & Transparency Card */}
          {result.metrics_skipped_summary && Object.keys(result.metrics_skipped_summary).length > 0 && (
            <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl p-5 shadow-sm space-y-3">
              <div className="flex items-center gap-2">
                <Info className="w-4 h-4 text-amber-400" />
                <h3 className="text-sm font-semibold text-slate-100">Skipped Metrics & Scientific Transparency</h3>
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs">
                {Object.entries(result.metrics_skipped_summary).map(([metric, reason]) => (
                  <div key={metric} className="p-2.5 rounded bg-slate-900/50 border border-slate-700/40 flex items-start gap-2">
                    <span className="font-mono text-amber-400 shrink-0 font-medium">{metric}:</span>
                    <span className="text-slate-400">{reason}</span>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Full Metrics Data Table */}
          <div className="bg-slate-800/80 border border-slate-700/60 rounded-xl overflow-hidden shadow-sm">
            <div className="p-4 border-b border-slate-700/60 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Layers className="w-4 h-4 text-indigo-400" />
                <h3 className="text-sm font-semibold text-slate-100">Full Quantitative Benchmark Metrics</h3>
                <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-900/80 text-slate-300 border border-slate-700">
                  {result.closed_loop_evaluated ? 'closed_loop=true' : 'closed_loop=false'}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <button
                  onClick={handleDownloadCsv}
                  className="flex items-center gap-1.5 px-2.5 py-1 bg-slate-700 hover:bg-slate-600 text-slate-200 rounded text-xs font-medium border border-slate-600"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Export CSV</span>
                </button>
                <button
                  onClick={handleDownloadJson}
                  className="flex items-center gap-1.5 px-2.5 py-1 bg-slate-700 hover:bg-slate-600 text-slate-200 rounded text-xs font-medium border border-slate-600"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Export JSON</span>
                </button>
              </div>
            </div>

            {(result.saved_metrics_csv_path || result.saved_metrics_json_path) && (
              <div className="px-4 py-2 bg-slate-900/40 border-b border-slate-700/50 text-[11px] font-mono text-slate-400 flex flex-wrap gap-4">
                {result.saved_metrics_csv_path && <span>Saved CSV: {result.saved_metrics_csv_path}</span>}
                {result.saved_metrics_json_path && <span>Saved JSON: {result.saved_metrics_json_path}</span>}
              </div>
            )}

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-sans">
                <thead className="bg-slate-900/60 text-slate-400 uppercase tracking-wider text-[11px] border-b border-slate-700/60">
                  <tr>
                    <th className="py-3 px-4">Method Pipeline</th>
                    <th className="py-3 px-3">Smoothed / Raw (m)</th>
                    <th className="py-3 px-3">Endpoint Drift (m)</th>
                    <th className="py-3 px-3">Drift (%)</th>
                    <th className="py-3 px-3">Drift/m</th>
                    <th className="py-3 px-3">5s / 10s / 20s Err (m)</th>
                    <th className="py-3 px-3">Marker Ref RMSE / Max</th>
                    <th className="py-3 px-3">Jitter Mean / Max (m)</th>
                    <th className="py-3 px-3">Loop Residual (m)</th>
                    <th className="py-3 px-3">Runtime (s)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-700/40 text-slate-300">
                  {result.methods_evaluated.map((m) => (
                    <tr key={m.method_name} className="hover:bg-slate-700/20 font-mono">
                      <td className="py-3 px-4 font-semibold text-slate-100 font-sans">
                        <div>{m.method_name.replace(/_/g, ' ')}</div>
                        {m.marker_ref_evaluation_mode && (
                          <div className="text-[10px] font-mono text-slate-400 font-normal">
                            {m.marker_ref_evaluation_mode}
                          </div>
                        )}
                      </td>
                      <td className="py-3 px-3">
                        {m.path_length_meters.toFixed(2)} / {m.raw_path_length_meters != null ? m.raw_path_length_meters.toFixed(2) : 'null'}
                      </td>
                      <td className="py-3 px-3">
                        {m.endpoint_drift_meters != null ? m.endpoint_drift_meters.toFixed(3) : 'null (open-loop)'}
                      </td>
                      <td className="py-3 px-3">
                        {m.endpoint_drift_pct != null ? `${m.endpoint_drift_pct.toFixed(1)}%` : 'null'}
                      </td>
                      <td className="py-3 px-3">
                        {m.drift_per_meter != null ? m.drift_per_meter.toFixed(4) : 'null'}
                      </td>
                      <td className="py-3 px-3">
                        {m.early_drift_5s_meters != null ? m.early_drift_5s_meters.toFixed(2) : 'null'} /{' '}
                        {m.early_drift_10s_meters != null ? m.early_drift_10s_meters.toFixed(2) : 'null'} /{' '}
                        {m.early_drift_20s_meters != null ? m.early_drift_20s_meters.toFixed(2) : 'null'}
                      </td>
                      <td className="py-3 px-3">
                        {m.marker_ref_rmse_meters != null
                          ? `${m.marker_ref_rmse_meters.toFixed(3)} / ${m.marker_ref_max_meters?.toFixed(3) ?? 'null'}`
                          : 'null'}
                      </td>
                      <td className="py-3 px-3">
                        {m.mean_position_jump_per_update_m != null
                          ? `${m.mean_position_jump_per_update_m.toFixed(4)} / ${m.max_position_jump_per_update_m?.toFixed(4) ?? 'null'}`
                          : 'null'}
                      </td>
                      <td className="py-3 px-3">
                        {m.mean_loop_position_residual_meters != null
                          ? `${m.mean_loop_position_residual_meters.toFixed(3)} m`
                          : 'null'}
                      </td>
                      <td className="py-3 px-3">
                        {m.runtime_seconds.toFixed(2)} ({m.realtime_factor.toFixed(1)}x)
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
