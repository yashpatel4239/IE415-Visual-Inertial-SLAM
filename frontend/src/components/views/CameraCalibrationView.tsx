import React, { useState, useEffect } from 'react';
import { apiClient } from '../../api/client';
import { CalibrationProfile } from '../../types/dataset';
import {
  Target,
  AlertTriangle,
  Play,
  Printer,
  Grid,
  CheckCircle2,
  Info,
  Clock,
} from 'lucide-react';
import { CameraImuSyncPanel } from './CameraImuSyncPanel';

interface CameraCalibrationViewProps {
  selectedDatasetId: string | null;
}

export const CameraCalibrationView: React.FC<CameraCalibrationViewProps> = ({ selectedDatasetId }) => {
  const [profile, setProfile] = useState<CalibrationProfile | null>(null);
  const [isCalibrating, setIsCalibrating] = useState(false);
  const [calibError, setCalibError] = useState<string | null>(null);
  const [previewFrameIdx, setPreviewFrameIdx] = useState(0);

  // Calibration parameters
  const [patternCols, setPatternCols] = useState(6);
  const [patternRows, setPatternRows] = useState(9);
  const [squareSizeMm, setSquareSizeMm] = useState(20.0);
  const [subTab, setSubTab] = useState<'intrinsics' | 'sync'>('intrinsics');

  const loadActiveCalibration = async () => {
    try {
      const active = await apiClient.getActiveCalibration();
      setProfile(active);
    } catch {
      setProfile(null);
    }
  };

  const handleRunCalibration = async () => {
    if (!selectedDatasetId) return;
    setIsCalibrating(true);
    setCalibError(null);
    try {
      const res = await apiClient.runCalibration(
        selectedDatasetId,
        patternCols,
        patternRows,
        squareSizeMm
      );
      setProfile(res);
    } catch (err: any) {
      const msg = err.response?.data?.detail || err.message || 'Calibration optimization failed.';
      setCalibError(msg);
    } finally {
      setIsCalibrating(false);
    }
  };

  useEffect(() => {
    loadActiveCalibration();
  }, []);

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Sub-navigation Switcher: Intrinsics vs Sync Readiness */}
      <div className="flex items-center space-x-2 bg-slate-900/90 p-1.5 rounded-xl border border-slate-800 w-fit">
        <button
          onClick={() => setSubTab('intrinsics')}
          className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-xs font-semibold transition ${
            subTab === 'intrinsics'
              ? 'bg-sky-500 text-slate-950 shadow-md shadow-sky-500/20'
              : 'text-slate-400 hover:text-white hover:bg-slate-800/60'
          }`}
        >
          <Target className="w-4 h-4" />
          <span>Camera Intrinsics</span>
          <span className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${subTab === 'intrinsics' ? 'bg-sky-600 text-white' : 'bg-slate-800 text-slate-400'}`}>
            Phase 2
          </span>
        </button>

        <button
          onClick={() => setSubTab('sync')}
          className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-xs font-semibold transition ${
            subTab === 'sync'
              ? 'bg-emerald-500 text-slate-950 shadow-md shadow-emerald-500/20'
              : 'text-slate-400 hover:text-white hover:bg-slate-800/60'
          }`}
        >
          <Clock className="w-4 h-4" />
          <span>Camera-IMU Sync & Extrinsic Readiness</span>
          <span className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${subTab === 'sync' ? 'bg-emerald-600 text-white' : 'bg-slate-800 text-slate-400'}`}>
            Phase 3C
          </span>
        </button>
      </div>

      {subTab === 'sync' ? (
        <CameraImuSyncPanel selectedDatasetId={selectedDatasetId} />
      ) : (
        <>
      {/* Top Banner: Target Specifications & Print Rules */}
      <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-6 space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-2 text-sky-400 font-bold text-sm">
            <Printer className="w-5 h-5" />
            <span>Planar Calibration Target Specification (ISO Standard)</span>
          </div>
          <span className="px-2.5 py-0.5 rounded-full bg-sky-500/10 text-sky-300 font-mono text-xs border border-sky-500/30">
            Primary: 6x9 Inner Corners • 20 mm Square
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 text-xs font-mono">
          <div className="p-3 bg-slate-900/60 rounded-lg border border-slate-800 space-y-1">
            <span className="text-slate-500 text-[10px] uppercase">Inner Corners</span>
            <div className="text-sm font-bold text-white">6 cols × 9 rows</div>
            <span className="text-slate-400 text-[11px]">7×10 Total Squares</span>
          </div>

          <div className="p-3 bg-slate-900/60 rounded-lg border border-slate-800 space-y-1">
            <span className="text-slate-500 text-[10px] uppercase">Square Side Length</span>
            <div className="text-sm font-bold text-emerald-400">20.0 mm</div>
            <span className="text-slate-400 text-[11px]">Exact measured dimension</span>
          </div>

          <div className="p-3 bg-slate-900/60 rounded-lg border border-slate-800 space-y-1">
            <span className="text-slate-500 text-[10px] uppercase">Printable Footprint</span>
            <div className="text-sm font-bold text-white">140 mm × 200 mm</div>
            <span className="text-slate-400 text-[11px]">Fits ISO A4 (297×210 mm)</span>
          </div>

          <div className="p-3 bg-slate-900/60 rounded-lg border border-slate-800 space-y-1">
            <span className="text-slate-500 text-[10px] uppercase">Quality Target</span>
            <div className="text-sm font-bold text-sky-400">&lt; 0.60 px RMSE</div>
            <span className="text-slate-400 text-[11px]">Provisional quality target</span>
          </div>
        </div>

        <div className="p-3 bg-amber-500/10 border border-amber-500/30 rounded-lg flex items-start space-x-3 text-xs text-amber-200">
          <Info className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <span className="font-bold uppercase tracking-wider text-amber-300">
              Crucial Print Scaling Rule:
            </span>
            <p className="opacity-90 leading-relaxed">
              When printing the calibration target, select <strong className="text-white">"100% Scale"</strong> or{' '}
              <strong className="text-white">"Actual Size"</strong>. Never select "Fit to Page" as that distorts square
              dimensions. Mount the sheet onto a rigid flat surface (foam board or acrylic) to prevent paper curvature.
            </p>
          </div>
        </div>
      </div>

      {/* Calibration Execution Controls */}
      <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-6 space-y-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h3 className="text-sm font-bold text-white flex items-center space-x-2">
              <Target className="w-4 h-4 text-sky-400" />
              <span>Camera Intrinsics Optimizer (OpenCV Levenberg-Marquardt)</span>
            </h3>
            <p className="text-xs text-slate-400 mt-1">
              Active calibration dataset:{' '}
              <span className="text-sky-300 font-mono font-semibold">
                {selectedDatasetId || 'No dataset selected in manager'}
              </span>
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center space-x-2 text-xs font-mono bg-slate-900/80 px-3 py-1.5 rounded-lg border border-slate-700">
              <span className="text-slate-400">Cols:</span>
              <input
                type="number"
                min={3}
                max={20}
                value={patternCols}
                onChange={(e) => setPatternCols(parseInt(e.target.value) || 6)}
                className="w-12 px-1 py-0.5 bg-slate-800 border border-slate-600 rounded text-center text-white"
              />
              <span className="text-slate-400">Rows:</span>
              <input
                type="number"
                min={3}
                max={20}
                value={patternRows}
                onChange={(e) => setPatternRows(parseInt(e.target.value) || 9)}
                className="w-12 px-1 py-0.5 bg-slate-800 border border-slate-600 rounded text-center text-white"
              />
              <span className="text-slate-400">Square:</span>
              <input
                type="number"
                step="0.5"
                min={5}
                max={100}
                value={squareSizeMm}
                onChange={(e) => setSquareSizeMm(parseFloat(e.target.value) || 20.0)}
                className="w-16 px-1 py-0.5 bg-slate-800 border border-slate-600 rounded text-center text-white"
              />
              <span className="text-slate-500">mm</span>
            </div>

            <button
              onClick={handleRunCalibration}
              disabled={isCalibrating || !selectedDatasetId}
              className={`flex items-center space-x-2 px-5 py-2.5 rounded-lg text-xs font-bold transition shadow-md ${
                isCalibrating || !selectedDatasetId
                  ? 'bg-slate-700 text-slate-500 cursor-not-allowed'
                  : 'bg-sky-600 hover:bg-sky-500 text-white'
              }`}
            >
              <Play className={`w-4 h-4 ${isCalibrating ? 'animate-spin' : ''}`} />
              <span>{isCalibrating ? 'Optimizing Intrinsics...' : 'Run Calibration on Session'}</span>
            </button>
          </div>
        </div>

        {calibError && (
          <div className="p-3 bg-rose-500/10 border border-rose-500/30 rounded-lg flex items-center space-x-2 text-xs text-rose-300 font-mono">
            <AlertTriangle className="w-4 h-4 shrink-0 text-rose-400" />
            <span>{calibError}</span>
          </div>
        )}
      </div>

      {/* Calibration Profile Results Card */}
      {profile ? (
        <div className="space-y-6">
          <div className="p-4 rounded-xl border bg-emerald-500/10 border-emerald-500/30 text-emerald-200 flex items-center justify-between">
            <div className="flex items-center space-x-3">
              <CheckCircle2 className="w-6 h-6 text-emerald-400" />
              <div>
                <h4 className="text-sm font-bold">Active Camera Intrinsics Profile Loaded</h4>
                <p className="text-xs text-emerald-300/80">
                  Profile ID: {profile.calibration_id} • Device: {profile.device_model} • Native Resolution:{' '}
                  {profile.image_resolution[0]}×{profile.image_resolution[1]}
                </p>
              </div>
            </div>
            <div className="text-right font-mono text-xs">
              <span className="px-2.5 py-1 rounded bg-emerald-500/20 text-emerald-300 font-bold">
                RMSE: {profile.mean_reprojection_error_rmse.toFixed(3)} px
              </span>
            </div>
          </div>

          {/* Matrix and Coefficients Grid */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            {/* Camera Matrix K */}
            <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 space-y-3">
              <div className="flex items-center justify-between text-xs font-mono">
                <span className="font-bold text-sky-400 uppercase tracking-wider">Camera Matrix K</span>
                <span className="text-slate-400">Pinhole Model</span>
              </div>
              <div className="p-4 bg-slate-900/80 rounded-lg border border-slate-800 font-mono text-xs space-y-1.5 text-slate-200">
                <div className="flex justify-between border-b border-slate-800 pb-1">
                  <span className="text-slate-500">fx (Focal X):</span>
                  <span className="text-white font-semibold">{profile.camera_matrix.fx.toFixed(2)} px</span>
                </div>
                <div className="flex justify-between border-b border-slate-800 pb-1">
                  <span className="text-slate-500">fy (Focal Y):</span>
                  <span className="text-white font-semibold">{profile.camera_matrix.fy.toFixed(2)} px</span>
                </div>
                <div className="flex justify-between border-b border-slate-800 pb-1">
                  <span className="text-slate-500">cx (Principal X):</span>
                  <span className="text-white font-semibold">{profile.camera_matrix.cx.toFixed(2)} px</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">cy (Principal Y):</span>
                  <span className="text-white font-semibold">{profile.camera_matrix.cy.toFixed(2)} px</span>
                </div>
              </div>
            </div>

            {/* Distortion Coefficients D */}
            <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 space-y-3">
              <div className="flex items-center justify-between text-xs font-mono">
                <span className="font-bold text-amber-400 uppercase tracking-wider">
                  Distortion Coefficients D
                </span>
                <span className="text-slate-400">Brown-Conrady 5-Param</span>
              </div>
              <div className="p-4 bg-slate-900/80 rounded-lg border border-slate-800 font-mono text-xs space-y-1 text-slate-200">
                <div className="flex justify-between">
                  <span className="text-slate-500">k1 (Radial 1):</span>
                  <span>{profile.distortion_coefficients.k1.toFixed(5)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">k2 (Radial 2):</span>
                  <span>{profile.distortion_coefficients.k2.toFixed(5)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">p1 (Tangential 1):</span>
                  <span>{profile.distortion_coefficients.p1.toFixed(5)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">p2 (Tangential 2):</span>
                  <span>{profile.distortion_coefficients.p2.toFixed(5)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">k3 (Radial 3):</span>
                  <span>{profile.distortion_coefficients.k3.toFixed(5)}</span>
                </div>
              </div>
            </div>
          </div>

          {/* Frame Selection & Diagnostics Summary Grid */}
          {profile.diagnostics && (
            <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 space-y-4 font-mono text-xs">
              <div className="flex items-center justify-between">
                <span className="font-bold text-sky-400 uppercase tracking-wider flex items-center space-x-2">
                  <Grid className="w-4 h-4 text-sky-400" />
                  <span>Diversity-Based Frame Selection & Outlier Diagnostics</span>
                </span>
                <span className="text-slate-400 text-[11px]">
                  Sector Coverage: {profile.diagnostics.sectors_covered_count}/9 sectors
                </span>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3">
                <div className="p-3 bg-slate-900/70 border border-slate-800 rounded-lg">
                  <div className="text-[10px] text-slate-500 uppercase">Analyzed</div>
                  <div className="text-sm font-bold text-white">{profile.diagnostics.total_views_analyzed}</div>
                  <div className="text-[10px] text-slate-400">Total session frames</div>
                </div>

                <div className="p-3 bg-slate-900/70 border border-slate-800 rounded-lg">
                  <div className="text-[10px] text-slate-500 uppercase">Detected</div>
                  <div className="text-sm font-bold text-sky-400">{profile.diagnostics.detected_views_count}</div>
                  <div className="text-[10px] text-slate-400">Corner hits</div>
                </div>

                <div className="p-3 bg-slate-900/70 border border-slate-800 rounded-lg">
                  <div className="text-[10px] text-slate-500 uppercase">Selected Diverse</div>
                  <div className="text-sm font-bold text-emerald-400">{profile.diagnostics.selected_views_count}</div>
                  <div className="text-[10px] text-slate-400">Optimized views</div>
                </div>

                <div className="p-3 bg-slate-900/70 border border-slate-800 rounded-lg">
                  <div className="text-[10px] text-slate-500 uppercase">Near-Duplicates</div>
                  <div className="text-sm font-bold text-amber-400">{profile.diagnostics.near_duplicate_count}</div>
                  <div className="text-[10px] text-slate-400">Redundant poses</div>
                </div>

                <div className="p-3 bg-slate-900/70 border border-slate-800 rounded-lg">
                  <div className="text-[10px] text-slate-500 uppercase">Motion Blur</div>
                  <div className="text-sm font-bold text-rose-400">{profile.diagnostics.motion_blur_count}</div>
                  <div className="text-[10px] text-slate-400">Low sharpness</div>
                </div>

                <div className="p-3 bg-slate-900/70 border border-slate-800 rounded-lg">
                  <div className="text-[10px] text-slate-500 uppercase">Outliers Filtered</div>
                  <div className="text-sm font-bold text-purple-400">{profile.diagnostics.outlier_count}</div>
                  <div className="text-[10px] text-slate-400">&gt; {profile.diagnostics.outlier_threshold_px.toFixed(2)} px</div>
                </div>
              </div>
            </div>
          )}

          {/* Per-View Reprojection Breakdown Table */}
          <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 space-y-4">
            <div className="flex items-center justify-between text-xs font-mono">
              <span className="font-bold text-slate-300 uppercase tracking-wider">
                Per-View Reprojection Error Breakdown ({profile.valid_views_count} inlier views utilized)
              </span>
              <span className="text-slate-400">
                Grid Coverage: {(profile.grid_coverage_ratio * 100).toFixed(1)}% of frame
              </span>
            </div>

            <div className="max-h-56 overflow-y-auto border border-slate-700/60 rounded-lg">
              <table className="w-full text-left text-xs font-mono">
                <thead className="bg-slate-900 text-slate-400 uppercase text-[10px] sticky top-0">
                  <tr>
                    <th className="p-2.5">View</th>
                    <th className="p-2.5">Frame Name</th>
                    <th className="p-2.5 text-right">Reprojection Error (RMSE)</th>
                    <th className="p-2.5 text-right">Target & Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800 text-slate-300">
                  {profile.per_view_errors.map((v) => (
                    <tr
                      key={v.view_index}
                      className={v.is_outlier ? 'bg-rose-500/10 hover:bg-rose-500/20' : 'hover:bg-slate-800/40'}
                    >
                      <td className="p-2.5">View #{v.view_index + 1}</td>
                      <td className="p-2.5 text-sky-400">{v.frame_name}</td>
                      <td className="p-2.5 text-right font-semibold">{v.rmse_pixels.toFixed(3)} px</td>
                      <td className="p-2.5 text-right">
                        {v.is_outlier ? (
                          <span className="px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 font-bold text-[10px]" title={v.rejection_reason}>
                            Outlier Disclosed
                          </span>
                        ) : v.rmse_pixels <= 0.6 ? (
                          <span className="text-emerald-400 font-bold">Within Target</span>
                        ) : (
                          <span className="text-amber-400">Higher Residual</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Corner Detection Preview */}
          {selectedDatasetId && (
            <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 space-y-4">
              <div className="flex items-center justify-between text-xs font-mono">
                <span className="font-bold text-white uppercase tracking-wider flex items-center space-x-2">
                  <Grid className="w-4 h-4 text-sky-400" />
                  <span>Detected Corner Inspection Overlay</span>
                </span>
                <div className="flex items-center space-x-2">
                  <span className="text-slate-400">Frame Index:</span>
                  <input
                    type="number"
                    min={0}
                    max={profile.total_views_analyzed - 1}
                    value={previewFrameIdx}
                    onChange={(e) => setPreviewFrameIdx(Math.max(0, parseInt(e.target.value) || 0))}
                    className="w-16 px-2 py-1 bg-slate-900 border border-slate-700 rounded text-center text-white text-xs font-mono"
                  />
                </div>
              </div>

              <div className="relative aspect-video rounded-lg overflow-hidden bg-black border border-slate-700 flex items-center justify-center">
                <img
                  src={apiClient.getCalibrationPreviewUrl(selectedDatasetId, previewFrameIdx, patternCols, patternRows)}
                  alt="Corner detection preview"
                  className="w-full h-full object-contain"
                  onError={(e) => {
                    (e.target as HTMLElement).style.display = 'none';
                  }}
                />
              </div>
            </div>
          )}
        </div>
      ) : (
        <div className="bg-slate-800/30 border border-dashed border-slate-700 rounded-xl p-12 text-center space-y-3 font-mono">
          <AlertTriangle className="w-8 h-8 text-amber-400 mx-auto" />
          <h4 className="text-sm font-bold text-white uppercase">NO_CALIBRATION_PROFILE_ACTIVE</h4>
          <p className="text-xs text-slate-400 max-w-md mx-auto leading-relaxed">
            No verified camera matrix or distortion coefficients exist yet. Select a checkerboard recording session
            above and click "Run Calibration on Session" to compute real physical intrinsics.
          </p>
        </div>
      )}
        </>
      )}
    </div>
  );
};
