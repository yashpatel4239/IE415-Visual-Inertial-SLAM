import React, { useState } from 'react';
import { apiClient } from '../../api/client';
import {
  RelativePoseEstimate,
  VisualOdometryTrajectoryResult,
} from '../../types/dataset';
import {
  Play,
  AlertTriangle,
  Crosshair,
  Route,
  RefreshCw,
} from 'lucide-react';

interface VisualOdometryPanelProps {
  selectedDatasetId: string | null;
  totalFrames: number;
}

export const VisualOdometryPanel: React.FC<VisualOdometryPanelProps> = ({
  selectedDatasetId,
  totalFrames,
}) => {
  // ── Tab 1: Relative Pose (Frame Pair) ──────────────────────────────────────
  const [frame0, setFrame0] = useState(0);
  const [frame1, setFrame1] = useState(10);
  const [maxFeaturesPair, setMaxFeaturesPair] = useState(300);
  const [pairResult, setPairResult] = useState<RelativePoseEstimate | null>(null);
  const [isLoadingPair, setIsLoadingPair] = useState(false);
  const [pairError, setPairError] = useState<string | null>(null);

  // ── Tab 2: Sequence VO Tracking ───────────────────────────────────────────
  const [startFrame, setStartFrame] = useState(0);
  const [endFrame, setEndFrame] = useState(Math.min(totalFrames > 0 ? totalFrames : 60, 60));
  const [minParallax, setMinParallax] = useState(6.0);
  const [maxGap, setMaxGap] = useState(10);
  const [maxFeaturesSeq, setMaxFeaturesSeq] = useState(300);
  const [seqResult, setSeqResult] = useState<VisualOdometryTrajectoryResult | null>(null);
  const [isLoadingSeq, setIsLoadingSeq] = useState(false);
  const [seqError, setSeqError] = useState<string | null>(null);

  const maxValidFrame = Math.max(0, totalFrames > 0 ? totalFrames - 1 : 100);

  // Run pairwise relative pose estimation
  const handleEstimatePair = async () => {
    if (!selectedDatasetId) return;
    setIsLoadingPair(true);
    setPairError(null);
    try {
      const res = await apiClient.getRelativePose(
        selectedDatasetId,
        frame0,
        frame1,
        maxFeaturesPair
      );
      setPairResult(res);
    } catch (e: any) {
      console.error('Pair pose error:', e);
      setPairError(e.response?.data?.detail || e.message || 'Failed to estimate relative pose.');
    } finally {
      setIsLoadingPair(false);
    }
  };

  // Run sequence VO tracking
  const handleRunSequence = async () => {
    if (!selectedDatasetId) return;
    setIsLoadingSeq(true);
    setSeqError(null);
    try {
      const res = await apiClient.runVisualOdometry(selectedDatasetId, {
        start_frame: startFrame,
        end_frame: endFrame,
        min_parallax_px: minParallax,
        max_frame_gap: maxGap,
        max_features: maxFeaturesSeq,
      });
      setSeqResult(res);
    } catch (e: any) {
      console.error('Sequence VO error:', e);
      setSeqError(e.response?.data?.detail || e.message || 'Visual odometry tracking failed.');
    } finally {
      setIsLoadingSeq(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Monocular Scale Ambiguity Warning Banner */}
      <div className="bg-amber-500/10 border border-amber-500/30 rounded-xl p-4 flex items-start space-x-3.5">
        <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
        <div className="space-y-1 text-xs">
          <div className="flex items-center space-x-2">
            <span className="font-bold text-amber-300 uppercase tracking-wider font-mono">
              Monocular Scale Notice & Scientific Boundary
            </span>
            <span className="px-2 py-0.5 rounded bg-amber-500/20 text-amber-300 font-mono text-[10px] font-semibold border border-amber-500/30">
              UNSCALED_RELATIVE
            </span>
          </div>
          <p className="text-slate-300 leading-relaxed">
            Pure monocular visual odometry cannot observe absolute physical scale from image projections alone.
            All recovered translation vectors are unit normalized (<code className="text-amber-200">||t|| = 1.0</code>).
            Absolute metric scale is unobservable until fused with IMU acceleration kinematics in Phase 4 (ES-EKF).
          </p>
        </div>
      </div>

      {/* Grid: Pairwise Relative Pose & Sequence VO */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
        {/* Card 1: 5-Point Essential Matrix Frame Pair */}
        <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-2.5">
              <Crosshair className="w-5 h-5 text-sky-400" />
              <div>
                <h4 className="text-sm font-bold text-white">5-Point Relative Pose Estimation</h4>
                <p className="text-[11px] text-slate-400">Essential Matrix decomposition & cheirality verification</p>
              </div>
            </div>
            <span className="px-2 py-0.5 rounded bg-sky-500/10 text-sky-300 border border-sky-500/20 font-mono text-[10px]">
              Pairwise R, t
            </span>
          </div>

          {/* Frame Pair Selectors */}
          <div className="grid grid-cols-2 gap-3 pt-2">
            <div className="bg-slate-900/80 p-3 rounded-lg border border-slate-800 space-y-1.5">
              <label className="text-[10px] text-slate-400 uppercase font-mono block">Reference Frame (Frame 0)</label>
              <div className="flex items-center space-x-2">
                <input
                  type="number"
                  min={0}
                  max={maxValidFrame}
                  value={frame0}
                  onChange={(e) => setFrame0(parseInt(e.target.value) || 0)}
                  className="w-full px-2.5 py-1 bg-slate-800 border border-slate-700 rounded text-xs font-mono text-white focus:outline-none focus:border-sky-400"
                />
              </div>
            </div>

            <div className="bg-slate-900/80 p-3 rounded-lg border border-slate-800 space-y-1.5">
              <label className="text-[10px] text-slate-400 uppercase font-mono block">Target Frame (Frame 1)</label>
              <div className="flex items-center space-x-2">
                <input
                  type="number"
                  min={0}
                  max={maxValidFrame}
                  value={frame1}
                  onChange={(e) => setFrame1(parseInt(e.target.value) || 0)}
                  className="w-full px-2.5 py-1 bg-slate-800 border border-slate-700 rounded text-xs font-mono text-white focus:outline-none focus:border-sky-400"
                />
              </div>
            </div>
          </div>

          <div className="bg-slate-900/80 p-3 rounded-lg border border-slate-800 space-y-1">
            <div className="flex justify-between text-[10px] font-mono">
              <span className="text-slate-400">Max KLT Features:</span>
              <span className="text-sky-400 font-bold">{maxFeaturesPair}</span>
            </div>
            <input
              type="range"
              min={50}
              max={600}
              step={25}
              value={maxFeaturesPair}
              onChange={(e) => setMaxFeaturesPair(parseInt(e.target.value))}
              className="w-full accent-sky-400 cursor-pointer"
            />
          </div>

          {/* Action Button */}
          <button
            onClick={handleEstimatePair}
            disabled={isLoadingPair || !selectedDatasetId}
            className="w-full flex items-center justify-center space-x-2 py-2.5 px-4 bg-sky-500 hover:bg-sky-400 disabled:opacity-40 rounded-lg text-slate-900 font-bold text-xs transition"
          >
            {isLoadingPair ? (
              <>
                <RefreshCw className="w-4 h-4 animate-spin" />
                <span>Decomposing Essential Matrix...</span>
              </>
            ) : (
              <>
                <Play className="w-4 h-4" />
                <span>Estimate Relative Pose ({frame0} → {frame1})</span>
              </>
            )}
          </button>

          {pairError && (
            <div className="p-3 bg-red-500/10 border border-red-500/30 rounded-lg text-xs text-red-300 font-mono">
              {pairError}
            </div>
          )}

          {/* Pairwise Results */}
          {pairResult && (
            <div className="bg-slate-900/80 border border-slate-800 rounded-lg p-4 space-y-3 font-mono text-xs">
              <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                <div className="flex items-center space-x-2">
                  <span className="text-slate-400">Status:</span>
                  <span
                    className={`font-bold px-2 py-0.5 rounded text-[10px] ${
                      pairResult.status === 'SUCCESS'
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'bg-amber-500/20 text-amber-300'
                    }`}
                  >
                    {pairResult.status}
                  </span>
                </div>
                <span className="text-amber-400 text-[10px] font-bold">
                  {pairResult.scale_status}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2 text-slate-300 text-[11px]">
                <div className="flex justify-between">
                  <span className="text-slate-500">Tracked Features:</span>
                  <span className="font-bold text-white">{pairResult.tracked_features_count}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">RANSAC Inliers:</span>
                  <span className="font-bold text-emerald-400">{pairResult.inliers_count} ({Math.round(pairResult.inlier_ratio * 100)}%)</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Mean Parallax:</span>
                  <span className="font-bold text-sky-400">{pairResult.mean_parallax_px.toFixed(1)} px</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Reprojection RMSE:</span>
                  <span className="font-bold text-white">{pairResult.mean_reprojection_error_px.toFixed(3)} px</span>
                </div>
              </div>

              {/* Translation & Rotation */}
              <div className="space-y-1.5 pt-2 border-t border-slate-800">
                <div className="flex justify-between items-center text-[10px]">
                  <span className="text-slate-400 uppercase">Unit Translation Vector t̂ [x, y, z]:</span>
                  <span className="text-slate-500">||t|| = 1.0</span>
                </div>
                <div className="bg-slate-950 p-2 rounded text-amber-300 text-[11px] font-mono">
                  [{pairResult.translation_unit_vector.map((x) => x.toFixed(4)).join(', ')}]
                </div>

                <div className="flex justify-between items-center text-[10px] pt-1">
                  <span className="text-slate-400 uppercase">Euler Rotation [Roll, Pitch, Yaw]:</span>
                  <span className="text-slate-500">degrees</span>
                </div>
                <div className="bg-slate-950 p-2 rounded text-sky-300 text-[11px] font-mono">
                  [{pairResult.rotation_euler_deg.map((deg) => deg.toFixed(2)).join('°, ')}°]
                </div>
              </div>

              {/* Triangulated 3D Points Preview */}
              {pairResult.triangulated_points.length > 0 && (
                <div className="space-y-1 pt-2 border-t border-slate-800 text-[10px]">
                  <div className="flex justify-between text-slate-400">
                    <span>Triangulated Sparse Points:</span>
                    <span>{pairResult.triangulated_points_count} points (positive depths)</span>
                  </div>
                  <div className="max-h-28 overflow-y-auto space-y-1 bg-slate-950 p-2 rounded border border-slate-800">
                    {pairResult.triangulated_points.slice(0, 5).map((pt) => (
                      <div key={pt.point_id} className="flex justify-between text-slate-300">
                        <span className="text-slate-500">pt#{pt.point_id}:</span>
                        <span>[{pt.coordinate_3d.map((c) => c.toFixed(2)).join(', ')}]</span>
                        <span className="text-slate-500">{pt.reprojection_residual_px.toFixed(2)} px</span>
                      </div>
                    ))}
                    {pairResult.triangulated_points.length > 5 && (
                      <p className="text-slate-500 text-[9px] text-center pt-1">
                        + {pairResult.triangulated_points.length - 5} more triangulated landmarks
                      </p>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Card 2: Sequential Keyframe Visual Odometry */}
        <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-2.5">
              <Route className="w-5 h-5 text-emerald-400" />
              <div>
                <h4 className="text-sm font-bold text-white">Sequential Keyframe VO Baseline</h4>
                <p className="text-[11px] text-slate-400">Keyframe selection & camera-relative trajectory</p>
              </div>
            </div>
            <span className="px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/20 font-mono text-[10px]">
              Trajectory
            </span>
          </div>

          {/* Sequence Parameters */}
          <div className="grid grid-cols-2 gap-3 pt-2">
            <div className="bg-slate-900/80 p-3 rounded-lg border border-slate-800 space-y-1.5">
              <label className="text-[10px] text-slate-400 uppercase font-mono block">Start Frame</label>
              <input
                type="number"
                min={0}
                max={maxValidFrame}
                value={startFrame}
                onChange={(e) => setStartFrame(parseInt(e.target.value) || 0)}
                className="w-full px-2.5 py-1 bg-slate-800 border border-slate-700 rounded text-xs font-mono text-white focus:outline-none focus:border-emerald-400"
              />
            </div>

            <div className="bg-slate-900/80 p-3 rounded-lg border border-slate-800 space-y-1.5">
              <label className="text-[10px] text-slate-400 uppercase font-mono block">End Frame</label>
              <input
                type="number"
                min={1}
                max={maxValidFrame}
                value={endFrame}
                onChange={(e) => setEndFrame(parseInt(e.target.value) || 1)}
                className="w-full px-2.5 py-1 bg-slate-800 border border-slate-700 rounded text-xs font-mono text-white focus:outline-none focus:border-emerald-400"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="bg-slate-900/80 p-3 rounded-lg border border-slate-800 space-y-1">
              <div className="flex justify-between text-[10px] font-mono">
                <span className="text-slate-400">Min Parallax:</span>
                <span className="text-emerald-400 font-bold">{minParallax} px</span>
              </div>
              <input
                type="range"
                min={2.0}
                max={20.0}
                step={0.5}
                value={minParallax}
                onChange={(e) => setMinParallax(parseFloat(e.target.value))}
                className="w-full accent-emerald-400 cursor-pointer"
              />
            </div>

            <div className="bg-slate-900/80 p-3 rounded-lg border border-slate-800 space-y-1">
              <div className="flex justify-between text-[10px] font-mono">
                <span className="text-slate-400">Max Gap:</span>
                <span className="text-emerald-400 font-bold">{maxGap} frames</span>
              </div>
              <input
                type="range"
                min={3}
                max={25}
                step={1}
                value={maxGap}
                onChange={(e) => setMaxGap(parseInt(e.target.value))}
                className="w-full accent-emerald-400 cursor-pointer"
              />
            </div>
          </div>

          <div className="bg-slate-900/80 p-3 rounded-lg border border-slate-800 space-y-1">
            <div className="flex justify-between text-[10px] font-mono">
              <span className="text-slate-400">Max KLT Features:</span>
              <span className="text-emerald-400 font-bold">{maxFeaturesSeq}</span>
            </div>
            <input
              type="range"
              min={100}
              max={600}
              step={50}
              value={maxFeaturesSeq}
              onChange={(e) => setMaxFeaturesSeq(parseInt(e.target.value))}
              className="w-full accent-emerald-400 cursor-pointer"
            />
          </div>

          {/* Action Button */}
          <button
            onClick={handleRunSequence}
            disabled={isLoadingSeq || !selectedDatasetId}
            className="w-full flex items-center justify-center space-x-2 py-2.5 px-4 bg-emerald-500 hover:bg-emerald-400 disabled:opacity-40 rounded-lg text-slate-900 font-bold text-xs transition"
          >
            {isLoadingSeq ? (
              <>
                <RefreshCw className="w-4 h-4 animate-spin" />
                <span>Tracking Monocular Keyframes...</span>
              </>
            ) : (
              <>
                <Play className="w-4 h-4" />
                <span>Run Visual Odometry Pipeline</span>
              </>
            )}
          </button>

          {seqError && (
            <div className="p-3 bg-red-500/10 border border-red-500/30 rounded-lg text-xs text-red-300 font-mono">
              {seqError}
            </div>
          )}

          {/* Sequence Results */}
          {seqResult && (
            <div className="bg-slate-900/80 border border-slate-800 rounded-lg p-4 space-y-3 font-mono text-xs">
              <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                <div className="flex items-center space-x-2">
                  <span className="text-slate-400">Quality:</span>
                  <span
                    className={`font-bold px-2 py-0.5 rounded text-[10px] ${
                      seqResult.tracking_quality === 'HIGH'
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'bg-amber-500/20 text-amber-300'
                    }`}
                  >
                    {seqResult.tracking_quality}
                  </span>
                </div>
                <span className="text-amber-400 text-[10px] font-bold">
                  {seqResult.scale_status}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2 text-slate-300 text-[11px]">
                <div className="flex justify-between">
                  <span className="text-slate-500">Processed:</span>
                  <span className="font-bold text-white">{seqResult.total_frames_processed} frames</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Keyframes:</span>
                  <span className="font-bold text-emerald-400">{seqResult.keyframes_count}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Sparse 3D Points:</span>
                  <span className="font-bold text-sky-400">{seqResult.sparse_points_3d.length}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Mean Residual:</span>
                  <span className="font-bold text-white">{seqResult.mean_reprojection_error_px.toFixed(2)} px</span>
                </div>
              </div>

              {/* 2D Trajectory Projection Canvas */}
              <div className="space-y-1.5 pt-2 border-t border-slate-800">
                <span className="text-[10px] text-slate-400 uppercase block">
                  Relative Motion Projection (X-Z Camera Plane):
                </span>
                <div className="h-44 bg-slate-950 border border-slate-800 rounded flex items-center justify-center p-2 relative overflow-hidden">
                  <svg className="w-full h-full" viewBox="-20 -20 240 160">
                    {/* Coordinate axes */}
                    <line x1="0" y1="60" x2="200" y2="60" stroke="#334155" strokeDasharray="3,3" />
                    <line x1="100" y1="0" x2="100" y2="120" stroke="#334155" strokeDasharray="3,3" />

                    {/* Sparse 3D points projection */}
                    {seqResult.sparse_points_3d.map((pt, i) => {
                      // Project X, Z into canvas
                      const px = 100 + pt.coordinate_3d[0] * 15;
                      const pz = 60 - pt.coordinate_3d[2] * 8;
                      if (px < -15 || px > 215 || pz < -15 || pz > 135) return null;
                      return (
                        <circle
                          key={i}
                          cx={px}
                          cy={pz}
                          r="1.5"
                          fill="#38bdf8"
                          opacity="0.5"
                        />
                      );
                    })}

                    {/* Camera trajectory line */}
                    {seqResult.trajectory.length > 1 && (
                      <polyline
                        fill="none"
                        stroke="#10b981"
                        strokeWidth="2.5"
                        points={seqResult.trajectory
                          .map((p) => {
                            const cx = 100 + p.position[0] * 15;
                            const cz = 60 - p.position[2] * 15;
                            return `${cx},${cz}`;
                          })
                          .join(' ')}
                      />
                    )}

                    {/* Keyframe markers */}
                    {seqResult.trajectory.map((p, i) => {
                      const cx = 100 + p.position[0] * 15;
                      const cz = 60 - p.position[2] * 15;
                      return (
                        <g key={i}>
                          <circle
                            cx={cx}
                            cy={cz}
                            r={i === 0 ? '4' : '2.5'}
                            fill={i === 0 ? '#38bdf8' : '#34d399'}
                          />
                        </g>
                      );
                    })}
                  </svg>
                  <div className="absolute bottom-1 right-2 text-[9px] text-slate-500 font-mono">
                    Green: Camera Path | Blue: Triangulated Points
                  </div>
                </div>
              </div>

              {/* Trajectory Keyframe Table */}
              <div className="space-y-1 pt-1 text-[10px]">
                <span className="text-slate-400">Tracked Keyframe Waypoints:</span>
                <div className="max-h-24 overflow-y-auto space-y-1 bg-slate-950 p-2 rounded border border-slate-800">
                  {seqResult.trajectory.map((kf, i) => (
                    <div key={i} className="flex justify-between text-slate-300">
                      <span className="text-emerald-400 font-bold">KF #{kf.frame_index}</span>
                      <span className="text-slate-400">
                        pos: [{kf.position.map((c) => c.toFixed(2)).join(', ')}]
                      </span>
                      <span className="text-slate-500">{kf.inliers_count} inliers</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
