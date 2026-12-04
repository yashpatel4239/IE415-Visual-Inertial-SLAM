import React, { useState, useEffect } from 'react';
import {
  Boxes,
  Compass,
  Play,
  RotateCcw,
  AlertTriangle,
  Info,
  Layers,
  Activity,
} from 'lucide-react';
import { apiClient, extractApiErrorMessage, JobStatusResponse } from '../../api/client';
import { RoomMapResult, EsEkfResult, RoomTrajectoryPoint } from '../../types/dataset';

interface RoomMapViewProps {
  selectedDatasetId: string | null;
}

export const RoomMapView: React.FC<RoomMapViewProps> = ({ selectedDatasetId }) => {
  const [mapResult, setMapResult] = useState<RoomMapResult | null>(null);
  const [esEkfResult, setEsEkfResult] = useState<EsEkfResult | null>(null);
  const [isLoadingMap, setIsLoadingMap] = useState<boolean>(false);
  const [isLoadingEkf, setIsLoadingEkf] = useState<boolean>(false);
  const [mapProgress, setMapProgress] = useState<JobStatusResponse<RoomMapResult> | null>(null);
  const [ekfProgress, setEkfProgress] = useState<JobStatusResponse<EsEkfResult> | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Playback and 3D camera orbit state
  const [currentFrameIdx, setCurrentFrameIdx] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [viewMode, setViewMode] = useState<'2d' | '3d'>('2d');
  const [yawDeg, setYawDeg] = useState<number>(35);
  const [pitchDeg, setPitchDeg] = useState<number>(28);
  const [isDragging3d, setIsDragging3d] = useState<boolean>(false);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [showEkfTrajectory, setShowEkfTrajectory] = useState<boolean>(true);
  const [showVisualTrajectory, setShowVisualTrajectory] = useState<boolean>(true);

  // Load existing results on dataset change (404 = not computed yet; non-404 errors are surfaced)
  useEffect(() => {
    if (!selectedDatasetId) return;
    setMapResult(null);
    setEsEkfResult(null);
    setMapProgress(null);
    setEkfProgress(null);
    setErrorMessage(null);
    setIsPlaying(false);
    setCurrentFrameIdx(0);

    let cancelled = false;

    apiClient
      .getRoomMap(selectedDatasetId)
      .then((res) => {
        if (!cancelled && res.dataset_id === selectedDatasetId) {
          setMapResult(res);
        }
      })
      .catch((err) => {
        if (cancelled) return;
        setMapResult(null);
        if (err?.response?.status !== 404) {
          setErrorMessage(extractApiErrorMessage(err, 'Failed to load cached room map.'));
        }
      });

    apiClient
      .getEsEkfResult(selectedDatasetId)
      .then((res) => {
        if (!cancelled && res.dataset_id === selectedDatasetId) {
          setEsEkfResult(res);
        }
      })
      .catch((err) => {
        if (cancelled) return;
        setEsEkfResult(null);
        if (err?.response?.status !== 404) {
          setErrorMessage(extractApiErrorMessage(err, 'Failed to load cached ES-EKF result.'));
        }
      });

    return () => {
      cancelled = true;
    };
  }, [selectedDatasetId]);

  // Playback timer
  useEffect(() => {
    if (!isPlaying || !mapResult || mapResult.trajectory.length === 0) return;
    const interval = setInterval(() => {
      setCurrentFrameIdx((prev) => {
        if (prev >= mapResult.trajectory.length - 1) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 50); // ~20 fps playback
    return () => clearInterval(interval);
  }, [isPlaying, mapResult]);

  const handleBuildMap = async () => {
    if (!selectedDatasetId) return;
    setIsLoadingMap(true);
    setMapProgress(null);
    setErrorMessage(null);
    try {
      const res = await apiClient.buildRoomMap(selectedDatasetId, 0.100, 0, (job) => {
        setMapProgress(job);
      });
      setMapResult(res);
      setCurrentFrameIdx(0);
    } catch (err: any) {
      setErrorMessage(extractApiErrorMessage(err, 'Failed to build room map.'));
    } finally {
      setIsLoadingMap(false);
      setMapProgress(null);
    }
  };

  const handleRunEkf = async () => {
    if (!selectedDatasetId) return;
    setIsLoadingEkf(true);
    setEkfProgress(null);
    setErrorMessage(null);
    try {
      const res = await apiClient.runEsEkf(selectedDatasetId, true, false, (job) => {
        setEkfProgress(job);
      });
      setEsEkfResult(res);
    } catch (err: any) {
      setErrorMessage(extractApiErrorMessage(err, 'Failed to execute ES-EKF.'));
    } finally {
      setIsLoadingEkf(false);
      setEkfProgress(null);
    }
  };

  if (!selectedDatasetId) {
    return (
      <div className="bg-slate-800/40 border border-slate-700/60 rounded-xl p-12 text-center text-slate-400">
        <Boxes className="w-12 h-12 mx-auto mb-4 text-slate-600" />
        <h3 className="text-lg font-medium text-slate-300 mb-1">No Dataset Selected</h3>
        <p className="text-sm">Please select a dataset from the Dataset Manager to view or build the room map.</p>
      </div>
    );
  }

  const currentTrajPoint: RoomTrajectoryPoint | undefined =
    mapResult?.trajectory && mapResult.trajectory.length > 0
      ? mapResult.trajectory[Math.min(currentFrameIdx, mapResult.trajectory.length - 1)]
      : undefined;

  // Project 3D world point [x, y, z] -> screen-space pre-scale (u, v) for either 2D top-down (X-Z) or 3D orbit
  // World frame {W} convention: +X right along marker, +Y vertical down (or up in IPPE), +Z depth out into room
  const yawRad = (yawDeg * Math.PI) / 180;
  const pitchRad = (pitchDeg * Math.PI) / 180;
  const cosY = Math.cos(yawRad);
  const sinY = Math.sin(yawRad);
  const cosP = Math.cos(pitchRad);
  const sinP = Math.sin(pitchRad);

  const projectPoint = (pt: [number, number, number] | number[]): [number, number] => {
    const x = pt[0] ?? 0;
    const y = pt[1] ?? 0;
    const z = pt[2] ?? 0;
    if (viewMode === '2d') {
      // 2D Top-Down Floorplan: horizontal X (right) vs Z (room depth out of wall)
      return [x, z];
    }
    // 3D Orbit View: rotate horizontal (x, z) by yaw around vertical Y, then tilt by pitch
    const xr = x * cosY - z * sinY;
    const zr = x * sinY + z * cosY;
    // Vertical coordinate in Marker-0 frame has -Y up (gravity downward along +Y or -Y); negate Y so room stands upright
    const vUp = -y;
    const u = xr;
    const v = vUp * cosP + zr * sinP;
    return [u, v];
  };

  // Compute auto-fit bounding box strictly from ALL markers, visual trajectory, and EKF trajectory
  const projXs: number[] = [];
  const projYs: number[] = [];

  const addProj = (pt: [number, number, number] | number[]) => {
    const [u, v] = projectPoint(pt);
    if (Number.isFinite(u) && Number.isFinite(v)) {
      projXs.push(u);
      projYs.push(v);
    }
  };

  addProj([0, 0, 0]);
  mapResult?.landmarks.forEach((lm) => {
    addProj(lm.position_world);
    lm.corner_positions_world?.forEach((c) => addProj(c));
  });
  if (showVisualTrajectory) {
    mapResult?.trajectory.forEach((pt) => addProj(pt.position_world));
  }
  if (showEkfTrajectory) {
    esEkfResult?.trajectory.forEach((st) => addProj(st.position));
  }

  const rawMinX = projXs.length > 0 ? Math.min(...projXs) : -1;
  const rawMaxX = projXs.length > 0 ? Math.max(...projXs) : 1;
  const rawMinY = projYs.length > 0 ? Math.min(...projYs) : -1;
  const rawMaxY = projYs.length > 0 ? Math.max(...projYs) : 1;

  const dataSpanX = Math.max(rawMaxX - rawMinX, 0.5);
  const dataSpanY = Math.max(rawMaxY - rawMinY, 0.5);
  const padX = Math.max(0.25, dataSpanX * 0.14);
  const padY = Math.max(0.25, dataSpanY * 0.14);

  const minX = rawMinX - padX;
  const maxX = rawMaxX + padX;
  const minY = rawMinY - padY;
  const maxY = rawMaxY + padY;
  const spanX = Math.max(maxX - minX, 1.0);
  const spanY = Math.max(maxY - minY, 1.0);

  // SVG dimensions
  const svgWidth = 760;
  const svgHeight = 480;
  const margin = 44;
  const scaleX = (svgWidth - margin * 2) / spanX;
  const scaleY = (svgHeight - margin * 2) / spanY;
  const scale = Math.min(scaleX, scaleY);

  const offsetX = (svgWidth - spanX * scale) / 2;
  const offsetY = (svgHeight - spanY * scale) / 2;

  const toSvg = (pt: [number, number, number] | number[]): [number, number] => {
    const [u, v] = projectPoint(pt);
    const sx = offsetX + (u - minX) * scale;
    const sy = svgHeight - offsetY - (v - minY) * scale;
    return [sx, sy];
  };

  // Floor reference plane elevation for 3D drop stems
  const floorY =
    mapResult?.landmarks && mapResult.landmarks.length > 0
      ? Math.max(...mapResult.landmarks.map((l) => l.position_world[1])) + 0.4
      : 0.4;

  return (
    <div className="space-y-6">
      {/* Top Banner & Control Actions */}
      <div className="bg-slate-800/80 border border-slate-700/70 rounded-xl p-5 flex flex-wrap items-center justify-between gap-4 shadow-sm">
        <div>
          <div className="flex items-center space-x-2">
            <Boxes className="w-5 h-5 text-sky-400" />
            <h2 className="text-lg font-semibold text-slate-100">3D Room Mapping & Visual-Inertial SLAM</h2>
            <span className="px-2 py-0.5 rounded text-xs font-mono bg-sky-500/10 text-sky-400 border border-sky-500/20">
              Phase 4B / M5
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Anchored metric world frame with multi-marker chordal SE(3) averaging & high-rate ES-EKF fusion.
          </p>
        </div>

        <div className="flex items-center space-x-3">
          <button
            onClick={handleBuildMap}
            disabled={isLoadingMap || isLoadingEkf}
            className="flex items-center space-x-2 px-4 py-2 bg-sky-600 hover:bg-sky-500 disabled:bg-slate-700 text-white rounded-lg text-xs font-medium transition shadow-sm"
          >
            <Boxes className={`w-4 h-4 ${isLoadingMap ? 'animate-spin' : ''}`} />
            <span>
              {isLoadingMap
                ? `Constructing Map (${mapProgress?.progress_pct ?? 0}%)...`
                : 'Build / Refresh Room Map'}
            </span>
          </button>

          <button
            onClick={handleRunEkf}
            disabled={isLoadingEkf || isLoadingMap}
            className="flex items-center space-x-2 px-4 py-2 bg-emerald-600 hover:bg-emerald-500 disabled:bg-slate-700 text-white rounded-lg text-xs font-medium transition shadow-sm"
          >
            <Activity className={`w-4 h-4 ${isLoadingEkf ? 'animate-spin' : ''}`} />
            <span>
              {isLoadingEkf
                ? `Fusing ES-EKF (${ekfProgress?.progress_pct ?? 0}%)...`
                : 'Run ES-EKF Fusion'}
            </span>
          </button>
        </div>
      </div>

      {(isLoadingMap || isLoadingEkf) && (
        <div className="p-4 bg-sky-500/10 border border-sky-500/30 rounded-xl space-y-2">
          <div className="flex items-center justify-between text-xs text-sky-300">
            <span className="font-medium">
              {isLoadingMap
                ? mapProgress?.message || 'Constructing metric room map...'
                : ekfProgress?.message || 'Running 15-state ES-EKF fusion...'}
            </span>
            <span className="font-mono font-semibold">
              {isLoadingMap ? mapProgress?.progress_pct ?? 0 : ekfProgress?.progress_pct ?? 0}%
            </span>
          </div>
          <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">
            <div
              className="h-full bg-sky-500 transition-all duration-300"
              style={{
                width: `${isLoadingMap ? mapProgress?.progress_pct ?? 5 : ekfProgress?.progress_pct ?? 5}%`,
              }}
            />
          </div>
        </div>
      )}

      {errorMessage && (
        <div className="p-4 bg-rose-500/10 border border-rose-500/30 rounded-xl text-xs text-rose-400 flex items-start space-x-2">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{errorMessage}</span>
        </div>
      )}

      {/* Metrics Row */}
      <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-6 gap-3">
        <div className="bg-slate-800/50 border border-slate-700/50 rounded-lg p-3">
          <div className="text-[11px] text-slate-400">Landmarks Mapped</div>
          <div className="text-lg font-bold text-sky-400 mt-0.5 font-mono">
            {mapResult ? mapResult.landmarks_count : '—'}
          </div>
          <div className="text-[10px] text-slate-500">
            {mapResult?.primary_anchor_marker_id !== undefined ? `Anchor: ID ${mapResult.primary_anchor_marker_id}` : 'None'}
          </div>
        </div>

        <div className="bg-slate-800/50 border border-slate-700/50 rounded-lg p-3">
          <div className="text-[11px] text-slate-400">Visual Trajectory</div>
          <div className="text-lg font-bold text-slate-200 mt-0.5 font-mono">
            {mapResult ? `${mapResult.trajectory_points_count} pts` : '—'}
          </div>
          <div className="text-[10px] text-slate-500">
            {mapResult ? `${mapResult.frames_with_detections} detected` : '—'}
          </div>
        </div>

        <div className="bg-slate-800/50 border border-slate-700/50 rounded-lg p-3">
          <div className="text-[11px] text-slate-400">Mean Reprojection</div>
          <div className="text-lg font-bold text-emerald-400 mt-0.5 font-mono">
            {mapResult ? `${mapResult.mean_trajectory_reprojection_rmse.toFixed(2)} px` : '—'}
          </div>
          <div className="text-[10px] text-slate-500">Threshold: &lt; 3.0 px</div>
        </div>

        <div className="bg-slate-800/50 border border-slate-700/50 rounded-lg p-3">
          <div className="text-[11px] text-slate-400">ES-EKF States</div>
          <div className="text-lg font-bold text-amber-400 mt-0.5 font-mono">
            {esEkfResult ? `${esEkfResult.total_states} states` : '—'}
          </div>
          <div className="text-[10px] text-slate-500">
            {esEkfResult ? `${esEkfResult.aruco_updates_count} fused` : 'Awaiting run'}
          </div>
        </div>

        <div className="bg-slate-800/50 border border-slate-700/50 rounded-lg p-3">
          <div className="text-[11px] text-slate-400">Extrinsic R_cb</div>
          <div className="text-xs font-semibold text-amber-300 mt-1 font-mono">
            PENDING_REVIEW
          </div>
          <div className="text-[10px] text-slate-500">Single-axis excitation</div>
        </div>

        <div className="bg-slate-800/50 border border-slate-700/50 rounded-lg p-3">
          <div className="text-[11px] text-slate-400">Lever Arm t_cb</div>
          <div className="text-xs font-semibold text-slate-300 mt-1 font-mono">
            UNESTIMATED
          </div>
          <div className="text-[10px] text-slate-500">Uncalibrated metric</div>
        </div>
      </div>

      {/* Main Map Viewer & Control Panel */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left 2 Cols: 2D/3D Map Canvas */}
        <div className="lg:col-span-2 bg-slate-800/60 border border-slate-700/60 rounded-xl p-4 flex flex-col">
          <div className="flex items-center justify-between border-b border-slate-700/50 pb-3 mb-3">
            <div className="flex items-center space-x-3">
              <span className="text-xs font-medium text-slate-300">Room Map View</span>
              <div className="flex items-center bg-slate-900 rounded-lg p-0.5 border border-slate-700/50">
                <button
                  onClick={() => setViewMode('2d')}
                  className={`px-2.5 py-1 text-xs rounded-md font-medium transition ${
                    viewMode === '2d' ? 'bg-sky-500 text-white' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  2D Top-Down Floorplan
                </button>
                <button
                  onClick={() => setViewMode('3d')}
                  className={`px-2.5 py-1 text-xs rounded-md font-medium transition ${
                    viewMode === '3d' ? 'bg-sky-500 text-white' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  3D Elevation Map
                </button>
              </div>
            </div>

            <div className="flex items-center space-x-3 text-xs">
              <label className="flex items-center space-x-1.5 cursor-pointer text-slate-300">
                <input
                  type="checkbox"
                  checked={showVisualTrajectory}
                  onChange={(e) => setShowVisualTrajectory(e.target.checked)}
                  className="rounded bg-slate-900 border-slate-700 text-sky-500 focus:ring-0"
                />
                <span className="flex items-center space-x-1">
                  <span className="w-2.5 h-2.5 rounded-full bg-sky-400 inline-block" />
                  <span>ArUco PnP Path</span>
                </span>
              </label>

              {esEkfResult && (
                <label className="flex items-center space-x-1.5 cursor-pointer text-slate-300">
                  <input
                    type="checkbox"
                    checked={showEkfTrajectory}
                    onChange={(e) => setShowEkfTrajectory(e.target.checked)}
                    className="rounded bg-slate-900 border-slate-700 text-emerald-500 focus:ring-0"
                  />
                  <span className="flex items-center space-x-1">
                    <span className="w-2.5 h-2.5 rounded-full bg-emerald-400 inline-block" />
                    <span>ES-EKF Fused Path</span>
                  </span>
                </label>
              )}
            </div>
          </div>

          {/* SVG Map Canvas */}
          <div
            className={`relative flex-1 bg-slate-950 rounded-lg border border-slate-800/80 overflow-hidden flex items-center justify-center min-h-[440px] ${
              viewMode === '3d' ? 'cursor-grab active:cursor-grabbing select-none' : ''
            }`}
            onMouseDown={(e) => {
              if (viewMode !== '3d') return;
              setIsDragging3d(true);
              setDragStart({ x: e.clientX, y: e.clientY });
            }}
            onMouseMove={(e) => {
              if (!isDragging3d || !dragStart || viewMode !== '3d') return;
              const dx = e.clientX - dragStart.x;
              const dy = e.clientY - dragStart.y;
              setYawDeg((prev) => prev + dx * 0.4);
              setPitchDeg((prev) => Math.max(5, Math.min(85, prev + dy * 0.4)));
              setDragStart({ x: e.clientX, y: e.clientY });
            }}
            onMouseUp={() => {
              setIsDragging3d(false);
              setDragStart(null);
            }}
            onMouseLeave={() => {
              setIsDragging3d(false);
              setDragStart(null);
            }}
          >
            {!mapResult && (
              <div className="text-center text-slate-500 p-8">
                <Boxes className="w-10 h-10 mx-auto mb-2 text-slate-700" />
                <p className="text-xs">Click "Build / Refresh Room Map" above to generate the floorplan map.</p>
              </div>
            )}

            {mapResult && (
              <svg width="100%" height="100%" viewBox={`0 0 ${svgWidth} ${svgHeight}`} className="w-full h-full">
                {/* Background Grid */}
                <defs>
                  <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
                    <path d="M 40 0 L 0 0 0 40" fill="none" stroke="#1e293b" strokeWidth="0.8" />
                  </pattern>
                </defs>
                <rect width="100%" height="100%" fill="url(#grid)" />

                {/* 3D Reference Floor Grid at floorY */}
                {viewMode === '3d' && (() => {
                  const gridLines: React.ReactNode[] = [];
                  const gxMin = Math.floor(
                    Math.min(0, ...(mapResult.landmarks.map((l) => l.position_world[0])), ...(mapResult.trajectory.map((t) => t.position_world[0])))
                  ) - 1;
                  const gxMax = Math.ceil(
                    Math.max(1, ...(mapResult.landmarks.map((l) => l.position_world[0])), ...(mapResult.trajectory.map((t) => t.position_world[0])))
                  ) + 1;
                  const gzMin = Math.floor(
                    Math.min(0, ...(mapResult.landmarks.map((l) => l.position_world[2])), ...(mapResult.trajectory.map((t) => t.position_world[2])))
                  ) - 1;
                  const gzMax = Math.ceil(
                    Math.max(1, ...(mapResult.landmarks.map((l) => l.position_world[2])), ...(mapResult.trajectory.map((t) => t.position_world[2])))
                  ) + 1;

                  for (let gx = gxMin; gx <= gxMax; gx += 1) {
                    const [x1, y1] = toSvg([gx, floorY, gzMin]);
                    const [x2, y2] = toSvg([gx, floorY, gzMax]);
                    gridLines.push(
                      <line key={`gx-${gx}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#1e293b" strokeWidth="1" opacity="0.7" />
                    );
                  }
                  for (let gz = gzMin; gz <= gzMax; gz += 1) {
                    const [x1, y1] = toSvg([gxMin, floorY, gz]);
                    const [x2, y2] = toSvg([gxMax, floorY, gz]);
                    gridLines.push(
                      <line key={`gz-${gz}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#1e293b" strokeWidth="1" opacity="0.7" />
                    );
                  }
                  return <g>{gridLines}</g>;
                })()}

                {/* World Frame Origin Axes (Anchor Marker) */}
                {(() => {
                  const [ox, oy] = toSvg([0, 0, 0]);
                  const [xx, xy] = toSvg([0.5, 0, 0]);
                  const [yx, yy] = toSvg([0, 0.5, 0]);
                  const [zx, zy] = toSvg([0, 0, 0.5]);
                  return (
                    <g>
                      <line x1={ox} y1={oy} x2={xx} y2={xy} stroke="#ef4444" strokeWidth="2.5" />
                      <text x={xx + 4} y={xy + 4} fill="#ef4444" fontSize="10" fontFamily="monospace">
                        +X
                      </text>
                      {viewMode === '3d' && (
                        <>
                          <line x1={ox} y1={oy} x2={yx} y2={yy} stroke="#10b981" strokeWidth="2.5" />
                          <text x={yx + 4} y={yy + 4} fill="#10b981" fontSize="10" fontFamily="monospace">
                            +Y
                          </text>
                        </>
                      )}
                      <line x1={ox} y1={oy} x2={zx} y2={zy} stroke="#38bdf8" strokeWidth="2.5" />
                      <text x={zx + 4} y={zy - 4} fill="#38bdf8" fontSize="10" fontFamily="monospace">
                        +Z
                      </text>
                    </g>
                  );
                })()}

                {/* ES-EKF Fused Trajectory (Green Polyline) */}
                {showEkfTrajectory && esEkfResult && esEkfResult.trajectory.length > 1 && (
                  <polyline
                    fill="none"
                    stroke="#10b981"
                    strokeWidth="2"
                    strokeDasharray="5 3"
                    opacity="0.85"
                    points={esEkfResult.trajectory
                      .map((st) => {
                        const [sx, sy] = toSvg(st.position);
                        return `${sx.toFixed(1)},${sy.toFixed(1)}`;
                      })
                      .join(' ')}
                  />
                )}

                {/* ArUco Visual Trajectory (Sky Blue Polyline + Start/End Markers) */}
                {showVisualTrajectory && mapResult.trajectory.length > 0 && (
                  <g>
                    {mapResult.trajectory.length > 1 && (
                      <polyline
                        fill="none"
                        stroke="#38bdf8"
                        strokeWidth="2.6"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        opacity="0.95"
                        points={mapResult.trajectory
                          .map((pt) => {
                            const [sx, sy] = toSvg(pt.position_world);
                            return `${sx.toFixed(1)},${sy.toFixed(1)}`;
                          })
                          .join(' ')}
                      />
                    )}
                    {/* Start / End dots */}
                    {(() => {
                      const [sx, sy] = toSvg(mapResult.trajectory[0].position_world);
                      const [ex, ey] = toSvg(mapResult.trajectory[mapResult.trajectory.length - 1].position_world);
                      return (
                        <>
                          <circle cx={sx} cy={sy} r="4.5" fill="#22c55e" stroke="#ffffff" strokeWidth="1.2" />
                          <circle cx={ex} cy={ey} r="4.5" fill="#f43f5e" stroke="#ffffff" strokeWidth="1.2" />
                        </>
                      );
                    })()}
                  </g>
                )}

                {/* Room Landmarks (ArUco Markers) */}
                {mapResult.landmarks.map((lm) => {
                  const [x, y] = toSvg(lm.position_world);
                  const [fx, fy] = toSvg([lm.position_world[0], floorY, lm.position_world[2]]);
                  const isAnchor = lm.is_primary_anchor;

                  return (
                    <g key={lm.marker_id}>
                      {/* 3D Vertical Drop Stem to Floor Plane */}
                      {viewMode === '3d' && (
                        <>
                          <line x1={x} y1={y} x2={fx} y2={fy} stroke="#475569" strokeWidth="1.2" strokeDasharray="2 2" />
                          <circle cx={fx} cy={fy} r="2.5" fill="#475569" />
                        </>
                      )}
                      <g transform={`translate(${x}, ${y})`}>
                        {/* Marker Square */}
                        <rect
                          x="-13"
                          y="-13"
                          width="26"
                          height="26"
                          fill={isAnchor ? '#0284c7' : '#047857'}
                          stroke="#f8fafc"
                          strokeWidth="1.5"
                          rx="3"
                        />
                        {/* Marker ID Text */}
                        <text
                          x="0"
                          y="4"
                          fill="#ffffff"
                          fontSize="11"
                          fontWeight="bold"
                          textAnchor="middle"
                          fontFamily="monospace"
                        >
                          {lm.marker_id}
                        </text>
                        {/* Label */}
                        <text
                          x="0"
                          y="24"
                          fill="#94a3b8"
                          fontSize="9"
                          textAnchor="middle"
                          fontFamily="monospace"
                        >
                          {isAnchor
                            ? 'ANCHOR (0,0,0)'
                            : `[${lm.position_world[0].toFixed(1)}, ${lm.position_world[2].toFixed(1)}]m`}
                        </text>
                      </g>
                    </g>
                  );
                })}

                {/* Current Camera Frustum & Position Indicator */}
                {currentTrajPoint && (() => {
                  const [cx, cy] = toSvg(currentTrajPoint.position_world);
                  // Compute projected camera forward vector (+Z_cam in world coordinates)
                  const [qw, qx, qy, qz] = currentTrajPoint.orientation_quat_wxyz;
                  const fwx = 2 * (qx * qz + qw * qy);
                  const fwy = 2 * (qy * qz - qw * qx);
                  const fwz = 1 - 2 * (qx * qx + qy * qy);
                  const [tx, ty] = toSvg([
                    currentTrajPoint.position_world[0] + fwx * 0.35,
                    currentTrajPoint.position_world[1] + fwy * 0.35,
                    currentTrajPoint.position_world[2] + fwz * 0.35,
                  ]);
                  const angleDeg = (Math.atan2(ty - cy, tx - cx) * 180) / Math.PI + 90;

                  return (
                    <g transform={`translate(${cx}, ${cy})`}>
                      <circle r="12" fill="none" stroke="#f59e0b" strokeWidth="1.5" opacity="0.6" className="animate-ping" />
                      <circle r="5" fill="#f59e0b" stroke="#ffffff" strokeWidth="1.5" />
                      <polygon
                        points="0,0 -11,-20 11,-20"
                        fill="#f59e0b"
                        opacity="0.4"
                        transform={`rotate(${angleDeg})`}
                      />
                    </g>
                  );
                })()}
              </svg>
            )}

            {/* Coordinate Frame Overlay Pill */}
            <div className="absolute top-3 left-3 bg-slate-900/90 border border-slate-800 rounded-lg px-3 py-1.5 text-[10px] text-slate-300 font-mono shadow-sm">
              <span className="text-slate-500">{viewMode === '2d' ? 'Top-Down (X-Z): ' : '3D Orbit (X-Y-Z): '}</span>
              <span className="text-sky-400 font-semibold">
                {mapResult?.world_frame_definition || 'Uninitialized'}
              </span>
            </div>

            {viewMode === '3d' && (
              <div className="absolute top-3 right-3 flex items-center space-x-2 bg-slate-900/90 border border-slate-800 rounded-lg px-2.5 py-1 text-[10px] text-slate-300 font-mono">
                <span>Drag to rotate ({Math.round(yawDeg)}° / {Math.round(pitchDeg)}°)</span>
                <button
                  onClick={() => {
                    setYawDeg(35);
                    setPitchDeg(28);
                  }}
                  className="px-1.5 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-sky-400"
                >
                  Reset
                </button>
              </div>
            )}
          </div>

          {/* Trajectory Playback Timeline Slider */}
          {mapResult && mapResult.trajectory.length > 0 && (
            <div className="mt-4 pt-3 border-t border-slate-700/50 flex items-center space-x-3">
              <button
                onClick={() => setIsPlaying(!isPlaying)}
                className="p-2 rounded-lg bg-sky-600 hover:bg-sky-500 text-white transition shrink-0"
              >
                <Play className={`w-3.5 h-3.5 ${isPlaying ? 'fill-current' : ''}`} />
              </button>

              <button
                onClick={() => {
                  setIsPlaying(false);
                  setCurrentFrameIdx(0);
                }}
                className="p-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition shrink-0"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>

              <input
                type="range"
                min="0"
                max={mapResult.trajectory.length - 1}
                value={currentFrameIdx}
                onChange={(e) => {
                  setIsPlaying(false);
                  setCurrentFrameIdx(parseInt(e.target.value));
                }}
                className="flex-1 accent-sky-500 h-1.5 bg-slate-700 rounded-lg cursor-pointer"
              />

              <span className="text-xs text-slate-400 font-mono shrink-0 w-28 text-right">
                Frame {currentTrajPoint?.frame_index ?? 0} / {mapResult.trajectory.length}
              </span>
            </div>
          )}
        </div>

        {/* Right Col: Landmark Details & Live Telemetry */}
        <div className="space-y-4">
          {/* Live Camera Pose Telemetry Card */}
          <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-4">
            <div className="flex items-center space-x-2 border-b border-slate-700/50 pb-2 mb-3">
              <Compass className="w-4 h-4 text-amber-400" />
              <h3 className="text-xs font-semibold text-slate-200">Current Camera Pose Telemetry</h3>
            </div>

            {currentTrajPoint ? (
              <div className="space-y-2.5 text-xs font-mono">
                <div>
                  <span className="text-slate-400">Position [X, Y, Z]:</span>
                  <div className="text-slate-100 font-bold bg-slate-900/80 px-2.5 py-1.5 rounded mt-0.5 border border-slate-800">
                    X: {currentTrajPoint.position_world[0].toFixed(3)} m | Y:{' '}
                    {currentTrajPoint.position_world[1].toFixed(3)} m | Z:{' '}
                    {currentTrajPoint.position_world[2].toFixed(3)} m
                  </div>
                </div>

                <div>
                  <span className="text-slate-400">Orientation [Roll, Pitch, Yaw]:</span>
                  <div className="text-slate-100 bg-slate-900/80 px-2.5 py-1.5 rounded mt-0.5 border border-slate-800">
                    R: {currentTrajPoint.orientation_euler_deg[0].toFixed(1)}° | P:{' '}
                    {currentTrajPoint.orientation_euler_deg[1].toFixed(1)}° | Y:{' '}
                    {currentTrajPoint.orientation_euler_deg[2].toFixed(1)}°
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2 pt-1">
                  <div className="bg-slate-900/50 p-2 rounded border border-slate-800">
                    <span className="text-[10px] text-slate-500">Reprojection RMSE</span>
                    <div className="text-emerald-400 font-bold mt-0.5">
                      {currentTrajPoint.reprojection_rmse_px.toFixed(2)} px
                    </div>
                  </div>
                  <div className="bg-slate-900/50 p-2 rounded border border-slate-800">
                    <span className="text-[10px] text-slate-500">Observed Markers</span>
                    <div className="text-sky-400 font-bold mt-0.5">
                      {currentTrajPoint.observed_marker_ids.join(', ') || 'None'}
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <div className="text-xs text-slate-500 py-4 text-center">
                Awaiting map generation to stream telemetry.
              </div>
            )}
          </div>

          {/* Resolved Landmarks Table Card */}
          <div className="bg-slate-800/60 border border-slate-700/60 rounded-xl p-4">
            <div className="flex items-center justify-between border-b border-slate-700/50 pb-2 mb-3">
              <div className="flex items-center space-x-2">
                <Layers className="w-4 h-4 text-sky-400" />
                <h3 className="text-xs font-semibold text-slate-200">Resolved Room Landmarks</h3>
              </div>
              <span className="text-[10px] font-mono text-slate-400">
                {mapResult?.landmarks_count || 0} active
              </span>
            </div>

            <div className="space-y-2 max-h-[190px] overflow-y-auto pr-1">
              {mapResult?.landmarks && mapResult.landmarks.length > 0 ? (
                mapResult.landmarks.map((lm) => (
                  <div
                    key={lm.marker_id}
                    className="p-2.5 bg-slate-900/80 rounded-lg border border-slate-800 text-xs font-mono flex items-center justify-between"
                  >
                    <div>
                      <div className="flex items-center space-x-2">
                        <span className="px-1.5 py-0.5 rounded bg-sky-500/20 text-sky-300 font-bold text-[10px]">
                          ID {lm.marker_id}
                        </span>
                        {lm.is_primary_anchor && (
                          <span className="px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 text-[10px]">
                            WORLD ORIGIN
                          </span>
                        )}
                      </div>
                      <div className="text-[11px] text-slate-300 mt-1">
                        [{lm.position_world[0].toFixed(2)}, {lm.position_world[1].toFixed(2)}, {lm.position_world[2].toFixed(2)}] m
                      </div>
                    </div>
                    <div className="text-right">
                      <div className="text-[11px] text-slate-400">{lm.observation_count} obs</div>
                      <div className="text-[10px] text-emerald-400">{lm.mean_reprojection_rmse_px.toFixed(2)} px</div>
                    </div>
                  </div>
                ))
              ) : (
                <div className="text-xs text-slate-500 py-3 text-center">No landmarks mapped yet.</div>
              )}
            </div>
          </div>

          {/* Technical Disclosures & Physical Recording Advice Card */}
          <div className="bg-slate-800/40 border border-slate-700/40 rounded-xl p-3.5 text-xs text-slate-400 space-y-2">
            <div className="flex items-center space-x-1.5 text-amber-400 font-medium">
              <Info className="w-3.5 h-3.5 shrink-0" />
              <span>Multi-Marker SLAM Physical Requirements</span>
            </div>
            <p className="text-[11px] leading-relaxed">
              {mapResult && mapResult.landmarks_count > 1 ? (
                <>
                  Active map resolved <strong className="text-emerald-300">{mapResult.landmarks_count} landmarks</strong>{' '}
                  anchored to Marker ID <strong className="text-slate-200">{mapResult.primary_anchor_marker_id}</strong>{' '}
                  across {mapResult.trajectory_points_count} tracked camera poses.
                </>
              ) : (
                <>
                  Active dataset resolved{' '}
                  <strong className="text-slate-200">
                    {mapResult ? `${mapResult.landmarks_count} landmark (ID ${mapResult.primary_anchor_marker_id})` : 'no landmarks'}
                  </strong>
                  . To establish a complete 6–10 marker room map, mount markers 0–9 across room walls and walk a closed loop.
                </>
              )}
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
