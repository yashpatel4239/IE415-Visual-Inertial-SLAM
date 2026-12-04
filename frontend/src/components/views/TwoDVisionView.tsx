import React, { useState, useEffect } from 'react';
import { apiClient } from '../../api/client';
import { FramePerceptionResult, CalibrationProfile } from '../../types/dataset';
import {
  Eye,
  Ruler,
  AlertTriangle,
  Layers,
  Compass,
  ChevronLeft,
  ChevronRight,
  RefreshCw,
  Route,
} from 'lucide-react';
import { VisualOdometryPanel } from './VisualOdometryPanel';

interface TwoDVisionViewProps {
  selectedDatasetId: string | null;
  totalFrames: number;
}

export const TwoDVisionView: React.FC<TwoDVisionViewProps> = ({ selectedDatasetId, totalFrames }) => {
  const [frameIndex, setFrameIndex] = useState(0);
  const [markerSizeM, setMarkerSizeM] = useState<number | undefined>(undefined);
  const [drawFeatures, setDrawFeatures] = useState(true);
  const [drawMarkers, setDrawMarkers] = useState(true);
  const [perception, setPerception] = useState<FramePerceptionResult | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [activeCalib, setActiveCalib] = useState<CalibrationProfile | null>(null);
  const [activeSubTab, setActiveSubTab] = useState<'perception' | 'vo'>('perception');

  const fetchPerceptionData = async (idx: number) => {
    if (!selectedDatasetId) return;
    setIsLoading(true);
    try {
      const data = await apiClient.processFramePerception(selectedDatasetId, idx, markerSizeM);
      setPerception(data);
    } catch (e) {
      console.error('Failed to run frame perception', e);
      setPerception(null);
    } finally {
      setIsLoading(false);
    }
  };

  const loadCalibration = async () => {
    const calib = await apiClient.getActiveCalibration();
    setActiveCalib(calib);
  };

  useEffect(() => {
    loadCalibration();
  }, []);

  useEffect(() => {
    if (selectedDatasetId) {
      fetchPerceptionData(frameIndex);
    }
  }, [selectedDatasetId, frameIndex, markerSizeM]);

  const maxFrame = Math.max(0, totalFrames > 0 ? totalFrames - 1 : 100);

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Sub-navigation Switcher: 2D Perception vs Monocular VO Baseline */}
      <div className="flex items-center space-x-2 bg-slate-900/90 p-1.5 rounded-xl border border-slate-800 w-fit">
        <button
          onClick={() => setActiveSubTab('perception')}
          className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-xs font-semibold transition ${
            activeSubTab === 'perception'
              ? 'bg-sky-500 text-slate-950 shadow-md shadow-sky-500/20'
              : 'text-slate-400 hover:text-white hover:bg-slate-800/60'
          }`}
        >
          <Eye className="w-4 h-4" />
          <span>2D Perception & ArUco</span>
          <span className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${activeSubTab === 'perception' ? 'bg-sky-600 text-white' : 'bg-slate-800 text-slate-400'}`}>
            Phase 2
          </span>
        </button>

        <button
          onClick={() => setActiveSubTab('vo')}
          className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-xs font-semibold transition ${
            activeSubTab === 'vo'
              ? 'bg-emerald-500 text-slate-950 shadow-md shadow-emerald-500/20'
              : 'text-slate-400 hover:text-white hover:bg-slate-800/60'
          }`}
        >
          <Route className="w-4 h-4" />
          <span>Visual Odometry Baseline</span>
          <span className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${activeSubTab === 'vo' ? 'bg-emerald-600 text-white' : 'bg-slate-800 text-slate-400'}`}>
            Phase 3B
          </span>
        </button>
      </div>

      {activeSubTab === 'vo' ? (
        <VisualOdometryPanel
          selectedDatasetId={selectedDatasetId}
          totalFrames={totalFrames}
        />
      ) : (
        <>
      {/* Top Controls Bar */}
      <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-center space-x-3">
            <div className="p-2 bg-sky-500/10 rounded-lg text-sky-400 border border-sky-500/20">
              <Eye className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white flex items-center space-x-2">
                <span>2D Visual Perception & Tracking Viewer</span>
                {isLoading && <RefreshCw className="w-3.5 h-3.5 text-sky-400 animate-spin" />}
                {perception && (
                  <span className="text-[11px] px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-sky-300 font-mono">
                    {perception.resolution[0]}×{perception.resolution[1]} px
                  </span>
                )}
              </h3>
              <p className="text-xs text-slate-400">
                ArUco 4x4 fiducial detection • Metric pose projection • KLT forward-backward optical flow
              </p>
            </div>
          </div>

          {/* Marker Size Input (Calipers Requirement) */}
          <div className="flex items-center space-x-3 bg-slate-900/80 p-2.5 rounded-lg border border-slate-700/80">
            <Ruler className="w-4 h-4 text-amber-400 shrink-0" />
            <div className="text-xs space-y-0.5">
              <span className="text-slate-400 text-[10px] uppercase font-mono block">
                Measured Marker Side Length (m):
              </span>
              <div className="flex items-center space-x-1.5">
                <input
                  type="number"
                  step="0.005"
                  min="0.01"
                  max="1.0"
                  placeholder="e.g. 0.080"
                  value={markerSizeM ?? ''}
                  onChange={(e) => {
                    const val = parseFloat(e.target.value);
                    setMarkerSizeM(!isNaN(val) && val > 0 ? val : undefined);
                  }}
                  className="w-24 px-2 py-1 bg-slate-800 border border-slate-600 rounded text-white text-xs font-mono focus:outline-none focus:border-sky-400"
                />
                <span className="text-slate-400 text-[11px]">meters</span>
              </div>
            </div>
          </div>
        </div>

        {/* Timeline Scrubber & Layer Toggles */}
        <div className="pt-3 border-t border-slate-700/60 flex flex-col md:flex-row md:items-center justify-between gap-4 text-xs font-mono">
          {/* Frame Stepper */}
          <div className="flex items-center space-x-3">
            <button
              onClick={() => setFrameIndex((prev) => Math.max(0, prev - 1))}
              disabled={frameIndex <= 0}
              className="p-1.5 bg-slate-700 hover:bg-slate-600 disabled:opacity-40 rounded text-slate-200 transition"
              title="Previous frame"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>

            <span className="text-slate-300 font-semibold w-24 text-center">
              Frame {frameIndex} / {maxFrame}
            </span>

            <button
              onClick={() => setFrameIndex((prev) => Math.min(maxFrame, prev + 1))}
              disabled={frameIndex >= maxFrame}
              className="p-1.5 bg-slate-700 hover:bg-slate-600 disabled:opacity-40 rounded text-slate-200 transition"
              title="Next frame"
            >
              <ChevronRight className="w-4 h-4" />
            </button>

            <input
              type="range"
              min={0}
              max={maxFrame}
              value={frameIndex}
              onChange={(e) => setFrameIndex(parseInt(e.target.value) || 0)}
              className="w-48 md:w-64 accent-sky-400 cursor-pointer"
            />
          </div>

          {/* Overlays Toggle */}
          <div className="flex items-center space-x-4">
            <label className="flex items-center space-x-2 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={drawMarkers}
                onChange={(e) => setDrawMarkers(e.target.checked)}
                className="rounded accent-sky-400"
              />
              <span>ArUco Outlines & Axes</span>
            </label>

            <label className="flex items-center space-x-2 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={drawFeatures}
                onChange={(e) => setDrawFeatures(e.target.checked)}
                className="rounded accent-yellow-400"
              />
              <span>KLT Optical Flow Vectors</span>
            </label>
          </div>
        </div>
      </div>

      {/* Main Canvas / Image Inspection View */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column: Visual Viewport */}
        <div className="lg:col-span-8 bg-slate-900 border border-slate-700/80 rounded-xl overflow-hidden shadow-2xl relative aspect-[4/3] flex items-center justify-center">
          {selectedDatasetId ? (
            <img
              src={apiClient.getAnnotatedFrameUrl(
                selectedDatasetId,
                frameIndex,
                markerSizeM,
                drawFeatures,
                drawMarkers
              )}
              alt={`Perception frame ${frameIndex}`}
              className="w-full h-full object-contain"
            />
          ) : (
            <div className="text-center p-8 text-slate-500 font-mono text-xs space-y-2">
              <AlertTriangle className="w-8 h-8 text-amber-400 mx-auto" />
              <p>Select a session dataset in Dataset Manager to inspect 2D perception frames.</p>
            </div>
          )}

          {/* Scale Ambiguity & Calib Floating Chips */}
          <div className="absolute bottom-3 left-3 flex flex-wrap gap-2 text-[10px] font-mono">
            {markerSizeM && activeCalib ? (
              <span className="px-2 py-1 rounded bg-emerald-500/90 text-white font-bold backdrop-blur">
                METRIC_ANCHORED (Marker size: {markerSizeM}m)
              </span>
            ) : (
              <span className="px-2 py-1 rounded bg-amber-500/90 text-black font-bold backdrop-blur">
                UNSCALED_NO_CALIBRATION (Measure marker with calipers to anchor scale)
              </span>
            )}

            <span className="px-2 py-1 rounded bg-slate-800/90 text-slate-200 border border-slate-600 backdrop-blur">
              VO Features: UNSCALED_RELATIVE
            </span>
          </div>
        </div>

        {/* Right Column: Perception Diagnostics Panel */}
        <div className="lg:col-span-4 space-y-5">
          {/* ArUco Detections Card */}
          <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between text-xs font-mono">
              <span className="font-bold text-emerald-400 uppercase tracking-wider flex items-center space-x-1.5">
                <Compass className="w-4 h-4" />
                <span>Detected ArUco Markers ({perception?.markers_detected.length || 0})</span>
              </span>
              <span className="text-slate-500">DICT_4X4_50</span>
            </div>

            {perception && perception.markers_detected.length > 0 ? (
              <div className="space-y-2.5">
                {perception.markers_detected.map((m) => (
                  <div
                    key={m.marker_id}
                    className="p-3 bg-slate-900/80 border border-slate-800 rounded-lg font-mono text-xs space-y-1.5"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-bold text-white px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300">
                        Marker ID #{m.marker_id}
                      </span>
                      <span
                        className={`text-[10px] px-1.5 py-0.5 rounded ${
                          m.scale_status === 'METRIC_ANCHORED'
                            ? 'bg-emerald-500/20 text-emerald-300'
                            : 'bg-amber-500/20 text-amber-300'
                        }`}
                      >
                        {m.scale_status}
                      </span>
                    </div>

                    {m.distance_meters !== null && m.distance_meters !== undefined ? (
                      <div className="flex justify-between text-slate-300 text-[11px] pt-1">
                        <span className="text-slate-500">Distance |tvec|:</span>
                        <span className="font-bold text-sky-400">{m.distance_meters.toFixed(3)} m</span>
                      </div>
                    ) : (
                      <p className="text-[10px] text-amber-400/90 pt-1 leading-snug">
                        Input measured marker size above and calibrate camera to compute metric 6-DoF pose.
                      </p>
                    )}

                    {m.reprojection_residual_pixels !== null && m.reprojection_residual_pixels !== undefined && (
                      <div className="flex justify-between text-slate-400 text-[10px]">
                        <span>Residual:</span>
                        <span>{m.reprojection_residual_pixels.toFixed(2)} px</span>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            ) : (
              <div className="p-4 bg-slate-900/40 rounded-lg border border-slate-800 text-center text-slate-500 text-xs font-mono">
                No DICT_4X4_50 fiducial markers detected in this frame.
              </div>
            )}
          </div>

          {/* KLT Feature Tracking Card */}
          <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between text-xs font-mono">
              <span className="font-bold text-yellow-400 uppercase tracking-wider flex items-center space-x-1.5">
                <Layers className="w-4 h-4" />
                <span>KLT Optical Flow Features</span>
              </span>
              <span className="text-slate-400 font-semibold">{perception?.feature_tracks_count || 0} tracks</span>
            </div>

            <div className="p-3 bg-slate-900/60 rounded-lg border border-slate-800 text-xs font-mono space-y-1.5 text-slate-300">
              <div className="flex justify-between">
                <span className="text-slate-500">Tracking Algorithm:</span>
                <span className="text-slate-200">Shi-Tomasi + PyrLK</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-500">Outlier Rejection:</span>
                <span className="text-emerald-400">Forward-Backward &lt; 1px</span>
              </div>
              <div className="flex justify-between border-t border-slate-800 pt-1 text-amber-300">
                <span className="text-slate-500">VO Scale Status:</span>
                <span>UNSCALED_RELATIVE</span>
              </div>
            </div>

            <p className="text-[10px] text-slate-400 leading-relaxed font-mono">
              Monocular optical flow tracks image-plane pixel displacement between consecutive frames. Does not
              provide absolute metric scale without fiducial anchoring or IMU acceleration integration.
            </p>
          </div>
        </div>
      </div>
        </>
      )}
    </div>
  );
};
