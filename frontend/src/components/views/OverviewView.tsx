import React from 'react';
import { DatasetValidationResult } from '../../types/dataset';
import { DatasetDetailView } from '../DatasetDetailView';
import { CheckCircle2, Clock, AlertTriangle, Layers, ChevronRight } from 'lucide-react';

interface OverviewViewProps {
  selectedDataset: DatasetValidationResult | null;
  onNavigateTab: (tab: any) => void;
}

export const OverviewView: React.FC<OverviewViewProps> = ({ selectedDataset, onNavigateTab }) => {
  const phases = [
    {
      num: 1,
      name: 'Data Acquisition & Ingestion',
      status: selectedDataset ? 'COMPLETE' : 'READY',
      active: true,
      desc: '1080p/1440p camera + 400Hz IMU acquisition, timebase sync, F: storage.',
    },
    {
      num: 2,
      name: 'Camera Calibration & Visual Perception',
      status: 'ACTIVE_IMPLEMENTED',
      active: true,
      desc: '6x9 20mm checkerboard intrinsics, DICT_4X4_50 ArUco 6-DoF pose, KLT tracking.',
    },
    {
      num: 3,
      name: 'State Estimation & Baselines',
      status: 'PLANNED',
      active: false,
      desc: 'IMU discrete pre-integration, pure VO baseline, dead-reckoning baseline, ES-EKF.',
    },
    {
      num: 4,
      name: 'Anchored VI-SLAM & Integration',
      status: 'PLANNED',
      active: false,
      desc: 'ArUco EKF measurement updates, 3D landmark map, relocalization & drift reset.',
    },
    {
      num: 5,
      name: 'Evaluation & Final Delivery',
      status: 'PLANNED',
      active: false,
      desc: 'ATE / RPE benchmarking, marker-loss stress tests, ground-truth comparison.',
    },
  ];

  return (
    <div className="space-y-6">
      {/* 5-Phase Pipeline Status Banner */}
      <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-5 shadow-lg space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-2 text-white font-bold text-sm">
            <Layers className="w-4 h-4 text-sky-400" />
            <span>IE415 Multi-Phase Pipeline Architecture</span>
          </div>
          <span className="text-xs font-mono text-sky-400">Current Phase: Phase 2 Active</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-5 gap-3">
          {phases.map((p) => (
            <div
              key={p.num}
              className={`p-3 rounded-lg border flex flex-col justify-between transition-all ${
                p.status === 'COMPLETE'
                  ? 'bg-emerald-500/10 border-emerald-500/30'
                  : p.status === 'ACTIVE_IMPLEMENTED'
                  ? 'bg-sky-500/10 border-sky-500/40 ring-1 ring-sky-500/30'
                  : 'bg-slate-900/40 border-slate-800 text-slate-500'
              }`}
            >
              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <span className="text-[10px] font-mono font-bold uppercase tracking-wider text-slate-400">
                    Phase {p.num}
                  </span>
                  {p.status === 'COMPLETE' && <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />}
                  {p.status === 'ACTIVE_IMPLEMENTED' && (
                    <span className="w-2 h-2 rounded-full bg-sky-400 animate-pulse" />
                  )}
                  {p.status === 'PLANNED' && <Clock className="w-3.5 h-3.5 text-slate-600" />}
                </div>
                <h4
                  className={`text-xs font-semibold leading-snug ${
                    p.active ? 'text-slate-200' : 'text-slate-500'
                  }`}
                >
                  {p.name}
                </h4>
              </div>
              <p className="text-[10px] text-slate-400 mt-2 line-clamp-2">{p.desc}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Active Dataset Inspection (Preserved from Phase 1) */}
      {selectedDataset ? (
        <DatasetDetailView dataset={selectedDataset} />
      ) : (
        <div className="bg-slate-800/40 border border-slate-700/80 rounded-xl p-12 text-center space-y-4">
          <AlertTriangle className="w-8 h-8 text-amber-400 mx-auto" />
          <h3 className="text-base font-semibold text-white">No Dataset Selected</h3>
          <p className="text-xs text-slate-400 max-w-md mx-auto">
            Select a recorded dataset session from the Dataset Manager tab or upload a new session ZIP from the OPPO
            CPH2603 to view sensor diagnostics.
          </p>
          <button
            onClick={() => onNavigateTab('datasets')}
            className="inline-flex items-center space-x-1.5 px-4 py-2 rounded-lg bg-sky-600 hover:bg-sky-500 text-white text-xs font-semibold transition"
          >
            <span>Open Dataset Manager</span>
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
    </div>
  );
};

