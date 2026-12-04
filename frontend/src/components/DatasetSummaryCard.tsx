import React from 'react';
import { DatasetSummary } from '../types/dataset';
import { CheckCircle2, AlertCircle, Clock, Video, Activity, Trash2 } from 'lucide-react';

interface DatasetSummaryCardProps {
  summary: DatasetSummary;
  isSelected: boolean;
  onSelect: () => void;
  onDelete?: () => void;
}

export const DatasetSummaryCard: React.FC<DatasetSummaryCardProps> = ({
  summary,
  isSelected,
  onSelect,
  onDelete,
}) => {
  return (
    <div
      onClick={onSelect}
      className={`p-4 rounded-xl border cursor-pointer transition-all ${
        isSelected
          ? 'bg-slate-800 border-sky-500 shadow-md ring-1 ring-sky-500/50'
          : 'bg-slate-800/40 border-slate-700 hover:border-slate-600 hover:bg-slate-800/70'
      }`}
    >
      <div className="flex items-center justify-between mb-2 gap-2">
        <span className="font-mono text-sm font-semibold text-white truncate max-w-[175px]">
          {summary.dataset_id}
        </span>
        <div className="flex items-center space-x-1.5 shrink-0">
          {summary.is_valid ? (
            <span className="flex items-center space-x-1 text-xs px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/30">
              <CheckCircle2 className="w-3 h-3" />
              <span>Valid</span>
            </span>
          ) : (
            <span className="flex items-center space-x-1 text-xs px-2 py-0.5 rounded-full bg-rose-500/10 text-rose-400 border border-rose-500/30">
              <AlertCircle className="w-3 h-3" />
              <span>Invalid</span>
            </span>
          )}
          {onDelete && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onDelete();
              }}
              title={`Delete ${summary.dataset_id}`}
              aria-label={`Delete ${summary.dataset_id}`}
              className="p-1 rounded-md text-slate-400 hover:text-rose-400 hover:bg-rose-500/10 transition"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-3 gap-2 text-xs font-mono text-slate-300 mt-3 pt-3 border-t border-slate-700/60">
        <div className="flex items-center space-x-1.5">
          <Clock className="w-3.5 h-3.5 text-slate-400" />
          <span>{summary.duration_seconds.toFixed(1)}s</span>
        </div>
        <div className="flex items-center space-x-1.5">
          <Video className="w-3.5 h-3.5 text-sky-400" />
          <span>{summary.camera_fps.toFixed(1)} FPS</span>
        </div>
        <div className="flex items-center space-x-1.5">
          <Activity className="w-3.5 h-3.5 text-amber-400" />
          <span>{summary.accel_hz.toFixed(0)} Hz</span>
        </div>
      </div>

      {(summary.warnings_count > 0 || summary.errors_count > 0) && (
        <div className="flex items-center space-x-2 text-[11px] mt-2.5 font-medium">
          {summary.warnings_count > 0 && (
            <span className="text-amber-400">
              {summary.warnings_count} warning{summary.warnings_count > 1 ? 's' : ''}
            </span>
          )}
          {summary.errors_count > 0 && (
            <span className="text-rose-400">
              {summary.errors_count} error{summary.errors_count > 1 ? 's' : ''}
            </span>
          )}
        </div>
      )}
    </div>
  );
};

