import React from 'react';
import { DatasetValidationResult } from '../../types/dataset';
import { DatasetDetailView } from '../DatasetDetailView';
import { AlertTriangle, ChevronRight } from 'lucide-react';

interface OverviewViewProps {
  selectedDataset: DatasetValidationResult | null;
  onNavigateTab: (tab: any) => void;
}

export const OverviewView: React.FC<OverviewViewProps> = ({ selectedDataset, onNavigateTab }) => {
  return (
    <div>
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

