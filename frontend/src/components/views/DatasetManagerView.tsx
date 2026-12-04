import React from 'react';
import { DatasetUploader } from '../DatasetUploader';
import { DatasetSummaryCard } from '../DatasetSummaryCard';
import { DatasetDetailView } from '../DatasetDetailView';
import { DatasetSummary, DatasetValidationResult } from '../../types/dataset';
import { Database, RefreshCw, FolderSearch } from 'lucide-react';

interface DatasetManagerViewProps {
  datasets: DatasetSummary[];
  selectedDatasetId: string | null;
  selectedDatasetDetail: DatasetValidationResult | null;
  isLoadingList: boolean;
  onRefreshList: () => void;
  onSelectDataset: (id: string) => void;
  onUploadSuccess: (result: DatasetValidationResult) => void;
}

export const DatasetManagerView: React.FC<DatasetManagerViewProps> = ({
  datasets,
  selectedDatasetId,
  selectedDatasetDetail,
  isLoadingList,
  onRefreshList,
  onSelectDataset,
  onUploadSuccess,
}) => {
  return (
    <div className="space-y-6">
      {/* Upload Zone */}
      <DatasetUploader onUploadSuccess={onUploadSuccess} />

      {/* Dataset List and Detail Split View */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Column: List of Datasets */}
        <div className="lg:col-span-4 bg-slate-800/40 border border-slate-700/80 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-2 text-white font-semibold text-sm">
              <Database className="w-4 h-4 text-sky-400" />
              <span>Recorded Sessions ({datasets.length})</span>
            </div>
            <button
              onClick={onRefreshList}
              disabled={isLoadingList}
              className="p-1.5 rounded-lg bg-slate-700 hover:bg-slate-600 text-slate-300 transition"
              title="Refresh list"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isLoadingList ? 'animate-spin' : ''}`} />
            </button>
          </div>

          {datasets.length === 0 ? (
            <div className="text-center py-10 text-slate-500 text-xs flex flex-col items-center space-y-2">
              <FolderSearch className="w-8 h-8 text-slate-600" />
              <span>No datasets found in storage. Drop a ZIP file above.</span>
            </div>
          ) : (
            <div className="space-y-2.5 max-h-[600px] overflow-y-auto pr-1">
              {datasets.map((d) => (
                <DatasetSummaryCard
                  key={d.dataset_id}
                  summary={d}
                  isSelected={d.dataset_id === selectedDatasetId}
                  onSelect={() => onSelectDataset(d.dataset_id)}
                />
              ))}
            </div>
          )}
        </div>

        {/* Right Column: Selected Dataset Inspection */}
        <div className="lg:col-span-8">
          {selectedDatasetDetail ? (
            <DatasetDetailView dataset={selectedDatasetDetail} />
          ) : (
            <div className="bg-slate-800/30 border border-slate-700/60 rounded-xl p-12 text-center text-slate-500 text-xs">
              Select a dataset from the list to view its complete telemetry and verification stats.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
