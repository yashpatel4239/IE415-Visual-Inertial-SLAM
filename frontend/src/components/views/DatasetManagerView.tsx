import React, { useState } from 'react';
import { DatasetUploader } from '../DatasetUploader';
import { DatasetSummaryCard } from '../DatasetSummaryCard';
import { DatasetDetailView } from '../DatasetDetailView';
import { DatasetSummary, DatasetValidationResult } from '../../types/dataset';
import { extractApiErrorMessage } from '../../api/client';
import { Database, RefreshCw, FolderSearch, Trash2, AlertTriangle } from 'lucide-react';

interface DatasetManagerViewProps {
  datasets: DatasetSummary[];
  selectedDatasetId: string | null;
  selectedDatasetDetail: DatasetValidationResult | null;
  isLoadingList: boolean;
  onRefreshList: () => void;
  onSelectDataset: (id: string) => void;
  onUploadSuccess: (result: DatasetValidationResult) => void;
  onDeleteDataset: (id: string) => Promise<void>;
}

export const DatasetManagerView: React.FC<DatasetManagerViewProps> = ({
  datasets,
  selectedDatasetId,
  selectedDatasetDetail,
  isLoadingList,
  onRefreshList,
  onSelectDataset,
  onUploadSuccess,
  onDeleteDataset,
}) => {
  const [deleteTargetId, setDeleteTargetId] = useState<string | null>(null);
  const [isDeleting, setIsDeleting] = useState<boolean>(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const openConfirmDelete = (datasetId: string) => {
    setDeleteError(null);
    setDeleteTargetId(datasetId);
  };

  const closeConfirmDelete = () => {
    if (isDeleting) return;
    setDeleteTargetId(null);
    setDeleteError(null);
  };

  const handleConfirmDelete = async () => {
    if (!deleteTargetId) return;
    setIsDeleting(true);
    setDeleteError(null);
    try {
      await onDeleteDataset(deleteTargetId);
      setDeleteTargetId(null);
    } catch (err: any) {
      setDeleteError(extractApiErrorMessage(err, `Failed to delete dataset '${deleteTargetId}'.`));
    } finally {
      setIsDeleting(false);
    }
  };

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
                  onDelete={() => openConfirmDelete(d.dataset_id)}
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

      {/* Delete Confirmation Dialog */}
      {deleteTargetId && (
        <div className="fixed inset-0 z-50 bg-slate-950/75 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-slate-900 border border-slate-700 rounded-xl max-w-md w-full p-6 shadow-2xl space-y-4">
            <div className="flex items-start space-x-3">
              <div className="p-2 rounded-lg bg-rose-500/10 border border-rose-500/30 text-rose-400 shrink-0">
                <Trash2 className="w-5 h-5" />
              </div>
              <div className="space-y-1">
                <h3 className="text-base font-semibold text-white">Delete Dataset</h3>
                <p className="text-sm text-slate-300">
                  Move <span className="font-mono text-white font-semibold">{deleteTargetId}</span> to trash? You can restore it from the trash folder.
                </p>
              </div>
            </div>

            {deleteError && (
              <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-xs text-rose-300 flex items-start space-x-2">
                <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                <span>{deleteError}</span>
              </div>
            )}

            <div className="flex items-center justify-end space-x-3 pt-2">
              <button
                type="button"
                onClick={closeConfirmDelete}
                disabled={isDeleting}
                className="px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-slate-300 text-xs font-medium border border-slate-700 transition"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleConfirmDelete}
                disabled={isDeleting}
                className="px-4 py-2 rounded-lg bg-rose-600 hover:bg-rose-500 disabled:opacity-50 text-white text-xs font-medium transition shadow-sm"
              >
                {isDeleting ? 'Moving to Trash...' : 'Delete'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
