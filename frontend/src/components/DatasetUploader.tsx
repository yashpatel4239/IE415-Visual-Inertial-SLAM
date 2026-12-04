import React, { useState, useRef } from 'react';
import { UploadCloud, AlertTriangle, Loader2 } from 'lucide-react';
import { apiClient } from '../api/client';
import { DatasetValidationResult } from '../types/dataset';

interface DatasetUploaderProps {
  onUploadSuccess: (result: DatasetValidationResult) => void;
}

export const DatasetUploader: React.FC<DatasetUploaderProps> = ({ onUploadSuccess }) => {
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFile = async (file: File) => {
    if (!file.name.endsWith('.zip')) {
      setErrorMsg('Invalid file type: Please select an Android dataset ZIP archive (.zip)');
      return;
    }

    setErrorMsg(null);
    setIsUploading(true);
    setProgress(0);

    try {
      const result = await apiClient.uploadDataset(file, (p) => setProgress(p));
      onUploadSuccess(result);
    } catch (err: any) {
      const msg = err.response?.data?.detail || err.message || 'Upload failed';
      setErrorMsg(typeof msg === 'string' ? msg : JSON.stringify(msg));
    } finally {
      setIsUploading(false);
    }
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  return (
    <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-6 shadow-xl">
      <div className="flex items-center justify-between mb-4">
        <div>
          <h2 className="text-base font-semibold text-white">Dataset Ingestion Portal</h2>
          <p className="text-xs text-slate-400">
            Upload offline ZIP archives exported by the OPPO F25 Pro capture app
          </p>
        </div>
        <span className="text-xs font-mono px-2 py-1 bg-slate-700 rounded text-slate-300">
          Max: 1GB • .zip format
        </span>
      </div>

      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={onDrop}
        onClick={() => fileInputRef.current?.click()}
        className={`border-2 border-dashed rounded-lg p-8 text-center cursor-pointer transition-all ${
          isDragging
            ? 'border-sky-400 bg-sky-500/10'
            : 'border-slate-600 hover:border-slate-500 bg-slate-900/40'
        }`}
      >
        <input
          type="file"
          ref={fileInputRef}
          onChange={(e) => e.target.files && handleFile(e.target.files[0])}
          accept=".zip"
          className="hidden"
        />

        {isUploading ? (
          <div className="flex flex-col items-center justify-center space-y-3">
            <Loader2 className="w-10 h-10 text-sky-400 animate-spin" />
            <div className="text-sm font-medium text-slate-200">
              Uploading & Validating Dataset... {progress}%
            </div>
            <div className="w-64 bg-slate-700 h-2 rounded-full overflow-hidden">
              <div
                className="bg-sky-500 h-full transition-all duration-300"
                style={{ width: `${progress}%` }}
              />
            </div>
            <p className="text-xs text-slate-400">
              Unpacking frames, inspecting monotonic timestamps, and calculating jitter
            </p>
          </div>
        ) : (
          <div className="flex flex-col items-center justify-center space-y-2">
            <div className="p-3 bg-slate-800 rounded-full text-sky-400 border border-slate-700">
              <UploadCloud className="w-6 h-6" />
            </div>
            <div className="text-sm font-medium text-slate-200">
              Drop Android dataset ZIP here or <span className="text-sky-400 underline">browse files</span>
            </div>
            <p className="text-xs text-slate-500">
              Expects manifest.json, images.csv, frames/, imu_accel.csv, imu_gyro.csv
            </p>
          </div>
        )}
      </div>

      {errorMsg && (
        <div className="mt-4 p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 flex items-start space-x-2 text-rose-300 text-xs">
          <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}
    </div>
  );
};
