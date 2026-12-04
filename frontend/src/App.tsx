import React, { useEffect, useState } from 'react';
import { Header } from './components/Header';
import { NavigationBar } from './components/NavigationBar';
import { OverviewView } from './components/views/OverviewView';
import { DatasetManagerView } from './components/views/DatasetManagerView';
import { CameraCalibrationView } from './components/views/CameraCalibrationView';
import { TwoDVisionView } from './components/views/TwoDVisionView';
import { ImuAnalyticsView } from './components/views/ImuAnalyticsView';
import { RoomMapView } from './components/views/RoomMapView';
import { EvaluationView } from './components/views/EvaluationView';
import { PlaceholderView } from './components/views/PlaceholderView';
import { apiClient } from './api/client';
import { DatasetSummary, DatasetValidationResult, NavigationTab } from './types/dataset';

export const App: React.FC = () => {
  const [backendOnline, setBackendOnline] = useState(false);
  const [phaseName, setPhaseName] = useState('PHASE 3A IMU STATE ESTIMATION');
  const [storageLocation, setStorageLocation] = useState<string | undefined>(undefined);
  const [activeTab, setActiveTab] = useState<NavigationTab>('overview');
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string | null>(null);
  const [selectedDatasetDetail, setSelectedDatasetDetail] = useState<DatasetValidationResult | null>(null);
  const [isLoadingList, setIsLoadingList] = useState(false);

  const checkStatus = async () => {
    try {
      const health = await apiClient.checkHealth();
      setBackendOnline(health.status === 'ONLINE');
      setPhaseName(health.active_phase || health.phase || 'PHASE 3A IMU STATE ESTIMATION');
      if (health.storage?.upload_dir) {
        setStorageLocation('F:\\IE415_DATA');
      }
    } catch {
      setBackendOnline(false);
    }
  };

  const loadDatasets = async () => {
    setIsLoadingList(true);
    try {
      const list = await apiClient.listDatasets();
      setDatasets(list);
      if (list.length > 0 && !selectedDatasetId) {
        selectDataset(list[0].dataset_id);
      }
    } catch (e) {
      console.error('Failed to load datasets:', e);
    } finally {
      setIsLoadingList(false);
    }
  };

  const selectDataset = async (id: string) => {
    setSelectedDatasetId(id);
    try {
      const detail = await apiClient.getDatasetDetails(id);
      setSelectedDatasetDetail(detail);
    } catch (e) {
      console.error('Failed to get dataset detail:', e);
    }
  };

  const handleUploadSuccess = (result: DatasetValidationResult) => {
    loadDatasets();
    setSelectedDatasetId(result.dataset_id);
    setSelectedDatasetDetail(result);
  };

  const handleDeleteDataset = async (datasetId: string) => {
    await apiClient.deleteDataset(datasetId);
    const list = await apiClient.listDatasets();
    setDatasets(list);
    if (selectedDatasetId === datasetId) {
      if (list.length > 0) {
        await selectDataset(list[0].dataset_id);
      } else {
        setSelectedDatasetId(null);
        setSelectedDatasetDetail(null);
      }
    }
  };

  useEffect(() => {
    checkStatus();
    loadDatasets();
    const interval = setInterval(checkStatus, 10000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="min-h-screen bg-slate-900 text-slate-100 flex flex-col font-sans">
      <Header backendOnline={backendOnline} phase={phaseName} storageLocation={storageLocation} />

      <NavigationBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        selectedDatasetId={selectedDatasetId}
        datasetCount={datasets.length}
      />

      <main className="flex-1 max-w-7xl w-full mx-auto p-6">
        {activeTab === 'overview' && (
          <OverviewView selectedDataset={selectedDatasetDetail} onNavigateTab={setActiveTab} />
        )}

        {activeTab === 'datasets' && (
          <DatasetManagerView
            datasets={datasets}
            selectedDatasetId={selectedDatasetId}
            selectedDatasetDetail={selectedDatasetDetail}
            isLoadingList={isLoadingList}
            onRefreshList={loadDatasets}
            onSelectDataset={selectDataset}
            onUploadSuccess={handleUploadSuccess}
            onDeleteDataset={handleDeleteDataset}
          />
        )}

        {activeTab === 'calibration' && (
          <CameraCalibrationView selectedDatasetId={selectedDatasetId} />
        )}

        {activeTab === 'vision' && (
          <TwoDVisionView
            selectedDatasetId={selectedDatasetId}
            totalFrames={selectedDatasetDetail?.camera_stats.sample_count || 0}
          />
        )}

        {activeTab === 'imu' && (
          <ImuAnalyticsView
            selectedDatasetId={selectedDatasetId}
            totalFrames={selectedDatasetDetail?.camera_stats.sample_count || 619}
          />
        )}

        {activeTab === 'viewer3d' && (
          <RoomMapView selectedDatasetId={selectedDatasetId} />
        )}

        {activeTab === 'evaluation' && (
          <EvaluationView selectedDatasetId={selectedDatasetId} />
        )}

        {activeTab === 'replay' && (
          <PlaceholderView tab={activeTab} selectedDatasetId={selectedDatasetId} />
        )}
      </main>
    </div>
  );
};
