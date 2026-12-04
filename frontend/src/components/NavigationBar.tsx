import React from 'react';
import { NavigationTab } from '../types/dataset';
import {
  LayoutDashboard,
  FolderOpen,
  Target,
  Eye,
  Activity,
  Boxes,
  LineChart,
  History,
} from 'lucide-react';

interface NavigationBarProps {
  activeTab: NavigationTab;
  onTabChange: (tab: NavigationTab) => void;
  selectedDatasetId: string | null;
  datasetCount: number;
}

export const NavigationBar: React.FC<NavigationBarProps> = ({
  activeTab,
  onTabChange,
  selectedDatasetId,
  datasetCount,
}) => {
  const tabs: { id: NavigationTab; label: string; icon: React.ReactNode; phaseBadge?: string }[] = [
    { id: 'overview', label: 'Overview', icon: <LayoutDashboard className="w-4 h-4" /> },
    {
      id: 'datasets',
      label: `Dataset Manager (${datasetCount})`,
      icon: <FolderOpen className="w-4 h-4" />,
    },
    {
      id: 'calibration',
      label: 'Camera Calibration',
      icon: <Target className="w-4 h-4" />,
      phaseBadge: 'Phase 2',
    },
    {
      id: 'vision',
      label: '2D Vision',
      icon: <Eye className="w-4 h-4" />,
      phaseBadge: 'Phase 2',
    },
    {
      id: 'imu',
      label: 'IMU Analytics',
      icon: <Activity className="w-4 h-4" />,
      phaseBadge: 'Phase 3',
    },
    {
      id: 'viewer3d',
      label: '3D SLAM Viewer',
      icon: <Boxes className="w-4 h-4" />,
      phaseBadge: 'Phase 4',
    },
    {
      id: 'evaluation',
      label: 'Evaluation',
      icon: <LineChart className="w-4 h-4" />,
      phaseBadge: 'Phase 5',
    },
    {
      id: 'replay',
      label: 'Experiment Replay',
      icon: <History className="w-4 h-4" />,
      phaseBadge: 'Phase 5',
    },
  ];

  return (
    <nav className="bg-slate-900 border-b border-slate-800 px-6 py-2.5 flex items-center justify-between overflow-x-auto gap-4">
      <div className="flex items-center space-x-1 shrink-0">
        {tabs.map((tab) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => onTabChange(tab.id)}
              className={`flex items-center space-x-2 px-3.5 py-2 rounded-lg text-xs font-medium transition-all ${
                isActive
                  ? 'bg-sky-500/15 text-sky-400 border border-sky-500/30 shadow-sm'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 border border-transparent'
              }`}
            >
              {tab.icon}
              <span>{tab.label}</span>
              {tab.phaseBadge && (
                <span
                  className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${
                    isActive
                      ? 'bg-sky-500/25 text-sky-300'
                      : 'bg-slate-800 text-slate-500'
                  }`}
                >
                  {tab.phaseBadge}
                </span>
              )}
            </button>
          );
        })}
      </div>

      <div className="shrink-0 text-xs font-mono text-slate-400 flex items-center space-x-2">
        <span className="text-slate-500">Active Session:</span>
        <span className="px-2.5 py-1 rounded bg-slate-800 border border-slate-700 text-sky-300 font-semibold">
          {selectedDatasetId || 'None Selected'}
        </span>
      </div>
    </nav>
  );
};

