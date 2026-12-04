import React from 'react';
import { NavigationTab } from '../../types/dataset';
import { Activity, Boxes, LineChart, History, AlertCircle } from 'lucide-react';

interface PlaceholderViewProps {
  tab: NavigationTab;
  selectedDatasetId: string | null;
}

export const PlaceholderView: React.FC<PlaceholderViewProps> = ({ tab, selectedDatasetId }) => {
  const configs: Record<
    string,
    { title: string; phase: string; icon: React.ReactNode; description: string; requirements: string[] }
  > = {
    imu: {
      title: 'IMU Analytics & Pre-integration',
      phase: 'Phase 3 (State Estimation & Baselines)',
      icon: <Activity className="w-10 h-10 text-amber-400" />,
      description:
        'Continuous-time kinematics, discrete IMU pre-integration on SO(3), bias propagation, and tri-axial waveform plots.',
      requirements: [
        'Requires verified timebase synchronization (completed in Phase 1).',
        'Requires camera-to-IMU extrinsic calibration (T_c_b) and gravity vector initialization.',
        'Requires uncalibrated accelerometer/gyroscope streams.',
      ],
    },
    viewer3d: {
      title: '3D SLAM Viewer & Trajectory',
      phase: 'Phase 4 (Anchored VI-SLAM & Integration)',
      icon: <Boxes className="w-10 h-10 text-sky-400" />,
      description:
        'Interactive WebGL 3D scene rendering true metric-scale camera trajectory, live camera frustum, anchored ArUco landmarks, and sparse map points.',
      requirements: [
        'Requires Visual Odometry baseline (Phase 3) and ES-EKF estimator outputs (Phase 4).',
        'Zero-fabrication policy: 3D scene only displays verified state vectors x = [p, v, q, ba, bg].',
        'No synthetic background or decorative procedural meshes.',
      ],
    },
    evaluation: {
      title: 'Quantitative Evaluation & Benchmarking',
      phase: 'Phase 5 (Evaluation & Final Delivery)',
      icon: <LineChart className="w-10 h-10 text-emerald-400" />,
      description:
        'Comparison of estimated trajectory against ground truth using SE(3) Umeyama alignment, computing Absolute Trajectory Error (ATE RMSE), Relative Pose Error (RPE), and drift metrics.',
      requirements: [
        'Requires completed runs across all four estimators (IMU dead-reckoning, VO, VI-SLAM, Ground Truth).',
        'Requires marker-loss stress test data.',
        'Closed-loop return error analysis.',
      ],
    },
    replay: {
      title: 'Synchronized Experiment Replay',
      phase: 'Phase 5 (Evaluation & Final Delivery)',
      icon: <History className="w-10 h-10 text-purple-400" />,
      description:
        'Triple-synchronized scrubbed playback linking 2D camera perception, 3D animated camera frustum, and synchronized IMU sensor waveforms.',
      requirements: [
        'Requires full perception and estimation pipelines to complete for the active session.',
        'Requires synchronized timestamp timeline index.',
      ],
    },
  };

  const config = configs[tab] || {
    title: 'Future Phase View',
    phase: 'Pending',
    icon: <AlertCircle className="w-10 h-10 text-slate-500" />,
    description: 'This feature will be progressively enabled in upcoming phases.',
    requirements: [],
  };

  return (
    <div className="max-w-4xl mx-auto py-12 px-6">
      <div className="bg-slate-800/40 border border-slate-700/80 rounded-2xl p-8 text-center space-y-6">
        <div className="flex justify-center">{config.icon}</div>

        <div className="space-y-2">
          <div className="inline-block px-3 py-1 rounded-full bg-slate-800 border border-slate-700 text-xs font-mono text-sky-300">
            {config.phase}
          </div>
          <h2 className="text-xl font-bold text-white">{config.title}</h2>
          <p className="text-sm text-slate-400 max-w-xl mx-auto leading-relaxed">{config.description}</p>
        </div>

        <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-5 text-left max-w-lg mx-auto space-y-3 font-mono text-xs">
          <div className="flex items-center space-x-2 text-amber-400 font-semibold">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>NO_DATA_AVAILABLE / AWAITING PIPELINE</span>
          </div>
          <p className="text-slate-400">
            Current active session: <span className="text-slate-200">{selectedDatasetId || 'None'}</span>
          </p>
          <div className="pt-2 border-t border-slate-800 space-y-1.5 text-slate-400">
            <span className="font-semibold text-slate-300">Prerequisites for activation:</span>
            <ul className="list-disc list-inside space-y-1 pl-1 text-[11px]">
              {config.requirements.map((req, i) => (
                <li key={i}>{req}</li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
};

