"""
IE415 Visual-Inertial SLAM - Multi-Method Trajectory Benchmark Evaluation
Executes three pipelines on a real dataset:
  1. Pure IMU Dead-Reckoning
  2. ES-EKF without ArUco updates (VIO propagation baseline)
  3. ES-EKF with ArUco updates (Full Visual-Inertial SLAM)

Outputs:
  - metrics_table.csv
  - metrics_table.json
  - comparison_plot.png (Publication-quality high-res visualization)
"""

import sys
import os
import argparse
import json
import csv
import time
from pathlib import Path
import numpy as np
import cv2

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.models.schemas import EvaluationRequest
from backend.app.services.evaluation_service import evaluation_service


def render_comparison_plot(result, output_png_path: Path):
    """Renders high-resolution 1920x1080 comparison diagram using OpenCV."""
    W, H = 1920, 1080
    canvas = np.ones((H, W, 3), dtype=np.uint8) * 248  # Light gray background

    # Title Banner
    cv2.rectangle(canvas, (0, 0), (W, 80), (33, 33, 33), -1)
    cv2.putText(
        canvas,
        f"IE415 Visual-Inertial SLAM -- Benchmark Trajectory Comparison [{result.dataset_id}]",
        (40, 50),
        cv2.FONT_HERSHEY_DUPLEX,
        1.1,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Subplot 1: 2D XY Top-Down Floorplan Map (Left Panel: 40 to 1100, 120 to 1020)
    map_x1, map_y1, map_x2, map_y2 = 60, 120, 1150, 1020
    cv2.rectangle(canvas, (map_x1, map_y1), (map_x2, map_y2), (255, 255, 255), -1)
    cv2.rectangle(canvas, (map_x1, map_y1), (map_x2, map_y2), (200, 200, 200), 2)
    cv2.putText(
        canvas,
        "2D Top-Down Horizontal Trajectory (X vs Y meters)",
        (map_x1 + 20, map_y1 + 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (40, 40, 40),
        2,
        cv2.LINE_AA,
    )

    # Find bounding box across all trajectories
    all_x, all_y = [0.0], [0.0]
    for method_name, pts in result.trajectories_overlay.items():
        for p in pts:
            all_x.append(p[0])
            all_y.append(p[1])

    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    span_x = max(0.5, max_x - min_x)
    span_y = max(0.5, max_y - min_y)
    max_span = max(span_x, span_y) * 1.25

    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0

    map_w = map_x2 - map_x1 - 80
    map_h = map_y2 - map_y1 - 100
    scale = min(map_w, map_h) / max_span

    def world_to_map(wx, wy):
        cx = map_x1 + 40 + map_w // 2 + int((wx - center_x) * scale)
        cy = map_y1 + 60 + map_h // 2 - int((wy - center_y) * scale)
        return cx, cy

    # Draw grid lines
    grid_step = 0.5  # meters
    for gx in np.arange(round(min_x - 1.0), round(max_x + 1.5), grid_step):
        p1 = world_to_map(gx, min_y - 0.5)
        p2 = world_to_map(gx, max_y + 0.5)
        if map_x1 <= p1[0] <= map_x2:
            cv2.line(canvas, (p1[0], map_y1 + 60), (p1[0], map_y2 - 20), (235, 235, 235), 1)

    for gy in np.arange(round(min_y - 1.0), round(max_y + 1.5), grid_step):
        p1 = world_to_map(min_x - 0.5, gy)
        if map_y1 <= p1[1] <= map_y2:
            cv2.line(canvas, (map_x1 + 20, p1[1]), (map_x2 - 20, p1[1]), (235, 235, 235), 1)

    # Origin (ArUco Marker 0)
    ox, oy = world_to_map(0.0, 0.0)
    cv2.drawMarker(canvas, (ox, oy), (0, 165, 255), cv2.MARKER_STAR, 22, 3)
    cv2.putText(canvas, "Origin (Marker 0)", (ox + 12, oy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 240), 2)

    # Plot lines
    colors = {
        "IMU_DEAD_RECKONING": (220, 60, 60),      # Blue (BGR)
        "ES_EKF_NO_MARKERS": (50, 50, 220),       # Red
        "ES_EKF_WITH_MARKERS": (40, 180, 40),     # Green
    }
    line_thickness = {
        "IMU_DEAD_RECKONING": 2,
        "ES_EKF_NO_MARKERS": 2,
        "ES_EKF_WITH_MARKERS": 3,
    }

    for method, pts in result.trajectories_overlay.items():
        col = colors.get(method, (120, 120, 120))
        th = line_thickness.get(method, 2)
        pix_pts = [world_to_map(p[0], p[1]) for p in pts]
        for i in range(len(pix_pts) - 1):
            cv2.line(canvas, pix_pts[i], pix_pts[i + 1], col, th, cv2.LINE_AA)

        # Draw start and end points
        if pix_pts:
            cv2.circle(canvas, pix_pts[0], 6, col, -1)
            cv2.circle(canvas, pix_pts[-1], 8, col, 2)

    # Right Panel: Metrics & Benchmarking Cards (1200 to 1860, 120 to 1020)
    rx1, ry1, rx2, ry2 = 1200, 120, 1860, 1020
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (255, 255, 255), -1)
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (200, 200, 200), 2)

    cv2.putText(
        canvas,
        "Quantitative Metrics Table",
        (rx1 + 30, ry1 + 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (40, 40, 40),
        2,
        cv2.LINE_AA,
    )

    # Dataset Summary
    cv2.putText(
        canvas,
        f"Total Frames: {result.camera_frames_total}  |  Marker Detections: {result.frames_with_markers} ({result.marker_detection_rate_pct:.1f}%)",
        (rx1 + 30, ry1 + 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (100, 100, 100),
        1,
        cv2.LINE_AA,
    )

    card_y = ry1 + 115
    for m in result.methods_evaluated:
        col = colors.get(m.method_name, (50, 50, 50))
        # Method Card
        cv2.rectangle(canvas, (rx1 + 20, card_y), (rx2 - 20, card_y + 245), (250, 250, 250), -1)
        cv2.rectangle(canvas, (rx1 + 20, card_y), (rx2 - 20, card_y + 245), (220, 220, 220), 1)
        cv2.rectangle(canvas, (rx1 + 20, card_y), (rx1 + 28, card_y + 245), col, -1)

        cv2.putText(
            canvas,
            m.method_name.replace("_", " "),
            (rx1 + 45, card_y + 30),
            cv2.FONT_HERSHEY_DUPLEX,
            0.65,
            col,
            2,
            cv2.LINE_AA,
        )

        drift_str = (
            f"Endpoint Drift: {m.endpoint_drift_meters:.3f} m ({m.endpoint_drift_pct:.1f}% of path)"
            if m.endpoint_drift_meters is not None
            else "Endpoint Drift: N/A (open-loop trajectory)"
        )
        jitter_str = (
            f"Jitter (Mean Jump): {m.mean_position_jump_per_update_m * 1000.0:.2f} mm (Max: {m.max_position_jump_per_update_m * 1000.0:.1f} mm)"
            if m.mean_position_jump_per_update_m is not None
            else "Jitter (Mean Jump): N/A (pure inertial propagation)"
        )
        loop_str = (
            f"Loop Residual: {m.mean_loop_position_residual_meters:.3f} m"
            if m.mean_loop_position_residual_meters is not None
            else "Loop Residual: N/A (single continuous track / no re-obs gap >= 2.0s)"
        )

        rows = [
            f"Path Length (Smoothed): {m.path_length_meters:.3f} m  |  Duration: {m.duration_seconds:.2f} s",
            drift_str,
            jitter_str,
            f"Runtime: {m.runtime_seconds:.2f} s  (Realtime Factor: {m.realtime_factor:.1f}x)",
            f"Ground Truth ATE: {f'{m.ate_rmse_se3_meters:.3f} m' if m.ate_rmse_se3_meters is not None else 'N/A (no external GT)'}",
            loop_str,
        ]

        text_y = card_y + 65
        for r_txt in rows:
            cv2.putText(canvas, r_txt, (rx1 + 45, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (50, 50, 50), 1, cv2.LINE_AA)
            text_y += 28

        card_y += 265

    # Footnote at bottom
    cv2.putText(
        canvas,
        "* Quantitative SLAM evaluation: endpoint drift is reported strictly for verified closed-loop datasets.",
        (rx1 + 25, ry2 - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (120, 120, 120),
        1,
        cv2.LINE_AA,
    )

    output_png_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_png_path), canvas)


def main():
    parser = argparse.ArgumentParser(description="IE415 Multi-Method SLAM Trajectory Benchmark")
    parser.add_argument("--dataset", type=str, default="dataset_20261102_215815", help="Target dataset ID")
    parser.add_argument("--closed-loop", action="store_true", default=False, help="Flag if dataset is a verified closed loop")
    parser.add_argument("--output-dir", type=str, default="benchmark_results", help="Directory to save artifacts")
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"IE415 BENCHMARK: Executing Multi-Method Evaluation on '{args.dataset}'")
    print(f"Closed-loop Mode: {args.closed_loop}")
    print("=" * 80)

    req = EvaluationRequest(
        dataset_id=args.dataset,
        decimation_step=10,
        closed_loop=args.closed_loop,
        include_imu_dead_reckoning=True,
        include_es_ekf_no_markers=True,
        include_es_ekf_with_markers=True,
    )

    t_start = time.time()
    result = evaluation_service.evaluate_dataset(req)
    total_time = time.time() - t_start

    print(f"\nEvaluation completed in {total_time:.2f} seconds.")
    print(f"Camera frames: {result.camera_frames_total} | Frames with markers: {result.frames_with_markers} ({result.marker_detection_rate_pct:.1f}%)")

    # 1. Save JSON
    json_path = out_dir / f"{args.dataset}_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result.model_dump(), f, indent=2)
    print(f"[Artifact] Metrics JSON written to: {json_path}")

    # 2. Save CSV Table
    csv_path = out_dir / f"{args.dataset}_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Method Name",
            "Total States",
            "Duration (s)",
            "Path Length Smoothed (m)",
            "Endpoint Drift (m)",
            "Endpoint Drift (%)",
            "Drift per Metre (m/m)",
            "Jitter Mean Jump (m)",
            "Jitter Max Jump (m)",
            "Runtime (s)",
            "Realtime Factor",
            "SE3 ATE RMSE (m)",
            "Loop Residual Position (m)",
            "Ground Truth Status",
        ])
        for m in result.methods_evaluated:
            writer.writerow([
                m.method_name,
                m.total_states,
                m.duration_seconds,
                m.path_length_meters,
                m.endpoint_drift_meters if m.endpoint_drift_meters is not None else "N/A",
                m.endpoint_drift_pct if m.endpoint_drift_pct is not None else "N/A",
                m.drift_per_meter if m.drift_per_meter is not None else "N/A",
                m.mean_position_jump_per_update_m if m.mean_position_jump_per_update_m is not None else "N/A",
                m.max_position_jump_per_update_m if m.max_position_jump_per_update_m is not None else "N/A",
                m.runtime_seconds,
                m.realtime_factor,
                m.ate_rmse_se3_meters if m.ate_rmse_se3_meters is not None else "N/A",
                m.mean_loop_position_residual_meters if m.mean_loop_position_residual_meters is not None else "N/A",
                m.ground_truth_notes,
            ])
    print(f"[Artifact] Metrics CSV written to: {csv_path}")

    # 3. Save Comparison Plot
    plot_path = out_dir / f"{args.dataset}_comparison_plot.png"
    render_comparison_plot(result, plot_path)
    print(f"[Artifact] Comparison Plot PNG written to: {plot_path}")

    # 4. Print CLI Summary Table
    print("\n" + "=" * 125)
    print(f"{'Method':<24} | {'Path (m)':<10} | {'Drift (m)':<12} | {'Jitter (mm)':<14} | {'Loop Res (m)':<14} | {'Runtime (s)':<11} | {'Realtime':<8}")
    print("-" * 125)
    for m in result.methods_evaluated:
        drift_str = f"{m.endpoint_drift_meters:.3f}" if m.endpoint_drift_meters is not None else "N/A (open)"
        jitter_str = f"{m.mean_position_jump_per_update_m * 1000.0:.2f} mm" if m.mean_position_jump_per_update_m is not None else "N/A"
        loop_str = f"{m.mean_loop_position_residual_meters:.3f}" if m.mean_loop_position_residual_meters is not None else "N/A"
        print(f"{m.method_name:<24} | {m.path_length_meters:<10.3f} | {drift_str:<12} | {jitter_str:<14} | {loop_str:<14} | {m.runtime_seconds:<11.2f} | {m.realtime_factor:<7.1f}x")
    print("=" * 125)
    print("\nBenchmark successfully finished!")


if __name__ == "__main__":
    main()
