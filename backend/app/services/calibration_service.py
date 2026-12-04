import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from backend.app.core.config import settings
from backend.app.models.schemas import (
    CalibrationDiagnostics,
    CalibrationRequest,
    CalibrationResult,
    CameraMatrixSchema,
    DistortionCoefficientsSchema,
    PerViewReprojectionError,
)


class CalibrationService:
    DISTORTION_MODEL_FLAGS: dict[str, tuple[str, int]] = {
        "FULL_5PARAM": ("FULL_5PARAM", 0),
        "FULL": ("FULL_5PARAM", 0),
        "5PARAM": ("FULL_5PARAM", 0),
        "FIX_K3": ("FIX_K3", cv2.CALIB_FIX_K3),
        "CALIB_FIX_K3": ("FIX_K3", cv2.CALIB_FIX_K3),
        "FIX_K3_ZERO_TANGENT": ("FIX_K3_ZERO_TANGENT", cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST),
        "CALIB_FIX_K3_ZERO_TANGENT": ("FIX_K3_ZERO_TANGENT", cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST),
        "RADIAL_2PARAM": ("FIX_K3_ZERO_TANGENT", cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST),
    }

    def __init__(self, calib_dir: Optional[Path] = None):
        self._custom_calib_dir = calib_dir

    @classmethod
    def resolve_distortion_flags(cls, distortion_model: str) -> Tuple[str, int]:
        """Resolves a distortion model identifier into (canonical_name, OpenCV calibrateCamera flags)."""
        key = distortion_model.strip().upper()
        if key not in cls.DISTORTION_MODEL_FLAGS:
            raise ValueError(
                f"Unknown distortion_model '{distortion_model}'. "
                f"Supported: FULL_5PARAM, FIX_K3, FIX_K3_ZERO_TANGENT."
            )
        return cls.DISTORTION_MODEL_FLAGS[key]

    @property
    def calib_dir(self) -> Path:
        return self._custom_calib_dir or settings.CALIBRATION_DIR

    def get_target_specification(self) -> dict:
        """Returns standard calibration target dimensions and printing instructions.
        
        Primary Checkerboard:
        - Inner corners: 6 columns x 9 rows (points where 4 black/white squares meet)
        - Square count: 7 columns x 10 rows
        - Square size: 20.0 mm (0.020 m)
        - Inner grid span: (6 - 1) * 20 mm = 100 mm width x (9 - 1) * 20 mm = 160 mm height
        - Total pattern footprint: 7 * 20 mm = 140 mm width x 10 * 20 mm = 200 mm height
        - Fits directly on standard ISO A4 paper (297 mm x 210 mm) at 100% scale (no fit-to-page)
        """
        return {
            "pattern_type": "CHECKERBOARD",
            "inner_corners": {"cols": 6, "rows": 9},
            "square_count": {"cols": 7, "rows": 10},
            "square_size_mm": 20.0,
            "total_pattern_width_mm": 140.0,
            "total_pattern_height_mm": 200.0,
            "recommended_paper_size": "ISO A4 (297 mm x 210 mm) or A3",
            "print_scale_instruction": "Print at 100% scale (Do NOT select 'Fit to Page' or 'Scale to Fit')",
            "mounting_instruction": "Attach to a flat, rigid substrate (foam board, acrylic, or aluminum clip board). Do not allow paper curvature.",
            "recommended_views": 15,
            "min_required_views": 8,
            "provisional_quality_target_rmse_pixels": 0.60,
        }

    @staticmethod
    def _extract_frame_features(corners: np.ndarray, gray: np.ndarray, w: int, h: int) -> dict:
        """Extracts spatial, scale, orientation and sharpness metrics from a detected checkerboard view."""
        pts = corners.reshape(-1, 2)
        cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        norm_cx, norm_cy = cx / float(w), cy / float(h)
        hull = cv2.convexHull(pts.astype(np.float32))
        area = float(cv2.contourArea(hull))
        norm_area = area / float(w * h)

        row_idx = 0 if norm_cy < 0.33 else (1 if norm_cy < 0.66 else 2)
        col_idx = 0 if norm_cx < 0.33 else (1 if norm_cx < 0.66 else 2)
        sector_names = [["TL", "TC", "TR"], ["ML", "C", "MR"], ["BL", "BC", "BR"]]
        sector = sector_names[row_idx][col_idx]

        span_vec = pts[-1] - pts[0]
        angle_deg = float(np.degrees(np.arctan2(span_vec[1], span_vec[0])) % 180.0)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        return {
            "center": (cx, cy),
            "norm_center": (norm_cx, norm_cy),
            "area": area,
            "norm_area": norm_area,
            "sector": sector,
            "angle_deg": angle_deg,
            "blur_score": blur_score,
        }

    def _select_diverse_views(
        self,
        detected_frames: list[dict],
        w: int,
        h: int,
        min_target_views: int = 12,
        max_target_views: int = 35,
    ) -> tuple[list[dict], dict[str, int]]:
        """Selects a diverse set of views covering 3x3 sectors, tilts, and scales while rejecting duplicates and blur."""
        if len(detected_frames) <= min_target_views:
            return detected_frames, {"NEAR_DUPLICATE": 0, "MOTION_BLUR": 0}

        # 1. Motion blur screening: compute sharpness threshold
        sharpness_values = [d["metrics"]["blur_score"] for d in detected_frames]
        median_sharpness = float(np.median(sharpness_values))
        blur_threshold = max(25.0, 0.20 * median_sharpness)

        filtered_sharp: list[dict] = []
        rejection_counts = {"NEAR_DUPLICATE": 0, "MOTION_BLUR": 0}

        for d in detected_frames:
            if d["metrics"]["blur_score"] < blur_threshold:
                rejection_counts["MOTION_BLUR"] += 1
            else:
                filtered_sharp.append(d)

        # Fallback if too many filtered by blur
        if len(filtered_sharp) < min_target_views:
            detected_sorted = sorted(detected_frames, key=lambda x: x["metrics"]["blur_score"], reverse=True)
            filtered_sharp = detected_sorted[: min_target_views * 2]
            rejection_counts["MOTION_BLUR"] = len(detected_frames) - len(filtered_sharp)

        # 2. Diversity Bucketing & Duplicate Rejection
        diag = np.hypot(w, h)
        min_pixel_dist = 0.065 * diag

        sector_groups: dict[str, list[dict]] = {
            s: [] for s in ["TL", "TC", "TR", "ML", "C", "MR", "BL", "BC", "BR"]
        }
        for d in filtered_sharp:
            sector_groups[d["metrics"]["sector"]].append(d)

        selected: list[dict] = []

        # First pass: Pick the sharpest view from each non-empty sector (guarantees spatial coverage)
        for sec in ["C", "TL", "TR", "BL", "BR", "TC", "BC", "ML", "MR"]:
            items = sector_groups[sec]
            if items:
                items.sort(key=lambda x: x["metrics"]["blur_score"], reverse=True)
                selected.append(items[0])

        # Second pass: Greedy addition based on spatial, angular, and scale distance
        for d in filtered_sharp:
            if d in selected:
                continue
            if len(selected) >= max_target_views:
                rejection_counts["NEAR_DUPLICATE"] += 1
                continue

            cx, cy = d["metrics"]["center"]
            area = d["metrics"]["area"]
            angle = d["metrics"]["angle_deg"]

            is_duplicate = False
            for s in selected:
                scx, scy = s["metrics"]["center"]
                s_area = s["metrics"]["area"]
                s_angle = s["metrics"]["angle_deg"]

                dist = np.hypot(cx - scx, cy - scy)
                area_ratio_diff = abs(area - s_area) / max(area, s_area, 1.0)
                angle_diff = min(abs(angle - s_angle), 180.0 - abs(angle - s_angle))

                if dist < min_pixel_dist and area_ratio_diff < 0.20 and angle_diff < 12.0:
                    is_duplicate = True
                    break

            if is_duplicate:
                rejection_counts["NEAR_DUPLICATE"] += 1
            else:
                selected.append(d)

        selected.sort(key=lambda x: (x.get("dataset_id", ""), x["frame_index"]))
        return selected, rejection_counts

    def _detect_checkerboards_in_dataset(
        self,
        dataset_id: str,
        cols: int,
        rows: int,
        square_size: float,
    ) -> Tuple[list[dict], tuple[int, int], str, int, Path]:
        """Detects checkerboard corners across a dataset and returns extracted frame dicts."""
        dataset_dir = settings.EXTRACTED_DIR / dataset_id
        if not dataset_dir.exists():
            fallback = settings.FALLBACK_DATA_DIR / "extracted" / dataset_id
            if fallback.exists():
                dataset_dir = fallback
            else:
                raise FileNotFoundError(f"Dataset '{dataset_id}' not found in storage.")

        frames_dir = dataset_dir / "frames"
        if not frames_dir.exists() and (dataset_dir / "images").exists():
            frames_dir = dataset_dir / "images"

        if not frames_dir.exists():
            raise FileNotFoundError(f"Frames directory not found in '{dataset_dir}'.")

        frame_paths = sorted([
            p for p in frames_dir.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ])

        if len(frame_paths) < 3:
            raise ValueError(
                f"Insufficient frames found for calibration in '{dataset_id}' ({len(frame_paths)} found, minimum 3 required)."
            )

        device_model = "Unknown Device"
        manifest_path = dataset_dir / "manifest.json"
        if manifest_path.exists():
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    m = json.load(f)
                    device_model = m.get("device", {}).get("model") or m.get("device", {}).get("market_name", "Unknown")
            except Exception:
                pass

        objp = np.zeros((cols * rows, 3), np.float32)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size

        objp_rot = np.zeros((rows * cols, 3), np.float32)
        objp_rot[:, :2] = np.mgrid[0:rows, 0:cols].T.reshape(-1, 2) * square_size

        # For large phone recordings (> 200 frames), subsample temporally by step=2
        # For small test datasets (<= 200 frames), evaluate every single frame
        step = 2 if len(frame_paths) > 200 else 1
        evaluated_frame_indices = list(range(0, len(frame_paths), step))

        detected_frames: list[dict] = []
        image_size: Optional[tuple[int, int]] = None
        subpix_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

        for idx in evaluated_frame_indices:
            frame_path = frame_paths[idx]
            img = cv2.imread(str(frame_path))
            if img is None:
                continue

            h, w = img.shape[:2]
            if image_size is None:
                image_size = (w, h)

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            used_objp = objp

            # Primary corner detection
            found, corners = cv2.findChessboardCornersSB(
                gray, (cols, rows), cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY
            )

            if not found or corners is None:
                found, corners = cv2.findChessboardCorners(
                    gray, (cols, rows),
                    cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
                )
                if found and corners is not None:
                    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), subpix_criteria)

            # Rotated orientation check (portrait vs landscape)
            if (not found or corners is None) and cols != rows:
                found_rot, corners_rot = cv2.findChessboardCornersSB(
                    gray, (rows, cols), cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY
                )
                if not found_rot or corners_rot is None:
                    found_rot, corners_rot = cv2.findChessboardCorners(
                        gray, (rows, cols),
                        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
                    )
                    if found_rot and corners_rot is not None:
                        corners_rot = cv2.cornerSubPix(gray, corners_rot, (11, 11), (-1, -1), subpix_criteria)

                if found_rot and corners_rot is not None:
                    found = True
                    corners = corners_rot
                    used_objp = objp_rot

            if found and corners is not None:
                metrics = self._extract_frame_features(corners, gray, w, h)
                detected_frames.append({
                    "dataset_id": dataset_id,
                    "frame_index": idx,
                    "frame_name": frame_path.name,
                    "corners": corners,
                    "objp": used_objp,
                    "metrics": metrics,
                })

        if len(detected_frames) < 3 or image_size is None:
            raise ValueError(
                f"Could not detect checkerboard ({cols}x{rows}) in enough views for '{dataset_id}'. "
                f"Detected in only {len(detected_frames)} frames. Minimum 3 required."
            )

        return detected_frames, image_size, device_model, len(frame_paths), dataset_dir

    @staticmethod
    def _run_calibration_optimization(
        selected_frames: list[dict],
        image_size: tuple[int, int],
        flags: int,
    ) -> dict:
        """Runs OpenCV camera calibration with specified flags, outlier rejection, and refinement."""
        objpoints = [d["objp"] for d in selected_frames]
        imgpoints = [d["corners"] for d in selected_frames]

        ret_rmse, K, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            objpoints,
            imgpoints,
            image_size,
            None,
            None,
            flags=flags,
        )

        # Compute Per-View Reprojection Residuals
        view_errors: list[float] = []
        for i in range(len(selected_frames)):
            imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist_coeffs)
            pts_orig = imgpoints[i].reshape(-1, 2).astype(np.float64)
            pts_proj = imgpoints2.reshape(-1, 2).astype(np.float64)
            err = float(np.sqrt(np.mean(np.sum((pts_orig - pts_proj) ** 2, axis=1))))
            view_errors.append(round(err, 4))

        mean_err = float(np.mean(view_errors))
        std_err = float(np.std(view_errors))
        outlier_thresh = float(min(1.5, max(0.85, mean_err + 2.5 * std_err)))

        inlier_indices: list[int] = []
        outlier_indices: list[int] = []
        per_view_errors: list[PerViewReprojectionError] = []

        for i, (sf, err) in enumerate(zip(selected_frames, view_errors)):
            is_outlier = err > outlier_thresh
            if is_outlier:
                outlier_indices.append(i)
                per_view_errors.append(
                    PerViewReprojectionError(
                        view_index=i,
                        frame_name=sf["frame_name"],
                        rmse_pixels=err,
                        is_outlier=True,
                        rejection_reason=f"Reprojection RMSE {err:.3f} px exceeds outlier threshold {outlier_thresh:.3f} px",
                    )
                )
            else:
                inlier_indices.append(i)
                per_view_errors.append(
                    PerViewReprojectionError(
                        view_index=i,
                        frame_name=sf["frame_name"],
                        rmse_pixels=err,
                        is_outlier=False,
                        rejection_reason=None,
                    )
                )

        # Refined Optimization preserving the exact distortion constraint flags
        if outlier_indices and len(inlier_indices) >= 10:
            in_objp = [objpoints[i] for i in inlier_indices]
            in_imgp = [imgpoints[i] for i in inlier_indices]
            ret_rmse_ref, K_ref, dist_coeffs_ref, rvecs_ref, tvecs_ref = cv2.calibrateCamera(
                in_objp, in_imgp, image_size, None, None, flags=flags
            )
            ret_rmse = ret_rmse_ref
            K = K_ref
            dist_coeffs = dist_coeffs_ref
            for idx_in_sub, i in enumerate(inlier_indices):
                pts2, _ = cv2.projectPoints(in_objp[idx_in_sub], rvecs_ref[idx_in_sub], tvecs_ref[idx_in_sub], K, dist_coeffs)
                pts_orig = in_imgp[idx_in_sub].reshape(-1, 2).astype(np.float64)
                pts_proj = pts2.reshape(-1, 2).astype(np.float64)
                ref_err = float(np.sqrt(np.mean(np.sum((pts_orig - pts_proj) ** 2, axis=1))))
                per_view_errors[i].rmse_pixels = round(ref_err, 4)

        return {
            "ret_rmse": float(ret_rmse),
            "K": K,
            "dist_coeffs": dist_coeffs,
            "rvecs": rvecs,
            "tvecs": tvecs,
            "per_view_errors": per_view_errors,
            "inlier_indices": inlier_indices,
            "outlier_indices": outlier_indices,
            "outlier_thresh": outlier_thresh,
        }

    def calibrate_dataset(self, request: CalibrationRequest) -> CalibrationResult:
        """Runs OpenCV camera calibration with image diversity selection, distortion constraints, and outlier diagnostics."""
        canonical_model, calib_flags = self.resolve_distortion_flags(request.distortion_model)

        cols = request.checkerboard.pattern_cols
        rows = request.checkerboard.pattern_rows
        square_size = request.checkerboard.square_size_mm / 1000.0  # meters

        all_dataset_ids = [request.dataset_id] + [
            ds for ds in request.additional_dataset_ids if ds != request.dataset_id
        ]

        detected_frames: list[dict] = []
        image_size: Optional[tuple[int, int]] = None
        device_model = "Unknown Device"
        total_frames_analyzed = 0
        primary_dataset_dir: Optional[Path] = None

        for idx_ds, ds_id in enumerate(all_dataset_ids):
            ds_detected, ds_size, ds_model, ds_total, ds_dir = self._detect_checkerboards_in_dataset(
                ds_id, cols, rows, square_size
            )
            if image_size is None:
                image_size = ds_size
                device_model = ds_model
                primary_dataset_dir = ds_dir
            elif ds_size != image_size:
                raise ValueError(
                    f"Cannot pool datasets with mismatched resolutions: {image_size} vs {ds_size} ({ds_id})."
                )
            detected_frames.extend(ds_detected)
            total_frames_analyzed += ds_total

        assert image_size is not None and primary_dataset_dir is not None
        result = self._calibrate_from_detected_frames(
            detected_frames=detected_frames,
            image_size=image_size,
            dataset_id=request.dataset_id,
            device_model=device_model,
            total_frames_analyzed=total_frames_analyzed,
            dataset_count=len(all_dataset_ids),
            distortion_model=canonical_model,
        )

        if request.save_as_active:
            self.save_calibration(result)
            if len(all_dataset_ids) == 1:
                try:
                    with open(primary_dataset_dir / "camera_calibration.json", "w", encoding="utf-8") as f:
                        json.dump(result.model_dump(), f, indent=2)
                except Exception:
                    pass

        return result

    def _calibrate_from_detected_frames(
        self,
        detected_frames: list[dict],
        image_size: tuple[int, int],
        dataset_id: str,
        device_model: str,
        total_frames_analyzed: int,
        dataset_count: int = 1,
        distortion_model: str = "FULL_5PARAM",
    ) -> CalibrationResult:
        """Selects diverse views from pre-detected checkerboards and optimizes camera parameters."""
        canonical_model, calib_flags = self.resolve_distortion_flags(distortion_model)
        w, h = image_size

        # Perform Diversity Selection (scale max_target_views when pooling datasets)
        max_views = 35 * max(1, dataset_count)
        selected_frames, rejection_counts = self._select_diverse_views(
            detected_frames, w, h, min_target_views=12, max_target_views=max_views
        )

        opt = self._run_calibration_optimization(selected_frames, image_size, flags=calib_flags)
        ret_rmse = opt["ret_rmse"]
        K = opt["K"]
        dist_coeffs = opt["dist_coeffs"]
        per_view_errors = opt["per_view_errors"]
        outlier_indices = opt["outlier_indices"]
        outlier_thresh = opt["outlier_thresh"]

        # Spatial Coverage & Diagnostics Calculation
        all_corners_selected = [d["corners"] for d in selected_frames]
        coverage_ratio = 0.0
        if all_corners_selected:
            flat_corners = np.vstack(all_corners_selected).reshape(-1, 2)
            hull = cv2.convexHull(flat_corners.astype(np.float32))
            hull_area = cv2.contourArea(hull)
            coverage_ratio = float(min(1.0, hull_area / (w * h)))

        # Sector distribution
        sector_distribution: dict[str, int] = {
            s: 0 for s in ["TL", "TC", "TR", "ML", "C", "MR", "BL", "BC", "BR"]
        }
        for sf in selected_frames:
            sec = sf["metrics"]["sector"]
            if sec in sector_distribution:
                sector_distribution[sec] += 1
        sectors_covered = sum(1 for c in sector_distribution.values() if c > 0)

        mean_sharpness = float(np.mean([sf["metrics"]["blur_score"] for sf in selected_frames]))

        rejection_summary = {
            "NEAR_DUPLICATE": rejection_counts.get("NEAR_DUPLICATE", 0),
            "MOTION_BLUR": rejection_counts.get("MOTION_BLUR", 0),
            "REPROJECTION_OUTLIER": len(outlier_indices),
        }
        total_rejected = sum(rejection_summary.values())

        diagnostics = CalibrationDiagnostics(
            total_views_analyzed=total_frames_analyzed,
            detected_views_count=len(detected_frames),
            selected_views_count=len(selected_frames),
            rejected_views_count=total_rejected,
            near_duplicate_count=rejection_summary["NEAR_DUPLICATE"],
            motion_blur_count=rejection_summary["MOTION_BLUR"],
            outlier_count=len(outlier_indices),
            mean_sharpness_score=round(mean_sharpness, 1),
            grid_coverage_ratio=float(round(coverage_ratio, 3)),
            sectors_covered_count=sectors_covered,
            sector_distribution=sector_distribution,
            rejection_summary=rejection_summary,
            outlier_threshold_px=round(outlier_thresh, 3),
        )

        # Quality assessment based on provisional target
        if ret_rmse <= 0.60 and len(selected_frames) - len(outlier_indices) >= 10:
            quality = "ACCEPTABLE_PROVISIONAL"
        elif ret_rmse <= 1.0:
            quality = "SUB_OPTIMAL_HIGH_REPROJECTION"
        else:
            quality = "POOR_HIGH_REPROJECTION_ERROR"

        k_flat = dist_coeffs.flatten().tolist()
        distortion = DistortionCoefficientsSchema(
            k1=float(k_flat[0]) if len(k_flat) > 0 else 0.0,
            k2=float(k_flat[1]) if len(k_flat) > 1 else 0.0,
            p1=float(k_flat[2]) if len(k_flat) > 2 else 0.0,
            p2=float(k_flat[3]) if len(k_flat) > 3 else 0.0,
            k3=float(k_flat[4]) if len(k_flat) > 4 else 0.0,
        )

        ds_label = dataset_id if dataset_count <= 1 else f"{dataset_id}_pooled_{dataset_count}"
        calib_id = f"calib_{ds_label}_{w}x{h}"
        return CalibrationResult(
            calibration_id=calib_id,
            dataset_id=ds_label,
            device_model=device_model,
            image_resolution=[w, h],
            camera_matrix=CameraMatrixSchema(
                fx=float(K[0, 0]),
                fy=float(K[1, 1]),
                cx=float(K[0, 2]),
                cy=float(K[1, 2]),
            ),
            distortion_coefficients=distortion,
            mean_reprojection_error_rmse=float(ret_rmse),
            per_view_errors=per_view_errors,
            valid_views_count=len(selected_frames) - len(outlier_indices),
            total_views_analyzed=total_frames_analyzed,
            grid_coverage_ratio=float(round(coverage_ratio, 3)),
            quality_assessment=quality,
            distortion_model=canonical_model,
            created_at=datetime.now(timezone.utc).isoformat(),
            diagnostics=diagnostics,
        )

    def evaluate_heldout_split(
        self,
        selected_frames: list[dict],
        image_size: tuple[int, int],
        distortion_model: str = "FULL_5PARAM",
        train_fraction: float = 0.70,
    ) -> dict:
        """
        Splits diverse views into train (70%) and held-out test (30%) sets deterministically,
        calibrates (K, D) on the train split under the requested distortion model, and
        evaluates reprojection RMSE on the held-out views via solvePnP (fixing K, D).
        """
        canonical_model, calib_flags = self.resolve_distortion_flags(distortion_model)
        n = len(selected_frames)
        if n < 5:
            raise ValueError(f"Need at least 5 diverse views for train/test split; got {n}.")

        # Deterministic evenly-spaced 70/30 split across the ordered diverse views
        n_test = max(1, int(round(n * (1.0 - train_fraction))))
        test_indices = set(np.linspace(1, n - 1, num=n_test, dtype=int).tolist())
        # Ensure exact n_test count if linspace collided
        if len(test_indices) < n_test:
            for idx in range(n):
                if idx not in test_indices:
                    test_indices.add(idx)
                if len(test_indices) == n_test:
                    break

        train_frames = [f for i, f in enumerate(selected_frames) if i not in test_indices]
        test_frames = [f for i, f in enumerate(selected_frames) if i in test_indices]

        opt = self._run_calibration_optimization(train_frames, image_size, flags=calib_flags)
        K = opt["K"]
        D = opt["dist_coeffs"]

        sq_errors_all: list[np.ndarray] = []
        test_view_rmses: list[float] = []
        for tf in test_frames:
            objp = tf["objp"].astype(np.float64)
            imgp = tf["corners"].reshape(-1, 2).astype(np.float64)
            ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            proj, _ = cv2.projectPoints(objp, rvec, tvec, K, D)
            proj_2d = proj.reshape(-1, 2).astype(np.float64)
            sq_err = np.sum((imgp - proj_2d) ** 2, axis=1)
            sq_errors_all.append(sq_err)
            test_view_rmses.append(float(np.sqrt(np.mean(sq_err))))

        if not sq_errors_all:
            raise RuntimeError("solvePnP failed on all held-out views.")

        heldout_rmse = float(np.sqrt(np.mean(np.concatenate(sq_errors_all))))
        k_flat = D.flatten().tolist()

        return {
            "distortion_model": canonical_model,
            "train_views": len(train_frames),
            "test_views": len(test_view_rmses),
            "train_rmse": float(opt["ret_rmse"]),
            "heldout_rmse": heldout_rmse,
            "heldout_per_view_rmses": test_view_rmses,
            "fx": float(K[0, 0]),
            "fy": float(K[1, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
            "k1": float(k_flat[0]) if len(k_flat) > 0 else 0.0,
            "k2": float(k_flat[1]) if len(k_flat) > 1 else 0.0,
            "p1": float(k_flat[2]) if len(k_flat) > 2 else 0.0,
            "p2": float(k_flat[3]) if len(k_flat) > 3 else 0.0,
            "k3": float(k_flat[4]) if len(k_flat) > 4 else 0.0,
        }

    def save_calibration(self, result: CalibrationResult) -> Path:
        """Saves calibration as active profile.

        Synthetic calibration runs (identified by a calibration_id containing
        "synthetic") are not persisted as the global active profile to avoid
        unintentionally overwriting real results. They are still written to the
        calibration directory for completeness but with a different filename.
        """
        self.calib_dir.mkdir(parents=True, exist_ok=True)
        # Updated calibration persistence logic.
        # Save calibration result, separating synthetic profiles.
        # This method replaces previous duplicated implementations.
        # Write synthetic profile separately for completeness.
        if "synthetic" in result.calibration_id.lower():
            synthetic_path = self.calib_dir / f"synthetic_{result.calibration_id}.json"
            with open(synthetic_path, "w", encoding="utf-8") as f:
                json.dump(result.model_dump(), f, indent=2)
            return synthetic_path

        # Always update active_calibration.json to point to the latest real verified result.
        active_path = self.calib_dir / "active_calibration.json"
        with open(active_path, "w", encoding="utf-8") as f:
            json.dump(result.model_dump(), f, indent=2)
        return active_path

    def adapt_camera_matrix(
        self,
        calib: CalibrationResult,
        target_width: Optional[int] = None,
        target_height: Optional[int] = None,
        mode: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Adapts calibrated camera matrix K and distortion D from the profile resolution
        to a target recorded image resolution.
        
        Modes:
          - 'resize': Pure image resizing / scaling.
                      fx' = fx * (W/W0), fy' = fy * (H/H0),
                      cx' = cx * (W/W0), cy' = cy * (H/H0).
          - 'crop':   Sensor center-crop (e.g. 1920x1440 4:3 to 1920x1080 16:9).
                      fx' = fx, fy' = fy,
                      cx' = cx - (W0 - W)/2, cy' = cy - (H0 - H)/2.
          - None:     Auto-detects:
                      * If target == profile: exact match.
                      * If aspect ratio matches (within 1%): auto 'resize'.
                      * If one dimension matches and other is smaller: auto 'crop'.
                      * Otherwise: raises ValueError (ambiguous mode).
        """
        K_orig = np.array([
            [calib.camera_matrix.fx, 0.0, calib.camera_matrix.cx],
            [0.0, calib.camera_matrix.fy, calib.camera_matrix.cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        D_orig = np.array([
            calib.distortion_coefficients.k1,
            calib.distortion_coefficients.k2,
            calib.distortion_coefficients.p1,
            calib.distortion_coefficients.p2,
            calib.distortion_coefficients.k3,
        ], dtype=np.float64)

        if target_width is None or target_height is None:
            return K_orig, D_orig

        W0, H0 = calib.image_resolution[0], calib.image_resolution[1]
        W, H = int(target_width), int(target_height)

        if W == W0 and H == H0:
            return K_orig, D_orig

        # Auto-detection if mode is not explicitly specified
        effective_mode = mode
        if effective_mode is None:
            aspect_orig = W0 / float(H0)
            aspect_target = W / float(H)
            if abs(aspect_orig - aspect_target) < 0.01:
                effective_mode = "resize"
            elif (W == W0 and H < H0) or (H == H0 and W < W0):
                effective_mode = "crop"
            else:
                raise ValueError(
                    f"Image resolution ({W}x{H}) does not match calibration profile ({W0}x{H0}) "
                    f"and adaptation mode is unknown. Specify 'crop' or 'resize', or recalibrate at native resolution."
                )

        if effective_mode == "resize":
            sx = W / float(W0)
            sy = H / float(H0)
            K_adapted = np.array([
                [K_orig[0, 0] * sx, 0.0, K_orig[0, 2] * sx],
                [0.0, K_orig[1, 1] * sy, K_orig[1, 2] * sy],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            return K_adapted, D_orig.copy()

        elif effective_mode == "crop":
            x_offset = (W0 - W) / 2.0
            y_offset = (H0 - H) / 2.0
            K_adapted = np.array([
                [K_orig[0, 0], 0.0, K_orig[0, 2] - x_offset],
                [0.0, K_orig[1, 1], K_orig[1, 2] - y_offset],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            return K_adapted, D_orig.copy()

        else:
            raise ValueError(
                f"Unsupported adaptation mode '{effective_mode}'. Supported modes: 'crop', 'resize'."
            )

    def get_active_calibration(self) -> Optional[CalibrationResult]:
        """Load the currently active calibration profile.

        If the stored ``active_calibration.json`` corresponds to a synthetic
        calibration, the method falls back to the most recent real calibration
        found in the extracted dataset directories.
        """
        file_path = self.calib_dir / "active_calibration.json"
        if not file_path.exists():
            return None
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if not data.get("diagnostics"):
                    data["diagnostics"] = None
                result = CalibrationResult(**data)
                if "synthetic" in result.calibration_id.lower():
                    # Search for real calibrations.
                    real_results: list[CalibrationResult] = []
                    for dataset_dir in settings.EXTRACTED_DIR.iterdir():
                        calib_path = dataset_dir / "camera_calibration.json"
                        if not calib_path.is_file():
                            continue
                        try:
                            with open(calib_path, "r", encoding="utf-8") as cf:
                                cdata = json.load(cf)
                                if not cdata.get("diagnostics"):
                                    cdata["diagnostics"] = None
                                cand = CalibrationResult(**cdata)
                                if "synthetic" not in cand.calibration_id.lower():
                                    real_results.append(cand)
                        except Exception:
                            continue
                    if real_results:
                        real_results.sort(key=lambda r: r.created_at, reverse=True)
                        return real_results[0]
                return result
        except Exception:
            return None


calibration_service = CalibrationService()
