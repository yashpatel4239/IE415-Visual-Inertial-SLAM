import math
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R_sci

from backend.app.core.config import settings
from backend.app.models.schemas import EsEkfRequest
from backend.app.services.es_ekf_service import es_ekf_service


def _require_dataset(dataset_id: str) -> None:
    if not (settings.EXTRACTED_DIR / dataset_id).exists() and not (
        settings.FALLBACK_DATA_DIR / "extracted" / dataset_id
    ).exists():
        pytest.skip(f"Real dataset '{dataset_id}' not present in F: or fallback storage.")


class TestEsEkfMathematics:
    """Verifies numerical and algebraic correctness of continuous-to-discrete Q_k, SO(3) Jacobians, and Joseph updates."""

    def test_process_noise_symmetry_and_positive_definiteness(self):
        """Verifies discrete coupled process noise matrix Q_k is strictly symmetric and positive-definite."""
        dt = 0.0025  # 400 Hz IMU
        Q_k = es_ekf_service.compute_continuous_process_noise(dt)

        assert Q_k.shape == (15, 15)

        # Symmetry: ||Q_k - Q_k^T|| == 0
        np.testing.assert_allclose(Q_k, Q_k.T, atol=1e-15)

        # Strict positive-definiteness
        eigvals = np.linalg.eigvalsh(Q_k)
        assert np.all(eigvals > 0), f"Minimum eigenvalue {np.min(eigvals)} must be strictly positive"
        assert np.min(eigvals) > 1e-16

        # Coupled cross-covariances must be non-zero
        assert abs(Q_k[0, 3]) > 1e-12  # Position - Velocity coupling
        assert abs(Q_k[0, 9]) > 1e-18  # Position - Accel bias coupling
        assert abs(Q_k[6, 12]) > 1e-18 # Attitude - Gyro bias coupling

    def test_so3_log_exp_consistency(self):
        """Verifies Log(Exp(v)) = v for Lie algebra so(3)."""
        np.random.seed(123)
        for _ in range(50):
            axis = np.random.uniform(-1.0, 1.0, 3)
            axis /= np.linalg.norm(axis)
            angle = np.radians(np.random.uniform(0.1, 85.0))
            omega = axis * angle

            R = es_ekf_service.so3_exp(omega)
            recovered_omega = es_ekf_service.so3_log(R)

            np.testing.assert_allclose(recovered_omega, omega, atol=1e-8)

    def test_left_jacobian_inverse_taylor_and_closed_form(self):
        """Verifies Left Jacobian inverse J_l^{-1}(r) against finite difference perturbations."""
        # For r = Log(R^T R_meas), perturb R by Exp(delta_theta):
        # r(delta_theta) = Log(Exp(-delta_theta) R^T R_meas)
        # Numerical Jacobian: d r / d delta_theta approx -J_l^{-1}(r_0)
        np.random.seed(456)
        r0_axis = np.array([0.2, -0.5, 0.4])
        r0_axis /= np.linalg.norm(r0_axis)
        r0 = r0_axis * np.radians(12.0)
        R_err0 = es_ekf_service.so3_exp(r0)

        J_inv_analytic = es_ekf_service.left_jacobian_inv(r0)

        eps = 1e-7
        J_num = np.zeros((3, 3))
        for col in range(3):
            d_theta = np.zeros(3)
            d_theta[col] = eps
            # Perturbed: R_err = Exp(-d_theta) * R_err0
            R_pert = es_ekf_service.so3_exp(-d_theta) @ R_err0
            r_pert = es_ekf_service.so3_log(R_pert)
            J_num[:, col] = (r_pert - r0) / eps

        # J_num matches -J_inv_analytic
        np.testing.assert_allclose(J_num, -J_inv_analytic, atol=1e-5)

    def test_joseph_form_reduces_covariance(self):
        """Verifies Kalman measurement update strictly contracts uncertainty and preserves positive-definiteness."""
        P_prior = np.diag([
            0.1, 0.1, 0.1,
            0.05, 0.05, 0.05,
            0.01, 0.01, 0.01,
            0.001, 0.001, 0.001,
            0.0001, 0.0001, 0.0001
        ]).astype(np.float64)

        # Measurement observing position
        H = np.zeros((3, 15))
        H[0:3, 0:3] = np.eye(3)
        R_cov = np.eye(3) * 0.01

        S = H @ P_prior @ H.T + R_cov
        K = P_prior @ H.T @ np.linalg.inv(S)

        I_KH = np.eye(15) - K @ H
        P_post = I_KH @ P_prior @ I_KH.T + K @ R_cov @ K.T
        P_post = 0.5 * (P_post + P_post.T)

        # Uncertainty contraction
        assert np.trace(P_post[0:3, 0:3]) < np.trace(P_prior[0:3, 0:3])

        # Strict positive-definiteness preserved
        eig_post = np.linalg.eigvalsh(P_post)
        assert np.all(eig_post > 0)
        assert np.min(eig_post) > 0.9 * np.min(np.linalg.eigvalsh(P_prior))


class TestEsEkfRealDataset:
    dataset_id = "dataset_20261102_215815"

    def test_real_dataset_es_ekf_fusion(self):
        _require_dataset(self.dataset_id)
        req = EsEkfRequest(dataset_id=self.dataset_id)
        res = es_ekf_service.run_filter(req)

        assert res.status == "SUCCESS"
        assert res.dataset_id == self.dataset_id
        assert res.total_states > 500
        assert res.aruco_updates_count >= 500
        assert len(res.final_gyro_bias) == 3
        assert len(res.final_accel_bias) == 3

        # State integrity checks
        p_final = res.trajectory[-1].position
        assert len(p_final) == 3
        assert not any(math.isnan(x) or math.isinf(x) for x in p_final)

        # Disclaimers present
        assert res.r_cb_status == "CANDIDATE_PENDING_REVIEW"
        assert res.t_cb_status in ("EXPLICIT_ZERO_LEVER_ARM_ASSUMPTION", "EXPLICITLY_UNESTIMATED")
