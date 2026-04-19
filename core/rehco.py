import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_val_score, train_test_split
import xgboost as xgb
import warnings
import os
from core.runtime_profile import (
    PIN_MEMORY,
    RECOMMENDED_DATALOADER_WORKERS,
    RECOMMENDED_INFERENCE_BATCH_SIZE,
    RECOMMENDED_XGB_DEVICE,
    RECOMMENDED_XGB_N_JOBS,
    autocast_context,
    configure_runtime_profile,
    make_grad_scaler,
)
from core.utils import set_seed

warnings.filterwarnings('ignore')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
RUNTIME_PROFILE = configure_runtime_profile()


class SmoothPinballLoss(nn.Module):
    def __init__(self, quantiles=[0.25, 0.5, 0.75], beta=0.1):
        super().__init__()
        self.quantiles = quantiles
        self.beta = beta

    def forward(self, preds, target, sample_weight=None, reduction="mean"):
        loss = 0.0
        for i, q in enumerate(self.quantiles):
            error = target - preds[:, i]
            huber_penalty = nn.functional.huber_loss(
                preds[:, i],
                target,
                reduction='none',
                delta=self.beta,
            )
            multiplier = torch.where(
                error > 0,
                torch.tensor(q, device=preds.device),
                torch.tensor(1.0 - q, device=preds.device),
            )
            loss += multiplier * huber_penalty
        loss = loss / len(self.quantiles)
        if sample_weight is not None:
            loss = loss * sample_weight
        if reduction == "none":
            return loss
        return loss.mean()


class ResBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.net(x)
        return self.relu(x + out)


class RegressionNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_blocks=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout) for _ in range(num_blocks)])
        self.pred_quantiles = nn.Linear(hidden_dim, 3)

    def encode(self, x):
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return h

    def forward(self, x):
        h = self.encode(x)
        return self.pred_quantiles(h)


class ReHCo(BaseEstimator, RegressorMixin):
    FIXED_PROTOCOL = {
        'unlabeled_batch_ratio': 0.5,
        'inc_trees': 15,
        'unc_sample_size': 5000,
        'update_schedule': 'mid_late',
        'use_validation_guidance': True,
        'use_validation_mutual_guidance': True,
        'internal_val_ratio': 0.05,
        'min_internal_val_samples': 8,
        'mutual_update_shrinkage': 1.0,
        'fusion_mode': 'global_alpha',
        'fusion_folds': 3,
        'fusion_eps': 0.05,
        'fusion_shrinkage': 1.0,
        'reliability_l2': 1e-2,
        'reliability_shrinkage': 0.5,
        'reliability_min_weight': 0.05,
        'reliability_blend': 0.2,
        'uncertainty_alignment_weight': 0.05,
        'conf_percentile': 30,
    }
    LEGACY_FIXED_KWARGS = {
        'unlabeled_batch_ratio',
        'inc_trees',
        'unc_sample_size',
        'update_schedule',
        'use_validation_guidance',
        'use_validation_mutual_guidance',
        'internal_val_ratio',
        'min_internal_val_samples',
        'mutual_update_shrinkage',
        'fusion_mode',
        'fusion_folds',
        'fusion_eps',
        'fusion_shrinkage',
        'reliability_l2',
        'reliability_shrinkage',
        'reliability_min_weight',
        'reliability_blend',
        'uncertainty_alignment_weight',
        'conf_percentile',
    }

    def __init__(
        self,
        use_mutual_update=True,
        use_ensemble=True,
        enable_nn_to_xgb=None,
        enable_xgb_to_nn=None,
        use_unlabeled_data=True,
        xgb_params=None,
        hidden_dim=128,
        num_blocks=2,
        dropout=0.1,
        lr=1e-3,
        batch_size=256,
        epochs=100,
        adversarial_weight=1.0,
        unlabeled_weight_ratio=0.5,
        standardize_input=True,
        pinball_beta=0.1,
        use_reliability_gate=True,
        fusion_l2=1e-2,
        alpha_min=0.1,
        alpha_complement_shrink=0.7,
        selfsup_pretrain_mode='masked_denoise',
        selfsup_pretrain_epochs=20,
        selfsup_mask_ratio=0.3,
        random_state=42,
        verbose=False,
        track_pseudo_error=False,
        **legacy_kwargs,
    ):
        unknown_legacy = set(legacy_kwargs) - self.LEGACY_FIXED_KWARGS
        if unknown_legacy:
            raise TypeError(f"Unexpected ReHCo kwargs: {sorted(unknown_legacy)}")

        self.use_mutual_update = use_mutual_update
        self.use_ensemble = use_ensemble
        self.use_unlabeled_data = use_unlabeled_data
        # Directional controls default to the historical "mutual update" switch.
        if enable_nn_to_xgb is None:
            enable_nn_to_xgb = use_mutual_update
        if enable_xgb_to_nn is None:
            enable_xgb_to_nn = use_mutual_update
        self.enable_nn_to_xgb = enable_nn_to_xgb
        self.enable_xgb_to_nn = enable_xgb_to_nn
        self.xgb_params = xgb_params if xgb_params else {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'n_jobs': RECOMMENDED_XGB_N_JOBS,
            'tree_method': 'hist',
            'device': RECOMMENDED_XGB_DEVICE,
            'random_state': random_state,
        }
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.adversarial_weight = adversarial_weight
        self.unlabeled_weight_ratio = unlabeled_weight_ratio
        self.unlabeled_batch_ratio = self.FIXED_PROTOCOL['unlabeled_batch_ratio']
        self.inc_trees = self.FIXED_PROTOCOL['inc_trees']
        self.unc_sample_size = self.FIXED_PROTOCOL['unc_sample_size']
        self.update_schedule = self.FIXED_PROTOCOL['update_schedule']
        self.standardize_input = standardize_input
        self.pinball_beta = pinball_beta
        self.conf_percentile = self.FIXED_PROTOCOL['conf_percentile']
        self.use_reliability_gate = use_reliability_gate
        self.use_validation_guidance = self.FIXED_PROTOCOL['use_validation_guidance']
        self.use_validation_mutual_guidance = self.FIXED_PROTOCOL['use_validation_mutual_guidance']
        self.internal_val_ratio = self.FIXED_PROTOCOL['internal_val_ratio']
        self.min_internal_val_samples = self.FIXED_PROTOCOL['min_internal_val_samples']
        self.mutual_update_shrinkage = self.FIXED_PROTOCOL['mutual_update_shrinkage']
        self.fusion_mode = self.FIXED_PROTOCOL['fusion_mode']
        self.fusion_folds = self.FIXED_PROTOCOL['fusion_folds']
        self.fusion_eps = self.FIXED_PROTOCOL['fusion_eps']
        self.fusion_l2 = fusion_l2
        self.fusion_shrinkage = self.FIXED_PROTOCOL['fusion_shrinkage']
        self.reliability_l2 = self.FIXED_PROTOCOL['reliability_l2']
        self.reliability_shrinkage = self.FIXED_PROTOCOL['reliability_shrinkage']
        self.reliability_min_weight = self.FIXED_PROTOCOL['reliability_min_weight']
        self.reliability_blend = self.FIXED_PROTOCOL['reliability_blend']
        self.uncertainty_alignment_weight = self.FIXED_PROTOCOL['uncertainty_alignment_weight']
        self.alpha_min = alpha_min
        self.alpha_complement_shrink = alpha_complement_shrink
        self.selfsup_pretrain_mode = selfsup_pretrain_mode
        self.selfsup_pretrain_epochs = selfsup_pretrain_epochs
        self.selfsup_mask_ratio = selfsup_mask_ratio
        self.random_state = random_state
        self.verbose = verbose
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()
        self.xgb_model = None
        self.nn_model = None
        self.xgb_r2 = 0.0
        self.nn_r2 = 0.0
        self.track_pseudo_error = track_pseudo_error
        self.history_epochs = []
        self.history_pseudo_error = []
        self.history_homo_error = []
        self.fusion_requested_mode_ = self.fusion_mode
        self.fusion_effective_mode_ = 'static_equal'
        self.fusion_global_alpha_ = 0.5
        self.fusion_beta_ = None
        self.fusion_stats_ = None
        self.fusion_fallback_reason_ = 'not_calibrated'
        self.fusion_oof_metrics_ = {}
        self.reliability_beta_ = None
        self.reliability_stats_ = None
        self.reliability_risk_model_ = None
        self.reliability_risk_scale_ = 1.0
        self.reliability_fallback_reason_ = 'not_calibrated'
        self.reliability_metrics_ = {}
        self.gate_strength_ = 1.0
        self.pseudo_blend_alpha_ = 0.7
        self.nn_to_xgb_update_scale_ = 1.0
        self.xgb_to_nn_distill_scale_ = 1.0
        self.mutual_update_fallback_reason_ = 'not_calibrated'
        self.mutual_update_metrics_ = {}
        self.branch_oof_fallback_reason_ = 'not_calibrated'
        self.branch_oof_metrics_ = {}

    @staticmethod
    def _sigmoid(x):
        x = np.clip(x, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-x))

    def _fusion_eps_abs(self):
        if not hasattr(self.scaler_y, "scale_"):
            return float(self.fusion_eps)
        return float(self.fusion_eps) * max(1e-8, float(self.scaler_y.scale_[0]))

    def _global_alpha_closed_form(self, nn_pred, xgb_pred, y_true):
        diff = nn_pred - xgb_pred
        denom = float(np.dot(diff, diff))
        if denom <= 1e-12:
            return None
        alpha = float(np.dot(y_true - xgb_pred, diff) / denom)
        return float(0.5 + self.fusion_shrinkage * (alpha - 0.5))

    def _finalize_alpha(self, alpha_raw, nn_pred, xgb_pred, y_true):
        if alpha_raw is None:
            return None, {}

        alpha = float(alpha_raw)
        nn_rmse = float(np.sqrt(np.mean((y_true - nn_pred) ** 2)))
        xgb_rmse = float(np.sqrt(np.mean((y_true - xgb_pred) ** 2)))
        raw_pred = alpha * nn_pred + (1.0 - alpha) * xgb_pred
        raw_fusion_rmse = float(np.sqrt(np.mean((y_true - raw_pred) ** 2)))
        complement_active = raw_fusion_rmse < min(nn_rmse, xgb_rmse)

        if complement_active:
            alpha = 0.5 + self.alpha_complement_shrink * (alpha - 0.5)

        lower = float(np.clip(self.alpha_min, 0.0, 0.5))
        upper = 1.0 - lower
        alpha = float(np.clip(alpha, lower, upper))
        final_pred = alpha * nn_pred + (1.0 - alpha) * xgb_pred
        final_fusion_rmse = float(np.sqrt(np.mean((y_true - final_pred) ** 2)))
        return alpha, {
            "alpha_raw": float(alpha_raw),
            "alpha_final": alpha,
            "alpha_min": lower,
            "alpha_complement_shrink": float(self.alpha_complement_shrink),
            "complement_active": bool(complement_active),
            "nn_rmse": nn_rmse,
            "xgb_rmse": xgb_rmse,
            "raw_fusion_rmse": raw_fusion_rmse,
            "final_fusion_rmse": final_fusion_rmse,
        }

    def _build_signal_stats(self, nn_pred, nn_iqr, xgb_pred):
        disagreement = np.abs(nn_pred - xgb_pred)
        stats = {
            "u_mean": float(np.mean(-nn_iqr)),
            "u_std": float(np.std(-nn_iqr) + 1e-6),
            "d_mean": float(np.mean(disagreement)),
            "d_std": float(np.std(disagreement) + 1e-6),
        }
        return stats, disagreement

    def _standardize_signal_features(self, nn_pred, nn_iqr, xgb_pred, stats):
        disagreement = np.abs(nn_pred - xgb_pred)
        z_u = (-nn_iqr - stats["u_mean"]) / stats["u_std"]
        z_d = (disagreement - stats["d_mean"]) / stats["d_std"]
        return z_u, z_d, disagreement

    def _predict_validation_reliability(self, nn_pred, nn_iqr, xgb_pred):
        if self.reliability_beta_ is None or not self.reliability_stats_:
            return None

        z_u, z_d, _ = self._standardize_signal_features(
            nn_pred,
            nn_iqr,
            xgb_pred,
            self.reliability_stats_,
        )
        logits = (
            self.reliability_beta_[0]
            + self.reliability_beta_[1] * z_u
            + self.reliability_beta_[2] * z_d
            + self.reliability_beta_[3] * z_u * z_d
        )
        reliability = self._sigmoid(logits)
        reliability = 0.5 + self.reliability_shrinkage * (reliability - 0.5)
        return np.clip(
            reliability,
            self.reliability_min_weight,
            1.0 - self.reliability_min_weight,
        )

    def _heuristic_reliability(self, nn_iqr):
        scale = float(np.median(nn_iqr) + 1e-6)
        reliability = np.exp(-nn_iqr / scale)
        return np.clip(
            reliability,
            self.reliability_min_weight,
            1.0 - self.reliability_min_weight,
        )

    @staticmethod
    def _rank_correlation(x, y):
        x = np.asarray(x, dtype=float).reshape(-1)
        y = np.asarray(y, dtype=float).reshape(-1)
        if len(x) < 3 or len(y) < 3:
            return 0.0
        if np.allclose(x, x[0]) or np.allclose(y, y[0]):
            return 0.0
        x_rank = np.argsort(np.argsort(x, kind="mergesort"), kind="mergesort").astype(float)
        y_rank = np.argsort(np.argsort(y, kind="mergesort"), kind="mergesort").astype(float)
        corr = np.corrcoef(x_rank, y_rank)[0, 1]
        if not np.isfinite(corr):
            return 0.0
        return float(corr)

    def _combined_nn_reliability(self, nn_pred, nn_iqr, xgb_pred):
        return self._heuristic_reliability(nn_iqr)

    def _predict_validation_risk(self, nn_iqr):
        nn_iqr = np.asarray(nn_iqr, dtype=float).reshape(-1)
        if len(nn_iqr) == 0:
            return np.array([], dtype=float)

        if self.reliability_risk_model_ is not None:
            pred_risk = np.asarray(self.reliability_risk_model_.predict(nn_iqr), dtype=float)
            pred_risk = pred_risk / max(1e-6, float(self.reliability_risk_scale_))
            pred_risk = (
                (1.0 - self.gate_strength_) * np.ones_like(pred_risk, dtype=float)
                + self.gate_strength_ * pred_risk
            )
        else:
            pred_risk = np.ones_like(nn_iqr, dtype=float)

        return np.clip(pred_risk, 1e-3, None)

    def _split_internal_validation(self, X_labeled, y_labeled):
        if not (self.use_validation_guidance or self.use_validation_mutual_guidance):
            return X_labeled, y_labeled, None, None

        n_samples = len(X_labeled)
        val_count = max(self.min_internal_val_samples, int(round(n_samples * self.internal_val_ratio)))
        if val_count >= n_samples:
            return X_labeled, y_labeled, None, None
        if (n_samples - val_count) < self.min_internal_val_samples:
            return X_labeled, y_labeled, None, None

        X_train, X_val, y_train, y_val = train_test_split(
            X_labeled,
            y_labeled,
            test_size=val_count,
            random_state=self.random_state,
            shuffle=True,
        )
        return X_train, y_train, X_val, y_val

    def _build_reference_bundle(self, X_ref, y_ref, source_name):
        if X_ref is None or y_ref is None or len(X_ref) < self.min_internal_val_samples:
            return None

        try:
            nn_pred, nn_iqr, xgb_pred = self.predict_components(X_ref)
        except Exception:
            return None

        y_true = np.asarray(y_ref, dtype=float).reshape(-1)
        alpha_raw = self._global_alpha_closed_form(nn_pred, xgb_pred, y_true)
        alpha, alpha_metrics = self._finalize_alpha(alpha_raw, nn_pred, xgb_pred, y_true)
        return {
            "y_true": y_true,
            "nn_pred": nn_pred,
            "nn_iqr": nn_iqr,
            "xgb_pred": xgb_pred,
            "nn_rmse": alpha_metrics.get("nn_rmse"),
            "xgb_rmse": alpha_metrics.get("xgb_rmse"),
            "alpha": alpha,
            "alpha_metrics": alpha_metrics,
            "source": source_name,
            "n_splits": 1,
        }

    def _reset_mutual_update_guidance(self, fallback_reason="default_static_mutual_update"):
        self.pseudo_blend_alpha_ = 0.7
        self.nn_to_xgb_update_scale_ = 1.0
        self.xgb_to_nn_distill_scale_ = 1.0
        self.mutual_update_fallback_reason_ = fallback_reason
        self.mutual_update_metrics_ = {}

    def _calibrate_validation_reliability(self, X_val, y_val):
        self.reliability_beta_ = None
        self.reliability_stats_ = None
        self.reliability_risk_model_ = None
        self.reliability_risk_scale_ = 1.0
        self.reliability_fallback_reason_ = "heuristic_reliability_only"
        self.reliability_metrics_ = {}
        self.gate_strength_ = 1.0
        if X_val is None or y_val is None or len(X_val) < self.min_internal_val_samples:
            return

        bundle = self._build_reference_bundle(X_val, y_val, "internal_validation")
        if not bundle:
            self.reliability_fallback_reason_ = "validation_reliability_unavailable"
            return

        instability = np.asarray(bundle["nn_iqr"], dtype=float).reshape(-1)
        abs_error = np.abs(
            np.asarray(bundle["y_true"], dtype=float).reshape(-1)
            - np.asarray(bundle["nn_pred"], dtype=float).reshape(-1)
        )
        rank_corr = max(0.0, self._rank_correlation(instability, abs_error))

        low_q, high_q = np.quantile(instability, [0.25, 0.75])
        low_mask = instability <= low_q
        high_mask = instability >= high_q
        low_error = float(abs_error[low_mask].mean()) if low_mask.any() else float(abs_error.mean())
        high_error = float(abs_error[high_mask].mean()) if high_mask.any() else float(abs_error.mean())

        alpha = float(np.clip(bundle.get("alpha", 0.5), 0.0, 1.0))
        error_scale = float(np.median(abs_error) + 1e-6)
        normalized_error = abs_error / error_scale
        calibration_mae = None
        baseline_mae = None
        quality = 0.0
        if np.unique(instability).size >= 3:
            risk_model = IsotonicRegression(increasing=True, out_of_bounds="clip")
            risk_model.fit(instability, normalized_error)
            self.reliability_risk_model_ = risk_model
            self.reliability_risk_scale_ = float(np.median(normalized_error) + 1e-6)
            risk_pred = np.asarray(risk_model.predict(instability), dtype=float)
            calibration_mae = float(np.mean(np.abs(risk_pred - normalized_error)))
            baseline_mae = float(
                np.mean(np.abs(np.full_like(normalized_error, normalized_error.mean()) - normalized_error))
            )
            if baseline_mae > 1e-6:
                quality = max(0.0, 1.0 - (calibration_mae / baseline_mae))
            self.reliability_fallback_reason_ = "validation_isotonic_risk_shrunk"
        else:
            self.reliability_risk_model_ = None
            self.reliability_risk_scale_ = 1.0
            self.reliability_fallback_reason_ = "validation_risk_uniform_fallback"

        self.gate_strength_ = float(np.clip(quality, 0.0, 1.0))
        self.reliability_metrics_ = {
            "guidance_source": bundle["source"],
            "gate_strength": self.gate_strength_,
            "gate_strength_alpha": alpha,
            "instability_error_rank_corr": float(rank_corr),
            "low_instability_mae": low_error,
            "high_instability_mae": high_error,
            "risk_error_scale": error_scale,
            "risk_calibration_mae": calibration_mae,
            "risk_baseline_mae": baseline_mae,
            "risk_quality": quality,
            "risk_model": (
                "isotonic"
                if self.reliability_risk_model_ is not None
                else "uniform_fallback"
            ),
        }
        return

    def _calibrate_validation_mutual_update(self, X_val, y_val):
        bundle = self._build_reference_bundle(X_val, y_val, "internal_validation")
        if not bundle or bundle.get("alpha") is None:
            self._reset_mutual_update_guidance("validation_guidance_unavailable")
            return

        alpha = float(np.clip(bundle["alpha"], 0.0, 1.0))
        self.pseudo_blend_alpha_ = alpha
        self.nn_to_xgb_update_scale_ = alpha
        self.xgb_to_nn_distill_scale_ = 1.0 - alpha
        self.mutual_update_fallback_reason_ = "validation_branch_guided"
        self.mutual_update_metrics_ = {
            "guidance_source": bundle["source"],
            "nn_val_rmse": float(bundle["nn_rmse"]),
            "xgb_val_rmse": float(bundle["xgb_rmse"]),
            "pseudo_blend_alpha": alpha,
            "nn_to_xgb_update_scale": self.nn_to_xgb_update_scale_,
            "xgb_to_nn_distill_scale": self.xgb_to_nn_distill_scale_,
        }
        return

    def _calibrate_fusion(self, X_labeled, y_labeled, oof_bundle=None):
        self.fusion_effective_mode_ = "static_equal"
        self.fusion_fallback_reason_ = "not_calibrated"
        self.fusion_global_alpha_ = 0.5
        self.fusion_beta_ = None
        self.fusion_stats_ = None
        self.fusion_oof_metrics_ = {}

        if not self.use_ensemble or len(X_labeled) < 8:
            self.fusion_fallback_reason_ = "insufficient_calibration_samples"
            return

        if oof_bundle is not None:
            nn_pred = np.asarray(oof_bundle["nn_pred"], dtype=float).reshape(-1)
            nn_iqr = np.asarray(oof_bundle["nn_iqr"], dtype=float).reshape(-1)
            xgb_pred = np.asarray(oof_bundle["xgb_pred"], dtype=float).reshape(-1)
            y_true = np.asarray(oof_bundle["y_true"], dtype=float).reshape(-1)
            self.fusion_oof_metrics_["calibration_source"] = oof_bundle.get("source", "reference_bundle")
            self.fusion_oof_metrics_["reference_splits"] = int(oof_bundle.get("n_splits", 1))
        else:
            try:
                nn_pred, nn_iqr, xgb_pred = self.predict_components(X_labeled)
            except Exception:
                self.fusion_fallback_reason_ = "component_prediction_failed"
                return
            y_true = np.asarray(y_labeled, dtype=float).reshape(-1)
            self.fusion_oof_metrics_["calibration_source"] = "training_in_sample"

        static_pred = 0.5 * nn_pred + 0.5 * xgb_pred
        self.fusion_oof_metrics_["static_equal_rmse"] = float(np.sqrt(np.mean((y_true - static_pred) ** 2)))

        alpha_raw = self._global_alpha_closed_form(nn_pred, xgb_pred, y_true)
        alpha, alpha_metrics = self._finalize_alpha(alpha_raw, nn_pred, xgb_pred, y_true)
        if alpha is None:
            self.fusion_fallback_reason_ = "degenerate_global_alpha"
            return

        self.fusion_global_alpha_ = alpha
        global_pred = alpha * nn_pred + (1.0 - alpha) * xgb_pred
        self.fusion_oof_metrics_["global_alpha_rmse"] = float(np.sqrt(np.mean((y_true - global_pred) ** 2)))
        self.fusion_oof_metrics_.update(alpha_metrics)

        if self.fusion_requested_mode_ == "static_equal":
            self.fusion_effective_mode_ = "static_equal"
            self.fusion_fallback_reason_ = "requested_static_equal"
            return

        if self.fusion_requested_mode_ == "global_alpha":
            self.fusion_effective_mode_ = "global_alpha"
            self.fusion_fallback_reason_ = "global_alpha_calibrated"
            return
        self.fusion_effective_mode_ = "global_alpha"
        self.fusion_fallback_reason_ = "dynamic_removed_using_global_alpha"

    def _predict_components_scaled(self, X):
        X_sc = self.scaler_x.transform(X) if self.standardize_input else X

        if self.xgb_model is None or self.nn_model is None:
            raise RuntimeError("Not fitted")

        self.nn_model.eval()
        nn_median_batches = []
        nn_iqr_batches = []
        X_tensor = torch.tensor(X_sc, dtype=torch.float32)
        with torch.no_grad():
            for start in range(0, len(X_tensor), RECOMMENDED_INFERENCE_BATCH_SIZE):
                batch = X_tensor[start:start + RECOMMENDED_INFERENCE_BATCH_SIZE].to(
                    DEVICE,
                    non_blocking=torch.cuda.is_available(),
                )
                with autocast_context():
                    preds_sc = self.nn_model(batch)
                lower_sc = preds_sc[:, 0].detach().cpu().float().numpy().flatten()
                median_sc = preds_sc[:, 1].detach().cpu().float().numpy().flatten()
                upper_sc = preds_sc[:, 2].detach().cpu().float().numpy().flatten()
                nn_median_batches.append(median_sc)
                nn_iqr_batches.append(upper_sc - lower_sc)

        nn_pred_sc = np.concatenate(nn_median_batches) if nn_median_batches else np.array([], dtype=float)
        nn_iqr_sc = np.concatenate(nn_iqr_batches) if nn_iqr_batches else np.array([], dtype=float)
        xgb_pred_sc = self.xgb_model.predict(X_sc).reshape(-1)
        return nn_pred_sc, nn_iqr_sc, xgb_pred_sc

    def predict_components(self, X):
        nn_pred_sc, nn_iqr_sc, xgb_pred_sc = self._predict_components_scaled(X)
        nn_pred = self.scaler_y.inverse_transform(nn_pred_sc.reshape(-1, 1)).flatten()
        nn_iqr = nn_iqr_sc * float(self.scaler_y.scale_[0])
        xgb_pred = self.scaler_y.inverse_transform(xgb_pred_sc.reshape(-1, 1)).flatten()
        return nn_pred, nn_iqr, xgb_pred

    def _predict_nn_quantiles_scaled_with_model(self, model, X_sc):
        model.eval()
        median_batches = []
        iqr_batches = []
        X_tensor = torch.tensor(X_sc, dtype=torch.float32)
        with torch.no_grad():
            for start in range(0, len(X_tensor), RECOMMENDED_INFERENCE_BATCH_SIZE):
                batch = X_tensor[start:start + RECOMMENDED_INFERENCE_BATCH_SIZE].to(
                    DEVICE,
                    non_blocking=torch.cuda.is_available(),
                )
                with autocast_context():
                    preds_sc = model(batch)
                lower_sc = preds_sc[:, 0].detach().cpu().float().numpy().flatten()
                median_sc = preds_sc[:, 1].detach().cpu().float().numpy().flatten()
                upper_sc = preds_sc[:, 2].detach().cpu().float().numpy().flatten()
                median_batches.append(median_sc)
                iqr_batches.append(upper_sc - lower_sc)

        median_sc = np.concatenate(median_batches) if median_batches else np.array([], dtype=float)
        iqr_sc = np.concatenate(iqr_batches) if iqr_batches else np.array([], dtype=float)
        return median_sc, iqr_sc

    def _train_supervised_nn_branch(self, X_train_sc, y_train_sc, seed):
        set_seed(seed)
        model = RegressionNetwork(
            input_dim=X_train_sc.shape[1],
            hidden_dim=self.hidden_dim,
            num_blocks=self.num_blocks,
            dropout=self.dropout,
        ).to(DEVICE)

        optimizer = optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        scaler = make_grad_scaler()
        criterion = SmoothPinballLoss(
            quantiles=[0.25, 0.5, 0.75],
            beta=self.pinball_beta,
        ).to(DEVICE)

        X_tensor = torch.tensor(X_train_sc, dtype=torch.float32)
        y_tensor = torch.tensor(y_train_sc, dtype=torch.float32)
        batch_size = min(self.batch_size, len(X_tensor))
        model.train()

        for _ in range(self.epochs):
            permutation = torch.randperm(len(X_tensor))
            for start in range(0, len(X_tensor), batch_size):
                idx = permutation[start:start + batch_size]
                batch_x = X_tensor[idx].to(DEVICE, non_blocking=torch.cuda.is_available())
                batch_y = y_tensor[idx].to(DEVICE, non_blocking=torch.cuda.is_available())

                optimizer.zero_grad(set_to_none=True)
                with autocast_context():
                    preds = model(batch_x)
                    loss = criterion(preds, batch_y)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

            scheduler.step()

        return model

    def _pretrain_nn_backbone(self, model, X_pretrain_sc, seed):
        if self.selfsup_pretrain_mode != "masked_denoise":
            return model
        if X_pretrain_sc is None or len(X_pretrain_sc) == 0 or self.selfsup_pretrain_epochs <= 0:
            return model

        set_seed(seed)
        recon_head = nn.Linear(self.hidden_dim, X_pretrain_sc.shape[1]).to(DEVICE)
        optimizer = optim.AdamW(
            list(model.parameters()) + list(recon_head.parameters()),
            lr=self.lr,
            weight_decay=1e-4,
        )
        scaler = make_grad_scaler()

        X_tensor = torch.tensor(X_pretrain_sc, dtype=torch.float32)
        batch_size = min(self.batch_size, len(X_tensor))
        model.train()
        recon_head.train()

        for _ in range(self.selfsup_pretrain_epochs):
            permutation = torch.randperm(len(X_tensor))
            for start in range(0, len(X_tensor), batch_size):
                idx = permutation[start:start + batch_size]
                batch_x = X_tensor[idx].to(DEVICE, non_blocking=torch.cuda.is_available())
                feature_keep = (torch.rand_like(batch_x) > self.selfsup_mask_ratio).float()
                masked_x = batch_x * feature_keep

                optimizer.zero_grad(set_to_none=True)
                with autocast_context():
                    h = model.encode(masked_x)
                    recon_x = recon_head(h)
                    loss = nn.functional.smooth_l1_loss(recon_x, batch_x)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(recon_head.parameters()), 1.0)
                scaler.step(optimizer)
                scaler.update()

        return model

    def _compute_branch_oof_bundle(self, X_labeled, y_labeled, X_L_sc, y_L_sc):
        self.branch_oof_fallback_reason_ = "disabled_dead_code_path"
        self.branch_oof_metrics_ = {}
        return None

    def _calibrate_oof_mutual_guidance(self, oof_bundle):
        self._reset_mutual_update_guidance("oof_guidance_disabled")
        return

    def _train_xgboost(self, X, y, sample_weight=None, init_model=None, update_trees=0, random_state=None):
        params = self.xgb_params.copy()
        params['random_state'] = self.random_state if random_state is None else random_state

        if init_model is not None and update_trees > 0:
            current_trees = init_model.get_booster().num_boosted_rounds()
            params['n_estimators'] = current_trees + update_trees
            model = xgb.XGBRegressor(**params)
            model.fit(X, y, sample_weight=sample_weight, xgb_model=init_model.get_booster())
        else:
            model = xgb.XGBRegressor(**params)
            model.fit(X, y, sample_weight=sample_weight)
        return model

    def _estimate_nn_reliability(self, X_tensor):
        self.nn_model.eval()
        with torch.no_grad():
            X_tensor = X_tensor.to(DEVICE)
            with autocast_context():
                preds = self.nn_model(X_tensor)
            pred_base = preds[:, 1].cpu().numpy().flatten()
            nn_instability = torch.abs(preds[:, 2] - preds[:, 0]).cpu().numpy().flatten()
        return pred_base, nn_instability

    def _soft_update_xgboost(
        self,
        X_L,
        y_L,
        X_U_sc,
        nn_pred_U,
        nn_instability,
        xgb_pred_current,
        X_U_all=None,
        y_U_true=None,
        epoch_idx=None,
    ):
        divergence = np.abs(nn_pred_U - xgb_pred_current)
        if self.use_reliability_gate:
            calibrated_risk = self._predict_validation_risk(nn_instability)
            trust = 1.0 / (calibrated_risk + 1e-6)
            raw_weights = divergence * trust
        else:
            raw_weights = np.ones_like(divergence, dtype=float)

        weight_budget = (
            self.unlabeled_weight_ratio
            * self.nn_to_xgb_update_scale_
            * max(1, len(X_L))
        )
        raw_sum = float(np.sum(raw_weights))
        if raw_sum > 0:
            weights_U = raw_weights * (weight_budget / raw_sum)
        else:
            weights_U = np.zeros_like(raw_weights, dtype=float)

        valid_idx = weights_U > 0
        if valid_idx.sum() > 0:
            blend_alpha = self.pseudo_blend_alpha_
            pseudo_labels = blend_alpha * nn_pred_U + (1.0 - blend_alpha) * xgb_pred_current
            X_mix = np.vstack([X_L, X_U_sc[valid_idx]])
            y_mix = np.concatenate([y_L, pseudo_labels[valid_idx]])
            w_mix = np.concatenate([np.ones(len(X_L)), weights_U[valid_idx]])
            
            # Tracking pseudo-label quality logic
            if self.track_pseudo_error and y_U_true is not None and epoch_idx is not None:
                # We want to measure the error on the exact instances selected by the trust mechanism
                true_labels_selected = y_U_true[valid_idx]
                pseudo_labels_selected = pseudo_labels[valid_idx]
                
                # Descale if needed (here we calculate error in scaled feature space for stability, 
                # but better to trace in original space)
                true_labels_orig = self.scaler_y.inverse_transform(true_labels_selected.reshape(-1, 1)).flatten()
                pseudo_labels_orig = self.scaler_y.inverse_transform(pseudo_labels_selected.reshape(-1, 1)).flatten()
                
                # Metric: Mean Absolute Error
                mae = np.mean(np.abs(pseudo_labels_orig - true_labels_orig))
                
                # Also track heterogeneous naive error (without uncertainty mask, blended) for comparison
                if np.isscalar(blend_alpha):
                    naive_alpha = float(blend_alpha)
                else:
                    naive_alpha = float(self.pseudo_blend_alpha_)
                naive_blend = naive_alpha * nn_pred_U + (1.0 - naive_alpha) * xgb_pred_current
                naive_blend_orig = self.scaler_y.inverse_transform(naive_blend.reshape(-1, 1)).flatten()
                true_labels_all_orig = self.scaler_y.inverse_transform(y_U_true.reshape(-1, 1)).flatten()
                homo_mae = np.mean(np.abs(naive_blend_orig - true_labels_all_orig))
                
                self.history_epochs.append(epoch_idx)
                self.history_pseudo_error.append(mae)
                self.history_homo_error.append(homo_mae)
                
        else:
            X_mix, y_mix, w_mix = X_L, y_L, np.ones(len(X_L))

        self.xgb_model = self._train_xgboost(
            X_mix,
            y_mix,
            sample_weight=w_mix,
            init_model=self.xgb_model,
            update_trees=self.inc_trees,
        )
        return self.xgb_model.predict(X_U_all if X_U_all is not None else X_U_sc)

    def _reuse_validation_labels_for_xgb_if_needed(self, X_L_sc, y_L_sc, X_internal_val, y_internal_val):
        if X_internal_val is None or y_internal_val is None or len(X_internal_val) == 0:
            return
        if abs(float(self.fusion_global_alpha_)) > 1e-6:
            return

        X_val_sc = self.scaler_x.transform(X_internal_val) if self.standardize_input else X_internal_val
        y_val_sc = self.scaler_y.transform(y_internal_val.reshape(-1, 1)).flatten()
        X_full_sc = np.vstack([X_L_sc, X_val_sc])
        y_full_sc = np.concatenate([y_L_sc, y_val_sc])
        self.xgb_model = self._train_xgboost(X_full_sc, y_full_sc)

    def fit(self, X_labeled, y_labeled, X_unlabeled, y_unlabeled=None, X_val=None, y_val=None):
        set_seed(self.random_state)

        X_train_main, y_train_main, X_internal_val, y_internal_val = self._split_internal_validation(
            X_labeled,
            y_labeled,
        )
        self.branch_oof_fallback_reason_ = (
            "disabled_internal_validation"
            if X_internal_val is not None
            else "disabled_no_internal_validation"
        )
        self.branch_oof_metrics_ = {}

        if not self.use_unlabeled_data:
            X_unlabeled = np.empty((0, X_train_main.shape[1]), dtype=X_train_main.dtype)
            y_unlabeled = None

        X_all = np.vstack([X_train_main, X_unlabeled])
        if self.standardize_input:
            self.scaler_x.fit(X_all)
            X_L_sc = self.scaler_x.transform(X_train_main)
            X_U_sc = self.scaler_x.transform(X_unlabeled)
        else:
            X_L_sc = X_train_main
            X_U_sc = X_unlabeled

        y_L_sc = self.scaler_y.fit_transform(y_train_main.reshape(-1, 1)).flatten()
        self._reset_mutual_update_guidance()
        set_seed(self.random_state)

        self.xgb_model = self._train_xgboost(X_L_sc, y_L_sc)
        if len(X_U_sc) > 0:
            xgb_pred_U_sc = self.xgb_model.predict(X_U_sc)
        else:
            xgb_pred_U_sc = np.empty((0,), dtype=float)

        self.nn_model = RegressionNetwork(
            input_dim=X_labeled.shape[1],
            hidden_dim=self.hidden_dim,
            num_blocks=self.num_blocks,
            dropout=self.dropout,
        ).to(DEVICE)

        pretrain_blocks = [X_L_sc]
        if len(X_U_sc) > 0:
            pretrain_blocks.append(X_U_sc)
        if X_internal_val is not None and len(X_internal_val) > 0:
            X_val_sc = self.scaler_x.transform(X_internal_val) if self.standardize_input else X_internal_val
            pretrain_blocks.append(X_val_sc)
        X_pretrain_sc = np.vstack(pretrain_blocks)
        self.nn_model = self._pretrain_nn_backbone(
            self.nn_model,
            X_pretrain_sc,
            seed=self.random_state,
        )

        optimizer = optim.AdamW(self.nn_model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        scaler = make_grad_scaler()

        quantile_criterion = SmoothPinballLoss(
            quantiles=[0.25, 0.5, 0.75],
            beta=self.pinball_beta,
        ).to(DEVICE)

        t_X_L = torch.tensor(X_L_sc, dtype=torch.float32)
        t_y_L = torch.tensor(y_L_sc, dtype=torch.float32)
        t_X_U = torch.tensor(X_U_sc, dtype=torch.float32).to(DEVICE)
        t_xgb_U = torch.tensor(xgb_pred_U_sc, dtype=torch.float32).to(DEVICE)

        loader_kwargs = {
            "batch_size": min(self.batch_size, len(t_X_L)),
            "shuffle": True,
            "num_workers": RECOMMENDED_DATALOADER_WORKERS,
            "pin_memory": PIN_MEMORY,
        }
        if RECOMMENDED_DATALOADER_WORKERS > 0:
            loader_kwargs["persistent_workers"] = True
        labeled_loader = DataLoader(TensorDataset(t_X_L, t_y_L), **loader_kwargs)

        update_epochs = (
            [int(self.epochs * 0.4), int(self.epochs * 0.8)] if self.update_schedule == 'mid_late' else []
        )
        self.nn_model.train()
        validation_mutual_ready = (
            self.use_validation_mutual_guidance
            and X_internal_val is not None
            and len(X_internal_val) >= self.min_internal_val_samples
        )
        validation_reliability_ready = (
            self.use_validation_guidance
            and X_internal_val is not None
            and len(X_internal_val) >= self.min_internal_val_samples
        )
        validation_guided_once = False
        reliability_guided_once = False

        for epoch in range(self.epochs):
            if validation_reliability_ready and (not reliability_guided_once) and epoch in update_epochs:
                self._calibrate_validation_reliability(X_internal_val, y_internal_val)
                reliability_guided_once = True
            if validation_mutual_ready and (not validation_guided_once) and epoch in update_epochs:
                self._calibrate_validation_mutual_update(X_internal_val, y_internal_val)
                validation_guided_once = True

            if self.enable_nn_to_xgb and epoch in update_epochs and len(X_unlabeled) > 0:
                t_X_U_sub, X_U_sc_sub, xgb_pred_current_sub = t_X_U, X_U_sc, t_xgb_U.cpu().numpy()
                if y_unlabeled is not None:
                    y_U_true_sub = self.scaler_y.transform(y_unlabeled.reshape(-1, 1)).flatten()
                else:
                    y_U_true_sub = None

                nn_pred_np, nn_instability = self._estimate_nn_reliability(t_X_U_sub)
                new_anchors = self._soft_update_xgboost(
                    X_L_sc,
                    y_L_sc,
                    X_U_sc_sub,
                    nn_pred_np,
                    nn_instability,
                    xgb_pred_current_sub,
                    X_U_all=X_U_sc,
                    y_U_true=y_U_true_sub,
                    epoch_idx=epoch,
                )
                t_xgb_U = torch.tensor(new_anchors, dtype=torch.float32).to(DEVICE)
                self.nn_model.train()

            for batch_idx, (batch_x_l, batch_y_l) in enumerate(labeled_loader):
                batch_x_l = batch_x_l.to(DEVICE, non_blocking=torch.cuda.is_available())
                batch_y_l = batch_y_l.to(DEVICE, non_blocking=torch.cuda.is_available())
                optimizer.zero_grad(set_to_none=True)

                with autocast_context():
                    preds_l = self.nn_model(batch_x_l)
                    loss_sup = quantile_criterion(preds_l, batch_y_l)
                    loss_uncertainty = torch.tensor(0.0, device=DEVICE)
                    if self.use_reliability_gate and self.uncertainty_alignment_weight > 0:
                        pred_dispersion = preds_l[:, 2] - preds_l[:, 0]
                        target_dispersion = torch.abs(preds_l[:, 1].detach() - batch_y_l)
                        loss_uncertainty = nn.functional.smooth_l1_loss(
                            pred_dispersion,
                            target_dispersion,
                        )

                    loss_distill = torch.tensor(0.0, device=DEVICE)

                    ul_interval = int(1.0 / self.unlabeled_batch_ratio) if self.unlabeled_batch_ratio > 0 else 0
                    if self.enable_xgb_to_nn and len(t_X_U) > 0 and (ul_interval > 0) and ((batch_idx % ul_interval) == 0):
                        idx_u = torch.randperm(len(t_X_U))[:batch_x_l.size(0)].to(DEVICE)
                        batch_x_u, batch_xgb_u = t_X_U[idx_u], t_xgb_U[idx_u]

                        preds_u = self.nn_model(batch_x_u)

                        raw_distill_loss = quantile_criterion(preds_u, batch_xgb_u, reduction="none")
                        if self.use_reliability_gate:
                            nn_instability_u = torch.abs(preds_u[:, 2] - preds_u[:, 0]).detach().cpu().float().numpy()
                            calibrated_risk_u = self._predict_validation_risk(nn_instability_u)
                            risk_weight_u = calibrated_risk_u / (np.mean(calibrated_risk_u) + 1e-6)
                            risk_weight_u_t = torch.tensor(
                                risk_weight_u,
                                dtype=raw_distill_loss.dtype,
                                device=DEVICE,
                            )
                            loss_distill = (raw_distill_loss * risk_weight_u_t).mean()
                        else:
                            loss_distill = raw_distill_loss.mean()

                    loss = loss_sup + (
                        self.uncertainty_alignment_weight * loss_uncertainty
                    ) + (
                        self.adversarial_weight
                        * self.xgb_to_nn_distill_scale_
                        * loss_distill
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.nn_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

            scheduler.step()

        if self.verbose:
            xgb_cv_scores = cross_val_score(self.xgb_model, X_L_sc, y_L_sc, cv=5, scoring='r2')
            self.xgb_r2 = xgb_cv_scores.mean()

            self.nn_model.eval()
            with torch.no_grad():
                nn_p = self.nn_model(t_X_L.to(DEVICE))[:, 1].cpu().numpy().flatten()
                ss_res = ((y_L_sc - nn_p) ** 2).sum()
                ss_tot = ((y_L_sc - y_L_sc.mean()) ** 2).sum()
                self.nn_r2 = 1 - ss_res / (ss_tot + 1e-8)

            print(f"Eval R2 -> NN: {self.nn_r2:.4f}, XGB (OOF): {self.xgb_r2:.4f}")

        if validation_reliability_ready and not reliability_guided_once:
            self._calibrate_validation_reliability(X_internal_val, y_internal_val)
        elif not validation_reliability_ready:
            self._calibrate_validation_reliability(None, None)
        if validation_mutual_ready and not validation_guided_once:
            self._calibrate_validation_mutual_update(X_internal_val, y_internal_val)

        if self.use_validation_guidance and X_internal_val is not None:
            fusion_bundle = self._build_reference_bundle(X_internal_val, y_internal_val, "internal_validation")
            self._calibrate_fusion(X_internal_val, y_internal_val, oof_bundle=fusion_bundle)
        else:
            self._calibrate_fusion(X_train_main, y_train_main)
        self._reuse_validation_labels_for_xgb_if_needed(
            X_L_sc,
            y_L_sc,
            X_internal_val,
            y_internal_val,
        )
        if X_internal_val is not None and abs(float(self.fusion_global_alpha_)) <= 1e-6:
            self.fusion_oof_metrics_["validation_labels_reused_for_xgb"] = True
        if self.verbose and self.use_ensemble:
            print(
                "Fusion Calibration -> "
                f"requested={self.fusion_requested_mode_}, "
                f"effective={self.fusion_effective_mode_}, "
                f"alpha={self.fusion_global_alpha_:.4f}, "
                f"fallback={self.fusion_fallback_reason_}, "
                f"metrics={self.fusion_oof_metrics_}"
            )
            print(
                "Reliability Calibration -> "
                f"enabled={self.use_validation_guidance}, "
                f"fallback={self.reliability_fallback_reason_}, "
                f"metrics={self.reliability_metrics_}"
            )
            print(
                "Mutual Update Guidance -> "
                f"fallback={self.mutual_update_fallback_reason_}, "
                f"blend_alpha={self.pseudo_blend_alpha_:.4f}, "
                f"nn_to_xgb_scale={self.nn_to_xgb_update_scale_:.4f}, "
                f"xgb_to_nn_scale={self.xgb_to_nn_distill_scale_:.4f}, "
                f"metrics={self.mutual_update_metrics_}"
            )
            print(
                "Branch OOF Guidance -> "
                f"fallback={self.branch_oof_fallback_reason_}, "
                f"metrics={self.branch_oof_metrics_}"
            )

        return self

    def predict(self, X):
        nn_pred, nn_iqr, xgb_pred = self.predict_components(X)

        if not self.use_ensemble:
            return nn_pred

        if self.fusion_effective_mode_ == "global_alpha":
            alpha = self.fusion_global_alpha_
            return alpha * nn_pred + (1.0 - alpha) * xgb_pred

        return 0.5 * nn_pred + 0.5 * xgb_pred




