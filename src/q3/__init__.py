# -*- coding: utf-8 -*-
"""
Problem 3: Dual-Modal Temporal Information Fusion & Hierarchical Empirical-Bayes MoE (`src.q3`)
2026 APMCM Problem B — Converter Steelmaking Flame-Spectrum & Flue-Gas Real-Time Prediction.
"""
from .q3_core import (
    ROCKEDURBIN_DARK_MULT,
    SOBOLEV_CUTOFF_NM,
    SobolevExtractorConfig,
    exact_piecewise_linear_ema,
    causal_trapezoid_integral,
    riemann_heat_weights,
    build_sobolev_continuum_solver,
    causal_streaming_q1_adapter,
    extract_heat_optical_primitives,
    fit_fold_feature_space,
    transform_segment_features,
    fit_predict_base_family,
    fit_predict_heb_moe_fold,
)

__all__ = [
    "ROCKEDURBIN_DARK_MULT",
    "SOBOLEV_CUTOFF_NM",
    "SobolevExtractorConfig",
    "exact_piecewise_linear_ema",
    "causal_trapezoid_integral",
    "riemann_heat_weights",
    "build_sobolev_continuum_solver",
    "causal_streaming_q1_adapter",
    "extract_heat_optical_primitives",
    "fit_fold_feature_space",
    "transform_segment_features",
    "fit_predict_base_family",
    "fit_predict_heb_moe_fold",
]
