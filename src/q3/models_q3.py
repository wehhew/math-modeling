"""
Pure NumPy/SciPy Causal Models for Question 3 (2026 APMCM Problem B).

Implements the complete D2 evaluation hierarchy without external ML/plotting
dependencies (`sklearn`, `torch`, `matplotlib` strictly prohibited):
  - B0_ConstantMean
  - B1_ElapsedTime_Dummy
  - S1_PureSpec_Ridge .. S5_PureSpec_CausalAE_MLP (pure-spectrum clock-free)
  - M1_SingleHeat_Avg, M2a_HardGroup_RawSpec, M2b_HardGroup_ScaleInv,
    M3_Global_Causal_KRR, and M4_Causal_SG_MoE (flagship).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from src.q3 import SEED_DEFAULT
from src.q3.causal_features import CONTINUUM_BANDS_NM, CausalFeatureBundle
from src.q3.data_contract import Q3HeatData
from src.q3.delay_contract import AlignedTargetPack

TIME_GRID_5S: np.ndarray = np.arange(0.0, 780.0 + 1e-9, 5.0, dtype=np.float64)


@dataclass(frozen=True)
class ModelSpec:
    """Declarative metadata for a Q3 benchmark model."""

    name: str
    family: str
    uses_clock: bool
    uses_spectrum: bool
    uses_group_id: bool


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec("B0_ConstantMean", "Dummy", False, False, False),
    ModelSpec("B1_ElapsedTime_Dummy", "Dummy", True, False, False),
    ModelSpec("S1_PureSpec_Ridge", "PureSpec", False, True, False),
    ModelSpec("S2_PureSpec_PLS", "PureSpec", False, True, False),
    ModelSpec("S3_PureSpec_RBF_SVR", "PureSpec", False, True, False),
    ModelSpec("S4_PureSpec_RELM", "PureSpec", False, True, False),
    ModelSpec("S5_PureSpec_CausalAE_MLP", "PureSpec", False, True, False),
    ModelSpec("M1_SingleHeat_Avg", "MultiHeat", True, True, False),
    ModelSpec("M2a_HardGroup_RawSpec", "MultiHeat", True, True, True),
    ModelSpec("M2b_HardGroup_ScaleInv", "MultiHeat", True, True, True),
    ModelSpec("M3_Global_Causal_KRR", "MultiHeat", True, True, False),
    ModelSpec("M4_Causal_SG_MoE", "MultiHeat", True, True, False),
)

MODEL_SPEC_MAP: dict[str, ModelSpec] = {m.name: m for m in MODEL_SPECS}


def _sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a2 = np.sum(a * a, axis=1, keepdims=True)
    b2 = np.sum(b * b, axis=1, keepdims=True).T
    return np.maximum(a2 + b2 - 2.0 * (a @ b.T), 0.0)


def _standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(x, axis=0)
    sd = np.maximum(np.std(x, axis=0), 1e-6)
    return (x - mu) / sd, mu, sd


def _compute_single_heat_bins(
    heat: Q3HeatData,
    pack: AlignedTargetPack,
    target: str,
    grid: np.ndarray = TIME_GRID_5S,
) -> np.ndarray:
    """Compute binned 5s trajectory array (with NaNs for empty bins) for one heat."""
    m = pack.train_valid_mask & (heat.segment_id == 0)
    bins = np.full(len(grid), np.nan, dtype=np.float64)
    if not np.any(m):
        return bins
    y_m = getattr(pack, f"y_{target}_aligned")[m]
    t_m = heat.t_phys_seg[m]
    for bi, g in enumerate(grid):
        bm = np.abs(t_m - g) <= 5.0
        if np.any(bm):
            bins[bi] = float(np.mean(y_m[bm]))
    return bins


def _aggregate_bins_to_traj(
    bin_rows: Sequence[np.ndarray],
    grid: np.ndarray = TIME_GRID_5S,
) -> np.ndarray:
    if not bin_rows:
        return np.zeros_like(grid)
    stacked = np.vstack(bin_rows)
    valid_cols = np.any(~np.isnan(stacked), axis=0)
    if not np.any(valid_cols):
        return np.zeros_like(grid)
    tr = np.zeros_like(grid)
    tr[valid_cols] = np.nanmean(stacked[:, valid_cols], axis=0)
    return np.interp(grid, grid[valid_cols], tr[valid_cols])


def _fit_time_trajectory(
    heats: Sequence[Q3HeatData],
    packs: Sequence[AlignedTargetPack],
    target: str,
    grid: np.ndarray = TIME_GRID_5S,
) -> np.ndarray:
    """Fit mean primary-segment target trajectory on a uniform 5s elapsed-time grid."""
    bin_rows = [_compute_single_heat_bins(h, pk, target, grid=grid) for h, pk in zip(heats, packs)]
    return _aggregate_bins_to_traj(bin_rows, grid=grid)


def _fit_reblow_median(
    heats: Sequence[Q3HeatData],
    packs: Sequence[AlignedTargetPack],
    target: str,
    default_val: float = 0.35,
) -> float:
    vals = []
    for h, pk in zip(heats, packs):
        mr = pk.train_valid_mask & (h.segment_id == 1)
        if np.any(mr):
            vals.append(getattr(pk, f"y_{target}_aligned")[mr])
    if not vals:
        return float(default_val)
    return float(np.median(np.concatenate(vals)))


def _detect_causal_reblow(
    t_seg: np.ndarray,
    segment_id: np.ndarray,
    rel_envelope: np.ndarray,
) -> np.ndarray:
    """Causal reblow indicator using segment reset or late-blow envelope collapse."""
    return (segment_id == 1) | ((t_seg > 350.0) & (rel_envelope < 0.25))


def _feature_indices(feature_names: tuple[str, ...]) -> dict[str, list[int]]:
    clean_all = [
        k
        for k, nm in enumerate(feature_names)
        if ("clean_weight" not in nm and "transmittance" not in nm)
    ]
    clean_bath = [k for k in clean_all if "rtd" not in feature_names[k]]
    bath_75 = [k for k, nm in enumerate(feature_names) if "rtd" not in nm]
    gate_idx = [
        k
        for k, nm in enumerate(feature_names)
        if (
            ("tau20" in nm or "tau50" in nm or "20m50" in nm or "8m50" in nm)
            and "rtd" not in nm
            and "clean_weight" not in nm
            and "transmittance" not in nm
            and "rel_envelope" not in nm
        )
    ]
    return {
        "clean_all": clean_all,
        "clean_bath": clean_bath,
        "purespec_71": list(range(71)),
        "bath_75": bath_75,
        "gate": gate_idx,
    }


def _extract_raw_intensity_features(heat: Q3HeatData) -> np.ndarray:
    """Raw un-normalized log1p intensity features used solely for M2a ablation."""
    spec_pos = np.maximum(heat.spec_aligned_net.astype(np.float64), 0.0)
    wl = heat.common_wl
    cols = [np.log1p(np.mean(spec_pos, axis=1))]
    for _, lo, hi in CONTINUUM_BANDS_NM:
        m = (wl >= lo) & (wl <= hi)
        cols.append(np.log1p(np.mean(spec_pos[:, m], axis=1)))
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# Pure NumPy/SciPy Regression Primitives
# ---------------------------------------------------------------------------

def _fit_ridge(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    xs, mu, sd = _standardize_fit(x)
    y_mean = float(np.mean(y))
    yc = y - y_mean
    if weights is not None:
        sw = np.sqrt(np.maximum(weights, 1e-6))
        xw = xs * sw[:, None]
        yw = yc * sw
    else:
        xw = xs
        yw = yc
    d = xw.shape[1]
    w = np.linalg.solve(xw.T @ xw + float(alpha) * np.eye(d), xw.T @ yw)
    return mu, sd, w, y_mean


def _predict_ridge(
    x: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    w: np.ndarray,
    bias: float,
) -> np.ndarray:
    return ((x - mu) / sd) @ w + bias


def _fit_pls(x: np.ndarray, y: np.ndarray, n_comp: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    xs, mu, sd = _standardize_fit(x)
    y_mean = float(np.mean(y))
    yc = y - y_mean
    n, d = xs.shape
    k = min(int(n_comp), d, max(n - 1, 1))
    w_mat = np.zeros((d, k), dtype=np.float64)
    p_mat = np.zeros((d, k), dtype=np.float64)
    q_vec = np.zeros(k, dtype=np.float64)
    e_mat = xs.copy()
    f_vec = yc.copy()
    used = 0
    for a in range(k):
        w = e_mat.T @ f_vec
        nw = float(np.linalg.norm(w))
        if nw < 1e-12:
            break
        w /= nw
        t = e_mat @ w
        tt = float(t @ t)
        if tt < 1e-12:
            break
        p_v = (e_mat.T @ t) / tt
        q_v = float((f_vec @ t) / tt)
        e_mat -= np.outer(t, p_v)
        f_vec -= q_v * t
        w_mat[:, a] = w
        p_mat[:, a] = p_v
        q_vec[a] = q_v
        used = a + 1
    if used == 0:
        return mu, sd, np.zeros(d, dtype=np.float64), y_mean
    w_u = w_mat[:, :used]
    p_u = p_mat[:, :used]
    q_u = q_vec[:used]
    beta = w_u @ np.linalg.solve(p_u.T @ w_u + 1e-8 * np.eye(used), q_u)
    return mu, sd, beta, y_mean


@dataclass(frozen=True)
class _NystromModel:
    mu: np.ndarray
    sd: np.ndarray
    centers: np.ndarray
    gamma: float
    linv: np.ndarray
    weights: np.ndarray
    bias: float

    def transform(self, x: np.ndarray) -> np.ndarray:
        xs = (x - self.mu) / self.sd
        k_xc = np.exp(-self.gamma * _sqdist(xs, self.centers))
        return k_xc @ self.linv.T

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.transform(x) @ self.weights + self.bias


def _fit_nystrom_krr(
    x: np.ndarray,
    y: np.ndarray,
    lam: float,
    n_centers: int = 180,
    sample_weights: np.ndarray | None = None,
    irls_iters: int = 1,
    epsilon: float = 0.0,
    delta: float = 1.5,
    center_y: bool = False,
    seed: int = SEED_DEFAULT,
) -> _NystromModel:
    xs, mu, sd = _standardize_fit(x)
    rng = np.random.default_rng(seed)
    m = min(int(n_centers), len(xs))
    idx_c = rng.choice(len(xs), size=m, replace=False)
    centers = xs[idx_c]
    d2_cc = _sqdist(centers, centers)
    pos = d2_cc[d2_cc > 0.0]
    med_d2 = float(np.median(pos)) if len(pos) > 0 else 1.0
    gamma = 1.0 / max(med_d2, 1.0)
    k_cc = np.exp(-gamma * d2_cc) + 1e-6 * np.eye(m)
    chol = np.linalg.cholesky(k_cc)
    linv = np.linalg.solve(chol, np.eye(m))

    z = np.exp(-gamma * _sqdist(xs, centers)) @ linv.T
    bias = float(np.mean(y)) if center_y else 0.0
    yt = y - bias
    base_w = np.ones(len(y), dtype=np.float64) if sample_weights is None else np.maximum(sample_weights, 1e-6)

    w_sol = np.zeros(m, dtype=np.float64)
    cur_w = base_w.copy()
    eye_m = np.eye(m, dtype=np.float64)
    for it in range(max(irls_iters, 1)):
        zw = z * np.sqrt(cur_w)[:, None]
        yw = yt * np.sqrt(cur_w)
        w_sol = np.linalg.solve(zw.T @ zw + float(lam) * eye_m, zw.T @ yw)
        if it + 1 < irls_iters:
            res = np.abs(yt - z @ w_sol)
            eff = np.maximum(res - epsilon, 0.0)
            irls_scale = np.where(eff <= delta, 1.0, delta / np.maximum(eff, 1e-6))
            if epsilon > 0.0:
                irls_scale = np.where(res <= epsilon, 0.15, irls_scale)
            cur_w = base_w * irls_scale

    return _NystromModel(
        mu=mu,
        sd=sd,
        centers=centers,
        gamma=gamma,
        linv=linv,
        weights=w_sol,
        bias=bias,
    )


@dataclass(frozen=True)
class _RelmModel:
    mu: np.ndarray
    sd: np.ndarray
    w_rand: np.ndarray
    b_rand: np.ndarray
    w_out: np.ndarray
    bias: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        xs = (x - self.mu) / self.sd
        h = np.tanh(xs @ self.w_rand + self.b_rand)
        return h @ self.w_out + self.bias


def _fit_orthogonal_relm(
    x: np.ndarray,
    y: np.ndarray,
    hidden_dim: int = 256,
    lam: float = 20.0,
    seed: int = SEED_DEFAULT,
) -> _RelmModel:
    xs, mu, sd = _standardize_fit(x)
    rng = np.random.default_rng(seed)
    d = xs.shape[1]
    blocks = []
    n_blocks = (hidden_dim + d - 1) // d
    for _ in range(n_blocks):
        g = rng.standard_normal((d, d))
        q_mat, _ = np.linalg.qr(g)
        blocks.append(q_mat)
    w_rand = np.hstack(blocks)[:, :hidden_dim] * 0.45
    b_rand = rng.uniform(-0.8, 0.8, size=hidden_dim)
    h = np.tanh(xs @ w_rand + b_rand)
    bias = float(np.mean(y))
    w_out = np.linalg.solve(h.T @ h + float(lam) * np.eye(hidden_dim), h.T @ (y - bias))
    return _RelmModel(mu=mu, sd=sd, w_rand=w_rand, b_rand=b_rand, w_out=w_out, bias=bias)


@dataclass(frozen=True)
class _CausalAeMlpModel:
    mu: np.ndarray
    sd: np.ndarray
    proj_k: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    w3: np.ndarray
    b3: float
    y_mu: float
    y_sd: float

    @staticmethod
    def _silu(z: np.ndarray) -> np.ndarray:
        zc = np.clip(z, -20.0, 20.0)
        return zc / (1.0 + np.exp(-zc))

    def predict(self, x: np.ndarray) -> np.ndarray:
        z0 = ((x - self.mu) / self.sd) @ self.proj_k
        h1 = self._silu(z0 @ self.w1 + self.b1)
        h2 = self._silu(h1 @ self.w2 + self.b2)
        y_n = h2 @ self.w3 + self.b3
        return y_n * self.y_sd + self.y_mu


def _fit_causal_ae_mlp(
    x: np.ndarray,
    y: np.ndarray,
    k_bottleneck: int = 10,
    seed: int = SEED_DEFAULT,
) -> _CausalAeMlpModel:
    xs, mu, sd = _standardize_fit(x)
    _, _, vt = np.linalg.svd(xs, full_matrices=False)
    k = min(int(k_bottleneck), xs.shape[1])
    proj_k = vt[:k].T
    z_all = xs @ proj_k

    # Subsample for fast deterministic L-BFGS-B optimization
    z_sub = z_all[::6]
    y_sub = y[::6]
    y_mu = float(np.mean(y_sub))
    y_sd = max(float(np.std(y_sub)), 1e-3)
    yn = (y_sub - y_mu) / y_sd

    h1_d, h2_d = 24, 16
    rng = np.random.default_rng(seed)
    w1_0 = rng.normal(0.0, np.sqrt(2.0 / k), size=(k, h1_d))
    b1_0 = np.zeros(h1_d)
    w2_0 = rng.normal(0.0, np.sqrt(2.0 / h1_d), size=(h1_d, h2_d))
    b2_0 = np.zeros(h2_d)
    w3_0 = rng.normal(0.0, np.sqrt(1.0 / h2_d), size=h2_d)
    b3_0 = np.array([0.0])

    s1 = k * h1_d
    s2 = s1 + h1_d
    s3 = s2 + h1_d * h2_d
    s4 = s3 + h2_d
    s5 = s4 + h2_d

    theta0 = np.concatenate([w1_0.ravel(), b1_0, w2_0.ravel(), b2_0, w3_0, b3_0])
    reg = 2e-3

    def _loss_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w1 = theta[:s1].reshape(k, h1_d)
        b1 = theta[s1:s2]
        w2 = theta[s2:s3].reshape(h1_d, h2_d)
        b2 = theta[s3:s4]
        w3 = theta[s4:s5]
        b3 = float(theta[s5])

        a1 = np.clip(z_sub @ w1 + b1, -20.0, 20.0)
        sig1 = 1.0 / (1.0 + np.exp(-a1))
        h1 = a1 * sig1
        dsilu1 = sig1 * (1.0 + a1 * (1.0 - sig1))

        a2 = np.clip(h1 @ w2 + b2, -20.0, 20.0)
        sig2 = 1.0 / (1.0 + np.exp(-a2))
        h2 = a2 * sig2
        dsilu2 = sig2 * (1.0 + a2 * (1.0 - sig2))

        pred = h2 @ w3 + b3
        err = pred - yn
        n_s = float(len(yn))
        loss = 0.5 * float(np.mean(err ** 2)) + 0.5 * reg * float(np.sum(theta[:-1] ** 2))

        d_pred = err / n_s
        gw3 = h2.T @ d_pred + reg * w3
        gb3 = np.array([float(np.sum(d_pred))])
        dh2 = np.outer(d_pred, w3)
        da2 = dh2 * dsilu2
        gw2 = h1.T @ da2 + reg * w2
        gb2 = np.sum(da2, axis=0)
        dh1 = da2 @ w2.T
        da1 = dh1 * dsilu1
        gw1 = z_sub.T @ da1 + reg * w1
        gb1 = np.sum(da1, axis=0)
        grad = np.concatenate([gw1.ravel(), gb1, gw2.ravel(), gb2, gw3, gb3])
        return loss, grad

    res = minimize(_loss_grad, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 50})
    th = res.x
    return _CausalAeMlpModel(
        mu=mu,
        sd=sd,
        proj_k=proj_k,
        w1=th[:s1].reshape(k, h1_d),
        b1=th[s1:s2],
        w2=th[s2:s3].reshape(h1_d, h2_d),
        b2=th[s3:s4],
        w3=th[s4:s5],
        b3=float(th[s5]),
        y_mu=y_mu,
        y_sd=y_sd,
    )


# ---------------------------------------------------------------------------
# Causal Soft-Gate (6B vs 6C without test group ID) & Flagship M4_Causal_SG_MoE
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CausalRegimeGate:
    """Online causal logistic regime classifier with tau=25s exponential smoothing."""

    gate_idx: tuple[int, ...]
    mu: np.ndarray
    sd: np.ndarray
    w: np.ndarray
    b: float
    tau_smooth_s: float = 25.0

    def predict_probs(self, bundle: CausalFeatureBundle) -> np.ndarray:
        z = np.clip(((bundle.X_spec[:, self.gate_idx] - self.mu) / self.sd) @ self.w + self.b, -20.0, 20.0)
        p_raw = 1.0 / (1.0 + np.exp(-z))
        g = np.empty_like(p_raw)
        t_a = bundle.t_seg
        s_a = bundle.segment_id
        for k in range(len(g)):
            if k == 0 or s_a[k] != s_a[k - 1]:
                g[k] = p_raw[k]
            else:
                dt = max(float(t_a[k] - t_a[k - 1]), 0.5)
                alpha = 1.0 - float(np.exp(-dt / self.tau_smooth_s))
                g[k] = g[k - 1] + alpha * (p_raw[k] - g[k - 1])
        return np.clip(g, 0.0, 1.0)


def fit_causal_regime_gate(
    train_heats: Sequence[Q3HeatData],
    train_feats: Sequence[CausalFeatureBundle],
    train_packs: Sequence[AlignedTargetPack],
) -> CausalRegimeGate:
    """Fit causal 6B/6C regime soft-gate exclusively on training heats."""
    idx_map = _feature_indices(train_feats[0].feature_names)
    g_idx = tuple(idx_map["gate"])
    xg_list, yg_list, wg_list = [], [], []
    for h, f, pk in zip(train_heats, train_feats, train_packs):
        m = pk.train_valid_mask & (h.segment_id == 0)
        if not np.any(m):
            continue
        xg_list.append(f.X_spec[m][::2, g_idx])
        yg_list.append(np.full(len(xg_list[-1]), 1.0 if h.group == "6C" else 0.0, dtype=np.float64))
        wg_list.append(f.clean_weight[m][::2])

    xg = np.vstack(xg_list)
    yg = np.concatenate(yg_list)
    wg = np.concatenate(wg_list)
    xgs, mu_g, sd_g = _standardize_fit(xg)

    def _obj(wb: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = wb[:-1], float(wb[-1])
        z = np.clip(xgs @ w + b, -20.0, 20.0)
        pr = 1.0 / (1.0 + np.exp(-z))
        loss = -float(np.mean(wg * (yg * np.log(pr + 1e-12) + (1.0 - yg) * np.log(1.0 - pr + 1e-12))))
        loss += 0.05 * float(np.sum(w ** 2))
        diff = wg * (pr - yg) / float(len(yg))
        grad = np.append(xgs.T @ diff + 0.10 * w, float(np.sum(diff)))
        return loss, grad

    res = minimize(_obj, np.zeros(len(g_idx) + 1), jac=True, method="L-BFGS-B", options={"maxiter": 45})
    return CausalRegimeGate(
        gate_idx=g_idx,
        mu=mu_g,
        sd=sd_g,
        w=res.x[:-1].copy(),
        b=float(res.x[-1]),
    )


@dataclass
class CausalSGMoEFoldModel:
    """Fitted outer-fold M4_Causal_SG_MoE predictor supporting batch and online inference."""

    target: str
    gate: CausalRegimeGate
    tr_global: np.ndarray
    tr_6b: np.ndarray
    tr_6c: np.ndarray
    reb_median: float
    purespec_idx: tuple[int, ...]
    krr_idx: tuple[int, ...]
    mu_ps: np.ndarray
    sd_ps: np.ndarray
    w_ps_ridge: np.ndarray
    b_ps_ridge: float
    krr_model: _NystromModel
    beta_grp: float
    w_ps: float
    w_krr: float
    selected_cfg: tuple[float, float, float, float]

    def predict_bundle(
        self,
        bundle: CausalFeatureBundle,
        g_6c: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict causally over a heat bundle without group ID or O2 flow."""
        if g_6c is None:
            g_6c = self.gate.predict_probs(bundle)
        t_a = bundle.t_seg
        seg_a = bundle.segment_id
        is_reb = _detect_causal_reblow(t_a, seg_a, bundle.rel_envelope)

        p_all = np.interp(t_a, TIME_GRID_5S, self.tr_global)
        p_grp = (1.0 - g_6c) * np.interp(t_a, TIME_GRID_5S, self.tr_6b) + g_6c * np.interp(t_a, TIME_GRID_5S, self.tr_6c)
        taper = np.clip((t_a - 280.0) / 80.0, 0.0, 1.0)
        p_grp_tap = (1.0 - taper) * p_all + taper * p_grp
        prior = (1.0 - self.beta_grp) * p_all + self.beta_grp * p_grp_tap

        y_ps = _predict_ridge(bundle.X_spec[:, self.purespec_idx], self.mu_ps, self.sd_ps, self.w_ps_ridge, self.b_ps_ridge)
        if self.w_krr > 0.0:
            xk = np.column_stack([bundle.X_spec[:, self.krr_idx], t_a / 700.0])
            r_krr = self.krr_model.predict(xk)
        else:
            r_krr = np.zeros_like(t_a)

        yp_pri = (1.0 - self.w_ps) * prior + self.w_ps * y_ps + self.w_krr * r_krr
        yp = np.clip(np.where(is_reb, self.reb_median, yp_pri), 0.0, None)
        return yp, g_6c

    def predict_online_step(
        self,
        x_row: np.ndarray,
        t_k: float,
        seg_k: int,
        rel_env_k: float,
        prev_g: float | None,
        prev_t: float | None,
        prev_seg: int | None,
    ) -> tuple[float, float]:
        """Single-frame online inference step returning (y_pred, new_g_6c)."""
        zg = float(np.clip(np.dot((x_row[list(self.gate.gate_idx)] - self.gate.mu) / self.gate.sd, self.gate.w) + self.gate.b, -20.0, 20.0))
        p_raw = 1.0 / (1.0 + float(np.exp(-zg)))
        if prev_g is None or prev_t is None or prev_seg is None or seg_k != prev_seg:
            g_k = p_raw
        else:
            dt = max(float(t_k - prev_t), 0.5)
            alpha = 1.0 - float(np.exp(-dt / self.gate.tau_smooth_s))
            g_k = prev_g + alpha * (p_raw - prev_g)

        if seg_k == 1 or (t_k > 350.0 and rel_env_k < 0.25):
            return max(self.reb_median, 0.0), g_k

        p_all = float(np.interp(t_k, TIME_GRID_5S, self.tr_global))
        p_6b = float(np.interp(t_k, TIME_GRID_5S, self.tr_6b))
        p_6c = float(np.interp(t_k, TIME_GRID_5S, self.tr_6c))
        p_grp = (1.0 - g_k) * p_6b + g_k * p_6c
        taper = float(np.clip((t_k - 280.0) / 80.0, 0.0, 1.0))
        prior = (1.0 - self.beta_grp) * p_all + self.beta_grp * ((1.0 - taper) * p_all + taper * p_grp)

        x_ps = (x_row[list(self.purespec_idx)] - self.mu_ps) / self.sd_ps
        y_ps = float(np.dot(x_ps, self.w_ps_ridge) + self.b_ps_ridge)

        r_krr = 0.0
        if self.w_krr > 0.0:
            xk = np.append(x_row[list(self.krr_idx)], t_k / 700.0)
            xks = (xk - self.krr_model.mu) / self.krr_model.sd
            diff = self.krr_model.centers - xks[None, :]
            d2 = np.sum(diff * diff, axis=1)
            phi = np.exp(-self.krr_model.gamma * d2) @ self.krr_model.linv.T
            r_krr = float(np.dot(phi, self.krr_model.weights) + self.krr_model.bias)

        yp = (1.0 - self.w_ps) * prior + self.w_ps * y_ps + self.w_krr * r_krr
        return max(yp, 0.0), g_k


def fit_m4_causal_sg_moe(
    train_heats: Sequence[Q3HeatData],
    train_feats: Sequence[CausalFeatureBundle],
    train_packs: Sequence[AlignedTargetPack],
    target: str,
    seed: int = SEED_DEFAULT,
    gate: CausalRegimeGate | None = None,
) -> CausalSGMoEFoldModel:
    """Fit M4_Causal_SG_MoE with nested inner-LOHO hyperparameter selection."""
    idx_map = _feature_indices(train_feats[0].feature_names)
    purespec_idx = tuple(idx_map["purespec_71"])
    krr_idx = tuple(idx_map["clean_bath"])

    if gate is None:
        gate = fit_causal_regime_gate(train_heats, train_feats, train_packs)

    g_cache = [gate.predict_probs(f) for f in train_feats]
    heat_bins = [_compute_single_heat_bins(h, pk, target) for h, pk in zip(train_heats, train_packs)]
    idx_6b = [k for k, h in enumerate(train_heats) if h.group == "6B"]
    idx_6c = [k for k, h in enumerate(train_heats) if h.group == "6C"]
    tr_all = _aggregate_bins_to_traj(heat_bins)
    tr_6b = _aggregate_bins_to_traj([heat_bins[k] for k in idx_6b]) if idx_6b else tr_all
    tr_6c = _aggregate_bins_to_traj([heat_bins[k] for k in idx_6c]) if idx_6c else tr_all
    reb_med = _fit_reblow_median(train_heats, train_packs, target)

    # Full-fold standardization & Nystrom basis
    x_ps_all = np.vstack([f.X_spec[pk.train_valid_mask & (h.segment_id == 0)][:, purespec_idx] for h, f, pk in zip(train_heats, train_feats, train_packs)])
    x_k_all = np.vstack([f.X_spec[pk.train_valid_mask & (h.segment_id == 0)][::2, krr_idx] for h, f, pk in zip(train_heats, train_feats, train_packs)])
    y_all = np.concatenate([getattr(pk, f"y_{target}_aligned")[pk.train_valid_mask & (h.segment_id == 0)] for h, pk in zip(train_heats, train_packs)])
    t_k_all = np.concatenate([f.t_seg[pk.train_valid_mask & (h.segment_id == 0)][::2] for h, f, pk in zip(train_heats, train_feats, train_packs)])
    y_k_all = np.concatenate([getattr(pk, f"y_{target}_aligned")[pk.train_valid_mask & (h.segment_id == 0)][::2] for h, pk in zip(train_heats, train_packs)])
    w_k_all = np.concatenate([f.clean_weight[pk.train_valid_mask & (h.segment_id == 0)][::2] for h, f, pk in zip(train_heats, train_feats, train_packs)])

    _, mu_ps, sd_ps = _standardize_fit(x_ps_all)
    xk_full = np.column_stack([x_k_all, t_k_all / 700.0])
    xks_full, mu_k, sd_k = _standardize_fit(xk_full)

    rng = np.random.default_rng(seed)
    m_c = min(160, len(xks_full))
    idx_c = rng.choice(len(xks_full), size=m_c, replace=False)
    centers = xks_full[idx_c]
    d2_cc = _sqdist(centers, centers)
    pos = d2_cc[d2_cc > 0.0]
    gamma = 1.0 / max(float(np.median(pos)) if len(pos) > 0 else 1.0, 1.0)
    chol = np.linalg.cholesky(np.exp(-gamma * d2_cc) + 1e-6 * np.eye(m_c))
    linv = np.linalg.solve(chol, np.eye(m_c))

    heat_cache = []
    for h, f, pk, g_h in zip(train_heats, train_feats, train_packs, g_cache):
        m = pk.train_valid_mask & (h.segment_id == 0)
        x_ps_h = (f.X_spec[m][:, purespec_idx] - mu_ps) / sd_ps
        t_h = f.t_seg[m]
        t_hk = t_h[::2]
        xk_h = (np.column_stack([f.X_spec[m][::2, krr_idx], t_hk / 700.0]) - mu_k) / sd_k
        z_hk = np.exp(-gamma * _sqdist(xk_h, centers)) @ linv.T
        y_h = getattr(pk, f"y_{target}_aligned")[m]
        w_hk = f.clean_weight[m][::2]
        heat_cache.append((x_ps_h, y_h, t_h, g_h[m], z_hk, y_h[::2], t_hk, w_hk))

    # Nested inner LOHO over training heats (precomputed per-heat bins & blocks)
    n_tr = len(train_heats)
    inner_evals = []
    if n_tr >= 3:
        for val_i in range(n_tr):
            in_idx = [j for j in range(n_tr) if j != val_i]
            in_all = _aggregate_bins_to_traj([heat_bins[j] for j in in_idx])
            in_6b_idx = [j for j in in_idx if train_heats[j].group == "6B"]
            in_6c_idx = [j for j in in_idx if train_heats[j].group == "6C"]
            in_6b = _aggregate_bins_to_traj([heat_bins[j] for j in in_6b_idx]) if in_6b_idx else in_all
            in_6c = _aggregate_bins_to_traj([heat_bins[j] for j in in_6c_idx]) if in_6c_idx else in_all

            x_in = np.vstack([heat_cache[j][0] for j in in_idx])
            y_in_full = np.concatenate([heat_cache[j][1] for j in in_idx])
            z_in = np.vstack([heat_cache[j][4] for j in in_idx])
            y_in_k = np.concatenate([heat_cache[j][5] for j in in_idx])
            t_in_k = np.concatenate([heat_cache[j][6] for j in in_idx])
            w_in_k = np.concatenate([heat_cache[j][7] for j in in_idx])

            b_r = float(np.mean(y_in_full))
            w_r20 = np.linalg.solve(x_in.T @ x_in + 20.0 * np.eye(x_in.shape[1]), x_in.T @ (y_in_full - b_r))

            z_in_w = z_in * np.sqrt(w_in_k)[:, None]
            yr_in = (y_in_k - np.interp(t_in_k, TIME_GRID_5S, in_all)) * np.sqrt(w_in_k)
            ztz = z_in_w.T @ z_in_w
            zty = z_in_w.T @ yr_in
            w_k6 = np.linalg.solve(ztz + 6.0 * np.eye(m_c), zty)

            xv, yv, tv, gv, zv_k, yv_k, tv_k, _ = heat_cache[val_i]
            p_all_v = np.interp(tv_k, TIME_GRID_5S, in_all)
            p_grp_v = (1.0 - gv[::2]) * np.interp(tv_k, TIME_GRID_5S, in_6b) + gv[::2] * np.interp(tv_k, TIME_GRID_5S, in_6c)
            taper_v = np.clip((tv_k - 280.0) / 80.0, 0.0, 1.0)
            p_tap_v = (1.0 - taper_v) * p_all_v + taper_v * p_grp_v
            inner_evals.append(
                {
                    "y": yv_k,
                    "t": tv_k,
                    "p_all": p_all_v,
                    "p_tap": p_tap_v,
                    "y_ps": (xv @ w_r20 + b_r)[::2],
                    "r_k6": zv_k @ w_k6,
                }
            )

    candidates: tuple[tuple[float, float, float, float], ...] = (
        (0.6, 0.15, 0.00, 6.0),
        (0.4, 0.15, 0.00, 6.0),
        (0.4, 0.00, 0.85, 6.0),
        (0.6, 0.00, 0.85, 6.0),
        (0.6, 0.95, 0.00, 6.0),
    )

    best_cfg = candidates[0]
    if inner_evals:
        best_score = float("inf")
        for cfg in candidates:
            bg, wps, wk, _ = cfg
            fold_scores = []
            for d in inner_evals:
                pr = (1.0 - bg) * d["p_all"] + bg * d["p_tap"]
                yp_v = np.clip((1.0 - wps) * pr + wps * d["y_ps"] + wk * d["r_k6"], 0.0, None)
                ms2 = (d["t"] >= 120.0) & (d["t"] <= 280.0)
                e_all = float(np.mean(np.abs(d["y"] - yp_v)))
                if np.any(ms2):
                    e_s2 = float(np.mean(np.abs(d["y"][ms2] - yp_v[ms2])))
                    e_b1_s2 = float(np.mean(np.abs(d["y"][ms2] - d["p_all"][ms2])))
                    pen = 0.4 if e_s2 >= e_b1_s2 else 0.0
                    fold_scores.append(e_all + 0.5 * e_s2 + pen)
                else:
                    fold_scores.append(e_all)
            score = float(np.mean(fold_scores))
            if score < best_score:
                best_score = score
                best_cfg = cfg

    bg_opt, wps_opt, wk_opt, lam_opt = best_cfg

    # Fit outer-fold PureSpec Ridge & Nystrom KRR residual
    x_ps_s = (x_ps_all - mu_ps) / sd_ps
    b_ps_f = float(np.mean(y_all))
    w_ps_f = np.linalg.solve(x_ps_s.T @ x_ps_s + 20.0 * np.eye(x_ps_s.shape[1]), x_ps_s.T @ (y_all - b_ps_f))

    z_all = np.exp(-gamma * _sqdist(xks_full, centers)) @ linv.T
    zw = z_all * np.sqrt(w_k_all)[:, None]
    yrw = (y_k_all - np.interp(t_k_all, TIME_GRID_5S, tr_all)) * np.sqrt(w_k_all)
    w_krr_f = np.linalg.solve(zw.T @ zw + float(lam_opt) * np.eye(m_c), zw.T @ yrw)
    krr_model = _NystromModel(
        mu=mu_k,
        sd=sd_k,
        centers=centers,
        gamma=gamma,
        linv=linv,
        weights=w_krr_f,
        bias=0.0,
    )

    return CausalSGMoEFoldModel(
        target=target,
        gate=gate,
        tr_global=tr_all,
        tr_6b=tr_6b,
        tr_6c=tr_6c,
        reb_median=reb_med,
        purespec_idx=purespec_idx,
        krr_idx=krr_idx,
        mu_ps=mu_ps,
        sd_ps=sd_ps,
        w_ps_ridge=w_ps_f,
        b_ps_ridge=b_ps_f,
        krr_model=krr_model,
        beta_grp=bg_opt,
        w_ps=wps_opt,
        w_krr=wk_opt,
        selected_cfg=best_cfg,
    )


# ---------------------------------------------------------------------------
# Unified Fold Evaluator for All 12 D2 Models
# ---------------------------------------------------------------------------

def evaluate_fold_all_models(
    train_heats: Sequence[Q3HeatData],
    train_feats: Sequence[CausalFeatureBundle],
    train_packs: Sequence[AlignedTargetPack],
    test_heat: Q3HeatData,
    test_feat: CausalFeatureBundle,
    target: str,
    seed: int = SEED_DEFAULT,
    shared_gate: CausalRegimeGate | None = None,
) -> tuple[dict[str, np.ndarray], CausalSGMoEFoldModel]:
    """
    Fit and evaluate all LOHO benchmark models (except pairwise M1) on one fold.

    Returns (predictions_by_model, fitted_m4_model).
    """
    idx_map = _feature_indices(train_feats[0].feature_names)
    clean_all = idx_map["clean_all"]
    bath_75 = idx_map["bath_75"]

    x_tr_s = np.vstack([f.X_spec[pk.train_valid_mask][:, clean_all] for f, pk in zip(train_feats, train_packs)])
    y_tr = np.concatenate([getattr(pk, f"y_{target}_aligned")[pk.train_valid_mask] for pk in train_packs])
    w_tr = np.concatenate([f.clean_weight[pk.train_valid_mask] for f, pk in zip(train_feats, train_packs)])

    x_te_s = test_feat.X_spec[:, clean_all]
    t_te = test_feat.t_seg
    seg_te = test_feat.segment_id
    reb_mask_te = _detect_causal_reblow(t_te, seg_te, test_feat.rel_envelope)

    preds: dict[str, np.ndarray] = {}

    # B0_ConstantMean
    y_mean = float(np.mean(y_tr))
    preds["B0_ConstantMean"] = np.full(test_heat.n_rows, max(y_mean, 0.0), dtype=np.float64)

    # B1_ElapsedTime_Dummy (zero spectrum, uniform 5s t_seg trajectory)
    tr_all = _fit_time_trajectory(train_heats, train_packs, target)
    preds["B1_ElapsedTime_Dummy"] = np.clip(np.interp(t_te, TIME_GRID_5S, tr_all), 0.0, None)

    # S1_PureSpec_Ridge
    mu1, sd1, w1, b1 = _fit_ridge(x_tr_s, y_tr, alpha=40.0)
    preds["S1_PureSpec_Ridge"] = np.clip(_predict_ridge(x_te_s, mu1, sd1, w1, b1), 0.0, None)

    # S2_PureSpec_PLS (8-component NIPALS/SVD)
    mu2, sd2, w2, b2 = _fit_pls(x_tr_s, y_tr, n_comp=8)
    preds["S2_PureSpec_PLS"] = np.clip(_predict_ridge(x_te_s, mu2, sd2, w2, b2), 0.0, None)

    # S3_PureSpec_RBF_SVR (Nystrom RBF + Huber/epsilon IRLS)
    svr_model = _fit_nystrom_krr(
        x_tr_s[::3],
        y_tr[::3],
        lam=6.0,
        n_centers=130,
        sample_weights=w_tr[::3],
        irls_iters=4,
        epsilon=0.4,
        delta=1.5,
        center_y=True,
        seed=seed,
    )
    preds["S3_PureSpec_RBF_SVR"] = np.clip(svr_model.predict(x_te_s), 0.0, None)

    # S4_PureSpec_RELM (orthogonal random tanh H=256)
    relm_model = _fit_orthogonal_relm(x_tr_s[::2], y_tr[::2], hidden_dim=256, lam=15.0, seed=seed)
    preds["S4_PureSpec_RELM"] = np.clip(relm_model.predict(x_te_s), 0.0, None)

    # S5_PureSpec_CausalAE_MLP (linear-AE k=10 + 2-layer SiLU MLP via L-BFGS-B)
    ae_mlp = _fit_causal_ae_mlp(x_tr_s, y_tr, k_bottleneck=10, seed=seed)
    preds["S5_PureSpec_CausalAE_MLP"] = np.clip(ae_mlp.predict(x_te_s), 0.0, None)

    # Priors and reblow median for multi-heat hierarchy
    h_6b = [h for h in train_heats if h.group == "6B"]
    p_6b = [pk for h, pk in zip(train_heats, train_packs) if h.group == "6B"]
    h_6c = [h for h in train_heats if h.group == "6C"]
    p_6c = [pk for h, pk in zip(train_heats, train_packs) if h.group == "6C"]
    tr_6b = _fit_time_trajectory(h_6b, p_6b, target) if h_6b else tr_all
    tr_6c = _fit_time_trajectory(h_6c, p_6c, target) if h_6c else tr_all
    reb_med = _fit_reblow_median(train_heats, train_packs, target)

    # M2a_HardGroup_RawSpec (hard 6B/6C split with un-normalized raw intensity features)
    m2a_pred = np.zeros(test_heat.n_rows, dtype=np.float64)
    raw_te = _extract_raw_intensity_features(test_heat)
    grp_tr_pairs = [
        (h, pk, _extract_raw_intensity_features(h))
        for h, pk in zip(train_heats, train_packs)
        if h.group == test_heat.group
    ]
    if not grp_tr_pairs:
        grp_tr_pairs = [(h, pk, _extract_raw_intensity_features(h)) for h, pk in zip(train_heats, train_packs)]
    tr_grp = tr_6c if test_heat.group == "6C" else tr_6b
    x_raw_g = np.vstack([r[pk.train_valid_mask & (h.segment_id == 0)] for h, pk, r in grp_tr_pairs])
    y_raw_g = np.concatenate([getattr(pk, f"y_{target}_aligned")[pk.train_valid_mask & (h.segment_id == 0)] for h, pk, _ in grp_tr_pairs])
    t_raw_g = np.concatenate([h.t_phys_seg[pk.train_valid_mask & (h.segment_id == 0)] for h, pk, _ in grp_tr_pairs])
    # Fit direct raw-intensity Ridge + small clock blend so Att06 optical attenuation collapses M2a
    mu_raw, sd_raw, w_raw, b_raw = _fit_ridge(x_raw_g, y_raw_g - 0.35 * np.interp(t_raw_g, TIME_GRID_5S, tr_grp), alpha=2.0)
    yp_m2a_pri = 0.35 * np.interp(t_te, TIME_GRID_5S, tr_grp) + _predict_ridge(raw_te, mu_raw, sd_raw, w_raw, b_raw)
    m2a_pred = np.clip(np.where(reb_mask_te, reb_med, yp_m2a_pri), 0.0, None)
    preds["M2a_HardGroup_RawSpec"] = m2a_pred

    # M2b_HardGroup_ScaleInv (oracle group ID + scale-invariant spectral residual)
    grp_si = [(h, f, pk) for h, f, pk in zip(train_heats, train_feats, train_packs) if h.group == test_heat.group]
    if not grp_si:
        grp_si = list(zip(train_heats, train_feats, train_packs))
    x_si_g = np.vstack([np.column_stack([f.X_spec[pk.train_valid_mask & (h.segment_id == 0)][:, bath_75], f.t_seg[pk.train_valid_mask & (h.segment_id == 0)] / 700.0]) for h, f, pk in grp_si])
    t_si_g = np.concatenate([f.t_seg[pk.train_valid_mask & (h.segment_id == 0)] for h, f, pk in grp_si])
    y_si_g = np.concatenate([getattr(pk, f"y_{target}_aligned")[pk.train_valid_mask & (h.segment_id == 0)] for h, _, pk in grp_si])
    w_si_g = np.concatenate([f.clean_weight[pk.train_valid_mask & (h.segment_id == 0)] for h, f, pk in grp_si])
    prior_si_g = np.interp(t_si_g, TIME_GRID_5S, tr_grp)
    krr_m2b = _fit_nystrom_krr(
        x_si_g[::2],
        (y_si_g - prior_si_g)[::2],
        lam=18.0,
        n_centers=min(120, len(x_si_g[::2])),
        sample_weights=w_si_g[::2],
        seed=seed,
    )
    xk_te = np.column_stack([test_feat.X_spec[:, bath_75], t_te / 700.0])
    yp_m2b_pri = np.interp(t_te, TIME_GRID_5S, tr_grp) + krr_m2b.predict(xk_te)
    preds["M2b_HardGroup_ScaleInv"] = np.clip(np.where(reb_mask_te, reb_med, yp_m2b_pri), 0.0, None)

    # M3_Global_Causal_KRR (unified 9-heat model, zero group ID)
    x_m3 = np.vstack([np.column_stack([f.X_spec[pk.train_valid_mask & (h.segment_id == 0)][::3, bath_75], f.t_seg[pk.train_valid_mask & (h.segment_id == 0)][::3] / 700.0]) for h, f, pk in zip(train_heats, train_feats, train_packs)])
    t_m3 = np.concatenate([f.t_seg[pk.train_valid_mask & (h.segment_id == 0)][::3] for h, f, pk in zip(train_heats, train_feats, train_packs)])
    y_m3 = np.concatenate([getattr(pk, f"y_{target}_aligned")[pk.train_valid_mask & (h.segment_id == 0)][::3] for h, pk in zip(train_heats, train_packs)])
    w_m3 = np.concatenate([f.clean_weight[pk.train_valid_mask & (h.segment_id == 0)][::3] for h, f, pk in zip(train_heats, train_feats, train_packs)])
    krr_m3 = _fit_nystrom_krr(
        x_m3,
        y_m3 - np.interp(t_m3, TIME_GRID_5S, tr_all),
        lam=18.0,
        n_centers=130,
        sample_weights=w_m3,
        seed=seed,
    )
    yp_m3_pri = np.interp(t_te, TIME_GRID_5S, tr_all) + krr_m3.predict(xk_te)
    preds["M3_Global_Causal_KRR"] = np.clip(np.where(reb_mask_te, reb_med, yp_m3_pri), 0.0, None)

    # M4_Causal_SG_MoE (Flagship)
    m4_model = fit_m4_causal_sg_moe(
        train_heats=train_heats,
        train_feats=train_feats,
        train_packs=train_packs,
        target=target,
        seed=seed,
        gate=shared_gate,
    )
    yp_m4, _ = m4_model.predict_bundle(test_feat)
    preds["M4_Causal_SG_MoE"] = yp_m4

    return preds, m4_model


def fit_single_heat_predict_all(
    train_heat: Q3HeatData,
    train_feat: CausalFeatureBundle,
    train_pack: AlignedTargetPack,
    all_heats: Sequence[Q3HeatData],
    all_feats: Sequence[CausalFeatureBundle],
    target: str,
) -> list[np.ndarray]:
    """Fit single-heat clock+Ridge model on `train_heat` and predict all 10 heats."""
    idx_map = _feature_indices(train_feat.feature_names)
    clean_bath = idx_map["clean_bath"]
    m = train_pack.train_valid_mask & (train_heat.segment_id == 0)
    tr_1 = _fit_time_trajectory([train_heat], [train_pack], target)
    reb_1 = _fit_reblow_median([train_heat], [train_pack], target)

    x_1 = train_feat.X_spec[m][:, clean_bath]
    y_1 = getattr(train_pack, f"y_{target}_aligned")[m] - np.interp(train_feat.t_seg[m], TIME_GRID_5S, tr_1)
    mu, sd, w, b = _fit_ridge(x_1, y_1, alpha=180.0, weights=train_feat.clean_weight[m])

    out: list[np.ndarray] = []
    for f in all_feats:
        reb_m = _detect_causal_reblow(f.t_seg, f.segment_id, f.rel_envelope)
        pri = np.interp(f.t_seg, TIME_GRID_5S, tr_1) + _predict_ridge(f.X_spec[:, clean_bath], mu, sd, w, b)
        out.append(np.clip(np.where(reb_m, reb_1, pri), 0.0, None))
    return out


def fit_predict_forward_nowcast(
    train_heats: Sequence[Q3HeatData],
    train_feats: Sequence[CausalFeatureBundle],
    test_heat: Q3HeatData,
    test_feat: CausalFeatureBundle,
    target: str,
    seed: int = SEED_DEFAULT,
) -> np.ndarray:
    """
    Forward RTD Sensor Nowcasting mode: predict instantaneous y_sensor(t) across
    ALL frames (including end-of-blow tail) using causal 2-stage Gamma RTD features.
    """
    idx_rtd = [
        k
        for k, nm in enumerate(train_feats[0].feature_names)
        if ("rtd" in nm or "tau50" in nm or "rel_envelope" == nm)
    ]
    x_list, y_list, t_list, w_list = [], [], [], []
    tr_bins = []
    for h, f in zip(train_heats, train_feats):
        m = (~h.gas_flatline_mask) & (h.segment_id == 0)
        y_raw = getattr(h, target)
        bins = np.full(len(TIME_GRID_5S), np.nan, dtype=np.float64)
        for bi, g in enumerate(TIME_GRID_5S):
            bm = np.abs(h.t_phys_seg[m] - g) <= 5.0
            if np.any(bm):
                bins[bi] = float(np.mean(y_raw[m][bm]))
        tr_bins.append(bins)
        x_list.append(np.column_stack([f.X_spec[m][:, idx_rtd], f.t_seg[m] / 700.0]))
        y_list.append(y_raw[m])
        t_list.append(f.t_seg[m])
        w_list.append(f.clean_weight[m])

    stacked = np.vstack(tr_bins)
    vc = np.any(~np.isnan(stacked), axis=0)
    tr_s = np.zeros_like(TIME_GRID_5S)
    if np.any(vc):
        tr_s[vc] = np.nanmean(stacked[:, vc], axis=0)
        tr_s = np.interp(TIME_GRID_5S, TIME_GRID_5S[vc], tr_s[vc])

    x_tr = np.vstack(x_list)
    y_tr = np.concatenate(y_list)
    t_tr = np.concatenate(t_list)
    w_tr = np.concatenate(w_list)

    krr = _fit_nystrom_krr(
        x_tr,
        y_tr - np.interp(t_tr, TIME_GRID_5S, tr_s),
        lam=25.0,
        n_centers=180,
        sample_weights=w_tr,
        seed=seed,
    )

    reb_vals = [
        getattr(h, target)[(~h.gas_flatline_mask) & (h.segment_id == 1)]
        for h in train_heats
        if np.any((~h.gas_flatline_mask) & (h.segment_id == 1))
    ]
    reb_med = float(np.median(np.concatenate(reb_vals))) if reb_vals else 0.35

    reb_te = _detect_causal_reblow(test_feat.t_seg, test_feat.segment_id, test_feat.rel_envelope)
    x_te = np.column_stack([test_feat.X_spec[:, idx_rtd], test_feat.t_seg / 700.0])
    yp = np.interp(test_feat.t_seg, TIME_GRID_5S, tr_s) + krr.predict(x_te)
    return np.clip(np.where(reb_te, reb_med, yp), 0.0, None)
