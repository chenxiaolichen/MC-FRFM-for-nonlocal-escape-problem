# -*- coding: utf-8 -*-
# Target-radius study adapted from the supplied RFM_FracLevy_ep.py.
# Fixed manuscript parameters; only alpha and exterior target radius vary.
# The unused original MFET-style residual helper is intentionally omitted.


import sys, os
sys.path.append(os.path.abspath(os.path.join(__file__, "..", "..")))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "3")

import time
import math
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import argparse
import csv
from datetime import datetime
from pathlib import Path
import torch
import gc

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(BASE_DIR, "..", "..")))

import pyrfm
from pyrfm.geometry import Square2D, Circle2D
from torch.distributions.beta import Beta
from scipy.special import betainc

if torch.cuda.is_available():
    torch.set_default_device("cuda")
else:
    torch.set_default_device("cpu")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DTYPE = torch.float32
torch.set_default_dtype(DTYPE)


dim = 2
domain = [-1.0, 1.0, -1.0, 1.0]


ALPHA = 0.5
epsilon = 0.25
N_int = 12800
N_boundary = 0
M_mc_train = 400

r0 = 0.35
r_eps = 0.01
point_batch_size = 200
mc_chunk_size = 250
n_subdomains = 3
n_hidden_sub = 400
global_hidden = 300
lambda_reg = 1e-10
bc_weight = 1.0
adaptive_strategy = "none"




use_column_scaling = True
RANDOM_SEED = 42

OUTPUT_DIR = os.path.join(BASE_DIR, "ep_target_radius_output")


EVAL_REF_GRID_N = 40



def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def convert_to_tensor(obj, device, dtype=None):
    if dtype is None:
        dtype = torch.get_default_dtype()
    if isinstance(obj, torch.Tensor):
        return obj.to(device=device, dtype=dtype)
    if hasattr(obj, "cat"):
        obj = obj.cat(dim=1)
        if isinstance(obj, torch.Tensor):
            return obj.to(device=device, dtype=dtype)
    if isinstance(obj, np.ndarray):
        return torch.as_tensor(obj, dtype=dtype, device=device)
    if isinstance(obj, (list, tuple)):
        return torch.tensor(obj, dtype=dtype, device=device)
    if hasattr(obj, "numpy"):
        return torch.as_tensor(obj.numpy(), dtype=dtype, device=device)
    raise TypeError(f"Unsupported type: {type(obj)}")

def sphere_surface_area(d):
    return 2.0 * math.pi ** (d / 2.0) / math.gamma(d / 2.0)

def my_gamma(d, alpha):
    val = 2 ** alpha * math.gamma((alpha + d) / 2.0) / (
        math.pi ** (d / 2.0) * math.gamma(-alpha / 2.0)
    )
    return abs(val)

def inside_domain_torch(X):
    return (X[:, 0]**2 + X[:, 1]**2 < 1.0)

def drift_field(X):
    return torch.zeros_like(X)

def solve_linear_system_qr(A, b, lambda_reg=1e-4):
    device_ = A.device
    dtype_ = A.dtype
    A = torch.nan_to_num(A, nan=0.0, posinf=1e6, neginf=-1e6)
    b = torch.nan_to_num(b, nan=0.0, posinf=1e6, neginf=-1e6)
    n_cols = A.shape[1]
    reg_term = (lambda_reg ** 0.5) * torch.eye(n_cols, device=device_, dtype=dtype_)
    A_reg = torch.cat([A, reg_term], dim=0)
    b_reg = torch.cat([b, torch.zeros(n_cols, 1, device=device_, dtype=dtype_)], dim=0)
    try:
        Q, R = torch.linalg.qr(A_reg, mode="reduced")
        x = torch.linalg.solve_triangular(R, Q.T @ b_reg, upper=True)
        return x
    except Exception as e:
        print(f"[Warning] QR solve failed: {e}, fallback to lstsq")
        out = torch.linalg.lstsq(A_reg, b_reg)
        return out.solution

def solve_linear_system_scaled(A, b, lambda_reg=1e-4):
    col_norm = torch.norm(A, dim=0, keepdim=True).clamp_min(1e-12)
    A_scaled = A / col_norm
    w_scaled = solve_linear_system_qr(A_scaled, b, lambda_reg=lambda_reg)
    w = w_scaled / col_norm.T
    return w

def solve_weighted_least_squares(A, b, weights, lambda_reg=1e-4, use_column_scaling=True):
    sqrt_w = torch.sqrt(weights.clamp_min(1e-15))
    if sqrt_w.dim() == 1:
        sqrt_w = sqrt_w.unsqueeze(1)
    A_w = A * sqrt_w
    b_w = b * sqrt_w
    if use_column_scaling:
        return solve_linear_system_scaled(A_w, b_w, lambda_reg=lambda_reg)
    else:
        return solve_linear_system_qr(A_w, b_w, lambda_reg=lambda_reg)


class MixedConvectionFractionalRFM(pyrfm.RFMBase):
    def __init__(self, dim, n_hidden, domain, n_subdomains, global_hidden=300, pou=pyrfm.PsiB, rf=pyrfm.RFTanH):
        if isinstance(domain, (list, tuple)) and len(domain) == 4:
            geo = Square2D(
                center=[(domain[0] + domain[1]) / 2.0, (domain[2] + domain[3]) / 2.0],
                radius=[(domain[1] - domain[0]) / 2.0, (domain[3] - domain[2]) / 2.0]
            )
        else:
            geo = domain
        super().__init__(dim=dim, n_hidden=n_hidden, domain=geo, n_subdomains=n_subdomains, pou=pou, rf=rf)
        bounding_box = self.domain.get_bounding_box()
        center = torch.tensor([(bounding_box[2 * i + 1] + bounding_box[2 * i]) / 2.0 for i in range(dim)], dtype=self.dtype, device=self.device)
        radius = torch.tensor([(bounding_box[2 * i + 1] - bounding_box[2 * i]) / 2.0 for i in range(dim)], dtype=self.dtype, device=self.device)
        self.global_model = rf(dim=dim, center=center, radius=radius, n_hidden=global_hidden)

    def features(self, x, use_sparse=False):
        dev = x.device
        dtype = x.dtype
        sub_feat = super().features(x, use_sparse)
        sub_feat = convert_to_tensor(sub_feat, dev, dtype=dtype)
        global_feat = self.global_model.forward(x.to(dev))
        global_feat = convert_to_tensor(global_feat, dev, dtype=dtype)
        return torch.cat([sub_feat, global_feat], dim=1)

    def forward(self, x):
        if self.W is None:
            return torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device)
        feats = self.features(x)
        W = convert_to_tensor(self.W, x.device, dtype=x.dtype)
        return feats @ W

    def solve(self, A, b, lambda_reg=1e-4, use_column_scaling=True):
        A = A.to(device=self.device, dtype=self.dtype)
        b = b.view(-1, 1).to(device=self.device, dtype=self.dtype)
        if use_column_scaling:
            self.W = solve_linear_system_scaled(A, b, lambda_reg=lambda_reg)
        else:
            self.W = solve_linear_system_qr(A, b, lambda_reg=lambda_reg)


def predict_u(rf, X):
    W = convert_to_tensor(rf.W, X.device, dtype=X.dtype)
    raw_pred = feature_matrix(rf, X) @ W
    return raw_pred

def feature_matrix(rf, X):
    with torch.inference_mode():
        return convert_to_tensor(rf.features(X), X.device, dtype=X.dtype)

def features_derivative_analytic(rf, X, axis):
    with torch.inference_mode():
        dev = X.device
        dtype = X.dtype
        sub_deriv = convert_to_tensor(rf.features_derivative(x=X, axis=axis), dev, dtype=dtype)
        global_deriv = rf.global_model.first_derivative(X.to(dev), axis)
        global_deriv = convert_to_tensor(global_deriv, dev, dtype=dtype)
        return torch.cat([sub_deriv, global_deriv], dim=1)

def fractional_laplacian_on_features(rf, X, alpha, M=250, r0=0.35, r_eps=1e-4, batch_size=200, mc_chunk_size=250, target_radius=2.0):
    if not math.isfinite(target_radius) or target_radius < 1.0:
        raise ValueError("target_radius must be finite and >= 1")
    target_r2 = target_radius ** 2
    device_ = X.device; dtype_ = X.dtype; d = X.shape[1]; N = X.shape[0]
    S = sphere_surface_area(d); C_d_alpha = my_gamma(d, alpha)

    with torch.inference_mode():
        test_feat = feature_matrix(rf, X[:1])
        total_hidden = test_feat.shape[1]

    A_result = torch.zeros(N, total_hidden, dtype=dtype_, device=device_)

    b_result = torch.zeros(N, 1, dtype=dtype_, device=device_)
    b_near = torch.zeros_like(b_result)
    b_far = torch.zeros_like(b_result) 

    beta_int = Beta(torch.tensor([2.0 - alpha], dtype=dtype_, device=device_), torch.tensor([1.0], dtype=dtype_, device=device_))
    beta_ext = Beta(torch.tensor([alpha], dtype=dtype_, device=device_), torch.tensor([1.0], dtype=dtype_, device=device_))

    for batch_start in range(0, N, batch_size):
        batch_end = min(batch_start + batch_size, N)
        X_batch = X[batch_start:batch_end]
        batch_N = X_batch.shape[0]

        with torch.inference_mode():
            feat_x = feature_matrix(rf, X_batch)

        E_int_acc = torch.zeros(batch_N, total_hidden, dtype=dtype_, device=device_)
        E_out_acc_A = torch.zeros(batch_N, total_hidden, dtype=dtype_, device=device_)

        E_int_acc_b = torch.zeros(batch_N, 1, dtype=dtype_, device=device_)
        E_out_acc_b = torch.zeros(batch_N, 1, dtype=dtype_, device=device_)

        processed = 0
        while processed < M:
            m_now = min(mc_chunk_size, M - processed)
            with torch.inference_mode():
                xi = torch.randn(batch_N, m_now, d, device=device_, dtype=dtype_)
                xi = xi / torch.norm(xi, dim=-1, keepdim=True).clamp_min(1e-12)
                r_int = torch.clamp(beta_int.sample((batch_N * m_now,)).reshape(batch_N, m_now, 1) * r0, min=r_eps)
                r_ext = torch.clamp(r0 / beta_ext.sample((batch_N * m_now,)).reshape(batch_N, m_now, 1), min=r0)

                x_int_r = (X_batch[:, None, :] + r_int * xi).reshape(-1, d)
                x_int_l = (X_batch[:, None, :] - r_int * xi).reshape(-1, d)
                x_ext_r = (X_batch[:, None, :] + r_ext * xi).reshape(-1, d)
                x_ext_l = (X_batch[:, None, :] - r_ext * xi).reshape(-1, d)

                mask_int_r, mask_int_l = inside_domain_torch(x_int_r), inside_domain_torch(x_int_l)

                feat_int_r = torch.zeros(x_int_r.shape[0], total_hidden, dtype=dtype_, device=device_)
                feat_int_l = torch.zeros_like(feat_int_r)
                if mask_int_r.any(): feat_int_r[mask_int_r] = feature_matrix(rf, x_int_r[mask_int_r])
                if mask_int_l.any(): feat_int_l[mask_int_l] = feature_matrix(rf, x_int_l[mask_int_l])
                feat_int_r, feat_int_l = feat_int_r.reshape(batch_N, m_now, -1), feat_int_l.reshape(batch_N, m_now, -1)
                
                mask_ext_r = inside_domain_torch(x_ext_r)
                mask_ext_l = inside_domain_torch(x_ext_l)

                feat_ext_r_flat = torch.zeros(x_ext_r.shape[0], total_hidden, dtype=dtype_, device=device_)
                feat_ext_l_flat = torch.zeros(x_ext_l.shape[0], total_hidden, dtype=dtype_, device=device_)

                if mask_ext_r.any():
                    feat_ext_r_flat[mask_ext_r] = feature_matrix(rf, x_ext_r[mask_ext_r])
                if mask_ext_l.any():
                    feat_ext_l_flat[mask_ext_l] = feature_matrix(rf, x_ext_l[mask_ext_l])

                feat_ext_r = feat_ext_r_flat.reshape(batch_N, m_now, -1)
                feat_ext_l = feat_ext_l_flat.reshape(batch_N, m_now, -1)

                r2_int_r = x_int_r[:, 0]**2 + x_int_r[:, 1]**2
                r2_int_l = x_int_l[:, 0]**2 + x_int_l[:, 1]**2

                g_int_r = (r2_int_r >= target_r2).to(dtype_).reshape(batch_N, m_now, 1)
                g_int_l = (r2_int_l >= target_r2).to(dtype_).reshape(batch_N, m_now, 1)
                r2_ext_r = x_ext_r[:, 0]**2 + x_ext_r[:, 1]**2
                r2_ext_l = x_ext_l[:, 0]**2 + x_ext_l[:, 1]**2
                g_ext_r = (r2_ext_r >= target_r2).to(dtype_).reshape(batch_N, m_now, 1)
                g_ext_l = (r2_ext_l >= target_r2).to(dtype_).reshape(batch_N, m_now, 1)

                kernel_int = 1.0 / (r_int ** 2)
                E_int_acc += torch.sum((2.0 * feat_x.unsqueeze(1) - feat_int_r - feat_int_l) * kernel_int, dim=1)
                E_out_acc_A += torch.sum((2.0 * feat_x.unsqueeze(1) - feat_ext_r - feat_ext_l), dim=1)
                E_int_acc_b += torch.sum((g_int_r + g_int_l) * kernel_int,dim=1)
                E_out_acc_b += torch.sum((g_ext_r + g_ext_l), dim=1) 

            processed += m_now

        E_int_batch = (S * r0 ** (2.0 - alpha) / (2.0 * (2.0 - alpha))) * (E_int_acc / M)
        E_out_batch_A = (S * r0 ** (-alpha) / (2.0 * alpha)) * (E_out_acc_A / M)

        E_int_batch_b = (S * r0 ** (2.0 - alpha) / (2.0 * (2.0 - alpha))) * (E_int_acc_b / M)
        E_out_batch_b = (S * r0 ** (-alpha) / (2.0 * alpha)) * (E_out_acc_b / M)

        A_result[batch_start:batch_end] = C_d_alpha * (E_int_batch + E_out_batch_A)
        b_result[batch_start:batch_end] = C_d_alpha * (E_int_batch_b + E_out_batch_b)
        b_near[batch_start:batch_end] = C_d_alpha * E_int_batch_b
        b_far[batch_start:batch_end] = C_d_alpha * E_out_batch_b

    return (torch.nan_to_num(A_result, nan=0.0),
            torch.nan_to_num(b_result, nan=0.0), b_near, b_far)


# The target is E_R = { |x| >= R }, while the computational domain is fixed.
def exact_ep(r, alpha, target_radius):
    """Exact EP, including the prescribed exterior values; r >= 0."""
    r = np.asarray(r, dtype=np.float64)
    if not (0 < alpha < 2) or not math.isfinite(target_radius) or target_radius < 1:
        raise ValueError("Require 0 < alpha < 2 and finite R >= 1")
    if target_radius == 1.0:
        return np.ones_like(r)
    inside = r < 1.0
    result = np.array(r >= target_radius, dtype=np.float64)
    z = (1.0 - r[inside] ** 2) / (target_radius ** 2 - r[inside] ** 2)
    result[inside] = betainc(alpha / 2.0, 1.0 - alpha / 2.0, np.clip(z, 0.0, 1.0))
    return result


def predict_ep(model, xy, target_radius):
    """Zero-extended interior expansion + the exact exterior indicator."""
    xy = np.asarray(xy, dtype=np.float64)
    radii = np.linalg.norm(xy, axis=1)
    inside = radii < 1.0
    raw = (radii >= target_radius).astype(np.float64)
    if np.any(inside):
        with torch.inference_mode():
            X = torch.as_tensor(xy[inside], dtype=DTYPE, device=device)
            raw[inside] = predict_u(model, X).detach().cpu().numpy().reshape(-1)
    return raw, np.clip(raw, 0.0, 1.0)


def evaluate_ep(model, alpha, target_radius):
    line = np.linspace(-1.0, 1.0, EVAL_REF_GRID_N)
    Xg, Yg = np.meshgrid(line, line)
    xy = np.column_stack([Xg.ravel(), Yg.ravel()])
    radii = np.linalg.norm(xy, axis=1)
    mask = radii < 1.0
    raw, pred = predict_ep(model, xy, target_radius)
    ref = exact_ep(radii, alpha, target_radius)
    denom = np.linalg.norm(ref[mask]) + 1e-12 * np.sqrt(mask.sum())
    rel = np.linalg.norm(pred[mask] - ref[mask]) / denom
    raw_rel = np.linalg.norm(raw[mask] - ref[mask]) / denom
    # A radial cross-section, not a radial average. Full-grid errors above.
    r_line = np.linspace(0.0, 1.0, 101, endpoint=False)
    raw_line, pred_line = predict_ep(model, np.column_stack([r_line, np.zeros_like(r_line)]), target_radius)
    return dict(x=Xg, y=Yg, mask=mask.reshape(Xg.shape),
                pred=pred.reshape(Xg.shape), raw=raw.reshape(Xg.shape),
                ref=ref.reshape(Xg.shape), relative_l2=float(rel),
                raw_relative_l2=float(raw_rel), n_test=int(mask.sum()),
                max_abs_error=float(np.max(np.abs(pred[mask]-ref[mask]))),
                raw_min=float(raw[mask].min()), raw_max=float(raw[mask].max()),
                clipped_fraction=float(np.mean((raw[mask]<0)|(raw[mask]>1))),
                r_line=r_line, pred_line=pred_line, raw_line=raw_line,
                ref_line=exact_ep(r_line, alpha, target_radius))


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def solve_target(alpha, target_radius, seed):
    # Reset the seed for EACH radius: same random features, collocation and MC
    # samples for a given alpha, rather than different random draws for each R.
    set_seed(seed)
    synchronize()
    start = time.perf_counter()
    model = MixedConvectionFractionalRFM(dim=dim, n_hidden=n_hidden_sub,
              domain=domain, n_subdomains=n_subdomains, global_hidden=global_hidden)
    circle = Circle2D(center=[0.0, 0.0], radius=1.0)
    X_in = convert_to_tensor(circle.in_sample(N_int), device, dtype=DTYPE)
    # The original manuscript uses interior collocation only. Filter any
    # exact-boundary points if returned by the geometry sampler; report count.
    n_sampled = len(X_in)
    X_in = X_in[inside_domain_torch(X_in)]
    if len(X_in) == 0:
        raise RuntimeError("No interior collocation points returned by Circle2D")
    if len(X_in) != n_sampled:
        print(f"Excluded {n_sampled-len(X_in)} non-interior collocation points.", flush=True)
    A_frac, b_frac, b_near, b_far = fractional_laplacian_on_features(
        model, X_in, alpha, M=M_mc_train, r0=r0, r_eps=r_eps,
        batch_size=point_batch_size, mc_chunk_size=mc_chunk_size,
        target_radius=target_radius)
    # Same sign convention as original EP code: -epsilon*A*c = -epsilon*b.
    A_pde = -epsilon * A_frac
    b_pde = -epsilon * b_frac
    model.W = solve_linear_system_scaled(A_pde, b_pde, lambda_reg=lambda_reg)
    synchronize()
    elapsed = time.perf_counter() - start
    # Check near/far contributions independently of the solution errors.
    near_n = int(torch.count_nonzero(b_near > 0).item())
    far_n = int(torch.count_nonzero(b_far > 0).item())
    near_max = float(b_near.max().item())
    if target_radius >= 1.0 + r0 and near_n:
        print("WARNING: nonzero near-field contribution at R >= 1+r0; inspect masks.", flush=True)
    if target_radius < 1.0 + r0 and not near_n:
        print("WARNING: no near-field hits sampled, despite geometric overlap.", flush=True)
    diagnostics = dict(alpha=alpha, R=target_radius, epsilon=epsilon, seed=seed,
        N_int_requested=N_int, N_int_actual=len(X_in), N_features=A_frac.shape[1],
        M=M_mc_train, r0=r0, r_eps=r_eps, lambda_reg=lambda_reg,
        near_nonzero_points=near_n, near_fraction=near_n/len(X_in),
        near_max=near_max, near_mean=float(b_near.mean().item()),
        far_nonzero_points=far_n, far_mean=float(b_far.mean().item()), time_s=elapsed)
    del A_frac, b_frac, A_pde, b_pde, b_near, b_far
    ev = evaluate_ep(model, alpha, target_radius)
    diagnostics.update({k: ev[k] for k in ['relative_l2','raw_relative_l2','n_test',
                        'max_abs_error','raw_min','raw_max','clipped_fraction']})
    return diagnostics, ev


def plot_summary(rows, output):
    """Paper figure: radial cross-sections and full-disk relative L2 errors."""
    output = Path(output)
    if not rows:
        raise ValueError('No results to plot.')
    alphas = [0.5, 1.0, 1.5]
    radii = sorted({float(row['R']) for row in rows})
    # Keep the same colors for a given radius in all three EP panels.
    standard_radii = [1.0, 1.05, 1.1, 1.2, 1.35, 1.5, 2.0, 3.0]
    palette = plt.get_cmap('tab10')
    extra_radii = [R for R in radii if R not in standard_radii]
    color_index = {R: i for i, R in enumerate(standard_radii + extra_radii)}
    colors = {R: palette(color_index[R] % 10) for R in radii}
    styles = {'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 13,
              'xtick.labelsize': 10, 'ytick.labelsize': 10,
              'legend.fontsize': 10, 'axes.linewidth': 0.8,
              'pdf.fonttype': 42, 'ps.fonttype': 42}
    with plt.rc_context(styles):
        fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.5))
        axes = axes.ravel()
        fig.subplots_adjust(left=0.087, right=0.98, bottom=0.09,
                            top=0.81, wspace=0.27, hspace=0.43)
        radius_handles = []
        for R in radii:
            radius_handles.append(Line2D([0], [0], color=colors[R], lw=1.7,
                                         label=rf'$R={R:g}$'))
        fig.legend(handles=radius_handles, loc='upper center',
                   bbox_to_anchor=(0.5, 0.994), ncol=min(8, len(radii)),
                   frameon=False, handlelength=1.8, columnspacing=1.05,
                   handletextpad=0.45)
        method_handles = [
            Line2D([0], [0], color='0.2', lw=1.6, label='Reference'),
            Line2D([0], [0], color='0.2', marker='o', linestyle='None',
                   markerfacecolor='white', markersize=4, label='MC-fRFM')]
        fig.legend(handles=method_handles, loc='upper center',
                   bbox_to_anchor=(0.5, 0.945), ncol=2, frameon=False,
                   handlelength=2.0, columnspacing=2.0)
        for i, a in enumerate(alphas):
            ax = axes[i]
            subset = sorted((v for v in rows if float(v['alpha']) == a),
                            key=lambda v: float(v['R']))
            for row in subset:
                R = float(row['R'])
                with np.load(output / f'alpha{a:g}_R{R:g}.npz') as data:
                    rr, pp = data['r_line'], data['pred_line']
                # Include the exact boundary limit in the reference only;
                # numerical points are the saved, strictly interior samples.
                dense_r = np.linspace(0.0, 1.0, 1501)
                ax.plot(dense_r, exact_ep(dense_r, a, R), color=colors[R], lw=1.5)
                ax.plot(rr[::5], pp[::5], linestyle='None', marker='o',
                        markersize=3.6, markerfacecolor='white',
                        markeredgecolor=colors[R], markeredgewidth=0.9, zorder=3)
            ax.set(xlabel=r'$\|\mathbf{x}\|_2$', ylabel='EP', xlim=(0, 1), ylim=(-0.025, 1.04),
                   title=rf'$\alpha={a:.1f}$')
            ax.set_xticks(np.linspace(0, 1, 6))
            ax.set_yticks(np.linspace(0, 1, 6))
            if not subset:
                ax.text(0.5, 0.5, 'Not computed', ha='center', transform=ax.transAxes)

        ax = axes[3]
        # R=1 is the constant-solution consistency check. Keep it in the EP
        # panels and report it separately, instead of compressing this axis.
        for a, marker, color in zip(alphas, ['o', 's', '^'],
                                    [palette(0), palette(1), palette(2)]):
            subset = sorted((v for v in rows if float(v['alpha']) == a
                             and float(v['R']) > 1.0), key=lambda v: float(v['R']))
            if subset:
                ax.plot([float(v['R']) for v in subset],
                        [float(v['relative_l2']) for v in subset],
                        color=color, marker=marker, markersize=4.5, lw=1.5,
                        label=rf'$\alpha={a:.1f}$')
        if radii and min(radii) <= 1 + r0 <= max(radii):
            ax.axvline(1+r0, color='0.45', ls='--', lw=1,
                       label=rf'$R=1+r_0$')
        ax.set(xlabel=r'Target radius $R$', ylabel=r'Relative $L^2$ error',
               title='Error over the unit disk', ylim=(0, None))
        ax.set_yscale('linear')
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.ticklabel_format(axis='y', style='sci', scilimits=(-2, -2),
                            useMathText=True)
        if len(radii) > 1:
            ax.set_xlim(min(radii)-0.025*(max(radii)-min(radii)),
                        max(radii)+0.035*(max(radii)-min(radii)))
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc='best', frameon=False, fontsize=9)
        fig.savefig(output / 'EP_target_radius.png', dpi=300, bbox_inches='tight')
        fig.savefig(output / 'EP_target_radius.pdf', bbox_inches='tight')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='MC-fRFM EP: exterior target radius study on the unit disk')
    parser.add_argument('--alpha', nargs='+', type=float, choices=[0.5, 1.0, 1.5], default=[0.5, 1.0, 1.5])
    parser.add_argument('--R', nargs='+', type=float, default=[1.0,1.05,1.1,1.2,1.35,1.5,2.0,3.0])
    parser.add_argument('--seed', type=int, default=RANDOM_SEED)
    parser.add_argument('--output', type=Path, default=Path(OUTPUT_DIR))
    args = parser.parse_args()
    if any(not (0<a<2) for a in args.alpha) or any(not math.isfinite(R) or R<1 for R in args.R):
        parser.error('Require 0 < alpha < 2 and finite R >= 1')
    if len(set(args.alpha))!=len(args.alpha) or len(set(args.R))!=len(args.R):
        parser.error('Duplicate alpha or R values')
    # Each invocation has its own directory, so pilot runs never overwrite old data.
    output = args.output / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    print(f'Device: {device}; CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")}; dtype={DTYPE}', flush=True)
    print(f'Output: {output}', flush=True)
    rows = []
    for a in args.alpha:
        for R in args.R:
            print(f'\n===== alpha={a:g}, epsilon={epsilon:g}, R={R:g} =====', flush=True)
            row, ev = solve_target(a, R, args.seed)
            np.savez_compressed(output / f'alpha{a:g}_R{R:g}.npz', **ev)
            with (output / 'results.csv').open('a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if not rows: writer.writeheader()
                writer.writerow(row)
            rows.append(row)
            print(f"Interior points: {row['N_int_actual']}; features: {row['N_features']}; test points: {row['n_test']}", flush=True)
            print(f"Relative L2 error = {row['relative_l2']:.6e} ({100*row['relative_l2']:.3f}%)", flush=True)
            print(f"Raw relative L2 error = {row['raw_relative_l2']:.6e}; clipped fraction = {row['clipped_fraction']:.3%}", flush=True)
            print(f"Near-field nonzero points = {row['near_nonzero_points']}/{row['N_int_actual']}; near mean = {row['near_mean']:.6e}; far mean = {row['far_mean']:.6e}", flush=True)
            print(f"Total solve time = {row['time_s']:.4f} s", flush=True)
            del ev
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
    plot_summary(rows, output)
    print(f'Finished. Results saved in {output}', flush=True)


if __name__ == '__main__':
    main()
