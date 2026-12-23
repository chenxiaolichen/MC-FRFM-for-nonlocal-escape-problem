# -*- coding: utf-8 -*-


import sys, os
sys.path.append(os.path.abspath(os.path.join(__file__, "..", "..")))
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import time
import math
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
import gc

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.abspath(os.path.join(BASE_DIR, "..", "..")))

import pyrfm
from pyrfm.geometry import Square2D, Circle2D
from torch.distributions.beta import Beta
import scipy.integrate as integrate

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
epsilon = 1.0
N_int = 6800
N_boundary = 200
M_mc_train = 1000

r0 = 0.35
r_eps = 0.01
point_batch_size = 200
mc_chunk_size = 250
n_subdomains = 4
n_hidden_sub = 300
global_hidden = 200
lambda_reg = 1e-8
bc_weight = 1.0
adaptive_strategy = "none"




use_column_scaling = True
RANDOM_SEED = 42

OUTPUT_DIR = os.path.join(BASE_DIR, "ep_output")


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
    return (X[:, 0]**2 + X[:, 1]**2 <= 1.0)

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

def fractional_laplacian_on_features(rf, X, alpha, M=250, r0=0.35, r_eps=1e-4, batch_size=200, mc_chunk_size=250):
    device_ = X.device; dtype_ = X.dtype; d = X.shape[1]; N = X.shape[0]
    S = sphere_surface_area(d); C_d_alpha = my_gamma(d, alpha)

    with torch.inference_mode():
        test_feat = feature_matrix(rf, X[:1])
        total_hidden = test_feat.shape[1]

    A_result = torch.zeros(N, total_hidden, dtype=dtype_, device=device_)

    b_result = torch.zeros(N, 1, dtype=dtype_, device=device_) 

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

                g_int_r = (r2_int_r >= 4.0).to(dtype_).reshape(batch_N, m_now, 1)
                g_int_l = (r2_int_l >= 4.0).to(dtype_).reshape(batch_N, m_now, 1)
                r2_ext_r = x_ext_r[:, 0]**2 + x_ext_r[:, 1]**2
                r2_ext_l = x_ext_l[:, 0]**2 + x_ext_l[:, 1]**2
                g_ext_r = (r2_ext_r >= 4.0).to(dtype_).reshape(batch_N, m_now, 1)
                g_ext_l = (r2_ext_l >= 4.0).to(dtype_).reshape(batch_N, m_now, 1)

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

    return torch.nan_to_num(A_result, nan=0.0), torch.nan_to_num(b_result, nan=0.0)

def convection_on_features(rf, X):
    b = drift_field(X)
    cx = b[:, 0:1]
    cy = b[:, 1:2]
    dphi_dx = features_derivative_analytic(rf, X, axis=0)
    dphi_dy = features_derivative_analytic(rf, X, axis=1)
    return cx * dphi_dx + cy * dphi_dy

def fractional_laplacian_apply_model(rf, X, alpha, M=200, r0=0.35, r_eps=0.01, batch_size=256, mc_chunk_size=100):
    device_ = X.device
    dtype_ = X.dtype
    d = X.shape[1]
    N = X.shape[0]
    S = sphere_surface_area(d)
    C_d_alpha = my_gamma(d, alpha)
    values = torch.zeros(N, 1, dtype=dtype_, device=device_)
    beta_int = Beta(torch.tensor([2.0 - alpha], dtype=dtype_, device=device_), torch.tensor([1.0], dtype=dtype_, device=device_))
    beta_ext = Beta(torch.tensor([alpha], dtype=dtype_, device=device_), torch.tensor([1.0], dtype=dtype_, device=device_))

    for batch_start in range(0, N, batch_size):
        batch_end = min(batch_start + batch_size, N)
        X_batch = X[batch_start:batch_end]
        batch_N = X_batch.shape[0]

        with torch.inference_mode():
            u_x = predict_u(rf, X_batch)

        E_int_acc = torch.zeros(batch_N, 1, dtype=dtype_, device=device_)
        E_out_acc = torch.zeros(batch_N, 1, dtype=dtype_, device=device_)
        processed = 0

        while processed < M:
            m_now = min(mc_chunk_size, M - processed)
            with torch.inference_mode():
                xi = torch.randn(batch_N, m_now, d, device=device_, dtype=dtype_)
                xi = xi / torch.norm(xi, dim=-1, keepdim=True).clamp_min(1e-12)
                r_int = beta_int.sample((batch_N * m_now,)).reshape(batch_N, m_now, 1) * r0
                r_int = torch.clamp(r_int, min=r_eps)
                r_ext = r0 / beta_ext.sample((batch_N * m_now,)).reshape(batch_N, m_now, 1)
                r_ext = torch.clamp(r_ext, min=r0)

                x_int_r, x_int_l = (X_batch[:, None, :] + r_int * xi).reshape(-1, d), (X_batch[:, None, :] - r_int * xi).reshape(-1, d)
                x_ext_r, x_ext_l = (X_batch[:, None, :] + r_ext * xi).reshape(-1, d), (X_batch[:, None, :] - r_ext * xi).reshape(-1, d)

                mask_int_r, mask_int_l = inside_domain_torch(x_int_r), inside_domain_torch(x_int_l)
                mask_ext_r, mask_ext_l = inside_domain_torch(x_ext_r), inside_domain_torch(x_ext_l)

                u_int_r = torch.zeros(x_int_r.shape[0], 1, dtype=dtype_, device=device_)
                u_int_l, u_ext_r, u_ext_l = torch.zeros_like(u_int_r), torch.zeros_like(u_int_r), torch.zeros_like(u_int_r)

                if mask_int_r.any(): u_int_r[mask_int_r] = predict_u(rf, x_int_r[mask_int_r])
                if mask_int_l.any(): u_int_l[mask_int_l] = predict_u(rf, x_int_l[mask_int_l])
                if mask_ext_r.any(): u_ext_r[mask_ext_r] = predict_u(rf, x_ext_r[mask_ext_r])
                if mask_ext_l.any(): u_ext_l[mask_ext_l] = predict_u(rf, x_ext_l[mask_ext_l])

                u_int_r, u_int_l = u_int_r.reshape(batch_N, m_now, 1), u_int_l.reshape(batch_N, m_now, 1)
                u_ext_r, u_ext_l = u_ext_r.reshape(batch_N, m_now, 1), u_ext_l.reshape(batch_N, m_now, 1)

                kernel_int = 1.0 / (r_int ** 2)
                integrand_int = 2.0 * u_x.unsqueeze(1) - u_int_r - u_int_l
                integrand_ext = 2.0 * u_x.unsqueeze(1) - u_ext_r - u_ext_l

                E_int_acc += torch.sum(integrand_int * kernel_int, dim=1)
                E_out_acc += torch.sum(integrand_ext, dim=1)

            processed += m_now

        E_int_batch = (S * r0 ** (2.0 - alpha) / (2.0 * (2.0 - alpha))) * (E_int_acc / M)
        E_out_batch = (S * r0 ** (-alpha) / (2.0 * alpha)) * (E_out_acc / M)
        values[batch_start:batch_end] = C_d_alpha * (E_int_batch + E_out_batch)

    return torch.nan_to_num(values, nan=0.0, posinf=1e6, neginf=-1e6)

def pde_apply_model(rf, X, alpha, epsilon):
    W = convert_to_tensor(rf.W, X.device, dtype=X.dtype)
    dphi_dx, dphi_dy = features_derivative_analytic(rf, X, axis=0), features_derivative_analytic(rf, X, axis=1)
    b = drift_field(X)
    cx, cy = b[:, 0:1], b[:, 1:2]
    conv = cx * (dphi_dx @ W) + cy * (dphi_dy @ W)
    frac = fractional_laplacian_apply_model(rf=rf, X=X, alpha=alpha, M=M_mc_train, r0=r0, r_eps=r_eps, batch_size=point_batch_size, mc_chunk_size=mc_chunk_size)
    return conv - epsilon * frac

def compute_pde_matrix(rf, X_in, alpha, epsilon):
    
    A_frac, b_frac = fractional_laplacian_on_features(rf, X_in, alpha, M=M_mc_train, r0=r0, r_eps=r_eps, batch_size=point_batch_size, mc_chunk_size=mc_chunk_size)
    A_conv = torch.zeros_like(A_frac) 
    
    
    A_pde = A_conv - epsilon * A_frac
    b_pde = -epsilon * b_frac
    
    return A_pde, b_pde

def build_full_system(rf, X_in, X_bc, alpha, epsilon, A_pde=None, b_pde=None):
    if A_pde is None: A_pde, b_pde = compute_pde_matrix(rf, X_in, alpha, epsilon)
    A_bc = feature_matrix(rf, X_bc)
    b_bc = torch.zeros(X_bc.shape[0], 1, device=X_bc.device, dtype=X_bc.dtype)
    return A_pde, b_pde, A_bc, b_bc





def evaluate_residual_only(model, alpha, epsilon, n_eval=41):
    x_eval, y_eval = np.linspace(domain[0], domain[1], n_eval), np.linspace(domain[2], domain[3], n_eval)
    Xg, Yg = np.meshgrid(x_eval, y_eval)
    X_eval = torch.tensor(np.column_stack([Xg.flatten(), Yg.flatten()]), dtype=DTYPE, device=device)
    
    
    r2 = X_eval[:, 0]**2 + X_eval[:, 1]**2
    mask = r2 < 1.0
    
    if not mask.any():
        return {"l2_residual": 0.0, "max_residual": 0.0}

    
    X_eval_in = X_eval[mask]

    with torch.no_grad(): 
        u_pred = predict_u(model, X_eval_in).cpu().numpy()
        lhs = pde_apply_model(model, X_eval_in, alpha, epsilon)
        residuals = (lhs + 1.0).abs().cpu().numpy()

    return {
        "l2_residual": np.sqrt(np.mean(residuals**2)), 
        "max_residual": np.max(residuals), 
        "u_min": float(np.min(u_pred)), 
        "u_max": float(np.max(u_pred)), 
        "u_mean": float(np.mean(u_pred))
    }



def evaluate_model_with_analytical_reference(model, alpha, epsilon, n_eval=61):
    x_eval, y_eval = np.linspace(domain[0], domain[1], n_eval), np.linspace(domain[2], domain[3], n_eval)
    Xg, Yg = np.meshgrid(x_eval, y_eval)
    X_eval = torch.tensor(np.column_stack([Xg.flatten(), Yg.flatten()]), dtype=DTYPE, device=device)

    
    with torch.no_grad(): 
        u_rfm = predict_u(model, X_eval).cpu().numpy().reshape(n_eval, n_eval)
        u_rfm = np.clip(u_rfm, 0.0, 1.0) 

    
    u_exact = np.zeros_like(Xg)
    r_grid = np.sqrt(Xg**2 + Yg**2)
    mask = r_grid < 1.0
    
    coeff = (2.0 * np.sin(np.pi * alpha / 2.0)) / np.pi

    def exact_ep_at_radius(r):
        if r >= 1.0:
            return 0.0

        def integrand(rho):
            return (
                rho * (rho**2 - 1.0)**(-alpha / 2.0)
                / (rho**2 - r**2)
            )

        val, _ = integrate.quad(
            integrand, 2.0, np.inf,
            epsabs=1e-11,
            epsrel=1e-11,
            limit=300
        )

        return coeff * (1.0 - r**2)**(alpha / 2.0) * val

    r_values, inverse = np.unique(
        r_grid[mask], return_inverse=True
    )

    exact_values = np.array([
        exact_ep_at_radius(r) for r in r_values
    ])

    u_exact[mask] = exact_values[inverse]

  
    mask_np = (Xg**2 + Yg**2 < 1.0)
    u_rfm[~mask_np] = 0.0  
    u_exact[~mask_np] = 0.0
    
    abs_error = np.zeros_like(u_exact)
    abs_error[mask_np] = np.abs(u_rfm[mask_np] - u_exact[mask_np])
    
    l2_error = np.sqrt(np.mean(abs_error[mask_np] ** 2))
    relative_l2_error = l2_error / (np.sqrt(np.mean(u_exact[mask_np] ** 2)) + 1e-12)

    return {
        "x": Xg, "y": Yg, "u_pred": u_rfm, "u_exact_ref": u_exact, "abs_error": abs_error,
        "l2_error": l2_error, "max_error": np.max(abs_error), "relative_l2_error": relative_l2_error,
        "u_min": float(np.min(u_rfm[mask_np])), "u_max": float(np.max(u_rfm[mask_np])), "u_mean": float(np.mean(u_rfm[mask_np])),
        "exact_min": float(np.min(u_exact[mask_np])), "exact_max": float(np.max(u_exact[mask_np])), "exact_mean": float(np.mean(u_exact[mask_np])),
        
    }

def solve_rfm(alpha, epsilon, num_collocation, num_boundary):
    print(f"\n[RFM] alpha={alpha}, epsilon={epsilon}, Strategy=none")
    rfm_start_time = time.perf_counter()
    model = MixedConvectionFractionalRFM(dim=dim, n_hidden=n_hidden_sub, domain=domain, n_subdomains=n_subdomains, global_hidden=global_hidden)
    
    

    cx = (domain[0] + domain[1]) / 2.0
    cy = (domain[2] + domain[3]) / 2.0
    radius = min((domain[1] - domain[0]) / 2.0, (domain[3] - domain[2]) / 2.0)
    circle = Circle2D(center=[cx, cy], radius=radius)
    X_in = convert_to_tensor(circle.in_sample(num_collocation), device, dtype=DTYPE)
    X_bc = convert_to_tensor(circle.on_sample(num_boundary), device, dtype=DTYPE)

    print("===== Initialize a uniform sampling matrix =====")
    A_pde, b_pde, A_bc, b_bc = build_full_system(model, X_in, X_bc, alpha, epsilon)
    
   
    A_total = torch.cat([A_pde, bc_weight * A_bc], dim=0)
    b_total = torch.cat([b_pde, bc_weight * b_bc], dim=0)
        
    model.W = solve_linear_system_scaled(A_total, b_total, lambda_reg=lambda_reg)
    

    

    rfm_elapsed = time.perf_counter() - rfm_start_time

    eval_final = evaluate_model_with_analytical_reference(model=model, alpha=alpha, epsilon=epsilon, n_eval=EVAL_REF_GRID_N)

    return {
        "rfm_time": rfm_elapsed, "model": model, "eval": eval_final
    }



from matplotlib.ticker import FixedLocator, FormatStrFormatter, FuncFormatter
def plot_rfm_exact_error(result, alpha, epsilon):
    ev = result["eval"]
    X, Y, u_rfm, u_exact, abs_error = (
        ev["x"],
        ev["y"],
        ev["u_pred"],
        ev["u_exact_ref"],
        ev["abs_error"],
    )

    x_len = domain[1] - domain[0]
    y_len = domain[3] - domain[2]
    domain_aspect_ratio = x_len / y_len
    domain_area = x_len * y_len

   
    vmin = np.min([np.min(u_rfm), np.min(u_exact)])
    vmax = np.max([np.max(u_rfm), np.max(u_exact)])
    levels = np.linspace(vmin, vmax, 100)
    exact_6_ticks_main = np.linspace(vmin, vmax, 6)

    
    exact_integral = np.mean(u_exact) * domain_area
    global_rel_error_field = abs_error / (exact_integral + 1e-12)
    err_min = 0.0
    err_max = np.max(global_rel_error_field)
    exact_6_ticks_err = np.linspace(err_min, err_max, 6)

    plt.rcParams['axes.labelsize'] = 15
    plt.rcParams['xtick.labelsize'] = 15
    plt.rcParams['ytick.labelsize'] = 15
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=120)

   
    im1 = axes[0].contourf(X, Y, u_rfm, levels=levels, cmap="viridis")
    axes[0].set_title(
        "MC-fRFM\n" + rf"$\alpha$={alpha}, $\epsilon$={epsilon}",
        fontsize=17,
        fontweight="bold",
        pad=15,
        multialignment="center",
    )
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_aspect(domain_aspect_ratio, adjustable="box")

    
    cbar1 = fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    cbar1.ax.yaxis.set_major_locator(FixedLocator(exact_6_ticks_main))
    cbar1.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    
    im2 = axes[1].contourf(X, Y, u_exact, levels=levels, cmap="viridis")
    axes[1].set_title(
        "Reference\n" + rf"$\alpha$={alpha}, $\epsilon$={epsilon}",
        fontsize=17,
        fontweight="bold",
        pad=15,
        multialignment="center",
    )
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    axes[1].set_aspect(domain_aspect_ratio, adjustable="box")

   
    cbar2 = fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    cbar2.ax.yaxis.set_major_locator(FixedLocator(exact_6_ticks_main))
    cbar2.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

  
    im3 = axes[2].contourf(X, Y, global_rel_error_field, levels=100, cmap="viridis")
    axes[2].set_title(
        "Relative Error",
        fontsize=17,
        fontweight="bold",
        pad=15,
        multialignment="center",
    )
    axes[2].set_xlabel("x")
    axes[2].set_ylabel("y")
    axes[2].set_aspect(domain_aspect_ratio, adjustable="box")

    cbar3 = fig.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)

  
    if err_max > 0:
        exp = int(np.floor(np.log10(err_max)))
        scale = 10**exp
        cbar3.ax.text(
            0.5,
            1.02,
            f"1e{exp}",
            transform=cbar3.ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=12,
        )
        cbar3.ax.yaxis.set_major_locator(FixedLocator(exact_6_ticks_err))
        cbar3.ax.yaxis.set_major_formatter(
            FuncFormatter(lambda val, pos: f"{val / scale:.2f}")
        )
    else:
        cbar3.ax.yaxis.set_major_locator(FixedLocator(exact_6_ticks_err))
        cbar3.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    plt.tight_layout()
    fname = os.path.join(OUTPUT_DIR, f"rfm_exact_alpha{alpha}_eps{epsilon}.png")
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {fname}")

def main():
    set_seed(RANDOM_SEED)
    ensure_dir(OUTPUT_DIR)
    
    alphas = [0.5, 1.0, 1.5]
    # alphas = [0.5]

    # epsilons = [0.25, 0.33, 0.41, 0.5, 0.58, 0.66, 0.75, 0.83, 0.91, 1.0]
    # epsilons = [0.25,0.33,0.41]
    epsilons = [0.25, 0.5, 0.75, 1.0] 

    print("=" * 72)
    print("2D Mixed Convection - Fractional Equation MFET Automated Batch Testing Started")
    print("=" * 72)

    for a in alphas:
    
        
        for e in epsilons:
            global ALPHA, epsilon, N_int, N_boundary, M_mc_train,r0, r_eps
            global point_batch_size, mc_chunk_size, n_subdomains, n_hidden_sub, global_hidden
            global lambda_reg, bc_weight, adaptive_strategy
            
            ALPHA, epsilon = a, e
            
            if ALPHA < 1.0:
                N_int, N_boundary = 12800, 0       
                M_mc_train = 400 
                r0, r_eps = 0.35, 0.01
                point_batch_size, mc_chunk_size = 200, 250
                n_subdomains, n_hidden_sub, global_hidden = 3, 400, 300
                lambda_reg, bc_weight = 1e-10, 2.0  
                adaptive_strategy = "none" 
            else:
                N_int, N_boundary = 12800, 0     
                M_mc_train = 400
                r0, r_eps = 0.35, 0.01
                point_batch_size, mc_chunk_size = 200, 250
                n_subdomains, n_hidden_sub, global_hidden = 3, 400, 300
                lambda_reg, bc_weight = 1e-10, 2.0  
                adaptive_strategy = "none" 

            print(f"\n>>>>>>>> Starting to calculate groups: alpha={ALPHA}, epsilon={epsilon} <<<<<<<<")
            
            result = solve_rfm(
                alpha=ALPHA, epsilon=epsilon,
                num_collocation=N_int, num_boundary=N_boundary  
            )

            ev = result["eval"]
            
           
       

            
            print("\n" + "=" * 72)
            print(f"Parameter group [alpha={ALPHA}, epsilon={epsilon}] calculation completed")
            print(f"Total time = {result['rfm_time']:.4f} s")
            print("-" * 72)
            
            print(f"Relative L2 error = {ev['relative_l2_error']:.6e} ({ev['relative_l2_error'] * 100:.2f}%)")
            
            print("-" * 72)
            print(f"RFM u_min = {ev['u_min']:.6e}")
            print(f"RFM u_max = {ev['u_max']:.6e}")
            print(f"RFM u_mean = {ev['u_mean']:.6e}")
            
            print("-" * 72)
            print(f"Exact ref min = {ev['exact_min']:.6e}")
            print(f"Exact ref max = {ev['exact_max']:.6e}")
            print(f"Exact ref mean= {ev['exact_mean']:.6e}")
            print("=" * 72)
            # ================================================================

            plot_rfm_exact_error(result, ALPHA, epsilon)
            
            del result, ev
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            gc.collect()



if __name__ == "__main__":
    main()