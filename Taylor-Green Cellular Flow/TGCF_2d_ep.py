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

domain = [-2.0, 2.0, -2.0, 2.0]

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
MC_REF_PATHS = 100000     
MC_REF_DT = 0.0005        
MC_REF_TMAX = 50.0      
MC_REF_POINT_CHUNK = 200 
MC_REF_CLIP_NONNEGATIVE = True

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
    return (X[:, 0]**2 + X[:, 1]**2 <= 4.0)

def drift_field(X):
    x = X[:, 0:1]
    y = X[:, 1:2]
    
    U0 = 1.0
    bx = U0 * torch.sin(math.pi * x) * torch.cos(math.pi * y)
    by = -U0 * torch.cos(math.pi * x) * torch.sin(math.pi * y)
    
    return torch.cat([bx, by], dim=1)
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

                g_int_r = (r2_int_r >= 9.0).to(dtype_).reshape(batch_N, m_now, 1)
                g_int_l = (r2_int_l >= 9.0).to(dtype_).reshape(batch_N, m_now, 1)

                r2_ext_r = x_ext_r[:, 0]**2 + x_ext_r[:, 1]**2
                r2_ext_l = x_ext_l[:, 0]**2 + x_ext_l[:, 1]**2
                g_ext_r = (r2_ext_r >= 9.0).to(dtype_).reshape(batch_N, m_now, 1)
                g_ext_l = (r2_ext_l >= 9.0).to(dtype_).reshape(batch_N, m_now, 1)

                kernel_int = 1.0 / (r_int ** 2)
                E_int_acc += torch.sum((2.0 * feat_x.unsqueeze(1) - feat_int_r - feat_int_l) * kernel_int, dim=1)
                E_out_acc_A += torch.sum((2.0 * feat_x.unsqueeze(1) - feat_ext_r - feat_ext_l), dim=1)
                E_int_acc_b += torch.sum((g_int_r + g_int_l) * kernel_int,dim=1)
                
                E_out_acc_b += torch.sum(g_ext_r + g_ext_l, dim=1) 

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
    
    A_conv = convection_on_features(rf, X_in) 
    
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
    mask = r2 < 4.0  
    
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



def sample_isotropic_alpha_stable_jump(shape_N, d, alpha, epsilon, dt, device, dtype):
    beta = alpha / 2.0
    U = torch.rand(shape_N, 1, device=device, dtype=dtype) * math.pi
    W = torch.empty(shape_N, 1, device=device, dtype=dtype).exponential_(1.0)
    S = (torch.sin(beta * U) / (torch.sin(U).clamp_min(1e-12) ** (1.0 / beta))) * ((torch.sin((1.0 - beta) * U) / W.clamp_min(1e-12)) ** ((1.0 - beta) / beta))
    G = torch.randn(shape_N, d, device=device, dtype=dtype)
    return (epsilon * dt) ** (1.0 / alpha) * torch.sqrt(2.0 * S) * G

def mc_reference_solution_ep(X0, alpha, epsilon, n_paths=MC_REF_PATHS, dt=MC_REF_DT, tmax=MC_REF_TMAX, point_chunk=MC_REF_POINT_CHUNK):
    device_, dtype_, N = X0.device, X0.dtype, X0.shape[0]
    out_prob = torch.zeros(N, 1, device=device_, dtype=dtype_)
    n_steps = int(tmax / dt)

    for start in range(0, N, point_chunk):
        end = min(start + point_chunk, N)
        X_start = X0[start:end]
        B = X_start.shape[0]
        
        X = X_start[:, None, :].repeat(1, n_paths, 1).reshape(-1, 2)
        alive = torch.ones(X.shape[0], device=device_, dtype=torch.bool)
        success = torch.zeros(X.shape[0], device=device_, dtype=dtype_)

        for step in range(n_steps):
            if not alive.any(): break
            Xa = X[alive]
            jump = sample_isotropic_alpha_stable_jump(Xa.shape[0], 2, alpha, epsilon, dt, device_, dtype_)
            Xa_new = Xa + drift_field(Xa) * dt + jump
            X[alive] = Xa_new
            
            r2_new = Xa_new[:, 0]**2 + Xa_new[:, 1]**2
            exited_D = r2_new >= 4.0 
            
            if exited_D.any():
                alive_idx = alive.nonzero(as_tuple=False).reshape(-1)
                just_exited_idx = alive_idx[exited_D]
                
                landed_in_A = r2_new[exited_D] >= 9.0
                success[just_exited_idx] = landed_in_A.to(dtype_)
                
                alive[just_exited_idx] = False

        out_prob[start:end] = success.reshape(B, n_paths).mean(dim=1).unsqueeze(1)
        print(f"[MC EP Reference] points {start}-{end}/{N}, mean_prob={out_prob[start:end].mean().item():.4f}")

    return out_prob

def evaluate_model_with_mc_reference(model, alpha, epsilon, n_eval=EVAL_REF_GRID_N, mc_paths=MC_REF_PATHS, mc_dt=MC_REF_DT, mc_tmax=MC_REF_TMAX):
    x_eval, y_eval = np.linspace(domain[0], domain[1], n_eval), np.linspace(domain[2], domain[3], n_eval)
    Xg, Yg = np.meshgrid(x_eval, y_eval)
    X_eval_flat = torch.tensor(np.column_stack([Xg.flatten(), Yg.flatten()]), dtype=DTYPE, device=device)

    mask_torch = (X_eval_flat[:, 0]**2 + X_eval_flat[:, 1]**2) <= 4.0
    mask_np = mask_torch.cpu().numpy().reshape(n_eval, n_eval)

    u_rfm = np.zeros((n_eval, n_eval))
    u_mc = np.zeros((n_eval, n_eval))
    mc_elapsed = 0.0

    if mask_torch.any():
        X_in = X_eval_flat[mask_torch]
        
        with torch.no_grad():
            u_rfm_in = predict_u(model, X_in).cpu().numpy().flatten()
            u_rfm_in = np.clip(u_rfm_in, 0.0, 1.0) 
            u_rfm[mask_np] = u_rfm_in

        mc_cache_dir = os.path.join(OUTPUT_DIR, "mc_ep_cache")
        ensure_dir(mc_cache_dir)
        mc_filename = f"SL_mc_ep_alpha{alpha}_eps{epsilon}_neval{n_eval}_paths{mc_paths}.npy"
        mc_filepath = os.path.join(mc_cache_dir, mc_filename)
        
        if os.path.exists(mc_filepath):
            print(f"\n===== [Cache Hit] Quickly read EP MC reference solution: {mc_filename} =====")
            u_mc_in = np.load(mc_filepath)
        else:
            print(f"\n===== [High-precision MC] Start {mc_paths} paths to compute EP reference solution =====")
            with torch.no_grad():
                mc_start_time = time.perf_counter()
                u_mc_in = mc_reference_solution_ep(X0=X_in, alpha=alpha, epsilon=epsilon, n_paths=mc_paths, dt=mc_dt, tmax=mc_tmax, point_chunk=MC_REF_POINT_CHUNK).cpu().numpy().flatten()
                mc_elapsed = time.perf_counter() - mc_start_time
            np.save(mc_filepath, u_mc_in)
            
        u_mc[mask_np] = u_mc_in

    abs_error = np.zeros((n_eval, n_eval))
    abs_error[mask_np] = np.abs(u_rfm[mask_np] - u_mc[mask_np])
    l2_error = np.sqrt(np.mean(abs_error[mask_np] ** 2))
    relative_l2_error = l2_error / (np.sqrt(np.mean(u_mc[mask_np] ** 2)) + 1e-12)

    return {
        "x": Xg, "y": Yg, "u_pred": u_rfm, "u_mc_ref": u_mc, "abs_error": abs_error, "mask": mask_np,
        "l2_error": l2_error, "relative_l2_error": relative_l2_error,
        "u_min": float(np.min(u_rfm[mask_np])), "u_max": float(np.max(u_rfm[mask_np])), "u_mean": float(np.mean(u_rfm[mask_np])),
        "mc_min": float(np.min(u_mc[mask_np])), "mc_max": float(np.max(u_mc[mask_np])), "mc_mean": float(np.mean(u_mc[mask_np])),"mc_time": mc_elapsed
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

    print("===== Initialize uniform sampling matrix A =====")
    A_pde, b_pde, A_bc, b_bc = build_full_system(model, X_in, X_bc, alpha, epsilon)
    
    
    A_total = torch.cat([A_pde, bc_weight * A_bc], dim=0)
    b_total = torch.cat([b_pde, bc_weight * b_bc], dim=0)
        
    model.W = solve_linear_system_scaled(A_total, b_total, lambda_reg=lambda_reg)
    



   
    rfm_elapsed = time.perf_counter() - rfm_start_time


    eval_final = evaluate_model_with_mc_reference(
        model=model, 
        alpha=alpha, 
        epsilon=epsilon, 
        n_eval=EVAL_REF_GRID_N,
        mc_paths=MC_REF_PATHS,   
        mc_dt=MC_REF_DT,         
        mc_tmax=MC_REF_TMAX      
    )

    return {
        "rfm_time": rfm_elapsed, "model": model, "eval": eval_final
    }


def plot_parameter_heatmaps(
    records, alphas, epsilons, output_dir,
    quantity_label, field_key="u_pred", figure_title=None, filename=None
):
    """Draw the same 3 x 4 parameter heatmaps used for the Stuart-Landau case."""
    from matplotlib.ticker import ScalarFormatter, FormatStrFormatter

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10.5,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    os.makedirs(output_dir, exist_ok=True)

    if not records:
        raise ValueError("No fields were collected for the parameter heatmap.")

    # Use one common color scale across all (alpha, epsilon) combinations.
    all_values = []
    for rec in records:
        field = np.asarray(rec[field_key], dtype=float)
        mask = np.asarray(rec["mask"], dtype=bool)
        valid = field[mask]
        valid = valid[np.isfinite(valid)]
        if valid.size:
            all_values.append(valid)

    if not all_values:
        raise ValueError(f"No finite values found for field '{field_key}'.")

    # MFET and EP are nonnegative; zero also gives the dark exterior background.
    vmin = 0.0
    vmax = max(float(np.max(values)) for values in all_values)
    if vmax <= 0.0:
        vmax = 1.0
    levels = np.linspace(vmin, vmax, 26)

    record_map = {
        (float(rec["alpha"]), float(rec["epsilon"])): rec
        for rec in records
    }

    nrows, ncols = len(alphas), len(epsilons)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(9.0, 6.6),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    fig.subplots_adjust(
        left=0.105, right=0.895,
        bottom=0.095, top=0.905,
        wspace=0.12, hspace=0.19,
    )

    # The TGCF computational domain is the disk of radius 2 (not radius 1).
    center_x = 0.5 * (domain[0] + domain[1])
    center_y = 0.5 * (domain[2] + domain[3])
    radius = min(
        0.5 * (domain[1] - domain[0]),
        0.5 * (domain[3] - domain[2]),
    )
    theta = np.linspace(0.0, 2.0 * np.pi, 400)
    circle_x = center_x + radius * np.cos(theta)
    circle_y = center_y + radius * np.sin(theta)
    x_ticks = [center_x - radius, center_x, center_x + radius]
    y_ticks = [center_y - radius, center_y, center_y + radius]

    contour = None
    for i, alpha in enumerate(alphas):
        for j, epsilon_value in enumerate(epsilons):
            ax = axes[i, j]
            rec = record_map.get((float(alpha), float(epsilon_value)))
            if rec is None:
                rec = next((
                    item for item in records
                    if np.isclose(float(item["alpha"]), float(alpha))
                    and np.isclose(float(item["epsilon"]), float(epsilon_value))
                ), None)
            if rec is None:
                raise ValueError(
                    f"Missing result for alpha={alpha}, epsilon={epsilon_value}."
                )

            X = np.asarray(rec["x"])
            Y = np.asarray(rec["y"])
            field = np.asarray(rec[field_key], dtype=float)
            mask = np.asarray(rec["mask"], dtype=bool)

            # Retain zero outside the disk to reproduce the dark viridis background.
            field_plot = np.where(mask & np.isfinite(field), field, 0.0)
            contour = ax.contourf(
                X, Y, field_plot,
                levels=levels,
                cmap="viridis",
                extend="neither",
            )
            ax.plot(circle_x, circle_y, color="black", linewidth=0.55, alpha=0.75)
            ax.set_xlim(center_x - 1.02 * radius, center_x + 1.02 * radius)
            ax.set_ylim(center_y - 1.02 * radius, center_y + 1.02 * radius)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks(x_ticks)
            ax.set_yticks(y_ticks)
            ax.tick_params(
                axis="both", labelsize=9.5,
                length=2.8, width=0.7, pad=2.0
            )
            ax.grid(False)

            if i == 0:
                ax.set_title(
                    rf"$\epsilon={epsilon_value:g}$",
                    fontsize=11.5, pad=5
                )
            if i == nrows - 1:
                ax.set_xlabel(r"$x$", fontsize=11.0, labelpad=2)
            if j == 0:
                ax.set_ylabel(r"$y$", fontsize=11.0, labelpad=2)

        row_box = axes[i, 0].get_position()
        row_center = 0.5 * (row_box.y0 + row_box.y1)
        fig.text(
            0.052, row_center,
            rf"$\alpha={alpha:g}$",
            ha="center", va="center",
            rotation=90,
            fontsize=11.5,
        )

    if figure_title is None:
        figure_title = quantity_label
    fig.suptitle(figure_title, fontsize=13.0, y=0.965)

    # Rectangular shared colorbar, matching the Stuart-Landau figures.
    cax = fig.add_axes([0.918, 0.16, 0.018, 0.68])
    cbar = fig.colorbar(contour, cax=cax, extend="neither")
    cbar.set_ticks(np.linspace(vmin, vmax, 5))
    cbar.ax.tick_params(labelsize=9.5, length=2.5, width=0.7)
    cbar.set_label(quantity_label, fontsize=10.5, labelpad=7)

    if field_key == "relative_error_field":
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((-2, 2))
        cbar.formatter = formatter
        cbar.update_ticks()
    else:
        cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    if filename is None:
        filename = f"{quantity_label}_parameter_heatmap"
    png_path = os.path.join(output_dir, filename + ".png")
    pdf_path = os.path.join(output_dir, filename + ".pdf")
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved parameter heatmap: {png_path} and {pdf_path}")

def plot_aep_sensitivity(records, alphas, epsilons, output_dir):
    import os
    import math
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, FormatStrFormatter

    print("\n===== Drawing AEP sensitivity plots =====")

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 18,
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    os.makedirs(output_dir, exist_ok=True)

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    markers = ['o', 's', '^', 'D']

    arrow_color = "#222222"
    spine_linewidth = 1.2

    # Format numbers in legends.
    def fmt_num(x):
        if abs(10 * x - round(10 * x)) < 1e-10:
            return f"{x:.1f}"
        return f"{x:.2f}"

    # Adaptive and rounded y-axis upper bound.
    def nice_upper_bound(ymax):
        if ymax <= 0:
            return 1.0

        raw_top = 1.12 * ymax
        magnitude = 10 ** math.floor(math.log10(raw_top))

        candidates = [
            1 * magnitude,
            2 * magnitude,
            2.5 * magnitude,
            5 * magnitude,
            10 * magnitude,
        ]

        step = min(
            candidates,
            key=lambda s: abs(raw_top / s - 5)
        )

        return math.ceil(raw_top / step) * step

    # Common y-axis range for both AEP figures.
    y_values = [float(r["rfm_aep"]) for r in records]

    if not y_values:
        raise ValueError("No AEP data available.")

    y_top = nice_upper_bound(max(y_values))

    # --------------------------------------------------
    # Add short arrowheads to both coordinate axes.
    # --------------------------------------------------
    def add_axis_arrows(ax):

        ax.annotate(
            "",
            xy=(1.045, 0),
            xytext=(0.975, 0),
            xycoords="axes fraction",
            arrowprops=dict(
                arrowstyle="-|>",
                color=arrow_color,
                lw=1.2,
                mutation_scale=17,
                shrinkA=0,
                shrinkB=0,
            ),
            annotation_clip=False,
        )

        ax.annotate(
            "",
            xy=(0, 1.045),
            xytext=(0, 0.975),
            xycoords="axes fraction",
            arrowprops=dict(
                arrowstyle="-|>",
                color=arrow_color,
                lw=1.2,
                mutation_scale=17,
                shrinkA=0,
                shrinkB=0,
            ),
            annotation_clip=False,
        )

    # --------------------------------------------------
    # Common plotting function.
    # --------------------------------------------------
    def place_legend(fig, ax, preferred):
        # Try the preferred layout first; move only if it covers a curve.
        common = dict(frameon=False, fontsize=16, handlelength=2.0,
                      handletextpad=0.5, borderaxespad=0.3, labelspacing=0.35)
        candidates = [preferred]
        candidates += [dict(loc=loc) for loc in
                       ("upper right", "upper left", "center right",
                        "center left", "lower right", "lower left")]
        candidates += [dict(loc=loc, ncol=2, columnspacing=0.8,
                            labelspacing=0.15, borderpad=0.15)
                       for loc in ("lower right", "lower left", "upper right",
                                   "upper left", "center right")]
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        paths = [line.get_path().transformed(line.get_transform())
                 for line in ax.lines]
        for candidate in candidates:
            legend = ax.legend(**{**common, **candidate})
            box = legend.get_window_extent(renderer)
            if not any(path.intersects_bbox(box, filled=False) for path in paths):
                return legend
        # No free corner found: retain Matplotlib's least-overlap placement.
        return ax.legend(loc="best", **common)

    def draw_panel(
        group_key,
        x_key,
        group_values,
        xlabel,
        filename,
        legend_type,
        legend_loc,
    ):

        fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=300)
        fig.subplots_adjust(left=0.19, right=0.94, bottom=0.16, top=0.92)

        for i, group_value in enumerate(group_values):

            sub_records = sorted(
                [
                    r for r in records
                    if float(r[group_key]) == float(group_value)
                ],
                key=lambda r: float(r[x_key])
            )

            if not sub_records:
                continue

            x = [float(r[x_key]) for r in sub_records]
            y = [float(r["rfm_aep"]) for r in sub_records]

            if legend_type == "alpha":
                label = fr"$\alpha={fmt_num(float(group_value))}$"
            else:
                label = fr"$\epsilon={fmt_num(float(group_value))}$"

            ax.plot(
                x, y,
                linestyle="-",
                marker=markers[i % len(markers)],
                color=colors[i % len(colors)],
                linewidth=2.2,
                markersize=7.5,
                label=label,
            )

        # Adaptive x-axis limits.
        x_values = sorted({
            float(r[x_key]) for r in records
        })

        x_min = min(x_values)
        x_max = max(x_values)
        x_span = x_max - x_min

        x_pad = 0.06 * x_span if x_span > 0 else 0.1

        ax.set_xlim(x_min - x_pad, x_max + x_pad)
        ax.set_xticks(x_values)

        if x_key == "epsilon":
            ax.xaxis.set_major_formatter(
                FormatStrFormatter("%.2f")
            )
        else:
            ax.xaxis.set_major_formatter(
                FormatStrFormatter("%.1f")
            )

        # Adaptive y-axis limits.
        ax.set_ylim(0.0, y_top)
        ax.yaxis.set_major_locator(
            MaxNLocator(nbins=6)
        )

        # Labels.
        ax.set_xlabel(
            xlabel,
            fontsize=22,
            labelpad=8,
        )

        ax.set_ylabel(
            "AEP",
            fontsize=22,
            labelpad=10,
        )

        ax.yaxis.set_label_coords(-0.18, 0.5)

        # Coordinate-axis styling.
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.spines["left"].set_linewidth(spine_linewidth)
        ax.spines["bottom"].set_linewidth(spine_linewidth)

        ax.spines["left"].set_color(arrow_color)
        ax.spines["bottom"].set_color(arrow_color)

        ax.tick_params(
            axis="both",
            which="major",
            labelsize=18,
            width=spine_linewidth,
            length=5,
            colors=arrow_color,
        )

        ax.yaxis.get_offset_text().set_fontsize(15)

        # Keep x/y axis arrowheads.
        add_axis_arrows(ax)

        # Place the legend inside the panel.
        place_legend(fig, ax, dict(loc=legend_loc))


        # Export individual figures.
        png_path = os.path.join(
            output_dir, filename + ".png"
        )
        pdf_path = os.path.join(
            output_dir, filename + ".pdf"
        )

        with plt.rc_context({"savefig.bbox": None}):
            fig.savefig(png_path, dpi=300)
            fig.savefig(pdf_path)

        plt.close(fig)

        print(f"Saved: {png_path}, {pdf_path}")

    # Figure 1: AEP versus epsilon.
    draw_panel(
        group_key="alpha",
        x_key="epsilon",
        group_values=alphas,
        xlabel=r"$\epsilon$",
        filename="AEP_vs_epsilon",
        legend_type="alpha",
        legend_loc="upper right",
    )

    # Figure 2: AEP versus alpha.
    draw_panel(
        group_key="epsilon",
        x_key="alpha",
        group_values=epsilons,
        xlabel=r"$\alpha$",
        filename="AEP_vs_alpha",
        legend_type="epsilon",
        legend_loc="upper right",
    )
def main():
    set_seed(RANDOM_SEED)
    ensure_dir(OUTPUT_DIR)
    
    alphas = [1.0,1.2, 1.5]
    epsilons = [0.25, 0.5, 0.75, 1.0] 

    print("=" * 72)
    print("2D hybrid fractional-order equation MFET automated batch test started")
    print("=" * 72)
    aep_records = []
    heatmap_records = []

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

            print(f"\n>>>>>>>> Start computing group: alpha={ALPHA}, epsilon={epsilon} <<<<<<<<")
            
            result = solve_rfm(
                alpha=ALPHA, epsilon=epsilon,
                num_collocation=N_int, num_boundary=N_boundary  
            )

            ev = result["eval"]
            heatmap_records.append({
                "alpha": ALPHA,
                "epsilon": epsilon,
                "x": ev["x"].copy(),
                "y": ev["y"].copy(),
                "u_pred": ev["u_pred"].copy(),
                "mask": ev["mask"].copy(),
                "relative_error_field": (
                    ev["abs_error"].copy()
                    / (
                        np.mean(ev["u_mc_ref"])
                        * (domain[1] - domain[0])
                        * (domain[3] - domain[2])
                        + 1e-12
                    )
                ),
            })
            aep_records.append({
                'alpha': ALPHA, 'epsilon': epsilon, 'rfm_aep': ev["u_mean"]
            })
            
           
       

            
            print("\n" + "=" * 72)
            print(f"Group [alpha={ALPHA}, epsilon={epsilon}] computed")
            print(f"RFM time = {result['rfm_time']:.4f} s")
            print(f"MC reference time = {ev['mc_time']:.4f} s")
            print("-" * 72)
            
            print(f"Relative L2 error = {ev['relative_l2_error']:.6e} ({ev['relative_l2_error'] * 100:.2f}%)")
            
            print("-" * 72)
            print(f"RFM u_min = {ev['u_min']:.6e}")
            print(f"RFM u_max = {ev['u_max']:.6e}")
            print(f"RFM u_mean = {ev['u_mean']:.6e}")
            
            print("-" * 72)
            print(f"MC ref min = {ev['mc_min']:.6e}")
            print(f"MC ref max = {ev['mc_max']:.6e}")
            print(f"MC ref mean= {ev['mc_mean']:.6e}")
            print("=" * 72)

            
            del result, ev
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            gc.collect()
    plot_parameter_heatmaps(
        heatmap_records, alphas, epsilons, OUTPUT_DIR,
        quantity_label="EP",
        field_key="u_pred",
        figure_title="MC-fRFM EP",
        filename="EP_parameter_heatmap",
    )
    plot_parameter_heatmaps(
        heatmap_records, alphas, epsilons, OUTPUT_DIR,
        quantity_label="Relative error",
        field_key="relative_error_field",
        figure_title="EP relative error",
        filename="EP_relative_error_heatmap",
    )
    plot_aep_sensitivity(aep_records, alphas, epsilons, OUTPUT_DIR)



if __name__ == "__main__":
    main()