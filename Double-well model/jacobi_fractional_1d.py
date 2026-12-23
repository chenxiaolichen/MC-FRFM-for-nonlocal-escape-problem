"""Deterministic, zero-extended 1D Riesz fractional Laplacian on (-1,0).

The operator is applied DIRECTLY to the supplied random-feature evaluator.
No FDM grid or FDM matrix participates in this evaluation.

Near field: Gauss-Jacobi with weight (1+s)**(1-alpha) on [-1,1].
Remaining symmetric interior and asymmetric interior: logarithmic
change-of-variable with Gauss-Legendre nodes. Exterior zero extension:
exact analytic tails.  Supports 0 < alpha < 2.

This module may be shared by the EP and MFET scripts in the same directory.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.special import gamma, roots_jacobi, roots_legendre


def levy_constant_1d(alpha: float) -> float:
    return float(alpha * gamma((1 + alpha) / 2) /
                 (2 ** (1 - alpha) * np.sqrt(np.pi) * gamma(1 - alpha / 2)))


def _eval_features(model, positions, *, dtype, device, n_features=None):
    """Return (B, n_nodes, n_features) model features at real positions."""
    shape = positions.shape
    flat = positions.reshape(-1, 1)
    out = model.features(torch.as_tensor(flat, dtype=dtype, device=device)).cat(dim=1)
    if n_features is not None and out.shape[1] != n_features:
        raise ValueError('Inconsistent random-feature count')
    return out.reshape(shape[0], shape[1], -1)


@torch.no_grad()
def fractional_laplacian_features(
    model, x, alpha, *, r0=0.2, n_near=32, n_mid=24,
    n_far=48, batch_size=16, small_radius_floor=2e-4
):
    """Return (-Delta)**(alpha/2) of zero-extended model features.

    Parameters
    ----------
    x : torch.Tensor with shape (Q, 1), strictly inside (-1,0).
    model : pyrfm.RFMBase or another object with ``features(x).cat(dim=1)``.

    For each x, rho = min(r0, dist(x,boundary)/2).
    Decompose the radial integral into:
      [0,rho]     symmetric near field, Gauss-Jacobi;
      [rho,dmin]  symmetric interior, log-Gauss-Legendre;
      [dmin,dmax] one-sided interior, log-Gauss-Legendre;
      exterior    analytic zero-extension correction.

    The central second difference uses a *very small* radius floor only
    when r becomes too small for reliable floating-point subtraction.
    Check sensitivity to small_radius_floor when seeking ~1e-4 accuracy.
    """
    if not 0 < alpha < 2:
        raise ValueError('alpha must be in (0,2)')
    if r0 <= 0 or batch_size < 1:
        raise ValueError('r0 and batch_size must be positive')
    if min(n_near, n_mid, n_far) < 1:
        raise ValueError('quadrature orders must be positive')

    device, dtype = x.device, x.dtype
    xx = x.detach().cpu().numpy().reshape(-1)
    if not np.all((xx > -1.) & (xx < 0.)):
        raise ValueError('PDE collocation points must be strictly within (-1,0)')

    gj_z, gj_w = roots_jacobi(n_near, 0., 1. - alpha)
    t_near = (1. + gj_z) / 2.
    # t^(1-alpha) dt = 2^(alpha-2) * (1+z)^(1-alpha) dz
    near_w = torch.as_tensor(gj_w * 2.**(alpha - 2.), dtype=dtype, device=device)
    # Different Gauss-Legendre orders need their own nodes/weights.
    mid_z, mid_w_np = roots_legendre(n_mid)
    far_z, far_w_np = roots_legendre(n_far)
    mid_t = (mid_z + 1.) / 2.
    far_t = (far_z + 1.) / 2.
    mid_w = torch.as_tensor(mid_w_np / 2., dtype=dtype, device=device)
    far_w = torch.as_tensor(far_w_np / 2., dtype=dtype, device=device)

    rows = []
    ca = levy_constant_1d(alpha)
    for start in range(0, len(xx), batch_size):
        x_np = xx[start:start + batch_size]
        B = len(x_np)
        dl = 1. + x_np
        dr = -x_np
        dmin = np.minimum(dl, dr)
        dmax = np.maximum(dl, dr)
        rho = np.minimum(r0, dmin / 2.)
        if np.any(rho <= 0):
            raise ValueError('nonpositive near-field radius')
        x0 = torch.as_tensor(x_np.reshape(-1, 1), dtype=dtype, device=device)
        phi0 = model.features(x0).cat(dim=1)
        nf = phi0.shape[1]

        # Near: symmetric second difference divided by r**2.
        # Evaluate very tiny r at a stable neighboring radius. This is a
        # numerical stabilization of the smooth quotient, NOT a change to
        # the Gauss-Jacobi nodes/weights.
        r_actual = rho[:, None] * t_near[None, :]
        r_floor = np.minimum(small_radius_floor, rho / 8.)
        r_eval = np.maximum(r_actual, r_floor[:, None])
        pp = _eval_features(model, x_np[:, None] + r_eval, dtype=dtype,
                            device=device, n_features=nf)
        pm = _eval_features(model, x_np[:, None] - r_eval, dtype=dtype,
                            device=device, n_features=nf)
        rr = torch.as_tensor(r_eval, dtype=dtype, device=device)
        second_quotient = (2. * phi0[:, None, :] - pp - pm) / rr[:, :, None].square()
        near = (second_quotient * near_w[None, :, None]).sum(dim=1)
        near = near * torch.as_tensor(rho ** (2.-alpha), dtype=dtype,
                                      device=device)[:, None]

        # Symmetric interior shell: use log-radial Gauss-Legendre;
        # dr = r * d(log r), preventing poor resolution across scales.
        log_mid = np.log(dmin / rho)
        rmid = rho[:, None] * np.exp(log_mid[:, None] * mid_t[None, :])
        pp = _eval_features(model, x_np[:, None] + rmid, dtype=dtype,
                            device=device, n_features=nf)
        pm = _eval_features(model, x_np[:, None] - rmid, dtype=dtype,
                            device=device, n_features=nf)
        rmid_t = torch.as_tensor(rmid, dtype=dtype, device=device)
        mid_values = (2. * phi0[:, None, :] - pp - pm) / (rmid_t[:, :, None] ** alpha)
        mid = (mid_values * mid_w[None, :, None]).sum(dim=1)
        mid = mid * torch.as_tensor(log_mid, dtype=dtype, device=device)[:, None]

        # One-sided shell (only the side with the longer interior distance).
        # Far from x there is no singularity. The log map resolves the
        # short interval near a boundary without using an enormous GL order.
        log_far = np.log(dmax / dmin)
        rfar = dmin[:, None] * np.exp(log_far[:, None] * far_t[None, :])
        sign = np.where(dl >= dr, -1., 1.)[:, None]
        pf = _eval_features(model, x_np[:, None] + sign * rfar,
                            dtype=dtype, device=device, n_features=nf)
        rfar_t = torch.as_tensor(rfar, dtype=dtype, device=device)
        far_values = (phi0[:, None, :] - pf) / (rfar_t[:, :, None] ** alpha)
        far = (far_values * far_w[None, :, None]).sum(dim=1)
        far = far * torch.as_tensor(log_far, dtype=dtype, device=device)[:, None]

        ext = phi0 * torch.as_tensor(
            (dl**(-alpha) + dr**(-alpha)) / alpha,
            dtype=dtype, device=device)[:, None]
        rows.append(ca * (near + mid + far + ext))

    return torch.cat(rows, dim=0)


def ep_fdm_dense_reference(alpha, eps, J, drift_func):
    """Same discrete EP FDM system as the supplied LIL implementation,
    but with fast vectorized per-row dense assembly. Reference ONLY.

    Returns matrix, rhs, and the full coordinate grid. It has no role in
    RFM fractional-operator evaluation.
    """
    from scipy.special import zeta
    J = int(J)
    if J < 2:
        raise ValueError('J >= 2 required')
    h = 1. / (2 * J)
    xfull = np.linspace(-1., 0., 2 * J + 1)
    x = xfull[1:-1]
    n = x.size
    ca = levy_constant_1d(alpha)
    nu = eps * ca * (-zeta(alpha - 1.) * h ** (2.-alpha))
    A = np.empty((n, n), dtype=np.float64)
    idx = np.arange(n)
    coeff = eps * ca
    for i in range(n):
        distance = h * np.abs(idx - i).astype(np.float64)
        distance[i] = np.inf
        weights = h / distance ** (1. + alpha)
        if i + 1 < n:
            weights[-1] *= 0.5
        if i - 1 >= 0:
            weights[0] *= 0.5
        A[i, :] = coeff * weights
        A[i, i] = -coeff * weights.sum()

    b = np.asarray(drift_func(x), dtype=np.float64)
    for i in range(1, n - 1):
        A[i, i-1] += nu / h**2 - b[i] / (2.*h)
        A[i, i]   += -2.*nu / h**2
        A[i, i+1] += nu / h**2 + b[i] / (2.*h)
    # Preserve the original one-sided first-derivative treatment.
    A[0, 0]  += -2.*nu / h**2 - 3.*b[0] / (2.*h)
    A[0, 1]  += nu / h**2 + 4.*b[0] / (2.*h)
    A[0, 2]  += nu / h**2 - b[0] / (2.*h)
    A[-1, -1] += -2.*nu / h**2 + 3.*b[-1] / (2.*h)
    A[-1, -2] += nu / h**2 - 4.*b[-1] / (2.*h)
    A[-1, -3] += nu / h**2 + b[-1] / (2.*h)
    ext = (np.power(1.+x, -alpha) + np.power(-x, -alpha)) / alpha
    A[idx, idx] -= coeff * ext
    rhs = -eps * ca / (alpha * np.power(-x, alpha))
    return A, rhs, xfull
