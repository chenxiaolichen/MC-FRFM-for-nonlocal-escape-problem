# NOTE: MC-fRFM is the manuscript-wide framework name. In this one-dimensional
# specialization, the fractional Laplacian uses deterministic Gauss-Jacobi/Legendre
# quadrature (NOT Monte Carlo quadrature). The optional MFET trajectory MC
# below is an independent reference and is enabled by --run-mc.
import sys
import os
import time
import numpy as np
import torch
import matplotlib.pyplot as plt

from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.linalg import solve as dense_solve
from scipy.interpolate import interp1d
from scipy.special import gamma, zeta
from jacobi_fractional_1d import fractional_laplacian_features

sys.path.append(os.path.abspath(os.path.join(__file__, "..", "..")))
import pyrfm

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(device)
torch.set_default_dtype(torch.float64)



def _synchronize_if_cuda():
    """Make wall-clock timings accurate for asynchronous GPU operations."""
    if device.type == "cuda":
        torch.cuda.synchronize(device=device)


def _tic():
    _synchronize_if_cuda()
    return time.perf_counter()


def _toc(t0):
    _synchronize_if_cuda()
    return time.perf_counter() - t0

plt.rcParams.update({
    "toolbar": "None",
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": False,
    "grid.linestyle": ":",
    "grid.alpha": 0.3,
})

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "ep_1d_levy_figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EPS_NUM = 1e-8


def rel_l2(u, v):
    return np.linalg.norm(u - v, 2)/(np.linalg.norm(v, 2) + EPS_NUM)

def rel_linf(u, v):
    return np.max(np.abs(u - v))/(np.max(np.abs(v)) + EPS_NUM)

def levy_constant(alpha):
    return gamma((1.0 + alpha)/2.0) * alpha / (
        2.0 ** (1.0 - alpha) * np.sqrt(np.pi) * gamma(1.0 - alpha/2.0)
    )

def drift(x):
    return x - x**3


class EscapeProbabilityProblem:
    def __init__(self, alpha, eps, drift_func=drift, domain=(-1.0, 0.0)): 
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.drift_func = drift_func
        self.a, self.b = domain

        if abs(self.a + 1.0) > 1e-14 or abs(self.b - 0.0) > 1e-14:
            raise ValueError("Domain must be (-1.0, 0.0).")
        if not (0.0 < self.alpha < 2.0):
            raise ValueError("alpha must be in (0,2).")

        self.Ca = levy_constant(self.alpha)

    def rhs_escape_to_right(self, x):
        x = np.asarray(x)
        return -self.eps * self.Ca / (self.alpha * np.maximum(-x, 1e-15) ** self.alpha)


def gao_fdm_matrix_1d(alpha, eps, J=2000, drift_func=None):
    """Gao-style punched-hole trapezoidal + zeta-corrected FDM on (-1, 0).

    Both MFET and the EP interior unknowns use this identical operator.
    EP's prescribed right-exterior value enters the RHS separately.

    x_i = -1 + i*h, i=1,...,2*J-1; h=1/(2*J).
    Physical integration endpoints are half-weighted; internal nodes are NOT.
    The zeta correction contains the FULL C_(1,alpha), not C_(1,alpha)/alpha.
    One-sided drift at the first/last interior row avoids differencing through
    potentially discontinuous Dirichlet exterior values (Gao et al., 2014).
    """
    if not 0.0 < alpha < 2.0:
        raise ValueError('alpha must be in (0,2)')
    if J < 2:
        raise ValueError('J must be >= 2')
    if drift_func is None:
        drift_func = drift
    n = 2 * int(J) - 1
    h = 1.0 / (2 * J)
    x = -1.0 + h * np.arange(1, n + 1, dtype=np.float64)
    Ca = alpha * gamma((1.0 + alpha) / 2.0) / (
        2.0 ** (1.0 - alpha) * np.sqrt(np.pi) * gamma(1.0 - alpha / 2.0)
    )
    # Off-diagonal jump weights, vectorized over the same physical grid.
    delta = np.abs(x[:, None] - x[None, :])
    np.fill_diagonal(delta, np.inf)
    A = eps * Ca * h * delta ** (-1.0 - alpha)
    # The trapezoidal integral endpoints (-1 and 0) have zero basis values.
    # Their half-weight terms therefore contribute to the *diagonal* only.
    dl, dr = x + 1.0, -x
    exterior = (dl ** (-alpha) + dr ** (-alpha)) / alpha
    endpoint_half = 0.5 * h * (dl ** (-1.0 - alpha) + dr ** (-1.0 - alpha))
    diag = np.arange(n)
    A[diag, diag] = -A.sum(axis=1) - eps * Ca * (exterior + endpoint_half)

    # Gao's C_h = -eps * Ca * zeta(alpha-1) * h**(2-alpha) when d=0.
    # The zero-exterior endpoint values do not appear in unknown columns.
    Ch_over_h2 = -eps * Ca * zeta(alpha - 1.0) * h ** (-alpha)
    A[diag, diag] -= 2.0 * Ch_over_h2
    A[diag[:-1], diag[1:]] += Ch_over_h2
    A[diag[1:], diag[:-1]] += Ch_over_h2

    b = np.asarray(drift_func(x), dtype=float)
    if b.shape != x.shape:
        raise ValueError('drift_func must return one value per grid point')
    # Central difference except the first and last interior PDE nodes.
    # Second-order one-sided drift is Gao's option for boundary discontinuity.
    if n > 2:
        mid = np.arange(1, n - 1)
        A[mid, mid - 1] -= b[mid] / (2 * h)
        A[mid, mid + 1] += b[mid] / (2 * h)
    A[0, 0] += -3 * b[0] / (2 * h)
    A[0, 1] += 4 * b[0] / (2 * h)
    A[0, 2] += -b[0] / (2 * h)
    A[-1, -1] += 3 * b[-1] / (2 * h)
    A[-1, -2] += -4 * b[-1] / (2 * h)
    A[-1, -3] += b[-1] / (2 * h)
    return A, x, np.array([-1.0, 0.0])


class EscapeProbabilityFDM:
    """Independent Gao-style FDM reference with EP right-exterior data."""
    def __init__(self, problem: EscapeProbabilityProblem, J=2000):
        self.prob = problem
        self.J = int(J)

    def build(self):
        A, x, _ = gao_fdm_matrix_1d(
            self.prob.alpha, self.prob.eps, self.J, self.prob.drift_func
        )
        # EP has known right-exterior value 1. Its exterior tail appears in
        # rhs_escape_to_right(). The half-weight right physical endpoint and
        # the endpoint in the zeta-corrected second difference are ALSO known
        # contributions (not extra unknown columns). Move them to the RHS.
        # This is distinct from imposing a boundary value on the unknown
        # zero-extended interior remainder in the RFM formulation.
        h = 1.0 / (2 * self.J)
        alpha = self.prob.alpha
        eps = self.prob.eps
        Ca = self.prob.Ca
        rhs = self.prob.rhs_escape_to_right(x).copy()
        rhs -= eps * Ca * (0.5 * h) * (-x) ** (-1.0 - alpha)
        Ch_over_h2 = -eps * Ca * zeta(alpha - 1.0) * h ** (-alpha)
        rhs[-1] -= Ch_over_h2
        return A, rhs, x


def solve_fdm_escape_probability(alpha, eps, J=2000):
    """Independent Gao-style punched-hole/zeta-corrected FDM reference.

    The dense matrix is not used in the RFM quadrature; it is reference only.
    """
    t0 = time.perf_counter()
    problem = EscapeProbabilityProblem(alpha=alpha, eps=eps)
    builder = EscapeProbabilityFDM(problem, J=J)
    A, rhs, x_inner = builder.build()
    x_plot = np.linspace(-1.0, 0.0, 2 * J + 1)
    fdm_assembly_time = time.perf_counter() - t0
    t_solve = time.perf_counter()
    u_inner = dense_solve(A, rhs, assume_a="gen", check_finite=False)
    fdm_solve_time = time.perf_counter() - t_solve
    fdm_time = time.perf_counter() - t0
    u_plot = np.concatenate(([0.], u_inner, [1.]))
    return {
        "A": A, "rhs": rhs, "x_inner": x_inner, "u_inner": u_inner,
        "x_plot": x_plot, "u_plot": u_plot, "problem": problem,
        "fdm_calc_time": fdm_time,
        "fdm_assembly_time": fdm_assembly_time, "fdm_solve_time": fdm_solve_time,
    }


def solve_rfm_escape_probability(alpha, eps, J=2000, n_hidden=50, M=800,
                                 Q_collocation=800, r0=0.2,
                                 quad_near=32, quad_mid=24, quad_far=48,
                                 quad_batch=16):
    """Random-feature collocation, deterministic Jacobi/Legendre operator.

    No FDM is used in assembling the RFM operator.  Only the independent
    FDM reference computed AFTER the RFM timing uses a discrete grid.
    """
    timing = {k: 0.0 for k in [
        "rfm_model_build", "collocation_points", "fractional_quadrature",
        "operator_application", "lstsq_solve", "prediction", "get_fdm_reference",
    ]}
    rfm_start = _tic()

    t0 = _tic()
    problem = EscapeProbabilityProblem(alpha=alpha, eps=eps)
    domain = pyrfm.Line1D(-1, 0)
    model = pyrfm.RFMBase(1, n_hidden, domain,
                          max(1, M // n_hidden), pou=pyrfm.PsiB)
    timing["rfm_model_build"] = _toc(t0)

    t0 = _tic()
    x_col_np = np.linspace(-1., 0., Q_collocation + 2)[1:-1]
    x_col = torch.tensor(x_col_np.reshape(-1, 1), dtype=torch.float64)
    timing["collocation_points"] = _toc(t0)

    t0 = _tic()
    frac_basis = fractional_laplacian_features(
        model, x_col, alpha, r0=r0, n_near=quad_near,
        n_mid=quad_mid, n_far=quad_far, batch_size=quad_batch,
    )
    A_frac_pde = -eps * frac_basis
    timing["fractional_quadrature"] = _toc(t0)

    t0 = _tic()
    A_conv_raw = model.features_derivative(x_col, axis=0).cat(dim=1)
    drift_t = torch.as_tensor(drift(x_col_np).reshape(-1, 1),
                              device=x_col.device, dtype=x_col.dtype)
    A_pde = A_frac_pde + drift_t * A_conv_raw
    rhs_col = torch.tensor(problem.rhs_escape_to_right(x_col_np).reshape(-1, 1),
                           dtype=torch.float64, device=x_col.device)
    x_bd = np.array([-1., 0.])
    x_bd_t = torch.tensor(x_bd.reshape(-1, 1), dtype=torch.float64)
    A_on = model.features(x_bd_t).cat(dim=1)
    f_on = torch.tensor([[0.], [1.]], dtype=torch.float64)
    A_full = pyrfm.concat_blocks([[A_pde], [A_on]])
    f_full = pyrfm.concat_blocks([[rhs_col], [f_on]])
    timing["operator_application"] = _toc(t0)

    t0 = _tic()
    try:
        W = torch.linalg.lstsq(A_full.cpu(), f_full.cpu(), driver="gelsd")[0].to(device)
    except Exception:
        W = torch.linalg.lstsq(A_full.cpu(), f_full.cpu(), driver="gels")[0].to(device)
    model.W = W
    timing["lstsq_solve"] = _toc(t0)

    t0 = _tic()
    x_plot = np.linspace(-1., 0., 2 * J + 1)
    x_plot_t = torch.tensor(x_plot.reshape(-1, 1), dtype=torch.float64)
    u_rfm_plot = model(x_plot_t).detach().cpu().numpy().flatten()
    boundary_raw = (float(u_rfm_plot[0]), float(u_rfm_plot[-1]))
    # Preserve the original plot-endpoint convention; store raw endpoints.
    u_rfm_plot[0], u_rfm_plot[-1] = 0., 1.
    timing["prediction"] = _toc(t0)
    rfm_total_time = _toc(rfm_start)

    t0 = _tic()
    fdm = solve_fdm_escape_probability(alpha, eps, J=J)
    timing["get_fdm_reference"] = _toc(t0)
    u_fdm_plot = fdm["u_plot"]  # already on the identical uniform x_plot

    print("\nTiming breakdown (seconds):")
    for step in ["rfm_model_build", "collocation_points", "fractional_quadrature",
                 "operator_application", "lstsq_solve", "prediction"]:
        print(f"  {step:22s}: {timing[step]:.4f}")
    print(f"  {'RFM/Gauss full total':22s}: {rfm_total_time:.4f}")
    print(f"  {'FDM reference assembly':22s}: {fdm['fdm_assembly_time']:.4f} (excluded)")
    print(f"  {'FDM reference solve':22s}: {fdm['fdm_solve_time']:.4f} (excluded)")
    print(f"  {'FDM reference total':22s}: {fdm['fdm_calc_time']:.4f} (excluded)")
    print(f"  {'Raw RFM endpoints':22s}: {boundary_raw}")

    return {
        "alpha": alpha, "eps": eps, "x_plot": x_plot,
        "u_rfm_plot": u_rfm_plot, "u_fdm_plot": u_fdm_plot,
        "rel_l2": rel_l2(u_rfm_plot, u_fdm_plot),
        "rel_linf": rel_linf(u_rfm_plot, u_fdm_plot),
        "rfm_total_time": rfm_total_time, "fdm_time": fdm["fdm_calc_time"],
        "timing": timing, "boundary_raw": boundary_raw,
        "method": "RFM-Gauss-Jacobi/Legendre (not MC)",
    }


def plot_single_result(res, save_name=None):
    # fig, ax1 = plt.subplots(figsize=(10, 6))
    fig, ax1 = plt.subplots(figsize=(4.5, 3.5))

    x = res["x_plot"]
    u_rfm = res["u_rfm_plot"]
    u_fdm = res["u_fdm_plot"]

    ax1.plot(x, u_rfm, '-', lw=1.8, color='tab:orange', label=f'MC-fRFM eps={res["eps"]}', alpha=0.8)
    ax1.plot(x, u_fdm, '--', lw=2.2, color='tab:blue', label=f'FDM eps={res["eps"]}', alpha=0.95)
    
    domain_str = "(-1, 0)" if x.max() <= 0.1 else "(-1, 1)"
    ax1.set_title(rf'alpha={res["alpha"]}', fontweight='bold')
    ax1.set_xlabel('x')
    ax1.set_ylabel('p(x)')
    ax1.legend(loc='best')
    
    if x.max() <= 0.1:
        ax1.set_xlim(-1.1, 0.1)
        ax1.set_xticks([-1.0, -0.75, -0.5, -0.25, 0.0])
    else:
        ax1.set_xlim(-1.25, 1.25)
        ax1.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])

    plt.tight_layout()

    if save_name is not None:
        pdf_path = os.path.join(OUTPUT_DIR, save_name + ".pdf")
        png_path = os.path.join(OUTPUT_DIR, save_name + ".png")
        plt.savefig(pdf_path)
        plt.savefig(png_path)
        print(f"Saved: {pdf_path}")
    plt.close()


def plot_parameter_sweep(results, fixed_params, vary_param, vary_values, show_labels=True):
    plt.rcParams['axes.labelsize'] = 15
    plt.rcParams['axes.titlesize'] = 17
    plt.rcParams['xtick.labelsize'] = 15
    plt.rcParams['ytick.labelsize'] = 15
    fig, ax1 = plt.subplots(figsize=(4.5, 3.5))

    
    param_latex_map = {
        'alpha': r'\alpha',
        'eps': r'\epsilon',
        'epsilon': r'\epsilon'
    }
    vary_symbol = param_latex_map.get(vary_param, vary_param)

    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(vary_values)))

    for i, val in enumerate(vary_values):
        res = results[val]
        color = colors[i]
        
        
        label = rf"${vary_symbol}={val}$"

        ax1.plot(
            res['x_plot'], res['u_rfm_plot'],
            color=color, linestyle='-', linewidth=1.8, alpha=0.8,
            label=f'MC-fRFM {label}'
        )
        ax1.plot(
            res['x_plot'], res['u_fdm_plot'],
            color=color, linestyle='--', linewidth=2.2, alpha=0.95,
            label=f'FDM {label}'
        )

    fixed_str = "_".join([f"{k}{v}" for k, v in fixed_params.items()])
    

   
    title_items = [rf"${param_latex_map.get(k, k)}={v}$" for k, v in fixed_params.items()]
    title_str = ", ".join(title_items) if title_items else rf"$\alpha={res.get('alpha', '')}$"
    ax1.set_title(title_str, fontweight='bold')

    ax1.set_xlabel('x')
    ax1.set_ylabel('p(x)')
    if show_labels:
        ax1.legend(loc='best')
    
    first_res = results[vary_values[0]]
    x_max = first_res['x_plot'].max()
    if x_max <= 0.1:
        ax1.set_xlim(-1.1, 0.1)
        ax1.set_xticks([-1.0, -0.75, -0.5, -0.25, 0.0])
    else:
        ax1.set_xlim(-1.25, 1.25)
        ax1.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])

    plt.tight_layout()
    fname = os.path.join(OUTPUT_DIR, f"gauss_rfm_vary_{vary_param}_fixed_{fixed_str}")
    plt.savefig(fname + ".pdf")
    plt.savefig(fname + ".png")
    print(f"Figure saved: {fname}.pdf/.png")
    plt.close()


def plot_three_alpha_figure(all_results, alphas, epsilons):
    """One wide 1x3 publication figure; ONLY one legend, beneath all panels."""
    from matplotlib.lines import Line2D
    count = len(alphas)
    if count != 3:
        raise ValueError('The requested 1x3 figure needs exactly three alpha values')
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(epsilons)))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.15), sharex=True)
    for ax, alpha in zip(axes, alphas):
        data = all_results[alpha]
        for color, eps in zip(colors, epsilons):
            item = data[eps]
            ax.plot(item['x_plot'], item['u_rfm_plot'], '-', lw=1.85,
                    color=color, alpha=0.85)
            ax.plot(item['x_plot'], item['u_fdm_plot'], '--', lw=2.05,
                    color=color, alpha=0.95)
        ax.set_title(r'$\alpha={}$'.format(alpha), fontsize=19, pad=9)
        ax.set_xlabel(r'$x$', fontsize=17)
        ax.set_xlim(-1.1, 0.1)
        ax.set_xticks([-1.0, -0.75, -0.5, -0.25, 0.0])
        ax.tick_params(labelsize=14)
    axes[0].set_ylabel(r'$p(x)$', fontsize=17)

    handles, labels = [], []
    for color, eps in zip(colors, epsilons):
        handles.extend([
            Line2D([0], [0], color=color, lw=2.0, linestyle='-'),
            Line2D([0], [0], color=color, lw=2.0, linestyle='--')
        ])
        labels.extend([
            rf'MC-fRFM $\varepsilon={eps}$', rf'FDM $\varepsilon={eps}$'
        ])
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.01),
               ncol=4, fontsize=13.5, frameon=False, columnspacing=1.35,
               handlelength=2.7, handletextpad=0.6)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.90,
                        bottom=0.31, wspace=0.27)
    base = os.path.join(OUTPUT_DIR, 'gauss_rfm_EP_three_alpha_1x3')
    fig.savefig(base + '.png', dpi=300)
    fig.savefig(base + '.pdf')
    plt.close(fig)
    print('Combined 1x3 figure saved:', base + '.png/.pdf')


def run_varying_parameter(fixed_params, vary_param, vary_values,
                          J=2000, n_hidden=50, M=800, Q=800, show_labels=True,
                          r0=0.2, quad_near=32, quad_mid=24,
                          quad_far=48, quad_batch=16, save_individual=False):
    results = {}

    print("\n" + "=" * 90)
    print(f"Deterministic GJ/GL-RFM | Fixed: {fixed_params}, Varying: {vary_param} in {vary_values}")
    print("=" * 90)

    for val in vary_values:
        params = dict(fixed_params)
        params[vary_param] = val

        print(f"\n--- Solving {params} ---")
        res = solve_rfm_escape_probability(
            alpha=params["alpha"],
            eps=params["eps"],
            J=J,
            n_hidden=n_hidden,
            M=M,
            Q_collocation=Q, r0=r0, quad_near=quad_near,
            quad_mid=quad_mid, quad_far=quad_far, quad_batch=quad_batch
        )
        results[val] = res

        print(
            f"  Rel L2 = {res['rel_l2']:.4e}, "
            f"Rel L∞ = {res['rel_linf']:.4e}, "
            f"RFM total time = {res['rfm_total_time']:.4f}s, "
            f"FDM time = {res['fdm_time']:.4f}s"
        )

    if save_individual:
        plot_parameter_sweep(results, fixed_params, vary_param, vary_values,
                             show_labels=show_labels)

    fixed_str = "_".join([f"{k}{v}" for k, v in fixed_params.items()])
    print("\n" + "=" * 130)
    print(f"SUMMARY TABLE | Fixed: {fixed_str}")
    print("=" * 130)
    print(f"{'Param':<12} {'RFM time(s)':<18} {'FDM time(s)':<18} {'Rel L2':<18} {'Rel L∞':<18}")
    print("-" * 130)
    for val in vary_values:
        res = results[val]
        print(f"{val:<12} {res['rfm_total_time']:<18.4f} {res['fdm_time']:<18.4f} {res['rel_l2']:<18.6e} {res['rel_linf']:<18.6e}")
    print("=" * 130)

    return results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='EP: 1D Gauss-Jacobi/Legendre RFM + independent dense FDM reference')
    parser.add_argument('--alphas', nargs='+', type=float, default=[0.5, 1.0, 1.5])
    parser.add_argument('--epsilons', nargs='+', type=float, default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument('--J', type=int, default=4000, help='FDM reference resolution ONLY')
    parser.add_argument('--n-hidden', type=int, default=50)
    parser.add_argument('--M', type=int, default=800, help='approximate total RFM features (NOT quadrature points)')
    parser.add_argument('--Q', type=int, default=1600, help='interior uniform collocation point count')
    parser.add_argument('--r0', type=float, default=0.2)
    parser.add_argument('--near', type=int, default=32, help='Gauss-Jacobi near-field order')
    parser.add_argument('--mid', type=int, default=24, help='Gauss-Legendre symmetric mid-shell order')
    parser.add_argument('--far', type=int, default=48, help='Gauss-Legendre asymmetric shell order')
    parser.add_argument('--batch', type=int, default=16, help='quadrature collocation batch size')
    parser.add_argument('--save-individual', action='store_true',
                        help='also preserve three original separate figures')
    args = parser.parse_args()
    all_results = {}
    for index, alpha in enumerate(args.alphas):
        all_results[alpha] = run_varying_parameter(
            fixed_params={'alpha': alpha}, vary_param='eps', vary_values=args.epsilons,
            J=args.J, n_hidden=args.n_hidden, M=args.M, Q=args.Q,
            r0=args.r0, quad_near=args.near, quad_mid=args.mid,
            quad_far=args.far, quad_batch=args.batch, show_labels=(index == 0),
            save_individual=args.save_individual,
        )
    if len(args.alphas) == 3:
        plot_three_alpha_figure(all_results, args.alphas, args.epsilons)
    else:
        print('1x3 plot requires three alphas; preserving a separate figure instead.')
        for a in args.alphas:
            plot_parameter_sweep(all_results[a], {'alpha': a}, 'eps', args.epsilons,
                                 show_labels=True)
