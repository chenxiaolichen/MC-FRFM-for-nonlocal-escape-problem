# NOTE: MC-fRFM is the manuscript-wide framework name. In this one-dimensional
# specialization, the fractional Laplacian uses deterministic Gauss-Jacobi/Legendre
# quadrature (NOT Monte Carlo quadrature). The optional MFET trajectory MC
# below is an independent reference, enabled by default; disable with --no-mc.

import sys, os
sys.path.append(os.path.abspath(os.path.join(__file__, "..", "..")))
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import time, itertools
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.sparse import spdiags
from scipy.sparse.linalg import spsolve
from scipy.linalg import solve as dense_solve
from scipy.interpolate import interp1d
from scipy.special import gamma, zeta

sys.path.append(os.path.abspath(os.path.join(__file__, "..", "..")))
import pyrfm
from jacobi_fractional_1d import fractional_laplacian_features


SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_default_device(device); torch.set_default_dtype(torch.float64)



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
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "axes.labelsize": 12, "axes.titlesize": 14,
    "figure.dpi": 150, "savefig.dpi": 300,
    "axes.grid": False, "grid.linestyle": ":", "grid.alpha": 0.3,
})

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "mfet_1d_levy_figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)


EPS = 1e-8
def compute_rel_l2_error(u_approx, u_ref):
    diff_norm = np.linalg.norm(u_approx - u_ref, ord=2)
    ref_norm = np.linalg.norm(u_ref, ord=2) + EPS
    return diff_norm / ref_norm

def compute_rel_linf_error(u_approx, u_ref):
    diff_max = np.max(np.abs(u_approx - u_ref))
    ref_max = np.max(np.abs(u_ref)) + EPS
    return diff_max / ref_max


def get_operator_constant(alpha):
    C = alpha * gamma((1+alpha)/2) / (2**(1-alpha) * np.sqrt(np.pi) * gamma(1-alpha/2))
    return C / alpha


def drift(x):
    return x - x**3


def gao_fdm_matrix_1d(alpha, eps, J=2000, drift_func=None):
    """Gao-style punched-hole trapezoidal + zeta-corrected FDM on (-1, 0).

    Both MFET and the *interior zero-extended remainder* of EP use this
    identical operator.  EP's right-exterior data enter its RHS separately.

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


def build_combined_fdm_operator(alpha, eps, J=2000):
    """Backward-compatible MFET wrapper around the unified Gao-style FDM."""
    return gao_fdm_matrix_1d(alpha, eps, J, drift)


def solve_rfm_hybrid(eps, alpha, J=2000, n_hidden=50, M=1600,
                     Q_collocation=1600, r0=0.2, quad_near=32,
                     quad_mid=24, quad_far=48, quad_batch=16):
    """Deterministic GJ/GL fractional-operator RFM, with full wall timing.

    The independent, unified Gao-style FDM reference is
    computed separately after the RFM timer has stopped.
    """
    timing_rfm = {}
    timing_fdm = {}
    rfm_start = _tic()

    t0 = _tic()
    domain = pyrfm.Line1D(-1, 0)
    n_sub = max(1, M // n_hidden)
    model = pyrfm.RFMBase(1, n_hidden, domain, n_sub, pou=pyrfm.PsiB)
    timing_rfm['rfm_build'] = _toc(t0)

    t0 = _tic()
    # PDE collocation must be strictly INSIDE D; endpoints are used only
    # by the separate Dirichlet boundary block.
    x_in_np = np.linspace(-1., 0., Q_collocation + 2)[1:-1]
    x_in = torch.tensor(x_in_np.reshape(-1, 1), dtype=torch.float64)
    x_bd = np.array([-1., 0.])
    x_on = torch.tensor(x_bd.reshape(-1, 1), dtype=torch.float64)
    timing_rfm['collocation_points'] = _toc(t0)

    t0 = _tic()
    frac_basis = fractional_laplacian_features(
        model, x_in, alpha, r0=r0, n_near=quad_near,
        n_mid=quad_mid, n_far=quad_far, batch_size=quad_batch,
    )
    A_frac_pde = -eps * frac_basis
    timing_rfm['fractional_quadrature'] = _toc(t0)

    t0 = _tic()
    coeff_conv = x_in[:, 0] - x_in[:, 0] ** 3
    A_conv = model.features_derivative(x_in, axis=0).cat(dim=1)
    A_int_pde = coeff_conv.unsqueeze(1) * A_conv
    timing_rfm['int_operator'] = _toc(t0)

    t0 = _tic()
    A_pde = A_int_pde + A_frac_pde
    A_on = model.features(x_on).cat(dim=1)
    f_in = -torch.ones(Q_collocation, 1, dtype=torch.float64)
    f_on = torch.zeros(2, 1, dtype=torch.float64)
    A_full = pyrfm.concat_blocks([[A_pde], [A_on]])
    f_full = pyrfm.concat_blocks([[f_in], [f_on]])
    timing_rfm['system_assembly'] = _toc(t0)

    t0 = _tic()
    try:
        W = torch.linalg.lstsq(A_full.cpu(), f_full.cpu(), driver='gelsd')[0].to(device)
    except Exception:
        W = torch.linalg.lstsq(A_full.cpu(), f_full.cpu(), driver='gels')[0].to(device)
    model.W = W
    timing_rfm['solve'] = _toc(t0)

    t0 = _tic()
    x_grid = np.linspace(-1., 0., 2 * J + 1)[1:-1]
    x_test = torch.tensor(x_grid.reshape(-1, 1), dtype=torch.float64)
    u_rfm = model(x_test).detach().cpu().numpy().flatten()
    timing_rfm['predict'] = _toc(t0)
    rfm_total_time = _toc(rfm_start)

    # The FDM reference is NOT part of RFM timing and never enters its operator.
    t0 = _tic()
    A_full_fdm, x_grid_ref, _ = build_combined_fdm_operator(alpha, eps, J)
    timing_fdm['fdm_assembly'] = _toc(t0)
    t_solve = _tic()
    if not np.allclose(x_grid_ref, x_grid, atol=1e-12, rtol=0):
        raise RuntimeError('MFET reference grid differs from RFM test grid')
    u_fdm = dense_solve(A_full_fdm, -np.ones(len(x_grid)),
                        assume_a="gen", check_finite=False)
    timing_fdm['fdm_solve_only'] = _toc(t_solve)
    timing_fdm['fdm_solve'] = _toc(t0)  # old key retained: reference TOTAL
    fdm_total_time = timing_fdm['fdm_solve']

    print("\nTiming breakdown (seconds):")
    for label, seconds in timing_rfm.items():
        print(f"  {label:23s}: {seconds:.4f}")
    print(f"  {'RFM/Gauss full total':23s}: {rfm_total_time:.4f}")
    print(f"  {'FDM reference assembly':23s}: {timing_fdm['fdm_assembly']:.4f} (excluded)")
    print(f"  {'FDM reference solve':23s}: {timing_fdm['fdm_solve_only']:.4f} (excluded)")
    print(f"  {'FDM reference total':23s}: {fdm_total_time:.4f} (excluded)")

    rel_l2 = compute_rel_l2_error(u_rfm, u_fdm)
    rel_linf = compute_rel_linf_error(u_rfm, u_fdm)
    return {
        'eps': eps, 'alpha': alpha,
        'x': x_grid, 'u_rfm': u_rfm, 'u_fdm': u_fdm,
        'rel_l2': rel_l2, 'rel_linf': rel_linf,
        'timing_rfm': timing_rfm, 'timing_fdm': timing_fdm,
        'rfm_total_time': rfm_total_time, 'fdm_total_time': fdm_total_time,
        'method': 'RFM-Gauss-Jacobi/Legendre (not MC)',
    }


@torch.no_grad()
def _symmetric_alpha_stable_cms(alpha, shape, *, mc_device, generator):
    """S(alpha, beta=0, scale=1) via Chambers--Mallows--Stuck, on CPU/GPU.

    For alpha != 1, beta=0:
      sin(alpha*U) / cos(U)**(1/alpha)
      * (cos((1-alpha)*U) / W)**((1-alpha)/alpha).
    Here U~Uniform(-pi/2,pi/2), W~Exp(1). At alpha=1, X=tan(U).
    This symmetric parameterization has characteristic function exp(-|t|**alpha),
    the same as scipy.stats.levy_stable(alpha, beta=0, scale=1).
    """
    U = (torch.rand(shape, dtype=torch.float64, device=mc_device,
                    generator=generator).clamp_(min=1e-15, max=1.0 - 1e-15) - 0.5) * np.pi
    if abs(alpha - 1.0) < 1e-12:
        return torch.tan(U)
    W = -torch.log(torch.rand(shape, dtype=torch.float64, device=mc_device,
                              generator=generator).clamp_min_(1e-15))
    return (torch.sin(alpha * U) / torch.cos(U).pow(1.0 / alpha) *
            (torch.cos((1.0 - alpha) * U) / W).pow((1.0 - alpha) / alpha))


@torch.no_grad()
def monte_carlo_mean_exit_time_batch(eps, alpha, x0_list, n_paths=100000,
                                     dt=5e-4, max_time=50.0,
                                     mc_device='auto', batch_size=8192,
                                     step_chunk=64, seed=SEED):
    """Batched MFET trajectory MC; GPU when available, CPU fallback.

    Euler scheme: X(t+dt) = X(t) + (X-X**3)*dt + (eps*dt)**(1/alpha) * Z_alpha.
    Exit from (-1,0) is detected at step endpoints, and remaining survival
    times are right-censored at max_time (reported estimate of E[min(tau,T)]).

    Common Lévy increments are reused ACROSS starting points at a given path
    and step, just as in the previous implementation. Steps/paths are streamed
    in chunks: no 4 GB (n_paths x n_steps) random array is allocated.
    """
    alpha, eps, dt, max_time = map(float, (alpha, eps, dt, max_time))
    n_paths, batch_size, step_chunk = int(n_paths), int(batch_size), int(step_chunk)
    x0 = np.asarray(x0_list, dtype=np.float64).reshape(-1)
    if not 0.0 < alpha < 2.0 or eps <= 0 or dt <= 0 or max_time <= 0:
        raise ValueError('Require 0<alpha<2 and eps, dt, max_time > 0')
    if n_paths < 1 or batch_size < 1 or step_chunk < 1:
        raise ValueError('n_paths, batch_size and step_chunk must be positive')
    if not np.all((x0 > -1.0) & (x0 < 0.0)):
        raise ValueError('All MC initial points must be strictly in (-1, 0)')
    if mc_device == 'auto':
        mc_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if mc_device not in ('cpu', 'cuda'):
        raise ValueError('mc_device must be auto, cpu, or cuda')
    if mc_device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('MC GPU requested but CUDA is not available; use --mc-device cpu')
    mc_device = torch.device(mc_device)
    gen = torch.Generator(device=mc_device)
    gen.manual_seed(int(seed))
    if mc_device.type == 'cuda':
        torch.cuda.synchronize(mc_device)
    start = time.perf_counter()
    max_steps = int(np.ceil(max_time / dt))
    noise_scale = (eps * dt) ** (1.0 / alpha)
    sum_exit_times = torch.zeros(x0.size, dtype=torch.float64, device=mc_device)
    x0_t = torch.as_tensor(x0, dtype=torch.float64, device=mc_device)
    print(f'  Trajectory MC: device={mc_device.type}, paths/initial={n_paths}, '
          f'batch={batch_size}, step_chunk={step_chunk}, dt={dt:g}, max_time={max_time:g}')

    for first in range(0, n_paths, batch_size):
        width = min(batch_size, n_paths - first)
        X = x0_t[:, None].expand(-1, width).clone()
        active = torch.ones_like(X, dtype=torch.bool)
        exit_time = torch.full_like(X, max_time)
        # Generate increment chunks instead of storing all steps.
        for step_start in range(0, max_steps, step_chunk):
            if not bool(active.any()):
                break
            count = min(step_chunk, max_steps - step_start)
            dL = _symmetric_alpha_stable_cms(
                alpha, (count, width), mc_device=mc_device, generator=gen)
            dL.mul_(noise_scale)
            for k in range(count):
                step = step_start + k
                # Exited paths are kept at 0 (safe from cubic overflow).
                candidate = X + dt * (X - X.pow(3)) + dL[k].unsqueeze(0)
                newly_exited = active & ((candidate <= -1.0) | (candidate >= 0.0))
                exit_time = torch.where(newly_exited,
                                        min((step + 1) * dt, max_time), exit_time)
                active = active & ~newly_exited
                X = torch.where(active, candidate, torch.zeros_like(X))
        sum_exit_times += exit_time.sum(dim=1)

    mean_exit = (sum_exit_times / n_paths).cpu().numpy()
    if mc_device.type == 'cuda':
        torch.cuda.synchronize(mc_device)
    elapsed = time.perf_counter() - start
    return mean_exit, elapsed


def plot_varying_results(results, mc_results, fixed_params, vary_param, vary_values, show_lables=True):
    plt.rcParams['axes.labelsize'] = 15
    plt.rcParams['axes.titlesize'] = 17
    plt.rcParams['xtick.labelsize'] = 15
    plt.rcParams['ytick.labelsize'] = 15
    # fig, ax1 = plt.subplots(figsize=(10, 6))
    fig, ax1 = plt.subplots(figsize=(4.5, 3.5))
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(vary_values)))

   
    param_latex_map = {
        'alpha': r'\alpha',
        'eps': r'\epsilon',      
        'epsilon': r'\epsilon'
    }
    
   
    vary_symbol = param_latex_map.get(vary_param, vary_param)


    

    for i, val in enumerate(vary_values):
        res = results[val]
        color = colors[i]
        
        
        label = rf"${vary_symbol}={val}$"

        ax1.plot(res['x'], res['u_rfm'], color=color, linestyle='-', linewidth=1.5, alpha=0.7, zorder=2, label=f'MC-fRFM {label}')
        ax1.plot(res['x'], res['u_fdm'], color=color, linestyle='--', linewidth=2.5, alpha=0.9, zorder=5, label=f'FDM {label}')

        if val in mc_results:
            mc = mc_results[val]
            ax1.scatter(mc['x'], mc['u'], color=color, marker='s', s=40,
                        edgecolors='black', linewidth=0.5, zorder=4,
                        label=f'MC_{mc.get("n_paths", 50000)} {label}')

    fixed_str = "_".join([f"{k}{v}" for k, v in fixed_params.items()])
    

    title_items = []
    for k, v in fixed_params.items():
        symbol = param_latex_map.get(k, k)
        title_items.append(rf"${symbol}={v}$")
    ax1.set_title(", ".join(title_items), fontweight='bold')

    ax1.set_xlabel('x')
    ax1.set_ylabel('u(x)')
    ax1.set_ylim(bottom=0.0)
    if show_lables:

        ax1.legend(loc='best', ncol=2, fontsize=10, handlelength=2.0, handletextpad=0.6,
                columnspacing=1.2, labelspacing=0.35, borderaxespad=0.5, framealpha=0.95)
    
    ax1.set_xlim(-1.1, 0.1)
    ax1.set_xticks([-1.0, -0.75, -0.5, -0.25, 0.0])

    plt.tight_layout()

    fname = os.path.join(OUTPUT_DIR, f"vary_{vary_param}_fixed_{fixed_str}.pdf")
    plt.savefig(fname)
    plt.savefig(fname.replace('.pdf', '.png'))
    print(f"\nFigure saved: {fname}")
    plt.close()


def plot_three_alpha_figure(all_results, alphas, epsilons):
    """Three alpha panels; ONE shared legend BELOW all panels.

    Legend columns correspond to epsilon, and rows correspond to:
        MC-fRFM (solid), FDM (dashed), trajectory MC (square markers).
    With 4 epsilons and trajectory MC enabled this makes a 3x4 legend,
    in the same layout as the user's original two-row RFM/FDM legend.
    """
    from matplotlib.lines import Line2D

    if len(alphas) != 3:
        raise ValueError('The requested 1x3 figure needs exactly three alpha values')

    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(epsilons)))
    has_trajectories = any(bool(all_results[a][1]) for a in alphas)
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0), sharex=True)

    for ax, alpha in zip(axes, alphas):
        data, mc_data = all_results[alpha]
        for color, eps in zip(colors, epsilons):
            result = data[eps]
            ax.plot(result['x'], result['u_rfm'], '-', lw=1.85,
                    color=color, alpha=0.85)
            ax.plot(result['x'], result['u_fdm'], '--', lw=2.05,
                    color=color, alpha=0.95)
            if eps in mc_data:
                mc = mc_data[eps]
                ax.scatter(mc['x'], mc['u'], color=color, marker='s', s=19,
                           edgecolor='black', linewidth=0.35, zorder=4)
        ax.set_title(r'$\alpha={}$'.format(alpha), fontsize=19, pad=9)
        ax.set_xlabel(r'$x$', fontsize=17)
        ax.set_xlim(-1.1, 0.1)
        ax.set_xticks([-1.0, -0.75, -0.5, -0.25, 0.0])
        ax.set_ylim(bottom=0.0)
        ax.tick_params(labelsize=15)
    axes[0].set_ylabel(r'$u(x)$', fontsize=17)

    # Matplotlib fills legend entries down each column.  Therefore append
    # (RFM, FDM, MC) for each epsilon, yielding three *horizontal* rows:
    #   row 1: MC-fRFM eps=0.25, 0.5, 0.75, 1.0
    #   row 2: FDM     eps=0.25, 0.5, 0.75, 1.0
    #   row 3: MC_N    eps=0.25, 0.5, 0.75, 1.0
    mc_counts = {mc.get('n_paths', 50000)
                 for a in alphas for mc in all_results[a][1].values()}
    mc_name = (rf'MC$_{{{next(iter(mc_counts))}}}$'
               if len(mc_counts) == 1 else 'Trajectory MC')
    handles, labels = [], []
    for color, eps in zip(colors, epsilons):
        eps_label = rf'$\varepsilon={eps}$'
        handles.extend([
            Line2D([0], [0], color=color, lw=2.0, linestyle='-'),
            Line2D([0], [0], color=color, lw=2.0, linestyle='--'),
        ])
        labels.extend([f'MC-fRFM {eps_label}', f'FDM {eps_label}'])
        if has_trajectories:
            handles.append(Line2D([0], [0], color=color, marker='s',
                                  linestyle='None', markersize=6,
                                  markeredgecolor='black', markeredgewidth=0.35))
            labels.append(f'{mc_name} {eps_label}')

    # Reserve a real bottom margin so the legend cannot overlap plots
    # or be clipped when saved as PNG/PDF.
    fig.subplots_adjust(left=0.055, right=0.985, top=0.91,
                        bottom=0.29 if has_trajectories else 0.25,
                        wspace=0.26)
    legend = fig.legend(
        handles, labels,
        loc='lower center', bbox_to_anchor=(0.5, 0.010),
        ncol=len(epsilons), frameon=False,
        fontsize=13.5, columnspacing=1.8, labelspacing=0.70,
        handlelength=3.1, handletextpad=0.70,
        borderaxespad=0.0,
    )

    base = os.path.join(OUTPUT_DIR, 'gauss_rfm_MFET_three_alpha_1x3')
    fig.savefig(base + '.png', dpi=300, bbox_inches='tight', pad_inches=0.08)
    fig.savefig(base + '.pdf', bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)
    print('Combined 1x3 figure saved:', base + '.png/.pdf')


def run_varying_parameter(fixed_params, vary_param, vary_values,
                          J=2000, n_hidden=50, M=1600, Q=1600,
                          run_mc=False, mc_n_paths=100000, mc_x_pts=None, show_lables=True,
                          r0=0.2, quad_near=32, quad_mid=24,
                          quad_far=48, quad_batch=16, save_individual=False,
                          mc_device='auto', mc_batch=8192, mc_step_chunk=64,
                          mc_dt=5e-4, mc_max_time=50.0, mc_seed=SEED):
    results = {}
    mc_results = {}
    base_params = fixed_params.copy()

    print(f"\n{'='*60}\nFixed: {fixed_params}, Varying: {vary_param} ∈ {vary_values}\n{'='*60}")
    for val in vary_values:
        params = base_params.copy()
        params[vary_param] = val
        print(f"\n--- {params} ---")
        res = solve_rfm_hybrid(params['eps'], params['alpha'],
                               J=J, n_hidden=n_hidden, M=M, Q_collocation=Q,
                                r0=r0, quad_near=quad_near, quad_mid=quad_mid,
                                quad_far=quad_far, quad_batch=quad_batch)
        results[val] = res
        print(f"  Rel L2 = {res['rel_l2']:.4e}, Rel L∞ = {res['rel_linf']:.4e}, RFM time = {res['rfm_total_time']:.2f}s")

    if run_mc:
        if mc_x_pts is None:
            mc_x_pts = np.linspace(-0.999999999999, -0.0000000001,41) 
        for val in vary_values:
            params = base_params.copy()
            params[vary_param] = val
            print(f"\n[MC] {params}")
            u_mc, t_mc = monte_carlo_mean_exit_time_batch(
                params['eps'], params['alpha'], mc_x_pts, n_paths=mc_n_paths,
                dt=mc_dt, max_time=mc_max_time, mc_device=mc_device,
                batch_size=mc_batch, step_chunk=mc_step_chunk, seed=mc_seed)
            # Calculate reference errors NOW, before the summary table. Previously
            # this happened inside plot_varying_results(), which is skipped in
            # normal 1x3 mode, leading to KeyError: 'rel_l2' and no final image.
            ref = results[val]
            fdm_interp = interp1d(ref['x'], ref['u_fdm'],
                                  kind='cubic', fill_value='extrapolate')
            u_fdm_mc = fdm_interp(mc_x_pts)
            mc_results[val] = {
                'x': np.asarray(mc_x_pts), 'u': u_mc, 'time': t_mc,
                'n_paths': mc_n_paths,
                'rel_l2': compute_rel_l2_error(u_mc, u_fdm_mc),
                'rel_linf': compute_rel_linf_error(u_mc, u_fdm_mc),
            }

    if save_individual:
        plot_varying_results(results, mc_results, fixed_params, vary_param,
                             vary_values, show_lables=show_lables)

    fixed_str = "_".join([f"{k}{v}" for k,v in fixed_params.items()])
    print(f"\n{'='*100}")
    print(f"SUMMARY TABLE (Fixed: {fixed_str})")
    print(f"{'='*100}")

    print(f"{'Eps':<8} {'Method':<15} {'Time (s)':<12} {'Rel L2 Error':<15} {'Rel L∞ Error':<15}")
    print(f"{'-'*100}")
    for val in vary_values:
        res = results[val]

        print(f"{val:<8} {'FDM':<15} {res['timing_fdm']['fdm_solve']:<12.4f} {'Reference':<15} {'Reference':<15}")
        
        
        print(f"{'':8} {'RFM':<15} {res['rfm_total_time']:<12.4f} {res['rel_l2']:<15.6e} {res['rel_linf']:<15.6e}")

        if val in mc_results:
            mc = mc_results[val]
            print(f"{'':8} {f'MC_{mc_n_paths}':<15} {mc['time']:<12.4f} {mc['rel_l2']:<15.6e} {mc['rel_linf']:<15.6e}")
        print(f"{'-'*100}")
    print(f"{'='*100}")

    return results, mc_results

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='MFET: 1D Gauss-Jacobi/Legendre RFM + unified Gao-style FDM + GPU trajectory MC')
    parser.add_argument('--alphas', nargs='+', type=float, default=[0.5, 1.0, 1.5])
    parser.add_argument('--epsilons', nargs='+', type=float, default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument('--J', type=int, default=4000, help='FDM reference resolution ONLY')
    parser.add_argument('--n-hidden', type=int, default=50)
    parser.add_argument('--M', type=int, default=800, help='approximate total RFM features (NOT quadrature points)')
    parser.add_argument('--Q', type=int, default=1600, help='interior uniform collocation point count')
    parser.add_argument('--r0', type=float, default=0.2)
    parser.add_argument('--near', type=int, default=32)
    parser.add_argument('--mid', type=int, default=24)
    parser.add_argument('--far', type=int, default=48)
    parser.add_argument('--batch', type=int, default=16)
    mc_switch = parser.add_mutually_exclusive_group()
    mc_switch.add_argument('--run-mc', dest='run_mc', action='store_true', default=True,
                           help='run trajectory MC (enabled by default in this version)')
    mc_switch.add_argument('--no-mc', dest='run_mc', action='store_false',
                           help='skip trajectory MC and its scatter points')
    parser.add_argument('--mc-paths', type=int, default=100000)
    parser.add_argument('--mc-device', choices=['auto', 'cuda', 'cpu'], default='auto',
                        help='trajectory MC only: prefer GPU when available')
    parser.add_argument('--mc-batch', type=int, default=8192,
                        help='number of trajectory paths per MC batch')
    parser.add_argument('--mc-step-chunk', type=int, default=64,
                        help='number of time steps per random-increment chunk')
    parser.add_argument('--mc-dt', type=float, default=5e-4)
    parser.add_argument('--mc-max-time', type=float, default=50.0)
    parser.add_argument('--mc-seed', type=int, default=SEED)
    parser.add_argument('--save-individual', action='store_true',
                        help='also preserve three original separate figures')
    args = parser.parse_args()
    all_results = {}
    for index, alpha in enumerate(args.alphas):
        all_results[alpha] = run_varying_parameter(
            fixed_params={'alpha': alpha}, vary_param='eps', vary_values=args.epsilons,
            J=args.J, n_hidden=args.n_hidden, M=args.M, Q=args.Q,
            r0=args.r0, quad_near=args.near, quad_mid=args.mid,
            quad_far=args.far, quad_batch=args.batch,
            run_mc=args.run_mc, mc_n_paths=args.mc_paths, show_lables=(index == 0),
            save_individual=args.save_individual,
            mc_device=args.mc_device, mc_batch=args.mc_batch,
            mc_step_chunk=args.mc_step_chunk, mc_dt=args.mc_dt,
            mc_max_time=args.mc_max_time, mc_seed=args.mc_seed,
        )
    if len(args.alphas) == 3:
        plot_three_alpha_figure(all_results, args.alphas, args.epsilons)
    else:
        print('1x3 plot requires three alphas; preserving a separate figure instead.')
        for a in args.alphas:
            plot_varying_results(*all_results[a], {'alpha': a}, 'eps', args.epsilons,
                                 show_lables=True)
