# -*- coding: utf-8 -*-
"""Unified MC-fRFM disk sensitivity driver (MFET and shared EP implementation).

Put all three new scripts beside the original RFM_FracLevy_mfet/ep.py solvers.
The old CSV directories are read only. New runs and summaries go to
 disk_<problem>_sensitivity_unified/. Run with --help for options.
EP plots use unclipped predictions, as in all six original drivers.
"""
from __future__ import annotations
import sys, os
sys.path.append(os.path.abspath(os.path.join(__file__, "..", "..")))
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import argparse
import csv
import gc
import importlib
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path
from statistics import mean, stdev

# -------------------- COMMON USER SETTINGS --------------------
ALPHAS = (0.5, 1.0, 1.5)
SEEDS = (2026, 2027, 2028, 2029, 2030)
EPSILON = 0.25
M_LIST = (25, 50, 100, 150, 200, 250, 300, 400, 500)
R0_LIST = (0.20, 0.30, 0.35, 0.40, 0.50)
Q_LIST = (4200, 4800, 5600, 6400, 9600, 12800, 19200, 25600)
J_LIST = (100, 200, 400, 600, 800)
M_BASE, R0_BASE, Q_BASE, J_BASE = 400, 0.35, 12800, 400
N_SUBDOMAINS, GLOBAL_HIDDEN = 3, 300
Q_BOUNDARY, R_EPS, LAMBDA_REG = 0, 0.01, 1.0e-10
POINT_BATCH_SIZE, MC_CHUNK_SIZE, BC_WEIGHT = 200, 250, 2.0
SWEEPS = ('M', 'r0', 'Q_int', 'N')
# --------------------------------------------------------------


def total_features(j):
    return GLOBAL_HIDDEN + N_SUBDOMAINS**2 * j


def values(sweep):
    return {'M': M_LIST, 'r0': R0_LIST, 'Q_int': Q_LIST,
            'N': tuple(total_features(j) for j in J_LIST)}[sweep]


def config(sweep, value):
    m, r, q, j = M_BASE, R0_BASE, Q_BASE, J_BASE
    if sweep == 'M': m = int(value)
    elif sweep == 'r0': r = float(value)
    elif sweep == 'Q_int': q = int(value)
    elif sweep == 'N':
        j = (int(value) - GLOBAL_HIDDEN) // N_SUBDOMAINS**2
        if total_features(j) != value: raise ValueError(f'Invalid N={value}')
    else: raise ValueError(sweep)
    return dict(epsilon=EPSILON, M_mc_train=m, r0=r, Q_int=q,
                Q_boundary=Q_BOUNDARY, n_hidden_sub=j,
                n_subdomains=N_SUBDOMAINS, global_hidden=GLOBAL_HIDDEN,
                N_features_expected=total_features(j), r_eps=R_EPS,
                lambda_reg=LAMBDA_REG, point_batch_size=POINT_BATCH_SIZE,
                mc_chunk_size=MC_CHUNK_SIZE, bc_weight=BC_WEIGHT)

FIELDS = ['problem', 'sweep', 'value', 'alpha', 'seed', 'repeat',
          *config('M', M_BASE), 'relative_L2_error', 'relative_L2_error_clipped',
          'u_mean_pred', 'u_mean_exact', 'wall_time_s', 'status', 'error_message', 'source']


def outdir(root, problem):
    return root / f'disk_{problem}_sensitivity_unified'


def legacy_path(root, problem, sweep, summary=False):
    if sweep in ('M', 'r0'):
        folder = root / f'disk_{problem}_sensitivity_results'
        stem = f'{sweep}_sweep' + ('_summary' if summary else '')
    else:
        suffix = 'Qint' if sweep == 'Q_int' else 'N'
        folder = root / f'disk_{problem}_{suffix}_sensitivity_results'
        stem = f'{sweep}_sweep' + ('_summary_3alpha' if summary else '')
    return folder / (stem + '.csv')


def read_csv(path):
    if not path.is_file(): return []
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def append_csv(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open('a', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new: writer.writeheader()
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-13)


def canonical(raw, problem, sweep, source, legacy):
    """Validate saved metadata; missing legacy metadata uses original driver defaults.
    The old M/r0 files omit some fixed settings. Reuse assumes the supplied
    original drivers and the same solver version were used to create them.
    """
    if raw.get('status', '').lower() != 'ok': return None
    try:
        if raw.get('problem', problem).lower() != problem: return None
        a, seed = float(raw['alpha']), int(raw['seed'])
        if a not in ALPHAS or seed not in SEEDS: return None
        field = {'M':'M_mc_train','r0':'r0','Q_int':'Q_int','N':'N_features_expected'}[sweep]
        x = float(raw[field] if legacy else raw['value'])
        v = next((v for v in values(sweep) if close(v, x)), None)
        if v is None: return None
        settings = config(sweep, v)
        required = {'epsilon', 'M_mc_train', 'r0'}
        if sweep in ('Q_int','N'): required |= {'Q_int','Q_boundary','N_features_expected','lambda_reg'}
        if sweep == 'N': required |= set(settings)
        if not legacy: required = set(settings)
        if any(k not in raw or raw[k] == '' for k in required): return None
        for k, expected in settings.items():
            if k in raw and raw[k] != '' and not close(raw[k], expected): return None
        error = float(raw['relative_L2_error'])
        if not math.isfinite(error) or error < 0: return None
        row = dict.fromkeys(FIELDS, '')
        row.update(problem=problem, sweep=sweep, value=v, alpha=a, seed=seed,
                   repeat=SEEDS.index(seed)+1, **settings, status='ok',
                   source=source if legacy else raw.get('source', source))
        for k in ('relative_L2_error','relative_L2_error_clipped','u_mean_pred','u_mean_exact','wall_time_s'):
            row[k] = raw.get(k, '')
        return row
    except (ValueError, TypeError, KeyError, OverflowError):
        return None


def load_cases(root, problem, use_legacy=True):
    cases = {}
    if use_legacy:
        for sweep in SWEEPS:
            path = legacy_path(root, problem, sweep)
            duplicates = 0
            for raw in read_csv(path):
                row = canonical(raw, problem, sweep, str(path), True)
                if row is not None:
                    key = (sweep, row['alpha'], row['value'], row['seed'])
                    duplicates += key in cases
                    cases[key] = row
            if duplicates: print(f'[LEGACY] {path.name}: {duplicates} duplicate keys; latest valid row retained.')
    path = outdir(root, problem) / 'runs.csv'
    for raw in read_csv(path):
        sweep = raw.get('sweep')
        if sweep not in SWEEPS: continue
        row = canonical(raw, problem, sweep, str(path), False)
        if row is not None: cases[(sweep, row['alpha'], row['value'], row['seed'])] = row
    return cases


def configuration_key(row):
    return (row['alpha'], row['seed'], *(row[k] for k in config('M', M_BASE)))


def run_case(core, problem, sweep, alpha, value, seed, root):
    import numpy as np
    import torch
    c = config(sweep, value)
    tag = f'{sweep}_a{alpha:g}_M{c["M_mc_train"]}_r{c["r0"]:g}_Q{c["Q_int"]}_N{c["N_features_expected"]}_seed{seed}'
    work = outdir(root, problem) / 'solver_runs' / tag
    work.mkdir(parents=True, exist_ok=True)
    settings = dict(ALPHA=alpha, epsilon=EPSILON, N_int=c['Q_int'],
                    N_boundary=Q_BOUNDARY, M_mc_train=c['M_mc_train'], r0=c['r0'],
                    r_eps=R_EPS, point_batch_size=POINT_BATCH_SIZE, mc_chunk_size=MC_CHUNK_SIZE,
                    n_subdomains=N_SUBDOMAINS, n_hidden_sub=c['n_hidden_sub'],
                    global_hidden=GLOBAL_HIDDEN, lambda_reg=LAMBDA_REG,
                    bc_weight=BC_WEIGHT, OUTPUT_DIR=str(work))
    for name, val in settings.items(): setattr(core, name, val)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    row = dict.fromkeys(FIELDS, '')
    row.update(problem=problem, sweep=sweep, value=value, alpha=alpha, seed=seed,
               repeat=SEEDS.index(seed)+1, **c, status='failed', source='new_solve')
    ret = None
    try:
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.perf_counter()
        ret = core.solve_rfm(alpha=alpha, epsilon=EPSILON,
                             num_collocation=c['Q_int'], num_boundary=Q_BOUNDARY)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        row['wall_time_s'] = time.perf_counter() - t0
        ev = ret['eval']
        row['u_mean_pred'] = float(ev['u_mean']); row['u_mean_exact'] = float(ev['exact_mean'])
        error = float(ev['relative_l2_error'])
        if problem == 'ep':
            row['relative_L2_error_clipped'] = error
            xx, yy = np.asarray(ev['x']), np.asarray(ev['y'])
            ref = np.asarray(ev['u_exact_ref'], dtype=np.float64)
            mask = xx*xx + yy*yy < 1.0
            pts = torch.as_tensor(np.column_stack((xx.ravel(), yy.ravel())), dtype=core.DTYPE, device=core.device)
            with torch.inference_mode():
                pred = core.predict_u(ret['model'], pts).detach().cpu().numpy()
            pred = np.asarray(pred).reshape(ref.shape).astype(np.float64)
            error = float(np.linalg.norm((pred[mask]-ref[mask]).ravel())/(np.linalg.norm(ref[mask].ravel())+1e-12))
        if not math.isfinite(error) or error < 0: raise ValueError('Invalid relative error')
        row.update(relative_L2_error=error, status='ok')
        print(f'[OK] {problem} {sweep}={value} alpha={alpha} seed={seed} error={error:.6e} time={row["wall_time_s"]:.2f}s', flush=True)
    except Exception as exc:
        row['error_message'] = f'{type(exc).__name__}: {exc}'
        print(f'[FAILED] {tag}\n{traceback.format_exc(limit=4)}', flush=True)
    finally:
        del ret
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    return row


def finite_numbers(rows, field):
    vals = []
    for row in rows:
        try:
            v = float(row[field])
            if math.isfinite(v): vals.append(v)
        except (KeyError, ValueError, TypeError): pass
    return vals


def summarize(cases, sweep):
    summary = []
    for a in ALPHAS:
        for v in values(sweep):
            rows = [cases[(sweep,a,v,s)] for s in SEEDS if (sweep,a,v,s) in cases]
            if not rows: continue
            errors = finite_numbers(rows, 'relative_L2_error')
            times = finite_numbers(rows, 'wall_time_s')
            clipped = finite_numbers(rows, 'relative_L2_error_clipped')
            summary.append(dict(alpha=a, value=v, n_repeats=len(errors),
                                mean_relative_L2_error=mean(errors),
                                std_relative_L2_error=stdev(errors) if len(errors)>1 else 0.0,
                                mean_wall_time_s=mean(times) if times else math.nan,
                                n_clipped=len(clipped),
                                mean_relative_L2_error_clipped=mean(clipped) if clipped else math.nan,
                                std_relative_L2_error_clipped=stdev(clipped) if len(clipped)>1 else (0.0 if clipped else math.nan)))
    return summary


def write_summaries(root, problem, cases, sweeps):
    dst = outdir(root, problem); dst.mkdir(parents=True, exist_ok=True)
    for sweep in sweeps:
        rows = summarize(cases, sweep)
        if not rows: continue
        path = dst / f'{sweep}_summary.csv'
        with path.open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        print(f'[SUMMARY] {path} ({sum(r["n_repeats"] for r in rows)}/{len(ALPHAS)*len(SEEDS)*len(values(sweep))} runs)')


def main(problem='mfet'):
    p = argparse.ArgumentParser(description=f'Unified unit-disk {problem.upper()} sensitivity')
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--sweep', nargs='+', choices=SWEEPS, default=list(SWEEPS))
    p.add_argument('--plot-only', action='store_true', help='Draw both paper figures from saved data; no solves')
    p.add_argument('--resume', action='store_true', help='Compatibility flag; resume is always on')
    p.add_argument('--no-baseline-reuse', action='store_true', help='Solve missing cases separately for each sweep')
    args = p.parse_args(); root = args.root.resolve()
    if args.plot_only:
        from plot_disk_sensitivity import make_figures
        make_figures(root); return
    cases = load_cases(root, problem)
    # Preserve all original sweep-specific results. Reuse identical configurations
    # only to fill missing cases, never overwrite earlier successful results.
    cache = {}
    for row in cases.values(): cache.setdefault(configuration_key(row), row)
    core = None
    path = outdir(root, problem) / 'runs.csv'
    print(f'[RESUME] {problem}: {len(cases)} valid saved cases; old CSVs are read only.', flush=True)
    print('[NOTE] Legacy rows with missing metadata assume the original uploaded driver settings and same core solver version.')
    for sweep in args.sweep:
        for a in ALPHAS:
            for seed in SEEDS:
                for v in values(sweep):
                    key = (sweep,a,v,seed)
                    if key in cases: continue
                    k = configuration_key(dict(alpha=a, seed=seed, **config(sweep,v)))
                    if not args.no_baseline_reuse and k in cache:
                        row = dict(cache[k]); row.update(sweep=sweep, value=v, source='reused: '+str(cache[k]['source']))
                        print(f'[REUSE] {problem} {sweep}={v} alpha={a} seed={seed}')
                    else:
                        if core is None:
                            sys.path.insert(0, str(root))
                            core = importlib.import_module(f'RFM_FracLevy_{problem}')
                        row = run_case(core, problem, sweep, a, v, seed, root)
                    append_csv(path, row)
                    if row['status'] == 'ok': cases[key] = row; cache.setdefault(k,row)
    write_summaries(root, problem, cases, args.sweep)
    missing = [(s,a,v,k) for s in args.sweep for a in ALPHAS for v in values(s) for k in SEEDS if (s,a,v,k) not in cases]
    if missing:
        print(f'[INCOMPLETE] {len(missing)} cases failed or missing. Rerun to resume.'); return 1
    print('[DONE] Run python plot_disk_sensitivity.py after both problems are complete.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main('mfet'))
