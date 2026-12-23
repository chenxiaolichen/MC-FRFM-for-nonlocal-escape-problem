# -*- coding: utf-8 -*-
"""Unified paper figures from the original or new saved sensitivity data.
No solver imports, no numerical solves, no changes to legacy CSVs.
EP uses the saved clipped errors only; never falls back to unclipped errors.
Four matching 1x2 figures for LaTeX subfigures: (M,r0) and (Q_int,N)
for MFET and EP separately. No panel letters are drawn in Python.
For each parameter, MFET and EP share identical y-axis limits and ticks.
Different parameters use separate scales for readability. Limits expand
if needed to show all mean +/- standard-deviation bands.
"""
from __future__ import annotations
import argparse
import math
from pathlib import Path
from typing import Tuple
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, ScalarFormatter
from run_sensitivity_disk_mfet import (ALPHAS, SEEDS, EPSILON, SWEEPS, values,
    config, legacy_path, read_csv, load_cases, summarize, close)

SAVE_DPI=600
FIGURE_SIZE=(11.2,3.6)
# Preferred (y maximum, tick spacing), shared by MFET and EP per parameter.
# Expand automatically if any upper error band exceeds the preferred limit.
Y_SCALES = {
    'M': (0.04, 0.008),
    'r0': (0.0125, 0.0025),
    'Q_int': (0.03, 0.006),
    'N': (0.0125, 0.0025),
}
COLORS = {
    0.5: "#0072B2",  # blue
    1.0: "#D55E00",  # vermilion
    1.5: "#009E73",  # bluish green
}
MARKERS = {0.5: "o", 1.0: "s", 1.5: "^"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    # Use Matplotlib's STIX math renderer; no external LaTeX installation needed.
    "mathtext.fontset": "stix",
    "axes.unicode_minus": False,
    "font.size": 13.0,
    "axes.labelsize": 15.0,
    "axes.titlesize": 17.0,
    "xtick.labelsize": 14.0,
    "ytick.labelsize": 14.0,
    "legend.fontsize": 11.5,
    "axes.linewidth": 0.85,
    "lines.linewidth": 1.7,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})


def nice_linear_ymax(values: np.ndarray, target_ticks: int = 5) -> Tuple[float, float]:
    """Choose a clean shared y-limit and tick spacing for both panels.

    The y-axis is deliberately linear (as in the Guo et al. convergence plots).
    Tick labels are shown as ordinary numbers with a single x10^{-2} multiplier,
    rather than a logarithmic axis that can hide most numerical tick values.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.02, 0.005

    ymax_data = float(np.max(finite))
    raw_step = max(ymax_data * 1.08 / target_ticks, 1.0e-5)
    exponent = math.floor(math.log10(raw_step))
    unit = 10.0 ** exponent
    normalized = raw_step / unit
    choices = np.array([1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0])
    step = float(choices[np.searchsorted(choices, normalized, side="left")] * unit)
    ymax = math.ceil((ymax_data * 1.08) / step) * step
    return ymax, step


def style_axis(ax, y_max: float, y_step: float) -> None:
    """Apply clean journal-style axes with explicit numeric tick labels."""
    ax.set_yscale("linear")
    ax.set_ylim(0.0, y_max)
    ax.yaxis.set_major_locator(MultipleLocator(y_step))

    # Force a common scientific multiplier x10^{-2}; the actual tick numbers
    # (e.g. 0.2, 0.4, 0.6, ...) remain visible beside the axis.
    y_formatter = ScalarFormatter(useMathText=True)
    y_formatter.set_scientific(True)
    y_formatter.set_powerlimits((-2, -2))
    y_formatter.set_useOffset(False)
    ax.yaxis.set_major_formatter(y_formatter)

    ax.grid(True, axis="y", which="major", color="#D5DADF", alpha=0.70, linewidth=0.65)
    ax.grid(False, axis="x")
    ax.tick_params(axis="both", which="major", direction="out", length=4.0, width=0.8, pad=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#4F5963")
    ax.spines["bottom"].set_color("#4F5963")
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.yaxis.get_offset_text().set_fontsize(12.5)
    ax.yaxis.get_offset_text().set_color("#333333")



def dataset(root, problem, sweep, cases):
    rows = summarize(cases, sweep)
    # Complete raw data take priority. If raw data are absent or incomplete,
    # a complete existing summary can reproduce the old figure without solves.
    expected = {(a,v) for a in ALPHAS for v in values(sweep)}
    # MFET retains the solver-reported metric. EP must use clipped errors.
    clipped = problem == 'ep'
    suffix = '_clipped' if clipped else ''

    def parse(records, field, from_raw_summary=False):
        result = {}
        for r in records:
            a = float(r['alpha'])
            v = next((v for v in values(sweep) if close(r[field], v)), None)
            if a not in ALPHAS or v is None:
                continue
            if r.get('epsilon') not in (None, '') and not close(r['epsilon'], EPSILON):
                raise ValueError(f'{problem} {sweep}: epsilon mismatch')
            if int(r['n_repeats']) != len(SEEDS):
                continue
            if clipped and from_raw_summary and int(r.get('n_clipped', 0)) != len(SEEDS):
                continue
            # No substitution of raw EP errors when clipped columns are missing.
            try:
                m = float(r['mean_relative_L2_error' + suffix])
                sd = float(r['std_relative_L2_error' + suffix])
            except (KeyError, ValueError, TypeError):
                continue
            if not (math.isfinite(m) and math.isfinite(sd) and m >= 0 and sd >= 0):
                raise ValueError(f'{problem} {sweep}: invalid mean/std')
            if (a, v) in result:
                raise ValueError(f'{problem} {sweep}: duplicate summary row')
            result[a, v] = (m, sd)
        return result

    result = parse(rows, 'value', from_raw_summary=True)
    if set(result) == expected:
        print(f'[METRIC] {problem.upper()} {sweep}: {"clipped EP" if clipped else "solver-reported MFET"}; five runs per setting')
        return result
    path = legacy_path(root, problem, sweep, summary=True)
    field = {'M': 'M_mc_train', 'r0': 'r0', 'Q_int': 'Q_int', 'N': 'N_features_expected'}[sweep]
    if path.is_file():
        # Original N driver explicitly saves clipped statistics over valid runs.
        # Other old EP summaries do not; require the original per-run CSVs.
        if not clipped or sweep == 'N':
            old = parse(read_csv(path), field)
            if set(old) == expected:
                print(f'[SUMMARY FALLBACK] {path}; metric={"clipped EP" if clipped else "solver-reported MFET"}; assumes original driver settings.')
                return old
    if clipped:
        raise ValueError(f'EP {sweep}: missing complete five-seed CLIPPED errors for {sorted(expected-set(result))}. Restore original per-run CSVs with relative_L2_error_clipped. Raw EP errors will not be substituted.')
    raise ValueError(f'{problem.upper()} {sweep}: incomplete five-seed data for {sorted(expected-set(result))}. Restore the original per-run CSVs.')

LABELS = {'M':r'Monte Carlo sample number $M$', 'r0':r'Neighborhood radius $r_0$',
          'Q_int':r'Number of interior collocation points $Q_{\mathrm{int}}$',
          'N':r'Number of random features $N$'}
TITLES = {'M':r'Sample-number sensitivity  ($r_0=0.35$)',
          'r0':r'Neighborhood-radius sensitivity  ($M=400$)',
          'Q_int':r'Collocation-point sensitivity  ($N=3{,}900$)',
          'N':r'Random-feature sensitivity  ($Q_{\mathrm{int}}=12{,}800$)'}
TICKS = {'M':(50,100,200,300,400,500),'r0':values('r0'),
         'Q_int':(4200,9600,12800,19200,25600),'N':values('N')}


def plot_panel(ax, data, sweep, scale):
    x=np.array(values(sweep),dtype=float)
    for a in ALPHAS:
        m=np.array([data[a,v][0] for v in values(sweep)])
        sd=np.array([data[a,v][1] for v in values(sweep)])
        color=COLORS[a]
        ax.fill_between(x,np.maximum(m-sd,0),m+sd,color=color,alpha=0.17,linewidth=0,zorder=1)
        ax.plot(x,m,color=color,linestyle='--',marker=MARKERS[a],markersize=6.5,
                markerfacecolor=color,markeredgecolor='white',markeredgewidth=0.65,
                linewidth=2.0,label=rf'$\alpha={a:g}$',zorder=3)
    ax.set_xlabel(LABELS[sweep],labelpad=4)
    ax.set_ylabel(r'Relative $L^2$ error',labelpad=4)
    ax.xaxis.set_major_locator(FixedLocator(TICKS[sweep]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos: f'{v:.2f}' if sweep=='r0' else f'{int(v):,}'))
    pad=(x.max()-x.min())*0.055
    ax.set_xlim(x.min()-pad,x.max()+pad)
    style_axis(ax,*scale)
    ax.set_title(TITLES[sweep],loc='center',pad=10,fontweight='semibold')


def parameter_scale(data, sweep):
    """Use one scale for the same parameter in MFET and EP."""
    upper = np.asarray([
        m + sd for p in ('mfet', 'ep')
        for m, sd in data[p, sweep].values()
    ], dtype=float)
    preferred_max, preferred_step = Y_SCALES[sweep]
    if np.max(upper) <= preferred_max:
        return preferred_max, preferred_step
    return nice_linear_ymax(upper)


def make_pair(root, data, sweeps, name):
    # Independent columns, but identical scales across MFET and EP.
    scales = {s: parameter_scale(data, s) for s in sweeps}
    for sweep, (y_max, y_step) in scales.items():
        print(f'[SHARED Y] {sweep}: 0 to {y_max:g}, step {y_step:g}')
    dst = root / 'disk_sensitivity_paper'
    dst.mkdir(parents=True, exist_ok=True)

    for problem in ('mfet', 'ep'):
        fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, sharey=False)
        for ax, sweep in zip(axes, sweeps):
            plot_panel(ax, data[problem, sweep], sweep, scales[sweep])

        handles, labels = axes[0].get_legend_handles_labels()
        handles.append(Patch(facecolor='#8C939B', edgecolor='none', alpha=0.22))
        labels.append(r'$\pm$ 1 std')
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.99),
                   ncol=4, frameon=False, handlelength=2.0, handletextpad=0.55,
                   columnspacing=1.8, borderaxespad=0.0)
        fig.subplots_adjust(left=0.075, right=0.985, bottom=0.18,
                            top=0.75, wspace=0.20)

        # No fig.text() panel labels: LaTeX owns (a) MFET and (b) EP.
        # Save the fixed canvas rather than a tight crop so all four files
        # have the same physical size and panel positions in LaTeX.
        for ext in ('png', 'pdf', 'svg'):
            path = dst / f'disk_{problem}_{name}_sensitivity.{ext}'
            fig.savefig(path, **({'dpi': SAVE_DPI} if ext == 'png' else {}))
            print(f'[FIGURE] {path}')
        plt.close(fig)


def make_figures(root):
    data={}
    for p in ('mfet','ep'):
        cases=load_cases(root,p)
        for s in SWEEPS: data[p,s]=dataset(root,p,s,cases)
    make_pair(root,data,('M','r0'),'M_r0')
    make_pair(root,data,('Q_int','N'),'Qint_N')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    make_figures(args.root.resolve())
