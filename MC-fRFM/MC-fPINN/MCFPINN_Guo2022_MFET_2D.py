# -*- coding: utf-8 -*-
# MFET: 2D unit disk. Based on the supplied Hu MCFPINN.py implementation.
# Guo (2022), Sec. 4.1/Fig. 5 configuration: 4x64, 10000 Adam steps,
# 128 residual points, m=25, r0=0.2, cutoff=1e-3, product residual loss.
# m=400 is a separate sample-count control. Retain Hu's tanh, linear LR decay,
# float64 and batch-shared MC samples; not a claim of Guo's exact original code.
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
import sys
import subprocess
import csv
import time
import argparse
from pathlib import Path
from functools import partial

parser = argparse.ArgumentParser(description="MFET, 2D unit disk")
parser.add_argument("--SEED", type=int, default=42)
parser.add_argument("--dim", type=int, choices=[2], default=2)
parser.add_argument("--epochs", type=int, default=10000)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--PINN_h", type=int, default=64)
parser.add_argument("--PINN_L", type=int, default=5)  # 4 hidden layers + output
parser.add_argument("--N_f", type=int, default=128)
parser.add_argument("--N_mc", type=int, default=400, help="samples per independent group")
parser.add_argument("--grid_size", type=int, default=40)
parser.add_argument("--save_loss", type=int, choices=[0, 1], default=0)
parser.add_argument("--r0", type=float, default=0.2)
parser.add_argument("--eps", type=float, default=1e-3, help="minimum radial quadrature radius")
parser.add_argument("--alpha", type=float, default=1.5)
parser.add_argument("--epsilon", type=float, default=0.25, help="Levy noise intensity")
parser.add_argument("--unbiased", type=int, choices=[0, 1], default=1)
parser.add_argument("--all", action="store_true", help="run all agreed alpha/sample/epsilon combinations sequentially in fresh processes")
parser.add_argument("--csv", type=str, default=str(Path(__file__).resolve().with_suffix(".csv")), help="append final results here")
args = parser.parse_args()
if not (0 < args.alpha < 2) or args.grid_size < 3 or args.epsilon <= 0:
    parser.error("Invalid alpha, grid size or epsilon.")
if min(args.epochs, args.N_f, args.N_mc, args.PINN_h) < 1 or args.PINN_L < 2 or args.lr <= 0 or not (0 < args.eps <= args.r0):
    parser.error("Invalid training or quadrature parameters.")
if args.all:
    # Separate process for each run, no concurrent GPU jobs, no JIT cache reuse in memory.
    for a in [0.5, 1.0, 1.5]:
        for e in [0.25, 0.5, 0.75, 1.0]:
            for m in [400]:
                cmd = [sys.executable, os.path.abspath(__file__), "--alpha", str(a), "--N_mc", str(m)]
                for k in ["SEED", "dim", "epochs", "lr", "PINN_h", "PINN_L", "N_f", "grid_size", "save_loss", "r0", "eps", "unbiased", "csv"]:
                    cmd += ["--" + k, str(getattr(args, k))]
                cmd += ["--epsilon", str(e)]
                print("Running:", " ".join(cmd), flush=True)
                subprocess.run(cmd, check=True)
    sys.exit(0)

import haiku as hk
import jax
import optax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm
from scipy.special import loggamma, gamma
jax.config.update("jax_enable_x64", True)
print(args, flush=True)
devices = jax.devices("gpu")
if len(devices) != 1 or jax.default_backend() != "gpu":
    raise RuntimeError("Select exactly one GPU via CUDA_VISIBLE_DEVICES.")
print("GPU:", devices[0], "CUDA_VISIBLE_DEVICES:", os.environ["CUDA_VISIBLE_DEVICES"], flush=True)
start_time = time.perf_counter()
np.random.seed(args.SEED)
key = jax.random.PRNGKey(args.SEED)
# Match the supplied RFM's Cartesian grid and strict interior mask.
line = np.linspace(-1.0, 1.0, args.grid_size)
Xg, Yg = np.meshgrid(line, line)
mask = Xg**2 + Yg**2 < 1.0
x = np.column_stack((Xg[mask], Yg[mask]))
q = 1.0 - np.sum(x**2, axis=1)
K = 2.0**args.alpha * gamma(1.0 + args.alpha / 2.0)**2
u = q**(args.alpha / 2.0) / (args.epsilon * K)
print("Interior test points:", len(x), flush=True)
def source_term(xf):
    # epsilon*(-Delta)^(alpha/2) u = 1, so (-Delta)^(alpha/2) u = 1/epsilon.
    return jnp.full((xf.shape[0],), 1.0 / args.epsilon, dtype=xf.dtype)

dim = args.dim; alpha = args.alpha
log_S = np.log(2) + dim / 2 * np.log(np.pi) - loggamma(dim / 2)
log_C_d_alpha = alpha * np.log(2) + loggamma((alpha + dim) / 2) - dim / 2 * np.log(np.pi) - np.log(np.abs(gamma(-alpha / 2)))
log_const = log_S + log_C_d_alpha
const = np.exp(log_const)

const_res_1 = (args.r0 ** (2 - args.alpha)) / 2 / (2 - args.alpha)
const_res_2 = (args.r0 ** (- args.alpha)) / 2 / args.alpha

class MLP(hk.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = layers

    def __call__(self, x):
        # if args.problem == 0: return jax.nn.relu(1 - jnp.sum(x ** 2)) ** (args.alpha / 2)
        # if args.problem == 1: return jax.nn.relu(1 - jnp.sum(x ** 2)) ** (1 + args.alpha / 2)
        # if args.problem == 2: return jax.nn.relu(1 - jnp.sum(x ** 2)) ** (1 + args.alpha / 2) * x[0]
        # if args.problem == 3: return jax.nn.relu(1 - jnp.sum(x ** 2)) ** (1 + args.alpha / 2) * jnp.sum(x)
        # boundary_aug = jax.nn.relu(1 - jnp.sum(x**2)) ** (args.alpha / 2)
        boundary_aug = jax.nn.relu(1 - jnp.sum(x ** 2)) 
        # boundary_aug = (1 >= jnp.sum(x**2))
        X = x
        for dim in self.layers[:-1]:
            X = hk.Linear(dim)(X)
            X = jnp.tanh(X)
        X = hk.Linear(self.layers[-1])(X)
        X = X[0]
        X = X * boundary_aug
        return X

class PINN:
    def __init__(self):
        self.epoch = args.epochs
        self.adam_lr = args.lr
        self.X, self.U = x, u

        layers = [args.PINN_h] * (args.PINN_L - 1) + [1]
        @hk.transform
        def network(x):
            temp = MLP(layers=layers)
            return temp(x)
 
        self.u_net = hk.without_apply_rng(network)
        self.u_pred_fn = jax.vmap(self.u_net.apply, (None, 0)) # consistent with the dataset
        self.r1_pred_fn = jax.vmap(jax.vmap(self.residual1, (None, 0, None, None)), (None, None, 0, 0))
        self.r2_pred_fn = jax.vmap(jax.vmap(self.residual2, (None, 0, None, None)), (None, None, 0, 0))

        self.params = self.u_net.init(key, self.X[0])
        lr = optax.linear_schedule(
            init_value=self.adam_lr, end_value=0,
            transition_steps=args.epochs,
            transition_begin=0
        )
        self.optimizer = optax.adam(lr)
        self.opt_state = self.optimizer.init(self.params)

        self.saved_loss = []
        self.saved_l2 = []

    def resample(self, rng): # sample random points at the begining of each iteration
        keys = jax.random.split(rng, 6)
        N_f = args.N_f # Number of collocation points
        xf = jax.random.normal(keys[0], shape=(N_f, args.dim))
        rf = jax.random.uniform(keys[1], shape=(N_f, 1)) ** (1.0 / args.dim)
        # rf = jax.random.uniform(keys[1], shape=(N_f, 1))
        xf = xf / jnp.linalg.norm(xf, axis=1, keepdims=True) * rf

        N_mc = args.N_mc # Number of Monte Carlo points
        xi = jax.random.normal(keys[2], shape=(N_mc, args.dim))
        xi = xi / jnp.linalg.norm(xi, axis=1, keepdims=True)

        r = jax.random.beta(keys[3], 2 - args.alpha, 1, shape=(N_mc,)) * args.r0
        r = jnp.clip(r, a_min=args.eps)

        r2 =  args.r0 / jax.random.beta(keys[4], args.alpha, 1, shape=(N_mc,))

        ff = source_term(xf)
        return xf, xi, r, r2, ff, keys[5]

    def residual1(self, params, x, xi, r):
        # print(x.shape, xi.shape, r.shape)
        u = self.u_net.apply(params, x)
        u_plus = self.u_net.apply(params, x + xi * r)
        u_minus = self.u_net.apply(params, x - xi * r)
        return const_res_1 * (2 * u - u_plus - u_minus) / r ** 2
    
    def residual2(self, params, x, xi, r2):
        # print(x.shape, xi.shape, r.shape)
        u = self.u_net.apply(params, x)
        u_plus = self.u_net.apply(params, x + xi * r2)
        u_minus = self.u_net.apply(params, x - xi * r2)
        return const_res_2 * (2 * u - u_plus - u_minus)

    def get_loss_pinn(self, params, xf, xi, r, r2, ff):
        f1 = self.r1_pred_fn(params, xf, xi, r)
        f1 = f1.mean(0)
        f2 = self.r2_pred_fn(params, xf, xi, r2)
        f2 = f2.mean(0)
        f = (f1 + f2) * const
        mse_f = jnp.mean((f - ff)**2)
        return mse_f
    
    def get_loss_pinn_unbiased(self, params, xf, xi, xi_, r, r_, r2, r2_, ff):
        f1 = self.r1_pred_fn(params, xf, xi, r)
        f1 = f1.mean(0)
        f2 = self.r2_pred_fn(params, xf, xi, r2)
        f2 = f2.mean(0)
        f = (f1 + f2) * const

        f1_ = self.r1_pred_fn(params, xf, xi_, r_)
        f1_ = f1_.mean(0)
        f2_ = self.r2_pred_fn(params, xf, xi_, r2_)
        f2_ = f2_.mean(0)
        f_ = (f1_ + f2_) * const

        mse_f = jnp.mean((f - ff) * (f_ - ff))
        return mse_f

    @partial(jax.jit, static_argnums=(0,))
    def step_biased(self, params, opt_state, rng):
        xf, xi, r, r2, ff, rng = self.resample(rng)
        current_loss, gradients = jax.value_and_grad(self.get_loss_pinn)(params, xf, xi, r, r2, ff)
        updates, opt_state = self.optimizer.update(gradients, opt_state)
        params = optax.apply_updates(params, updates)
        return current_loss, params, opt_state, rng
    
    @partial(jax.jit, static_argnums=(0,))
    def step_unbiased(self, params, opt_state, rng):
        xf, xi, r, r2, ff, rng = self.resample(rng)
        _, xi_, r_, r2_, _, rng = self.resample(rng)
        current_loss, gradients = jax.value_and_grad(self.get_loss_pinn_unbiased)(params, xf, xi, xi_, r, r_, r2, r2_, ff)
        updates, opt_state = self.optimizer.update(gradients, opt_state)
        params = optax.apply_updates(params, updates)
        return current_loss, params, opt_state, rng

    def train_adam(self):
        self.rng = jax.random.PRNGKey(args.SEED)
        for n in tqdm(range(self.epoch)):
            if args.unbiased == 0:
                current_loss, self.params, self.opt_state, self.rng = self.step_biased(self.params, self.opt_state, self.rng)
            else:
                current_loss, self.params, self.opt_state, self.rng = self.step_unbiased(self.params, self.opt_state, self.rng)
            if args.save_loss: current_l2 = self.L2_pinn(self.params, self.X, self.U)
            if n%1000==0: print('epoch %d, loss: %e, L2: %e'%(n, current_loss, self.L2_pinn(self.params, self.X, self.U)))
            if args.save_loss: self.saved_loss.append(current_loss); self.saved_l2.append(current_l2)
    @partial(jax.jit, static_argnums=(0,)) 
    def L2_pinn(self, params, x, u):
        pred = jnp.maximum(self.u_pred_fn(params, x).reshape(-1), 0.0)
        return jnp.sqrt(jnp.mean((u - pred)**2)) / (jnp.sqrt(jnp.mean(u**2)) + 1e-12)

model = PINN()
model.train_adam()
# Synchronize all parameter arrays before stopping the solve timer.
jax.tree_util.tree_map(lambda p: p.block_until_ready(), model.params)
elapsed = time.perf_counter() - start_time
relative_l2 = float(model.L2_pinn(model.params, model.X, model.U))
raw_pred = model.u_pred_fn(model.params, model.X).reshape(-1)
raw_relative_l2 = float(jnp.sqrt(jnp.mean((model.U - raw_pred)**2)) / (jnp.sqrt(jnp.mean(model.U**2)) + 1e-12))
print("\n===== MFET: unit-disk benchmark =====")
print(f"alpha={args.alpha}, epsilon={args.epsilon}, seed={args.SEED}, N_mc={args.N_mc}, epochs={args.epochs}")
print(f"Relative L2 error: {relative_l2:.8e}")
print(f"Raw relative L2 error: {raw_relative_l2:.8e}")
print(f"Computational time (s, including initialization and JIT): {elapsed:.6f}")
row = dict(problem='MFET', alpha=args.alpha, epsilon=args.epsilon, seed=args.SEED,
           N_mc=args.N_mc, epochs=args.epochs, N_f=args.N_f, PINN_h=args.PINN_h,
           PINN_L=args.PINN_L, lr=args.lr, r0=args.r0, r_eps=args.eps, unbiased=args.unbiased,
           grid_size=args.grid_size, n_test=len(x), dtype="float64", relative_l2=relative_l2,
           raw_relative_l2=raw_relative_l2, time_s=elapsed)
output = Path(args.csv)
output.parent.mkdir(parents=True, exist_ok=True)
new_file = not output.exists() or output.stat().st_size == 0
with output.open("a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(row))
    if new_file:
        writer.writeheader()
    writer.writerow(row)
print("Results appended to:", output)
