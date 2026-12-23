# -*- coding: utf-8 -*-
"""Integral fractional P1 FEM, PyNucleus, unit disk, zero exterior data.
Based on the documented nonlocal example (not a spectral fractional FEM).
https://sandialabs.github.io/PyNucleus/auto_examples/example_nonlocal.html
Requires installed PyNucleus and its compiled dependencies. Single MPI rank.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(k,'1')  # match the recorded single-thread CPU benchmark
import argparse, csv, time, sys, subprocess
from pathlib import Path
PROBLEM='MFET'

def main():
    p=argparse.ArgumentParser(description=f'Integral fractional FEM: {PROBLEM}')
    p.add_argument('--alpha',type=float,default=1.5)
    p.add_argument('--epsilon',type=float,default=.25,help='Levy noise intensity')
    p.add_argument('--h',type=float,default=.075,help='target mesh size (default: medium mesh)')
    p.add_argument('--domain',choices=['disc','gradedDisc'],default='disc')
    p.add_argument('--matrix',choices=['H2','dense'],default='H2')
    p.add_argument('--tol',type=float,default=1e-9)
    p.add_argument('--maxiter',type=int,default=3000)
    p.add_argument('--grid_size',type=int,default=40)
    p.add_argument('--all',action='store_true',help='all 12 alpha/noise-intensity combinations at the selected mesh size')
    p.add_argument('--dry-run',action='store_true',help='print planned commands without importing FEM dependencies (requires --all)')
    p.add_argument('--csv',default=str(Path(__file__).resolve().with_suffix('.csv')))
    a=p.parse_args()
    if not (0<a.alpha<2 and a.epsilon>0 and a.h>0 and a.tol>0 and a.maxiter>0 and a.grid_size>=3):
        p.error('Invalid parameters.')
    if a.dry_run and not a.all:
        p.error('--dry-run requires --all')
    if a.all:
        alphas=(0.5,1.0,1.5)
        epsilons=(0.25,0.50,0.75,1.00)
        total=len(alphas)*len(epsilons)
        i=0
        for alpha in alphas:
            for epsilon in epsilons:
                i+=1
                cmd=[sys.executable,str(Path(__file__).resolve()),'--alpha',str(alpha),'--h',str(a.h),'--epsilon',str(epsilon)]
                for k in ('domain','matrix','tol','maxiter','grid_size','csv'):
                    cmd+=['--'+k,str(getattr(a,k))]
                print(f'[{i}/{total}] '+ ' '.join(cmd),flush=True)
                if not a.dry_run: subprocess.run(cmd,check=True)
        return
    import numpy as np
    from scipy.special import gamma
    from matplotlib.tri import Triangulation
    from mpi4py import MPI
    from PyNucleus import (kernelFactory,nonlocalMeshFactory,dofmapFactory,functionFactory,HOMOGENEOUS_DIRICHLET,solverFactory)
    if MPI.COMM_WORLD.Get_size()!=1:
        raise RuntimeError('Run with one MPI rank; this script uses serial assembly and evaluation.')
    print(a,flush=True)
    start=time.perf_counter()
    alpha=a.alpha;s=alpha/2
    K=2**alpha*gamma(1+s)**2
    # PyNucleus uses normalized infinite-horizon kernel; s = alpha/2.
    kernel=kernelFactory('fractional',dim=2,s=s,horizon=np.inf,normalized=True)
    mesh,_=nonlocalMeshFactory(a.domain,kernel=kernel,boundaryCondition=HOMOGENEOUS_DIRICHLET,hTarget=a.h)
    dm=dofmapFactory('P1',mesh)
    rhs=functionFactory('constant',1/a.epsilon)
    mesh_time=time.perf_counter()-start
    ta=time.perf_counter()
    b=dm.assembleRHS(rhs)
    A=dm.assembleNonlocal(kernel,matrixFormat=a.matrix)
    assembly_time=time.perf_counter()-ta
    ts=time.perf_counter()
    u=dm.zeros()
    solver=solverFactory('cg-jacobi',A=A,setup=True)
    solver.maxIter=a.maxiter;solver.tolerance=a.tol
    iterations=solver(b,u)
    solve_time=time.perf_counter()-ts
    elapsed=time.perf_counter()-start
    coeff=np.ascontiguousarray(np.asarray(u),dtype=np.float64)
    b_arr=np.asarray(b); residual=np.linalg.norm(np.asarray(A*u)-b_arr)/max(np.linalg.norm(b_arr),1e-300)
    if not np.isfinite(residual) or residual>max(10*a.tol,1e-8):
        raise RuntimeError(f'Linear solver residual too large: {residual:.3e}. No result recorded.')
    # Evaluate actual P1 FE function on original Cartesian test points (not mesh nodes).
    line=np.linspace(-1.,1.,a.grid_size)
    X,Y=np.meshgrid(line,line); mask=X*X+Y*Y<1
    points=np.ascontiguousarray(np.column_stack((X[mask],Y[mask])))
    q=1-np.sum(points**2,axis=1)
    exact=q**s/(a.epsilon*K)
    vertices=np.asarray(mesh.vertices);cells=np.asarray(mesh.cells)
    tri=Triangulation(vertices[:,0],vertices[:,1],triangles=cells)
    cell_ids=tri.get_trifinder()(points[:,0],points[:,1])
    pred=np.zeros(len(points),dtype=float)
    for i,cell in enumerate(cell_ids):
        if cell>=0:pred[i]=dm.evalFun(coeff,int(cell),points[i])
    # Any disk test point outside the polygonal FEM mesh is evaluated by zero extension.
    # Never discard those points. Report count to assess geometric discretization error.
    outside=int(np.count_nonzero(cell_ids<0))
    den=np.sqrt(np.mean(exact**2))+1e-12
    clipped=np.maximum(pred,0)
    rel=np.sqrt(np.mean((clipped-exact)**2))/den
    raw=np.sqrt(np.mean((pred-exact)**2))/den
    if not np.all(np.isfinite([rel,raw,elapsed])): raise RuntimeError('Non-finite result.')
    row=dict(method='PyNucleus_integral_P1_FEM',problem=PROBLEM,alpha=alpha,s=s,epsilon=a.epsilon,domain=a.domain,h_target=a.h,h_actual=float(mesh.h),n_vertices=len(vertices),n_cells=len(cells),n_dofs=int(dm.num_dofs),matrix=a.matrix,solver='cg-jacobi',tol=a.tol,iterations=str(iterations),linear_relative_residual=float(residual),grid_size=a.grid_size,n_test=len(points),outside_polygon=outside,dtype=str(coeff.dtype),relative_l2=float(rel),raw_relative_l2=float(raw),mesh_time_s=mesh_time,assembly_time_s=assembly_time,solve_time_s=solve_time,time_s=elapsed,omp_threads=os.environ['OMP_NUM_THREADS'],blas_threads=os.environ['OPENBLAS_NUM_THREADS'])
    output=Path(a.csv);output.parent.mkdir(parents=True,exist_ok=True)
    new=not output.exists() or output.stat().st_size==0
    if not new:
        with output.open(newline='') as f:
            if next(csv.reader(f))!=list(row):raise ValueError('CSV header mismatch; choose another --csv.')
    with output.open('a',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(row))
        if new:w.writeheader()
        w.writerow(row)
    eps_tag=f'_e{a.epsilon:g}'
    np.savez(output.with_name(f'{output.stem}_a{alpha:g}{eps_tag}_h{a.h:g}_{a.domain}_{a.matrix}.npz'),x=points,exact=exact,pred_raw=pred,pred_clipped=clipped,vertices=vertices,cells=cells,coefficients=coeff)
    print(row,'\nResults:',output,flush=True)

if __name__=='__main__':main()
