# A Monte Carlo Sampling-Based Fractional Random Feature Method for Escape Problems in Lévy-Driven Stochastic Dynamical Systems

This repository contains the numerical codes for computing the mean first exit time (MFET) and escape probability (EP) using MC-fRFM. The codes are organized by numerical example, with additional scripts for sensitivity analysis and benchmark comparisons.

## Requirements

Python 3.11.10. Install the dependencies using:

```bash
pip install -r requirements.txt
```

Adjust `CUDA_VISIBLE_DEVICES` according to your GPU configuration before running the scripts. GPU-enabled PyTorch and JAX installations are required to reproduce the GPU experiments. For the FEM comparison, PyNucleus (v1.1rc0) and mpi4py (v4.1.2) are installed separately. Please follow the installation instructions in the [PyNucleus repository](https://github.com/sandialabs/PyNucleus). The FEM experiments are performed on a single CPU thread with one MPI rank.

## Acknowledgements

- The random feature approximation follows [Chen et al. (2022)](https://doi.org/10.4208/jml.220726). The bundled `pyrfm/` directory is based on [pyRFM](https://github.com/IFaay/pyRFM) (v0.2.6) and is included for reproducibility.
- The MC-fPINNs comparison follows [Guo et al. (2022)](https://doi.org/10.1016/j.cma.2022.115523), using an implementation adapted from the code of [Hu et al. (2024)](https://doi.org/10.1016/j.cma.2024.117448).
- The FEM comparison uses the [PyNucleus](https://github.com/sandialabs/PyNucleus) package (version 1.1rc0).

## Running the Experiments

Run the Python scripts in the corresponding directories.
For the sensitivity analysis, run the MFET and EP scripts
before generating the figures:

```bash
python Pure_Jump_2D/Sensitivity_Analysis/run_sensitivity_disk_mfet.py
python Pure_Jump_2D/Sensitivity_Analysis/run_sensitivity_disk_ep.py
python Pure_Jump_2D/Sensitivity_Analysis/plot_disk_sensitivity.py
```

For the FEM and MC-fPINNs comparisons, use `--all` to
run all parameter combinations:

```bash
python FEM/FEM_PyNucleus_MFET_2D.py --all
python MC-fPINN/MCFPINN_Guo2022_MFET_2D.py --all
python MC-fPINN/MCFPINN_Guo2022_Poisson_2D.py --all
```
