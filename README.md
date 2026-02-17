# Cosmology Parameter Inference using MCMC and HMC

This project performs Bayesian inference of cosmological parameters
using supernova distance modulus data.

It implements:

-   Metropolis--Hastings (MH)
-   Hamiltonian Monte Carlo (HMC)
-   WAIC model comparison
-   Toy examples for uniform distributions

The goal is to estimate:

-   Omega_m (Matter density parameter)
-   H0 (Hubble constant)

under a flat LambdaCDM cosmological model.

------------------------------------------------------------------------

## Project Overview

The luminosity distance is computed as:

d_L(z) = (c / H0) \* (1 + z) \* integral_0\^z \[1 / sqrt(Omega_m
(1+z)\^3 + (1 - Omega_m))\] dz

The theoretical distance modulus:

mu = 5 log10(d_L) + 25

The likelihood uses the full covariance matrix.

Uniform priors:

-   0 \< Omega_m \< 1
-   50 \< H0 \< 90

------------------------------------------------------------------------

## Features

-   Flat LambdaCDM cosmology model
-   Numerical integration using SciPy
-   Full covariance matrix likelihood
-   Metropolis--Hastings sampler
-   Hamiltonian Monte Carlo sampler
-   Leapfrog integrator implementation
-   WAIC computation
-   Uniform 2D toy sampling examples
-   Jupyter notebook for visualization

------------------------------------------------------------------------

## Project Structure

MCMC.py \# Main cosmology sampler class plots.ipynb \# Visualization
notebook jla_mub.txt \# Supernova data file (required)
jla_mub_covmatrix.txt \# Covariance matrix (required) README.md

------------------------------------------------------------------------

## Installation

Clone the repository:

git clone https://github.com/yourusername/cosmology-mcmc.git cd
cosmology-mcmc

Install required packages:

pip install numpy scipy matplotlib jupyter

------------------------------------------------------------------------

## Usage

### Metropolis--Hastings (Cosmology)

from MCMC import CosmologySampler

sampler = CosmologySampler( data_file="jla_mub.txt",
cov_file="jla_mub_covmatrix.txt" )

chain = sampler.run_mh_mcmc( init_pos=\[0.3, 70\], n_steps=6000,
proposal_width=\[0.01, 0.5\] )

------------------------------------------------------------------------

### Hamiltonian Monte Carlo (Cosmology)

import numpy as np

mean = np.array(\[0.3, 70\]) cov = np.array(\[\[0.01, 0\], \[0, 4\]\])

samples = sampler.hmc_sampler( init_theta=np.array(\[0.3, 70\]),
n_samples=5000, epsilon=0.01, n_steps=20, mean=mean, cov=cov )

------------------------------------------------------------------------

### Uniform Toy Example -- Metropolis--Hastings

chain = CosmologySampler.run_mh_uniform( init=\[0.5, 0.5\],
n_samples=5000, proposal_width=0.1 )

------------------------------------------------------------------------

### Uniform Toy Example -- HMC

chain = CosmologySampler.run_hmc_uniform( init=\[0.5, 0.5\],
n_samples=5000, epsilon=0.05, n_steps=10 )

------------------------------------------------------------------------

## Model Comparison (WAIC)

waic = sampler.compute_waic(log_likes)

Lower WAIC indicates better predictive performance.

------------------------------------------------------------------------

## Requirements

-   Python 3.8+
-   numpy
-   scipy
-   matplotlib
-   jupyter (optional)

------------------------------------------------------------------------

## Author

Surinder singh chhabra
