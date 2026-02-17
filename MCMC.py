import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

class CosmologySampler:
    """
    Class for cosmological parameter inference using supernova data,
    supporting Metropolis-Hastings and Hamiltonian Monte Carlo (HMC) sampling
    under both cosmological and uniform (toy) models.
    """

    def __init__(self, data_file="jla_mub.txt", cov_file="jla_mub_covmatrix.txt"):
        """
        Initialize the sampler by loading supernova data and covariance matrix.

        Parameters:
        - data_file (str): Path to text file with redshift and distance modulus data.
        - cov_file  (str): Path to flat text file containing covariance matrix.
        """
        self.z, self.mu_obs = np.loadtxt(data_file, unpack=True)
        self.cov = np.loadtxt(cov_file).reshape(len(self.mu_obs), len(self.mu_obs))
        self.inv_cov = np.linalg.inv(self.cov)
        self.c = 299792.458  # speed of light in km/s

    def E_inv(self, z, omega_m):
        """Inverse Hubble parameter for flat LambdaCDM: H(z)/H0."""
        return 1.0 / np.sqrt(omega_m * (1 + z)**3 + (1 - omega_m))

    def luminosity_distance(self, z, omega_m, H0):
        """
        Compute luminosity distance in Mpc for given redshift z.
        Parameters:
        - z (float): Redshift
        - omega_m (float): Matter density parameter
        - H0 (float): Hubble constant in km/s/Mpc
        """
        integral, _ = quad(self.E_inv, 0, z, args=(omega_m,))
        return (self.c / H0) * (1 + z) * integral

    def mu_theory(self, z_vals, omega_m, H0):
        """
        Compute theoretical distance modulus mu for array of redshifts.

        Parameters:
        - z_vals (array): Array of redshifts
        - omega_m (float): Matter density
        - H0 (float): Hubble constant

        Returns:
        - mu_model (array): Theoretical distance modulus values
        """
        return 5 * np.log10([self.luminosity_distance(zi, omega_m, H0) for zi in z_vals]) + 25

    def log_prior(self, theta):
        """Uniform prior: Omega_m in (0,1), H0 in (50,90)."""
        omega_m, H0 = theta
        if 0.0 < omega_m < 1.0 and 50.0 < H0 < 90.0:
            return 0.0
        return -np.inf

    def log_likelihood(self, theta):
        """Compute log-likelihood for given parameter values theta = [Omega_m, H0]."""
        mu_model = self.mu_theory(self.z, *theta)
        delta = self.mu_obs - mu_model
        return -0.5 * delta @ self.inv_cov @ delta

    def log_posterior(self, theta):
        """Compute unnormalized log-posterior = log_prior + log_likelihood."""
        lp = self.log_prior(theta)
        return lp + self.log_likelihood(theta) if np.isfinite(lp) else -np.inf

    def run_mh_mcmc(self, init_pos, n_steps=6000, proposal_width=[0.01, 0.5]):
        """
        Run Metropolis-Hastings MCMC.

        Parameters:
        - init_pos (list): Initial guess [Omega_m, H0]
        - n_steps (int): Number of MCMC steps
        - proposal_width (list): Proposal std dev for each parameter

        Returns:
        - chain (ndarray): MCMC samples
        """
        chain = np.zeros((n_steps, len(init_pos)))
        current_pos = np.array(init_pos)
        current_log_post = self.log_posterior(current_pos)

        for i in range(n_steps):
            proposal = current_pos + proposal_width * np.random.randn(len(init_pos))
            proposal_log_post = self.log_posterior(proposal)

            if np.random.rand() < np.exp(proposal_log_post - current_log_post):
                current_pos = proposal
                current_log_post = proposal_log_post

            chain[i] = current_pos
        return chain

    def compute_waic(self, log_likes):
        """
        Compute WAIC (Widely Applicable Information Criterion).

        Parameters:
        - log_likes (array): Pointwise log-likelihoods

        Returns:
        - WAIC value
        """
        lppd = np.mean(log_likes)
        p_waic = np.var(log_likes)
        return -2 * (lppd - p_waic)

    # --- Uniform 2D box test samplers ---

    @staticmethod
    def log_prob_uniform(theta):
        """Log-probability for uniform target on [0, 1]^2."""
        return 0.0 if np.all((0 <= theta) & (theta <= 1)) else -np.inf

    @staticmethod
    def run_mh_uniform(init, n_samples, proposal_width=0.1):
        """
        Run Metropolis-Hastings for uniform distribution on [0, 1]^2.

        Parameters:
        - init (array): Initial point
        - n_samples (int): Number of samples
        - proposal_width (float): Proposal std dev

        Returns:
        - chain (ndarray): Samples array
        """
        chain = np.zeros((n_samples, len(init)))
        theta = np.array(init)
        for i in range(n_samples):
            proposal = theta + proposal_width * np.random.randn(len(init))
            if np.random.rand() < np.exp(
                CosmologySampler.log_prob_uniform(proposal) -
                CosmologySampler.log_prob_uniform(theta)
            ):
                theta = proposal
            chain[i] = theta
        return chain

    # --- HMC for Gaussian prior (cosmology) ---

    @staticmethod
    def hmc_log_prob(theta, mean, cov_inv):
        """Quadratic potential: 0.5 * (theta - mean)^T @ cov_inv @ (theta - mean)"""
        delta = theta - mean
        return 0.5 * delta @ cov_inv @ delta

    @staticmethod
    def hmc_grad_U(theta, mean, cov_inv):
        """Gradient of U (potential energy)."""
        return cov_inv @ (theta - mean)

    @staticmethod
    def leapfrog(theta, r, epsilon, n_steps, grad_U, mean, cov_inv):
        """
        Perform leapfrog integration for HMC.

        Parameters:
        - theta, r: Position and momentum
        - epsilon: Step size
        - n_steps: Number of leapfrog steps
        - grad_U: Function to compute gradient of potential

        Returns:
        - theta, r: New position and momentum
        """
        r -= 0.5 * epsilon * grad_U(theta, mean, cov_inv)
        for _ in range(n_steps):
            theta += epsilon * r
            r -= epsilon * grad_U(theta, mean, cov_inv)
        r += 0.5 * epsilon * grad_U(theta, mean, cov_inv)
        return theta, r

    def hmc_sampler(self, init_theta, n_samples, epsilon, n_steps, mean, cov):
        """
        Run Hamiltonian Monte Carlo for Gaussian posterior.

        Parameters:
        - init_theta: Starting position
        - n_samples: Number of samples
        - epsilon: Step size
        - n_steps: Leapfrog steps
        - mean, cov: Target distribution parameters

        Returns:
        - samples (ndarray): HMC samples
        """
        cov_inv = np.linalg.inv(cov)
        samples = np.zeros((n_samples, len(init_theta)))
        theta = init_theta.copy()

        for i in range(n_samples):
            r0 = np.random.normal(0, 1, size=theta.shape)
            current_H = self.hmc_log_prob(theta, mean, cov_inv) + 0.5 * np.dot(r0, r0)

            theta_new, r_new = self.leapfrog(theta.copy(), r0.copy(), epsilon, n_steps,
                                             self.hmc_grad_U, mean, cov_inv)
            proposed_H = self.hmc_log_prob(theta_new, mean, cov_inv) + 0.5 * np.dot(r_new, r_new)

            if np.random.rand() < np.exp(current_H - proposed_H):
                theta = theta_new
            samples[i] = theta
        return samples

    # --- HMC for uniform box (zero gradient inside box) ---

    @staticmethod
    def hmc_grad_U_uniform(theta):
        """Gradient is zero for uniform distribution inside box."""
        return np.zeros_like(theta)

    @staticmethod
    def leapfrog_uniform(theta, r, epsilon, n_steps):
        """
        Leapfrog integrator for uniform target (no force).
        Only constraint: stay inside [0, 1]^2.
        """
        r -= 0.5 * epsilon * CosmologySampler.hmc_grad_U_uniform(theta)
        for _ in range(n_steps):
            theta += epsilon * r
            r -= epsilon * CosmologySampler.hmc_grad_U_uniform(theta)
        r += 0.5 * epsilon * CosmologySampler.hmc_grad_U_uniform(theta)
        return theta, r

    @staticmethod
    def run_hmc_uniform(init, n_samples, epsilon=0.05, n_steps=10):
        """
        Run HMC in a uniform 2D box. Proposals are only accepted if they stay inside [0, 1]^2.
        """
        chain = np.zeros((n_samples, len(init)))
        theta = np.array(init)
        for i in range(n_samples):
            r0 = np.random.normal(0, 1, size=theta.shape)
            current_H = 0.5 * np.dot(r0, r0)

            theta_new, r_new = CosmologySampler.leapfrog_uniform(theta.copy(), r0.copy(), epsilon, n_steps)
            proposed_H = 0.5 * np.dot(r_new, r_new)
            accept = np.random.rand() < np.exp(current_H - proposed_H)

            if accept and np.all((0 <= theta_new) & (theta_new <= 1)):
                theta = theta_new
            chain[i] = theta
        return chain
