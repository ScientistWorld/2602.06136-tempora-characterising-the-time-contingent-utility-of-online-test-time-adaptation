"""
Tempora: Time-Contingent Utility Metrics for Test-Time Adaptation

Implements three utility metrics:
1. Discrete Utility - asynchronous streams with hard deadlines
2. Continuous Utility - interactive settings with latency penalties
3. Amortised Utility - budget-constrained deployments
"""

import numpy as np


class DiscreteUtility:
    """
    Discrete utility for asynchronous streams with hard deadlines.
    Models batches arriving at fixed intervals; slow methods skip batches.

    U_discrete = (|P|/N) * mean_accuracy_served
    where P is the set of served batch indices.
    """

    def __init__(self, rho, lambda_baseline, N, delta_batch):
        """
        Args:
            rho: Pipeline utilisation factor (lambda_baseline / gamma).
                 rho=1.0 means gamma = lambda_baseline (fully saturated).
                 rho < 1.0 gives headroom for adaptation.
            lambda_baseline: Standard inference latency (ms).
            N: Total number of batches in the stream.
            delta_batch: List/array of per-batch processing latencies (ms).
        """
        self.rho = rho
        self.lambda_baseline = lambda_baseline
        self.gamma = lambda_baseline / rho  # Inter-arrival time
        self.N = N
        self.delta_batch = np.array(delta_batch)

    def compute(self):
        """
        Compute discrete utility and decomposition.

        Returns:
            dict with keys:
                - U_discrete: overall discrete utility
                - alpha (availability): fraction of batches served
                - num_served: number of batches served
                - a_served: mean accuracy of served batches
                - served_indices: list of served batch indices
        """
        N = self.N
        gamma = self.gamma

        # Simulate the buffered discrete protocol
        # Batch arrival times: t_i = (i-1) * gamma
        # Each processing event j starts at s_j, finishes at f_j
        # s_1 = 0, f_1 = delta_1
        # s_{j+1} = max(f_j, t_{p_{j+1}}) where p_{j+1} = max(p_j + 1, floor(f_j/gamma) + 1)
        # f_{j+1} = s_{j+1} + delta_{p_{j+1}}

        served_indices = []
        p_prev = 0  # Last batch index served
        f_prev = 0.0  # Last finish time

        for j in range(1, N + 1):
            # Batch index served at event j
            if j == 1:
                p_j = 1
            else:
                p_j = max(p_prev + 1, int(f_prev // gamma) + 1)

            if p_j > N:
                break

            # Start time of this event
            s_j = max(f_prev, (p_j - 1) * gamma)

            # Finish time
            delta_pj = self.delta_batch[p_j - 1]  # 0-indexed
            f_j = s_j + delta_pj

            served_indices.append(p_j)
            p_prev = p_j
            f_prev = f_j

        served_indices = np.array(served_indices)
        num_served = len(served_indices)
        alpha = num_served / N

        return {
            'U_discrete': alpha,  # Placeholder - actual accuracy computed separately
            'alpha': alpha,
            'num_served': num_served,
            'served_indices': served_indices,
        }

    @staticmethod
    def compute_from_results(served_indices, accuracies, N):
        """
        Compute discrete utility given served indices and accuracies.

        Args:
            served_indices: Array of served batch indices
            accuracies: Array of accuracies for each batch
            N: Total number of batches

        Returns:
            dict with U_discrete, alpha, a_served, num_served
        """
        num_served = len(served_indices)
        alpha = num_served / N
        a_served = accuracies[served_indices - 1].mean() if num_served > 0 else 0.0
        U_discrete = alpha * a_served

        return {
            'U_discrete': U_discrete,
            'alpha': alpha,
            'num_served': num_served,
            'a_served': a_served,
        }


class ContinuousUtility:
    """
    Continuous utility for interactive settings where prediction value decays with latency.
    Models a greedy user who submits the next batch upon receiving the prediction.

    U_continuous = (1/N) * sum(a_i * kappa_i)
    where kappa_i = (1 + d_i / (T - lambda))^-1 is a hyperbolic decay factor.
    """

    def __init__(self, T, lambda_baseline, N, delta_batch,
                 e_batch=None, l_batch=None):
        """
        Args:
            T: HCI threshold (ms) - value halves when wait time reaches T
            lambda_baseline: Standard inference latency (ms)
            N: Total number of batches
            delta_batch: List/array of per-batch processing latencies (ms).
                       delta[i] = e_i + l_i where:
                       - e_i = intrinsic overhead (pickup to prediction emission)
                       - l_i = extrinsic overhead (prediction to next pickup)
        """
        self.T = T
        self.lambda_baseline = lambda_baseline
        self.N = N
        self.delta_batch = np.array(delta_batch)
        self.e_batch = None if e_batch is None else np.array(e_batch)
        self.l_batch = None if l_batch is None else np.array(l_batch)

    def compute(self, accuracies):
        """
        Compute continuous utility and decomposition.

        Args:
            accuracies: Array of accuracies for each batch (length N)

        Returns:
            dict with keys:
                - U_continuous: overall continuous utility
                - a (mean accuracy)
                - kappa (mean responsiveness/decay factor)
                - cov (accuracy-responsiveness alignment)
                - kappa_i: per-batch decay factors
                - d_i: per-batch effective delays
        """
        N = self.N
        T = self.T
        lambda_baseline = self.lambda_baseline
        accuracies = np.array(accuracies)
        if self.e_batch is None or self.l_batch is None:
            # Backward-compatible fallback for legacy artifacts that only stored
            # total latency. New runs pass measured intrinsic/extrinsic timing.
            e_batch = np.minimum(self.delta_batch, lambda_baseline)
            l_batch = np.maximum(self.delta_batch - e_batch, 0.0)
        else:
            e_batch = self.e_batch
            l_batch = self.l_batch

        kappa_i = np.zeros(N)
        d_i = np.zeros(N)

        for i in range(N):
            l_prev = 0.0 if i == 0 else l_batch[i - 1]
            w_i = l_prev + e_batch[i]
            d_i[i] = max(0.0, w_i - lambda_baseline)

            # Decay factor
            if T > lambda_baseline:
                kappa_i[i] = 1.0 / (1.0 + d_i[i] / (T - lambda_baseline))
            else:
                kappa_i[i] = 0.0

        # Continuous utility
        U_continuous = np.mean(accuracies * kappa_i)
        a_bar = np.mean(accuracies)
        kappa_bar = np.mean(kappa_i)

        # Covariance term (alignment)
        if N > 1:
            cov = np.mean((accuracies - a_bar) * (kappa_i - kappa_bar))
        else:
            cov = 0.0

        return {
            'U_continuous': U_continuous,
            'a': a_bar,
            'kappa': kappa_bar,
            'cov': cov,
            'kappa_i': kappa_i,
            'd_i': d_i,
        }


class AmortisedUtility:
    """
    Amortised utility for budget-constrained deployments.
    Total adaptation overhead budget B; after budget exhausted, model freezes.

    U_amortised = beta * a_adapt + (1 - beta) * a_frozen
    where beta = m/N (m = number of batches adapted before budget exhaustion)
    """

    def __init__(self, B, lambda_baseline, N, delta_batch):
        """
        Args:
            B: Overhead budget (seconds)
            lambda_baseline: Standard inference latency (ms)
            N: Total number of batches
            delta_batch: List/array of per-batch processing latencies (ms)
        """
        self.B = B * 1000.0  # Convert to ms
        self.lambda_baseline = lambda_baseline
        self.N = N
        self.delta_batch = np.array(delta_batch)

    def compute(self, accuracies, frozen_accuracies=None):
        """
        Compute amortised utility and decomposition.

        Args:
            accuracies: Array of accuracies during online adaptation (length N)
            frozen_accuracies: Optional array from a second pass where the
                model state at the budget cutoff is frozen and remaining
                batches are evaluated without further adaptation.

        Returns:
            dict with keys:
                - U_amortised: overall amortised utility
                - beta: fraction of batches adapted
                - a_adapt: mean accuracy during adaptation phase
                - a_frozen: mean accuracy during frozen phase
                - m: cutoff batch index (budget exhaustion point)
        """
        B = self.B
        lambda_baseline = self.lambda_baseline
        N = self.N
        delta_batch = self.delta_batch
        accuracies = np.array(accuracies)

        # Adaptation overhead per batch: c_i = delta_i - lambda
        c_i = delta_batch - lambda_baseline
        c_i = np.maximum(c_i, 0.0)  # Non-negative overhead

        # Find cutoff m: max j where sum(c_1..c_j) <= B. searchsorted(...,
        # side='right') gives m=0 when the first batch already exceeds B.
        cumulative_c = np.cumsum(c_i)
        m = np.searchsorted(cumulative_c, B, side='right')
        m = min(m, N)  # Cap at N

        beta = m / N

        if m > 0:
            a_adapt = accuracies[:m].mean()
        else:
            a_adapt = 0.0

        if m < N:
            frozen_source = accuracies if frozen_accuracies is None else np.array(frozen_accuracies)
            a_frozen = frozen_source[m:].mean()
        else:
            a_frozen = a_adapt  # No frozen phase

        U_amortised = beta * a_adapt + (1 - beta) * a_frozen

        return {
            'U_amortised': U_amortised,
            'beta': beta,
            'a_adapt': a_adapt,
            'a_frozen': a_frozen,
            'm': m,
        }
