"""
bayesian_ab.py
--------------
Reusable Beta-Binomial Bayesian A/B testing functions.

Built for the payment-recovery-ab-test project but designed to be
general-purpose for any binary outcome experiment (conversion, recovery,
click-through, etc.).

Usage
-----
    from src.bayesian_ab import BayesianABTest

    test = BayesianABTest(prior_alpha=5.13, prior_beta=4.87)
    test.update(control_successes=1493, control_trials=3186,
                treatment_successes=1652, treatment_trials=3169)
    test.summary()
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class PriorConfig:
    """
    Beta distribution prior for a binary outcome rate.

    Parameters
    ----------
    alpha : float
        Prior alpha (pseudo-successes). Must be > 0.
    beta : float
        Prior beta (pseudo-failures). Must be > 0.

    Notes
    -----
    Strength (alpha + beta) reflects confidence in the prior.
    A strength of 10 is weakly informative; 100+ is strongly informative.
    """
    alpha: float
    beta: float

    def __post_init__(self):
        if self.alpha <= 0 or self.beta <= 0:
            raise ValueError("Prior alpha and beta must both be > 0.")

    @classmethod
    def from_mean_and_strength(cls, mean: float, strength: float) -> "PriorConfig":
        """
        Construct a Beta prior from a mean rate and a strength (sample size equivalent).

        Parameters
        ----------
        mean : float
            Prior belief about the true rate (e.g. 0.513 for 51.3%).
        strength : float
            Equivalent number of prior observations. Higher = stronger prior.

        Returns
        -------
        PriorConfig
        """
        if not 0 < mean < 1:
            raise ValueError("mean must be between 0 and 1 (exclusive).")
        if strength <= 0:
            raise ValueError("strength must be > 0.")
        return cls(alpha=mean * strength, beta=(1 - mean) * strength)

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def std(self) -> float:
        a, b = self.alpha, self.beta
        return np.sqrt((a * b) / ((a + b) ** 2 * (a + b + 1)))

    @property
    def strength(self) -> float:
        return self.alpha + self.beta


@dataclass
class ArmResult:
    """
    Posterior summary for a single experiment arm (control or treatment).

    Parameters
    ----------
    name : str
        Label for the arm (e.g. 'Control', 'Treatment').
    successes : int
        Observed successes in the experiment.
    trials : int
        Total observations in the experiment.
    prior : PriorConfig
        Prior distribution used for this arm.
    """
    name: str
    successes: int
    trials: int
    prior: PriorConfig

    @property
    def posterior_alpha(self) -> float:
        return self.prior.alpha + self.successes

    @property
    def posterior_beta(self) -> float:
        return self.prior.beta + (self.trials - self.successes)

    @property
    def posterior_mean(self) -> float:
        return self.posterior_alpha / (self.posterior_alpha + self.posterior_beta)

    @property
    def observed_rate(self) -> float:
        return self.successes / self.trials if self.trials > 0 else 0.0

    def credible_interval(self, credibility: float = 0.90) -> tuple[float, float]:
        """
        Compute the highest-density credible interval for the posterior mean.

        Parameters
        ----------
        credibility : float
            Width of the interval (default 0.90 for 90% CI).

        Returns
        -------
        tuple[float, float]
            Lower and upper bounds of the credible interval.
        """
        from scipy.stats import beta as beta_dist
        tail = (1 - credibility) / 2
        lower = beta_dist.ppf(tail, self.posterior_alpha, self.posterior_beta)
        upper = beta_dist.ppf(1 - tail, self.posterior_alpha, self.posterior_beta)
        return lower, upper


@dataclass
class ABTestResult:
    """
    Full result of a Bayesian A/B test comparison.

    Attributes
    ----------
    control : ArmResult
    treatment : ArmResult
    p_treatment_wins : float
        P(treatment > control) estimated via Monte Carlo.
    expected_lift : float
        Posterior mean of treatment minus posterior mean of control.
    lift_ci : tuple[float, float]
        Credible interval on the lift (treatment - control).
    n_samples : int
        Number of Monte Carlo samples used.
    credibility : float
        Width of the credible intervals reported.
    """
    control: ArmResult
    treatment: ArmResult
    p_treatment_wins: float
    expected_lift: float
    lift_ci: tuple[float, float]
    n_samples: int
    credibility: float

    def summary(self) -> None:
        """Print a formatted summary of the A/B test results."""
        ci_lo, ci_hi = self.lift_ci
        ctrl_ci      = self.control.credible_interval(self.credibility)
        trt_ci       = self.treatment.credible_interval(self.credibility)
        pct          = int(self.credibility * 100)

        print("=" * 62)
        print("BAYESIAN A/B TEST RESULTS")
        print("=" * 62)
        print()
        print(f"{'Arm':<14} {'Trials':>8} {'Successes':>10} {'Obs. Rate':>10} "
              f"{'Post. Mean':>11} {f'{pct}% CI':>20}")
        print("-" * 78)
        for arm, ci in [(self.control, ctrl_ci), (self.treatment, trt_ci)]:
            print(f"{arm.name:<14} {arm.trials:>8,} {arm.successes:>10,} "
                  f"{arm.observed_rate:>10.1%} {arm.posterior_mean:>11.1%} "
                  f"  [{ci[0]:.1%}, {ci[1]:.1%}]")
        print()
        print(f"P(Treatment > Control):  {self.p_treatment_wins:.1%}")
        print(f"Expected lift:           +{self.expected_lift:.1%}")
        print(f"{pct}% CI on lift:         [{ci_lo:.1%}, {ci_hi:.1%}]")
        print()
        if self.p_treatment_wins >= 0.99:
            verdict = "Strong evidence favoring Treatment B."
        elif self.p_treatment_wins >= 0.95:
            verdict = "Moderate evidence favoring Treatment B."
        elif self.p_treatment_wins >= 0.80:
            verdict = "Weak evidence favoring Treatment B — consider more data."
        else:
            verdict = "Insufficient evidence to prefer Treatment B over Control."
        print(f"Verdict: {verdict}")


# ── Core functions ────────────────────────────────────────────────────────────

def make_prior(mean: float, strength: float) -> PriorConfig:
    """
    Convenience wrapper to create a Beta prior from a mean rate and strength.

    Parameters
    ----------
    mean : float
        Prior belief about the baseline rate (e.g. 0.513).
    strength : float
        Equivalent number of prior observations (e.g. 10 = weakly informative).

    Returns
    -------
    PriorConfig
    """
    return PriorConfig.from_mean_and_strength(mean, strength)


def prob_treatment_wins(
    alpha_control: float,
    beta_control: float,
    alpha_treatment: float,
    beta_treatment: float,
    n_samples: int = 1_000_000,
    cap: float = 0.999,
) -> float:
    """
    Estimate P(treatment > control) via Monte Carlo sampling.

    Parameters
    ----------
    alpha_control, beta_control : float
        Posterior parameters for the control arm.
    alpha_treatment, beta_treatment : float
        Posterior parameters for the treatment arm.
    n_samples : int
        Number of Monte Carlo samples (default 1,000,000).
    cap : float
        Maximum value to return — avoids reporting literal 1.0 as a
        Monte Carlo artifact (default 0.999).

    Returns
    -------
    float
        Estimated probability that treatment rate > control rate.
    """
    rng         = np.random.default_rng(seed=42)
    samples_a   = rng.beta(alpha_control, beta_control, n_samples)
    samples_b   = rng.beta(alpha_treatment, beta_treatment, n_samples)
    return min(float((samples_b > samples_a).mean()), cap)


def lift_credible_interval(
    alpha_control: float,
    beta_control: float,
    alpha_treatment: float,
    beta_treatment: float,
    credibility: float = 0.90,
    n_samples: int = 1_000_000,
) -> tuple[float, float]:
    """
    Compute a Monte Carlo credible interval on the lift (treatment - control).

    Parameters
    ----------
    alpha_control, beta_control : float
        Posterior parameters for the control arm.
    alpha_treatment, beta_treatment : float
        Posterior parameters for the treatment arm.
    credibility : float
        Width of the credible interval (default 0.90).
    n_samples : int
        Number of Monte Carlo samples (default 1,000,000).

    Returns
    -------
    tuple[float, float]
        Lower and upper bounds of the credible interval on lift.
    """
    rng       = np.random.default_rng(seed=42)
    samples_a = rng.beta(alpha_control, beta_control, n_samples)
    samples_b = rng.beta(alpha_treatment, beta_treatment, n_samples)
    lift      = samples_b - samples_a
    tail      = (1 - credibility) / 2
    return float(np.percentile(lift, tail * 100)), float(np.percentile(lift, (1 - tail) * 100))


# ── Main class ────────────────────────────────────────────────────────────────

class BayesianABTest:
    """
    Beta-Binomial Bayesian A/B test for binary outcomes.

    Uses conjugate Beta priors so posteriors are available analytically.
    P(treatment > control) and lift credible intervals are estimated
    via Monte Carlo.

    Parameters
    ----------
    prior_alpha : float
        Alpha parameter of the shared Beta prior.
    prior_beta : float
        Beta parameter of the shared Beta prior.
    credibility : float
        Width of reported credible intervals (default 0.90).
    n_samples : int
        Monte Carlo samples for probability and CI estimation (default 1,000,000).

    Examples
    --------
    >>> test = BayesianABTest(prior_alpha=5.13, prior_beta=4.87)
    >>> test.update(control_successes=1493, control_trials=3186,
    ...             treatment_successes=1652, treatment_trials=3169)
    >>> test.summary()
    """

    def __init__(
        self,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        credibility: float = 0.90,
        n_samples: int = 1_000_000,
    ):
        self.prior        = PriorConfig(alpha=prior_alpha, beta=prior_beta)
        self.credibility  = credibility
        self.n_samples    = n_samples
        self._result: Optional[ABTestResult] = None

    @classmethod
    def from_baseline(
        cls,
        baseline_rate: float,
        prior_strength: float = 10,
        credibility: float = 0.90,
        n_samples: int = 1_000_000,
    ) -> "BayesianABTest":
        """
        Instantiate from a known baseline rate instead of raw alpha/beta.

        Parameters
        ----------
        baseline_rate : float
            Historical conversion/recovery rate (e.g. 0.513).
        prior_strength : float
            Equivalent number of prior observations (default 10).
        """
        prior = make_prior(baseline_rate, prior_strength)
        return cls(
            prior_alpha=prior.alpha,
            prior_beta=prior.beta,
            credibility=credibility,
            n_samples=n_samples,
        )

    def update(
        self,
        control_successes: int,
        control_trials: int,
        treatment_successes: int,
        treatment_trials: int,
        control_name: str = "Control (A)",
        treatment_name: str = "Treatment (B)",
    ) -> "BayesianABTest":
        """
        Update posteriors with observed experiment data and compute results.

        Parameters
        ----------
        control_successes : int
            Number of successes observed in the control arm.
        control_trials : int
            Total observations in the control arm.
        treatment_successes : int
            Number of successes observed in the treatment arm.
        treatment_trials : int
            Total observations in the treatment arm.
        control_name : str
            Display label for the control arm.
        treatment_name : str
            Display label for the treatment arm.

        Returns
        -------
        BayesianABTest
            Returns self for method chaining.
        """
        control   = ArmResult(control_name, control_successes, control_trials, self.prior)
        treatment = ArmResult(treatment_name, treatment_successes, treatment_trials, self.prior)

        p_wins = prob_treatment_wins(
            control.posterior_alpha, control.posterior_beta,
            treatment.posterior_alpha, treatment.posterior_beta,
            n_samples=self.n_samples,
        )

        ci = lift_credible_interval(
            control.posterior_alpha, control.posterior_beta,
            treatment.posterior_alpha, treatment.posterior_beta,
            credibility=self.credibility,
            n_samples=self.n_samples,
        )

        self._result = ABTestResult(
            control=control,
            treatment=treatment,
            p_treatment_wins=p_wins,
            expected_lift=treatment.posterior_mean - control.posterior_mean,
            lift_ci=ci,
            n_samples=self.n_samples,
            credibility=self.credibility,
        )
        return self

    @property
    def result(self) -> ABTestResult:
        if self._result is None:
            raise RuntimeError("No data yet — call .update() first.")
        return self._result

    def summary(self) -> None:
        """Print a formatted summary of results."""
        self.result.summary()

    def prob_treatment_wins(self) -> float:
        """Return P(treatment > control)."""
        return self.result.p_treatment_wins

    def expected_lift(self) -> float:
        """Return expected lift (treatment posterior mean - control posterior mean)."""
        return self.result.expected_lift

    def lift_ci(self) -> tuple[float, float]:
        """Return the credible interval on lift."""
        return self.result.lift_ci