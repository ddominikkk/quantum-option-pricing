"""Black-Scholes closed form prices and Greeks for EU options.

d1 = [ln(S0/K) + (r + sigma^2/2) T] / (sigma sqrt(T))
d2 = d1 - sigma sqrt(T)
C = S0 N(d1) - K e^{-rT} N(d2)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.special import ndtr


@dataclass(frozen=True)
class BSParameters:
    """Input variables for Black-Scholes.

    Variables:
        s0: spot price of share today.
        strike: strike price (K).
        rate: continuous compounding risk free rate (r).
        sigma: annualised volatility.
        maturity: time to expiry (T years).
    """

    s0: float
    strike: float
    rate: float
    sigma: float
    maturity: float

    def __post_init__(self) -> None:
        if self.s0 <= 0 or self.strike <= 0:
            raise ValueError(
                "s0 and strike must be +ve"
            )  # ln(S0/K), if either S0 or K is zero or lower its undefined
        if self.sigma <= 0 or self.maturity <= 0:
            raise ValueError(
                "sigma and maturity must be +ve"
            )  # sigma*sqrt(T) is in d1 formula, neither may be zero or lower

    @property
    def discount(self) -> float:
        """Discount factor e^{-rT}."""
        return math.exp(-self.rate * self.maturity)
