"""Analytical capture control for a sech wavepacket."""

import numpy as np


def gdesign(u, tau, kappa):
    """Control que absorbe sech((t-t0)/tau) con la cota kappa_u/kappa."""
    T = np.tanh(u)
    den = kappa / 2 - (1 - T) / (2 * tau)
    return np.sqrt((1 - T) / (2 * tau)) * (T / tau + kappa / 2) / np.sqrt(den)
