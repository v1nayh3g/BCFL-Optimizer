"""
Miner model for Blockchain-Enabled Federated Learning.

Implements the per-miner quantities of Eqs. (4), (5) and (7) of:
    "Energy-Efficient and Latency-Aware Blockchain-Enabled FL for Edge Networks"
"""

from dataclasses import dataclass

import numpy as np

from .devices import N0_W_PER_HZ, dbm_to_watt, shannon_rate


@dataclass
class MinerPool:
    """Heterogeneous miners plus the blockchain parameters they share.

    Attributes
    ----------
    verify_time : tau_m^comp = G_m / f_m, seconds to verify one local update.
    verify_power : power drawn while verifying (W); equals eps_m f_m^3, so
        verify_power * verify_time = eps_m G_m f_m^2 as in Eq. (4).
    comm_power : P_m^comm, miner-to-miner transmit power (W).
    link_rate : (M, M) matrix, rate (bit/s) from miner m to miner m'.
    block_bits : w_global, size of a block / global model in bits.
    mining_rate : lambda, block generation rate.
    block_power : P_bg, power drawn while generating a block (W).
    """

    verify_time: np.ndarray
    verify_power: np.ndarray
    comm_power: np.ndarray
    link_rate: np.ndarray
    block_bits: float
    mining_rate: float = 0.2
    block_power: float = 30e-3

    def __post_init__(self):
        m = len(self.verify_time)
        for name in ("verify_time", "verify_power", "comm_power"):
            setattr(self, name, np.broadcast_to(np.asarray(getattr(self, name), dtype=float), (m,)))
        self.link_rate = np.asarray(self.link_rate, dtype=float)
        if self.link_rate.shape != (m, m):
            raise ValueError(f"link_rate must have shape ({m}, {m})")

    @property
    def m(self):
        return len(self.verify_time)

    def block_time(self, miners):
        """tau^comm_{m,m'} for one block between every pair in `miners` (diagonal = 0)."""
        miners = np.asarray(miners)
        t = self.block_bits / self.link_rate[np.ix_(miners, miners)]
        np.fill_diagonal(t, 0.0)
        return t

    @classmethod
    def random(cls, m, seed=None, mining_rate=0.2):
        """Sample miners from the ranges used in the paper's simulation (Table I).

        Miner-to-miner gains follow Rayleigh fading, h ~ 1e-5 * Exp(1).
        """
        rng = np.random.default_rng(seed)
        bandwidth = rng.uniform(170e3, 200e3, m)
        comm_power = dbm_to_watt(rng.uniform(25, 30, m))
        gain = 1e-5 * rng.exponential(1.0, (m, m))
        snr = gain * comm_power[:, None] / (bandwidth[:, None] * N0_W_PER_HZ)
        return cls(
            verify_time=rng.uniform(2e-3, 2.5e-3, m),
            verify_power=rng.uniform(0.3, 0.5, m),
            comm_power=comm_power,
            link_rate=shannon_rate(bandwidth[:, None], snr),
            block_bits=rng.uniform(0.5e6, 1e6),
            mining_rate=mining_rate,
            block_power=rng.uniform(0.5, 1.0),
        )
