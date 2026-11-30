"""
Edge-device model for Blockchain-Enabled Federated Learning.

Implements Eqs. (2), (3) and (8) of:
    "Energy-Efficient and Latency-Aware Blockchain-Enabled FL for Edge Networks"
"""

from dataclasses import dataclass

import numpy as np

N0_W_PER_HZ = 10 ** (-174 / 10 - 3)  # -174 dBm/Hz (Table I)


def shannon_rate(bandwidth, snr):
    """Achievable rate B * log2(1 + SNR) in bit/s (denominator of Eqs. 3, 7, 8)."""
    return np.asarray(bandwidth) * np.log2(1 + np.asarray(snr))


def dbm_to_watt(dbm):
    return 10 ** (np.asarray(dbm) / 10 - 3)


@dataclass
class DevicePool:
    """Heterogeneous edge devices. All array fields have one entry per device.

    Attributes
    ----------
    data_size : D_n, local training samples.
    cycles : C_n, CPU cycles to process one sample.
    capacitance : alpha_n, effective switched capacitance.
    cpu_freq : f_n, Hz.
    model_bits : w_n, size of the local model update in bits.
    ul_rate, ul_power : uplink rate (bit/s) to the associated miner and P_n^up (W).
    dl_rate, dl_power : downlink rate (bit/s) from the associated miner and P^dn (W).
    miner : index of the miner each device is associated with.
    epochs : I_n, local epochs per round (same for all devices).
    """

    data_size: np.ndarray
    cycles: np.ndarray
    capacitance: np.ndarray
    cpu_freq: np.ndarray
    model_bits: np.ndarray
    ul_rate: np.ndarray
    ul_power: np.ndarray
    dl_rate: np.ndarray
    dl_power: np.ndarray
    miner: np.ndarray
    epochs: int = 1

    def __post_init__(self):
        n = len(self.data_size)
        for name in self.__dataclass_fields__:
            if name == "epochs":
                continue
            value = np.broadcast_to(np.asarray(getattr(self, name), dtype=float), (n,))
            if name != "miner" and np.any(value <= 0):
                raise ValueError(f"{name} must be positive")
            setattr(self, name, value)
        self.miner = self.miner.astype(int)

    @property
    def n(self):
        return len(self.data_size)

    def computation_cost(self):
        """Eq. (2): t_comp = I C D / f,  e_comp = alpha I C D f^2."""
        work = self.epochs * self.cycles * self.data_size
        return work / self.cpu_freq, self.capacitance * work * self.cpu_freq**2

    def upload_cost(self):
        """Eq. (3): t_up = w_n / rate,  e_up = P_up t_up."""
        t_up = self.model_bits / self.ul_rate
        return t_up, self.ul_power * t_up

    def download_cost(self, block_bits):
        """Eq. (8): t_dn = w_global / rate,  e_dn = P_dn t_dn."""
        t_dn = block_bits / self.dl_rate
        return t_dn, self.dl_power * t_dn

    @classmethod
    def random(cls, n, num_miners, seed=None, data_size=None, epochs=1):
        """Sample a pool from the ranges used in the paper's simulation (Table I).

        Each miner gets at least one device; the rest are associated uniformly
        at random. Channel power gains follow Rayleigh fading,
        h ~ 2.5e-5 * Exp(1), and SNR = h P / (B N0).
        """
        if n < num_miners:
            raise ValueError("need at least one device per miner")
        rng = np.random.default_rng(seed)
        miner = np.concatenate([np.arange(num_miners), rng.integers(0, num_miners, n - num_miners)])
        rng.shuffle(miner)
        if data_size is None:
            data_size = rng.integers(20, 651, n)
        ul_bw, dl_bw = rng.uniform(170e3, 200e3, (2, n))
        ul_power, dl_power = dbm_to_watt(rng.uniform(20, 30, (2, n)))
        gain = 2.5e-5 * rng.exponential(1.0, n)  # reciprocal channel, used both ways
        return cls(
            data_size=data_size,
            cycles=rng.uniform(2e5, 10e5, n),
            capacitance=rng.uniform(1e-28, 4e-28, n),
            cpu_freq=rng.uniform(1e9, 3e9, n),
            model_bits=rng.uniform(0.5e6, 1e6, n),
            ul_rate=shannon_rate(ul_bw, gain * ul_power / (ul_bw * N0_W_PER_HZ)),
            ul_power=ul_power,
            dl_rate=shannon_rate(dl_bw, gain * dl_power / (dl_bw * N0_W_PER_HZ)),
            dl_power=dl_power,
            miner=miner,
            epochs=epochs,
        )
