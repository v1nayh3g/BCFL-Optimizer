"""
Blockchain forking model for BC-FL.

Implements Eq. (10) of:
    "Energy-Efficient and Latency-Aware Blockchain-Enabled FL for Edge Networks"
"""

import math

import numpy as np


def forking_probability(block_time, mining_rate):
    """Eq. (10): p_fork = 1 - (1/|S_M|) sum_m exp(-(1/lambda) sum_{m' != m} tau_{m,m'}).

    Parameters
    ----------
    block_time : (k, k) array
        Block transmission time between every pair of selected miners
        (diagonal ignored), e.g. ``MinerPool.block_time(miners)``.
    mining_rate : float
        lambda.
    """
    t = np.array(block_time, dtype=float)
    np.fill_diagonal(t, 0.0)
    return 1.0 - np.mean(np.exp(-t.sum(axis=1) / mining_rate))


def forking_multiplier(block_time, mining_rate):
    """A_fork, the number of block-generation attempts a round needs.

    Eq. (10) gives A_fork = 1 / (1 - p_fork); as in the paper's simulation it is
    rounded up to a whole number of attempts.
    """
    return math.ceil(1.0 / (1.0 - forking_probability(block_time, mining_rate)))
