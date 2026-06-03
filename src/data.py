import numpy as np
from loguru import logger

def generate_time_series(n=200):
    t = np.arange(n)
    trend = 0.05 * t
    seasonal = 10 * np.sin(2 * np.pi * t / 50)
    noise = np.random.default_rng(42).normal(0, 2, n)
    series = trend + seasonal + noise
    logger.info(f"Generated time series: {n} points")
    return series, t
