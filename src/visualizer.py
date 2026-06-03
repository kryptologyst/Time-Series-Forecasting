import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional
from loguru import logger


class TSVisualizer:
    @staticmethod
    def plot_forecast(series, forecast, train_len, save_path=None):
        plt.figure(figsize=(12, 5))
        plt.plot(range(len(series)), series, label="Historical", color="steelblue")
        plt.plot(range(train_len, train_len + len(forecast)), forecast, "ro-", label="Forecast", markersize=4)
        plt.axvline(train_len, color="gray", linestyle="--", alpha=0.5)
        plt.xlabel("Time"); plt.ylabel("Value")
        plt.title("Time Series Forecast"); plt.legend()
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
