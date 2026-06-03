import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import TimeSeriesTool


class TestTimeSeries:
    def test_arima(self):
        tool = TimeSeriesTool()
        series = tool.generate_sample_data(100)
        tool.fit_arima(series)
        fc = tool.forecast(5)
        assert len(fc) == 5

    def test_ets(self):
        tool = TimeSeriesTool()
        series = tool.generate_sample_data(100)
        tool.fit_ets(series)
        fc = tool.forecast(5)
        assert len(fc) == 5
