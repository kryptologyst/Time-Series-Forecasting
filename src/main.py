import typer
import sys
from loguru import logger

from .config import settings
from .data import generate_time_series
from .model import TimeSeriesTool
from .visualizer import TSVisualizer

app = typer.Typer(help="Time Series Forecasting CLI")
logger.remove()
logger.add(sys.stderr, level=settings.log_level)


@app.command()
def forecast(
    method: str = typer.Option("arima", help="Method: arima, ets"),
    steps: int = typer.Option(20, help="Forecast steps"),
):
    logger.info(f"Forecasting with {method} ({steps} steps)...")
    series, _ = generate_time_series(200)
    train = series[:180]
    tool = TimeSeriesTool()
    if method == "arima":
        tool.fit_arima(train)
    else:
        tool.fit_ets(train)
    fc = tool.forecast(steps)
    logger.info(f"Forecast: {fc[:5].tolist()}...")
    TSVisualizer.plot_forecast(series, fc, 180, save_path=settings.plots_dir / "forecast.png")
    logger.success("Done!")


if __name__ == "__main__":
    app()
