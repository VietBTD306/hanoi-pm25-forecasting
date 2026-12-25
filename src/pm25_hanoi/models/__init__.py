"""Registry các họ mô hình nghiên cứu (Baseline, Machine Learning, Transformer, Chronos)."""

from pm25_hanoi.models.base import BaseForecaster, ForecastOutput
from pm25_hanoi.models.baselines import (
    DynamicHarmonicSARIMAX,
    MovingAverageForecaster,
    NaiveForecaster,
    SeasonalNaiveForecaster,
)
from pm25_hanoi.models.chronos_model import ChronosT5Forecaster
from pm25_hanoi.models.gbdt import CatBoostDirectForecaster, LightGBMDirectForecaster
from pm25_hanoi.models.transformers import ITransformerForecaster, PatchTSTForecaster

MODEL_REGISTRY: dict[str, type[BaseForecaster]] = {
    "naive": NaiveForecaster,
    "moving_average": MovingAverageForecaster,
    "seasonal_naive": SeasonalNaiveForecaster,
    "sarimax": DynamicHarmonicSARIMAX,
    "lightgbm": LightGBMDirectForecaster,
    "catboost": CatBoostDirectForecaster,
    "patchtst": PatchTSTForecaster,
    "itransformer": ITransformerForecaster,
    "chronos": ChronosT5Forecaster,
}

__all__ = [
    "MODEL_REGISTRY",
    "BaseForecaster",
    "CatBoostDirectForecaster",
    "ChronosT5Forecaster",
    "DynamicHarmonicSARIMAX",
    "ForecastOutput",
    "ITransformerForecaster",
    "LightGBMDirectForecaster",
    "MovingAverageForecaster",
    "NaiveForecaster",
    "PatchTSTForecaster",
    "SeasonalNaiveForecaster",
]
