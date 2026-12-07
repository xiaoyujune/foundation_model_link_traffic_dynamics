"""Observation-level metrics in the original measurement units."""
import numpy as np
import pandas as pd


def native_errors(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    if actual.shape != predicted.shape or not len(actual) or not np.isfinite([actual, predicted]).all():
        raise ValueError('Invalid native-state scoring arrays')
    error = predicted - actual
    positive = actual > 0
    return dict(rows=len(actual), mape_rows=int(positive.sum()),
                mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error ** 2))),
                mape_percent=float(100 * np.mean(np.abs(error[positive]) / actual[positive])) if positive.any() else None)


def travel_errors(actual, predicted):
    actual, predicted = np.asarray(actual, float).reshape(-1), np.asarray(predicted, float).reshape(-1)
    if actual.shape != predicted.shape or not len(actual) or not (actual > 0).all() or not np.isfinite(predicted).all():
        raise ValueError('Invalid travel-time scoring arrays')
    error = predicted - actual
    return dict(rows=len(actual), mape_percent=float(100 * np.mean(np.abs(error) / (actual + 1e-5))),
                mae_seconds=float(np.abs(error).mean() * 3600),
                rmse_seconds=float(np.sqrt(np.mean(error ** 2)) * 3600),
                nonpositive_predictions=int((predicted <= 0).sum()))


def travel_conditions(times, actual, predicted):
    dates = pd.DatetimeIndex(times)
    peak = (dates.dayofweek < 5) & (((dates.hour >= 7) & (dates.hour < 10)) | ((dates.hour >= 16) & (dates.hour < 19)))
    return {name: travel_errors(np.asarray(actual)[mask], np.asarray(predicted)[mask]) if mask.any() else None
            for name, mask in [('overall', np.ones(len(dates), bool)), ('peak', peak), ('off_peak', ~peak)]}
