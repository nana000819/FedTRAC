"""
Data normalization module.

Supported normalizer types:
- OccupancyNormalizer: divide by pile count (for occupancy target)
- StandardizationNormalizer: StandardScaler standardization (for duration/volume targets)
- IdentityNormalizer: no transformation (for other targets)
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler


@dataclass
class NormalizerState:
    """Normalizer state container."""
    scaler: Optional[StandardScaler] = None
    scale_map: Optional[Dict[str, float]] = None
    target: str = "occupancy"


@dataclass
class NormalizedDataset:
    """Holds all data splits after normalization."""
    client_train: Dict[str, Tuple[np.ndarray, np.ndarray]]
    client_val: Dict[str, Tuple[np.ndarray, np.ndarray]]
    client_test: Dict[str, Tuple[np.ndarray, np.ndarray]]
    baseline_x: np.ndarray
    baseline_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    normalizer: "BaseNormalizer"

    def get_scaler(self) -> Optional[StandardScaler]:
        """Return the underlying scaler for inverse transforms."""
        return self.normalizer.state.scaler


class BaseNormalizer(ABC):
    """Abstract base class for all normalizers."""

    def __init__(self, state: NormalizerState):
        self.state = state

    @abstractmethod
    def transform_xy(
        self, x: np.ndarray, y: np.ndarray, client_id: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Transform a single (x, y) sample pair."""
        pass

    def transform_dict(self, data_dict: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Transform a dict of client data in bulk."""
        out = {}
        for client_id, (x, y) in (data_dict or {}).items():
            out[str(client_id)] = self.transform_xy(x, y, str(client_id))
        return out

    def transform_arrays(
        self, x: np.ndarray, y: np.ndarray, ids: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Transform array-form data row-by-row using per-client IDs."""
        x = np.asarray(x, dtype=float).copy()
        y = np.asarray(y, dtype=float).copy()
        for idx, client_id in enumerate(ids):
            x[idx], y[idx] = self.transform_xy(x[idx], y[idx], str(client_id))
        return x, y

    def inverse_transform_y(self, y: np.ndarray) -> np.ndarray:
        """Invert the y transform (for de-normalizing predictions)."""
        if self.state.scaler is not None:
            if y.size == 0:
                return y
            return self.state.scaler.inverse_transform(y.reshape(-1, 1)).reshape(y.shape)
        return y


class OccupancyNormalizer(BaseNormalizer):
    """Divide by pile count (used for occupancy target)."""

    def __init__(self, state: NormalizerState):
        super().__init__(state)
        if not self.state.scale_map:
            raise ValueError("scale_map is required for OccupancyNormalizer")
        self.missed = []

    def transform_xy(
        self, x: np.ndarray, y: np.ndarray, client_id: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        piles = self.state.scale_map.get(str(client_id) if client_id else "")
        if piles is None or piles <= 0:
            if client_id:
                self.missed.append(str(client_id))
            piles = 1
        return np.asarray(x, dtype=float) / piles, np.asarray(y, dtype=float) / piles

    def get_missed_clients(self) -> List[str]:
        """Return the list of client IDs for which no pile count was found."""
        return self.missed


class StandardizationNormalizer(BaseNormalizer):
    """StandardScaler standardization (used for duration/volume targets)."""

    def __init__(self, state: NormalizerState):
        super().__init__(state)
        if self.state.scaler is None:
            raise ValueError("scaler is required for StandardizationNormalizer")

    def transform_xy(
        self, x: np.ndarray, y: np.ndarray, client_id: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        x_shape = x.shape
        y_shape = y.shape

        if x.size == 0:
            x_std = x.copy()
        else:
            x_std = self.state.scaler.transform(x.reshape(-1, 1)).reshape(x_shape)

        if y.size == 0:
            y_std = y.copy()
        else:
            y_std = self.state.scaler.transform(y.reshape(-1, 1)).reshape(y_shape)
            # Clip extreme values to prevent numerical issues
            y_std = np.clip(y_std, -5.0, 5.0)

        return x_std, y_std


class IdentityNormalizer(BaseNormalizer):
    """No-op normalizer (used for other targets)."""

    def transform_xy(
        self, x: np.ndarray, y: np.ndarray, client_id: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def fit_standard_scaler(client_data_train: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> StandardScaler:
    """
    Fit a StandardScaler on y values from all client training data.

    Notes:
    - Only y values are used for fitting (output targets).
    - NaN/inf values are filtered before fitting.
    - scale_ is lower-bounded by epsilon to avoid division by zero.
    """
    values = []
    for _, (_, y) in (client_data_train or {}).items():
        y = np.asarray(y, dtype=float)
        if y.size > 0:
            values.append(y.reshape(-1, 1))

    if not values:
        raise ValueError("No training targets found to fit StandardScaler.")

    all_train_y = np.vstack(values)

    if np.isnan(all_train_y).any() or np.isinf(all_train_y).any():
        all_train_y = np.where(np.isinf(all_train_y), np.nan, all_train_y)
        all_train_y = all_train_y[~np.isnan(all_train_y)]

    scaler = StandardScaler()
    scaler.fit(all_train_y)

    # Guard against zero scale_ (critical for duration/volume targets)
    epsilon = 1e-8
    scaler.scale_ = np.maximum(scaler.scale_, epsilon)

    return scaler


def _build_scale_map(
    station_detail: Dict, region_id: Optional[str], granularity: str, pile_counts: Optional[Dict]
) -> Dict[str, float]:
    """Extract scale_map for OccupancyNormalizer."""
    if granularity == "station":
        scale_map = station_detail.get(str(region_id), {}) or station_detail.get(region_id, {})
        if not scale_map:
            raise ValueError(f"Region {region_id} has no stations defined in station_detail.")
    else:  # region-level
        if not pile_counts:
            raise ValueError("pile_counts is required when granularity='region'")
        scale_map = {str(k): int(v) for k, v in pile_counts.items()}

    return scale_map


def normalize_dataset(
    client_data_train: Dict[str, Tuple[np.ndarray, np.ndarray]],
    baseline_X: np.ndarray,
    baseline_y: np.ndarray,
    baseline_stations: np.ndarray,
    test_data: Tuple[np.ndarray, np.ndarray],
    test_stations: np.ndarray,
    client_data_val: Dict[str, Tuple[np.ndarray, np.ndarray]],
    client_data_test: Dict[str, Tuple[np.ndarray, np.ndarray]],
    target: str = "occupancy",
    station_detail: Optional[Dict] = None,
    region_id: Optional[str] = None,
    granularity: str = "station",
    pile_counts: Optional[Dict] = None,
) -> NormalizedDataset:
    """
    Unified normalization interface.

    Args:
        client_data_train: {client_id: (X, y)} training data per client
        baseline_X, baseline_y: baseline set data (may be empty arrays)
        baseline_stations: client IDs corresponding to baseline rows
        test_data: (test_X, test_y)
        test_stations: client IDs corresponding to test rows
        client_data_val: {client_id: (X, y)} validation data per client
        client_data_test: {client_id: (X, y)} test data per client
        target: target type ('occupancy', 'duration', 'volume', etc.)
        station_detail: {region_id: {station_id: pile_count}}
        region_id: region ID (used for occupancy scale_map lookup)
        granularity: 'station' or 'region'
        pile_counts: {region_id: pile_count}

    Returns:
        NormalizedDataset with all splits transformed and the normalizer instance.
    """
    target = str(target or "").strip().lower()

    # Select the appropriate normalizer
    if target == "occupancy":
        scale_map = _build_scale_map(station_detail, region_id, granularity, pile_counts)
        state = NormalizerState(scale_map=scale_map, target=target)
        normalizer = OccupancyNormalizer(state)

    elif target in {"duration", "volume"}:
        scaler = fit_standard_scaler(client_data_train)
        state = NormalizerState(scaler=scaler, target=target)
        normalizer = StandardizationNormalizer(state)

    else:
        state = NormalizerState(target=target)
        normalizer = IdentityNormalizer(state)

    # Apply transform to all splits
    train = normalizer.transform_dict(client_data_train)
    val = normalizer.transform_dict(client_data_val)
    client_test_dict = normalizer.transform_dict(client_data_test)

    test_x, test_y = test_data
    test_x, test_y = normalizer.transform_arrays(test_x, test_y, test_stations)

    baseline_x, baseline_y = normalizer.transform_arrays(baseline_X, baseline_y, baseline_stations)

    if isinstance(normalizer, OccupancyNormalizer):
        missed = normalizer.get_missed_clients()
        if missed:
            label = "stations" if granularity == "station" else "regions"
            suffix = " ..." if len(missed) > 10 else ""
            print(f"[Sanity] pile count not found for {label}: {missed[:10]}{suffix}")

    return NormalizedDataset(
        client_train=train,
        client_val=val,
        client_test=client_test_dict,
        baseline_x=baseline_x,
        baseline_y=baseline_y,
        test_x=test_x,
        test_y=test_y,
        normalizer=normalizer,
    )
