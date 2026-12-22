"""Build fixed-length windows within each engine trajectory."""
import numpy as np

from cpe727.preprocessing.entities import FloatArray, Standardizer, WindowArray, WindowedData


def make_windows(
    data: FloatArray,
    standardizer: Standardizer,
    length: int,
    targets: FloatArray | None = None,
    cap: int | None = 125,
) -> WindowedData:
    """Build temporal windows without crossing engine boundaries.

    Args:
        data: C-MAPSS rows with engine ID, cycle, and features.
        standardizer: Standardizer fitted on training data.
        length: Number of cycles per window.
        targets: Optional final RUL per engine, ordered by ascending engine ID.
            If omitted, generate a training target for every cycle.
        cap: Maximum training RUL, or None for no cap. Supplied targets
            are never capped.

    Returns:
        Windows, aligned RUL targets, and engine IDs. Short windows are
        left-padded with the first observation.

    Raises:
        ValueError: If length or cap is invalid, or target count mismatches engines.
    """
    if length < 1 or (cap is not None and cap < 1):
        raise ValueError("Window length and cap must be positive.")

    units = np.unique(data[:, 0])
    if targets is not None and len(targets) != len(units):
        raise ValueError("Target count does not match the number of engines.")

    windows: list[WindowArray] = []
    values: list[float] = []
    engine_ids: list[int] = []
    
    for index, unit in enumerate(units):
        rows = data[data[:, 0] == unit]
        rows = rows[np.argsort(rows[:, 1])]
        features = standardizer.transform_rows(rows).astype(np.float32)
        ends = range(len(rows)) if targets is None else (len(rows) - 1,)
        for end in ends:
            segment = features[max(0, end - length + 1):end + 1]
            if len(segment) < length:
                segment = np.pad(segment, ((length - len(segment), 0), (0, 0)), mode="edge")
            if targets is None:
                remaining = float(rows[-1, 1] - rows[end, 1])
                target = min(remaining, cap) if cap is not None else remaining
            else:
                target = float(targets[index])
            windows.append(segment)
            values.append(target)
            engine_ids.append(int(unit))

    return WindowedData(
        windows=np.asarray(windows, dtype=np.float32),
        targets=np.asarray(values, dtype=np.float32),
        engine_ids=np.asarray(engine_ids, dtype=np.int64),
    )
