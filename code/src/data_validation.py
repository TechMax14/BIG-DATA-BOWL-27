"""Small integrity and parity checks shared by the pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd


def require_unique_keys(data: pd.DataFrame, keys: list[str], label: str) -> None:
    """Reject incomplete or duplicated join keys; never silently deduplicate."""
    if data[keys].isna().any(axis=None):
        raise ValueError(f"{label}: missing values in key columns {keys}")
    duplicates = int(data.duplicated(keys).sum())
    if duplicates:
        raise ValueError(f"{label}: {duplicates} duplicate keys for {keys}")


def normalize_binary(values: pd.Series, label: str) -> pd.Series:
    """Normalize observed true/false and 1/0; leave missing labels missing."""
    text = values.astype("string").str.strip().str.lower()
    binary = text.map({"true": 1, "false": 0, "1": 1, "0": 0})
    invalid = text.notna() & binary.isna()
    if invalid.any():
        examples = text.loc[invalid].unique().tolist()[:5]
        raise ValueError(f"{label}: unrecognized binary labels {examples}")
    return binary.astype("Int64")


def compare_reference(
    actual: pd.DataFrame,
    reference_path: Path,
    label: str,
) -> tuple[list[dict], list[dict]]:
    """Compare reference membership and every exported field by player ID.

    The original CSV is a check only, never an input to cohort construction.
    Rates use absolute tolerance 1e-10; identifiers/counts/flags match exactly.
    """
    if not reference_path.is_file():
        return ([{"dataset": label, "check": "reference_file", "status": "NOT_CHECKED",
                  "mismatches": None, "detail": "Historical reference not available"}], [])

    ref = pd.read_csv(reference_path)
    missing = sorted(set(actual.columns) - set(ref.columns))
    if missing:
        return ([{"dataset": label, "check": "reference_schema", "status": "MISMATCH",
                  "mismatches": len(missing), "detail": ", ".join(missing)}], [])

    require_unique_keys(ref, ["nfl_id"], label + " reference")
    require_unique_keys(actual, ["nfl_id"], label + " reproduced")
    a = actual.set_index("nfl_id")
    r = ref.set_index("nfl_id")
    differences = []
    checks = []

    def record(check: str, count: int, detail: str = "") -> None:
        checks.append({"dataset": label, "check": check,
                       "status": "PASS" if count == 0 else "MISMATCH",
                       "mismatches": count, "detail": detail})

    only_actual = a.index.difference(r.index)
    only_ref = r.index.difference(a.index)
    for ids, in_ref in ((only_actual, False), (only_ref, True)):
        for nfl_id in ids:
            differences.append({"dataset": label, "nfl_id": nfl_id, "field": "membership",
                                "reference": in_ref, "reproduced": not in_ref})
    record("player_membership", len(only_actual) + len(only_ref))

    common = a.index.intersection(r.index)
    a, r = a.loc[common], r.loc[common]
    for field in a.columns:
        observed, expected = a[field], r[field]
        if field == "pressure_rate":
            equal = pd.Series(
                np.isclose(observed.to_numpy(dtype=float, na_value=np.nan),
                           expected.to_numpy(dtype=float, na_value=np.nan),
                           atol=1e-10, rtol=0, equal_nan=True),
                index=common,
            )
        else:
            equal = observed.eq(expected).fillna(False) | (observed.isna() & expected.isna())
        bad = common[~equal.to_numpy(dtype=bool)]
        record(field, len(bad))
        for nfl_id in bad:
            differences.append({"dataset": label, "nfl_id": nfl_id, "field": field,
                                "reference": expected.loc[nfl_id],
                                "reproduced": observed.loc[nfl_id]})
    return checks, differences


def compare_opportunity_reference(
    actual: pd.DataFrame, path: Path, columns: list[str], *, skip: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Key-align and compare fields against a historical NFL movement export only.

    Full mismatch counts are reported; retain up to 25 example keys per field.
    Compare CSV-round-tripped values in the same representation.
    """
    from config import MOVEMENT_PARITY_ATOL, MOVEMENT_PARITY_RTOL, PLAYER_PLAY_KEYS

    keys = PLAYER_PLAY_KEYS
    checks, examples = [], []
    example_cols = keys + ["field", "reference", "reproduced"]
    def record(field, bad_count, detail="", max_abs_diff=None, status=None):
        checks.append({"check": field, "status": status or ("PASS" if bad_count == 0 else "MISMATCH"),
                       "mismatches": bad_count, "max_abs_diff": max_abs_diff, "detail": detail})

    if skip or not path.is_file():
        record("reference_file", None, "Skipped" if skip else "Historical export unavailable",
               status="NOT_CHECKED")
        return pd.DataFrame(checks), pd.DataFrame(examples, columns=example_cols)
    header = pd.read_csv(path, nrows=0)
    missing = sorted(set(columns) - set(header.columns))
    if missing:
        record("reference_schema", len(missing), str(missing))
        return pd.DataFrame(checks), pd.DataFrame(examples, columns=example_cols)
    reference = pd.read_csv(path, usecols=columns, low_memory=False)
    require_unique_keys(actual, keys, "reproduced opportunity export")
    require_unique_keys(reference, keys, "historical opportunity export")
    a, r = actual.set_index(keys), reference.set_index(keys)
    only_a, only_r = a.index.difference(r.index), r.index.difference(a.index)
    record("opportunity_keys", len(only_a) + len(only_r),
           f"Only reproduced: {len(only_a)}; only historical: {len(only_r)}")
    for ids, in_ref in ((only_a, False), (only_r, True)):
        for key in ids[:25]:
            examples.append(dict(zip(keys, key)) | {
                "field": "membership", "reference": in_ref, "reproduced": not in_ref,
            })
    common = a.index.intersection(r.index)
    a, r = a.loc[common], r.loc[common]
    for field in (c for c in columns if c not in keys):
        x, y = a[field], r[field]
        max_diff = None
        if field == "snap_time":
            x, y = pd.to_datetime(x, format="ISO8601"), pd.to_datetime(y, format="ISO8601")
        if (pd.api.types.is_float_dtype(x) or pd.api.types.is_float_dtype(y)) and (
                pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y)
                and not pd.api.types.is_bool_dtype(x) and not pd.api.types.is_bool_dtype(y)):
            xv = x.to_numpy(dtype=float, na_value=np.nan)
            yv = y.to_numpy(dtype=float, na_value=np.nan)
            equal = np.isclose(xv, yv, atol=MOVEMENT_PARITY_ATOL, rtol=MOVEMENT_PARITY_RTOL, equal_nan=True)
            finite = np.isfinite(xv) & np.isfinite(yv)
            if finite.any():
                max_diff = float(np.max(np.abs(xv[finite] - yv[finite])))
        else:
            equal = (x.eq(y).fillna(False) | (x.isna() & y.isna())).to_numpy(dtype=bool)
        bad = common[~equal]
        record(field, len(bad), max_abs_diff=max_diff)
        for key in bad[:25]:
            examples.append(dict(zip(keys, key)) | {
                "field": field, "reference": y.loc[key], "reproduced": x.loc[key],
            })
    return pd.DataFrame(checks), pd.DataFrame(examples, columns=example_cols)


def compare_effectiveness_reference(actual, path: Path, keys: list[str], *, skip=False):
    """Compare historical CSV outputs by their natural keys and retain mismatch examples."""
    reference = None if skip or not path.is_file() else pd.read_csv(path, low_memory=False)
    return compare_keyed_tables(actual, reference, path.name, keys, skip=skip)


def compare_keyed_tables(actual, reference, name: str, keys: list[str], *, skip=False, strict_schema=False):
    """Compare two in-memory tables without using historical values in calculation."""
    from config import EFFECTIVENESS_PARITY_ATOL, EFFECTIVENESS_PARITY_RTOL
    checks, examples = [], []
    columns = ["dataset", "key", "field", "reference", "reproduced"]
    def record(field, count, detail="", max_abs=None, status=None):
        checks.append({"dataset": name, "check": field,
                       "status": status or ("PASS" if count == 0 else "MISMATCH"),
                       "mismatches": count, "max_abs_diff": max_abs, "detail": detail})

    if skip or reference is None:
        record("reference_file", None, "Skipped" if skip else "Historical export unavailable", status="NOT_CHECKED")
        return pd.DataFrame(checks), pd.DataFrame(examples, columns=columns)
    missing = sorted(set(actual.columns) - set(reference.columns))
    if missing:
        record("reference_schema", len(missing), str(missing))
        return pd.DataFrame(checks), pd.DataFrame(examples, columns=columns)
    if strict_schema:
        extra = sorted(set(reference.columns) - set(actual.columns))
        if extra:
            record("reproduced_schema", len(extra), f"Missing reproduced columns: {extra}")
            return pd.DataFrame(checks), pd.DataFrame(examples, columns=columns)
    require_unique_keys(actual, keys, "reproduced " + name)
    require_unique_keys(reference, keys, "historical " + name)
    a, r = actual.set_index(keys), reference.set_index(keys)
    only_a, only_r = a.index.difference(r.index), r.index.difference(a.index)
    record("key_membership", len(only_a) + len(only_r),
           f"Only reproduced: {len(only_a)}; only historical: {len(only_r)}")
    for ids, in_ref in ((only_a, False), (only_r, True)):
        for key in ids[:25]:
            examples.append({"dataset": name, "key": str(key), "field": "membership",
                             "reference": in_ref, "reproduced": not in_ref})
    common = a.index.intersection(r.index)
    a, r = a.loc[common], r.loc[common]
    for field in a.columns:
        x, y = a[field], r[field]
        max_abs = None
        if (pd.api.types.is_float_dtype(x) or pd.api.types.is_float_dtype(y)) and (
            pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y)
            and not pd.api.types.is_bool_dtype(x) and not pd.api.types.is_bool_dtype(y)
        ):
            xv, yv = x.to_numpy(dtype=float, na_value=np.nan), y.to_numpy(dtype=float, na_value=np.nan)
            equal = np.isclose(xv, yv, atol=EFFECTIVENESS_PARITY_ATOL, rtol=EFFECTIVENESS_PARITY_RTOL, equal_nan=True)
            finite = np.isfinite(xv) & np.isfinite(yv)
            if finite.any():
                max_abs = float(np.max(np.abs(xv[finite] - yv[finite])))
        else:
            equal = (x.eq(y).fillna(False) | (x.isna() & y.isna())).to_numpy(dtype=bool)
        bad = common[~equal]
        record(field, len(bad), max_abs=max_abs)
        for key in bad[:25]:
            examples.append({"dataset": name, "key": str(key), "field": field,
                             "reference": y.loc[key], "reproduced": x.loc[key]})
    return pd.DataFrame(checks), pd.DataFrame(examples, columns=columns)
