"""Thin, strict table I/O adapters and output exporters for paleoecology workflows.

These helpers bridge tabular files (CSV/TSV/Excel/JSON) into the existing
memory contracts without silently filling missing values, guessing proxy
directions, or overwriting raw observations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

try:
    from .preprocessing import consume_bacon_ages
    from .provenance import _canonical
except ImportError:  # pragma: no cover - direct script execution
    from preprocessing import consume_bacon_ages
    from provenance import _canonical


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    if isinstance(value, (float, np.floating)) and np.isnan(value):
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def _clean_scalar(value: Any) -> Any:
    if _is_missing(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, str):
        return value.strip()
    return value


def _read_table(source: Union[str, Path, pd.DataFrame]) -> tuple[pd.DataFrame, Optional[Path]]:
    if isinstance(source, pd.DataFrame):
        return source.copy(), None
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f'Input data file not found: {path}')
    suffix = path.suffix.lower()
    if suffix == '.csv':
        return pd.read_csv(path, encoding='utf-8-sig'), path.parent
    if suffix in {'.tsv', '.txt'}:
        return pd.read_csv(path, sep='\t', encoding='utf-8-sig'), path.parent
    if suffix in {'.xlsx', '.xls'}:
        try:
            return pd.read_excel(path), path.parent
        except ImportError as exc:
            raise ImportError(
                'Reading Excel files requires openpyxl (or xlrd). Install openpyxl or export CSV.'
            ) from exc
    if suffix == '.json':
        raw = json.loads(path.read_text(encoding='utf-8-sig'))
        if isinstance(raw, list):
            return pd.DataFrame(raw), path.parent
        raise ValueError('Tabular JSON loader expects a list of row objects.')
    raise ValueError(f'Unsupported tabular file extension: {suffix!r}')


def _consistent_group_scalar(group: pd.DataFrame, col: str, label: str) -> Any:
    if col not in group.columns:
        return None
    values = [_clean_scalar(v) for v in group[col].tolist()]
    present = [v for v in values if v is not None]
    if not present:
        return None
    unique = []
    for item in present:
        if item not in unique:
            unique.append(item)
    if len(unique) > 1:
        raise ValueError(f'{label}: conflicting values for record-level column {col!r}: {unique}')
    return unique[0]


def _resolve_column(df: pd.DataFrame, candidates: Sequence[str], label: str, required: bool = True) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    if required:
        raise ValueError(f'Missing required column for {label}; expected one of {list(candidates)}.')
    return None


def load_proxy_records_table(
    source: Union[str, Path, pd.DataFrame],
    *,
    site_col: str = 'site_id',
    proxy_col: str = 'proxy_id',
    age_col: Optional[str] = None,
    value_col: Optional[str] = None,
    sort_by_age: bool = False,
    age_ensembles_map: Optional[Mapping[tuple[str, str], Union[str, Path]]] = None,
) -> List[Dict[str, Any]]:
    """Load a long-form proxy table into records compatible with ``prepare_proxy_records()``.

    One record is constructed per ``(site_id, proxy_id)`` pair. Missing values
    remain ``NaN`` and row order is preserved unless ``sort_by_age=True`` is
    explicitly requested.
    """
    df, base_dir = _read_table(source)
    if df.empty:
        raise ValueError('Proxy table is empty.')
    _resolve_column(df, [site_col], 'site_id')
    _resolve_column(df, [proxy_col], 'proxy_id')
    resolved_age = _resolve_column(df, [age_col] if age_col else ['age', 'ages'], 'age')
    resolved_val = _resolve_column(df, [value_col] if value_col else ['value', 'values'], 'value')

    scalar_fields = (
        'proxy_type', 'target', 'direction', 'unit', 'standardization',
        'age_unit', 'chronology_group', 'source', 'method', 'record_id',
    )
    numeric_scalar_fields = ('weight', 'site_weight')

    records: List[Dict[str, Any]] = []
    for (site_raw, proxy_raw), group in df.groupby([site_col, proxy_col], sort=False, dropna=False):
        site_id = _clean_scalar(site_raw)
        proxy_id = _clean_scalar(proxy_raw)
        if site_id is None or proxy_id is None:
            raise ValueError('site_id and proxy_id must be non-empty on every row.')
        site_str, proxy_str = str(site_id), str(proxy_id)
        label = f'{site_str}:{proxy_str}'

        part = group.copy()
        if sort_by_age:
            part = part.sort_values(resolved_age, kind='mergesort')

        ages = pd.to_numeric(part[resolved_age], errors='raise').to_numpy(dtype=float)
        values = pd.to_numeric(part[resolved_val], errors='raise').to_numpy(dtype=float)
        record: Dict[str, Any] = {
            'site_id': site_str,
            'proxy_id': proxy_str,
            'ages': ages,
            'values': values,
        }

        for field in scalar_fields:
            val = _consistent_group_scalar(part, field, label)
            if val is not None:
                record[field] = val

        for field in numeric_scalar_fields:
            val = _consistent_group_scalar(part, field, label)
            if val is not None:
                record[field] = float(val)

        if 'baseline_start' in part.columns or 'baseline_end' in part.columns:
            b_start = _consistent_group_scalar(part, 'baseline_start', label)
            b_end = _consistent_group_scalar(part, 'baseline_end', label)
            if (b_start is None) != (b_end is None):
                raise ValueError(f'{label}: specify both baseline_start and baseline_end.')
            if b_start is not None:
                record['baseline_period'] = (float(b_start), float(b_end))

        err_col = _resolve_column(
            part, ['measurement_error', 'proxy_error', 'error'], 'measurement_error', required=False
        )
        if err_col is not None:
            raw_err = part[err_col]
            if not raw_err.isna().all():
                if raw_err.isna().any():
                    raise ValueError(f'{label}: {err_col} contains partial missing values.')
                err_arr = pd.to_numeric(raw_err, errors='raise').to_numpy(dtype=float)
                record['measurement_error'] = err_arr

        for sample_col in ('sample_id', 'depth', 'count_sum'):
            if sample_col in part.columns and not part[sample_col].isna().all():
                record[sample_col] = [_clean_scalar(v) for v in part[sample_col].tolist()]

        ensemble_path = None
        if age_ensembles_map and (site_str, proxy_str) in age_ensembles_map:
            ensemble_path = Path(age_ensembles_map[(site_str, proxy_str)])
        else:
            declared_path = _consistent_group_scalar(part, 'age_ensemble_file', label)
            if declared_path is not None:
                candidate = Path(str(declared_path))
                ensemble_path = candidate if candidate.is_absolute() or base_dir is None else (base_dir / candidate)

        if ensemble_path is not None:
            chron = consume_bacon_ages(str(ensemble_path))
            record['age_ensembles'] = chron['age_ensembles']
            record['age_ensemble_file'] = str(ensemble_path)

        records.append(record)

    return records


def load_site_stack_table(
    source: Union[str, Path, pd.DataFrame],
    *,
    site_col: str = 'site_id',
    age_col: Optional[str] = None,
    value_col: Optional[str] = None,
    sort_by_age: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Load a long-form multi-site table for ``time_series_stacking``."""
    df, base_dir = _read_table(source)
    if df.empty:
        raise ValueError('Site stacking table is empty.')
    _resolve_column(df, [site_col], 'site_id')
    resolved_age = _resolve_column(df, [age_col] if age_col else ['age', 'ages'], 'age')
    resolved_val = _resolve_column(df, [value_col] if value_col else ['value', 'values'], 'value')

    sites: Dict[str, Dict[str, Any]] = {}
    for site_raw, group in df.groupby(site_col, sort=False, dropna=False):
        site_id = _clean_scalar(site_raw)
        if site_id is None:
            raise ValueError('site_id must be non-empty on every row.')
        site_str = str(site_id)
        part = group.sort_values(resolved_age, kind='mergesort') if sort_by_age else group
        entry: Dict[str, Any] = {
            'ages': pd.to_numeric(part[resolved_age], errors='raise').to_numpy(dtype=float),
            'values': pd.to_numeric(part[resolved_val], errors='raise').to_numpy(dtype=float),
        }
        for col in ('age_unit', 'chronology_group', 'source', 'unit', 'method'):
            val = _consistent_group_scalar(part, col, site_str)
            if val is not None:
                entry[col] = val
        weight = _consistent_group_scalar(part, 'weight', site_str)
        if weight is not None:
            entry['weight'] = float(weight)
        err_col = _resolve_column(part, ['measurement_error', 'proxy_error'], 'measurement_error', required=False)
        if err_col is not None and not part[err_col].isna().all():
            if part[err_col].isna().any():
                raise ValueError(f'{site_str}: {err_col} contains partial missing values.')
            entry[err_col] = pd.to_numeric(part[err_col], errors='raise').to_numpy(dtype=float)
        ens_path = _consistent_group_scalar(part, 'age_ensemble_file', site_str)
        if ens_path is not None:
            candidate = Path(str(ens_path))
            resolved_ens = candidate if candidate.is_absolute() or base_dir is None else (base_dir / candidate)
            entry['age_ensembles'] = consume_bacon_ages(str(resolved_ens))['age_ensembles']
        sites[site_str] = entry
    return sites


def load_study_effects_table(source: Union[str, Path, pd.DataFrame]) -> List[Dict[str, Any]]:
    """Load a staged study-effects table for ``design='study_meta'``."""
    df, _ = _read_table(source)
    if df.empty:
        raise ValueError('Study effects table is empty.')
    text_fields = (
        'study_id', 'report_id', 'effect_id', 'source', 'target', 'measure',
        'unit', 'data_stage', 'analysis_scale', 'calculation_method',
    )
    rows: List[Dict[str, Any]] = []
    for raw_row in df.to_dict(orient='records'):
        cleaned = {str(key): _clean_scalar(val) for key, val in raw_row.items()}
        for field in text_fields:
            if cleaned.get(field) is not None:
                cleaned[field] = str(cleaned[field])
        for num_field in ('yi', 'vi', 'sei'):
            if cleaned.get(num_field) is not None:
                cleaned[num_field] = float(cleaned[num_field])
        rows.append(cleaned)
    return rows


def load_paired_table(source: Union[str, Path, pd.DataFrame]) -> Dict[str, Any]:
    """Load paired proxy/observed data for ``paired_comparison`` or ``calibration``."""
    df, _ = _read_table(source)
    if df.empty:
        raise ValueError('Paired observations table is empty.')
    proxy_col = _resolve_column(df, ['proxy_values', 'proxy_value', 'proxy'], 'proxy_values')
    obs_col = _resolve_column(
        df, ['observed_values', 'observed_value', 'observed', 'reference'], 'observed_values', required=False
    )
    payload: Dict[str, Any] = {
        'proxy_values': pd.to_numeric(df[proxy_col], errors='raise').to_numpy(dtype=float),
    }
    if obs_col is not None:
        payload['observed_values'] = pd.to_numeric(df[obs_col], errors='raise').to_numpy(dtype=float)
    if 'calibration_x' in df.columns and 'calibration_y' in df.columns:
        calib = df[['calibration_x', 'calibration_y']].dropna()
        payload['calibration_x'] = pd.to_numeric(calib['calibration_x'], errors='raise').to_numpy(dtype=float)
        payload['calibration_y'] = pd.to_numeric(calib['calibration_y'], errors='raise').to_numpy(dtype=float)
    for meta_col in ('sample_id', 'source', 'unit', 'proxy_type'):
        if meta_col in df.columns and not df[meta_col].isna().all():
            vals = [_clean_scalar(v) for v in df[meta_col].tolist()]
            unique = [v for v in dict.fromkeys(vals) if v is not None]
            payload[meta_col] = unique[0] if len(unique) == 1 and meta_col != 'sample_id' else vals
    return payload


def load_before_after_table(
    source: Union[str, Path, pd.DataFrame],
    *,
    event_year: Optional[float] = None,
) -> Dict[str, Any]:
    """Load a time-series table for ``design='before_after'``."""
    df, _ = _read_table(source)
    if df.empty:
        raise ValueError('Before/after time-series table is empty.')
    age_col = _resolve_column(df, ['age', 'ages'], 'ages')
    val_col = _resolve_column(df, ['time_series', 'value', 'values'], 'time_series')
    payload: Dict[str, Any] = {
        'ages': pd.to_numeric(df[age_col], errors='raise').to_numpy(dtype=float),
        'time_series': pd.to_numeric(df[val_col], errors='raise').to_numpy(dtype=float),
    }
    if event_year is not None:
        payload['event_year'] = float(event_year)
    elif 'event_year' in df.columns:
        ev = _consistent_group_scalar(df, 'event_year', 'before_after')
        if ev is not None:
            payload['event_year'] = float(ev)
    for meta_col in ('age_unit', 'source', 'unit', 'site_id'):
        if meta_col in df.columns:
            val = _consistent_group_scalar(df, meta_col, 'before_after')
            if val is not None:
                payload[meta_col] = val
    return payload


def load_analysis_data(design: str, source: Union[str, Path, pd.DataFrame], **kwargs) -> Any:
    """Load a file or DataFrame into the input structure required by ``run_analysis()``."""
    if isinstance(source, (str, Path)) and Path(source).suffix.lower() == '.json':
        raw = json.loads(Path(source).read_text(encoding='utf-8-sig'))
        if design in {'time_series_stacking', 'paired_comparison', 'calibration', 'before_after'} and isinstance(raw, dict):
            return raw
        if design in {'multi_proxy', 'study_meta', 'narrative'} and isinstance(raw, list):
            if raw and isinstance(raw[0], dict) and ('ages' in raw[0] or design == 'study_meta'):
                return raw
    if design == 'multi_proxy':
        return load_proxy_records_table(source, **kwargs)
    if design == 'time_series_stacking':
        return load_site_stack_table(source, **kwargs)
    if design == 'study_meta':
        return load_study_effects_table(source)
    if design in {'paired_comparison', 'calibration'}:
        return load_paired_table(source)
    if design == 'before_after':
        return load_before_after_table(source, **kwargs)
    if design == 'narrative':
        df, _ = _read_table(source)
        return df.to_dict(orient='records')
    raise ValueError(f'Unsupported design for data loader: {design!r}')


def _json_safe(value: Any) -> Any:
    """Convert numpy/pandas objects and non-finite floats into strict JSON-safe structures."""
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, pd.DataFrame):
        return _json_safe(value.to_dict(orient='records'))
    if isinstance(value, pd.Series):
        return _json_safe(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return _canonical(value)


def export_analysis_outputs(
    result: Mapping[str, Any],
    output_dir: Union[str, Path],
    *,
    lopo_result: Optional[Mapping[str, Any]] = None,
    save_ensembles_npz: bool = True,
) -> Dict[str, str]:
    """Export ``run_analysis()`` outputs to structured CSV and JSON artifacts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    manifest = {
        'status': result.get('status'),
        'analysis_route': result.get('analysis_route'),
        'provenance': result.get('provenance'),
    }
    manifest_path = out / 'manifest.json'
    manifest_path.write_text(
        json.dumps(_json_safe(manifest), ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    written['manifest'] = str(manifest_path)

    summary_payload = {
        key: val for key, val in result.items()
        if key not in {'provenance', 'ensembles', 'chronology_member_indices'}
    }
    summary_path = out / 'result_summary.json'
    summary_path.write_text(
        json.dumps(_json_safe(summary_payload), ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    written['result_summary'] = str(summary_path)

    if save_ensembles_npz and isinstance(result.get('ensembles'), np.ndarray):
        npz_path = out / 'ensembles.npz'
        arrays = {'ensembles': result['ensembles']}
        if isinstance(result.get('time_grid'), np.ndarray):
            arrays['time_grid'] = result['time_grid']
        np.savez_compressed(npz_path, **arrays)
        written['ensembles'] = str(npz_path)

    if isinstance(result.get('time_grid'), np.ndarray) and isinstance(result.get('composite'), np.ndarray):
        ts_cols: Dict[str, Any] = {
            'age': result['time_grid'],
            'composite': result['composite'],
        }
        band = result.get('uncertainty_band')
        if isinstance(band, Mapping):
            for key, col in (('lower', 'ci_lower'), ('median', 'ci_median'), ('upper', 'ci_upper')):
                if key in band and np.ndim(band[key]) == 1 and len(band[key]) == len(result['time_grid']):
                    ts_cols[col] = band[key]
            if 'valid_member_count' in band and len(band['valid_member_count']) == len(result['time_grid']):
                ts_cols['valid_members'] = band['valid_member_count']
        for extra in ('effective_site_count', 'effective_proxy_count', 'valid_members_per_time'):
            arr = result.get(extra)
            if isinstance(arr, np.ndarray) and arr.ndim == 1 and len(arr) == len(result['time_grid']):
                ts_cols[extra] = arr
        ts_path = out / 'composite_timeseries.csv'
        pd.DataFrame(ts_cols).to_csv(ts_path, index=False, encoding='utf-8-sig')
        written['composite_timeseries'] = str(ts_path)

    if isinstance(result.get('proxy_curves'), Mapping) and isinstance(result.get('time_grid'), np.ndarray):
        curve_cols: Dict[str, Any] = {'age': result['time_grid']}
        for proxy_id, curve in result['proxy_curves'].items():
            curve_cols[str(proxy_id)] = curve
        curves_path = out / 'proxy_curves.csv'
        pd.DataFrame(curve_cols).to_csv(curves_path, index=False, encoding='utf-8-sig')
        written['proxy_curves'] = str(curves_path)

    if lopo_result is not None and isinstance(lopo_result.get('by_excluded_proxy'), Mapping):
        lopo_rows = []
        curve_table: Dict[str, Any] = {'age': lopo_result['time_grid'], 'full': lopo_result['full']}
        for proxy_id, info in lopo_result['by_excluded_proxy'].items():
            lopo_rows.append({
                'excluded_proxy': proxy_id,
                'rmse': info.get('rmse'),
                'mean_abs_difference': info.get('mean_abs_difference'),
                'n_proxies_remaining': info.get('n_proxies_remaining'),
                'n_members': info.get('n_members'),
                'stochastic': info.get('stochastic'),
            })
            curve_table[f'without_{proxy_id}'] = info['composite']
            curve_table[f'diff_without_{proxy_id}'] = info['difference']
        lopo_summary_path = out / 'leave_one_proxy_out_summary.csv'
        pd.DataFrame(lopo_rows).to_csv(lopo_summary_path, index=False, encoding='utf-8-sig')
        written['lopo_summary'] = str(lopo_summary_path)

        lopo_curves_path = out / 'leave_one_proxy_out_curves.csv'
        pd.DataFrame(curve_table).to_csv(lopo_curves_path, index=False, encoding='utf-8-sig')
        written['lopo_curves'] = str(lopo_curves_path)

    return written
