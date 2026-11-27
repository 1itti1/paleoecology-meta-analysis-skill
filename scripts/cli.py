"""Cross-workspace CLI for paleoecology meta-analysis and proxy synthesis.

Can be invoked from any working directory (for example, a user's research data
workspace) via either ``python <skill_dir>/scripts/cli.py ...`` or the
installed ``paleo-meta`` console entry point.
"""

from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import platform
import sys
from typing import List, Optional

import numpy as np


_SKILL_ROOT = Path(__file__).resolve().parent.parent
if str(_SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(_SKILL_ROOT))

from scripts.analysis_contracts import route_analysis, run_analysis
from scripts.io_adapters import (
    _json_safe,
    export_analysis_outputs,
    load_analysis_data,
    load_paired_table,
)
from scripts.multi_proxy import leave_one_proxy_out
from scripts.r_bridge import backend_info


def _package_version(name: str) -> Optional[str]:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _cmd_check_env(_args: argparse.Namespace) -> int:
    core = {pkg: _package_version(pkg) for pkg in ('numpy', 'pandas', 'scipy', 'statsmodels')}
    optional = {pkg: _package_version(pkg) for pkg in ('pygam', 'scikit-learn', 'libpysal', 'esda', 'openpyxl')}
    payload = {
        'skill_root': str(_SKILL_ROOT),
        'python_version': platform.python_version(),
        'core_packages': core,
        'core_ready': all(v is not None for v in core.values()),
        'optional_packages': optional,
        'r_backend': backend_info(),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_validate_plan(args: argparse.Namespace) -> int:
    plan = json.loads(Path(args.plan).read_text(encoding='utf-8-sig'))
    decision = route_analysis(plan)
    print(json.dumps(decision, ensure_ascii=False, indent=2))
    return 0


def _build_time_grid(args: argparse.Namespace) -> Optional[np.ndarray]:
    if args.time_grid:
        values = [float(item.strip()) for item in args.time_grid.split(',') if item.strip()]
        if not values:
            raise ValueError('--time-grid must contain at least one numeric age.')
        return np.asarray(values, dtype=float)
    bounds = (args.grid_start, args.grid_end, args.grid_step)
    if any(b is not None for b in bounds):
        if any(b is None for b in bounds):
            raise ValueError('Specify --grid-start, --grid-end, and --grid-step together.')
        if args.grid_step <= 0:
            raise ValueError('--grid-step must be positive.')
        if args.grid_end < args.grid_start:
            raise ValueError('--grid-end must be >= --grid-start.')
        n_steps = int(np.floor((args.grid_end - args.grid_start) / args.grid_step + 1e-12)) + 1
        return args.grid_start + np.arange(n_steps, dtype=float) * args.grid_step
    return None


def _cmd_run(args: argparse.Namespace) -> int:
    plan_path = Path(args.plan).resolve()
    data_path = Path(args.data).resolve()
    plan = json.loads(plan_path.read_text(encoding='utf-8-sig'))
    decision = route_analysis(plan)
    design = plan['design']

    loader_kwargs = {}
    if design in {'multi_proxy', 'time_series_stacking'} and args.sort_by_age:
        loader_kwargs['sort_by_age'] = True
    if design == 'before_after' and args.event_year is not None:
        loader_kwargs['event_year'] = args.event_year

    data = load_analysis_data(design, data_path, **loader_kwargs)

    source_files = [plan_path, data_path]
    if args.calibration:
        calib_path = Path(args.calibration).resolve()
        source_files.append(calib_path)
        calib_data = load_paired_table(calib_path)
        if not isinstance(data, dict):
            raise ValueError('--calibration is only supported for paired_comparison or calibration designs.')
        if 'calibration_x' in calib_data and 'calibration_y' in calib_data:
            data['calibration_x'] = calib_data['calibration_x']
            data['calibration_y'] = calib_data['calibration_y']
        elif 'proxy_values' in calib_data and 'observed_values' in calib_data:
            data['calibration_x'] = calib_data['proxy_values']
            data['calibration_y'] = calib_data['observed_values']
        else:
            raise ValueError('--calibration table must contain (calibration_x, calibration_y) or (proxy_values, observed_values).')

    if args.source_file:
        for extra in args.source_file:
            source_files.append(Path(extra).resolve())

    # Deduplicate source files while preserving order
    unique_sources = list(dict.fromkeys(source_files))

    params = {}
    grid = _build_time_grid(args)
    if design == 'multi_proxy':
        if decision['runner_allowed'] and grid is None:
            raise ValueError('multi_proxy requires --time-grid or --grid-start/--grid-end/--grid-step.')
        if grid is not None:
            params['time_grid'] = grid
        params['weighting'] = args.weighting
        params['n_members'] = args.n_members
        params['bootstrap_sites'] = not args.no_bootstrap_sites
        params['propagate_age'] = not args.no_propagate_age
        params['propagate_measurement'] = not args.no_propagate_measurement
        if args.seed is not None:
            params['random_state'] = args.seed
        if args.max_gap is not None:
            params['max_gap'] = args.max_gap
    elif design == 'time_series_stacking':
        if decision['runner_allowed'] and grid is None:
            raise ValueError('time_series_stacking requires --time-grid or --grid-start/--grid-end/--grid-step.')
        if grid is not None:
            params['time_grid'] = grid
        params['proxy_type'] = args.proxy_type
        params['synthesis_method'] = args.synthesis_method
        params['n_members'] = args.n_members
        params['bootstrap_sites'] = not args.no_bootstrap_sites
        if args.seed is not None:
            params['random_state'] = args.seed
        if args.max_gap is not None:
            params['max_gap'] = args.max_gap
    elif design == 'paired_comparison':
        params['n_boot'] = args.n_boot
        if args.seed is not None:
            params['random_state'] = args.seed
    elif design == 'before_after':
        params['window'] = args.window
        params['n_boot'] = args.n_boot
        params['time_direction'] = args.time_direction
        if args.seed is not None:
            params['random_state'] = args.seed
    elif design == 'study_meta':
        params['method'] = args.rma_method
        params['knha'] = not args.no_knha

    result = run_analysis(plan, data, source_files=unique_sources, **params)

    lopo_result = None
    if args.lopo and design == 'multi_proxy' and result.get('status') == 'fitted':
        lopo_kwargs = {
            'target': plan['target'],
            'weighting': args.weighting,
        }
        if args.max_gap is not None:
            lopo_kwargs['max_gap'] = args.max_gap
        lopo_result = leave_one_proxy_out(data, grid, **lopo_kwargs)

    written = {}
    if args.output:
        written = export_analysis_outputs(result, args.output, lopo_result=lopo_result)

    summary = {
        'status': result.get('status'),
        'route': result['analysis_route']['route'],
        'runner': result['analysis_route']['runner'],
        'stop_reason': result['analysis_route'].get('stop_reason'),
        'input_sha256': result['provenance']['input_sha256'],
        'output_sha256': result['provenance']['output_sha256'],
        'warnings': result.get('warnings', []),
        'output_files': written,
    }
    if design == 'study_meta' and result.get('status') == 'fitted':
        for key in ('pooled_effect', 'se', 'ci_lower', 'ci_upper', 'p_value', 'I2', 'tau2', 'method', 'backend'):
            summary[key] = result.get(key)
    elif design == 'multi_proxy' and result.get('status') == 'fitted':
        summary.update({
            'n_sites': result.get('n_sites'),
            'n_proxies': result.get('n_proxies'),
            'n_members': result.get('n_members'),
            'mean_proxy_correlation': result.get('proxy_concordance', {}).get('mean_correlation'),
            'lopo_ran': lopo_result is not None,
        })
    elif design == 'before_after' and result.get('status') == 'fitted':
        for key in ('before_mean', 'after_mean', 'difference', 'ci', 'method', 'time_direction'):
            summary[key] = result.get(key)

    print(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='paleo-meta',
        description='Paleoecology meta-analysis and multi-proxy synthesis CLI.',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    p_env = sub.add_parser('check-env', help='Inspect Python dependencies and R/metafor availability.')
    p_env.set_defaults(func=_cmd_check_env)

    p_val = sub.add_parser('validate-plan', help='Validate and route an analysis_plan.json file.')
    p_val.add_argument('plan', help='Path to analysis_plan.json')
    p_val.set_defaults(func=_cmd_validate_plan)

    p_run = sub.add_parser('run', help='Execute a plan-first analysis from tabular or JSON inputs.')
    p_run.add_argument('--plan', required=True, help='Path to analysis_plan.json')
    p_run.add_argument('--data', required=True, help='Path to input CSV/TSV/Excel/JSON data')
    p_run.add_argument('--output', help='Directory to write manifest.json, summary JSON, and CSV outputs')
    p_run.add_argument('--calibration', help='Optional calibration CSV/JSON for paired_comparison/calibration')
    p_run.add_argument('--source-file', action='append', help='Additional source file(s) to SHA-256 fingerprint')

    # Time grid options
    p_run.add_argument('--time-grid', help='Comma-separated ages for target grid, e.g. "0,50,100,150,200"')
    p_run.add_argument('--grid-start', type=float, help='Start of uniform time grid')
    p_run.add_argument('--grid-end', type=float, help='End of uniform time grid (inclusive)')
    p_run.add_argument('--grid-step', type=float, help='Step size of uniform time grid')
    p_run.add_argument('--max-gap', type=float, help='Maximum observed age gap allowed for interpolation')
    p_run.add_argument('--sort-by-age', action='store_true', help='Explicitly sort rows by age per record before validation')

    # Multi-proxy / stacking options
    p_run.add_argument('--weighting', choices=('equal', 'precision'), default='equal')
    p_run.add_argument('--n-members', type=int, default=500)
    p_run.add_argument('--seed', type=int, default=None)
    p_run.add_argument('--no-bootstrap-sites', action='store_true')
    p_run.add_argument('--no-propagate-age', action='store_true')
    p_run.add_argument('--no-propagate-measurement', action='store_true')
    p_run.add_argument('--lopo', action='store_true', help='Run deterministic leave-one-proxy-out sensitivity (multi_proxy)')
    p_run.add_argument('--proxy-type', choices=('taxa', 'continuous'), default='continuous')
    p_run.add_argument('--synthesis-method', choices=('gam', 'scc', 'cps', 'weighted_mean'), default='weighted_mean')

    # Paired / event / study-meta options
    p_run.add_argument('--n-boot', type=int, default=2000)
    p_run.add_argument('--event-year', type=float, default=None)
    p_run.add_argument('--window', type=float, default=50.0)
    p_run.add_argument('--time-direction', choices=('increasing', 'decreasing', 'CE', 'BP'), default='increasing')
    p_run.add_argument('--rma-method', default='REML', help='metafor estimator (REML/DL/ML/EB/HS)')
    p_run.add_argument('--no-knha', action='store_true', help='Disable Hartung-Knapp adjustment in study_meta')

    p_run.set_defaults(func=_cmd_run)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
