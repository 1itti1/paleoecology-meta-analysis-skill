"""Regression tests for 2.4 bug fixes, hardening, IO adapters, and cross-CWD CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import r_bridge
from scripts._utils import interpolate_no_extrapolation
from scripts.analysis_contracts import run_analysis
from scripts.continuous_proxy import (
    calibrate_continuous_proxy,
    composite_continuous_proxy,
    proxy_comparison,
)
from scripts.effect_size import loocv, quasi_experiment_effect_size
from scripts.io_adapters import (
    export_analysis_outputs,
    load_proxy_records_table,
    load_study_effects_table,
)
from scripts.multi_proxy import multi_proxy_synthesis, prepare_proxy_records
from scripts.preprocessing import (
    harmonize_names,
    record_preservation_bias,
    resample_to_grid,
    zscore_standardize,
)
from scripts.provenance import build_run_manifest, content_hash
from scripts.scenarios import scenario2_multi_site_synthesis
from scripts.synthesis import multi_method_cross_validation
from scripts.validation import (
    check_normality_bootstrap,
    propagate_three_layer_uncertainty,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
NO_R = {'success': False, 'result': None, 'error': 'deliberately unavailable'}


class BugFixRegressionTests(unittest.TestCase):
    def test_harmonize_names_merges_duplicates_and_preserves_all_nan_rows(self):
        # 2 rows x 2 duplicate columns previously triggered horizontal broadcast corruption
        df_two = pd.DataFrame({'A': [np.nan, 1.0], 'B': [np.nan, 2.0], 'C': [5.0, 6.0]})
        res_two = harmonize_names(df_two, {'A': 'X', 'B': 'X'})
        out_two = res_two['harmonized_df']
        self.assertEqual(list(out_two.columns), ['X', 'C'])
        self.assertTrue(np.isnan(out_two.loc[0, 'X']))
        self.assertAlmostEqual(out_two.loc[1, 'X'], 3.0)
        np.testing.assert_array_equal(out_two['C'].to_numpy(), [5.0, 6.0])

        # 3 rows x 2 duplicate columns previously raised ValueError
        df_three = pd.DataFrame({'A': [np.nan, 1.0, 4.0], 'B': [np.nan, np.nan, 6.0]})
        out_three = harmonize_names(df_three, {'A': 'X', 'B': 'X'})['harmonized_df']
        self.assertTrue(np.isnan(out_three.loc[0, 'X']))
        self.assertAlmostEqual(out_three.loc[1, 'X'], 1.0)
        self.assertAlmostEqual(out_three.loc[2, 'X'], 10.0)

    def test_record_preservation_bias_excludes_metadata_and_keeps_absent_taxa_nan(self):
        df = pd.DataFrame({
            'site_id': ['S1', 'S1'],
            'age': [100.0, 200.0],
            'depth': [10.0, 20.0],
            'Ericaceae': [10.0, 20.0],
            'Poaceae': [30.0, 20.0],
            'Quercus': [60.0, 60.0],
        })
        result = record_preservation_bias(df, preset='pollen-karst')
        # Denominator must be 100 (pollen sum), not 100 + age + depth
        np.testing.assert_allclose(result['sensitive_ratio'], [0.1, 0.2])
        np.testing.assert_allclose(result['tolerant_ratio'], [0.3, 0.2])
        np.testing.assert_allclose(result['bias_index'], [3.0, 1.0])

        # Absent sensitive group should yield NaN, not silent zero
        df_no_sens = df.drop(columns=['Ericaceae'])
        res_absent = record_preservation_bias(df_no_sens, preset='pollen-karst')
        self.assertTrue(res_absent['sensitive_ratio'].isna().all())
        self.assertTrue(res_absent['bias_index'].isna().all())

    def test_check_normality_bootstrap_filters_nan_before_test(self):
        clean = np.array([1.2, 2.1, 2.9, 3.8, 5.0, 5.9, 7.1, 8.0])
        with_nan = np.concatenate([clean, [np.nan, np.nan]])
        ref = check_normality_bootstrap(clean)
        actual = check_normality_bootstrap(with_nan)
        self.assertEqual(actual['n'], len(clean))
        self.assertTrue(np.isfinite(actual['statistic']))
        self.assertTrue(np.isfinite(actual['p_value']))
        self.assertAlmostEqual(actual['statistic'], ref['statistic'], places=12)
        self.assertAlmostEqual(actual['p_value'], ref['p_value'], places=12)

    def test_provenance_handles_dataframe_generator_and_relative_code_paths(self):
        plan = {
            'schema_version': '1.0',
            'product': 'regional_stack',
            'target': 'temperature',
            'estimand': 'site_mean',
            'data_level': 'proxy_records',
            'design': 'time_series_stacking',
            'analysis_scale': 'identity',
            'independent_cluster': 'site_id',
            'dependence': 'within_site',
            'sampling_covariance': 'not_applicable',
            'pooling_eligible': True,
        }
        site_data = {
            's1': {'ages': np.array([0., 1., 2.]), 'values': np.array([1., 2., 3.])},
            's2': {'ages': np.array([0., 1., 2.]), 'values': np.array([2., 3., 4.])},
        }
        coords = pd.DataFrame({'lat': [30.0, 31.0], 'lon': [105.0, 106.0]}, index=['s1', 's2'])
        result = run_analysis(
            plan,
            site_data,
            time_grid=np.array([0.5, 1.5]),
            proxy_type='continuous',
            synthesis_method='weighted_mean',
            site_coords=coords,
            random_state=np.random.default_rng(7),
        )
        self.assertEqual(result['status'], 'fitted')
        code_paths = [entry['path'] for entry in result['provenance']['code_files']]
        self.assertIn('scripts/analysis_contracts.py', code_paths)
        self.assertTrue(all(not Path(p).is_absolute() for p in code_paths))
        # Direct hash of pandas Series / set works cleanly
        self.assertTrue(len(content_hash({'s': pd.Series([1.0, np.nan]), 'tags': {'a', 'b'}})) == 64)

    def test_analysis_contracts_multi_proxy_enforces_raw_and_identity_scales(self):
        plan = {
            'schema_version': '1.0',
            'product': 'regional_time_series_synthesis',
            'target': 'hydroclimate',
            'estimand': 'raw_mean',
            'data_level': 'proxy_records',
            'design': 'multi_proxy',
            'analysis_scale': 'raw',
            'independent_cluster': 'site_id',
            'dependence': 'within_site',
            'sampling_covariance': 'not_applicable',
            'pooling_eligible': True,
        }
        zscore_records = [
            dict(site_id='A', proxy_id='p', target='hydroclimate', ages=[0., 1., 2.], values=[1., 2., 3.]),
        ]
        with self.assertRaisesRegex(ValueError, 'analysis_scale'):
            run_analysis(plan, zscore_records, time_grid=np.array([0.5, 1.5]), bootstrap_sites=False)

        raw_records = [
            dict(site_id='A', proxy_id='p', target='hydroclimate', standardization='none', unit='degC',
                 ages=[0., 1., 2.], values=[10., 12., 14.]),
        ]
        ok = run_analysis(plan, raw_records, time_grid=np.array([0.5, 1.5]), bootstrap_sites=False)
        self.assertEqual(ok['status'], 'fitted')
        np.testing.assert_allclose(ok['composite'], [11.0, 13.0])

        # Prepared dict input is also handled by _check_time_units and scale guard
        prepared = prepare_proxy_records(raw_records)
        ok_prepared = run_analysis(plan, prepared, time_grid=np.array([0.5, 1.5]), bootstrap_sites=False)
        self.assertEqual(ok_prepared['status'], 'fitted')

    def test_calibrate_continuous_proxy_rejects_polynomial_sma_and_labels_in_sample(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([2.0, 4.1, 5.9, 8.0])
        with self.assertRaisesRegex(ValueError, 'linear'):
            calibrate_continuous_proxy(x, x, y, method='polynomial', regression='sma')
        with self.assertRaisesRegex(ValueError, '相关系数非零'):
            calibrate_continuous_proxy(x, np.array([-1., 0., 1., 0.]), np.array([0., 1., 0., -1.]), regression='sma')
        out = calibrate_continuous_proxy(x, x, y, method='linear', regression='ols')
        self.assertEqual(out['error_type'], 'in_sample_apparent_rmse')
        self.assertAlmostEqual(out['rmse_apparent'], out['rmsep'])
        self.assertIn('warning', out)

    def test_proxy_comparison_large_offset_stability_and_block_mode(self):
        x = 1e9 + np.linspace(0.0, 1.0, 30)
        y = 1e9 + np.linspace(0.0, 1.0, 30) + 0.02 * np.sin(np.arange(30))
        res_iid = proxy_comparison(x, y, n_boot=300, random_state=11)
        self.assertTrue(np.isfinite(res_iid['ci_lower']))
        self.assertTrue(np.isfinite(res_iid['ci_upper']))
        self.assertLessEqual(res_iid['ci_lower'], res_iid['correlation'])

        # Unordered ages + block bootstrap sorts ages and omits parametric p-value
        ages = np.arange(30.0)[::-1]
        res_block = proxy_comparison(
            x[::-1], y[::-1], ages=ages, n_boot=300, random_state=11,
            bootstrap_method='block', block_length=4,
        )
        self.assertIsNone(res_block['p_value'])
        self.assertEqual(res_block['block_length'], 4)
        self.assertTrue(np.isfinite(res_block['ci_lower']) and np.isfinite(res_block['ci_upper']))

        # Providing ages with default iid emits a dependence warning
        res_warn = proxy_comparison(x, y, ages=np.arange(30.0), n_boot=200, random_state=11)
        self.assertTrue(res_warn['warnings'])

    def test_multi_method_cross_validation_is_nan_safe_and_accepts_3d_ages(self):
        ages_2d = np.array([[0.0, 1.0, 2.0], [0.5, 1.5, 2.5]])
        records = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
        out = multi_method_cross_validation(
            records, ages_2d, np.array([0.05, 0.05]),
            methods=['scc', 'cps'], n_members=20, random_state=3,
        )
        self.assertTrue(np.isfinite(out['consistency']))
        self.assertGreater(out['consistency'], 0.99)

        ages_3d = np.stack([ages_2d, ages_2d + 0.1], axis=0)
        out_3d = multi_method_cross_validation(
            records, ages_3d, np.array([0.05, 0.05]),
            methods=['scc', 'cps'], n_members=20, random_state=3,
        )
        self.assertTrue(np.isfinite(out_3d['consistency']))

    def test_quasi_experiment_effect_size_explicit_estimand_and_validation(self):
        before = np.array([1.0, 2.0, 3.0])
        after = np.array([3.0, 4.0, 5.0])
        default_res = quasi_experiment_effect_size(before, after)
        self.assertEqual(default_res['effect_type'], 'mean_difference')
        self.assertAlmostEqual(default_res['effect_size'], 2.0)

        lnrr_res = quasi_experiment_effect_size(before, after, effect_type='lnrr')
        self.assertEqual(lnrr_res['effect_type'], 'log_response_ratio')
        self.assertAlmostEqual(lnrr_res['effect_size'], np.log(4.0 / 2.0))

        with self.assertRaisesRegex(ValueError, 'mean_difference'):
            quasi_experiment_effect_size(np.array([-2.0, -1.0]), after, effect_type='lnrr')
        with self.assertRaises(ValueError):
            quasi_experiment_effect_size(np.array([1.0, np.nan]), after)

        # loocv also validates inputs
        with self.assertRaises(ValueError):
            loocv(lambda x, y: (lambda z: np.zeros(len(z))), np.array([1.0, np.nan, 3.0]), np.array([1., 2., 3.]))

    def test_max_gap_prevents_interpolation_across_sedimentary_hiatus(self):
        ages = np.array([0.0, 100.0, 1500.0, 1600.0])
        vals = np.array([1.0, 2.0, 10.0, 11.0])
        grid = np.array([50.0, 100.0, 500.0, 1500.0, 1550.0])
        interp = interpolate_no_extrapolation(ages, vals, grid, max_gap=300.0)
        self.assertAlmostEqual(interp[0], 1.5)
        self.assertAlmostEqual(interp[1], 2.0)  # exact hit on gap boundary is preserved
        self.assertTrue(np.isnan(interp[2]))    # inside 1400-yr hiatus
        self.assertAlmostEqual(interp[3], 10.0)
        self.assertAlmostEqual(interp[4], 10.5)

        res_grid = resample_to_grid(ages, vals, grid, max_gap=300.0)
        self.assertTrue(np.isnan(res_grid['resampled'][2]))

        mp_recs = [
            dict(site_id='A', proxy_id='p', target='hydro', standardization='none', unit='u', ages=ages, values=vals),
        ]
        mp_out = multi_proxy_synthesis(mp_recs, grid, bootstrap_sites=False, max_gap=300.0)
        self.assertTrue(np.isnan(mp_out['composite'][2]))
        self.assertAlmostEqual(mp_out['composite'][0], 1.5)

        s2_out = scenario2_multi_site_synthesis(
            {'A': {'ages': ages, 'values': vals}},
            grid, proxy_type='continuous', synthesis_method='weighted_mean', max_gap=300.0,
        )
        self.assertTrue(np.isnan(s2_out['composite'][2]))

    def test_propagate_three_layer_uncertainty_hardening(self):
        # Rejects age reversals
        bad_ages = np.array([[0.0, 200.0, 100.0]])
        with self.assertRaisesRegex(ValueError, 'reversals'):
            propagate_three_layer_uncertainty(
                bad_ages, np.array([0.1, 0.1]), np.ones((2, 3)),
                lambda a, d: np.mean(d, axis=0), n_members=10, random_state=1,
            )

        # Supports 3D per-site ensembles and finite band when edges are NaN
        ages_3d = np.array([
            [[0.0, 1.0, 2.0], [0.5, 1.5, 2.5]],
            [[0.0, 1.0, 2.0], [0.5, 1.5, 2.5]],
        ])
        data = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
        grid = np.array([0.2, 1.2, 2.2])

        def comp(site_ages, site_vals):
            curves = [interpolate_no_extrapolation(site_ages[i], site_vals[i], grid) for i in range(len(site_vals))]
            return np.nanmean(curves, axis=0)

        out = propagate_three_layer_uncertainty(
            ages_3d, np.array([0.05, 0.05]), data, comp, n_members=50, random_state=42,
        )
        self.assertTrue(np.all(np.isfinite(out['uncertainty_band']['median'])))
        self.assertIn('valid_member_count', out['uncertainty_band'])

    def test_multi_proxy_small_site_warning_and_correlated_noise(self):
        records = [
            dict(site_id='A', proxy_id='p', target='t', standardization='none', unit='u',
                 ages=[0., 1., 2.], values=[0., 0., 0.], measurement_error=1.0),
            dict(site_id='A', proxy_id='q', target='t', standardization='none', unit='u',
                 ages=[0., 1., 2.], values=[0., 0., 0.], measurement_error=1.0),
        ]
        # 1 site with bootstrap_sites=True emits explicit warning
        warn_res = multi_proxy_synthesis(records, np.array([1.0]), n_members=20, bootstrap_sites=True, random_state=1)
        self.assertTrue(any('fewer than 3' in msg for msg in warn_res['warnings']))

        # Verify correlated noise variance: Var((e1 + e2)/2) = (1 + 1 + 2*rho)/4
        # For rho = 0.8 -> Var = 0.9; for rho = -0.8 -> Var = 0.1
        pos = multi_proxy_synthesis(
            records, np.array([1.0]), measurement_correlation={('p', 'q'): 0.8},
            bootstrap_sites=False, propagate_age=False, n_members=2000, random_state=7,
        )
        neg = multi_proxy_synthesis(
            records, np.array([1.0]), measurement_correlation={('p', 'q'): -0.8},
            bootstrap_sites=False, propagate_age=False, n_members=2000, random_state=7,
        )
        self.assertAlmostEqual(float(np.var(pos['ensembles'][:, 0])), 0.9, delta=0.08)
        self.assertAlmostEqual(float(np.var(neg['ensembles'][:, 0])), 0.1, delta=0.03)

    def test_baseline_period_order_validation_in_preprocessing(self):
        with self.assertRaisesRegex(ValueError, 'start <= end'):
            zscore_standardize(np.array([1.0, 2.0, 3.0]), baseline_period=(200.0, 100.0), ages=np.array([0., 100., 200.]))

    @patch.object(r_bridge, '_run_r_script', return_value=NO_R)
    def test_r_bridge_guards_meta_regression_forest_and_funnel(self, runner):
        yi = [0.1, 0.2, 0.3, 0.4]
        vi = [0.01, 0.02, 0.03, 0.04]
        mods = [1.0, 2.0, 3.0, 4.0]
        dup_ids = ['s1', 's1', 's2', 's3']
        non_diag = np.diag(vi)
        non_diag[0, 1] = non_diag[1, 0] = 0.001

        with self.assertRaisesRegex(ValueError, '同研究多效应'):
            r_bridge.meta_regression(yi, vi, mods, study_ids=dup_ids)
        with self.assertRaisesRegex(ValueError, '非对角'):
            r_bridge.meta_regression(yi, vi, mods, sampling_covariance=non_diag)
        with self.assertRaisesRegex(ValueError, '同研究多效应'):
            r_bridge.forest_plot(yi, vi, study_ids=dup_ids)
        with self.assertRaisesRegex(ValueError, '非对角'):
            r_bridge.funnel_plot(yi, vi, sampling_covariance=non_diag)
        with self.assertRaisesRegex(ValueError, '方差必须为正'):
            r_bridge.forest_plot(yi, [0.0, 0.02, 0.03, 0.04])
        runner.assert_not_called()

    def test_r_bridge_isolates_rprofile_stdout_chatter(self):
        rscript = r_bridge.find_rscript()
        if rscript is None:
            self.skipTest('Rscript unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            rprofile = Path(tmp) / 'noisy_rprofile.R'
            rprofile.write_text('cat("NOISY STARTUP BANNER FROM RPROFILE\\n")\n', encoding='utf-8')
            with patch.dict(os.environ, {'R_PROFILE_USER': str(rprofile)}):
                res = r_bridge._run_r_script(
                    'cat(jsonlite::toJSON(list(success=TRUE, value=42), auto_unbox=TRUE))',
                    rscript_path=rscript,
                )
        self.assertTrue(res['success'], res)
        self.assertEqual(res['result']['value'], 42)


class IOAdaptersAndCrossCwdCLITests(unittest.TestCase):
    def test_load_tables_from_bundled_synthetic_examples(self):
        mp_path = REPO_ROOT / 'assets' / 'examples' / 'synthetic_multi_proxy.csv'
        records = load_proxy_records_table(mp_path)
        self.assertEqual(len(records), 6)  # 3 sites x 2 proxies
        self.assertEqual(records[0]['target'], 'hydroclimate')
        self.assertEqual(records[0]['direction'], 'positive')

        se_path = REPO_ROOT / 'assets' / 'examples' / 'synthetic_study_effects.csv'
        effects = load_study_effects_table(se_path)
        self.assertEqual(len(effects), 4)
        self.assertEqual(effects[0]['study_id'], 'study_1')

    def test_cli_runs_end_to_end_from_external_working_directory(self):
        cli_script = str(REPO_ROOT / 'scripts' / 'cli.py')
        plan_mp = str(REPO_ROOT / 'assets' / 'analysis_plan.json')
        data_mp = str(REPO_ROOT / 'assets' / 'examples' / 'synthetic_multi_proxy.csv')
        plan_sm = str(REPO_ROOT / 'assets' / 'examples' / 'study_meta_plan.json')
        data_sm = str(REPO_ROOT / 'assets' / 'examples' / 'synthetic_study_effects.csv')

        with tempfile.TemporaryDirectory() as external_cwd:
            # 1. check-env works from outside repo root without PYTHONPATH
            env_proc = subprocess.run(
                [sys.executable, cli_script, 'check-env'],
                cwd=external_cwd, capture_output=True, text=True, check=True,
            )
            env_info = json.loads(env_proc.stdout)
            self.assertTrue(env_info['core_ready'])

            # 2. validate-plan works from outside repo root
            val_proc = subprocess.run(
                [sys.executable, cli_script, 'validate-plan', plan_mp],
                cwd=external_cwd, capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(val_proc.stdout)['route'], 'multi_proxy')

            # 3. multi_proxy run + --lopo + export from outside repo root
            mp_out = Path(external_cwd) / 'mp_out'
            run_mp = subprocess.run(
                [
                    sys.executable, cli_script, 'run',
                    '--plan', plan_mp, '--data', data_mp,
                    '--grid-start', '0', '--grid-end', '200', '--grid-step', '50',
                    '--n-members', '60', '--seed', '42', '--lopo',
                    '--output', str(mp_out),
                ],
                cwd=external_cwd, capture_output=True, text=True, check=True,
            )
            mp_summary = json.loads(run_mp.stdout)
            self.assertEqual(mp_summary['status'], 'fitted')
            self.assertEqual(mp_summary['n_sites'], 3)
            self.assertTrue(mp_summary['lopo_ran'])
            for fname in (
                'manifest.json',
                'result_summary.json',
                'composite_timeseries.csv',
                'proxy_curves.csv',
                'leave_one_proxy_out_summary.csv',
                'leave_one_proxy_out_curves.csv',
                'ensembles.npz',
            ):
                self.assertTrue((mp_out / fname).is_file(), f'Missing {fname}')

            # Verify manifest hashes source files cleanly
            manifest = json.loads((mp_out / 'manifest.json').read_text(encoding='utf-8'))
            self.assertEqual(len(manifest['provenance']['source_files']), 2)

            # 4. study_meta run from CSV outside repo root
            sm_out = Path(external_cwd) / 'sm_out'
            run_sm = subprocess.run(
                [
                    sys.executable, cli_script, 'run',
                    '--plan', plan_sm, '--data', data_sm,
                    '--rma-method', 'DL', '--output', str(sm_out),
                ],
                cwd=external_cwd, capture_output=True, text=True, check=True,
            )
            sm_summary = json.loads(run_sm.stdout)
            self.assertEqual(sm_summary['status'], 'fitted')
            self.assertIn(sm_summary['backend'], {'metafor', 'python'})
            self.assertTrue(np.isfinite(sm_summary['pooled_effect']))
            self.assertTrue((sm_out / 'manifest.json').is_file())


if __name__ == '__main__':
    unittest.main()
