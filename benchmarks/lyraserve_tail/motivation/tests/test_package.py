"""CPU-only regression checks for frozen traces, parameters, provenance and resumption."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(PACKAGE / 'runtime'))
import experiment
import analysis
import run_treatments
from runtime.checks import freeze_json, read_trace, sha, validate_result
from runtime.metrics import analyze_run


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def prepared(self):
        return experiment.prepare(experiment.DEFAULT_CONFIG, self.root / 'run')

    def test_default_traces_are_byte_identical_to_accepted_inputs(self):
        manifest = self.prepared()
        self.assertEqual(manifest['planned_runs'], 14)
        self.assertEqual(len(manifest['traces']), 7)
        for meta in manifest['traces'].values():
            frozen = PACKAGE / 'traces/frozen' / Path(meta['path']).name
            self.assertEqual(Path(meta['path']).read_bytes(), frozen.read_bytes())
        assets = json.loads((PACKAGE / 'traces/manifest.json').read_text())
        for asset in assets['files']:
            self.assertEqual(sha(PACKAGE / asset['path']), asset['sha256'])

    def test_order_is_reversed_for_second_comparison_repeat(self):
        manifest = self.prepared()
        jobs = experiment.selected_jobs(manifest, 'threshold_compare')
        self.assertEqual([j['traces'][0] for j in jobs],
                         ['azure_s0p4', 'capacity_knee', 'capacity_knee', 'azure_s0p4'])
        self.assertTrue(all(j['methods'] == ['static90', 'static99'] for j in jobs if j['repeat'] == 1))
        self.assertTrue(all(j['methods'] == ['static99', 'static90'] for j in jobs if j['repeat'] == 2))

    def test_optional_burst_config_reproduces_all_supplemental_traces(self):
        manifest = experiment.prepare(PACKAGE / 'configs/bursts_4090.yaml', self.root / 'bursts')
        for name, meta in manifest['traces'].items():
            folder = 'frozen' if name.startswith('azure_s') else 'supplemental'
            self.assertEqual(Path(meta['path']).read_bytes(),
                             (PACKAGE / 'traces' / folder / Path(meta['path']).name).read_bytes())

    def test_same_inputs_resume_but_changed_configuration_is_rejected(self):
        first = self.prepared()
        self.assertEqual(first, self.prepared())
        config = yaml.safe_load(experiment.DEFAULT_CONFIG.read_text())
        config['motivation']['threshold_compare']['thresholds'] = [.95, .99]
        path = self.root / 'changed.yaml'
        path.write_text(yaml.safe_dump(config), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Frozen input changed'):
            experiment.prepare(path, self.root / 'run')

    def test_custom_grid_slo_and_repeat_count(self):
        config = yaml.safe_load(experiment.DEFAULT_CONFIG.read_text())
        config['replay']['ttft_slo_s'] = 1.5
        config['motivation']['threshold_compare'].update(thresholds=[.8, .925, .99], repeats=3, include_fcfs=True)
        path = self.root / 'custom.yaml';path.write_text(yaml.safe_dump(config), encoding='utf-8')
        manifest = experiment.prepare(path, self.root / 'custom')
        self.assertEqual(manifest['planned_runs'], 30)
        self.assertEqual(manifest['parameters']['static92p5']['static_threshold'], .925)
        self.assertEqual(manifest['configuration']['replay']['ttft_slo_s'], 1.5)

    def fixture(self):
        trace = [dict(request_id='one', at_s=0., prompt_tokens=16, output_tokens=2, warmup=False)]
        data = dict(summary={}, attribution={}, z_timeseries=[{}], requests=[dict(trace[0],
            status=200, ttft_s=.5, sse_gap_max_s=.1, started_offset_s=.01, finished_offset_s=.7)])
        path = self.root / 'fixture.json';path.write_text(json.dumps(data))
        return trace, data, path

    def test_failed_truncated_or_mismatched_results_are_rejected(self):
        trace, valid, path = self.fixture()
        validate_result(path, trace)
        bads = [dict(valid, requests=[])]
        for change in (dict(status=500), dict(prompt_tokens=32), dict(ttft_s=None), dict(sse_gap_max_s=float('nan'))):
            data = copy.deepcopy(valid);data['requests'][0].update(change);bads.append(data)
        for data in bads:
            path.write_text(json.dumps(data))
            with self.assertRaises(AssertionError):
                validate_result(path, trace)

    def test_complete_result_resume_never_starts_server(self):
        trace, data, _ = self.fixture()
        trace_path = self.root / 'fixture.jsonl';trace_path.write_text(json.dumps(trace[0])+'\n')
        raw = yaml.safe_load(experiment.DEFAULT_CONFIG.read_text())
        config = {k: raw[k] for k in ('model', 'server', 'replay')}
        config['treatments'] = {'fcfs': {'scheduling_policy': 'fcfs'}}
        cfg = self.root / 'config.yaml';cfg.write_text(yaml.safe_dump(config))
        output = self.root / 'resumed'
        result = output / 'fcfs/fixture.json';result.parent.mkdir(parents=True);result.write_text(json.dumps(data))
        spec = dict(config=config, traces={trace_path.as_posix():sha(trace_path)}, treatments=['fcfs'],
                    source_sha256=run_treatments.fingerprints())
        freeze_json(output / 'execution.json', spec)
        before = sha(result)
        with patch.object(run_treatments.subprocess, 'Popen', side_effect=AssertionError('Must not start a server')):
            run_treatments.execute(cfg, [trace_path], ['fcfs'], output)
        self.assertEqual(sha(result), before)
        spec['source_sha256']['fake'] = 'changed'
        (output / 'execution.json').write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, 'sources changed'):
            run_treatments.execute(cfg, [trace_path], ['fcfs'], output, dry_run=True)

    def test_audit_requires_unstarted_planned_jobs(self):
        self.prepared()
        with self.assertRaisesRegex(AssertionError, 'Job not started'):
            experiment.audit(self.root / 'run')

    def test_reference_metrics_match_all_fourteen_retained_runs(self):
        path = PACKAGE / 'reference/accepted_results.json'
        index = json.loads(path.read_text())
        if any(not Path(r['result']).is_file() for r in index['records']):
            self.skipTest('Retained historical results are not present in this checkout')
        report = analysis.collect(self.root, reference_index=path)
        self.assertEqual(report['completed_runs'], 14)
        expected = {r['result']:r['expected'] for r in index['records']}
        for r in report['rows']:
            e = expected[r['result']]
            self.assertAlmostEqual(r['goodput_rps'], e['goodput_rps'], places=10)
            self.assertEqual(r['ttft_pass_count'], e['ttft_pass_count'])
            self.assertAlmostEqual(r['ttft']['p95'], e['ttft_p95'], places=10)
            self.assertAlmostEqual(r['recompute_over_useful'], e['recompute_over_useful'], places=10)
        record = index['records'][-1]
        data = json.loads(Path(record['result']).read_text())
        row = analyze_run(Path(record['result']), read_trace(record['metadata']['path']), record['metadata'],
                          record['method'], 'check', record['parameters'], ttft_slo_s=1.)
        count = sum(r['ttft_s']+r['started_offset_s']-r['at_s'] <= 1 for r in data['requests'] if not r['warmup'])
        self.assertEqual(row['ttft_pass_count'], count)
        self.assertLess(count, record['expected']['ttft_pass_count'])


if __name__ == '__main__':
    unittest.main()
