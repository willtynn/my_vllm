"""CPU-only integration checks; fake results are never benchmark evidence."""
import copy
import csv
import datetime
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import yaml

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import common
import experiment
import workloads
import report


def fake_result(trace, high_pressure=True):
    start = min(r['at_s'] for r in trace if not r['warmup'])
    end = trace[-1]['at_s']+3
    requests = [dict(r, status=200, ttft_s=.25, sse_gap_max_s=.02,
                     started_offset_s=r['at_s']+.01, finished_offset_s=r['at_s']+2) for r in trace]
    samples = []
    for i in range(math.ceil((end-start)*2)+1):
        samples.append(dict(elapsed_s=i/2, kv_cache_usage=.97 if high_pressure else .4,
                            running_requests=20, waiting_requests=3 if high_pressure else 0,
                            admission_threshold=1., recompute_virtual_queue=0.,
                            preemptions=i//20 if high_pressure else 0,
                            recomputed_tokens=i*2, useful_progress_tokens=i*100))
    return dict(summary={}, requests=requests, measurement_start_s=start, z_timeseries=samples,
                attribution=dict(preemptions=20, recomputed_tokens=1000, useful_progress_tokens=100000,
                                 recompute_arrival_tokens=1200, pressure_admission_deferrals=0))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root/'output'
        source = self.root/'azure.csv'
        epoch = datetime.datetime(2023,1,1)
        with source.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['TIMESTAMP','ContextTokens','GeneratedTokens'])
            for i in range(600):
                writer.writerow([(epoch+datetime.timedelta(seconds=.2*i)).isoformat(),448+(i%9)*16,128+(i%7)*96])
        self.config = yaml.safe_load(common.DEFAULT_CONFIG.read_text(encoding='utf-8'))
        self.config['workloads']['azure'].update(source_csv=str(source),request_count=600,warmup_requests=4)
        self.config['workloads']['capacity'].update(requests=80,warmup_requests=4)
        self.config['workloads']['mixed'].update(warmup_requests=4,capacity_phase_s=5)
        self.cfg = self.root/'config.yaml'
        self.cfg.write_text(yaml.safe_dump(self.config), encoding='utf-8')
        self.pin = patch.dict(common.AZURE_LLM_SOURCES['conversation'], sha256=common.sha(source))
        self.pin.start()
        self.addCleanup(self.pin.stop)

    def prepare(self):
        self.cfg.write_text(yaml.safe_dump(self.config), encoding='utf-8')
        return workloads.prepare(self.cfg, self.output)

    def evidence(self, high_pressure=True):
        manifest = self.prepare()
        job = experiment.calibration_job()
        folder = experiment.job_folder(self.output, job)
        common.freeze_json(folder/'execution.json', experiment.execution_spec(self.output, manifest, job))
        data = fake_result(common.read_trace(manifest['traces']['azure']['path']), high_pressure)
        common.freeze_json(folder/'result.json', data)
        return manifest, data

    def test_baselines_are_the_existing_definitions_and_no_static(self):
        config = common.load_config(common.DEFAULT_CONFIG)
        old = yaml.safe_load((common.LYRA/'f1_config_4090.yaml').read_text(encoding='utf-8'))
        for name in common.BASELINES:
            self.assertEqual(config['treatments'][name],old['treatments'][name])
        # Some machines keep an older F1 YAML without the full99 alias.
        full = copy.deepcopy(old['treatments']['full1'])
        full['args']['lyraserve_tail_admission_upper_ratio'] = .99
        self.assertEqual(config['treatments']['full99'], full)
        self.assertEqual(len(config['experiment']['methods']),6)
        self.config['treatments']['full99']['scheduling_policy']='static_threshold'
        self.cfg.write_text(yaml.safe_dump(self.config))
        with self.assertRaisesRegex(ValueError,'Fixed-threshold'):
            common.load_config(self.cfg)

    def test_official_first_6000_are_preserved_without_length_truncation(self):
        self.pin.stop()
        source = common.REPO/'benchmark_results/workloads/source/AzureLLMInferenceTrace_conv.csv'
        if not source.is_file():
            self.skipTest('Pinned official CSV not cached; no downloads during tests')
        manifest = workloads.prepare(common.DEFAULT_CONFIG, self.output)
        rows = common.read_trace(manifest['traces']['azure']['path'])
        self.assertEqual((len(rows),sum(not r['warmup'] for r in rows)),(6000,5940))
        self.assertEqual(rows[0]['request_id'],'azure-conversation-000000')
        self.assertEqual(rows[-1]['request_id'],'azure-conversation-005999')
        self.assertEqual(max(r['prompt_tokens']+r['output_tokens'] for r in rows),14089)
        original = common.load_azure_csv(source)[:6000]
        for row, raw in zip(rows,original):
            self.assertEqual((row['prompt_tokens'],row['output_tokens']),(raw.prompt_tokens,raw.output_tokens))
        self.assertAlmostEqual(rows[-1]['at_s'],3005.4650825,places=6)

    def test_capacity_matches_the_existing_frozen_length_and_arrival_sequence(self):
        self.config['workloads']['capacity']=yaml.safe_load(common.DEFAULT_CONFIG.read_text())['workloads']['capacity']
        manifest=self.prepare()
        actual=common.read_trace(manifest['traces']['capacity_knee']['path'])
        original=common.read_trace(common.LYRA/'motivation/traces/frozen/capacity_knee_validation.jsonl')
        for a,b in zip(actual,original,strict=True):
            for key in ('at_s','prompt_tokens','output_tokens','warmup'):
                self.assertEqual(a[key],b[key])

    def test_selection_is_observed_nonoverlapping_and_calibration_is_reused(self):
        self.evidence()
        manifest=experiment.select(self.output)
        selection=common.load_json(self.output/'selection.json')['selected']
        self.assertLessEqual(selection[0]['end_s'],selection[1]['slice_start_s'])
        self.assertTrue(all(r['pressure_confirmed'] for r in selection))
        self.assertEqual(len(experiment.jobs(manifest)),54)
        with patch.object(experiment.subprocess,'Popen',side_effect=AssertionError('No server may start')), redirect_stdout(io.StringIO()):
            experiment.execute_job(self.output,manifest,experiment.calibration_job())

    def test_missing_pressure_does_not_silently_produce_a_mixed_trace(self):
        self.evidence(False)
        with self.assertRaisesRegex(ValueError,'FCFS-confirmed'):
            experiment.select(self.output)
        self.assertFalse((self.output/'manifest.json').exists())
        self.assertFalse((self.output/'selection.json').exists())
        self.assertTrue((self.output/'selection_diagnostics.json').exists())

    def test_mixed_orders_keep_blocks_lengths_timing_and_single_warmup(self):
        self.config['workloads']['mixed']['orders']=[[0,1],[1,0]]
        self.evidence()
        manifest=experiment.select(self.output)
        azure={r['request_id']:r for r in common.read_trace(manifest['traces']['azure']['path'])}
        for name in ('mixed','mixed_02'):
            meta=manifest['traces'][name]
            rows=common.read_trace(meta['path'])
            self.assertEqual(sum(r['warmup'] for r in rows),4)
            self.assertEqual([p['kind'] for p in meta['phases']],['capacity','azure','capacity','azure','capacity'])
            for left,right in zip(meta['phases'],meta['phases'][1:]):
                self.assertEqual(left['end_s'],right['start_s'])
            for p in meta['phases']:
                cohort=[r for r in rows if r['phase']==p['name']]
                self.assertTrue(all(p['start_s'] <= r['at_s'] < p['end_s'] for r in cohort))
                if p['kind']=='azure':
                    expected=[r for r in azure.values() if p['source_start_s'] <= r['at_s'] < p['source_end_s']]
                    self.assertEqual([r['source_request_id'] for r in cohort],[r['request_id'] for r in expected])
                    for row in cohort:
                        source=azure[row['source_request_id']]
                        self.assertEqual((row['prompt_tokens'],row['output_tokens']),(source['prompt_tokens'],source['output_tokens']))
                        self.assertAlmostEqual(row['at_s']-p['start_s'],source['at_s']-p['source_start_s'],places=7)
        first=common.read_trace(manifest['traces']['mixed']['path'])
        second=common.read_trace(manifest['traces']['mixed_02']['path'])
        for phase in ('capacity_0','capacity_1','capacity_2'):
            self.assertEqual([(r['prompt_tokens'],r['output_tokens']) for r in first if r['phase']==phase],
                             [(r['prompt_tokens'],r['output_tokens']) for r in second if r['phase']==phase])

    def test_changed_inputs_trace_or_sources_are_rejected_on_resume(self):
        manifest=self.prepare()
        self.assertEqual(manifest,self.prepare())
        self.config['workloads']['azure']['arrival_scale']=.5
        with self.assertRaisesRegex(ValueError,'Frozen input changed'):
            self.prepare()
        digests=common.load_json(self.output/'source_sha256.json')
        digests['fake.py']='changed'
        (self.output/'source_sha256.json').write_text(json.dumps(digests))
        with self.assertRaisesRegex(ValueError,'sources changed'):
            experiment.check_frozen(self.output,True)

    def test_dry_run_never_starts_server_or_creates_execution_records(self):
        manifest=self.prepare()
        with patch.object(experiment.subprocess,'Popen',side_effect=AssertionError('No GPU')), redirect_stdout(io.StringIO()):
            experiment.run_jobs(self.output,manifest,experiment.select_jobs(manifest,'capacity'),True)
        self.assertFalse((self.output/'runs').exists())

    def test_runner_uses_existing_sse_replay_and_promotes_only_valid_results(self):
        manifest=self.prepare()
        job=experiment.select_jobs(manifest,'capacity', ['fcfs'],1)[0]
        trace=common.read_trace(manifest['traces'][job['profile']]['path'])
        folder=experiment.job_folder(self.output,job)
        calls=[]
        def replay(command,**kwargs):
            calls.append(command)
            self.assertEqual(Path(command[1]),common.RUNTIME/'replay_observed.py')
            common.freeze_json(folder/'result.json.partial',fake_result(trace))
        with patch.object(experiment.subprocess,'Popen',return_value=Mock()) as popen, \
             patch.object(experiment.subprocess,'run',side_effect=replay), \
             patch.object(experiment,'_wait_for_server'), patch.object(experiment,'_stop_server') as stop, \
             patch.object(experiment.socket,'socket'), redirect_stdout(io.StringIO()):
            experiment.execute_job(self.output,manifest,job)
        self.assertEqual(popen.call_count,1)
        self.assertEqual(stop.call_count,1)
        self.assertEqual(len(calls),1)
        self.assertTrue((folder/'result.json').exists())
        self.assertFalse((folder/'result.json.partial').exists())
        experiment.checked_result(self.output,manifest,job)

    def test_audit_rejects_missing_runs_and_reports_do_not_claim_full_completion(self):
        manifest,_=self.evidence()
        with self.assertRaisesRegex(ValueError,'Missing execution'):
            experiment.audit(self.output,'azure')
        result=report.collect(self.output,'azure',['fcfs'],1)
        self.assertTrue(result['selected_complete'])
        self.assertFalse(result['full_suite_complete'])
        self.assertEqual(result['suite_planned_runs'],54)

    def test_phase_cohorts_keep_cross_phase_completions_and_dispatch_delay(self):
        trace=[dict(request_id='a',phase='A',at_s=0.,prompt_tokens=16,output_tokens=4,warmup=False),
               dict(request_id='b',phase='B',at_s=1.,prompt_tokens=16,output_tokens=4,warmup=False)]
        data=fake_result(trace)
        data['requests'][0].update(started_offset_s=1.,ttft_s=1.5,finished_offset_s=4.)
        phases=[dict(name='A',kind='azure',start_s=0.,end_s=1.),dict(name='B',kind='capacity',start_s=1.,end_s=2.)]
        rows=report.phase_metrics(data,trace,phases,2.)
        self.assertEqual([r['requests'] for r in rows],[1,1])
        self.assertEqual([r['ttft_pass_count'] for r in rows],[0,1])
        self.assertEqual(rows[0]['e2e']['p95'],4.)

    def test_complete_suite_audit_and_report_cover_all_54_jobs(self):
        self.evidence()
        manifest=experiment.select(self.output)
        for job in experiment.jobs(manifest):
            folder=experiment.job_folder(self.output,job)
            if (folder/'result.json').exists():
                continue
            trace=common.read_trace(manifest['traces'][job['profile']]['path'])
            common.freeze_json(folder/'execution.json',experiment.execution_spec(self.output,manifest,job))
            common.freeze_json(folder/'result.json',fake_result(trace))
        with redirect_stdout(io.StringIO()):
            audit=experiment.audit(self.output,current_sources=True)
            result=report.analyze(self.output)
        self.assertEqual(audit['runs'],54)
        self.assertTrue(audit['full_plan_checked'])
        self.assertTrue(result['full_suite_complete'])
        self.assertEqual(result['completed_runs'],54)
        self.assertEqual(len(result['aggregates']),18)
        for row in result['rows']:
            self.assertEqual(sum(p['requests'] for p in row['phases']),row['requests'])
        self.assertTrue((self.output/'analysis/all_report.md').is_file())

    def test_corrupt_or_failed_replay_is_rejected(self):
        manifest,data=self.evidence()
        trace=common.read_trace(manifest['traces']['azure']['path'])
        path=self.root/'invalid.json'
        bads=[]
        for key,value in [('status',500),('ttft_s',None),('sse_gap_max_s',float('nan'))]:
            bad=copy.deepcopy(data);bad['requests'][0][key]=value;bads.append(bad)
        bad=copy.deepcopy(data);bad['requests'].pop();bads.append(bad)
        bad=copy.deepcopy(data);bad['z_timeseries'][0]['waiting_requests']=None;bads.append(bad)
        for bad in bads:
            path.write_text(json.dumps(bad))
            with self.assertRaises((AssertionError,ValueError)):
                common.validate_result(path,trace)


if __name__=='__main__':
    unittest.main()
