"""Freeze and run the explicitly recorded follow-up to the negative burst-size result."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'kv_threshold_sweep'))
from generate_suite import generate,write_frozen


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('benchmark_results/4090/motivation_20260920'))
    p.add_argument('--plan',type=Path,default=Path('benchmarks/lyraserve_tail/motivation/supplement.json'))
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();plan=json.loads(a.plan.read_text())
    frozen=a.root/'supplement_plan.json';write_frozen(frozen,json.dumps(plan,indent=2))
    design=a.root/'supplement_design.json';write_frozen(design,json.dumps(plan['design'],indent=2))
    base=json.loads((a.root/'plan.json').read_text())['base_config']
    generate(design,Path(base),a.root/'supplement')
    suite=json.loads((a.root/'supplement/suite.json').read_text())
    original=Path(suite['traces']['burst_train']['validation']['path'])
    previous=Path('benchmark_results/4090/kv_threshold_train_20260920/workload/burst_train_validation.jsonl')
    assert original.read_bytes()==previous.read_bytes(),'Original reference changed'
    wide=json.loads((a.root/'synthetic/suite.json').read_text())['traces']['burst_train_1p5x']['validation']
    compact=suite['traces']['burst_train_compact_1p5x']['validation']
    left=[json.loads(s) for s in Path(wide['path']).read_text().splitlines()]
    right=[json.loads(s) for s in Path(compact['path']).read_text().splitlines()]
    for x,y in zip(left,right,strict=True):
        assert (x['prompt_tokens'],x['output_tokens'],x['warmup'])==(y['prompt_tokens'],y['output_tokens'],y['warmup'])
        if not x['warmup']:
            # Train phase is identical; only the second/third pulse moves 4/8 s earlier.
            delta=x['at_s']-y['at_s']
            assert min(abs(delta-k) for k in (0,4,8))<1e-6
    if a.prepare_only:return
    for profile,methods in plan['methods'].items():
        assert len(set(methods))==len(methods)
        assert set(methods)<=set(suite['static_treatments']+['fcfs'])
        cmd=[sys.executable,'benchmarks/lyraserve_tail/kv_plateau/run.py',
             '--config',suite['config'],'--trace',suite['traces'][profile]['validation']['path'],
             '--output-dir',str(a.root/'supplement/repeat_01'/profile)]
        for method in methods:cmd+=['--treatment',method]
        print('JOB',json.dumps(cmd),flush=True)
        subprocess.run(cmd+(['--dry-run'] if a.dry_run else []),check=True)


if __name__=='__main__':main()
