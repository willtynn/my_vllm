"""Explain SLO ranking with matched requests and burst positions, without changing results."""
import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def analyze(root, plots=False):
    rows=json.loads((root/'analysis/summary.json').read_text())['rows']
    metadata={}
    for part in ('synthetic','supplement'):
        p=root/part/'suite.json'
        if p.exists():
            metadata.update({k:v['validation'] for k,v in json.loads(p.read_text())['traces'].items()})
    pairs=defaultdict(dict)
    for r in rows:
        if r['profile'] in metadata and 'active_periods' in metadata[r['profile']]['profile'] and r['method'] in ('static90','static99'):
            pairs[(r['profile'],r['run'])][r['method']]=r
    results=[]
    for (profile,run),methods in sorted(pairs.items()):
        if set(methods)!= {'static90','static99'}:continue
        assert methods['static90']['trace_sha256']==methods['static99']['trace_sha256']
        meta=metadata[profile];p=meta['profile'];period=p['period_s'];span=p['active_periods']+p['idle_periods']
        cycles=192/(period*span)
        if cycles!=int(cycles):continue
        requests={}
        for method,row in methods.items():
            data=json.loads(Path(row['result']).read_text())
            requests[method]={r['request_id']:r for r in data['requests'] if not r['warmup']
                              and r['at_s'] < meta['measurement_start_s']+192}
        assert requests['static90'].keys()==requests['static99'].keys()
        assert len(requests['static90'])==1642
        slots=[dict(both=0,only90=0,only99=0,neither=0) for _ in range(p['active_periods'])]
        for key,r90 in requests['static90'].items():
            r99=requests['static99'][key]
            assert (r90['at_s'],r90['prompt_tokens'],r90['output_tokens'])==(r99['at_s'],r99['prompt_tokens'],r99['output_tokens'])
            a=r90['ttft_s']+r90['started_offset_s']-r90['at_s']<=2
            b=r99['ttft_s']+r99['started_offset_s']-r99['at_s']<=2
            slot=int((r90['at_s']-meta['measurement_start_s'])/period)%span
            assert slot<len(slots)
            category='both' if a and b else ('only90' if a else ('only99' if b else 'neither'))
            slots[slot][category]+=1
        counts={key:sum(s[key] for s in slots) for key in slots[0]}
        result=dict(profile=profile,run=run,requests=1642,horizon_s=192,cycles=int(cycles),
                    train_period_s=period*span,counts=counts,slots=slots,
                    goodput90_minus99=(counts['only90']-counts['only99'])/192,
                    pass_per_train={m:[(s['both']+s['only'+m])/cycles for s in slots] for m in ('90','99')})
        results.append(result)
    output=root/'analysis'
    (output/'burst_structure.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    text=['# 突发位置与 SLO 边界', '',
          '比较同一 Trace、同一轮次、前 192 秒的同一批 1642 个请求。',
          '净 goodput 差 =（仅 0.90 达标的请求数 − 仅 0.99 达标的请求数）/192 秒。',
          '这分解的是 TTFT SLO 结果，不是对排队、重算和执行耗时的因果归因。', '',
          '|Trace|轮次|都达标|仅90达标|仅99达标|都不达标|90−99 goodput|90 每组第1/2/3次突发达标数|99 每组第1/2/3次突发达标数|',
          '|---|---|---:|---:|---:|---:|---:|---|---|']
    for r in results:
        c=r['counts'];a='/'.join(f'{v:.2f}' for v in r['pass_per_train']['90']);b='/'.join(f'{v:.2f}' for v in r['pass_per_train']['99'])
        text.append(f"|{r['profile']}|{r['run']}|{c['both']}|{c['only90']}|{c['only99']}|{c['neither']}|{r['goodput90_minus99']:.4f}|{a}|{b}|")
    (output/'burst_structure.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    if plots and results:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42})
        order=[p for p in ('burst_train','burst_train_1p5x','burst_train_2x','burst_train_compact_1p5x') if any(r['profile']==p for r in results)]
        fig,axes=plt.subplots(1,len(order),figsize=(4*len(order),3.8),sharey=True,squeeze=False,constrained_layout=True)
        for ax,profile in zip(axes[0],order):
            observations=[r for r in results if r['profile']==profile]
            bottom=[0.,0.]
            for slot,color in enumerate(('#4974A5','#E5A34C','#5D9F78')):
                heights=[statistics.mean(r['pass_per_train'][m][slot] for r in observations) for m in ('90','99')]
                ax.bar([0,1],heights,bottom=bottom,color=color,width=.6,label=f'Burst {slot+1}')
                bottom=[a+b for a,b in zip(bottom,heights)]
            ax.set(xticks=[0,1],xticklabels=['Threshold 0.90','Threshold 0.99'],
                   title=f"{profile}\n{observations[0]['train_period_s']:g} s/train; {len(observations)} run(s)")
            ax.grid(axis='y',alpha=.2)
        axes[0,0].set_ylabel('TTFT <= 2 s requests per complete train')
        axes[0,-1].legend(fontsize=8)
        for ext in ('png','pdf'):fig.savefig(output/f'burst_positions.{ext}',dpi=200)
        plt.close(fig)
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('benchmark_results/4090/motivation_20260920'))
    p.add_argument('--plots',action='store_true')
    a=p.parse_args();analyze(a.root,a.plots)
