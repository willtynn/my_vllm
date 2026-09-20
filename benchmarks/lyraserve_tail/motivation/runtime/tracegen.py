"""Create paired screening traces and independent 2,000-request validation traces."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import yaml


def write_frozen(path, text):
    """Do not silently change a trace/config after treatments have used it."""
    payload = text.encode('utf-8')
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'Existing artifact differs: {path}; use a new output directory')
        return
    path.write_bytes(payload)


def method_name(prefix, value, width):
    scaled = value * 100
    if math.isclose(scaled, round(scaled), rel_tol=0, abs_tol=1e-9):
        return f'{prefix}{round(scaled):0{width}d}'
    return prefix + format(scaled, '.12g').replace('.', 'p')


def make_trace(profile, count, warmup, seed, path, max_model_len=8192):
    arrival_rng=random.Random(seed)
    length_rng=random.Random(seed+1)
    rows=[]
    for i in range(warmup):
        rows.append(dict(request_id=f'{path.stem}-{i:06d}',at_s=i/10,
                         prompt_tokens=128,output_tokens=32,warmup=True,phase='warmup'))
    start=warmup/10+2
    kinds=profile['types']; total=sum(k['weight'] for k in kinds)
    assert total>0 and all(k['weight']>0 for k in kinds)
    rate=profile['rps'];jitter=profile.get('arrival_jitter',.1)
    assert rate>0 and 0<=jitter<.5
    spread=profile.get('length_jitter',0)
    assert 0<=spread<1
    for i in range(count):
        logical=(i+arrival_rng.uniform(0,jitter))/rate
        if 'period_s' in profile:
            period=profile['period_s'];duty=profile['duty_cycle']
            assert period>0 and 0<duty<=1
            cycle=math.floor(logical/period)
            if 'active_periods' in profile:
                active=profile['active_periods'];idle=profile['idle_periods']
                assert isinstance(active,int) and active>0 and isinstance(idle,int) and idle>=0
                cycle+=(cycle//active)*idle
            logical=cycle*period+(logical%period)*duty
        kind=length_rng.choices(kinds,weights=[k['weight'] for k in kinds],k=1)[0]
        p=max(16,round(kind['prompt_tokens']*length_rng.uniform(1-spread,1+spread)/16)*16)
        o=max(1,round(kind['output_tokens']*length_rng.uniform(1-spread,1+spread)))
        assert p+o<=max_model_len
        rows.append(dict(request_id=f'{path.stem}-{len(rows):06d}',at_s=round(start+logical,8),
                         prompt_tokens=p,output_tokens=o,warmup=False,phase=profile['name']))
    assert len(rows)==count+warmup
    assert all(a['at_s']<b['at_s'] for a,b in zip(rows,rows[1:]))
    path.parent.mkdir(parents=True,exist_ok=True)
    write_frozen(path, ''.join(json.dumps(r)+'\n' for r in rows))
    meta=dict(profile=profile,seed=seed,requests=len(rows),measured_requests=count,
              measurement_start_s=start,last_arrival_s=rows[-1]['at_s'],
              sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    write_frozen(path.with_suffix('.meta.json'), json.dumps(meta,indent=2))
    return meta
