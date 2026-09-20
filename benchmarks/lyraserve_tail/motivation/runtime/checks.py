"""Shared immutable-input and request-integrity checks; no GPU dependencies."""
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(path, payload):
    path = Path(path)
    if isinstance(payload, str):
        payload = payload.encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'Frozen input changed: {path}; use a new output directory')
    else:
        path.write_bytes(payload)


def freeze_json(path, data):
    freeze(path, json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def read_trace(path):
    rows = [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]
    assert rows and len({r['request_id'] for r in rows}) == len(rows), path
    assert all(math.isfinite(r['at_s']) and r['at_s'] >= 0 and
               isinstance(r['prompt_tokens'], int) and r['prompt_tokens'] > 0 and
               isinstance(r['output_tokens'], int) and r['output_tokens'] > 0 and
               isinstance(r['warmup'], bool) for r in rows), path
    assert all(a['at_s'] < b['at_s'] for a, b in zip(rows, rows[1:])), path
    assert any(not r['warmup'] for r in rows), path
    return rows


def validate_result(path, trace):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    expected = {r['request_id']: r for r in trace}
    actual = data['requests']
    assert len(actual) == len(expected), f'Incomplete request count: {path}'
    assert {r['request_id'] for r in actual} == set(expected), f'Request IDs differ: {path}'
    for row in actual:
        source = expected[row['request_id']]
        for key in ('at_s', 'prompt_tokens', 'output_tokens', 'warmup'):
            assert row[key] == source[key], (path, key)
        assert row['status'] == 200, (path, row['request_id'], row['status'])
        for key in ('ttft_s', 'sse_gap_max_s', 'started_offset_s', 'finished_offset_s'):
            assert isinstance(row.get(key), (int, float)) and math.isfinite(row[key]), (path, key)
        assert row['ttft_s'] >= 0 and row['sse_gap_max_s'] >= 0
        assert row['finished_offset_s'] >= row['started_offset_s']
    assert isinstance(data.get('summary'), dict) and isinstance(data.get('attribution'), dict)
    assert data.get('z_timeseries'), f'Missing resource samples: {path}'
    return data
