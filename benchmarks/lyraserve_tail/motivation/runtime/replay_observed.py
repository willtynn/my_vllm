"""Existing replay protocol plus per-request observed SSE gap summaries."""
import asyncio
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_trace as base

original_send = base.send_request


async def send_observed(*args, **kwargs):
    result = await original_send(*args, **kwargs)
    intervals = result.get('_inter_token_latencies_s', [])
    result['nonempty_sse_events'] = len(intervals) + int(result.get('ttft_s') is not None)
    result['sse_gap_max_s'] = max(intervals, default=0.0)
    result['sse_gap_p95_s'] = base.percentile(intervals, .95) if intervals else 0.0
    # These are client event gaps, not a verified one-token-per-event ITL.
    return result


if __name__ == '__main__':
    # Avoid reusing idle sockets closed by the server, without retrying POSTs.
    base.aiohttp.TCPConnector = partial(base.aiohttp.TCPConnector, force_close=True)
    base.send_request = send_observed
    asyncio.run(base.replay(base.parse_args()))
