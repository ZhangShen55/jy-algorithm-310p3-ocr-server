import base64
import concurrent.futures
import statistics
import sys
import time

import requests

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8866/ocr/prediction"
image_path = sys.argv[2] if len(sys.argv) > 2 else "/root/workspaces/zhangs/ocr/截屏.png"
total = int(sys.argv[3]) if len(sys.argv) > 3 else 100
workers = int(sys.argv[4]) if len(sys.argv) > 4 else 1

with open(image_path, "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

payload = {"key": ["image"], "value": [image_b64]}


def one():
    t0 = time.perf_counter()
    r = requests.post(url, json=payload, timeout=120)
    cost = time.perf_counter() - t0
    r.raise_for_status()
    body = r.json()
    if body.get("err_no") != 0:
        raise RuntimeError(body)
    return cost


t0 = time.perf_counter()
costs = []
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
    for cost in ex.map(lambda _: one(), range(total)):
        costs.append(cost)
wall = time.perf_counter() - t0

print(f"total={total}, workers={workers}")
print(f"wall={wall:.3f}s, qps={total / wall:.3f}")
print(f"latency avg={statistics.mean(costs):.3f}s p50={statistics.median(costs):.3f}s max={max(costs):.3f}s")
