import base64
import json
import sys

import requests

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8866/ocr/prediction"
image_path = sys.argv[2] if len(sys.argv) > 2 else "/root/workspaces/zhangs/ocr/截屏.png"

with open(image_path, "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

payload = {"key": ["image"], "value": [image_b64]}
resp = requests.post(url, json=payload, timeout=120)
print(resp.status_code)
print(json.dumps(resp.json(), ensure_ascii=False, indent=2))
