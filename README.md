# MindOCR OCR Backend

生产型 FastAPI OCR 后端，适配 MindOCR + Ascend NPU。

## 目录结构

```text
app/
  api/v1/              # HTTP 路由
  core/                # 配置、日志、全局状态
  mindocr/             # MindOCR 源码树（与 config.toml 中 mindocr_root 对应）
  models/              # 本地 det/rec/cls 权重（可选）
  schemas/             # Pydantic 请求/响应模型
  services/            # MindOCR 推理引擎封装
  utils/               # base64、图片处理工具
deploy/docker/         # Dockerfile 和 compose
scripts/               # 启动、压测、混淆脚本
runtime/               # 临时文件、日志、可视化输出
config.toml            # 实例、端口、NPU、模型参数
run.py                 # 服务入口
run_gateway.py         # 多 worker 统一入口
```

## 启动

```bash
conda activate mindocr
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

OCR_CONFIG=config.toml OCR_INSTANCE=npu0 bash scripts/run_one.sh
```

## 接口

```http
POST /ocr/prediction
```

请求：

```json
{
  "key": ["image"],
  "value": ["/9j/4AAQSkZJRgABAQ..."]
}
```

响应：

```json
{
  "err_no": 0,
  "err_msg": "",
  "value": [
    "[{\"text\":\"识别内容\",\"confidence\":0.956,\"text_region\":[[526,75],[665,75],[665,106],[526,106]]}]"
  ]
}
```

## 测试

```bash
python scripts/client_test.py http://127.0.0.1:8866/ocr/prediction /root/workspaces/zhangs/ocr/截屏.png
```

## 压测

```bash
python scripts/benchmark.py http://127.0.0.1:8866/ocr/prediction /root/workspaces/zhangs/ocr/截屏.png 100 1
```

## 多实例

同一张 NPU 上拉起多个 worker，并通过单一入口端口做轮询负载均衡：

```bash
OCR_CONFIG=config.toml OCR_GROUP=npu0 bash scripts/run_group.sh
```

默认 `npu0` 组会启动：

- gateway：`8866`
- worker：`8868`、`8869`，都绑定 `device_id=0`

客户端只需要访问 gateway：

```bash
python scripts/client_test.py http://127.0.0.1:8866/ocr/prediction tests/截屏.png
```

跨 NPU 直接拉起多个独立端口仍然可用：

```bash
OCR_CONFIG=config.toml bash scripts/run_multi.sh npu0 npu1
```

## PyArmor

```bash
pip install pyarmor -i https://pypi.tuna.tsinghua.edu.cn/simple
bash scripts/build_pyarmor.sh
cd dist_obf
OCR_CONFIG=config.toml OCR_INSTANCE=npu0 bash scripts/run_one.sh
```

## Docker

先准备一个包含 Ascend CANN、MindSpore、MindOCR 的基础镜像，例如：

```text
ascend-mindspore-mindocr:latest
```

然后：

```bash
cd deploy/docker
docker compose up -d --build
```

## 重要说明

- 模型在 FastAPI lifespan 中初始化一次。
- 单 worker 内部仍通过锁串行执行 MindOCR，避免 MindSpore 图对象并发不安全。
- 同卡高并发推荐 `scripts/run_group.sh`：多个 worker 进程绑定同一个 NPU，gateway 统一轮询转发。
- 跨卡扩展可继续使用多进程/多容器，每个绑定不同 NPU 或不同端口。
- `scripts/run_one.sh` 会先 source CANN，再把 MindOCR 的 utils 路径放到 `PYTHONPATH` 前面，避免 Ascend `te/utils` 抢包。
