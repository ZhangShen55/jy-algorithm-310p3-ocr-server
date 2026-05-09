ARG BASE_IMAGE=ascend-mindspore-mindocr:latest

FROM ${BASE_IMAGE} AS builder
WORKDIR /build
COPY . /build
RUN pip install pyarmor -i https://pypi.tuna.tsinghua.edu.cn/simple && bash scripts/build_pyarmor.sh

FROM ${BASE_IMAGE}
WORKDIR /app
COPY --from=builder /build/dist_obf /app
RUN pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

ENV OCR_CONFIG=/app/config.toml
ENV PYTHONUNBUFFERED=1

EXPOSE 8866
CMD ["bash", "scripts/run_one.sh"]
