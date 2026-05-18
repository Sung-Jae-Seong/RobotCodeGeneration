FROM vllm/vllm-openai:v0.18.0

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_ROOT_USER_ACTION=ignore
ENV PYTHONUNBUFFERED=1

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl wget build-essential python3-dev pkg-config zip unzip \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel packaging ninja \
    && python3 -m pip install --no-cache-dir \
    peft==0.18.1 \
    accelerate==1.13.0 \
    bitsandbytes==0.49.2 \
    safetensors==0.7.0 \
    sentencepiece==0.2.1 \
    protobuf==6.33.6 \
    tokenizers==0.22.2 \
    pyyaml==6.0.3 \
    requests==2.32.5

RUN python3 - <<'PY'
import torch
import transformers
import vllm
import peft
import bitsandbytes

print("torch", torch.__version__, torch.version.cuda)
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
print("peft", peft.__version__)
print("bitsandbytes", bitsandbytes.__version__)
PY

ENTRYPOINT []
CMD ["/bin/bash"]
