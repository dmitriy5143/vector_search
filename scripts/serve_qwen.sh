#!/bin/sh
set -eu
server=${LLAMA_SERVER:-llama-server}
weights=${QWEN_GGUF:?"Set QWEN_GGUF to the local path of the Qwen GGUF file"}
exec "$server" -m "$weights" --alias "${QWEN_MODEL:-qwen3.6-27b}" \
  --host 127.0.0.1 --port "${QWEN_PORT:-18089}" --ctx-size 32768 --parallel 4 \
  --gpu-layers 99 --flash-attn on --cache-ram 512 --jinja --reasoning off \
  --offline --no-webui --no-slots --cors-origins localhost
