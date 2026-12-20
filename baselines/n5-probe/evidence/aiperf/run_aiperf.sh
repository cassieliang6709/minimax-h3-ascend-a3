#!/usr/bin/env bash
set -u
R=/mnt/workspace/runs/probe-aiperf
run() {
  bash /mnt/workspace/文生图/cannlab/n5_host_env.sh /mnt/workspace/aiperf-venv2/bin/python -m aiperf profile \
    --url http://127.0.0.1:18089 --model MiniMaxAI/MiniMax-H3-Image --tokenizer builtin \
    --endpoint-type image_generation --custom-dataset-type single_turn \
    --input-file /mnt/workspace/runs/public-inputs.jsonl --dataset-sampling-strategy sequential \
    --request-count 2 --concurrency 1 --workers-max 1 --request-timeout-seconds 1200 \
    --export-level raw --artifact-dir "$R/$1" --ui none --no-server-metrics --no-gpu-telemetry \
    > "$R/$1.log" 2>&1
  echo "$1 rc=$? $(date +%T)" >> "$R/steps.txt"
}
rm -rf "$R/warmup" "$R/measured"
run warmup
run measured
