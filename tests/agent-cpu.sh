#!/usr/bin/env bash
# Agent CPU with N 1080p50 host flows, each read by one GPU reader:
#   tests/agent-cpu.sh <image> [N] [seconds]
set -euo pipefail
IMG=${1:?image}; N=${2:-7}; SECS=${3:-40}
D=/dev/shm/gfc; P=gfc
sudo docker rm -f $(sudo docker ps -aq --filter label=$P=1) >/dev/null 2>&1 || true
sudo rm -rf $D; sudo install -d -o 1000 -g 1000 -m 2775 $D
R="sudo docker run -d --label $P=1 --init --network none --user 1000:1000 -v $D:/mxg"
G="--runtime nvidia --gpus all"
T="--entrypoint /opt/mxl-gpu/bin/mxl-gpu-test"
for k in $(seq 1 $N); do
  f=$(printf "5fbec3b1-1b0f-417d-9059-8b94a47101%02d" $k)
  $R --name $P-w$k $T $IMG host-writer --domain /mxg --flow $f >/dev/null
done
sleep 1
$R $G --name $P-agent $IMG --domain /mxg --stats-s 5 >/dev/null
for k in $(seq 1 $N); do
  f=$(printf "5fbec3b1-1b0f-417d-9059-8b94a47101%02d" $k)
  $R $G --name $P-r$k $T $IMG gpu-reader --domain /mxg --flow $f --name r$k >/dev/null
done
sleep 15
cpu=()
for s in $(seq 1 $((SECS / 5))); do
  cpu+=($(sudo docker stats --no-stream --format '{{.CPUPerc}}' $P-agent | tr -d '%'))
  sleep 4
done
echo "agent CPU % samples: ${cpu[*]}"
sudo docker logs --tail 1 $P-agent 2>&1 | python3 -c "import sys,json; r=json.loads(sys.stdin.read()); print('tail p50/p99 ms per copy:', [(c['tail_p50_ms'], c['tail_p99_ms'], c['uploads']) for c in r['copies']])"
for k in 1 $N; do sudo docker logs --tail 1 $P-r$k 2>&1 | cut -c1-200; done
sudo docker rm -f $(sudo docker ps -aq --filter label=$P=1) >/dev/null; sudo rm -rf $D
