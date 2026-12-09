#!/usr/bin/env bash
# 0.2 on a GPU host: rings grow when a reader asks for more, host grains on demand.
#   tests/grow-and-host.sh <image>
set -euo pipefail
IMG=${1:?image}; D=/dev/shm/gfg; P=gfg
A=5fbec3b1-1b0f-417d-9059-8b94a4710201   # host writer (agent fills its copy)
B=5fbec3b1-1b0f-417d-9059-8b94a4710202   # GPU-only writer, host grains on demand
sudo docker rm -f $(sudo docker ps -aq --filter label=$P=1) >/dev/null 2>&1 || true
sudo rm -rf $D; sudo install -d -o 1000 -g 1000 -m 2775 $D
R="sudo docker run -d --label $P=1 --init --network none --user 1000:1000 -v $D:/mxg"
G="--runtime nvidia --gpus all"; T="--entrypoint /opt/mxl-gpu/bin/mxl-gpu-test"
$R --name $P-wa $T $IMG host-writer --domain /mxg --flow $A >/dev/null
$R $G --name $P-wb $T $IMG gpu-writer --domain /mxg --flow $B --host on-demand >/dev/null
sleep 1
$R $G --name $P-agent $IMG --domain /mxg --stats-s 5 >/dev/null
$R $G --name $P-ra8 $T $IMG gpu-reader --domain /mxg --flow $A --name ra8 >/dev/null
$R $G --name $P-rb8 $T $IMG gpu-reader --domain /mxg --flow $B --name rb8 --fallback off >/dev/null
sleep 8
echo "== a recorder asks for 15 slots on both flows"
$R $G --name $P-ra15 $T $IMG gpu-reader --domain /mxg --flow $A --name ra15 --slots 15 >/dev/null
$R $G --name $P-rb15 $T $IMG gpu-reader --domain /mxg --flow $B --name rb15 --slots 15 --fallback off >/dev/null
sleep 10
echo "== a core reader of the GPU-only flow starts, then stops"
$R --name $P-hb $T $IMG host-reader --domain /mxg --flow $B --name hb >/dev/null
sleep 6; sudo docker stop -t 2 $P-hb >/dev/null; sleep 4
echo "--- agent"; sudo docker logs $P-agent 2>&1 | grep -E '"ev":"copy-(start|grow|end)"' | cut -c1-230
echo "--- gpu writer"; sudo docker logs $P-wb 2>&1 | grep -E '"ev":"(filling|grown|host-demand)"' | cut -c1-200
for c in ra8 ra15 rb8 rb15; do
  sudo docker logs $P-$c 2>&1 | python3 -c "
import sys,json
rs=[json.loads(l) for l in sys.stdin if l.startswith('{')]
st=[r for r in rs if 'dev_ok' in r]; ev=[r['ev'] for r in rs if 'ev' in r]
k=lambda n: sum(r[n] for r in st)
print('$c', 'seconds',len(st),'dev_ok',k('dev_ok'),'fb_ok',k('fb_ok'),'missed',k('missed'),'corrupt',k('corrupt'),'imports',ev.count('import'))"
done
sudo docker logs $P-hb 2>&1 | grep -E 'first-valid|"valid"' | head -3 | cut -c1-160
sudo docker logs $P-wb 2>&1 | grep '"published"' | python3 -c "
import sys,json
rs=[json.loads(l) for l in sys.stdin]
print('gpu writer: published',sum(r['published'] for r in rs),'host valid',sum(r['host_valid'] for r in rs),'host invalid',sum(r['host_invalid'] for r in rs))"
sudo docker rm -f $(sudo docker ps -aq --filter label=$P=1) >/dev/null; sudo rm -rf $D
