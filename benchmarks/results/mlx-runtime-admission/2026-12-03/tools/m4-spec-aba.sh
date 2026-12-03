#!/bin/zsh
# A-B-A greedy 27B comparison of MLX 0.32.4 and 0.32.5 servers with
# speculative decoding on. usage: m4-spec-aba.sh <mtp|dflash2> [smoke]
# 150 s rest between arms; records draft/accept counters from /metrics.
D=$HOME/tmp/mlx0325-probe
PY=$D/venv-0.32.5/bin/python
PACK=$HOME/build/packs/ax-qwen38-27b-mxfp4-b2c5354f
DRAFTER=$HOME/build/drafters/z-lab-qwen38-27b-dflash2
PORT=58325
MODE=$1
arm() {
  local tag=$1 ver=$2
  print -- "== $MODE-$tag mlx=$ver $(date) load=$(sysctl -n vm.loadavg)"
  ( export RUST_LOG=info
    if [[ $MODE == dflash2 ]]; then export AX_MLX_DFLASH2_DIR=$DRAFTER; else export AX_MLX_DFLASH2=0; fi
    nohup $D/bin-$ver/ax-engine-server --host 127.0.0.1 --port $PORT --mlx --model-id m27 \
      --mlx-model-artifacts-dir $PACK --max-concurrent-requests 1 --mlx-mtp-policy required \
      --stream-experts off > $D/serve-$MODE-$tag.log 2>&1 < /dev/null & )
  local n=0
  until grep -q listening $D/serve-$MODE-$tag.log || (( n > 200 )); do sleep 2; n=$((n+1)); done
  grep -q listening $D/serve-$MODE-$tag.log || { print "server $tag did not start"; tail -5 $D/serve-$MODE-$tag.log; exit 1; }
  $PY -I $D/greedy27.py $PORT m27 256 $D/greedy-$MODE-$tag.json
  curl -s localhost:$PORT/metrics | grep -E '^ax_engine_(mtp_|speculative_)' > $D/metrics-$MODE-$tag.txt
  print -- "metrics: $(grep -E '^ax_engine_(mtp_(draft|accepted)_tokens_total|speculative_accepted_tokens_total)' $D/metrics-$MODE-$tag.txt | tr '\n' ' ' | cut -c1-500)"
  kill $(lsof -nP -tiTCP:$PORT -sTCP:LISTEN); sleep 10
}
if [[ $2 == smoke ]]; then
  arm smoke 0.32.5
  exit 0
fi
arm a1 0.32.4; sleep 150
arm b1 0.32.5; sleep 150
arm a2 0.32.4
print ABA_DONE $MODE $(date)
