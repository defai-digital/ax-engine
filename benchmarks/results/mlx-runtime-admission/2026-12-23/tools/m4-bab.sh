#!/bin/zsh
# A-B-A greedy 27B comparison of MLX 0.32.5 and 0.33.0 servers.
# usage: m4-aba.sh <direct|mtp|dflash2> [smoke]; 150 s rest between arms.
D=$HOME/build/ax-mlx-0330-20261223
PY=$D/venv-0.33.0/bin/python
PACK=$HOME/build/packs/ax-qwen38-27b-mxfp4-b2c5354f
DRAFTER=$HOME/build/drafters/z-lab-qwen38-27b-dflash2
PORT=58330
MODE=$1
arm() {
  local tag=$1 ver=$2
  local log=$D/ev/serve-$MODE-$tag.log
  print -- "== $MODE-$tag mlx=$ver $(date) load=$(sysctl -n vm.loadavg)"
  local -a flags
  if [[ $MODE == direct ]]; then flags=(--mlx-mtp-policy disabled --disable-ngram-acceleration)
  else flags=(--mlx-mtp-policy required); fi
  ( export RUST_LOG=info
    if [[ $MODE == dflash2 ]]; then export AX_MLX_DFLASH2_DIR=$DRAFTER; else export AX_MLX_DFLASH2=0; fi
    nohup $D/bin-$ver/ax-engine-server --host 127.0.0.1 --port $PORT --mlx --model-id m27 \
      --mlx-model-artifacts-dir $PACK --max-concurrent-requests 1 $flags \
      --stream-experts off > $log 2>&1 < /dev/null & )
  local n=0
  until grep -q listening $log || (( n > 200 )); do sleep 2; n=$((n+1)); done
  grep -q listening $log || { print "server $tag did not start"; tail -5 $log; exit 1; }
  $PY -I $D/tools/greedy27.py $PORT m27 256 $D/ev/greedy-$MODE-$tag.json
  curl -s localhost:$PORT/metrics | grep -E '^ax_engine_(mtp_|speculative_)' > $D/ev/metrics-$MODE-$tag.txt
  kill $(lsof -nP -tiTCP:$PORT -sTCP:LISTEN); sleep 10
}
if [[ $2 == smoke ]]; then arm smoke 0.33.0; exit 0; fi
arm b2 0.33.0; sleep 150
arm a3 0.32.5; sleep 150
arm b3 0.33.0
print BAB_DONE $MODE $(date)
