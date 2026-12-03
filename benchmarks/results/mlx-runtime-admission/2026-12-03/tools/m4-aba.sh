#!/bin/zsh
# A-B-A greedy 27B comparison of MLX 0.32.4 and 0.32.5 servers, 150 s rest between arms.
D=$HOME/tmp/mlx0325-probe
PY=$D/venv-0.32.5/bin/python
PACK=$HOME/build/packs/ax-qwen38-27b-mxfp4-b2c5354f
PORT=58325
arm() {
  local tag=$1 ver=$2
  print -- "== $tag mlx=$ver $(date) load=$(sysctl -n vm.loadavg)"
  ( export RUST_LOG=info
    nohup $D/bin-$ver/ax-engine-server --host 127.0.0.1 --port $PORT --mlx --model-id m27 \
      --mlx-model-artifacts-dir $PACK --max-concurrent-requests 1 --mlx-mtp-policy disabled \
      --disable-ngram-acceleration --stream-experts off > $D/serve-$tag.log 2>&1 < /dev/null & )
  local n=0
  until grep -q listening $D/serve-$tag.log || (( n > 200 )); do sleep 2; n=$((n+1)); done
  grep -q listening $D/serve-$tag.log || { print "server $tag did not start"; tail -5 $D/serve-$tag.log; exit 1; }
  $PY -I $D/greedy27.py $PORT m27 256 $D/greedy-$tag.json
  kill $(lsof -nP -tiTCP:$PORT -sTCP:LISTEN); sleep 10
}
arm a1 0.32.4; sleep 150
arm b1 0.32.5; sleep 150
arm a2 0.32.4
print ABA_DONE $(date)
