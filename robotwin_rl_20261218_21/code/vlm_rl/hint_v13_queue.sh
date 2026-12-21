#!/bin/bash
# v13 formal experiment queue: modes vlm/truth/random x seeds 0-5, 1.5M steps each.
# Batch 1 = seeds 0-2 (9 runs), batch 2 = seeds 3-5 (9 runs), batch 2 starts after batch 1 exits.
# The none group is v12 (staged_v12_s*_fast_20261221), shown bit-identical to --hint none.
cd /data/lzhaowang/robotwin_vlm_rl_20261216 && source local.sh
set +e
cd vlm_rl
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 RT_FAST_STATE=1 RT_VISUAL_ROBOT=1
TAG=20261221
Q=runs/hint_v13_queue_$TAG.txt

run_batch() {
  pids=()
  for s in "$@"; do
    for m in vlm truth random; do
      n=runs/hint_v13_${m}_s${s}_$TAG
      if [ -e "$n" ]; then echo "$(date '+%F %T') skip existing $n" >> $Q; continue; fi
      if [ "$m" = vlm ]; then gpu=4; else gpu=0; fi
      CUDA_VISIBLE_DEVICES=$gpu "$PY" staged_hint_v13.py --out $n --hint $m --seed $s \
        --vlm-url http://127.0.0.1:18086/v1 > $n.log 2>&1 < /dev/null &
      pids+=($!)
      echo "$(date '+%F %T') start $n pid=$! gpu=$gpu" >> $Q
    done
  done
  for p in "${pids[@]}"; do wait $p; echo "$(date '+%F %T') exit pid=$p code=$?" >> $Q; done
}

echo "$(date '+%F %T') queue start pid=$$" >> $Q
run_batch 0 1 2
echo "$(date '+%F %T') batch1 done; load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q
run_batch 3 4 5
echo "$(date '+%F %T') queue done" >> $Q
