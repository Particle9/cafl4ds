#!/bin/bash
# P1.1.1, audit C6 follow-up (2026-12-02): the recovery pass from queue5's dial states again, at the dial's own lr (1e-4)
# instead of the walk's (3e-5). Tests whether alpha 1's slow reversion at 3e-5 is only because it was built at a higher
# rate. Starts once queue5 exits ($1 = its PID). One card per alpha.
# Run from the repo root. Dry run: OUT=$(mktemp -d) LAUNCH=echo bash queue6.sh
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; BDD=$SHARE/data/bdd100k
OUT=${OUT:-outputs/p111}; C6=c6
LAUNCH=${LAUNCH:-./scripts/run_gaudi_dev.sh}
DIET="data=bdd data.split=val data.min_canary_count=50 bdd_root=$BDD device=hpu img_size=224 encoder=vit_b16_mae \
 stream.support_per_canary=45 stream.query_per_canary=45 stream.stratify_canary=true stream.well_fraction=0.5 \
 stream.select_support_per_canary=150 stream.select_query_per_canary=150 stream.well_overlap=0.0 \
 gate_arms=false eval_every=1 study=P1.1.1 backbone=je well=wells/p110_deep/je_o0.0.pt seeds=[0,1,2]"
mkdir -p $OUT/logs
run() { card=$1; name=$2; shift 2
  if [ -f $OUT/$name/corpus/manifest.json ]; then echo "$(date +%F\ %T) skip $name (done)" >> $OUT/logs/progress.txt; return 0; fi
  echo "$(date +%F\ %T) start $name (card $card)" >> $OUT/logs/progress.txt
  $LAUNCH -m $SHARE:$SHARE gaudi-env-cafl4ds:latest $card \
    python scripts/run_deploy_harness.py $DIET "$@" hydra.run.dir=$OUT/$name > $OUT/logs/$(echo $name | tr / _).log 2>&1
  rc=$?; echo "$(date +%F\ %T) end $name rc=$rc" >> $OUT/logs/progress.txt; return $rc
}
arm() { card=$1; a=$2; dial=$C6/dial_iid_alpha${a}_lr1e-4
  for state in step00100 final; do
    run $card $C6/recover_lr1e-4_alpha${a}_$state optim.lr=1e-4 recovery_steps=60 \
      "resume.checkpoint='$OUT/$dial/checkpoints/s{seed}/$state.pt'"
  done
}
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 30; done
arm 0 1.0 & arm 1 0.0 & wait
echo "$(date +%F\ %T) queue6 done" >> $OUT/logs/progress.txt
