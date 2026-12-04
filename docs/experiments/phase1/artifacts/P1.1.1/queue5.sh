#!/bin/bash
# P1.1.1, audit C6 (2026-12-02): the reversion's collapse control. Re-runs the warm collapse dial's IID branch (alpha 1.0
# and its alpha 0 twin, lr 1e-4, from step 65, seeds 0-2), keeping checkpoints before step 100 (alpha 1 at about the
# walk's projector compression) and at the end (full strength). Each saved state then gets the recovery pass the walk
# got: 60 well-pool steps at the drive's lr (3e-5), the collapse objective removed. One card per alpha.
# Run from the repo root. Dry run: OUT=$(mktemp -d) LAUNCH=echo bash queue5.sh
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; BDD=$SHARE/data/bdd100k
OUT=${OUT:-outputs/p111}; P110=outputs/p110_deep; C6=c6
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
  run $card $dial optim.lr=1e-4 stream.order=iid "+ssl.collapse_alpha=$a" \
    "resume.checkpoint='$P110/warm/je_o0.0_iid/checkpoints/s{seed}/step00065.pt'" resume.step=65 \
    checkpoint_legs=steps 'checkpoint_steps=[100]' || return
  for state in step00100 final; do
    run $card $C6/recover_alpha${a}_$state optim.lr=3e-5 recovery_steps=60 \
      "resume.checkpoint='$OUT/$dial/checkpoints/s{seed}/$state.pt'"
  done
}
arm 0 1.0 & arm 1 0.0 & wait
echo "$(date +%F\ %T) queue5 done" >> $OUT/logs/progress.txt
