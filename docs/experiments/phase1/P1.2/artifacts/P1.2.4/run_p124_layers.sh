#!/usr/bin/env bash
# P1.2.4 review reads: saved checkpoints only, no drives.
#   Per block (blocks 4-12 and the output), frozen rungs, gate tasks, on val and on P1.2.1's train-side selection set:
#     confirm   — the confirmed (protected) recipe's five walk ends (seeds 1-5), and B5 on val as a repeat check;
#     offdomain — A1's six control ends (COCO and Places365, seeds 0-2), and B5 on val as a repeat check.
#     The BDD IID ends' and B5's per-block reads already exist (outputs/p121/iid_blocks, run_iid_blocks.sh).
#   40 label draws on the fine-tune rungs: the five confirmed walk ends, split over the two cards. B5's 40-draw read
#     already exists on the same pool (outputs/p12audit/a3c/p121_je_walk). Draw d is seeded by d, so draws 0-2 must
#     repeat the confirmation's three-draw read.
#   card0: the four per-block reads, then the 40-draw read of walk ends s3-s4;  card1: the 40-draw read of s0-s2.
# Then: uv run python docs/experiments/phase1/P1.2/artifacts/P1.2.4/layers.py
# Usage: bash docs/experiments/phase1/P1.2/artifacts/P1.2.4/run_p124_layers.sh <card0|card1|dry>  (from the repo root)
set -u
cd /home/mauricio/projects/cafl4ds
SCENES='data.scenes=["city street",highway,residential]'
BDD=/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k; OUT=outputs/p124/review
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds  # outputs/p124 links into the share; mounted read-write
run() { card=$1; shift; ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE \
  gaudi-env-cafl4ds:latest $card "$@"; }
BASE="data=bdd bdd_root=$BDD data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache \
 device=hpu img_size=224 threads=8 encoder=vit_b16_mae backbone=je"
VAL="$BASE pool.split=val pool.fit_fraction=0.4"
SEL="$BASE data.split=train stream.support_per_canary=100 stream.query_per_canary=100 stream.stratify_canary=true \
 stream.well_fraction=0.05 stream.select_support_per_canary=150 stream.select_query_per_canary=150 pool.kind=selection \
 readout=mean"
GATE="$VAL fewshot.lr=3e-5"  # the confirmation ladder's flags (run_p124_card1_v2.sh)
GATET='tasks=[scene,"presence_cell:traffic light"]'
BLOCKS='blocks=[4,5,6,7,8,9,10,11,12]'
W=wells/p121/je_heads.pt; CONF=outputs/p124/confirm/drive/je_walk; OFF=outputs/p124/offdomain/drive

ck() { echo "- {name: $1, kind: checkpoint, path: $2}"; }

lists() {
  { echo "- {name: b5, kind: well, path: $W}"; for i in 0 1 2 3 4; do ck walk_s${i}_end $CONF/checkpoints/s$((i+1))/final.pt; done; } \
    > $OUT/encoders_confirm_val.yaml
  for i in 0 1 2 3 4; do ck walk_s${i}_end $CONF/checkpoints/s$((i+1))/final.pt; done > $OUT/encoders_confirm_sel.yaml
  { echo "- {name: b5, kind: well, path: $W}"
    for src in coco places365; do for s in 0 1 2; do ck ${src}_s${s}_end $OFF/$src/checkpoints/s$s/final.pt; done; done; } \
    > $OUT/encoders_offdomain_val.yaml
  for src in coco places365; do for s in 0 1 2; do ck ${src}_s${s}_end $OFF/$src/checkpoints/s$s/final.pt; done; done \
    > $OUT/encoders_offdomain_sel.yaml
  for i in 0 1 2; do ck walk_s${i}_end $CONF/checkpoints/s$((i+1))/final.pt; done > $OUT/encoders_draws40_a.yaml
  for i in 3 4; do ck walk_s${i}_end $CONF/checkpoints/s$((i+1))/final.pt; done > $OUT/encoders_draws40_b.yaml
}

blocks() {  # set (val|sel), part (confirm|offdomain), flags...
  set=$1; part=$2; shift 2
  [ -f $OUT/blocks/$set/$part/summary.json ] || run 0 python scripts/read_adaptation.py $@ "$SCENES" "$GATET" "$BLOCKS" \
    '~encoders' encoders_file=$OUT/encoders_${part}_$set.yaml hydra.run.dir=$OUT/blocks/$set/$part
}

draws40() {  # card, part (a|b)
  [ -f $OUT/draws40/$2/summary.json ] || run $1 python scripts/read_adaptation.py $GATE "$SCENES" "$GATET" \
    fewshot.enabled=true fewshot.draws=40 '~encoders' encoders_file=$OUT/encoders_draws40_$2.yaml hydra.run.dir=$OUT/draws40/$2
}

card0() {
  blocks val confirm $VAL
  blocks val offdomain $VAL
  blocks sel confirm $SEL
  blocks sel offdomain $SEL
  draws40 0 b
}

card1() { draws40 1 a; }

dry() { for f in $OUT/encoders_*.yaml; do echo "== $f"; cat $f; done; for f in $(cat $OUT/encoders_*.yaml | sed 's/.*path: \(.*\)}/\1/'); do [ -e $f ] || echo "MISSING $f"; done; }

# One braced block ending in exit: bash parses it whole before running, so editing this file mid-run is safe.
{ mkdir -p $OUT; lists; [ "$1" = dry ] && { dry; exit; }; "$1" > $OUT/$1.log 2>&1; echo "P124_LAYERS_$1_DONE" >> $OUT/$1.log; exit; }
