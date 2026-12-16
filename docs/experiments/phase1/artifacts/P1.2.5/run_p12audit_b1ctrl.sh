#!/usr/bin/env bash
# P1.2 audit B1 (attribution controls): the frozen rungs per block (output + blocks 4-12, kNN and linear, scene and
# cell-balanced traffic light) of P1.2.5's attribution drives' ends, on val only, with run_p12audit.sh's val flags (so
# the pool and images match outputs/p12audit/b1/val/<arm>). For each arm — mae_je (protected), mae_je_np, dino_simsiam
# (3e-5, Part A) and dino_simsiam_p9e-5 (the claim arm) — its BDD IID ends (x5), COCO ends (x3) and Places365 ends (x5),
# each set to outputs/p12audit/b1/val/<arm>_<control>, entries <control>_s<k>_end. The checkpoint paths are taken from
# the arm's val ladder encoder lists (outputs/p125/ladder/encoders_<arm>.yaml; dino_simsiam's IID s3-4 and off-domain
# ends from encoders_dino_simsiam_controls.yaml).
#   card0: mae_je, mae_je_np;  card1: dino_simsiam, dino_simsiam_p9e-5.
# Each card part first waits for run_p12audit_a3d.sh's part on the same card to exit.
# Usage: bash outputs/p12audit/run_p12audit_b1ctrl.sh <card0|card1|dry>  (from the repo root)
set -u
cd /home/mauricio/projects/cafl4ds
SCENES='data.scenes=["city street",highway,residential]'
BDD=/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k; GEO=$BDD/geometry; OUT=outputs/p12audit
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; LAD=outputs/p125/ladder
run() { card=$1; shift; ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE \
  gaudi-env-cafl4ds:latest $card "$@"; }
VAL125="data=bdd bdd_root=$BDD data.labels_file=$GEO/bdd100k_labels_images_val_box2d.json data.boxes=true \
 data.drivable_dir=$GEO/drivable/labels/val data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache \
 device=hpu img_size=224 pool.split=val pool.fit_fraction=0.4 threads=8 readout=mean"
GATET='tasks=[scene,"presence_cell:traffic light"]'
BLOCKS='blocks=[4,5,6,7,8,9,10,11,12]'
ARMS="mae_je mae_je_np dino_simsiam dino_simsiam_p9e-5"

lists() {  # one encoder list per arm x control, the fewshot field dropped (frozen rungs only)
  mkdir -p $OUT/b1
  for arm in $ARMS; do
    src=$LAD/encoders_$arm.yaml; [ $arm = dino_simsiam ] && src="$src $LAD/encoders_dino_simsiam_controls.yaml"
    for ctrl in iid coco places365; do
      cat $src | grep -E "name: ${ctrl}_s[0-9]+_end," | sed 's/, fewshot: [a-z]*}/}/' | sort -u > $OUT/b1/encoders_${arm}_$ctrl.yaml
    done
  done
}

one() {  # card arm: the arm's three control sets
  card=$1; arm=$2
  case $arm in mae_*) enc="encoder=vit_b16_mae backbone=je";; *) enc="encoder=vit_b16_dino backbone=je";; esac
  for ctrl in iid coco places365; do
    d=$OUT/b1/val/${arm}_$ctrl
    [ -f $d/summary.json ] || run $card python scripts/read_adaptation.py $VAL125 "$SCENES" $enc "$GATET" "$BLOCKS" \
      '~encoders' encoders_file=$OUT/b1/encoders_${arm}_$ctrl.yaml hydra.run.dir=$d
  done
}

waitcard() { while pgrep -f "run_p12audit_a3d.sh $1" >/dev/null; do sleep 60; done; }

card0() { waitcard card0; one 0 mae_je; one 0 mae_je_np; }
card1() { waitcard card1; one 1 dino_simsiam; one 1 dino_simsiam_p9e-5; }

dry() { for f in $OUT/b1/encoders_*_{iid,coco,places365}.yaml; do echo "== $f ($(wc -l < $f))"; cat $f; done; }

# One braced block ending in exit: bash parses it whole before running, so editing this file mid-run is safe.
{ lists; [ "$1" = dry ] && { dry; exit; }; "$1" > $OUT/b1ctrl_$1.log 2>&1; echo "P12AUDIT_B1CTRL_$1_DONE" >> $OUT/b1ctrl_$1.log; exit; }
