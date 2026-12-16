#!/usr/bin/env bash
# P1.2 audit, follow-up reads on saved checkpoints for P1.2.5 (no drives).
#   A3d: MAE-init JE with the protections (arm mae_je), its fine-tune rungs re-read with 40 label draws: the walk's five
#        seeds at every saved checkpoint and its five IID ends (fine-tuned for the first time). Same flags as
#        run_p125_fourth.sh's G3 re-read (outputs/p125/ladder_ft/mae_je), so draws 0-2 (draw d seeded by d) must repeat it.
#        The floor's 40-draw read is reused from run_p12audit_a3c.sh (a3c/p121_je_walk, b5: same frozen MAE encoder,
#        same pool, its first three fine-tune draws repeat ladder_ft/mae_je's floor). Analysis: draws_mae_je.py.
#   B1 (more arms): the frozen rungs per block (output + blocks 4-12) of the walk ends not yet read that way, on val and
#        on the arm's train-side selection set, as run_p12audit.sh's arms(): DINO-init DINO (dino_dino), P1.2.1's MAE
#        (p121_mae, its own selection set) and Part G's unprotected drives (dino_simsiam_np, mae_je_np).
#   card0: B1, then A3d's walk seeds 0-1 and the IID ends;  card1: A3d's walk seeds 2-4.
# Usage: bash outputs/p12audit/run_p12audit_a3d.sh <card0|card1|dry>  (from the repo root)
set -u
cd /home/mauricio/projects/cafl4ds
SCENES='data.scenes=["city street",highway,residential]'
BDD=/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k; GEO=$BDD/geometry; OUT=outputs/p12audit
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds
run() { card=$1; shift; ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE \
  gaudi-env-cafl4ds:latest $card "$@"; }
VAL125="data=bdd bdd_root=$BDD data.labels_file=$GEO/bdd100k_labels_images_val_box2d.json data.boxes=true \
 data.drivable_dir=$GEO/drivable/labels/val data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache \
 device=hpu img_size=224 pool.split=val pool.fit_fraction=0.4 threads=8 readout=mean"
DIET125="data=bdd data.split=train data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache bdd_root=$BDD \
 device=hpu img_size=224 stream.support_per_canary=100 stream.query_per_canary=100 stream.stratify_canary=true \
 stream.well_fraction=0.05 stream.select_support_per_canary=450 stream.select_query_per_canary=450 pool.kind=selection threads=8 readout=mean"
DIET121="data=bdd data.split=train data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache bdd_root=$BDD \
 device=hpu img_size=224 stream.support_per_canary=100 stream.query_per_canary=100 stream.stratify_canary=true \
 stream.well_fraction=0.05 stream.select_support_per_canary=150 stream.select_query_per_canary=150 pool.kind=selection threads=8 readout=mean"
GATET='tasks=[scene,"presence_cell:traffic light"]'
FT='fewshot.tasks=[scene,"presence_cell:traffic light"]'
BLOCKS='blocks=[4,5,6,7,8,9,10,11,12]'
MAE="encoder=vit_b16_mae backbone=je"
A3D=$OUT/a3d; D125=outputs/p125/drive; DG=outputs/p125/partG/drive

walk_list() {  # drive dir, seed dir index, read seed index -> walk_s<k>_<t> entries at every checkpoint
  d=$1/checkpoints/s$2
  for c in $(python3 -c "import json;print(' '.join(e['file'][:-3] for e in json.load(open('$d/index.json'))))"); do
    t=${c/step/t}; [ "$c" = final ] && t=end
    echo "- {name: walk_s${3}_$t, kind: checkpoint, path: $d/$c.pt, fewshot: true}"
  done
}

ends() {  # drive dir, first seed -> five walk-end entries
  for i in 0 1 2 3 4; do echo "- {name: walk_s${i}_end, kind: checkpoint, path: $1/checkpoints/s$(($2 + i))/final.pt}"; done
}

lists() {
  mkdir -p $A3D $OUT/b1
  for i in 0 1; do walk_list $D125/mae_je_walk $((i + 1)) $i; done > $A3D/encoders_walk_a.yaml
  for i in 2 3 4; do walk_list $D125/mae_je_walk $((i + 1)) $i; done > $A3D/encoders_walk_b.yaml
  for i in 0 1 2 3 4; do
    echo "- {name: iid_s${i}_end, kind: checkpoint, path: $D125/mae_je_iid/checkpoints/s$((i + 1))/final.pt, fewshot: true}"
  done > $A3D/encoders_iid.yaml
  { echo "- {name: floor, kind: pretrained}"; ends $SHARE/outputs/p125/drive/dino_dino_walk 1; } > $OUT/b1/encoders_dino_dino.yaml
  { echo "- {name: b5, kind: well, path: wells/p121/mae_heads.pt}"; ends outputs/p121/drive/mae_walk 0; } \
    > $OUT/b1/encoders_p121_mae.yaml
  { echo "- {name: floor, kind: well, path: wells/p125/dino_simsiam_heads.pt}"; ends $DG/dino_simsiam_np_walk 1; } \
    > $OUT/b1/encoders_dino_simsiam_np.yaml
  { echo "- {name: floor, kind: well, path: wells/p125/mae_je_heads.pt}"; ends $DG/mae_je_np_walk 1; } \
    > $OUT/b1/encoders_mae_je_np.yaml
}

a3d() {  # card, part: the 40-draw re-read, G3's flags
  card=$1; part=$2
  [ -f $A3D/$part/summary.json ] || run $card python scripts/read_adaptation.py $VAL125 cls_rungs=false "$SCENES" $MAE \
    "$GATET" "$FT" fewshot.enabled=true fewshot.lr=3e-5 fewshot.draws=40 '~encoders' encoders_file=$A3D/encoders_$part.yaml \
    hydra.run.dir=$A3D/$part
}

b1() {  # card, set (val|sel), name, base flags, encoder flags: one arm per block
  card=$1; set=$2; name=$3; base=$4; enc=$5
  [ -f $OUT/b1/$set/$name/summary.json ] || run $card python scripts/read_adaptation.py $base "$SCENES" $enc "$GATET" \
    "$BLOCKS" '~encoders' encoders_file=$OUT/b1/encoders_$name.yaml hydra.run.dir=$OUT/b1/$set/$name
}

card0() {
  for set in val sel; do
    if [ $set = val ]; then b125=$VAL125; b121=$VAL125; else b125=$DIET125; b121=$DIET121; fi
    b1 0 $set dino_dino "$b125" "encoder=vit_b16_dino backbone=dino"
    b1 0 $set p121_mae "$b121" "encoder=vit_b16_mae backbone=mae"
    b1 0 $set dino_simsiam_np "$b125" "encoder=vit_b16_dino backbone=je"
    b1 0 $set mae_je_np "$b125" "$MAE"
  done
  a3d 0 walk_a
  a3d 0 iid
}

card1() {
  a3d 1 walk_b
}

dry() { for f in $A3D/encoders_*.yaml $OUT/b1/encoders_{dino_dino,p121_mae,dino_simsiam_np,mae_je_np}.yaml; do
  echo "== $f"; cat $f; done; }

# One braced block ending in exit: bash parses it whole before running, so editing this file mid-run is safe.
{ lists; [ "$1" = dry ] && { dry; exit; }; "$1" > $OUT/a3d_$1.log 2>&1; echo "P12AUDIT_A3D_$1_DONE" >> $OUT/a3d_$1.log; exit; }
