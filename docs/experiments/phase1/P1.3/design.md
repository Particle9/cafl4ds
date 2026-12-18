# P1.3 design notes — stability and plasticity on a longer, more realistic stream

**What this page is.** The scoping document for the whole of P1.3 (see the [Phase 1 overview](../index.md)). It states
what P1.3 asks, why its setup must change before it reads anything, the levers that change it, and the plan: which
substudy settles which lever, and which answers which question. When a substudy starts, it opens its own detail doc, and
the items listed for it here move there. This page keeps the plan and the reasons for it.

The plan in one line: [P1.3.0](#p130--the-testbed) builds the testbed, [P1.3.1](#p131--the-measurement-setup) settles
how P1.3 measures, [P1.3.2](#p132--stream-horizon-and-recipes) settles what it streams and how each arm learns,
[P1.3.3](#p133--the-gate-the-healthy-null-and-the-power-read) calibrates and pre-registers, and P1.3.4–P1.3.6 do the
science on one set of drives: [plasticity](#p134--adaptation-over-the-long-horizon),
[forgetting](#p135--forgetting-and-the-cost-of-correlation) and [the selection knob](#p136--the-selection-knob).

## What P1.3 asks

P1.3 is Phase 1's primary mode study: the stability–plasticity trade-off of a backbone that keeps learning from a
stream. The loop exists to protect what adaptation adds, so P1.3 reads both sides of the trade-off.

- *Stability, read as forgetting.* Does continued learning on a correlated stream lose information the backbone had, on
    the regimes the stream has left? This is read on the joint-embedding (JE) arms, the backbones whose adaptation gains
    something on BDD ([P1.2](../P1.2/index.md)).
- *Plasticity.* Does the backbone keep adapting over a long horizon? Does it gain on the regime the stream is in, most
    of all on regimes far from its pretraining? Does its speed of adapting decay? This is read on MAE, which only
    matched its frozen start over one pass ([P1.2.2](../P1.2/P1.2.2.md)), and on the JE arms beside it.

Three of the exit gate's legs are read here ([Phase 1 overview](../index.md#exit-gate)). Leg (a), adaptation beats the
frozen floor, passed for pretrained starts on P1.2's setup. A result binds its setup, so P1.3 re-establishes it on its
own. Leg (b), the correlated stream induces measurable degradation, and leg (c), swapping a stock selection filter moves
that degradation, are read on the same runs. One more question decides what the loop is for: does continuing to learn
beat adapting once ([P1.2 audit](../P1.2/audit.md), D1)?

**The arms.** Three equal arms: DINO-init SimSiam (P1.2.5's carry-forward), MAE-init JE (the broadest linear gain) and
MAE on its repaired recipe. DINO-init DINO is a fourth, explored arm ([P1.1.4](../P1.1/P1.1.4.md)). The arms are chosen
between only after the long-horizon evidence, by a rule fixed in advance ([the claims](#the-claims-and-their-bars)).
They share two frozen starts, the released DINO and MAE checkpoints. So a pilot on frozen weights reads two starts, not
four arms. A per-arm read needs drive checkpoints.

## Why the setup changes first

**Every effect so far sits at the edge of resolution.** After one pass on P1.3's setup, adapting gains about 2–4 points
over the frozen start read at its output, and 3–4 scene points against its best layer
([P1.2.5](../P1.2/P1.2.5.md#the-gain-against-layer-chosen-floors)). The first natural forgetting the referee confirms is
smaller. The MAE-started JE walk sits 1.4–1.8 points below its shuffled control on daytime scenes, once daytime is
behind it. It already trailed by 0.8 at step 100 and had closed that gap by step 846, so the late loss reopens an early
gap ([P1.1.4](../P1.1/P1.1.4.md)). The referee resolves about 2 points, on its best rung and largest slices. Gain, loss
and resolution are the same size. If the referee can only resolve losses as large as the gains, a "no degradation"
result is uninformative, and a "degradation" result rests on one arm at the edge of noise.

**One pass is too short for what P1.3 is about.** Three findings from P1.2.5 say so.

- The claim arm's gain is still growing at the end of the pass: +2.4 scene points at step 423, +4.4 at the end
    ([P1.2.5](../P1.2/P1.2.5.md#the-curve-b-time-to-payoff)). One pass captures about half of the headroom between the
    frozen floor and the fine-tune ceiling, about 9 scene points.
- Costs arrive in an order. Geometry (kNN) goes first, then trainability (the fine-tunes). Information (the linear read)
    is never reached in one pass. Forgetting in the strict sense, information lost, lies beyond the horizon P1.2 ran.
- Traffic light pays late, at about three quarters of the pass, where it pays at all.

P1.1.4 reached the same conclusion from the referee's side: one hypothesis for the narrow gains is that the drive is
simply too short to show what continual learning is worth ([P1.1.4](../P1.1/P1.1.4.md), Open directions).

**The stream is correlated only through its labels.** P1.2's walk orders BDD's keyframes by regime (time of day ×
weather) and shuffles them within each regime. BDD keeps one keyframe per video, so consecutive frames come from
different drives and places. That is attribute-ordered correlation, the kind the project plan names as a risk, a
synthetic-correlation artifact ([risks](../../../project-plan/risks.md)). The plan rests Phase 1's claim on *real video
correlation* ([experiments](../../../project-plan/experiments.md)). Within one pass, walk against IID detects little
cost, and none of it survives a correction ([P1.2.5](../P1.2/P1.2.5.md#walk-against-iid-secondary)). That likely
understates what correlation costs a real camera.

**The noise has known sources, and most are under our control.** The levers below each name the sources they address.

- *Small slices.* Dawn/dusk holds 412 scene and 242 traffic-light val frames, which resolves about 3 points. Weather
    slices hold 150–250 frames.
- *Little information per image.* The score is right/wrong, on two- and three-class tasks.
- *Few label draws.* Three draws per fine-tune rung were too few in both directions (P1.2 audit, A3).
- *A fixed probe fit.* The frozen probes fit on one subsample, which the interval never resamples (P1.2 audit, A4).
- *Unsampled conditions.* Every seed of an arm starts from one settled-head well. Re-run on new wells and a slightly
    shorter stream, the same recipe moved MAE-init JE's scene gain from +3.8 to +2.4 ([P1.2.4](../P1.2/P1.2.4.md),
    [P1.2.5](../P1.2/P1.2.5.md)).
- *Run-to-run variation.* Two runs of one seed and config on the HPU differ by up to ~2 kNN points
    ([P1.1.1](../P1.1/P1.1.1.md), [P1.2.4](../P1.2/P1.2.4.md)).
- *Few seeds.* Five seeds underestimated a random-walk-like spread ([P1.1.1](../P1.1/P1.1.1.md)). At three seeds the
    bootstrap under-covers (P1.2 audit, E2).
- *Wide families.* Holm over 148–288 reads, with 4,000 bootstrap resamples, cannot keep a read by construction
    ([P1.2.5](../P1.2/P1.2.5.md)). The test also takes the maximum over checkpoints.

**Scale binds the instrument too.** BDD val holds about 10k frames, about 5k of them query frames on the three scenes.
Breadth's 1-point target needs 3–25× that pool, and every train-side reservation comes out of a ~54k-frame pass
([P1.1.4](../P1.1/P1.1.4.md), Part 4). P1.2.4 named the scale caveat: one pass over ~56k frames at 224 px may be too
little new data, or too small a shift, for stream-specific value to show ([P1.2.4](../P1.2/P1.2.4.md)). A larger
dataset, such as ZOD, lifts that ceiling only if the data layer lets it drop in.

**The sizes above were measured on a retired software image.** Every run through P1.2 used the Ubuntu 22.04 Gaudi image
(PyTorch 2.10). P1.3 runs on its successor (Ubuntu 24.04, PyTorch 2.13), which gives different numbers at the same seed
and settings ([Developing](../../../developing.md#which-image-backs-which-results)). The sizes above are a guide to
scale, not baselines. Any earlier number P1.3 subtracts from, or compares against, is re-run on the current image first.

**The principle.** P1.3 is a transition. It steps up the realism and the scale of the setup in one move, and designs
every read for a clear signal before it reads. That means:

- a stream correlated the way a camera's is;
- a horizon long enough for costs to reach the information stage;
- a referee whose resolution is bought before the main runs;
- multi-seed designs, with seed counts set by the power read;
- every encoder read at its best layer, chosen by one out-of-sample rule;
- a data layer that lets a larger dataset replace BDD100K without touching the method.

Calibrations bind their setup. So each lever is settled before the reads that depend on it, and no number calibrated on
P1.1's or P1.2's setup is inherited.

## The setup levers

Four levers cut across the substudies. Each names the substudy that builds or settles it.

### L1 — A stream correlated like a camera's

*Built in P1.3.0, chosen in P1.3.2.*

**Options, in rising cost and realism.**

1. *Keyframes ordered by drive.* BDD's per-video metadata (GPS track, timestamp) can order keyframes by place and time,
    so neighbouring frames share a city, a route, a day. This needs no new images, but it keeps one frame per video.
    The metadata's availability is checked first.
1. *Consecutive video frames.* Frames sampled from BDD100K's driving videos at a rate such as 1–5 frames per second.
    This is the camera's own correlation, frame to frame and clip to clip. It also multiplies the frames available by
    tens, so a long horizon needs no repeated frame. It needs the videos, a decoder in the loader, and a storage plan.
    Labels exist on keyframes only, so the referee and every labelled reservation stay on keyframes. The videos' size,
    format and access terms are checked in P1.3.0.
1. *A larger driving dataset,* such as ZOD (see [L3](#l3--a-data-layer-where-zod-drops-in)).

**Recommendation.** Option 2 as P1.3's main stream, with option 1 as a cheap intermediate if the videos are slow to
obtain. The regime walk stays as the coarse structure, built from each video's keyframe tags, with the video's own order
inside it. Options 1 and 2 are also two doses of correlation, so the cost of correlation can be read against dose.

**What the stream must provide.**

- *Reservations by video, not by frame.* Every split so far is disjoint frame by frame. That works only because BDD
    keeps one keyframe per video ([P1.2 audit](../P1.2/audit.md)). With consecutive frames, a near-duplicate of a stream
    frame could sit in the canary, a held-out pool or the selection set. So every reservation is drawn by video, or by
    drive. That covers the canary, the breadth pool, the selection set and the head-settle slice. Each is drawn from a
    fixed seed, independent of the drive seed ([P1.0.2](../P1.0/P1.0.2.md)'s canary rule).
- *A labelled pool that no longer competes with the stream.* Reserving a train video costs the stream one clip and
    yields one labelled keyframe. So train-side labelled pools can grow by tens of thousands of frames while the stream
    keeps most of its volume. This is the most direct route to breadth's pools and to the larger selection set.
- *Two IID controls, pre-registered.* With frame-level correlation, "shuffled" has two meanings. A global frame shuffle
    removes all order. A shuffle of whole clips keeps each clip's frames in order and removes only the regime walk. The
    first reads the cost of all correlation, the second the cost of the regime walk alone. Each delivers exactly the
    walk's frames and batch sizes, as [P1.1.0](../P1.1/P1.1.0.md)'s control does, re-verified on the new loader.
- *Several departures, with long dwells.* Every forgetting read in P1.2 rests on one transition: the stream leaves
    daytime for night, once ([P1.2.5](../P1.2/P1.2.5.md#handover--what-p13-inherits)). P1.3's stream leaves at least two
    large regimes behind, with several read checkpoints after each. Dwells are long, because mixed stretches undo the
    walk's specialisation ([P1.1.1](../P1.1/P1.1.1.md)). Night, 44% of val, was never a past regime, and the walk lets
    it become one. A later return to a regime that was left tests recovery on re-exposure.
- *Room for P1.6's held-out streams.* A deployed monitor has no healthy control run on the frames it reads. So a
    deployable reader must hold on a stream nobody ran before, with its reference fitted on some streams and scored on
    others ([P1.6 design notes](../P1.6/design.md)). Should P1.3's healthy drives vary the stream, in its order or in
    the regimes it covers, so that P1.6 has held-out streams? The alternative is for P1.6 to build its own streams
    later, branching from P1.3's checkpoints. P1.3.2 decides this before the drives are fixed, since varying the stream
    changes the drive design and the seed budget. A second stream order is also a second dose of correlation.

### L2 — A horizon long enough to differentiate

*Settled in P1.3.2.*

**What we know about length.** One pass is ~54k frames: ~1,700 steps at batch 32, ~21 minutes per drive on one Gaudi2
card at 224 px ([P1.2.1](../P1.2/P1.2.1.md), [P1.2.5](../P1.2/P1.2.5.md)). The gentle rate levels off within it. The
claim arm's rate does not.

**The tension with a single pass.** The project's premise is a single-pass stream, on which every frame is new. On BDD's
~70k train keyframes, a longer horizon means repeated passes. That turns the drive into multi-epoch training, with a
different null: a healthy drive on familiar frames moved further mid-drive ([P1.1.0](../P1.1/P1.1.0.md)). Video frames
remove the tension, because the horizon lengthens without repeating a frame. If keyframes are kept, the null and the
bands are built per pass count, and whether a second pass still pays is asked as its own question.

**How it is sized.** A pilot runs each arm on the new stream, at three seeds, to several times one pass, read at a
coarse cadence. The horizon is long enough when the claim arm's gain curve levels off, and the linear rung has had a
chance to fall on a regime the stream has left. The candidate target is about ten passes' worth of frames: ~0.5M frames,
~17k steps. The horizon is fixed before P1.3.3 calibrates.

**The schedule is part of the horizon.**

- *Learning rate.* Re-warming manufactures forgetting, independently of the diet
    ([Phase 0 handover](../../phase0/index.md#handover-to-phase-1)). Decay to zero ends plasticity. So a long stream
    needs a schedule with no end, such as a constant rate after warmup, never re-warmed. A cosine schedule and weight
    averaging lifted scene kNN on P1.2.4's selection set but were never confirmed ([P1.2.4](../P1.2/P1.2.4.md)). They
    stay tuning candidates, judged by the [recipe rule](#p132--stream-horizon-and-recipes).
- *DINO's teacher momentum.* It ramps to 1 over the drive's own length. Ramped once over a long horizon, the read
    encoder goes still, so it can neither forget nor adapt, and its tight power and bands come from stillness, not from
    a sharp referee ([P1.1.4](../P1.1/P1.1.4.md)). The schedule is chosen in P1.3.2: per pass, per fixed number of
    steps, or capped below 1. Stillness is measured on the IID drives too.

**Long runs need their full state.** A drive split across jobs resumes its optimizer, RNG and schedule state, DINO's
momentum included. A restarted optimizer jolts MAE's drift for 1–2 readings, and gave restart-only twins a `geometry`
label ([P1.1.3](../P1.1/P1.1.3.md), [P1.1.4](../P1.1/P1.1.4.md)). Branches also continue the schedules from saved state.
That covers P1.4's collapse knobs, the positive controls and the adapt-once copies.

**Checkpoints.** Saved at a steady cadence; P1.2.1's five saves per drive were too coarse. Each holds per-block features
for P1.6, and optimizer and RNG state for P1.4. Saved checkpoints can be denser than read ones. Storage is planned in
P1.3.0. A ViT-B's weights take about 0.35 GB in 32-bit floats, and AdamW's two moment buffers triple that.

### L3 — A data layer where ZOD drops in

*Built in P1.3.0.*

**Why.** Today's data layer is bound to BDD in many places:

- the regime key is hard-wired to BDD's time-of-day and weather ranks;
- the canary is BDD's scene label, pinned to three scenes;
- the cell-balanced tasks need scene × time-of-day cells;
- the presence tasks come from BDD's box categories;
- the frames are decoded eagerly into memory, ~9–10 GB per process at 224 px and about five times that at 512;
- there is no video, drive or location key, so nothing can be reserved or ordered by them.

The project plan places ZOD in Phase 4's confirmation ([experiments](../../../project-plan/experiments.md)). Designing
the layer now makes that a change of configuration rather than a rebuild. It also keeps open the option of moving to a
larger dataset earlier, if BDD's scale limits P1.3.

**The interface.** A source supplies, per frame:

- the image, streamed rather than decoded eagerly;
- a group key: the video or sequence, and the drive or vehicle (which can later serve as a federated client key);
- a frame index or timestamp, and an optional location;
- the regime attributes, mapped to a regime key by configuration;
- the labelled tasks it carries, through a task registry (scene, presence, size-thresholded presence, drivable area, …).

The shared code builds everything else from these keys, not per dataset: the held-out split, the reservations, the
regime walk, the IID controls and the referee's task panel.

**What does not transfer.** Power, pools, bands and the task panel are re-derived per dataset. A ZOD run inherits the
method, never the numbers.

**Checked before the interface is frozen.** ZOD's released subsets (frames, sequences, drives), its per-frame metadata,
its labels and its access terms are checked against the interface in P1.3.0. A network-free stand-in source exercises
the interface in unit tests, as [P1.0.2](../P1.0/P1.0.2.md)'s synthetic source does.

### L4 — Seeds, pairing and statistics, as a standard

*Applied from P1.3.2 on. The counts are fixed by P1.3.3's power read.*

- *Seed floors.* No choice and no claim rests on one seed. Every arm runs at least 5 seeds, IID drives and controls
    included. Band calibration uses 10 calibration seeds and 5 fresh ones, per arm ([the gate](#the-gate)). A claim on a
    weather regime needs 10 seeds (P1.1.4, Decision 2). Selection grids run 5 seeds per cell
    ([P1.2.5](../P1.2/P1.2.5.md#how-much-the-recipe-choice-can-be-trusted)). The exact tests also set floors: at 3 + 3
    seeds a permutation p cannot fall below 0.10, and at 5 pairs a sign-flip p cannot fall below 1/32.
- *The run-to-run floor.* The same seed and config are run twice on the new image, and the spread is folded into the
    power read. A per-seed difference below it is not read.
- *Conditions are sampled, not fixed.* Heads are settled per seed, or wells are replicated, so that the variance between
    wells enters the interval.
- *Pairing.* Walk and IID drives with the same seed share their random draws. The walk − IID contrast is bootstrapped
    paired, which tightens it. Across recipes, pairing by seed gained nothing ([P1.2.5](../P1.2/P1.2.5.md)).
- *Small, pre-registered families.* A few primary contrasts are named before the data, and everything else is
    descriptive. The bootstrap draws enough resamples to reach the family's corrected level. The seed × image bootstrap
    counts frame-by-frame disagreement twice, and ran about 1.4× wider than a variance split
    ([P1.2.5](../P1.2/P1.2.5.md)). So a variance-components check runs beside it.
- *Where two tests disagree.* At five seeds the image-and-seed bootstrap decides; the seed-level test is too confident
    for new images. At three seeds the bootstrap under-covers, so a claim needs both (P1.2 audit, E2).
- *Seeds or images, per rung.* The 10-shot rung is dominated by seed noise, up to 3.5× its image part, so more seeds
    help it. Breadth on the linear rung is dominated by image noise, 1.7–12× the seed part, so a larger pool helps it
    ([P1.1.4](../P1.1/P1.1.4.md), Part 4). Seeds, label draws and pools are allocated per rung.

## P1.3.0 — The testbed

`[engineering]` *Needs nothing. Hands everything on.*

The engineering every later substudy runs on. It runs no science, but it certifies that the new stack reproduces the old
one where they overlap.

- **The data layer and the stream** ([L1](#l1--a-stream-correlated-like-a-cameras),
    [L3](#l3--a-data-layer-where-zod-drops-in)). Acquire and ingest the stream source: the video frames, or the keyframe
    metadata as the intermediate. Build the streaming loader, the group keys, the regime map, the task registry, the
    reservations by group, and both IID controls. Verify ZOD against the interface.
- **Long-horizon drives** ([L2](#l2--a-horizon-long-enough-to-differentiate)). Full-state resume, open-ended schedules
    and DINO's momentum options. Checkpoints at a set cadence, with per-block features and optimizer state.
- **Reader upgrades,** so that P1.3.1 can compare options:
    - per-image probabilities on every rung;
    - per-block reads at every checkpoint, with the layer cross-fit, and both token readouts (mean-pooled patches and
        `cls`);
    - fine-tunes with tens of label draws, scored draw-aware, plus the two-stage option;
    - a resampled probe fit;
    - more bootstrap resamples, and the paired walk − IID bootstrap;
    - a canary that logs a continuous score at the output and at candidate layers, live.
- **The audit's fixes, switched on.** Each sits behind a flag whose default keeps P1.2 reproducible as run:
    `per_draw=true` (analysis), `ema_bias_correction=true` and `param_groups.decoder_pos_embed_no_decay=true` (drives),
    `isolate_rng=true` (reads), `data.cap_after_filter=true` (data) (P1.2 audit, A3 and A5). DINO's student starting as
    a copy of the teacher, with an exact teacher update, is already the default (A2).
- **Certification on the new image.** A zero-lr drive must return its start bit for bit, and read the frozen floor
    exactly ([P1.2.2](../P1.2/P1.2.2.md)). The frozen floors and one one-pass drive per JE start are re-run, as
    reference numbers. The run-to-run floor is measured ([L4](#l4--seeds-pairing-and-statistics-as-a-standard)).
- **A cost model.** Seconds per step and per ladder read, at each candidate resolution and draw count. These figures set
    the compute budget ([Decisions](#decisions-this-design-needs)).
- **Run hygiene.** Commit before launch (`git_dirty` false), launchers append to their logs, and a running launcher is
    never edited ([P1.1.4](../P1.1/P1.1.4.md)). Every drive anchors drift at its released checkpoint, so branch drift
    stays readable.

*Exit.* A smoke drive at the target horizon runs end to end on the new stream, logging everything P1.3.3–P1.3.6 read.
The reference numbers are re-run, and the cost table exists.

## P1.3.1 — The measurement setup

`[analysis + new runs]` *Needs P1.3.0's reader upgrades, not its stream. Runs beside P1.3.2.*

Its aim is to raise the referee's resolution: the smallest loss it can tell from noise, about 2 points today
([P1.1.4](../P1.1/P1.1.4.md), Part 4). It runs no main drives. Its work is pilots on frozen weights and on saved
checkpoints, plus the smallest new runs a question needs. Questions 1–4 and 6 are levers on the referee, and Question 5
sharpens the live alarm beside it. Outside Question 4, "resolution" means the referee's resolution. Inside Question 4,
it means the input resolution, the image size.

Pilots that compare instruments on the same checkpoints can use P1.1.4's and P1.2.5's saved checkpoints, since only the
difference between instruments is read. Question 4 runs first or alongside Question 1, because the others are read at
the chosen input resolution, and P1.3.2's tuning needs it too.

**The referee today** is [P1.2.0](../P1.2/P1.2.0.md)'s readout ladder, read on held-out BDD val at every checkpoint,
sliced by regime (time of day × weather).

|  | Today |
| -- | -- |
| Rungs | kNN (k = 20) and a linear probe on frozen features; 10- and 100-shot fine-tunes (encoder + linear head on the pooled embedding, 150 steps, 3 label draws, lr chosen per frozen start on {1e-5, 3e-5, 1e-4}) |
| Tasks, all rungs | `scene` (city street / highway / residential) and cell-balanced `traffic light` presence (the gate tasks) |
| Tasks, frozen rungs only | P1.2.5's breadth panel: `weather` (clear / rainy / snowy), large vehicle, `bus`, `pedestrian` presence; P1.2.5 Part F's 15 exploratory object-size tasks |
| Scoring | balanced accuracy; per-image correctness saved, no probabilities |
| Input | 224 × 224, BDD's 1280 × 720 frames squashed |
| Resolution | 100-shot fine-tune: past-regime losses of 1–2 points on the daytime slice, ~3 on dawn/dusk, at the current pool; breadth at 1 point needs 3–25× the pool at 10 seeds (P1.1.4, Part 4) |

Two facts about its noise shape the options below. The image component shrinks with the pool and with a better score per
image. The seed component is real variation between drives: only more seeds, or paired designs, lower it.

### Question 1 — score each image continuously

**Why.** A right/wrong score on a binary or 3-class task carries little information per image, so much of the referee's
image noise comes from the score itself. A continuous score, such as the probe's log-loss or the Brier score, also
counts how confident the model was. It typically resolves a smaller difference from the same images. This is the
cheapest lever on the squeeze, and it reuses every existing task.

**What we know.** The reader (`scripts/read_adaptation.py`) saves only per-image correctness. Frozen rungs can be
re-read from saved checkpoints with probabilities. Fine-tune rungs must be re-run to get them. The frozen probes also
fit on one fixed subsample, which no interval resamples (P1.2 audit, A4). Resampling it is a second lever on the same
rungs.

**How it is decided.** Re-read the frozen rungs on P1.2.5's saved walk and IID checkpoints, with probabilities and with
the probe fit resampled. Run P1.1.4 Part 4's power simulation on both scores, same slices, same test (max over
checkpoints, Holm over slices). Compare the minimum detectable difference. Then decide whether to extend continuous
scores to the fine-tune rungs.

**A caveat to carry.** A continuous score changes the unit of the target. "2 points of accuracy" has no direct log-loss
equivalent, so the target must be re-stated on the new score, or both read side by side.

### Question 2 — which tasks the referee reads, per arm

**Why.** The referee can only see a loss in information some task depends on. Today it reads mostly whole-image
classification: two gate tasks on every rung, four panel tasks on the frozen rungs. A loss confined to information none
of them needs passes unseen. And a task that is easy for a backbone may hide a loss behind redundant information.

**What we know.**

- *Difficulty depends on the backbone as well as the task.* P1.2.5's screen measured headroom on frozen DINO only. A
    spatial task, per-patch drivable area, was dropped because frozen DINO already reads it nearly at ceiling. That says
    little about other tasks or other backbones: on the same screen, frozen DINO leaves room on weather, scene and the
    presence tasks. Prior art points the same way: DINO's features segment coarse regions well (Caron et al. 2021), and
    no self-supervised model's frozen features lead across task types (Ericsson et al. 2021). Both references are to be
    checked before they are cited as support.
- *Our own headroom numbers depend on our protocol.* P1.2.0 found the scene task's headroom about halved when the
    fine-tune is read at its final step rather than at the epoch a selection set picks. P1.2's ceilings were also never
    tuned (one learning rate, one seed, no early stopping), so they are lower bounds. P1.2.5's numbers are a guide, not
    a ranking to inherit.
- *At 224 px small objects are below one patch.* The median traffic light is 2.4 px wide, so "traffic light presence"
    reads intersection context. Size-thresholded tasks (P1.2.5's large vehicle) avoid this. Full-frame presence tasks
    without cell balancing restate the scene (overlap 0.65–0.71, [P1.2.0](../P1.2/P1.2.0.md)).
- *Bus-sized tasks are underpowered.* Bus had 1,314 query frames (±3.1 points) against 3,000–4,100 for the others (±1.3–
    1.7). Within BDD it cannot reach 1 point, so it is read at 2 points or descriptively.

**The criterion: sensitivity, not only headroom.** P1.2's screens chose tasks by headroom, the room to show a *gain*.
P1.3 reads *losses*. A task can have room to fall and still be insensitive. So each candidate is also scored by how far
it falls on losses of known size, divided by its noise: its resolution per task. Two sources of known loss exist:

- injected damage, weight noise at graded doses. P1.1.4's branches on each arm are saved. Cheaper still: noise applied
    directly to each frozen start, read with no drive at all;
- natural loss, the MAE-started JE walk's daytime loss against its shuffled control (P1.1.4, P1.2.5 checkpoints).

Injected noise is a screen, not a certificate ([P1.1.4](../P1.1/P1.1.4.md)). A task that misses a large injected loss is
ruled out. A task that sees it is not thereby proven sensitive to natural loss, which builds slowly, sits on past
regimes and moves the representation about 10× less per point than surgical damage ([P1.1.3](../P1.1/P1.1.3.md)).

**Candidates.** The existing gate, panel and Part F tasks; multi-label object presence over all ten BDD categories,
size-thresholded, in one head; and the spatial drivable read, re-screened on every arm, not only DINO. Cover different
kinds of information (global: weather; mid-level: scene; objects; spatial), so that a loss specific to one kind cannot
pass every task. Each task is expressed through the task registry ([L3](#l3--a-data-layer-where-zod-drops-in)), so it
can be re-bound to another dataset's labels, or replaced where that dataset lacks them.

**How it is decided.** Per arm, a candidate is scored on three things:

- headroom (for the gain side), against a tuned ceiling: a learning-rate sweep, early stopping on a selection set, and
    several seeds;
- sensitivity over noise on the known losses (for the loss side);
- overlap with scene and time of day. A task that restates the regime key reads the walk's order, not its content.

A selection rule is written before the candidates are scored. A composite over the chosen tasks is pre-registered as one
read, and every task is also reported on its own.

### Question 3 — the fine-tune rung: its noise, its role, and the label

**Why.** Fine-tune accuracy is what a deployment that fine-tunes a task head experiences. It is also the rung that
resolves the smallest past-regime losses today. Two things limit it.

- *Noise.* Ten- and 100-shot fine-tunes over 3 label draws are noisy by construction. P1.1.4's first fine-tune rule
    fired by chance on most healthy drives and had to be recalibrated. Tens of draws per rung are needed, scored
    draw-aware. At three draws, P1.2.2's FAIL sat on its bar and the hybrid's 100-shot effects crossed zero; at 40 draws
    the FAIL held with room to spare and the effects returned
    ([P1.2.2](../P1.2/P1.2.2.md#the-fine-tune-rungs-and-their-label-draw-noise),
    [P1.2.1](../P1.2/P1.2.1.md#the-fine-tune-rungs-at-40-label-draws)). Even ten draws flipped a sign once.
- *Role.* The in-drive label P1.1.4 fixed counts a drive as `degradation` only when the linear canary fires, or when kNN
    fires and a fine-tune read drops with it. A fine-tune drop alone does not label a drive degraded.

**What P1.1.4 found about the role.** The rungs measure different things. kNN reads geometry, a linear probe reads
information, and a fine-tune reads information plus trainability: how good a starting point the weights are, which also
depends on how well they still train. One healthy drive showed the difference. Its linear reads sat in the healthy range
while every fine-tune read fell, by up to about 4 points ([P1.1.4](../P1.1/P1.1.4.md), Findings, trainability). P1.1.4
then re-scored every drive with a fine-tune drop alone counting: with a split error budget, a 2-point size floor, or
both. Every variant broke one arm's false-alarm bar, through that drive. The simplest rule the referee upholds is the
current one. So P1.1.4 keeps the label, and reports beside it a `trainability` flag: the fine-tune panel, read on its
own, firing at least 2 points below the healthy mean.

**What stays open.**

- *Freeze the label before P1.3.4's data.* The current rule, with `trainability` beside it, is the default. A change
    needs evidence of the kind that settled it: a re-score of P1.1.4's drives, with every label that moves checked on
    the referee. One choice inside the rule is open: the layer the kNN canary reads. It reads the encoder's output,
    which may be the less favourable place to read. [P1.2.1](../P1.2/P1.2.1.md#walk-against-iid-read-per-block) found a
    kNN cost of correlation, about three points at the output, that sits in the last blocks only and is unresolved at
    the layer each encoder would be read from. Read at another layer, some `geometry` and second-route `degradation`
    labels could turn quiet. The risk runs the other way too: the second route caught one referee-confirmed loss that
    the linear canary missed, and a canary at another layer could miss it. So the canary reads at the output and at the
    candidate layers, live (P1.3.0). P1.1.4's saved checkpoints are too sparse to re-score the in-drive panel at its
    cadence.
- *Size floors in points.* Every panel measures distance in units of healthy spread, so it has no sense of size. Where
    an encoder goes still, its spread narrows, and a sub-point drop reads as significant: DINO-init DINO's fine-tune
    panel fired on drops of 0.3–0.75 points. A floor tied to the referee's target fixes that for the `trainability`
    flag. Whether the other panels and the label-free readers need one too is decided here, before their bands are
    re-fitted. Significant is not the same as large: 15 healthy seeds resolve gaps too small to matter, so referee nulls
    get a practical-size floor as well.
- *How the past-regime read treats a fine-tune-only fall.* P1.1.4's Decision 2 pre-registers the 100-shot fine-tune as
    P1.3's per-weather-regime test of a past-regime loss. A fall there can be forgetting of that regime. It can also be
    a drop in trainability, which belongs to the whole encoder and would show on every slice, the past one included. A
    contrast separates the two: the past slice against the slices still being trained on, or against the IID control on
    the same slice. Which contrast is pre-registered is decided here.
- *What `trainability` is.* The one clean case could be a weight-scale effect. The fine-tune runs at one fixed learning
    rate, so weights that grew in scale fine-tune worse, for a reason unrelated to the features. P1.1.4 did not check
    its weight norms. A protocol with a short learning-rate search, or a linear probe before the fine-tune, would
    separate the two.

**Options.**

- More label draws.
- A two-stage schedule: a linear probe, then the fine-tune. It avoids a random head's early gradients distorting the
    pretrained features (Kumar et al. 2022, cited in P1.2.0), a plausible noise source in a 150-step few-shot fine-tune.
- Probabilities saved, for a continuous score.
- The learning-rate grid per frozen start, extended at its edges. B5-DINO's rate sat at the bottom of the grid, and the
    supervised ViT-B's at the top ([P1.2.5](../P1.2/P1.2.5.md)).
- Fine-tunes extended to the tasks Question 2 selects, if compute allows.

**How it is decided.** Size the protocol by its noise per unit of compute. At 40 draws a ladder re-read costs about an
hour per encoder per card ([P1.2.1](../P1.2/P1.2.1.md)), so at P1.3's cadence the draw count is a budget question too:
the full count at the pre-registered read checkpoints, fewer in between. Re-fit the fine-tune panel on the chosen
protocol, and re-read P1.1.4's healthy drives with it, so that the `trainability` flag's healthy rate is known. Every
encoder that is fine-tuned is checked to be trainable at all (P1.2.5, Handover). The label, the flag and the floors go
into the setup record before P1.3.3 fits its bands.

### Question 4 — input resolution

**Why.** 224 px was inherited, not chosen for BDD. It is the resolution the released MAE, DINO and ImageNet ViT-B/16
checkpoints were pretrained at, and P1.1.0 moved to those checkpoints. BDD's 1280 × 720 frames are squashed to it.
P1.2.0 tested an aspect-preserving centre crop and kept the squash. A higher resolution might make object and spatial
tasks readable and raise sensitivity.

**What speaks against simply raising it** (e.g. to 512 px):

- *It does not make small objects visible.* Scaled from P1.2.0's medians, a traffic light is ~5.5 px wide at 512 px and
    ~14 px at full resolution, still under one 16-px patch. A pedestrian is ~8.5 px at 512 px. Larger instances gain;
    the median small object does not.
- *It confounds the gain.* The checkpoints were pretrained at 224. At another resolution the position embeddings are
    interpolated, and frozen features lose accuracy at a resolution they were not trained at (the train–test resolution
    gap; Touvron et al. 2019, to be checked). That handicaps the frozen floor, so part of an "adaptation gain" would be
    the model adjusting to the resolution. Settling each start at the new resolution first would remove it.
- *It moves the whole setup.* P1.2's verdicts, P1.1.4's bands and power reads, and the tuned recipes all bind to 224
    (augmentations, crop scales, learning rates). Adopting a new resolution means re-establishing P1.2's question (does
    adapting beat freezing?) on it, not inheriting the answer. The label-free readers bind too. MAE's middle blocks
    (4–11) and DINO-init DINO's middle panel were found at 224, and a block's features change with the number of tokens.
    At a new resolution they remain candidates, and the injected-damage screen is re-run before P1.3.5 scores them.
- *The squash caveat moves with it.* P1.2.4's COCO control retired the squash as the gain's source only on the
    unprotected recipe. Under the protections, the MAE-init COCO margin does not clear the bootstrap
    ([P1.2.4](../P1.2/P1.2.4.md)).
- *Cost.* 512 px is 1,024 tokens against 196: roughly 6–8× the compute per step for ViT-B. The full ladder at every
    checkpoint scales the same way, and the loader must stream frames.

**Candidates.** 224 (today); 384, the usual fine-tuning resolution for ViTs; and a non-square input that keeps BDD's
16:9, such as 224 × 400 (~1.8× the tokens), which also removes the squash.

**How it is decided.** A pilot on frozen weights first: each frozen start at each candidate resolution, on Question 2's
candidate tasks, measuring headroom and sensitivity to noise injected into the frozen start. Adopt a higher input
resolution only if it clearly raises the referee's resolution per unit of cost. If one is adopted, it applies to
training and reading alike, each start is settled at it before any drive, and the P1.2 gain is re-checked on it in
P1.3.4.

**Where a start is settled matters.** Settling on BDD would make the frozen floor partly BDD-adapted. Part of the gain
P1.2 measures would then move into the floor, and the stream's frames would no longer be new to the model (P1.1.0 ruled
out only a large familiarity effect). Generic scene data is not neutral either: Places365 recovers about half of BDD's
gain on its own ([P1.2.4](../P1.2/P1.2.4.md)). So a start is settled on its pretraining data, and the shift that
settling causes is measured. The stop judges on the linear and fine-tune rungs, with kNN as a constraint: P1.1.0's well
stop watched kNN only, and on MAE it missed a linear slide (P1.1 audit, C2). The same stop rule applies to every
head-settle P1.3 runs.

**Order.** Checkpoints trained at 224 cannot be read fairly at another resolution. So if the resolution changes,
Question 2's sensitivity read on drive branches needs new branches at the new resolution.

### Question 5 — the canary

**Why and what.** Agreed in [P1.1.4](../P1.1/P1.1.4.md)'s handover: sharpen the in-drive canary modestly, since the
referee judges. Score each query image continuously beside its accuracy, and add the traffic-light task, or the tasks
Question 2 selects that the canary can afford. Split by weather once the power allows. The canary's reservation is fixed
before P1.3's stream starts, and drawn by video ([L1](#l1--a-stream-correlated-like-a-cameras)). Its size has a lower
bound: CKA drift needs more probe rows than features (768), or the debiased estimator ([P1.1.3](../P1.1/P1.1.3.md)).

**First: why the canary and the referee disagree in sign.** On a regime the stream has left, the canary can read the
walk as gaining where the referee reads a loss. On MAE-init JE's daytime scene linear, the canary puts the walk 1.9
points above IID, and the referee 1.0 below ([P1.1.4](../P1.1/P1.1.4.md), Findings, 1a). Sharpening the canary would
read that gain more confidently, not correct it. So the cause should be known before the canary is chosen. Four
candidates differ between the two instruments:

- the frames: a train-side reservation against val;
- the support size: 900 against about 3,500;
- the timing: the canary's last 5 readings against the end checkpoint;
- the cell weighting: the canary weights every time-of-day × scene cell equally, so night and dawn/dusk count far more
    than in val's natural mix. Small time-of-day-dependent effects flip sign this way ([P1.2.0](../P1.2/P1.2.0.md)).

The diagnostic needs no new drives. Read the canary's own frames with the referee's ladder at P1.1.4's saved
checkpoints, and re-weight to matched cells. If the flip survives, the frames cause it, and the reservation's draw needs
rethinking. If it vanishes, the protocol does, and the sharpened canary should move toward the referee's. The comparison
uses P1.1.4's method: the paired gap of gaps with an exact permutation test, with time-of-day strata weighted alike
(Decision 6; P1.1 audit, G2).

**How it is decided.** As P1.1.4 suggested: the sharpened canary and the current one are both scored by their injected
MDD on P1.1.4's saved checkpoints, and by whether they catch the small losses that disqualified the re-init controls.
P1.3's drives log both, as an ablation.

**A second known loss: collapse.** Noise and collapse load the canary's two reads differently. Noise damage costs the
linear read at least twice what it costs kNN ([P1.1.1](../P1.1/P1.1.1.md)). Total collapse costs kNN 11.7 points and
linear 1.9 ([P1.2.5](../P1.2/P1.2.5.md#the-collapse-control-and-dinos-objective-e)). So a canary sharpened against noise
alone may still miss collapse, and both canaries are also scored on collapse. P1.2.5's Part E collapse drives give an
early read (DINO-init DINO, one seed each, end checkpoints only), and P1.4's collapse knobs on P1.3's JE arms give the
full one. This is a check, not a gate: the projector suite, not the canary, calls collapse.

### Question 6 — the readout layer, the token and the floors

**Why.** A frozen encoder holds more information a few blocks before its output. With its layer chosen by cross-fit on
val, B5 gains 1.3 scene linear points over its output read, and 6.6 scene kNN points. A deployment that freezes can read
from that layer at no cost, so the honest floor is the frozen encoder at its best layer. P1.2's gates read every floor
at its output. With both sides' layers chosen out of sample, the claim arm keeps its 3–4 scene points against
layer-chosen floors. The hybrids' scene gain, the protected hybrid's traffic-light gain and most kNN comparisons with
the floor hold only at the output ([P1.2.5](../P1.2/P1.2.5.md#the-gain-against-layer-chosen-floors); P1.2 audit, B1).

**The rule.** Every encoder, adapted and frozen alike, chooses its readout layer by the same out-of-sample rule:
cross-fit on held-out data, or a choice on a pool large enough to choose reliably, never an in-sample choice on the
images scored. The symmetric read is primary. The conservative bound (the floor at its in-sample best layer) and the
output read are reported beside it. Reading the arm at its output against a layer-chosen floor is not a substitute: it
is asymmetric, not conservative. The selection sets P1.2 used are not reliable pools. P1.2.1's 150 + 150 set chose
layers too noisily ([P1.2.4](../P1.2/P1.2.4.md#every-read-at-each-encoders-best-layer)); on the repaired MAE it picked
the output, 2.7 val points below block 10 ([P1.2.2](../P1.2/P1.2.2.md#the-repaired-recipe-read-per-block)). P1.2.5's 450
\+ 450 set still picked weak early blocks on traffic light. On traffic-light linear, cross-fit itself read up to 0.9
points below the output, because its two halves chose different blocks.

**What this question settles.**

- *How large a pool chooses reliably,* so that the layer can be chosen on a train-side reservation (by video) rather
    than by cross-fit on val.
- *Fixed or moving.* Is the layer fixed per arm and task in advance, or re-chosen at every checkpoint? A layer re-chosen
    per checkpoint can follow the information around a regime-local loss and hide it. Natural forgetting sat in blocks
    4–11 and was invisible at the output ([P1.1.3](../P1.1/P1.1.3.md)). Every block is reported regardless.
- *The token and the norm.* Mean-pooled patches are primary today, with `cls` secondary. DINO was trained on `cls`. The
    supervised ViT-B's `cls` output beats all its mean-pooled blocks on traffic light, and removes the protected
    recipe's margin there ([P1.2.4](../P1.2/P1.2.4.md)). Block 12 is read before the final norm, with large outlier
    dimensions. Both choices are part of "the best readout".
- *The floors per arm.* Each gain is read against two floors at their best readout: the arm's own frozen start (what
    adaptation adds; the gate), and the best frozen off-the-shelf backbone (whether freezing a better model would do as
    well). The floors on hand are B5 (MAE), B5-DINO, DINO's released student and the supervised ViT-B. The supervised
    ViT-B is best on scene, and DINO on traffic light
    ([P1.2.5](../P1.2/P1.2.5.md#the-gain-against-layer-chosen-floors)).

**The evidence for the selection filter's layer.** kNN stands in for the filter's input, and the pipeline reads the
output by default. P1.3 need not choose the filter's layer; the choice belongs to the filter's design (Phase 2), and
Phase 1 supplies its evidence. The layer moves both the frozen baseline and the geometry cost of adapting. The repaired
MAE is the exception: its scene kNN cost of about a point runs through every depth, so no layer avoids it
([P1.2.2](../P1.2/P1.2.2.md#the-repaired-recipe-read-per-block)). So P1.3 reads kNN, and its bands, at the output and at
the chosen layers, for every arm and checkpoint. P1.3.6 adds the direct test.

### Question 7 — who decides a branch is damaged

**Why.** A label-free reader is screened on injected damage, and asked for sensitivity only on the branches that count
as damaged. In P1.1.4 the canary's label decides which those are, so every reader's verdict moves with the label's
definition. P1.1.4 met this directly. Under a simpler label, one DINO-init DINO branch dropped out of the called set,
and two readers that had missed only that branch passed. The referee showed the branch had lost information like its
siblings ([P1.1.4](../P1.1/P1.1.4.md), Findings, how much the label depends on its definition). The canary is coarse, so
its label is a noisy judge of which branches are damaged.

**Scope.** P1.3 needs this for the readers it pre-registers: MAE's middle-block panel and DINO-init DINO's. The JE
channel and the specificity anchors belong to [P1.6](../index.md#studies), which reuses the rule.

**The option.** Let the referee decide. A branch counts as damaged when the referee reads it below its twin by a margin
fixed in advance: for example one twin SD (P1.1.4's control rule) or the 2-point target. The referee reads the branch's
start state, right after the damage, so it can confirm the damage at the moment a reader is asked to fire.

**What it costs.** The referee becomes the arbiter of both the controls and the doses, so its own power matters more.
Three seeds give it little, which is why P1.1.4's control rule sits at one twin SD and errs toward rejection. The canary
keeps its job as the live alarm, but stops judging the readers.

**How it is decided.** Re-score P1.1.4's reader screen with referee-called branches, and report which verdicts move. Fix
the rule before P1.3.3 screens any reader.

*Exit of P1.3.1.* The instrument half of the setup record: the input resolution and how each start was settled at it;
the referee's score per rung, with the targets in its units; the task panel per arm, the composite and the rule that
chose them; the fine-tune protocol, draws and learning rates; the label, frozen, with the `trainability` flag and the
size floors; the canary's tasks, score, layers and reservation, and why it disagreed with the referee; the readout-layer
rule and the floors per arm; who decides a branch is damaged.

## P1.3.2 — Stream, horizon and recipes

`[new runs]` *Needs P1.3.0's stream and P1.3.1's input resolution. Hands P1.3.3 the stream, the horizon and one recipe
per arm.*

**The stream and the horizon.** The choices in [L1](#l1--a-stream-correlated-like-a-cameras) and
[L2](#l2--a-horizon-long-enough-to-differentiate), settled on pilot drives: the stream source and its correlation doses,
the regime walk with its departures and dwells, the two IID controls, whether the healthy drives vary the stream for
P1.6, the horizon, the learning-rate schedule and DINO's momentum schedule. The pilot drives also give the power read
its first estimate of the seed spread at the full horizon. They are not pre-registered reads.

**The recipes.** Recipe tuning moves here from P1.2. The carried recipes are the starting points:

| Arm | Carried recipe | Source |
| -- | -- | -- |
| DINO-init SimSiam | the protections (layer-wise lr decay 0.75; no weight decay on norms, biases, position embeddings and tokens) at lr 9e-5 | [P1.2.5](../P1.2/P1.2.5.md#handover--what-p13-inherits) |
| MAE-init JE | the protections at lr 3e-5 | [P1.2.5](../P1.2/P1.2.5.md#handover--what-p13-inherits) |
| MAE | the paper's 512-d × 8 decoder plus the protections | [P1.2.2](../P1.2/P1.2.2.md) |
| DINO-init DINO | the protections; lr to re-choose with the student-drift fix | [P1.2.5](../P1.2/P1.2.5.md#the-collapse-control-and-dinos-objective-e) |

- *The rule.* Quality is judged on the linear and fine-tune rungs, with kNN as a constraint. A rate chosen on the linear
    rung spent the others unseen ([P1.2.5](../P1.2/P1.2.5.md)). The choice reads at least scene and traffic light. Gaps
    below the selection set's resolution count as ties, broken by a default stated in advance.
- *The selection set.* About 1,800 query frames per class, four times P1.2.5's, with five seeds per cell. That resolves
    about 1 point against P1.2.5's 2.3, which its choice needed partly by luck
    ([P1.2.5](../P1.2/P1.2.5.md#how-much-the-recipe-choice-can-be-trusted)). It is drawn by video, and it carries labels
    for every rung the rule reads.
- *The grid.* Both chosen cells sat at the top of their grids, so the grids extend upward. The schedule candidates
    ([L2](#l2--a-horizon-long-enough-to-differentiate)) enter the grid.
- *The horizon.* The bands bind to the whole schedule. So recipes are tuned at the horizon run, or on a prefix only once
    the pilot shows the ranking holds along the drive.

**MAE's second pass.** It opens MAE's arm ([P1.2.2](../P1.2/P1.2.2.md), Handover). Its one-pass baseline is the repaired
recipe's per-block profile. Its levers:

- the longer horizon, the most promising: the canary was still recovering when P1.2.2's pass ended, with a positive
    slope on every seed;
- the learning rate and a warmup *with* the large decoder. Every lr and warmup arm in P1.2.2 used the small decoder. The
    MAE paper's scaling rule gives about 1.9e-5 at batch 32, against the 1e-4 run;
- a decoder larger than the paper's, since decoder size cuts both ways (P0.5, P1.2.2);
- the mask ratio;
- a combined objective: MAE's loss plus a joint-embedding term.

It is read with a fine-tune probe, since label-free probing can understate MAE forgetting (Phase 0 handover).

**DINO-init DINO.** P1.2's DINO-objective drives started the student from the released student, so the read encoder
drifted toward it at any rate. The fix is certified on a zero-lr drive. Its first drive at a real rate is here, and is
the direct test of the objective's own gain (P1.2 audit, A2). The learning-rate grid was chosen on drifting drives, so
it is re-chosen. The momentum schedule is chosen with the horizon. The arm is read against B5-DINO, with the released
student as a second reference. On BDD's correlated frames, DINO's centred target goes near-uniform, and a camera-like
stream makes the frames more alike still. So this arm's collapse watch starts with its first long drive: the projector
suite read against the walk's own healthy spread, backbone RankMe beside it, neither gating the other.

**Settling heads.** Every new head is settled on the frozen encoder before adapting: a larger decoder, a combined
objective, DINO's heads. Plateaus so far took 550 (JE), 1,430 (MAE, 64-d decoder) and 2,522 steps (MAE, 512-d). The stop
rule is Question 4's.

**Fidelity to the reference.** Before the first tuned drive, the frozen encoders' features match the released reference
implementation's, and every recipe default matches the reference recipe or is recorded as a deliberate deviation (P1.2
audit, A5). P1.2.2's undersized decoder was this kind of gap, and it cost a substudy. The known deviations:

- the LayerNorm epsilon: 1e-5, against the released models' 1e-6;
- MAE's reconstruction target: raw pixels, not ImageNet-normalised;
- each crop draws its augmentation once per batch, not per image (DINO and SimSiam);
- DINO runs without the released gradient clip (0.3), last-layer freeze and weight-decay schedule, and the harness clips
    at 1.0;
- DINO's centre is estimated before step 0, because the checkpoint holds none;
- local crops run on interpolated position embeddings.

P1.2 kept the first two, because B5 and every adapted arm share them. P1.3 decides each at its own setup.

*Exit of P1.3.2.* The stream record; the horizon, the schedules and the cadence; one recipe per arm, with its selection
evidence; the fidelity record.

## P1.3.3 — The gate, the healthy null and the power read

`[new runs + analysis]` *Needs P1.3.1 and P1.3.2. Hands P1.3.4–P1.3.6 the pre-registration.*

This substudy calibrates the readers on P1.3's own recipes, stream and horizon, sizes the reads, and writes down every
claim before the data. The bands move more with the learning rate than with the start ([P1.1.4](../P1.1/P1.1.4.md)), so
this runs after tuning, never before.

### The gate

From [P1.1.4](../P1.1/P1.1.4.md): P1.3 reads degradation on an arm only once both hold.

1. *Its label-side panels pass the false-alarm bars on the recipe P1.3 reads.* The bands are re-fitted on P1.3's own IID
    drives: 10 calibration seeds and 5 fresh ones, named before the data. The bars are at most 2 of 15 false alarms per
    panel and at most 1 of 15 `degradation` labels. Every IID seed gets the full ladder at every read checkpoint. The
    fresh seeds stay out of the fine-tune panel's fit (P1.1 audit, G5). A check that cannot be read is flagged, never
    defaulted to a label.
1. *Its per-regime and breadth pools are sized from the power read,* and the past-regime target is pre-registered: 2
    points, or its equivalent in P1.3.1's score.

A label-free reader is not part of the gate. Arms with no passing reader are read through labels.

### The healthy null and the readers

- *Bands per arm,* on the stream, recipe and horizon P1.3 reads, at the cadence it reads. A reader is calibrated on the
    grid it will be read on: pooled drift fires more often on a dense grid ([P1.1.3](../P1.1/P1.1.3.md)).
- *DINO's objective, at P1.3's rate.* Read post hoc against healthy bands, the projector's signals called both of
    P1.2.5's forced-collapse switches early and stayed mostly quiet on healthy drives. The backbone followed later, on
    one switch only ([P1.2.5](../P1.2/P1.2.5.md#the-collapse-control-and-dinos-objective-e)). Those bands hold only at
    9e-5, rest on six walks, and carry the walk's order. So they are fitted again at P1.3's rate, on P1.3's stream. The
    projector leaving its band before the backbone is a lead for P1.6.
- *The pre-registered label-free readers.* MAE's middle-block panel (blocks 4–11, from P1.1.3) and DINO-init DINO's
    middle panel are scored out of sample on P1.3's drives (P1.1 audit, B1 and C1). Their injected-damage screen is
    re-run on P1.3's own drives, since the recipe and horizon changed. Every damage screen carries a specificity arm, a
    large weight change with no information loss ([P1.1.2](../P1.1/P1.1.2.md)). Re-init top 4 failed the referee on
    every arm; the next candidate is re-init of the top block alone ([P1.1.4](../P1.1/P1.1.4.md)). Their sensitivity to
    natural loss needs P1.3.5's positive controls.

### The power read

P1.3's pools and seed counts come from the referee's power, and P1.3.1 changed it. So P1.1.4 Part 4 is re-run on the
settled referee: per slice, rung and task (or composite), the minimum detectable past-regime loss at α = 0.05 (Holm) and
80% power, and the pool and seed count each needs to reach the targets. Additions over P1.1.4's version:

- *At the full horizon.* The spread comes from P1.3.2's pilot drives at the horizon actually run, not from one-pass
    corpora. A random-walk-like spread grows with the horizon.
- *The targets, restated.* Decision 1: past-regime losses at 2 points, with what 1 point would take also reported.
    Decision 2: per weather regime, the 100-shot fine-tune at 10 seeds, only in cells where 2 points is reachable; kNN,
    linear and the other cells are descriptive. Decision 3: breadth at 1 point, which needs 3–25× the val pool at 10
    seeds on three tasks; bus is read at 2 points or descriptively.
- *The loss's shape.* Power depends on when and how a loss appears: sustained, in the last quarter, or at the final
    reading alone ([P1.1.0](../P1.1/P1.1.0.md)). Natural forgetting builds slowly and sits on past regimes, while
    injected damage is sudden and diffuse. So the simulation injects a gradual, late, regime-local loss.
- *The current regime too.* The tracking question reads a gain on the regime the stream is in. Its subsets had ±5–10
    point intervals in P1.2.1, so tracking is sized as well.
- *The reading cadence.* The test takes the maximum over checkpoints, so more read checkpoints raise the bar a loss must
    clear. Denser checkpoints also multiply the ladder's cost. The simulation is run at the cadence P1.3 will read.
- *The reservations, sized together.* The canary, the breadth pool, the selection set and the head-settle slice all come
    out of the stream. Each is disjoint from the others and from all SSL training, drawn by video from a fixed seed.
    With a video stream, a reserved clip costs few stream frames ([L1](#l1--a-stream-correlated-like-a-cameras)); with
    keyframes, every reserved frame is one the stream does not train on. Either way, a pool's power grows only with the
    square root of its size, so all four are sized jointly against the stream they shrink.
- *A per-drive false-alarm budget.* The rule holds α = 0.05 per panel, yet a healthy drive alarmed on about 20% over two
    panels ([P1.1.1](../P1.1/P1.1.1.md)). P1.3 multiplies the panels: tasks per arm, kNN at several layers, middle
    blocks. So a family-wise false-alarm budget per drive is pre-registered.
- *The run-to-run floor,* from P1.3.0, folded in.

### The claims and their bars

Written and committed before P1.3.4's first pre-registered drive.

- *What "adapting beats freezing" means.* P1.2's gate judged JE on information (its linear rung) and MAE on trainability
    (its 100-shot fine-tune). One definition is fixed across arms: information, geometry, trainability, or a stated
    combination, such as information up with no trainability lost ([P1.2.1](../P1.2/P1.2.1.md)).
- *What "degraded" means.* Three choices are made explicit ([P1.1.4](../P1.1/P1.1.4.md), Open directions). The
    reference: the frozen start, or the matched IID control. The rung: kNN (geometry), linear (information), fine-tune
    (information plus trainability). The slice: per regime, at every checkpoint. Forgetting is a past-regime loss that
    persists. A transient dip on a regime the stream is not in, which recovers when the stream returns, is
    specialisation, read separately: 3 of 5 healthy JE walks showed one ([P1.1.1](../P1.1/P1.1.1.md)).
- *Which contrast separates the stream from the recipe.* The fall since the stream left a slice cannot separate the
    stream's effect from the recipe's ([P1.1.4](../P1.1/P1.1.4.md)). Only walk − IID per slice can, so it is the primary
    contrast.
- *The hypotheses, as small families.* P1.2.5's leads are hypotheses to pre-register here ([P1.2.5](../P1.2/P1.2.5.md)).
    They are listed under P1.3.4 and P1.3.5.
- *How the arms are chosen between.* The rule that picks the arm, or arms, carried into Phase 2, fixed before the
    long-horizon reads.

*Exit of P1.3.3.* The setup record, complete and frozen: the instrument half from P1.3.1, the stream and recipes from
P1.3.2, the bands and the gate's verdict per arm, the label-free readers kept or returned to candidates, pool sizes and
seed counts per arm, and the claims.

## P1.3.4 — Adaptation over the long horizon

`[new runs]` *Runs the pre-registered drives that P1.3.5 also reads.*

The main drive campaign: per arm, the walk drives beside their IID controls and the frozen floors (B5 and the positive
control are read beside every run, as Phase 1 requires). This substudy reads the plasticity side.

- **Leg (a), re-established.** Does each arm beat its two floors, at their best readout, on P1.3's setup? Read every
    rung, at every checkpoint, so that the time-to-payoff curve extends over the whole horizon.
- **Tracking.** While the stream is in a regime, does the arm gain on that regime against frozen, most of all on regimes
    far from its pretraining?
- **Loss of plasticity.** Over the long horizon, does the speed of adapting to a newly entered regime decay? Read with
    dormant-unit and weight-norm diagnostics (Dohare et al. 2024). The weight norms also test whether `trainability` is
    a weight-scale effect (Question 3).
- **MAE's horizon.** Does MAE pass its frozen start with more training?
- **Continuing against adapting once** (a pre-registered ablation; P1.2 audit, D1). P1.2 shows adapting on in-domain
    data beats freezing, but on a fixed domain that equals one offline adaptation. Frozen copies of a drive's
    checkpoints serve as the arms that adapt once, or a few times on a refresh schedule, each run into the rest of the
    stream beside the drive that keeps learning. They are read on the regime the stream is in and on the regimes it has
    left, at every rung. The schedule and the split are fixed in advance. Stopping earlier also trains for less, which
    alone favours the earlier checkpoint on kNN, so the contrast is matched in steps or in schedule
    ([P1.2.5](../P1.2/P1.2.5.md)). P1.2's read is exploratory: no difference detected on gentle recipes, at about ±2–2.5
    points.
- **The use-everything reference.** An offline, multi-epoch drive on all of the stream's frames, IID: the ceiling the
    project plan asks for early (B0, [experiments](../../../project-plan/experiments.md)). It frames how much of that
    ceiling continual learning reaches.
- **Attribution under P1.3's recipes.** JE switches the objective, so a JE gain could come from the switch rather than
    the data. The recipe moved MAE-init JE's attribution verdict: MIXED with the protections, STREAM-SPECIFIC without
    ([P1.2.5](../P1.2/P1.2.5.md)). So the off-domain controls are re-run, not optional. They run under P1.3's recipes,
    at ≥5 seeds, matched in unique images at the long horizon, read by Question 6's rule. They use a tighter off-domain
    filter, since P1.2's COCO and Places365 controls kept some street content (P1.2 audit, B9). Off-domain images have
    no video order, so the controls compare against the IID drive, not the walk.
- **Pre-registered hypotheses, gain side** ([P1.2.5](../P1.2/P1.2.5.md)): MAE-init JE's three small-object gains
    (pedestrian, sub-patch pedestrian, sub-patch truck); the 9e-5 recipe's 10-shot gain on night, from continuing and
    from one refresh; freezing early beating continuing on pooled scene kNN.

**Conditional ablations.**

- *The MAE ceiling test* (from P1.2.3). Run only if MAE still does not pass its frozen start over the long horizon: MAE
    from a shrunk start, P1.5's shrink-and-perturb dial, read against its own frozen start and against B5. If it gains
    against its own start, its no-gain at full strength is a ceiling, not an inability to adapt.
- *Driving content, or distance from ImageNet?* A candidate from P1.2.4, held for a decision
    ([Decisions](#decisions-this-design-needs)). On P1.2.1's recipe, BDD drives beat matched off-domain drives. Everyday
    photos (COCO) recover a tenth to a fifth of the gain, and scene photos (Places365) about half. The step from
    Places365 to BDD is not separated: BDD may help more because it is driving data, or because it is newer to an
    ImageNet-pretrained encoder. In the second case a deployment could adapt once, offline, on any data far enough from
    ImageNet. P1.2.4's yardstick, MAE reconstruction error, cannot separate the two, because it mostly tracks image
    contrast ([P1.2.4, A4](../P1.2/P1.2.4.md#the-novelty-measurement-a4)). A design that needs no yardstick: a drive on
    daytime BDD frames only, which carry driving content and read less novel than COCO. With video frames, daytime BDD
    is no longer limited to 29k keyframes.

## P1.3.5 — Forgetting and the cost of correlation

`[new runs + analysis]` *Reads P1.3.4's drives. Adds the positive controls as branches.*

The stability side, and the exit gate's leg (b).

- **Forgetting on the JE arms.** Past-regime loss per slice, at every checkpoint, on every rung of the readout ladder,
    on the task panel P1.3.1 chose. It is judged on the referee, with P1.1.4's label read against the arm's healthy IID
    bands: `degradation` when the linear rung drops, or kNN drops with a fine-tune rung beside it; `geometry` for kNN
    alone; `trainability` for a fine-tune drop alone. The canary is the live alarm, not the judge.
- **The cost of correlation, by dose.** Walk against each IID control, at each correlation dose
    ([L1](#l1--a-stream-correlated-like-a-cameras)). Does the cost grow with realism, as the camera-like stream
    predicts?
- **Recovery.** Where a loss appears, does it persist, and does it return on re-exposure? The project plan's offline
    audits apply after a fire: recoverability, and savings on relearning ([metrics](../../../project-plan/metrics.md)).
    P1.1.1's recovery pass is a ready-made design: steps on disjoint IID data, beside a restart-matched control. Each
    loss is summarised as backward transfer and the forgetting measure, per regime left.
- **Positive controls.** The exit gate requires the positive control to fire. On JE, injected damage of known size is
    the control. On MAE, a natural forgetting control is needed, because the middle-block panel's sensitivity on this
    recipe is untested without one: preferably a long single-regime branch from an MAE drive beside a matched twin, or
    Phase 0's task switch run on this recipe ([P1.1.4](../P1.1/P1.1.4.md)). DINO-init DINO's middle panel gets the same:
    its Part E collapse drives saved only their end, so it needs per-block checkpoints or a long single-regime branch.
- **The label-free readers, scored.** The MAE and DINO middle panels against the referee's calls, out of sample. Without
    a referee-confirmed natural loss on this recipe, a panel's sensitivity stays untested and is carried as such.
- **Pre-registered hypotheses, loss side** ([P1.2.5](../P1.2/P1.2.5.md)): the walk costs kNN against IID (6 of 6 drives
    in that direction in P1.2.5, one-sided q = 0.054); scene kNN erodes on the regime windows; costs arrive as geometry,
    then trainability, then information.
- **Learning rate as confound and lever.** At lr 1e-4 the walk cost JE twice the canary loss IID did, but the
    walk-specific excess rests on 1 of 3 seeds ([P1.1.1](../P1.1/P1.1.1.md), [P1.1.3](../P1.1/P1.1.3.md)). A clean test
    sets the rate from the drive's start, never switching mid-drive. The adverse-schedule test the project plan names
    for a false negative (no replay, long horizon, adverse schedule; [risks](../../../project-plan/risks.md)) runs here
    if the main drives show no forgetting.

## P1.3.6 — The selection knob

`[new runs]` *Needs P1.3.5's first reads, to choose the arms and the regimes where degradation shows.*

The exit gate's leg (c): does swapping a stock selection filter move the health trajectory? The novel claim is that
selection, not replay, is the lever ([novelty](../../../project-plan/novelty.md), N-A).

- **The filters.** No filter (the floor), reservoir, dedup and the loss gate, at a matched budget, on the arms and
    stream P1.3.5 points to. Each run reads the full health vector and the referee as P1.3.5 does.
- **What the loss gate selects.** The project plan takes MAE's reconstruction error as a free per-frame informativeness
    signal, and the loss gate keeps the frames with the highest raw error. P1.2.4 found the strongest argument against
    that reading: raw error tracks contrast. On BDD it is lowest at night (0.113 against 0.242 by day), so the gate
    would drop night frames for being dark, not for being already learned
    ([P1.2.4, A4](../P1.2/P1.2.4.md#the-novelty-measurement-a4)). So this substudy reports the night share the loss gate
    admits against the stream's own. A contrast-corrected score is filter design, and goes to Phase 2.
- **The dedup filter's layer.** Dedup scores frames by embedding distance, so it needs a layer for Phase 1's runs. It
    reads at the output and at Question 6's chosen layer, as a configuration of this substudy, not a choice for Phase 2.
- **Does a geometry cost matter?** A kNN drop with no fine-tune drop beside it (`geometry`) counts only if selection
    gets worse. The test: run the filter on adapted and on frozen embeddings, and compare what it picks
    ([P1.2.5](../P1.2/P1.2.5.md)). This is the direct evidence for the filter's layer, and for whether the fast edge's
    moving geometry matters.
- **Replay, as a comparator,** if P1.3.5 finds forgetting: a replay buffer at the same budget, so that selection is
    compared with the standard remedy.

## What P1.3 provides to P1.4, P1.5 and P1.6

P1.3 itself depends on none of them. Its drives provide:

- checkpoints at a steady cadence, with per-block features: P1.6's walk-referenced JE reader is built on them;
- optimizer and RNG state: P1.4's collapse ablation branches from them;
- the full health vector, projector and backbone surfaces both;
- healthy drives that leave room for P1.6's held-out-stream test ([L1](#l1--a-stream-correlated-like-a-cameras));
- the long-horizon recipes, for P1.5's dial (DINO's weights continued with SimSiam at every level, and whether DINO's
    own objective joins the dial once its fix is tested here).

## Moved elsewhere, and out of scope

- *The selection filter's layer* belongs to the filter's design, in Phase 2. P1.3 supplies the evidence (Question 6,
    P1.3.6).
- *A contrast-corrected informativeness score* is filter design, in Phase 2. P1.3.6 only checks what the stock loss gate
    selects.
- *A second knob for the controller* is a Phase 3 hypothesis. The controller decides which frames the backbone learns
    from, and could also decide how hard it learns from them, through the protections' strength or the learning rate. In
    P1.2.5, the plastic recipes gained on a newly entered regime and spent geometry and trainability to do it, while the
    gentle ones spent less and gained nothing detectable there. After a correction for the many windows read, only the
    9e-5 recipe's 10-shot gain on the new regime survives
    ([P1.2.5, Handover](../P1.2/P1.2.5.md#handover--what-p13-inherits)). P1.3's per-recipe reads of what adaptation
    spends are its evidence. It still has to be mapped onto the project's novelty claims.
- *Collapse.* P1.4 reads it, partly off P1.3's runs, with the collapse knobs as branches from P1.3's saved JE drives.
    P1.3 keeps DINO-init DINO's collapse watch and the canary's collapse check.
- *The JE label-free reader, specificity anchors and lead time* belong to P1.6.
- *Lightly pretrained starts and the init dial* belong to P1.5.
- *Whether the canary is good enough as the closed loop's live monitor* is Phase 3's question.
- *Federated learning.* Phase 1 is centralised. The data layer's drive key can later serve as a client key.
- *Dense tasks* (detection, full segmentation). They run into the 224 px limit and would change the recipe for every
    downstream study. Revisit only if Question 4 adopts a much higher resolution.

## Where each carried item lands

Every item earlier studies hand P1.3 has a home in this plan.

| Item | Source | Lands in |
| -- | -- | -- |
| Read every encoder at a layer chosen by one out-of-sample rule | P1.2 audit B1; P1.2.5 | Q6 |
| Evidence for the selection filter's layer; kNN at output and chosen layers | P1.2 audit B1; P1.2.2 | Q6, P1.3.6 |
| Tens of label draws per fine-tune rung, draw-aware | P1.2 audit A3 | Q3 |
| Fine-tune the IID drives too | P1.2 audit C1 | The gate |
| Fidelity to the reference before the first read | P1.2 audit A5; P1.2.5 | P1.3.2 |
| The audit's fix flags on | P1.2 audit A3, A5 | P1.3.0 |
| DINO-init DINO without its drift, lr re-chosen | P1.2 audit A2 | P1.3.2 |
| Who decides where two tests disagree | P1.2 audit E2 | L4 |
| Continuing against adapting once | P1.2 audit D1; P1.2.5 F3 | P1.3.4 |
| A tighter off-domain filter; attribution under P1.3's recipe | P1.2 audit B9; P1.2.4; P1.2.5 | P1.3.4 |
| Resample the probes' fit subsample; grid edges | P1.2 audit A4 | Q1, Q3 |
| Driving content or distance from ImageNet | P1.2.4 | P1.3.4 (candidate) |
| What the loss gate selects | P1.2.4 | P1.3.6 |
| The scale caveat | P1.2.4 | L1, L3 |
| A selection set that resolves ~1 point | P1.2.5 | P1.3.2 |
| A camera-like stream; forgetting on more than one regime | P1.2.5 | L1 |
| DINO-objective healthy bands at P1.3's rate | P1.2.5 | P1.3.3 |
| Leads as pre-registered hypotheses | P1.2.5 | P1.3.3–P1.3.5 |
| A second controller knob | P1.2.5 | Moved to Phase 3 |
| MAE's second pass | P1.2.2 | P1.3.2 |
| One definition of "adapting beats freezing" | P1.2.1 | The claims |
| The MAE ceiling test | P1.2.3 | P1.3.4 (conditional) |
| The gate: bands at 10 + 5 seeds, pools from the power read | P1.1.4 | The gate |
| Decisions 1–3: the targets | P1.1.4 | The power read |
| The label frozen, `trainability`, size floors | P1.1.4 | Q3 |
| Why the canary and the referee disagree | P1.1.4; P1.2.0 | Q5 |
| Who decides a branch is damaged | P1.1.4 | Q7 |
| MAE's middle panel out of sample, with a forgetting control | P1.1.3; P1.1.4; P1.1 audit B1, C1 | P1.3.3, P1.3.5 |
| DINO-init DINO's momentum schedule and middle panel | P1.1.4 | L2, P1.3.5 |
| Longer horizons; sharper evaluation | P1.1.4, Open directions | L2, P1.3.1 |
| Resume optimizer state; mask or match restarts | P1.1.3; P1.1.4 | L2 |
| A competence stop on linear and fine-tune, kNN as constraint | P1.1 audit C2 | Q4, P1.3.2 |
| Held-out streams for P1.6 | P1.6 design notes | L1, P1.3.2 |

## Ruled out — not to repeat

- *Choosing on one seed.* Part A's one-seed grid ranked 3e-5 over 9e-5 by 0.002; on three seeds 9e-5 led by 0.022
    ([P1.2.5](../P1.2/P1.2.5.md)).
- *Choosing a recipe on the linear rung alone.* It spends kNN and fine-tuning unseen ([P1.2.5](../P1.2/P1.2.5.md)).
- *Small selection sets for layers.* 150 + 150 and 450 + 450 chose readout layers too noisily
    ([P1.2.2](../P1.2/P1.2.2.md), [P1.2.5](../P1.2/P1.2.5.md)).
- *Three label draws.* Too few in both directions ([P1.2.2](../P1.2/P1.2.2.md)).
- *An undersized MAE decoder.* The 64-d × 2 decoder damages the last blocks, and no learning-rate or warmup change
    rescues it ([P1.2.2](../P1.2/P1.2.2.md)).
- *A fine-tune rule "below every healthy seed at any checkpoint".* It fired by chance on most healthy drives
    ([P1.1.4](../P1.1/P1.1.4.md)).
- *Label variants that count a fine-tune drop alone, or read linear only.* Each broke a bar or missed a
    referee-confirmed loss ([P1.1.4](../P1.1/P1.1.4.md)).
- *A Welch interval over five seeds with an outlier,* and *pooled canary–referee comparisons at unmatched time-of-day
    weights.* Both misread the lead case ([P1.1.4](../P1.1/P1.1.4.md); P1.1 audit, G2).
- *Canary power injected from step 0.* Seeds coincide at the start, which flatters power about twofold (P1.1 audit, G3).
- *Re-init of the top 4 blocks as a specificity control.* It failed the referee on every arm
    ([P1.1.4](../P1.1/P1.1.4.md)).
- *IID-referenced label-free readers on JE.* The healthy walk leaves the IID bands as far as damage does
    ([P1.1.4](../P1.1/P1.1.4.md)).
- *Readers that read the lever, not the information.* Procrustes, intrinsic dimension, cosine drift, uniformity, RankMe
    and loss track weight change, not information loss ([P1.1.2](../P1.1/P1.1.2.md)).
- *Output CKA drift read on past strata, or against a walk-calibrated null.* No better than pooled, or swallows the
    damage ([P1.1.3](../P1.1/P1.1.3.md)).
- *Wells stopped on the SSL loss plateau, or a competence stop on kNN alone* ([P1.1.0](../P1.1/P1.1.0.md)).
- *The canary as collapse arbiter.* A 3-class canary barely sees a large projector collapse
    ([P1.1.1](../P1.1/P1.1.1.md)).
- *MAE reconstruction error as a novelty yardstick.* It tracks image contrast ([P1.2.4](../P1.2/P1.2.4.md)).
- *From-scratch starts.* Their frozen floor is a random network that any training beats, and the tiny from-scratch ViT
    could not learn the canary ([P1.1.0](../P1.1/P1.1.0.md), [P1.2.0](../P1.2/P1.2.0.md)).

## Decisions this design needs

Each carries a recommendation. Only the work that depends on a decision waits for it.

1. *The stream source.* Recommended: BDD100K's videos, sampled at a few frames per second, with keyframes ordered by
    drive as the fallback. This needs the videos' availability, size and terms checked, and storage on the project
    share.
1. *The horizon.* Recommended: set by P1.3.2's pilot, with about ten passes' worth of frames as the working target.
1. *The compute budget, and whether all four arms get the full campaign.* A tenfold horizon makes a drive about 3.5
    card-hours at 224 px. The ladder at a dense cadence and tens of label draws may cost more than the drives. P1.3.0's
    cost model gives the figure. Recommended: all four arms through P1.3.2's pilots, then a full campaign on the arms
    that differentiate, by a rule fixed in advance.
1. *ZOD's timing.* The plan places it in Phase 4. Recommended: P1.3 builds and tests the drop-in, and moves to ZOD only
    if BDD's scale proves the limit.
1. *Driving content or distance from ImageNet.* Recommended: run it as P1.3.4's ablation if the video stream makes
    daytime BDD large enough. Otherwise hold it for P1.5.

## Artifacts

None yet. Each substudy lists its own.
