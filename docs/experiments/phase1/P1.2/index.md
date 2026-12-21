# P1.2 — does a backbone that keeps learning beat one left frozen?

Study-level summary of the P1.2 group, which has to earn the project the right to *continue* training:
[P1.2.0](P1.2.0-summary.md) the readout tools, [P1.2.1](P1.2.1-summary.md) the gate read, [P1.2.2](P1.2.2-summary.md)
the MAE recipe diagnosis, [P1.2.4](P1.2.4-summary.md) attribution and widening, [P1.2.5](P1.2.5-summary.md) strong
starts, the payoff curve and a wider task panel. The lightly pretrained start, planned as P1.2.3, is covered by P1.5's
init sweep, and its MAE question by P1.3. Detail lives in the substudy distillates linked here and, one level down, in
the detail docs beside it (`P1.2.{0,1,2,4,5}.md`). The study was peer-reviewed in its [audit](audit.md).

## The value proposition

The project assumes that a backbone living on a data stream should keep learning from it. Everything else it builds —
the selection filter, the health monitor, the controller that re-aims selection — exists to make that learning safe. So
the first question is blunt: does continued self-supervised training on the stream beat freezing a good off-the-shelf
encoder? If not, a deployment should freeze and skip the loop, and the project reframes to *selection for efficiency*.
This is the first of the Phase-1 exit gate's three tests.

The test is built to be fair. Adapted and frozen encoders start from identical weights. The encoder trains on a
correlated "walk" through driving conditions (day, rain, dusk, night), as a car's camera sees them. It is scored on
untouched evaluation frames at several label budgets. Those frames share the training frames' distribution, so the
domain is new but fixed. A "gain" is always a difference against a frozen encoder, the *floor*: mainly the model's own
start, and also the best frozen encoder available, so that a weak start cannot flatter the result. The gates read every
encoder at its output. A deployment that freezes can read whichever inner layer works best, though, so the audit added
that read. And the gain must not come more cheaply, from a one-off adaptation on generic images.

The main gate's two backbones share one MAE-pretrained start. MAE continues it with its own objective, rebuilding hidden
patches. The "joint-embedding" backbone (JE) continues it with SimSiam, which pulls two views of a frame together, so JE
is a hybrid, not an independent model. P1.2.5 then adapted an independent, stronger start: DINO.

## Results

- **P1.2.0 — the tools, and a hidden artifact.** A readout ladder scores an encoder three ways: a nearest-neighbour read
    (the *geometry* the selection filter uses), a linear probe (the *information* a simple classifier can read) and a
    short fine-tune (how well it trains on a few labels). The early dip in earlier continued-training runs came mostly
    from randomly initialized training heads, so heads now train first on the frozen encoder. A second task,
    traffic-light presence, joined the scene label because it has more room to improve.
- **P1.2.1 — the gate: JE passes, MAE fails.** After one pass over ~56,000 new frames, a linear probe reads both tasks
    better from JE than from its frozen start. On scene that holds only against the floor's output; at the floor's best
    layer little scene gain is left, while the traffic-light gain holds. MAE reads worse on every scene measure.
- **P1.2.2 — MAE's failure was the recipe, but fixing it is not enough.** The training decoder was far smaller than
    MAE's own design, and it damaged the encoder's last layers. Repaired, and with fine-tuning protections that keep the
    early layers near their pretrained weights, MAE stops losing to its frozen start but does not gain: a FAIL under the
    pre-registered bars. It covers one pass over a fixed domain, so MAE stays in the programme as one of P1.3's arms.
- **P1.2.4 — on P1.2.1's recipe JE's gain needs the domain's data; the protections guard its geometry.** A one-off
    adaptation on everyday photos recovers little of the gain, and on scenes with road and driving removed about half.
    Both controls keep some street content, which only makes the test harder. The gap between them is not novelty;
    whether BDD itself sits further from the pretraining images is open. The protections lifted the gain on every
    readout at the output. Under P1.2.5's changed conditions, with and without them, no difference in the linear gain
    was detected (the unprotected rate sat at the edge of its search); what they keep is the nearest-neighbour read and
    fine-tuning. Each recipe beats the best frozen backbone (DINO) on one task, read at DINO's output. At DINO's best
    layer only the protected recipe's scene margin holds, and only in P1.2.4's run: in P1.2.5's repeat the frozen
    floors' best layers read alike on scene, and the margin over them is about a point, not shown.
- **P1.2.5 — a strong start still gains, narrowly; one pass is too short to choose.** DINO's weights, continued with
    SimSiam at the rate a three-seed search chose (a second confirmation, prompted by the first), beat frozen DINO on
    both main tasks: about 4 points on scene, and 3–4 against every frozen encoder at its best layer. Generic images
    cannot reproduce it, but it shows on almost no other task. That rate costs scene nearest-neighbour accuracy (read at
    the output) and the scene fine-tunes; P1.1.4's damage rule counts these as recipe costs, not damage. DINO's own
    objective is inconclusive against its frozen start, because its read encoder drifts toward a second network in
    DINO's checkpoint; against that network it gains on most readouts (on the linear probe, only at the output). Its
    collapse check missed its bar, though read afterwards against healthy drives, the projection head catches forced
    collapse early. The MAE-started hybrid passes again, with a smaller gain. In exploratory reads, the hybrid's gain
    reaches small objects, and no regime measurably gives its linear gain back within the walk. Against a shuffled
    control, the same frames in random order, P1.1.4 finds the hybrid losing on the regime the walk left behind.

**The exit gate's adaptation test passes, for pretrained starts. By P1.2.5's table the claim is "Qualified":** adapting
on in-domain driving data beats a strong frozen start, on some tasks. "Strong" would need gains on most of the four-task
panel. A test over the seeds alone would count three of four, but those gains are below what the panel resolves, so
breadth is open, not ruled out. P1.2.4's "Strong" rested on a weak start. Its attribution holds on P1.2.1's recipe; with
the protections, in P1.2.5's conditions, it reads mixed, road-free scenes reproducing all of the scene gain. Re-run
without them under the same conditions it holds again, so the recipe, not the conditions, most likely moved it. The
honest scope: the linear probe, the two main tasks, 3–4 points on scene against the best frozen readout, one pass at 224
px, on a fixed domain.

**Status: P1.2 closes ✅\*.** The substudies keep their status as completed work. The asterisk carries three qualifiers:

- the claim is in-domain adaptation, on a fixed domain, not yet continuous learning;
- it covers pretrained starts only; the lightly pretrained start is P1.5's;
- against the floor's best layer, the hybrid's gain depends on the run: across its four drives its scene gain holds only
    in P1.2.4's confirmation, and its traffic-light gain holds on three and sits on a knife-edge on the fourth, P1.2.5's
    protected repeat. Unprotected DINO-init SimSiam's gain sits at the edge of zero there. P1.2.4's Strong claim and
    most nearest-neighbour comparisons hold only against the floor's output readout. The exceptions hold at every layer:
    DINO's own objective's scene nearest-neighbour gain, the losses of the unprotected drives, of P1.2.1's hybrid and of
    MAE ([P1.2.5](P1.2.5-summary.md)), and the repaired MAE's small shortfall ([P1.2.2](P1.2.2-summary.md)).

**What P1.2 hands to P1.3.**

- **Three equal arms and a fourth explored.** P1.3 runs DINO's weights with SimSiam (the pre-registered vehicle), the
    MAE-started hybrid (the broadest linear gain) and MAE (does it adapt over a longer horizon?) as peers, and chooses
    after. [P1.1.4](../P1.1/P1.1.4-summary.md) added DINO's own objective as a fourth, its drift fixed in the code and
    the fix certified on a zero-rate drive. Recipe tuning moves to P1.3, choosing on more than one readout; a second MAE
    pass from P1.2.2's repaired recipe opens MAE's arm.
- **Read geometry and information, every readout at every checkpoint.** The two disagreed throughout P1.2. Against the
    shuffled control, the walk's nearest-neighbour cost reads as reorganized geometry on DINO's weights at the higher
    rate, because the shuffled drives fine-tune like the walk. On the hybrid, read at the output, it reads as damage: in
    P1.2.1 the short fine-tune falls with it, and on the protected repeat the longer one does, on a knife-edge. No such
    call survives a correction for the many comparisons read, so all are leads.
- **Measurement rules, collected in [P1.3's design notes](../P1.3/design.md#where-each-carried-item-lands).** Every
    encoder, frozen and adapted alike, read at a layer chosen by one out-of-sample rule. Tens of labelled-example draws
    per fine-tune, since a few are too noisy at low label budgets. Fine-tunes on the shuffled drives too, so the rule
    can tell reorganized geometry from damage. A task panel fixed in advance, and a held-out pool large enough to
    resolve the gains P1.2.5 could not call.
- **Continuous learning still has to beat adapting once.** On a fixed domain, learning on the stream amounts to one
    offline adaptation. A first, exploratory read detects no difference on the gentle recipes' linear probe; on two of
    the three more aggressive ones, continuing into a new regime pays, at a cost to the geometry. It is a lead: after a
    correction for the many windows read, only the 10-shot gain on the claim arm's recipe stands. P1.3 runs it as a
    pre-registered ablation over its longer, shifting horizon.
- **Readers moved on.** Label-side reading of degradation on every P1.3 arm is [P1.1.4](../P1.1/P1.1.4-summary.md)'s;
    the label-free readers a deployment needs are P1.6's.
- **The numbers are bound to their software image.** Every P1.2 run used the Gaudi image retired after P1.2 (Ubuntu
    22.04, PyTorch 2.10). P1.3 runs on its successor, which gives different numbers at the same seed and settings. So
    P1.2's verdicts carry forward, but its gains, floors and bands are not baselines to subtract from a P1.3 number:
    re-run them on the current image first (see [Developing](../../../developing.md#which-image-backs-which-results)).

## The one-line takeaway

Adapting a pretrained encoder on in-domain driving data beats freezing it, even a strong one, within narrow limits: on
the linear probe, for joint-embedding training, because of the driving data, by 3–4 points on scene even against the
frozen encoder's best layer, and on few tasks within one pass. MAE, even with a repaired recipe, only matches its frozen
start. Which backbone carries the project waits on P1.3's longer horizon.
