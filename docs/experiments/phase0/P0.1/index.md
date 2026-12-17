## The value proposition

The project's question is whether a self-supervised model, trained on a stream of correlated data, stays healthy, and
whether we can tell without labels. Before any of that can be asked, there has to be an apparatus: a loop that streams
data into a model one batch at a time, and a set of health instruments that watch the model while it learns.

P0.1 builds that apparatus. Think of it as assembling the test bench before calibrating any gauge on it. Every later
Phase-0 study (collapse, forgetting, instability, representation degradation) runs on this bench. So does the Phase-1
harness that grows out of it.

Two design choices carry weight downstream:

- **Labels never touch training.** They are used only to order the stream and to build held-out evaluation sets. This is
    the "label-free" promise made structural, not just a convention.
- **Correlation enters only in the stream.** The optional warm start is pre-trained on *shuffled* data. Pre-training on
    the correlated order would bake the effect under study into the "clean" starting point.

## Results

**The loop runs end-to-end ([P0.1.0](P0.1.0-summary.md)).** The stream serves STL-10 one class block at a time, a
synthetic stand-in for correlated real-world data. Both backbones run on it: MAE, which learns by reconstructing masked
images, and SimSiam, a joint-embedding method that can collapse. Each starts either from scratch or from the shuffled
warm start. The only selection policy is the baseline floor: accept every sample, in arrival order. The instruments
(effective rank, representation drift, and kNN / linear probes) run on a fixed probe set and are logged beside the
training loss.

**The instruments respond.** In all four backbone × start combinations the loss falls, effective rank falls under the
correlated stream, and drift accumulates across class blocks. The catch is scale: these are short runs on a tiny model,
so they validate the harness, not any scientific claim. Probe accuracy sits near chance by design.

**The bench is portable.** The same matrix reproduces on a Gaudi 2 accelerator, at the same settings and seed, with
every logged value finite. Runs that start from identical weights track the CPU runs closely. This is an infrastructure
milestone: it unblocks running at scale on that hardware, which later phases rely on.

**What it does not settle.** A falling rank or a rising drift is *movement*, not a verdict. On its own it cannot tell
degradation apart from healthy adaptation. That is why every later Phase-0 study builds a positive control: a run forced
into a known failure, beside a healthy twin, with a firing bar fixed in advance.

## The one-line takeaway

The streaming loop and its label-free health instruments run end-to-end, on CPU and on Gaudi, and the instruments move
under a correlated stream; reading that movement as health or harm is left to the positive controls of P0.2 onward (P0.1
✅).
