# XOR (NEAT)

This example evolves a neural network that computes exclusive or (XOR) with NEAT. XOR is the standard first test
for NEAT. It is tiny, but no network without a hidden node can compute it, so NEAT has to grow structure to solve
it.

It is a port of the `xor` experiment in [goNEAT](https://github.com/yaricom/goNEAT), which follows the XOR
experiment in Stanley and Miikkulainen's NEAT paper. [Deviations and choices](#deviations-and-choices) lists where
it departs from the paper.

## Running the demo

The example needs Zig 0.17.1 or later. Run it from this directory, because it reads `data/` relative to the
working directory:

```bash
cd examples/xor
zig build run -Doptimize=ReleaseFast
```

Options go after `--`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--seed <n>` | `-1` | Random seed; `-1` uses the current time. The seed used is printed at the end |
| `--out <dir>` | `out` | Output directory; a previous one is moved aside first |
| `--log_level <debug\|info\|warn\|error>` | from the options file | Overrides `log_level` |

For example:

```bash
zig build run -Doptimize=ReleaseFast -- --seed 1
```

Run the tests with `zig build test`. They run 100 trials from the normal seed genome and 40 from a seed genome
whose inputs start disconnected, and check that winners are found and stay small.

The example runs 100 independent trials of up to 100 generations each, and a trial stops as soon as a network
solves XOR. At the end it prints per-trial statistics and the seed. The output directory holds:

- `XOR.dat` and `XOR.npz`: per-generation statistics, readable with NumPy
- for each trial, population dumps every 10 generations
- the winner's genome (`xor_winner_genome`), and its network as a DOT graph and a Cytoscape JSON graph
- `xor_optimal`, when a winner has the minimal 5 nodes (one hidden node)

### Data files

| File | Contents |
| --- | --- |
| `data/basic_xor.neat` | NEAT parameters |
| `data/xorstartgenes` | Seed genome: a bias and 2 inputs, each linked straight to 1 output |
| `data/xordisconnectedstartgenes` | Seed genome where only the bias is linked to the output; used by the tests |

The parameters match goNEAT's `data/xor.neat` value for value, except for the compatibility method (see below).
The seed genomes are goNEAT's, with activation names written in zig-NEAT's style.

## How it works

### NEAT

NEAT, NeuroEvolution of Augmenting Topologies, evolves both the weights and the structure of neural networks. It
has three key ideas:

- **Start minimal.** Every network starts with no hidden nodes. Mutations add connections and nodes over time, so
  networks only grow as large as they need to be.
- **Historical markings.** Each new connection gets an innovation number. Crossover lines up genes by these numbers,
  so networks with different structures can be mated sensibly.
- **Speciation.** Networks are grouped into species by how different their genes are. Networks compete mainly within
  their species, which protects a new structure while its weights are still being tuned.

### The task

Each network has a bias input fixed at 1.0, two inputs, and one output with the steepened sigmoid
1 / (1 + e^(−4.92x)). It is shown the four patterns (0, 0), (0, 1), (1, 0) and (1, 1), with the network cleared between
patterns. The correct outputs are 0, 1, 1 and 0.

### Fitness

As in the paper, the error is the sum of the distances between the output and the correct answer over the four
patterns. Fitness is (4 − error)², which rewards each improvement more as the network gets closer to a solution.
The maximum is 16.

A network **solves XOR** when its fitness is above 15.5, which means its total error is below about 0.063.

## Deviations and choices

| Setting | This example | Paper | Reason |
| --- | --- | --- | --- |
| Solved when | Fitness above 15.5 (total error below about 0.063) | The paper does not state its criterion | Kept from goNEAT. Every output must be close to 0 or 1, not just on the right side of 0.5, so this is a strict test |
| Generations per trial | At most 100 | No cap; the slowest of 100 runs took about 90 generations | Kept from goNEAT. Together with the strict threshold, this is why some trials fail (see [Results](#results)) |
| Population | 200 | 150 | Kept from goNEAT |
| Add link probability | 0.08 | 0.05 | Kept from goNEAT |
| Weight mutation probability | 0.9 | 0.8 | Kept from goNEAT |
| Stagnation | Species stop reproducing after 50 generations without improvement | 15 | Kept from goNEAT. With trials capped at 100 generations this rarely matters |
| Disabling and re-enabling links | Off (probability 0) | 75% chance an inherited gene stays disabled if either parent had it disabled | Kept from goNEAT |
| Add node probability, c₁ = c₂ = 1.0, c₃ = 0.4, δt = 3.0, interspecies mating 0.001, mutation-only 25% | Same | Same | As published |
| Steepened sigmoid | 1 / (1 + e^(−4.924273x)) | 1 / (1 + e^(−4.9x)) | goNEAT's constant, from the original C++ NEAT |
| Starting weights | 0 in the seed genome, then every weight is given a random Gaussian perturbation when the population is created | A random weight per connection | Same effect |
| Compatibility method | `fast` | — | goNEAT's file uses `linear`. Both give the same distance; `fast` takes advantage of genes being sorted by innovation number, and zig-NEAT can also stop early once a species threshold is passed |

## Results

One run of 100 trials with `--seed 1`, built with ReleaseFast on an 8-core Mac. goNEAT's executor was run the same
way, with the same seed number, for comparison. The two use different random number generators, so their trials
differ, but the averages should be close.

| | Trials solved | Mean evaluations per solve | Winner size, mean | Wall time |
| --- | --- | --- | --- | --- |
| zig-NEAT | 88 of 100 | 11,266 | 7.6 nodes, 15.0 genes | 6 s |
| goNEAT | 89 of 100 | 10,681 | 7.4 nodes, 14.5 genes | 10 s |
| NEAT paper | 100 of 100 | 4,755 | 2.35 hidden nodes (6.35 nodes), 7.48 enabled connections | — |

zig-NEAT and goNEAT agree closely, so the port behaves like the original. Both fall short of the paper. The
strict 15.5 threshold and the 100-generation cap mean that a slow trial counts as a failure instead of finishing
late. The paper's settings also differ (population 150, stagnation after 15 generations). Evaluations are counted
as population size × generation plus the winner's index, as in goNEAT, and averaged over solved trials only.

## Sources

Omelianenko, Iaroslav. "goNEAT: The GoLang Implementation of NeuroEvolution of Augmented Topologies (NEAT)."
GitHub. Accessed December 17, 2026. https://github.com/yaricom/goNEAT.

Stanley, Kenneth O. "Efficient Evolution of Neural Networks through Complexification." PhD diss., University of
Texas at Austin, 2004. https://nn.cs.utexas.edu/downloads/papers/stanley.phd04.pdf.

Stanley, Kenneth O., and Risto Miikkulainen. "Evolving Neural Networks through Augmenting Topologies."
*Evolutionary Computation* 10, no. 2 (2002): 99–127. https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf.
