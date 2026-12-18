# Double Pole Balancing (NEAT)

This example evolves controllers for the **double pole balancing** benchmark with NEAT. A cart on a 4.8 m track
carries two poles of different lengths. The network must push the cart left or right to keep both poles upright
without running off the track. It has two variants:

- **Markov (DPV):** the network sees all six state variables, velocities included.
- **Non-Markov (DPNV):** the network sees only positions, so it must infer velocities with recurrent connections.

It is a port of the `pole2` experiment in [goNEAT](https://github.com/yaricom/goNEAT), which follows Stanley and
Miikkulainen's NEAT paper. [Deviations and choices](#deviations-and-choices) lists where it departs from the
paper.

## Running the demo

The example needs Zig 0.17.1 or later. Run it from this directory, because it reads `data/` relative to the
working directory:

```bash
cd examples/cart2pole
zig build run -Doptimize=ReleaseFast
```

That runs the Markov variant. Options go after `--`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--experiment <name>` | `cart_2pole_markov` | `cart_2pole_markov`, `cart_2pole_non-markov`, or `cart_2pole_markov_parallel` |
| `--max_workers <n>` | `50` | Number of workers for `cart_2pole_markov_parallel` |
| `--seed <n>` | `-1` | Random seed; `-1` uses the current time. The seed used is printed at the end |
| `--out <dir>` | `out` | Output directory; a previous one is moved aside first |
| `--log_level <debug\|info\|warn\|error>` | from the options file | Overrides `log_level` in the `.neat` file |

To run the non-Markov variant:

```bash
zig build run -Doptimize=ReleaseFast -- --experiment cart_2pole_non-markov
```

To run the Markov variant with organisms evaluated in parallel:

```bash
zig build run -Doptimize=ReleaseFast -- --experiment cart_2pole_markov_parallel --max_workers 8
```

Run the unit tests with `zig build test`. They run short versions of each variant and check that winners are
found.

Each variant runs `num_runs` independent trials of up to `num_generations` generations. Both are set to 10
trials of 100 generations. At the end the example prints per-trial statistics and the seed. The output directory
holds:

- `<experiment>.dat` and `<experiment>.npz`: per-generation statistics, readable with NumPy
- for each trial, population dumps every `print_every` generations
- the winner's genome (`pole2_winner_genome`) and a Cytoscape JSON graph of its network

### Configuration files

| File | Contents |
| --- | --- |
| `data/pole2_markov.neat` | NEAT parameters for the Markov variant |
| `data/pole2_markov_startgenes` | Seed genome: 6 state inputs and a bias, wired straight to 1 output |
| `data/pole2_non-markov.neat` | NEAT parameters for the non-Markov variant |
| `data/pole2_non-markov_startgenes` | Seed genome: 3 position inputs and a bias, wired straight to 1 output |

These match goNEAT's files value for value; only the parameter names differ.

## How it works

### The system

The state is the cart position x and velocity ẋ, plus the angle θ and angular velocity θ̇ of each pole. The poles
are 1.0 m and 0.1 m long, and because they differ in length they respond differently to the same push. That is
what makes balancing both possible. The physics follows Wieland's equations of motion. They are integrated with
fourth-order Runge-Kutta at a 0.01 s step, and the network acts every 0.02 s. A pole falls when it passes ±36° from
vertical, and the run also fails if the cart leaves the ±2.4 m track.

The network has one output with a steepened sigmoid, 1 / (1 + e^(−4.92x)). The output o in [0, 1] becomes a force
of (o − 0.5) × 20 N, which spans [−10, 10] N.

### NEAT

NEAT, NeuroEvolution of Augmenting Topologies, starts from minimal networks with no hidden nodes and adds nodes
and connections by mutation. Historical markings (innovation numbers) let networks of different shapes cross
over. Speciation protects new structure until its weights are tuned. Stanley and Miikkulainen used double pole
balancing as their main benchmark, and NEAT solved both variants with fewer evaluations than the methods it was
compared against.

### Markov variant (DPV)

- **Inputs.** All six state variables plus a bias of 0.5, each scaled to [0, 1].
- **Fitness.** The number of steps both poles stay up, out of a maximum of 100,000 (about 33 minutes of
  simulated time).
- **Solved when.** An organism balances for all 100,000 steps.

### Non-Markov variant (DPNV)

- **Inputs.** Cart position x / 4.8, the two pole angles θ / 0.52, and a bias of 1.0. There are no velocities.
- **Fitness.** Gruau et al.'s anti-oscillation fitness over 1,000 steps, starting with the long pole at 1°:
  F = 0.1 f₁ + 0.9 f₂. Here f₁ = t / 1000, where t is the number of steps balanced. f₂ is 0 if t < 100, and otherwise
  0.75 divided by the sum of |x| + |ẋ| + |θ₁| + |θ̇₁| over the last 100 steps. Swinging the poles to keep them up is
  penalized, so the network has to work out the velocities internally.
- **Solved when.** Each generation, the champion of the best species that improved since it was last checked
  goes through two tests. First it must balance for 100,000 steps from the 1° start. Then it runs a
  generalization test from 625 starting states: every combination of 0.05, 0.25, 0.5, 0.75 and 0.95 for x, ẋ, θ₁
  and θ̇₁, scaled to each variable's range, with the short pole upright. It must balance from at least 200 of
  them for 1,000 steps each.

## Deviations and choices

| Setting | This example | Paper | Reason |
| --- | --- | --- | --- |
| Markov starting state | All zero; both poles upright | Long pole at 1° (NEAT; Gomez & Miikkulainen) | Kept from goNEAT. Starting from rest changes the task, so evaluation counts are not directly comparable to the paper's |
| Non-Markov starting state | Long pole at 1° | 1° (NEAT); 4.5° (Gomez & Miikkulainen) | As in the NEAT paper |
| Input scaling | Markov: [0, 1]. Non-Markov: x / 4.8 and θ / 0.52, roughly [−0.5, 0.5] and [−1.2, 1.2] | All state variables scaled to [−1, 1] | Kept from goNEAT. The steepened sigmoid and evolved weights absorb the different ranges |
| Velocity scaling (Markov) | (v + 1) / 2, assuming ±1 m/s and ±1 rad/s | [−1, 1] | Kept from goNEAT. Larger velocities fall outside [0, 1] but are not clipped |
| Pole masses | 1.0 kg and 0.1 kg; cart 1.0 kg | Deferred to Wieland (1991) | Kept from goNEAT. Neither paper states the masses, and Wieland's report could not be checked |
| Markov fitness | Steps balanced, divided by 100,000 | Steps balanced | Same ordering; the normalized form also gives the error value the statistics report |
| Generalization starting states | x ±2.16 m, ẋ ±1.35 m/s, θ₁ ±3.6°, θ̇₁ ±8.6°/s | 0.05–0.95 "scaled to the range of the input variable" (NEAT); −0.9 to 0.9 (Gomez & Miikkulainen) | Kept from goNEAT, which states the ranges explicitly |
| Population size | 1,000 in both variants | 150 for DPV, 1,000 for DPNV | Kept from goNEAT |
| Compatibility | c₁ = c₂ = 1.0, c₃ = 3.0, δt = 3.0 in both | DPV: c₃ = 0.4, δt = 3.0. DPNV: c₃ = 3.0, δt = 4.0 | Kept from goNEAT, which uses the DPNV weight coefficient with the DPV threshold |
| Add node / add link probability | Markov: 0.3 / 0.5. Non-Markov: 0.01 / 0.5 | 0.03 / 0.05 (population 150); 0.03 / 0.3 (population 1,000) | Kept from goNEAT |
| Weight mutation probability | Markov 0.9, non-Markov 0.8 | 0.8 | Kept from goNEAT |
| Interspecies mating rate | 0.01 | 0.001 | Kept from goNEAT |
| Recurrent-only link probability | Markov 0.1, non-Markov 0.5 | Not stated | Non-Markov needs recurrent links to estimate velocities |
| Stagnation | Species stop reproducing after 15 generations without improvement | 15 | As published |
| Steepened sigmoid | 1 / (1 + e^(−4.924273x)) | 1 / (1 + e^(−4.9x)) | goNEAT's constant, the value from the original C++ NEAT |
| Disconnected networks | Fitness of 1 step (Markov) or 0.0001 (non-Markov) | Not stated | Keeps such organisms in the gene pool instead of giving them zero |
| Action | Continuous force | Continuous force in [−10, 10] N | As published. The code also supports a discrete ±10 N mode, which is not used |
| Trials | 10 runs of up to 100 generations | 120 runs (DPV) and 20 (DPNV), no fixed cap | Shorter default so a run finishes quickly |

## Results

One run of each variant with `--seed 1`, built with ReleaseFast on an 8-core Mac. Each run has 10 trials of up to 100
generations.

| Variant | Trials solved | Mean evaluations per solve | Winner size, mean | Wall time | NEAT paper |
| --- | --- | --- | --- | --- | --- |
| Markov (DPV) | 10 of 10 | 43,775 | 20.7 nodes, 41.4 genes | 47 s | 3,600 evaluations, population 150 |
| Non-Markov (DPNV) | 8 of 10 | 36,874 | 5.6 nodes, 9.5 genes | 31 s | 33,184 evaluations, generalization 286 |

The non-Markov winners scored 200–277 on the generalization test, with a mean of 240 out of 625. Evaluations
are counted as population size × generation plus the winner's index, as in goNEAT. With a population of 1,000,
the Markov count is dominated by population size, which is why it sits far above the paper's figure from a
population of 150.

## Sources

Gomez, Faustino J., and Risto Miikkulainen. "Solving Non-Markovian Control Tasks with Neuroevolution." In
*Proceedings of the 16th International Joint Conference on Artificial Intelligence (IJCAI-99)*, 1356–61. San
Francisco: Morgan Kaufmann, 1999. https://www.ijcai.org/Proceedings/99-2/Papers/097.pdf.

Gruau, Frédéric, Darrell Whitley, and Larry Pyeatt. "A Comparison between Cellular Encoding and Direct Encoding for
Genetic Neural Networks." In *Genetic Programming 1996: Proceedings of the First Annual Conference*, 81–89.
Cambridge, MA: MIT Press, 1996.

Omelianenko, Iaroslav. "goNEAT: The GoLang Implementation of NeuroEvolution of Augmented Topologies (NEAT)."
GitHub. Accessed December 17, 2026. https://github.com/yaricom/goNEAT.

Stanley, Kenneth O. "Efficient Evolution of Neural Networks through Complexification." PhD diss., University of
Texas at Austin, 2004. https://nn.cs.utexas.edu/downloads/papers/stanley.phd04.pdf.

Stanley, Kenneth O., and Risto Miikkulainen. "Evolving Neural Networks through Augmenting Topologies."
*Evolutionary Computation* 10, no. 2 (2002): 99–127. https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf.

Wieland, Alexis P. "Evolving Neural Network Controllers for Unstable Systems." In *IJCNN-91-Seattle International
Joint Conference on Neural Networks*, vol. 2, 667–73. Piscataway, NJ: IEEE, 1991.
