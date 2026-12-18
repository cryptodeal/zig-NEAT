# Single Pole Balancing (NEAT)

This example evolves a controller for the classic **cart-pole** task with NEAT. A cart on a 4.8 m track carries one
hinged pole. The network pushes the cart left or right, with a fixed force, to keep the pole within 12° of vertical
and the cart on the track.

It is a port of the `pole` experiment in [goNEAT](https://github.com/yaricom/goNEAT). The physics comes from
Sutton and Anderson's simulator for Barto, Sutton and Anderson's 1983 cart-pole study. NEAT itself is from
Stanley and Miikkulainen. [Deviations and choices](#deviations-and-choices) lists where the example departs from
those sources.

## Running the demo

The example needs Zig 0.17.1 or later. Run it from this directory, because it reads `data/` relative to the
working directory:

```bash
cd examples/cartpole
zig build run -Doptimize=ReleaseFast
```

Options go after `--`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--experiment <cart_pole\|cart_pole_parallel>` | `cart_pole` | Evaluate organisms sequentially, or with a worker pool |
| `--max_workers <n>` | `50` | Number of workers for `cart_pole_parallel` |
| `--seed <n>` | `-1` | Random seed; `-1` uses the current time. The seed used is printed at the end |
| `--out <dir>` | `out` | Output directory; a previous one is moved aside first |
| `--log_level <debug\|info\|warn\|error>` | from the options file | Overrides `log_level` in `data/pole1_1000.neat` |

For example, to evaluate in parallel with a fixed seed:

```bash
zig build run -Doptimize=ReleaseFast -- --experiment cart_pole_parallel --max_workers 8 --seed 1
```

Run the unit tests with `zig build test`.

The example runs `num_runs` independent trials, set to 100, each with up to `num_generations` (100) generations.
At the end it prints per-trial statistics and the seed. The output directory holds:

- `<experiment>.dat` and `<experiment>.npz`: per-generation statistics, readable with NumPy
- for each trial, population dumps every `print_every` generations
- the winner's genome (`pole1_winner_genome`) and a Cytoscape JSON graph of its network
- `pole1_optimal`, when a winner has the minimal 7 nodes (5 inputs and 2 outputs, no hidden nodes)

### Configuration files

| File | Contents |
| --- | --- |
| `data/pole1_1000.neat` | NEAT parameters |
| `data/pole1startgenes` | Seed genome: a bias and 4 state inputs, each wired straight to both outputs with weight 0 |

Both match goNEAT's files value for value; only the parameter names differ.

## How it works

### The system

The state is the cart position x, its velocity ẋ, the pole angle θ and its angular velocity θ̇.

| Parameter | Value |
| --- | --- |
| Cart mass | 1.0 kg |
| Pole mass | 0.5 kg |
| Pole half-length | 0.5 m |
| Gravity | 9.8 m/s² |
| Force | ±10 N, one direction per step |
| Time step | 0.02 s, Euler integration |
| Failure | \|θ\| > 12° or \|x\| > 2.4 m |

The equations of motion are those of Sutton and Anderson's frictionless simulator.

Each evaluation starts from a random state: x in [−2.4, 2.4] m, ẋ in [−1, 1] m/s, θ in [−0.2, 0.2] rad (about
±11.5°), and θ̇ in [−1.5, 1.5] rad/s.

### The network

- **Inputs.** A bias of 1.0, then x, ẋ, θ and θ̇ shifted and scaled to roughly [0, 1]: (x + 2.4) / 4.8,
  (ẋ + 0.75) / 1.5, (θ + 12°) / 0.41 and (θ̇ + 1) / 2.
- **Outputs.** Two outputs with the steepened sigmoid 1 / (1 + e^(−4.92x)). The cart is pushed left when the first
  output is larger, and right otherwise.
- **Starting genome.** The seed has no hidden nodes, and NEAT adds structure only if it helps. The task can be solved
  with no hidden nodes, so most winners have exactly 7 nodes.

### Fitness and solving

- **Fitness.** The fitness is the number of steps balanced, t, on a log scale: 1 − (ln T − ln t) / ln T, where T is
  the winning step count. The log scale spreads out early failures, which mostly happen within about 100 steps.
- **Solved when.** An organism balances for T = 1,500,000 steps, about 8.3 hours of simulated time. The unit test
  uses T = 500,000.

## Deviations and choices

| Setting | This example | Source | Reason |
| --- | --- | --- | --- |
| Pole mass | 0.5 kg | 0.1 kg (Anderson's simulator code) | Kept from goNEAT. A heavier pole changes the dynamics but not the method |
| Starting state | Random in each evaluation | Barto et al. reset to the centre after each failure. NEAT's paper did not run single-pole balancing | Kept from goNEAT. A random start means a winner must recover from many states, not just one |
| Steps to win | 1,500,000 | 100,000 steps is the common benchmark (Gomez & Miikkulainen; NEAT's double-pole tasks) | goNEAT's executor uses 1,500,000 and its test 500,000. The longer run is a stricter test |
| Fitness | Steps balanced, on a log scale | Steps balanced | The log scale gives more resolution among the short runs that dominate early generations |
| Inputs | Bias plus 4 state variables scaled to about [0, 1] | Barto et al. used a discretized "boxes" state; Anderson's network version used continuous inputs | Continuous inputs as in goNEAT. The velocity ranges are assumed, not clipped |
| Action | Two outputs; the larger chooses ±10 N | One output thresholded to ±10 N in Barto et al. | Kept from goNEAT; the seed genome has two outputs |
| Population | 1,000 | 150 for most NEAT experiments | Kept from goNEAT (`pole1_1000.neat`). goNEAT's `pole1_150.neat` is not shipped here |
| Compatibility | c₁ = c₂ = 1.0, c₃ = 3.0, δt = 4.0 | NEAT's DPNV settings for a population of 1,000 | As published for that population size |
| Add node / add link probability | 0.01 / 0.3 | 0.03 / 0.3 for a population of 1,000 | Kept from goNEAT |
| Stagnation, interspecies mating | 15 generations; 0.001 | 15; 0.001 | As published |
| Disconnected or looping networks | Fitness of 1 step | Not stated | Keeps such organisms in the gene pool instead of giving them zero |

## Results

One run with `--seed 1`, built with ReleaseFast on an 8-core Mac. The run took 15 s and solved 100 of 100 trials.
Winners averaged 7.0 nodes and 10.4 genes, so they had no hidden nodes, and needed 1,999 evaluations on
average. Evaluations are counted as population size × generation plus the winner's index, as in goNEAT. With a
population of 1,000, that means most trials were solved by generation 1. The task is easy for NEAT, which is
why Stanley and Miikkulainen used double pole balancing as their benchmark; see the `cart2pole` example.

## Sources

Anderson, Charles W. "multilayer-pole.c." Pole-balancing simulator source code. Colorado State University.
Accessed December 17, 2026. https://www.cs.colostate.edu/~anderson/code/multilayer-pole.c.

Barto, Andrew G., Richard S. Sutton, and Charles W. Anderson. "Neuronlike Adaptive Elements That Can Solve
Difficult Learning Control Problems." *IEEE Transactions on Systems, Man, and Cybernetics* SMC-13, no. 5 (1983):
834–46.

Gomez, Faustino J., and Risto Miikkulainen. "Solving Non-Markovian Control Tasks with Neuroevolution." In
*Proceedings of the 16th International Joint Conference on Artificial Intelligence (IJCAI-99)*, 1356–61. San
Francisco: Morgan Kaufmann, 1999. https://www.ijcai.org/Proceedings/99-2/Papers/097.pdf.

Omelianenko, Iaroslav. "goNEAT: The GoLang Implementation of NeuroEvolution of Augmented Topologies (NEAT)."
GitHub. Accessed December 17, 2026. https://github.com/yaricom/goNEAT.

Stanley, Kenneth O., and Risto Miikkulainen. "Evolving Neural Networks through Augmenting Topologies."
*Evolutionary Computation* 10, no. 2 (2002): 99–127. https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf.
