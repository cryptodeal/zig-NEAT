# Maze Navigation (Novelty Search, Objective Search and SAFE)

This example evolves neural network controllers that steer a simulated robot through a deceptive maze to its exit.
It compares three ways of scoring the robots:

- **Novelty search (`maze_ns`):** robots are rewarded for ending somewhere new, with no reference to the exit.
- **Objective search (`maze_obj`):** robots are rewarded for ending close to the exit.
- **SAFE (`maze_safe`):** robots are scored by a population of candidate objective functions, each a weighted mix
  of closeness to the exit and novelty.

The maze is deceptive: dead ends lead close to the exit, so a robot that follows closeness to the exit gets stuck
there. Lehman and Stanley used this task to show that searching for novelty alone can beat searching for the
objective. The example is a port of [goNEAT_NS](https://github.com/yaricom/goNEAT_NS), which follows their paper
and Sipper, Moore and Urbanowicz's SAFE paper. [Deviations and choices](#deviations-and-choices) lists where it
departs from them.

## Running the demo

The example needs Zig 0.17.1 or later. Run it from this directory, because the default paths point into `data/`:

```bash
cd examples/maze
zig build run -Doptimize=ReleaseFast
```

That runs novelty search on the medium maze. Options go after `--`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--experiment <maze_ns\|maze_obj\|maze_safe>` | `maze_ns` | The scoring method |
| `--maze <file>` | `data/medium_maze.txt` | The maze; `data/hard_maze.txt` is the harder one |
| `--trials <n>` | `0` | Number of independent trials; `0` keeps `num_runs` from the options file (1) |
| `--timesteps <n>` | `400` | Simulation steps per robot |
| `--timesteps_sample <n>` | `1000` | Record the robot's position every n steps for the novelty metric. With the defaults no sample falls inside the run, so only the final position is used |
| `--exit_range <n>` | `5` | Distance from the exit that counts as reaching it |
| `--species_target <n>` | `20` | Number of species to aim for |
| `--species_adjust_freq <n>` | `10` | Generations between adjustments of the compatibility threshold |
| `--seed <n>` | `-1` | Random seed; `-1` uses the current time. The seed used is printed at the end |
| `--out <dir>` | `out` | Output directory; a previous one is moved aside first |
| `--context <file>` | `data/maze.neat` | NEAT options for the robot population |
| `--genome <file>` | `data/mazestartgenes` | Seed genome for the robots |
| `--safe_context <file>` | `data/safe.json` | NEAT options for SAFE's objective-function population |
| `--safe_genome <file>` | `data/safeobjfuncstartgenes` | Seed genome for SAFE's objective functions |
| `--log_level <debug\|info\|warn\|error>` | from the options file | Overrides `log_level` |

For example, to compare novelty and objective search on the hard maze over 5 trials:

```bash
zig build run -Doptimize=ReleaseFast -- --experiment maze_ns --maze data/hard_maze.txt --trials 5 --seed 1
zig build run -Doptimize=ReleaseFast -- --experiment maze_obj --maze data/hard_maze.txt --trials 5 --seed 1
```

Run the unit tests with `zig build test`.

Each trial runs up to 2,000 generations and stops when a robot reaches the exit. At the end the example prints
per-trial statistics and the seed. The output directory holds:

- `<experiment>.dat` and `<experiment>.npz`: per-generation statistics, readable with NumPy
- for each trial, a numbered directory with population dumps every `print_every` generations, the winner's genome
  and a Cytoscape JSON graph of its network
- `<trial>/record.dat`: every robot evaluated, with its end position, fitness and novelty, for plotting
- `<trial>/novelty_archive_points.json` and `<trial>/fittest_novelty_archive_points.json` (novelty search and
  SAFE), or `<trial>/fittest_archive_points.json` (objective search)

### Data files

| File | Contents |
| --- | --- |
| `data/medium_maze.txt` | The medium maze: a 290 × 130 area with 7 inner walls |
| `data/hard_maze.txt` | The hard maze: a 195 × 195 area whose exit sits behind a long detour |
| `data/maze.neat` | NEAT options for the robots |
| `data/mazestartgenes` | Robot seed genome: 11 inputs, 1 hidden node, 2 outputs |
| `data/safe.json` | NEAT options for SAFE's objective-function population |
| `data/safeobjfuncstartgenes` | Objective-function seed genome: a bias and 1 input, 1 hidden node, 2 outputs |

A maze file gives the number of walls, the robot's start position and heading, the exit position, and one line
`x1 y1 x2 y2` per wall.

## How it works

### The robot

The robot is a circle with a radius of 8 units. It has:

- **Six rangefinders**, at −90°, −45°, 0°, 45°, 90° and 180° from its heading. Each reports the distance to the
  nearest wall, up to 100 units, divided by 100.
- **Four pie-slice radars**, one per quadrant around its heading. A radar reads 1 when the exit lies in its slice,
  and 0 otherwise. The radars see through walls, so they act as a compass.
- **A bias** of 1.0.

The network has two outputs. Each step, the first output minus 0.5 is added to the angular velocity and the
second output minus 0.5 is added to the speed, and both are capped at ±3. The robot then moves, and stops at walls.

The seed genome connects all 11 inputs to one hidden node with the steepened sigmoid, which feeds both outputs.
All weights start at 0, and NEAT adds structure from there.

### Evaluating a robot

Each robot runs for 400 steps, or until it comes within 5 units of the exit. Its **behavior** is its final
position. Its **closeness to the exit** is (d₀ − d) / d₀, where d₀ is the start's distance to the exit and d is
the final distance, with a floor of 0.01.

### Novelty search

A robot's novelty is the average distance from its behavior to its 10 nearest neighbors. Neighbors come from the
current population and from an archive of past behaviors. A robot whose novelty exceeds the archive threshold is
added to the archive. The threshold starts at 6.0 and adjusts itself to keep the archive growing steadily:

- If no robot was added for 10 generations, it is lowered by 5%, to a floor of 0.25.
- If 4 or more were added in one generation, it is raised by 20%.

Novelty is the fitness NEAT selects on. Closeness to the exit is only recorded, for the statistics.

### Objective search

Closeness to the exit is the fitness. This is the control that the deceptive maze is designed to trap.

### SAFE

SAFE, Solution And Fitness Evolution, keeps a second population of candidate objective functions. Each candidate
is a small network whose two outputs give coefficients a and b. It scores a robot as
a × closeness + b × novelty, and each robot's fitness is the best score any candidate gives it. Candidates are
rated by their own novelty: how far their (a, b) pair is from those of other candidates and of an archive.

### Keeping the number of species steady

Every 10 generations, the compatibility threshold moves by 0.1 toward keeping 20 species, with a floor of 0.3.
Without this, novelty search tends to break the population into too many or too few species.

## Deviations and choices

### Novelty search and objective search

The paper column is Lehman and Stanley (2011).

| Setting | This example | Paper | Reason |
| --- | --- | --- | --- |
| Neighbors for novelty (k) | 10 | 15 | Kept from goNEAT_NS. Fewer neighbors make novelty more local |
| Novelty metric | Mean absolute difference of the end positions | Squared Euclidean distance | Kept from goNEAT_NS. Both rank distances the same way along one axis, but the scales differ, so the threshold of 6.0 means something different |
| Archive threshold adjustment | Down 5% after 10 generations with no additions; up 20% after 4 or more in a generation; floor 0.25 | Initial value 6.0; the adjustment rule is not given | Kept from goNEAT_NS. The paper's starting value of 6.0 is used |
| Evolution | Generational NEAT | Real-time NEAT (rtNEAT), which replaces one individual at a time | zig-NEAT implements generational NEAT, as goNEAT does |
| Population | 250 | 250 | As published. goNEAT_NS raised it to 300 in April 2024; this example keeps the paper's value |
| Add node probability | 0.03 | 0.005 | Kept from goNEAT_NS |
| Add link probability | 0.1 | 0.1 | As published |
| Compatibility coefficients | c₁ = c₂ = 1.0, c₃ = 3.0 | c₁ = c₂ = 1.0, c₃ = 3.0 | As published |
| Compatibility threshold | Starts at 6.0, adjusted toward 20 species | "Variable" | The paper adjusts it without stating a target; 20 comes from goNEAT_NS |
| Objective fitness | (d₀ − d) / d₀, at least 0.01 | b_f − d, with a constant b_f | Same ordering of robots, scaled to [0, 1] |
| Evaluation budget | Up to 2,000 generations (500,000 evaluations) | 250,000 evaluations | Kept from goNEAT_NS. A longer budget gives slow trials more chance to finish |
| Steps per robot | 400 | Not stated | Kept from goNEAT_NS |
| Success | Within 5 units of the exit | Within 5 units | As published |
| Archive size | Unbounded | Unbounded in the main runs; a 250-item queue in one follow-up test | As in the main runs |
| Disconnected robots | A robot whose outputs have no incoming links (mutation can disable them all) is scored as failed, and the run goes on | — | goNEAT_NS asks such a network to activate for 0 steps, and the resulting error aborts the whole experiment. This example treats it like a network that outputs NaN, which goNEAT_NS already scores as failed |
| Radar inputs | Each radar has its own input | — | goNEAT_NS writes the radars one slot early, overwriting the last rangefinder and leaving the last input at zero. This example fixes that bug, so its runs are not bit-for-bit comparable with goNEAT_NS |

### SAFE

The paper column is Sipper, Moore and Urbanowicz (2019). goNEAT_NS adapted SAFE to NEAT and to Lehman and
Stanley's maze, so this variant differs from the paper more than the other two do.

| Setting | This example | Paper | Reason |
| --- | --- | --- | --- |
| Robots and maze | NEAT networks in Lehman and Stanley's continuous maze | A 16-weight linear controller, evolved by a genetic algorithm, on a grid maze with 8 sensors | Kept from goNEAT_NS. It puts all three methods on the same task |
| Objective function | a × closeness + b × novelty | a × (1 / distance) + b × novelty | Kept from goNEAT_NS. Closeness in [0, 1] avoids dividing by zero at the exit |
| Candidate representation | A NEAT network whose two outputs are a and b, given an input of 0.5 | A pair (a, b) in [0, 1] | Kept from goNEAT_NS |
| Candidate evolution | The candidate population is created once per trial and **does not evolve**; only its novelty is rescored each generation | Evolved by a genetic algorithm with tournament selection, crossover and mutation, using genotypic novelty as fitness | Kept from goNEAT_NS, whose candidate population never runs an epoch. Each candidate's (a, b) stays fixed for the whole trial |
| Coefficient range | Whatever the candidate network outputs; its activation functions include bipolar sigmoid and sine, so a or b can be negative. A negative a rewards ending farther from the exit | a, b in [0, 1] | Kept from goNEAT_NS |
| Candidate population | 100 | 200 | Kept from goNEAT_NS (`safe.yml`, converted to `safe.json` because zig-NEAT's `.neat` format cannot hold the list of node activators) |
| Novelty neighbors (k) | 10 | 15 | Kept from goNEAT_NS |

## Results

Five trials of each method on each maze with `--seed 1`, built with ReleaseFast on an 8-core Mac. Each trial ran
for up to 2,000 generations of 250 robots. Evaluations are counted as population size × generation plus the
winner's index, as in goNEAT, and averaged over the solved trials only.

| Maze | Method | Solved | Mean evaluations to solve | Winner size, mean | Wall time | Lehman & Stanley (40 runs) |
| --- | --- | --- | --- | --- | --- | --- |
| Medium | Novelty search | 5 of 5 | 5,695 | 15.2 nodes, 17.4 genes | 9 s | 40 of 40, 18,274 evaluations |
| Medium | Objective search | 5 of 5 | 15,139 | 16.2 nodes, 21.4 genes | 23 s | 40 of 40, 56,334 evaluations |
| Medium | SAFE | 4 of 5 | 59,287 | 21.8 nodes, 44.3 genes | 5 min | — |
| Hard | Novelty search | 5 of 5 | 31,430 | 20.2 nodes, 36.0 genes | 46 s | 39 of 40, 35,109 evaluations |
| Hard | Objective search | 0 of 5 | — | — | 20 min | 3 of 40 |
| Hard | SAFE | 3 of 5 | 218,370 | 54.7 nodes, 162.7 genes | 14 min | — |

The results reproduce the paper's main finding. Novelty search solved every trial on both mazes, and on the hard
maze it took about as many evaluations as the paper reports. Objective search solved the medium maze but never
the hard one, where the dead ends trap it. On the medium maze both methods were faster than in the paper,
probably because of the higher add-node rate and generational NEAT.

SAFE solved fewer trials than novelty search and took far longer. Its objective functions never evolve here (see
[SAFE](#safe-1) deviations), so each trial depends on the random coefficients it starts with. In one medium-maze
trial the best candidate had a = −0.82, which rewards moving away from the exit. The SAFE paper's results come
from a different robot and maze, so they are not listed for comparison.

Before the disconnected-robot fix, the SAFE run on the medium maze stopped in its fourth trial at generation 14.
With the fix, that trial went on to solve the maze at generation 504.

## Sources

Lehman, Joel, and Kenneth O. Stanley. "Abandoning Objectives: Evolution through the Search for Novelty Alone."
*Evolutionary Computation* 19, no. 2 (2011): 189–223. https://doi.org/10.1162/EVCO_a_00025.

Lehman, Joel, and Kenneth O. Stanley. "Exploiting Open-Endedness to Solve Problems through the Search for
Novelty." In *Artificial Life XI: Proceedings of the Eleventh International Conference on the Simulation and
Synthesis of Living Systems*, 329–36. Cambridge, MA: MIT Press, 2008.

Omelianenko, Iaroslav. "goNEAT_NS: The GoLang Implementation of NeuroEvolution of Augmented Topologies (NEAT) with
Novelty Search Optimization." GitHub. Accessed December 17, 2026. https://github.com/yaricom/goNEAT_NS.

Sipper, Moshe, Jason H. Moore, and Ryan J. Urbanowicz. "Solution and Fitness Evolution (SAFE): Coevolving
Solutions and Their Objective Functions." In *Genetic Programming: 22nd European Conference, EuroGP 2019*, 146–61.
Lecture Notes in Computer Science 11451. Cham: Springer, 2019. https://doi.org/10.1007/978-3-030-16670-0_10.

Stanley, Kenneth O., and Risto Miikkulainen. "Evolving Neural Networks through Augmenting Topologies."
*Evolutionary Computation* 10, no. 2 (2002): 99–127. https://nn.cs.utexas.edu/downloads/papers/stanley.ec02.pdf.
