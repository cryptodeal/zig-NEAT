# zig-NEAT

[![CI](https://github.com/cryptodeal/zig-NEAT/actions/workflows/fmt_test.yml/badge.svg)](https://github.com/cryptodeal/zig-NEAT/actions/workflows/fmt_test.yml)
[![Zig](https://img.shields.io/badge/zig-0.17.1-f7a41d?logo=zig&logoColor=white)](https://ziglang.org/download/)

zig-NEAT is a neuroevolution library for Zig. It evolves artificial neural networks with genetic algorithms, searching
for both the connection weights and the network's structure: how many neurons it has and how they are connected. It
implements NEAT, novelty search, HyperNEAT and ES-HyperNEAT, along with the network, graph and file format code they
need.

**[API documentation](https://cryptodeal.github.io/#zigNEAT)**

> **Work in progress:** the API may still change. For bugs and feature requests, please
> [file an issue](https://github.com/cryptodeal/zig-NEAT/issues).

- [What it implements](#what-it-implements)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Examples](#examples)
- [Status and roadmap](#status-and-roadmap)
- [Development](#development)
- [Origins and differences from the Go libraries](#origins-and-differences-from-the-go-libraries)
- [Citing zig-NEAT](#citing-zig-neat)
- [License](#license)
- [References](#references)

## What it implements

### NEAT

NeuroEvolution of Augmenting Topologies (NEAT) evolves networks from a minimal starting structure, growing it only
when growth pays off (Stanley and Miikkulainen 2002; Stanley 2004). Three ideas make that work:

- **Historical markings.** Every new link or neuron gets an innovation number, so the genes of two different
  networks can be lined up for crossover without analyzing their topology.
- **Speciation.** Genomes are grouped into species by a compatibility distance, and they share fitness within their
  species. A new structure, which is usually worse at first, gets time to improve before it has to compete with the
  whole population.
- **Complexification.** Every population starts with no hidden neurons, and mutations add neurons and links one at a
  time, so the search stays in the smallest space that can solve the task.

zig-NEAT includes:

- Genomes with traits, crossover (multipoint, multipoint averaging and single point), and weight, link, neuron and
  trait mutations.
- Two ways to compute the compatibility distance, both giving the same result.
- Sequential and parallel population epochs. The parallel one reproduces the species concurrently.
- Modular genomes, whose control genes add multiple-input, multiple-output modules that compute a product, maximum
  or minimum.
- 20 neuron activation functions: sigmoid variants, tanh, Gaussian, linear, sine, step and others. New neurons draw
  their function from a weighted list in the options.
- Two network solvers: the `Network` that is built from a genome, and a flat `FastModularNetworkSolver` for running
  evolved networks quickly.

### Novelty search

Novelty search drops the objective and rewards behavior that differs from what has been seen before (Lehman and
Stanley 2008; Lehman and Stanley 2011). On deceptive problems, where getting closer to the goal can lead into a dead
end, it can find solutions that objective search misses.

The `ns` namespace provides a novelty archive. It scores an organism's behavior by its average distance to its
k nearest neighbors in the archive and the current population, and it adjusts its novelty threshold to the rate at
which new items are added. You supply the behavior description and the distance metric.

### CPPNs and HyperNEAT

A compositional pattern producing network (CPPN) maps coordinates to values (Stanley 2007). HyperNEAT evolves CPPNs
and queries them for the weight of every possible link between neurons placed at coordinates on a substrate
(Stanley, D'Ambrosio, and Gauci 2009). Because the weights come from a function of geometry, the resulting networks
can be large and still have regular, symmetric structure.

Links are expressed either above a weight threshold or by a separate CPPN output, the Link Expression Output (LEO).
LEO lets the CPPN learn where to put links separately from what their weights should be (Verbancsics and Stanley
2011).

### ES-HyperNEAT

In HyperNEAT, the user decides where the hidden neurons go. Evolvable-substrate HyperNEAT (ES-HyperNEAT) lets the
CPPN decide instead: it searches the CPPN's output with a quadtree, and places hidden neurons where the pattern holds
the most information (Risi and Stanley 2012; Risi and Stanley 2011).

### Supporting code

- **Graphs:** a generic directed, weighted graph with breadth-first and depth-first search, topological sort,
  Tarjan's strongly connected components, and Dijkstra, Bellman-Ford, Moore-Bellman-Ford, Floyd-Warshall and Johnson
  shortest paths. The library uses it to find a network's activation depth, the number of steps a signal needs to go
  from the inputs to the outputs.
- **Reading options and genomes:** NEAT options and genomes are read from JSON or from a plain text format.
- **Saving experiment results:** a binary data file of every trial and generation, NumPy `.npz` archives, and
  population dumps.
- **Exporting networks:** Graphviz DOT and Cytoscape JSON for networks, and GraphML for HyperNEAT substrates.

## Requirements

Zig 0.17.1 or later.

## Installation

Add zig-NEAT to your project's `build.zig.zon`:

```bash
zig fetch --save git+https://github.com/cryptodeal/zig-NEAT
```

That pins the latest commit of the default branch. Append `#<commit>` or `#<tag>` to the URL to pin another version.

Then import the `zigNEAT` module in your `build.zig`:

```zig
const zig_neat = b.dependency("zigNEAT", .{
    .target = target,
    .optimize = optimize,
});

const exe = b.addExecutable(.{
    .name = "my_experiment",
    .root_module = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "zigNEAT", .module = zig_neat.module("zigNEAT") },
        },
    }),
});
```

## Usage

These snippets are condensed from [`examples/xor`](examples/xor) and the library's tests. Each one builds against the
current API. The [API documentation](https://cryptodeal.github.io/#zigNEAT) covers every type and function.

### Evolving a network

An experiment runs a number of trials. Each trial spawns a population from a start genome and evolves it until an
organism solves the task or the generation limit is reached. You provide a `GenerationEvaluator`: a struct with a
`generationEvaluate` method that sets every organism's fitness, and marks the generation solved when one of them
wins.

This evolves a network that computes XOR:

```zig
const std = @import("std");
const neat = @import("zigNEAT");

const Options = neat.Options;
const Genome = neat.genetics.Genome;
const Organism = neat.genetics.Organism;
const Population = neat.genetics.Population;
const Experiment = neat.experiment.Experiment;
const Generation = neat.experiment.Generation;

/// Scores every organism of a generation on XOR, and records the fittest winner.
const XorEvaluator = struct {
    pub fn generationEvaluate(_: *XorEvaluator, allocator: std.mem.Allocator, _: std.Io, _: std.Random, _: *Options, pop: *Population, epoch: *Generation) !void {
        for (pop.organisms.items) |org| {
            const solved = try evaluate(allocator, org);
            if (solved and (epoch.champion == null or org.fitness > epoch.champion.?.fitness)) {
                epoch.solved = true;
                epoch.champion = org;
                epoch.winner_nodes = org.genotype.nodes.len;
                epoch.winner_genes = @intCast(org.genotype.extrons());
            }
        }
        try epoch.fillPopulationStatistics(allocator, pop);
    }
};

/// Runs the organism's network on the four XOR cases and sets its fitness. Returns whether it solves XOR.
fn evaluate(allocator: std.mem.Allocator, org: *Organism) !bool {
    const net = try org.getPhenotype(allocator);
    const depth = try net.maxActivationDepthCapped(0);
    if (depth == 0) return false;

    // the first input is the bias
    const inputs = [4][3]f64{ .{ 1, 0, 0 }, .{ 1, 0, 1 }, .{ 1, 1, 0 }, .{ 1, 1, 1 } };
    const targets = [4]f64{ 0, 1, 1, 0 };
    var error_sum: f64 = 0;
    for (inputs, targets) |input, target| {
        net.loadSensors(&input);
        _ = try net.forwardSteps(allocator, depth);
        error_sum += @abs(target - net.outputs[0].activation);
        _ = try net.flush();
    }
    org.fitness = std.math.pow(f64, 4 - error_sum, 2);
    org.error_value = error_sum;
    org.is_winner = org.fitness > 15.5;
    return org.is_winner;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    const opts = try Options.neat.readFile(allocator, io, "data/basic_xor.neat");
    defer opts.deinit(allocator);
    const start_genome = try Genome.neat.readFile(allocator, io, "data/xorstartgenes");
    defer start_genome.deinit(allocator);

    var experiment = try Experiment.init(allocator, 0);
    defer experiment.deinit(allocator);

    var xor: XorEvaluator = .{};
    var prng = std.Random.DefaultPrng.init(42);
    try experiment.execute(allocator, io, prng.random(), opts, start_genome, .init(&xor), null);

    var buf: [1024]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &buf);
    try experiment.printStatistics(allocator, &stdout.interface);
    try stdout.interface.flush();
}
```

The options and start genome are in [`examples/xor/data`](examples/xor/data). `printStatistics` reports how many
trials were solved, and how large, old and fit the winners were. To follow each generation as it is evaluated, pass
a `TrialRunObserver` as the last argument of `execute`.

### Running an evolved network

A genome saved with `experiment.writeGenomePlain` (named after the network's node and link counts) or with
`Genome.neat.write` can be read back and run on its own:

```zig
const genome = try Genome.neat.readFile(allocator, io, "out/0/xor_winner_genome_6-10");
defer genome.deinit(allocator);

// the network is owned by the genome
const net = try genome.genesis(allocator, genome.id);
const depth = try net.maxActivationDepthCapped(0);

net.loadSensors(&.{ 1, 0, 1 }); // bias, x, y
_ = try net.forwardSteps(allocator, depth);
const outputs = try net.readOutputs(allocator);
defer allocator.free(outputs);
```

`Genome.json` reads and writes the same genomes as JSON.

### Building a HyperNEAT substrate

A substrate lays neurons out on a grid and asks a CPPN for the links between them. Here the CPPN comes from a genome
file. In an experiment, it would be the phenotype of the organism being evaluated:

```zig
const cppn = neat.cppn;

const opts = try Options.json.readFile(allocator, io, "data/test_hyperneat.json");
defer opts.deinit(allocator);

var cppn_solver = try cppn.solverGenomeFromFile(allocator, io, "data/test_cppn_hyperneat_genome.json");
defer cppn_solver.deinit(allocator);

// 1 bias, 4 input, 2 hidden and 2 output neurons
const layout: cppn.SubstrateLayout = .init(try cppn.GridSubstrateLayout.init(allocator, 1, 4, 2, 2));
const substrate = try cppn.Substrate.init(allocator, layout, .sigmoid_steepened, .linear);
defer substrate.deinit(allocator);

// query the CPPN for the links and weights (`true` would use LEO instead of the weight threshold)
var solver = try substrate.createNetworkSolver(allocator, cppn_solver, false, null, opts);
defer solver.deinit(allocator);

var inputs = [_]f64{ 0.5, 0.5, 0.5, 0.5 };
try solver.loadSensors(&inputs);
_ = try solver.recursiveSteps(allocator);
const outputs = try solver.readOutputs(allocator);
defer allocator.free(outputs);
```

`cppn.EvolvableSubstrate` builds an ES-HyperNEAT solver the same way, placing the hidden neurons itself.
[`examples/retina`](examples/retina) shows a complete ES-HyperNEAT experiment.

### Options

`Options` holds every NEAT parameter: population size, mutation and mating probabilities, speciation coefficients,
the activation functions to choose from, the epoch executor, and the HyperNEAT and ES-HyperNEAT settings. Read them
with `Options.json.readFile` or `Options.neat.readFile`. The JSON form is the only one that holds the HyperNEAT and
ES-HyperNEAT settings. [`data/basic_opts.json`](data/basic_opts.json) and the files in each example's `data`
directory are starting points.

## Examples

Each example is its own Zig project that depends on the library, with a README that explains the task, how it maps
onto the published experiment, where it departs from it, and the results of a run. Run any of them from its
directory:

```bash
cd examples/xor
zig build run -Doptimize=ReleaseFast
```

| Example | Method | What it does |
| --- | --- | --- |
| [XOR](examples/xor/README.md) | NEAT | Evolves a network that computes exclusive or. It is the standard first test of NEAT: XOR can't be computed without a hidden neuron, so NEAT has to grow structure. |
| [Single pole balancing](examples/cartpole/README.md) | NEAT | Evolves a controller that pushes a cart left or right to keep a hinged pole upright, the classic cart-pole benchmark. |
| [Double pole balancing](examples/cart2pole/README.md) | NEAT | Balances two poles of different lengths on one cart. The non-Markov variant hides the velocities, so the network must evolve recurrent links to infer them. |
| [Maze navigation](examples/maze/README.md) | Novelty search, objective search, SAFE | Steers a simulated robot through a deceptive maze, comparing novelty search with objective search and with SAFE, which coevolves the solutions and their objective functions. |
| [Modular retina](examples/retina/README.md) | ES-HyperNEAT | Evolves a network that tells whether the patterns on the left and right halves of an artificial retina are valid, a problem that rewards modular structure. |
| [Network activation depth](examples/performance/README.md) | Test fixture | Not an experiment: regression tests for finding the activation depth of large evolved networks. |

## Status and roadmap

Implemented so far:

- [x] Graph data structure and algorithms
- [x] NEAT, with sequential and parallel population epochs
- [x] Modular genomes (multiple-input, multiple-output control genes)
- [x] Novelty search
- [x] HyperNEAT, with LEO
- [x] ES-HyperNEAT
- [x] Examples: XOR, single pole balancing, double pole balancing (Markov and non-Markov), maze navigation (novelty
  search, objective search and SAFE), and the modular retina

The next stage of work focuses on:

- [ ] **Performance.** Profiling and optimizing the library's hot paths: network activation, speciation and
  reproduction.
- [ ] **Generic core types.** Reworking many of the core structures as generic types, so that, for example, the
  float type used for weights and biases can be chosen.
- [ ] **SIMD.** Using Zig's `@Vector` type where it helps, so that operations over many values run in parallel.
- [ ] **More algorithms.** Adding further implementations from the neuroevolution literature.
- [ ] **More examples.** Adding further experiments that show the library on new tasks.

Expect breaking API changes while this work is underway.

## Development

```bash
# run the library's tests
zig build test

# run the graph and network benchmarks (always built with ReleaseFast)
zig build bench

# generate the API documentation in zig-out/web/docs
zig build docs

# check formatting
zig fmt --check src examples
```

Each example has its own tests. Run them from the example's directory:

```bash
cd examples/maze
zig build test -Doptimize=ReleaseSafe
```

[CI](.github/workflows/fmt_test.yml) runs the library's tests and every example's tests on Linux and macOS, checks
formatting, and publishes the API documentation to GitHub Pages from the default branch.

## Origins and differences from the Go libraries

zig-NEAT began as a port of Iaroslav Omelianenko's Go libraries: [goNEAT](https://github.com/yaricom/goNEAT) for NEAT,
[goNEAT_NS](https://github.com/yaricom/goNEAT_NS) for novelty search, and
[goESHyperNEAT](https://github.com/yaricom/goESHyperNEAT) for HyperNEAT and ES-HyperNEAT. Its examples started as
ports of theirs, and their tests were the first check that it worked.

**zig-NEAT is no longer meant to be a faithful port.** Its goal is a fast, idiomatic Zig implementation of these
algorithms, based on the research literature. Where the Go libraries and the papers disagree, zig-NEAT follows the
papers, and where it can be made faster or clearer, it doesn't keep Go's design for compatibility's sake. Expect the
gap to grow as the [roadmap](#status-and-roadmap) work lands.

The main differences today:

- **File formats.** Experiment, trial and generation data are saved in zig-NEAT's own binary `.dat` format instead of
  Go's gob encoding, so neither library reads the other's files. NumPy `.npz` archives are stored uncompressed (NumPy
  reads both). Options are read from JSON or from the plain text `.neat` format, where the Go libraries read YAML or
  `.neat`. Activation functions are named the same way in every format zig-NEAT writes: DOT, Cytoscape JSON, GraphML and
  fast-network JSON.
- **Randomness and reproducibility.** Every experiment takes an explicit `std.Random`, and the examples print their
  seed so a run can be repeated. Parallel evaluators give each worker its own random number generator, where the Go
  libraries share Go's global one, and read the results in population order rather than in the order the workers
  finish.
- **Errors instead of panics.** Problems such as a negative edge weight in Dijkstra's algorithm, or a saved organism
  whose genome id doesn't match, are returned as errors.
- **Memory.** Allocation is explicit: functions take an allocator, and the docs say who owns what they return.
- **Graphs.** zig-NEAT has its own graph implementation, in place of the gonum library the Go code uses.
- **Fixes.** A few upstream bugs are fixed rather than reproduced:
  - HyperNEAT substrates now pass the target neuron's coordinates to the CPPN in the right inputs.
  - Substrate graphs can be built without a bias neuron.
  - The maze robot's radar no longer overwrites its last range finder.
  - Experiment statistics no longer carry the winners' averages into the averages of all organisms.
- **Experiment settings.** The retina example uses the configuration of the published experiments rather than
  goESHyperNEAT's defaults.

Each [example's README](#examples) lists, under *Deviations and choices*, how its setup compares with the paper and
with the Go version, and the code comments mark the other places where zig-NEAT departs from the Go libraries.

## Citing zig-NEAT

If you use zig-NEAT in research, please cite the papers for the algorithms you use (see [References](#references)),
and the library itself:

Deal, James. "zig-NEAT: Neuroevolution of Augmenting Topologies in Zig." GitHub, 2023.
https://github.com/cryptodeal/zig-NEAT.

```bibtex
@software{deal_zig_neat,
  author = {Deal, James},
  title = {zig-NEAT: Neuroevolution of Augmenting Topologies in Zig},
  year = {2023},
  url = {https://github.com/cryptodeal/zig-NEAT},
}
```

## License

zig-NEAT is released under the [MIT License](LICENSE).

## References

Lehman, Joel, and Kenneth O. Stanley. "Abandoning Objectives: Evolution through the Search for Novelty Alone."
*Evolutionary Computation* 19, no. 2 (2011): 189–223. https://doi.org/10.1162/EVCO_a_00025.

Lehman, Joel, and Kenneth O. Stanley. "Exploiting Open-Endedness to Solve Problems through the Search for
Novelty." In *Artificial Life XI: Proceedings of the Eleventh International Conference on the Simulation and
Synthesis of Living Systems*, 329–36. Cambridge, MA: MIT Press, 2008.

Omelianenko, Iaroslav. "goESHyperNEAT." GitHub. Accessed December 18, 2026.
https://github.com/yaricom/goESHyperNEAT.

Omelianenko, Iaroslav. "goNEAT: The GoLang Implementation of NeuroEvolution of Augmented Topologies (NEAT)."
GitHub. Accessed December 18, 2026. https://github.com/yaricom/goNEAT.

Omelianenko, Iaroslav. "goNEAT_NS: The GoLang Implementation of NeuroEvolution of Augmented Topologies (NEAT) with
Novelty Search Optimization." GitHub. Accessed December 18, 2026. https://github.com/yaricom/goNEAT_NS.

Risi, Sebastian, and Kenneth O. Stanley. "An Enhanced Hypercube-Based Encoding for Evolving the Placement, Density,
and Connectivity of Neurons." *Artificial Life* 18, no. 4 (2012): 331–63. https://doi.org/10.1162/ARTL_a_00071.

Risi, Sebastian, and Kenneth O. Stanley. "Enhancing ES-HyperNEAT to Evolve More Complex Regular Neural Networks."
In *Proceedings of the 13th Annual Conference on Genetic and Evolutionary Computation (GECCO '11)*, 1539–46. New
York: ACM, 2011. https://groups.csail.mit.edu/EVO-DesignOpt/gecco2011Proceedings/proceedings/p1539.pdf.

Stanley, Kenneth O. "Compositional Pattern Producing Networks: A Novel Abstraction of Development." *Genetic
Programming and Evolvable Machines* 8, no. 2 (2007): 131–62. https://doi.org/10.1007/s10710-007-9028-8.

Stanley, Kenneth O. "Efficient Evolution of Neural Networks through Complexification." PhD diss., University of
Texas at Austin, 2004. https://nn.cs.utexas.edu/downloads/papers/stanley.phd04.pdf.

Stanley, Kenneth O., David B. D'Ambrosio, and Jason Gauci. "A Hypercube-Based Encoding for Evolving Large-Scale
Neural Networks." *Artificial Life* 15, no. 2 (2009): 185–212. https://doi.org/10.1162/artl.2009.15.2.15202.

Stanley, Kenneth O., and Risto Miikkulainen. "Evolving Neural Networks through Augmenting Topologies."
*Evolutionary Computation* 10, no. 2 (2002): 99–127. https://doi.org/10.1162/106365602320169811.

Verbancsics, Phillip, and Kenneth O. Stanley. "Constraining Connectivity to Encourage Modularity in HyperNEAT." In
*Proceedings of the 13th Annual Conference on Genetic and Evolutionary Computation (GECCO '11)*, 1483–90. New
York: ACM, 2011. https://groups.csail.mit.edu/EVO-DesignOpt/gecco2011Proceedings/proceedings/p1483.pdf.
