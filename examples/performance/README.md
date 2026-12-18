# Network Activation Depth (test fixture)

> **This is not a NEAT experiment.** Nothing is evolved here. The example exists mainly to hold regression tests
> for network activation depth, and running it only prints what those tests check.

## Why it exists

Before a network can be run, zig-NEAT has to know how many activation steps a signal needs to pass from the inputs
to the outputs. That number is the network's **maximum activation depth**, the length of the longest path from an
input to an output. Every experiment uses it. If it is too small, the outputs are read before the signal arrives;
if it is too large, each step costs more.

Evolved networks get large and tangled: the number of paths through them grows quickly, and recurrent links
create loops the search must not follow forever. Getting the depth right and fast on such networks is the point
of this example's name. goNEAT added it, as `examples/performance`, in July 2022 (commit `cea8341`), in the same
change that rewrote its depth estimator for plain and modular networks, to test that estimator on a real evolved
genome. zig-NEAT ports that example so its own estimator is checked against the same genomes and the same expected
answers.

## What it tests

| Test | Genome | Checks |
| --- | --- | --- |
| `Network maxActivationDepth from genome` | `data/genome_complex` | The depth is 9 |
| `Network maxActivationDepthCapped from genome` | `data/genome_complex` | With a cap of 5, the depth search stops at 5 |
| `printAllActivationDepthPaths simple genome` | `data/genome_simple` | Every input-to-output path is listed, in a fixed order |

The genomes are copied from goNEAT's test:

- **`data/genome_complex`**: 17 nodes (7 inputs, 1 output, 9 hidden) and 44 links, evolved by NEAT. It has many
  overlapping paths and one recurrent link.
- **`data/genome_simple`**: 8 nodes (5 inputs, 2 outputs, 1 hidden) and 12 links. It is small enough to check its
  path listing by hand.

## Running it

The example needs Zig 0.17.1 or later. Run it from this directory, because it reads `data/` relative to the
working directory.

To run the tests, which is the main use:

```bash
cd examples/performance
zig build test
```

To print each genome's depth and every activation path:

```bash
zig build run
```

The output begins:

```
info(neat): data/genome_simple: max activation depth 2, activation paths:
1 -> 6
2 -> 6
3 -> 6
4 -> 6
5 -> 6
3 -> 9 -> 6
...
info(neat): data/genome_complex: max activation depth 9, activation paths:
...
```

The complex genome prints about 200 paths. The example takes no command-line options.

## Differences from goNEAT

| Point | zig-NEAT | goNEAT | Reason |
| --- | --- | --- | --- |
| Where the genomes live | Files in `data/` | Strings inside the Go test file | Lets `zig build run` and the tests read the same files. The contents match goNEAT's, apart from activation names (`sigmoid_steepened` instead of `SigmoidSteepenedActivation`) |
| Capped depth | `maxActivationDepthCapped(5)` returns 5 | `MaxActivationDepthWithCap(5)` returns 5 together with `ErrMaximalNetDepthExceeded` | zig-NEAT returns the cap as the value instead of an error, so callers can use the capped depth directly. The test checks the value only |
| Runnable program | `zig build run` prints depths and paths | Tests only | Makes the result easy to inspect without reading test logs |
| Random source | Depth functions take a `std.Random` (seeded with 0 when run, with the test seed in tests) | Global random source | zig-NEAT passes random sources explicitly. The plain networks here do not use it; only modular networks do |

## Sources

Omelianenko, Iaroslav. "goNEAT: The GoLang Implementation of NeuroEvolution of Augmented Topologies (NEAT)."
GitHub. Accessed December 17, 2026. https://github.com/yaricom/goNEAT.
