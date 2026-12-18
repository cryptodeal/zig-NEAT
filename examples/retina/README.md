# Modular Retina (ES-HyperNEAT)

This example evolves a neural network that solves the **Retina Left & Right** problem with
**ES-HyperNEAT**, the evolvable-substrate variant of HyperNEAT. It is a port of the retina experiment in
[goESHyperNEAT](https://github.com/yaricom/goESHyperNEAT). Its configuration follows the published
experiments rather than the upstream defaults; [Deviations and choices](#deviations-and-choices) explains each
difference.

## Running the demo

The example needs Zig 0.17.1 or later. Run it from this directory, because it reads `data/` relative to the
working directory:

```bash
cd examples/retina
zig build run -Doptimize=ReleaseFast
```

Options go after `--`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--experiment <retina\|retina-parallel>` | `retina` | Evaluate the population sequentially, or with a worker pool |
| `--max-workers <n>` | `1` | Number of workers for `retina-parallel` |
| `--seed <n>` | `-1` | Random seed; `-1` uses the current time. The seed used is printed at the end |
| `--out <dir>` | `out` | Output directory; a previous one is moved aside first |
| `--log-level <debug\|info\|warn\|error>` | from the options file | Overrides `log_level` in `data/es_hyperneat.json` |

For example, to repeat a run on 8 cores:

```bash
zig build run -Doptimize=ReleaseFast -- --experiment retina-parallel --max-workers 8 --seed 3
```

Run the unit tests with `zig build test`.

A run ends when an organism classifies all 256 retina inputs correctly, or after `num_generations` (1,500).
The output directory then holds:

- `retina.dat` and `retina.npz`: per-generation statistics, readable with NumPy
- the winning CPPN genome
- the winner's substrate network as GraphML

### Configuration files

- `data/es_hyperneat.json`: NEAT, HyperNEAT (`hyperneat_ctx`) and ES-HyperNEAT (`es_hyperneat_ctx`) parameters
- `data/cppn_genome.json`: the seed CPPN genome that every initial organism is mutated from

## How it works

### The task

The retina has 4 × 2 pixels: a 2 × 2 left half and a 2 × 2 right half. Each half shows one of 16 patterns.
Eight patterns count as valid "left objects", and a different eight as valid "right objects". The network has two
outputs. It must say whether the left half shows a valid left object, and separately whether the right half shows a
valid right object. All 16 × 16 = 256 combinations are tested.

Kashtan and Alon introduced the retina task to study how modularity evolves. Clune et al. created this Left & Right
variant, where the two halves are judged independently, and showed that standard HyperNEAT struggles with it. The
ideal network is modular, with separate left and right sub-networks. That makes the task a standard test of
whether an encoding can evolve modular structure.

### HyperNEAT, ES-HyperNEAT and LEO

- **NEAT** evolves the topology and weights of small networks.
- **HyperNEAT** uses NEAT to evolve a Compositional Pattern-Producing Network (CPPN) instead of the network
  itself. The CPPN takes the coordinates of two points (x1, y1, z1, x2, y2, z2) and returns the weight of the
  connection between them. The network that solves the task, the **substrate**, is built by querying it.
- **ES-HyperNEAT** also lets the CPPN decide where the hidden neurons go. A quadtree search places hidden nodes
  in regions where the CPPN's weight pattern varies most, and band pruning keeps only points inside "bands" of
  high variance. This example uses the iterated version, which searches outward from each input and inward to each
  output, then keeps only hidden nodes on an input-to-output path.
- **LEO** (Link Expression Output) adds a second CPPN output that decides whether a connection exists at all,
  separately from its weight. Seeding the LEO with a bias toward local connections lets modular networks
  emerge.

### This setup

- **Inputs.** The 8 pixels go in as −3 (off) or +3 (on), with a constant bias input of 1.0 between the left
  and right pixels.
- **Outputs.** There are two outputs with bipolar sigmoid activation. The targets are +1 for valid and −1 for
  invalid, and an output counts as "valid" when it is ≥ 0.
- **Fitness.** E is the summed absolute distance of both outputs from their targets over all 256 patterns.
  Fitness is 1000 / (1 + E²).
- **Seed CPPN.** It follows Risi's "ES-HyperNEAT-LEO with geometry seeding":
  - One Gaussian node G1 takes x1 − x2 and drives a step-function LEO with a bias of about −1. Only connections
    between nodes that line up along x are expressed at first, which is locality along the x-axis.
  - A second Gaussian node G2 takes y1 − y2 plus a bias and feeds the weight output. It lays horizontal stripes
    across the hypercube, which ES-HyperNEAT turns into layers of hidden nodes.

## Deviations and choices

The sources do not agree on every parameter, and some details had to change for this library's substrate. The
table lists what this example uses and why.

| Setting | This example | Published / reference value | Reason |
| --- | --- | --- | --- |
| Pixel values | −3 / +3 | −3 / +3 in all sources | As published. Upstream goESHyperNEAT uses 0 / 1, which feeds the network all zeros for the blank pattern |
| Substrate bias | One input fixed at 1.0, centred in the input row | Bias node at the origin (Risi); `enablebias` (AHNI); appended bias input (PUREPLES) | Uses the library's existing layout. The bias sits at x = 0, as in Risi's figure |
| CPPN weight output | Bipolar sigmoid, signed | Signed in all sources | Upstream goESHyperNEAT switched to a plain (0, 1) sigmoid in commit `d7410e0`. With 0/1 inputs and no bias, every weight is then positive. Both outputs stay ≥ 0.5, and fitness cannot rise above 20.41 |
| Weight range | ±5 | ±5 (AHNI, PUREPLES); not stated by Risi | Lets a single link outweigh a ±3 input |
| Outputs, targets | Bipolar sigmoid; ±1 | ±1 in all sources | As published |
| Fitness | 1000 / (1 + E²) | 1000 / (1 + E²) (Risi); inverse error (Verbancsics & Stanley; AHNI) | Risi's form comes from the ES-HyperNEAT retina experiment itself, and squaring E sharpens selection between close genomes |
| Solved when | All 256 patterns correct | Same | Under the old test, fitness ≥ 1000, a continuous output could never qualify |
| Substrate geometry | 2D: inputs at y = −1, outputs at (±0.5, 1) | 3D: inputs at y = 0 with z = ±1, outputs at y = 1 (Risi) | Uses the library's `MappedEvolvableSubstrateLayout`. Left and right stay apart in x, which is the axis the locality seed acts on |
| LEO locality seed | step(Gaussian(x1 − x2) − 0.99) | Bias −1 (Risi, AHNI); −3 over three Gaussians (Verbancsics & Stanley) | As published. The step bias is weight −3.0 times the CPPN bias input of 0.33. A softer −0.8 solved fewer runs (see [Results](#results)) |
| Geometry seed | Gaussian(0.5·(y1 − y2) + 0.165) | Gaussian(y1 − y2 + 0.33) (Risi) | Inherited from goESHyperNEAT, with the y2 sign corrected from + to −. The correction solved runs about twice as fast. G1 also feeds the weight output, as in the upstream seed, where Risi's G1 feeds only the LEO |
| ES resolution | Initial depth 2 (4 × 4), max depth 4 (16 × 16) | 8 × 8 to 32 × 32 (Risi); 4 × 4 to 16 × 16 (AHNI) | AHNI's config reproduces Risi's experiment at a quarter of the maximum resolution, which is much cheaper to evaluate |
| Division / variance / band threshold | 0.5 / 0.03 / 0.3 | 0.03 / 0.03 / 0.3 (Risi); 0.5 / 0.03 / 0.3 (AHNI) | Kept from goESHyperNEAT, matching AHNI |
| ES iterations | 1 | 1 in all sources | As published |
| Add link / add node probability | 0.03 / 0.02 | 0.03 / 0.02 (Risi, AHNI) | As published |
| CPPN activation functions | Steepened sigmoid, sine, absolute value, bipolar Gaussian | Gaussian, sine, sigmoid, absolute value (Risi) | Kept from goESHyperNEAT; the same four families |
| CPPN inputs | x1, y1, z1, x2, y2, z2 and bias | AHNI also feeds Δ coordinates | The library's CPPN input format; z is 0 in this 2D layout |
| Unrelaxed networks | Charged the maximum distance, 4, per pattern | Feed-forward substrates in all sources | Upstream charges 1000 per pattern, which zeroes the organism. Charging the maximum error scores such a network as wrong without removing its genes |
| Species target | 15 | 20 (AHNI); 25 (Verbancsics & Stanley) | Kept from goESHyperNEAT |
| Population, generations | 300, 1,500 | 300, 2,000 (Risi); 300, 2,500 (AHNI) | Population as published. Most solved runs below finish well before 1,500 |

## Results

These are 500-generation runs with seeds 1–4 for each row, built with ReleaseFast on an 8-core Mac. They compare the geometry seed
Gaussian(0.5·(y1 + y2) + 0.165) inherited from goESHyperNEAT, with unrelaxed networks charged 1000 per pattern, against
the current geometry seed Gaussian(0.5·(y1 − y2) + 0.165), with unrelaxed networks charged the maximum distance of 4.
Every other setting except the LEO seed bias is as described above. A run counts as solved when it classifies all 256 patterns correctly.

| Geometry seed; unrelaxed penalty | LEO seed bias | Runs solved | Generations to solve |
| --- | --- | --- | --- |
| y1 + y2; 1000 per pattern | Soft (−0.8) | 1 of 4 | 121 |
| y1 + y2; 1000 per pattern | Strict (−1) | 3 of 4 | 145, 213, 282 |
| y1 − y2; 4 per pattern (current) | Soft (−0.8) | 3 of 4 | 71, 107, 303 |
| y1 − y2; 4 per pattern (current) | Strict (−1), the default | 3 of 4 | 73, 147, 263 |

Unsolved runs ended with 24–36 wrong answers out of 256. One of them stopped at generation 481 instead of 500. For comparison, the upstream configuration
scored exactly 87 wrong (fitness 20.41) on every organism, in 10 of 10 runs in both zig-NEAT and goESHyperNEAT.
Risi reports that ES-HyperNEAT-LEO with geometry seeding solves 57% of runs within 2,000 generations, with
different implementation details.

## Sources

Clune, Jeff, Benjamin E. Beckmann, Philip K. McKinley, and Charles Ofria. "Investigating Whether HyperNEAT Produces
Modular Neural Networks." In *Proceedings of the 12th Annual Conference on Genetic and Evolutionary Computation
(GECCO '10)*, 635–42. New York: ACM, 2010.

Coleman, Oliver J. "AHNI: Another HyperNEAT Implementation." GitHub. Accessed December 17, 2026.
https://github.com/OliverColeman/ahni. See `properties/retina-problem-eshyperneat.properties` and
`src/com/ojcoleman/ahni/experiments/RetinaProblemFitnessFunction.java`.

Kashtan, Nadav, and Uri Alon. "Spontaneous Evolution of Modularity and Network Motifs." *Proceedings of the
National Academy of Sciences* 102, no. 39 (2005): 13773–78.

Omelianenko, Iaroslav. "goESHyperNEAT." GitHub. Accessed December 17, 2026.
https://github.com/yaricom/goESHyperNEAT.

PUREPLES. "PUREPLES: Pure Python Library for ES-HyperNEAT." GitHub. Accessed December 17, 2026.
https://github.com/ukuleleplayer/pureples.

Risi, Sebastian. "Towards Evolving More Brain-Like Artificial Neural Networks." PhD diss., University of Central
Florida, 2012. https://sebastianrisi.com/wp-content/uploads/risi_PhD.pdf.

Risi, Sebastian, and Kenneth O. Stanley. "An Enhanced Hypercube-Based Encoding for Evolving the Placement, Density,
and Connectivity of Neurons." *Artificial Life* 18, no. 4 (2012): 331–63. https://doi.org/10.1162/ARTL_a_00071.

Risi, Sebastian, and Kenneth O. Stanley. "Enhancing ES-HyperNEAT to Evolve More Complex Regular Neural Networks."
In *Proceedings of the 13th Annual Conference on Genetic and Evolutionary Computation (GECCO '11)*, 1539–46. New
York: ACM, 2011. https://groups.csail.mit.edu/EVO-DesignOpt/gecco2011Proceedings/proceedings/p1539.pdf.

Stanley, Kenneth O., David B. D'Ambrosio, and Jason Gauci. "A Hypercube-Based Encoding for Evolving Large-Scale
Neural Networks." *Artificial Life* 15, no. 2 (2009): 185–212.

Stanley, Kenneth O., and Risto Miikkulainen. "Evolving Neural Networks through Augmenting Topologies."
*Evolutionary Computation* 10, no. 2 (2002): 99–127.

Verbancsics, Phillip, and Kenneth O. Stanley. "Constraining Connectivity to Encourage Modularity in HyperNEAT." In
*Proceedings of the 13th Annual Conference on Genetic and Evolutionary Computation (GECCO '11)*, 1483–90. New
York: ACM, 2011. https://groups.csail.mit.edu/EVO-DesignOpt/gecco2011Proceedings/proceedings/p1483.pdf.
