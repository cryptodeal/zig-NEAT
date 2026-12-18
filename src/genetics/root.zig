const std = @import("std");
const Trait = @import("../trait.zig").Trait;
const NNode = @import("../network/nnode.zig").NNode;
const genome = @import("genome.zig");
const pop_epoch = @import("population_epoch.zig");
const species = @import("species.zig");

// exports
/// The connection Gene.
pub const Gene = @import("gene.zig").Gene;
/// The errors returned by Genome operations.
pub const GenomeError = genome.GenomeError;
/// The genetic encoding of a network: its traits, nodes, genes and modules.
pub const Genome = genome.Genome;
/// The modules (and their extra IO nodes) inherited by a child Genome during crossover.
pub const ModuleMate = genome.ModuleMate;
/// A structural innovation (a new node or link), recorded so that the same innovation gets the same innovation numbers
/// within a generation.
pub const Innovation = @import("innovation.zig").Innovation;
/// Multiple-Input Multiple-Output (MIMO) control Gene.
pub const MIMOControlGene = @import("mimo_gene.zig").MIMOControlGene;
/// Genomes and Network along with fitness score.
pub const Organism = @import("organism.zig").Organism;
/// Holds the results of parallel (multi-threaded) reproduction.
pub const ReproductionResult = pop_epoch.ReproductionResult;
/// Single-threaded reproduction cycle runner.
pub const SequentialPopulationEpochExecutor = pop_epoch.SequentialPopulationEpochExecutor;
/// Sorts Species by the original fitness of their best Organism.
pub const speciesOrgSort = pop_epoch.speciesOrgSort;
/// Sorts Species by the maximal fitness of their Organisms.
pub const speciesMaxFitnessSort = species.speciesMaxFitnessSort;
/// Multi-threaded reproduction cycle runner.
pub const ParallelPopulationEpochExecutor = pop_epoch.ParallelPopulationEpochExecutor;
/// Data structure used by `ParallelPopulationEpochExecutor` to
/// store results of reproduction.
pub const WorkerCtx = pop_epoch.WorkerCtx;
/// Population of Organisms and the Species they belong to.
pub const Population = @import("population.zig").Population;
/// The maximal and average fitness of a Species.
pub const MaxAvgFitness = species.MaxAvgFitness;
/// Data structure holding expected offspring count as well as
/// skim value for Species.
pub const OffspringCount = species.OffspringCount;
/// A group of similar Organisms.
pub const Species = species.Species;

/// The innovation method type to be applied.
pub const InnovationType = enum(u8) {
    /// A new node, splitting a link.
    new_node,
    /// A new link between two nodes.
    new_link,
};

/// The mutator type specifying a type of mutation of connection weights between `NNode`s.
pub const MutatorType = enum(u8) {
    /// Perturbs the weights.
    gaussian,
    /// Replaces the weights with random ones.
    gold_gaussian,
};

/// Utility to select Trait with given Id from provided slice of Traits.
pub fn traitWithId(trait_id: i64, traits: ?[]const *Trait) ?*Trait {
    if (trait_id != 0 and traits != null) {
        for (traits.?) |tr| {
            if (tr.id.? == trait_id) return tr;
        }
    }
    return null;
}

/// Utility to select NNode with given Id from provided slice NNodes.
pub fn nodeWithId(node_id: i64, nodes: ?[]const *NNode) ?*NNode {
    if (node_id != 0 and nodes != null) {
        for (nodes.?) |n| {
            if (n.id == node_id) return n;
        }
    }
    return null;
}

test {
    _ = @import("gene.zig");
    _ = @import("genome.zig");
    _ = @import("organism.zig");
    _ = @import("population_epoch.zig");
    _ = @import("population.zig");
    _ = @import("species.zig");
}
