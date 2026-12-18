//! The standard TrialRunObserver interface.

const std = @import("std");

const Trial = @import("trial.zig").Trial;
const Generation = @import("generation.zig").Generation;

const Self = @This();

/// The type erased pointer to the TrialRunObserver implementation.
ptr: *anyopaque,
/// The TrialRunObserver implementation's functions.
vtable: *const VTable,

/// The functions a TrialRunObserver implements.
pub const VTable = struct {
    /// Invoked to notify that new trial run just started.
    /// Invoked before any epoch evaluation in that trial run.
    trialRunStarted: *const fn (*anyopaque, allocator: std.mem.Allocator, io: std.Io, trial: *Trial) void,

    /// Invoked to notify that the trial run just finished.
    /// Invoked after all epochs evaluated or successful solver found.
    trialRunFinished: *const fn (*anyopaque, allocator: std.mem.Allocator, io: std.Io, trial: *Trial) void,

    /// Invoked to notify that evaluation of specific epoch completed.
    epochEvaluated: *const fn (*anyopaque, trial: *Trial, epoch: *Generation) void,
};

/// Invoked to notify that new trial run just started.
/// Invoked before any epoch evaluation in that trial run.
pub fn trialRunStarted(self: Self, allocator: std.mem.Allocator, io: std.Io, trial: *Trial) void {
    self.vtable.trialRunStarted(self.ptr, allocator, io, trial);
}

/// Invoked to notify that the trial run just finished.
/// Invoked after all epochs evaluated or successful solver found.
pub fn trialRunFinished(self: Self, allocator: std.mem.Allocator, io: std.Io, trial: *Trial) void {
    self.vtable.trialRunFinished(self.ptr, allocator, io, trial);
}

/// Invoked to notify that evaluation of specific epoch completed.
pub fn epochEvaluated(self: Self, trial: *Trial, epoch: *Generation) void {
    self.vtable.epochEvaluated(self.ptr, trial, epoch);
}

/// Initializes a new TrialRunObserver from the provided pointer to implementation.
pub fn init(observer: anytype) Self {
    const Ptr = @TypeOf(observer);
    const PtrInfo = @typeInfo(Ptr);
    std.debug.assert(PtrInfo == .pointer); // Must be a pointer
    std.debug.assert(PtrInfo.pointer.size == .one); // Must be a single-item pointer
    std.debug.assert(@typeInfo(PtrInfo.pointer.child) == .@"struct"); // Must point to a struct
    const impl = struct {
        fn trialRunStarted(ctx: *anyopaque, allocator: std.mem.Allocator, io: std.Io, trial: *Trial) void {
            const self: Ptr = @ptrCast(@alignCast(ctx));
            self.trialRunStarted(allocator, io, trial);
        }

        fn trialRunFinished(ctx: *anyopaque, allocator: std.mem.Allocator, io: std.Io, trial: *const Trial) void {
            const self: Ptr = @ptrCast(@alignCast(ctx));
            self.trialRunFinished(allocator, io, trial);
        }

        fn epochEvaluated(ctx: *anyopaque, trial: *const Trial, epoch: *const Generation) void {
            const self: Ptr = @ptrCast(@alignCast(ctx));
            self.epochEvaluated(trial, epoch);
        }
    };
    return .{
        .ptr = observer,
        .vtable = &.{
            .trialRunStarted = impl.trialRunStarted,
            .trialRunFinished = impl.trialRunFinished,
            .epochEvaluated = impl.epochEvaluated,
        },
    };
}
