const std = @import("std");
const neat_log = @import("../log.zig");

/// NodeActivationType defines the type of activation function to use for the neuron node.
pub const NodeActivationType = enum(usize) {
    /// The plain sigmoid activation function.
    sigmoid_plain,
    /// The plain reduced sigmoid activation function.
    sigmoid_reduced,
    /// The bipolar sigmoid activation function.
    sigmoid_bipolar,
    /// The steepened sigmoid activation function.
    sigmoid_steepened,
    /// The approximation sigmoid activation function; squashing range [-4; 4].
    sigmoid_approximation,
    /// The steepened approximation sigmoid activation function; squashing range [-1; 1].
    sigmoid_steepened_approximation,
    /// The inverse absolute sigmoid activation function.
    sigmoid_inverse_absolute,
    /// The left shifted sigmoid activation function.
    sigmoid_left_shifted,
    /// The left shifted steepened sigmoid activation function.
    sigmoid_left_shifted_steepened,
    /// The right shifted steepened sigmoid activation function.
    sigmoid_right_shifted_steepened,

    // other activation functions

    /// The hyperbolic tangent activation function.
    tanh,
    /// The bipolar Gaussian activator function; xrange->[-1,1] yrange->[-1,1].
    gaussian_bipolar,
    /// The Gaussian activator function; xrange->[-1,1] yrange->[0,1].
    gaussian,
    /// The linear activation function.
    linear,
    /// The absolute linear activation function.
    linear_abs,
    /// The linear activation function with clipping; by 'clipping' we mean the output value is linear between
    /// x = -1 and x = 1. Below -1 and above +1 the output is clipped at -1 and +1 respectively.
    linear_clipped,
    /// The null activation function.
    null,
    /// The sign activation function.
    sign,
    /// The sine periodic activation function with doubled period.
    sine,
    /// The step activation function; x < 0 ? 0 : 1.
    step,

    // modular activation functions

    /// The multiply module activation function; multiplies input values and returns multiplication result.
    multiply_module,
    /// The maximal module activation function; finds maximal value among inputs and return it.
    max_module,
    /// The minimal module activation function; finds minimal value among inputs and return it.
    min_module,

    /// Returns the output of the activation function of `activation_type` for `input` and the auxiliary parameters.
    /// Returns `error.UnknownNodeActivationType` for a module activation type.
    pub fn activateByType(input: f64, aux_params: ?[]const f64, activation_type: NodeActivationType) !f64 {
        return switch (activation_type) {
            .sigmoid_plain => plainSigmoid(input, aux_params),
            .sigmoid_reduced => reducedSigmoid(input, aux_params),
            .sigmoid_bipolar => bipolarSigmoid(input, aux_params),
            .sigmoid_steepened => steepenedSigmoid(input, aux_params),
            .sigmoid_approximation => approximationSigmoid(input, aux_params),
            .sigmoid_steepened_approximation => approximationSteepenedSigmoid(input, aux_params),
            .sigmoid_inverse_absolute => inverseAbsoluteSigmoid(input, aux_params),
            .sigmoid_left_shifted => leftShiftedSigmoid(input, aux_params),
            .sigmoid_left_shifted_steepened => leftShiftedSteepenedSigmoid(input, aux_params),
            .sigmoid_right_shifted_steepened => rightShiftedSteepenedSigmoid(input, aux_params),
            .tanh => hyperbolicTangent(input, aux_params),
            .gaussian_bipolar => bipolarGaussian(input, aux_params),
            .gaussian => gaussian(input, aux_params),
            .linear => linear(input, aux_params),
            .linear_abs => absoluteLinear(input, aux_params),
            .linear_clipped => clippedLinear(input, aux_params),
            .null => nullFunctor(input, aux_params),
            .sign => signFunction(input, aux_params),
            .sine => sineFunction(input, aux_params),
            .step => stepFunction(input, aux_params),
            else => error.UnknownNodeActivationType,
        };
    }

    /// Returns the output of the module activation function of `activation_type` for the `inputs` and the auxiliary
    /// parameters. Returns `error.UnknownModuleActivationType` for a type that isn't a module activation.
    pub fn activateModuleByType(inputs: []const f64, aux_params: ?[]const f64, activation_type: NodeActivationType) ![1]f64 {
        return switch (activation_type) {
            .multiply_module => multiplyModule(inputs, aux_params),
            .max_module => maxModule(inputs, aux_params),
            .min_module => minModule(inputs, aux_params),
            else => error.UnknownModuleActivationType,
        };
    }

    /// Returns activation function name from given type.
    pub fn activationNameByType(self: NodeActivationType) []const u8 {
        return @tagName(self);
    }

    /// Parse node activation type name and returns the corresponding activation type.
    pub fn activationTypeByName(name: []const u8) !NodeActivationType {
        return std.meta.stringToEnum(NodeActivationType, name) orelse {
            neat_log.debug("unsupported activation type name: {s}", .{name});
            return error.UnsupportedActivationType;
        };
    }
};

/// The plain sigmoid activation function.
fn plainSigmoid(input: f64, _: ?[]const f64) f64 {
    return 1 / (1 + @exp(-input));
}

/// The reduced sigmoid: 1 / (1 + e^(-0.5x)).
fn reducedSigmoid(input: f64, _: ?[]const f64) f64 {
    return 1 / (1 + @exp(-0.5 * input));
}

/// The steepened sigmoid: 1 / (1 + e^(-4.924273x)).
fn steepenedSigmoid(input: f64, _: ?[]const f64) f64 {
    return 1 / (1 + @exp(-4.924273 * input));
}

/// The bipolar sigmoid, with the steepened slope and outputs in (-1, 1).
fn bipolarSigmoid(input: f64, _: ?[]const f64) f64 {
    return (2 / (1 + @exp(-4.924273 * input))) - 1;
}

/// The piecewise quadratic approximation of the sigmoid, squashing the range [-4, 4] into [0, 1].
fn approximationSigmoid(input: f64, _: ?[]const f64) f64 {
    if (input < -4) {
        return 0;
    } else if (input < 0) {
        return (input + 4) * (input + 4) * (1.0 / 32.0);
    } else if (input < 4) {
        return 1 - (input - 4) * (input - 4) * (1.0 / 32.0);
    } else {
        return 1;
    }
}

/// The piecewise quadratic approximation of the steepened sigmoid, squashing the range [-1, 1] into [0, 1].
fn approximationSteepenedSigmoid(input: f64, _: ?[]const f64) f64 {
    if (input < -1) {
        return 0;
    } else if (input < 0) {
        return (input + 1) * (input + 1) * 0.5;
    } else if (input < 1) {
        return 1 - (input - 1) * (input - 1) * 0.5;
    } else {
        return 1;
    }
}

/// The inverse absolute sigmoid: 0.5 + 0.5x / (1 + |x|).
fn inverseAbsoluteSigmoid(input: f64, _: ?[]const f64) f64 {
    return 0.5 + (input / (1 + @abs(input))) * 0.5;
}

/// The sigmoid shifted to the left by 2.4621365.
fn leftShiftedSigmoid(input: f64, _: ?[]const f64) f64 {
    return 1 / (1 + @exp(-input - 2.4621365));
}

fn leftShiftedSteepenedSigmoid(input: f64, _: ?[]const f64) f64 {
    return 1 / (1 + @exp(-(4.924273 * input + 2.4621365)));
}

fn rightShiftedSteepenedSigmoid(input: f64, _: ?[]const f64) f64 {
    return 1 / (1 + @exp(-(4.924273 * input - 2.4621365)));
}

/// The hyperbolic tangent of 0.9x.
fn hyperbolicTangent(input: f64, _: ?[]const f64) f64 {
    return std.math.tanh(0.9 * input);
}

/// The bipolar Gaussian: 2e^(-(2.5x)²) - 1, with outputs in [-1, 1].
fn bipolarGaussian(input: f64, _: ?[]const f64) f64 {
    // `x * x` instead of `std.math.pow(f64, x, 2)`: it differs only for squares in the subnormal range, where
    // `@exp` of either gives exactly 1
    const x = input * 2.5;
    return 2 * @exp(-(x * x)) - 1;
}

/// The Gaussian: e^(-x²), with outputs in (0, 1].
fn gaussian(input: f64, _: ?[]const f64) f64 {
    // `x * x` instead of `std.math.pow(f64, x, 2)` (see `bipolarGaussian`)
    return @exp(-(input * input));
}

/// The linear activation: the input itself.
fn linear(input: f64, _: ?[]const f64) f64 {
    return input;
}

/// The absolute linear activation: the absolute value of the input.
fn absoluteLinear(input: f64, _: ?[]const f64) f64 {
    return @abs(input);
}

/// The clipped linear activation: the input, clipped to [-1, 1].
fn clippedLinear(input: f64, _: ?[]const f64) f64 {
    if (input < -1) {
        return -1;
    }
    if (input > 1) {
        return 1;
    }
    return input;
}

/// The null activation: always 0.
fn nullFunctor(_: f64, _: ?[]const f64) f64 {
    return 0;
}

/// The sign activation: -1, 0 or 1 (0 for NaN).
fn signFunction(input: f64, _: ?[]const f64) f64 {
    if (std.math.isNan(input) or input == 0) {
        return 0;
    } else if (std.math.signbit(input)) {
        return -1;
    } else {
        return 1;
    }
}

/// The sine activation with a halved period: sin(2x).
fn sineFunction(input: f64, _: ?[]const f64) f64 {
    return @sin(2 * input);
}

/// The step activation: 0 if the input is negative (including -0), else 1.
fn stepFunction(input: f64, _: ?[]const f64) f64 {
    if (std.math.signbit(input)) {
        return 0;
    } else {
        return 1;
    }
}

/// The multiply module: the product of the inputs.
fn multiplyModule(inputs: []const f64, _: ?[]const f64) [1]f64 {
    var res: f64 = 1;
    for (inputs) |v| res *= v;
    return .{res};
}

/// The max module: the largest of the inputs.
fn maxModule(inputs: []const f64, _: ?[]const f64) [1]f64 {
    var max: f64 = @floatFromInt(std.math.minInt(i64));
    for (inputs) |v| max = @max(max, v);
    return .{max};
}

/// The min module: the smallest of the inputs.
fn minModule(inputs: []const f64, _: ?[]const f64) [1]f64 {
    var min = std.math.floatMax(f64);
    for (inputs) |v| min = @min(min, v);
    return .{min};
}

// Regression test for audit bug #5: integer division `1 / 32` evaluated to 0, which
// flattened the approximation sigmoid.
test "approximationSigmoid values (regression #5)" {
    const eps = 1e-12;
    try std.testing.expectApproxEqAbs(@as(f64, 0), approximationSigmoid(-5, null), eps);
    try std.testing.expectApproxEqAbs(@as(f64, 0.125), approximationSigmoid(-2, null), eps);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), approximationSigmoid(0, null), eps);
    try std.testing.expectApproxEqAbs(@as(f64, 0.875), approximationSigmoid(2, null), eps);
    try std.testing.expectApproxEqAbs(@as(f64, 1), approximationSigmoid(5, null), eps);
}

test "gaussian values" {
    try std.testing.expectEqual(1, try NodeActivationType.activateByType(0, null, .gaussian));
    try std.testing.expectApproxEqAbs(@exp(@as(f64, -1)), try NodeActivationType.activateByType(1, null, .gaussian), 1e-15);
    try std.testing.expectApproxEqAbs(@exp(@as(f64, -0.25)), try NodeActivationType.activateByType(-0.5, null, .gaussian), 1e-15);
}
