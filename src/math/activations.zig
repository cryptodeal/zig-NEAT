const std = @import("std");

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
    /// The approximation sigmoid activation function; squashing range [-4.0; 4.0].
    sigmoid_approximation,
    /// The steepened approximation sigmoid activation function; squashing range [-1.0; 1.0].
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
    /// The step activation function; x < 0 ? 0.0 : 1.0.
    step,

    // modular activation functions

    /// The multiply module activation function; multiplies input values and returns multiplication result.
    multiply_module,
    /// The maximal module activation function; finds maximal value among inputs and return it.
    max_module,
    /// The minimal module activation function; finds minimal value among inputs and return it.
    min_module,

    //  pub const ActivationNameTable = [@typeInfo(NodeActivationType).Enum.fields.len][]const u8{
    //     // sigmoid activation functions
    //     "SigmoidPlainActivation",
    //     "SigmoidReducedActivation",
    //     "SigmoidBipolarActivation",
    //     "SigmoidSteepenedActivation",
    //     "SigmoidApproximationActivation",
    //     "SigmoidSteepenedApproximationActivation",
    //     "SigmoidInverseAbsoluteActivation",
    //     "SigmoidLeftShiftedActivation",
    //     "SigmoidLeftShiftedSteepenedActivation",
    //     "SigmoidRightShiftedSteepenedActivation",
    //     // other activation functions
    //     "TanhActivation",
    //     "GaussianBipolarActivation",
    //     "LinearActivation",
    //     "LinearAbsActivation",
    //     "LinearClippedActivation",
    //     "NullActivation",
    //     "SignActivation",
    //     "SineActivation",
    //     "StepActivation",
    //     // modular activation functions
    //     "MultiplyModuleActivation",
    //     "MaxModuleActivation",
    //     "MinModuleActivation",
    // };

    /// Used to calculate activation value for give input and auxiliary parameters using
    /// the activation function with specified type. Will return error if an unsupported
    /// activation type is requested.
    pub fn activateByType(input: f64, aux_params: ?[]f64, activation_type: NodeActivationType) !f64 {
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

    /// Applies corresponding module activation function to the input values and returns the appropriate
    /// output values. Will return error if an unsupported activation function is requested
    pub fn activateModuleByType(inputs: []f64, aux_params: ?[]f64, activation_type: NodeActivationType) ![1]f64 {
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
    pub fn activationTypeByName(name: []const u8) NodeActivationType {
        return std.meta.stringToEnum(NodeActivationType, name).?;
    }
};

/// The plain sigmoid activation function.
fn plainSigmoid(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    return 1.0 / (1.0 + @exp(-input));
}

/// The plain reduced sigmoid activation function
fn reducedSigmoid(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    return 1.0 / (1.0 + @exp(-0.5 * input));
}

/// steepened sigmoid
fn steepenedSigmoid(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    return 1.0 / (1.0 + @exp(-4.924273 * input));
}

/// bipolar sigmoid
fn bipolarSigmoid(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    return (2.0 / (1.0 + @exp(-4.924273 * input))) - 1.0;
}

/// approximation sigmoid w squashing range [-4.0; 4.0]
fn approximationSigmoid(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    if (input < -4.0) {
        return 0.0;
    } else if (input < 0.0) {
        return (input + 4.0) * (input + 4.0) * (1 / 32);
    } else if (input < 4.0) {
        return 1.0 - (input - 4.0) * (input - 4.0) * (1 / 32);
    } else {
        return 1.0;
    }
}

/// approximation steepened sigmoid w squashing range [-1.0; 1.0]
fn approximationSteepenedSigmoid(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    if (input < -1.0) {
        return 0.0;
    } else if (input < 0.0) {
        return (input + 1.0) * (input + 1.0) * 0.5;
    } else if (input < 1.0) {
        return 1.0 - (input - 1.0) * (input - 1.0) * 0.5;
    } else {
        return 1.0;
    }
}

/// inverse absolute sigmoid
fn inverseAbsoluteSigmoid(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    return 0.5 + (input / (1.0 + @abs(input))) * 0.5;
}

/// left/right shifted sigmoid
fn leftShiftedSigmoid(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    return 1.0 / (1.0 + @exp(-input - 2.4621365));
}

fn leftShiftedSteepenedSigmoid(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    return 1.0 / (1.0 + @exp(-(4.924273 * input + 2.4621365)));
}

fn rightShiftedSteepenedSigmoid(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    return 1.0 / (1.0 + @exp(-(4.924273 * input - 2.4621365)));
}

/// hyperbolic tangent
fn hyperbolicTangent(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    return std.math.tanh(0.9 * input);
}

/// bipolar Gaussian w xrange->[-1,1] yrange->[-1,1]
fn bipolarGaussian(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    return 2.0 * @exp(-std.math.pow(f64, input * 2.5, 2.0)) - 1.0;
}

/// linear activation
fn linear(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    return input;
}

/// absolute linear activation
fn absoluteLinear(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    return @abs(input);
}

/// linear activation w clipping; output is linear between [-1; 1] or clipped at -1/1 if outside range
fn clippedLinear(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    if (input < -1.0) {
        return -1.0;
    }
    if (input > 1.0) {
        return 1.0;
    }
    return input;
}

/// null activator
fn nullFunctor(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    _ = input;
    return 0.0;
}

/// sign activator
fn signFunction(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    if (std.math.isNan(input) or input == 0.0) {
        return 0.0;
    } else if (std.math.signbit(input)) {
        return -1.0;
    } else {
        return 1.0;
    }
}

/// sine periodic activation with doubled period
fn sineFunction(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    return @sin(2.0 * input);
}

/// step function x < 0 ? 0.0 : 1.0
fn stepFunction(input: f64, aux_params: ?[]f64) f64 {
    _ = aux_params;
    if (std.math.signbit(input)) {
        return 0.0;
    } else {
        return 1.0;
    }
}

/// multiplies input values and returns multiplication result
fn multiplyModule(inputs: []f64, aux_params: ?[]f64) [1]f64 {
    _ = aux_params;
    var res: f64 = 1.0;
    for (inputs) |v| {
        res *= v;
    }
    return .{res};
}

/// finds maximal value among inputs and return it
fn maxModule(inputs: []f64, aux_params: ?[]f64) [1]f64 {
    _ = aux_params;
    var max = std.math.floatMin(f64);
    for (inputs) |v| {
        max = @max(max, v);
    }
    return .{max};
}

/// finds minimal value among inputs and returns it
fn minModule(inputs: []f64, aux_params: ?[]f64) [1]f64 {
    _ = aux_params;
    var min = std.math.floatMax(f64);
    for (inputs) |v| {
        min = @min(min, v);
    }
    return .{min};
}
