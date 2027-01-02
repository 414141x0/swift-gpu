// GPU/Abilities.swift
// What not every device can do.

/// What not every device can do. Ask before you make what needs it: who doesn't ask gets ``GPUError/unavailable``, or a shader that can't be made.
///
///     let shadows = gpu.abilities.contains(.rays) ? try gpu.makeKernel(byRays) : try gpu.makeKernel(byMaps)
///
/// What only takes longer without them isn't among them: that is done in another way by itself.
public struct GPUAbilities: OptionSet, Sendable {
    public let rawValue: UInt32
    public init(rawValue: UInt32) { self.rawValue = rawValue }

    /// Textures, and all that is drawn into them.
    public static let pictures = Self(rawValue: 1)
    /// Rays, and scenes for them: `GPURays`. Some of them have parts of the GPU of their own for that, and then it is much faster.
    public static let rays = Self(rawValue: 1 << 1)
    /// Passes with fewer pixels where nobody looks: ``GPURateMap``.
    public static let rates = Self(rawValue: 1 << 2)
    /// Lists of commands that are made once, or by shaders: `GPULists`.
    public static let lists = Self(rawValue: 1 << 3)
    /// Samplers that take the least or the largest pixel around a place, and don't mix them.
    public static let extremes = Self(rawValue: 1 << 4)
    /// Shaders of pixels that see what each corner of their triangle has, and not only a mixture.
    public static let corners = Self(rawValue: 1 << 5)
    /// SIMD groups that wait for each other in a loop are sure that the others go on meanwhile. Without it that works often, but nobody promises it. See ``GPUKernelDescriptor/waiting``.
    public static let waiting = Self(rawValue: 1 << 6)
    /// SIMD groups that multiply matrices at once: `SIMDGroupSums`. Simulators don't have it.
    public static let sums = Self(rawValue: 1 << 7)
    /// A unit for just that in each core of the GPU, which makes it three to four times as fast for matrices of 16 bits. `swift-tensors` goes there by itself.
    public static let fastSums = Self(rawValue: 1 << 8)
}
extension GPUDevice { public var abilities: GPUAbilities { [] } }
