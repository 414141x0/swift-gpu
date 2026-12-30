// GPU/Work.swift
// What there is to do, as values that can be made anywhere and recorded later.

/// Shaders that draw, ready to run.
public struct GPUPipeline: Hashable, BitwiseCopyable, Sendable {
    public let id: UInt32
    @inlinable public init(id: UInt32) { self.id = id }
}
/// A shader that computes, ready to run.
public struct GPUKernel: Hashable, BitwiseCopyable, Sendable {
    public let id: UInt32
    @inlinable public init(id: UInt32) { self.id = id }
}

/// How to make a pipeline.
public struct GPUPipelineDescriptor: Hashable, Sendable {
    /// In the language of the device.
    public var source: String
    /// Names of functions in `source`.
    public var vertex: String, fragment: String
    /// The format of what it draws into.
    public var target: GPUPixelFormat
    /// Whether colours, multiplied by their opacity, go over what is there. Otherwise they replace it.
    public var blends: Bool

    public init(source: String, vertex: String, fragment: String, target: GPUPixelFormat = .bgra8, blends: Bool = true) {
        self.source = source; self.vertex = vertex; self.fragment = fragment; self.target = target; self.blends = blends
    }
}

/// How often something is done.
@frozen public enum GPUCount: Sendable {
    case exactly(SIMD3<Int>)
    /// As the GPU finds it in memory when it gets there, so that shaders can decide.
    ///
    /// For a job these are three numbers of groups, and for a draw the number of corners, of instances, and the first of each.
    case found(GPUArray<UInt32>)
}

/// A function that runs many times at once, on what its arguments point to.
@frozen public struct GPUJob: Sendable {
    public var kernel: GPUKernel
    /// How often it runs, along each axis. The function is told which time it is.
    public var count: GPUCount
    /// The struct that it gets as its first buffer.
    public var arguments: GPUArguments
    /// How many run together and share memory, for functions that count on it. All groups are whole then: the function is also called for what is
    /// left of the last one. 0 leaves it to the device.
    public var groupSize = 0

    @inlinable public init(_ kernel: GPUKernel, count: GPUCount, _ arguments: consuming GPUArguments) { self.kernel = kernel; self.count = count; self.arguments = arguments }
    @inlinable public init(_ kernel: GPUKernel, count: Int, groupSize: Int = 0, _ arguments: consuming GPUArguments) { self.init(kernel, count: .exactly(SIMD3(count, 1, 1)), arguments); self.groupSize = groupSize }
    @inlinable public init(_ kernel: GPUKernel, width: Int, height: Int, _ arguments: consuming GPUArguments) { self.init(kernel, count: .exactly(SIMD3(width, height, 1)), arguments) }
}

/// Instances of one shape, with everything that is read to draw them.
@frozen public struct GPUDraw: Sendable {
    public enum Shape: UInt8, Sendable { case triangles, triangleStrip }

    public var pipeline: GPUPipeline
    public var shape: Shape
    /// Corners along the first axis, and instances along the second.
    public var count: GPUCount
    /// The struct that both shaders get as their first buffer.
    public var arguments: GPUArguments

    @inlinable public init(_ pipeline: GPUPipeline, _ shape: Shape = .triangleStrip, count: GPUCount, _ arguments: consuming GPUArguments) {
        self.pipeline = pipeline; self.shape = shape; self.count = count; self.arguments = arguments
    }
    /// Four corners for each instance, unless told otherwise.
    @inlinable public init(_ pipeline: GPUPipeline, _ shape: Shape = .triangleStrip, vertexCount: Int = 4, instanceCount: Int, _ arguments: consuming GPUArguments) {
        self.init(pipeline, shape, count: .exactly(SIMD3(vertexCount, instanceCount, 1)), arguments)
    }
}

/// Draws that go to one texture.
public struct GPUPass: Sendable {
    public var target: GPUTexture
    /// What the texture is filled with first. `nil` keeps what is there.
    public var clearColor: SIMD4<Float>?
    public var draws: [GPUDraw]
    public init(target: GPUTexture, clearColor: SIMD4<Float>? = nil, draws: [GPUDraw]) { self.target = target; self.clearColor = clearColor; self.draws = draws }
}
