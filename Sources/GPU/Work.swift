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

/// Something that is known when a shader is compiled. Shaders declare `constant bool isDark [[function_constant(0)]];`.
public enum GPUConstant: Hashable, Sendable { case bool(Bool), int(Int32), uint(UInt32), float(Float) }

/// How colours come together with those that are there. They are multiplied by their opacity.
public enum GPUBlending: UInt8, Sendable {
    /// They take their place.
    case replace
    /// They go over them.
    case over
    /// Light and light.
    case add
    /// As through coloured glass.
    case multiply
}

/// How to make a pipeline.
public struct GPUPipelineDescriptor: Hashable, Sendable {
    /// Functions that make triangles by themselves, in groups, instead of working out one corner after another.
    public struct Mesh: Hashable, Sendable {
        public var mesh: String
        /// Decides how many groups of the mesh function there are, if there is one.
        public var object: String?
        /// How many threads a group has, of each function.
        public var meshThreads: Int, objectThreads: Int
        public init(_ mesh: String, threads: Int, object: String? = nil, objectThreads: Int = 1) { self.mesh = mesh; self.object = object; meshThreads = threads; self.objectThreads = objectThreads }
    }
    /// In the language of the device.
    public var source: String
    /// Names of functions in `source`. Without one for `fragment`, only depth is drawn.
    public var vertex: String, fragment: String?
    /// Takes the place of `vertex`.
    public var mesh: Mesh?
    /// The formats of what it draws into.
    public var targets: [GPUPixelFormat]
    public var depth: GPUPixelFormat?
    public var blending: GPUBlending
    /// How many samples a pixel has.
    public var sampleCount = 1
    /// What is known when the shaders are compiled, so that they needn't ask for it each time. The first is number 0.
    public var constants: [GPUConstant] = []

    /// The first of its formats.
    public var target: GPUPixelFormat { get { targets.first ?? .bgra8 } set { if targets.isEmpty { targets = [newValue] } else { targets[0] = newValue } } }
    /// Whether colours go over what is there. Otherwise they replace it.
    public var blends: Bool { get { blending != .replace } set { blending = newValue ? .over : .replace } }

    public init(source: String, vertex: String, fragment: String, target: GPUPixelFormat = .bgra8, blends: Bool = true) {
        self.init(source: source, vertex: vertex, fragment: fragment, targets: [target], blending: blends ? .over : .replace)
    }
    public init(source: String, vertex: String, fragment: String? = nil, targets: [GPUPixelFormat], depth: GPUPixelFormat? = nil, blending: GPUBlending = .over) {
        self.source = source; self.vertex = vertex; self.fragment = fragment; self.targets = targets; self.depth = depth; self.blending = blending
    }
    public init(source: String, mesh: Mesh, fragment: String? = nil, targets: [GPUPixelFormat], depth: GPUPixelFormat? = nil, blending: GPUBlending = .over) {
        self.init(source: source, vertex: "", fragment: fragment, targets: targets, depth: depth, blending: blending)
        self.mesh = mesh
    }
}

/// How often something is done.
@frozen public enum GPUCount: Sendable {
    case exactly(SIMD3<Int>)
    /// As the GPU finds it in memory when it gets there, so that shaders can decide.
    ///
    /// For a job and for meshes these are three numbers of groups. For a draw they are the number of corners, of instances, and the first of each; with indices
    /// there is one more after the first index, which is added to all of them.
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
    public enum Shape: UInt8, Sendable { case triangles, triangleStrip, lines, points }
    /// Which side of a triangle isn't drawn. The front is where its corners go round like the hands of a clock.
    public enum Culling: UInt8, Sendable { case none, front, back }
    /// Numbers of corners. One that several triangles share is worked out once then.
    public enum Indices: Sendable { case small(GPUArray<UInt16>), large(GPUArray<UInt32>) }

    public var pipeline: GPUPipeline
    public var shape: Shape
    /// Corners along the first axis, and instances along the second. For meshes, it is how many groups there are.
    public var count: GPUCount
    public var indices: Indices?
    public var depth = GPUDepth.ignored, stencil: GPUStencil?, culling = Culling.none
    /// The struct that both shaders get as their first buffer.
    public var arguments: GPUArguments

    @inlinable public init(_ pipeline: GPUPipeline, _ shape: Shape = .triangleStrip, count: GPUCount, _ arguments: consuming GPUArguments) {
        self.pipeline = pipeline; self.shape = shape; self.count = count; self.arguments = arguments
    }
    /// Triangles whose corners are named by number.
    @inlinable public init(_ pipeline: GPUPipeline, _ shape: Shape = .triangles, indices: Indices, instanceCount: Int = 1, _ arguments: consuming GPUArguments) {
        let n = switch indices { case .small(let a): a.count; case .large(let a): a.count }
        self.init(pipeline, shape, count: .exactly(SIMD3(n, instanceCount, 1)), arguments)
        self.indices = indices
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
