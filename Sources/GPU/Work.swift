// GPU/Work.swift
// What there is to do, as values that can be made anywhere and recorded later.

public import Shaders

/// Shaders that draw, ready to run.
public struct GPUPipeline: Hashable, BitwiseCopyable, Sendable {
    public let id: UInt32
    /// What shaders know it by that write commands, or 0 if it wasn't made for that.
    public let address: UInt64
    @inlinable public init(id: UInt32, address: UInt64 = 0) { self.id = id; self.address = address }
}
/// A shader that computes, ready to run.
public struct GPUKernel: Hashable, BitwiseCopyable, Sendable {
    public let id: UInt32, address: UInt64
    @inlinable public init(id: UInt32, address: UInt64 = 0) { self.id = id; self.address = address }
}
/// Functions that a shader calls by number.
///
///     let wood = Shader.function("wood", of: Surface.self) { … }, glass = Shader.function("glass", of: Surface.self) { … }
///     let shade = try gpu.makeKernel(Shade.self, calling: [wood.shader, glass.shader])
///     let materials = try gpu.makeFunctions([wood, glass], for: shade.kernel)
public struct GPUFunctions<Given: Parts, Result: ShaderValue>: BitwiseCopyable, Sendable {
    public let id: UInt32, address: UInt64
    /// Devices make them.
    @inlinable public init(id: UInt32, address: UInt64) { self.id = id; self.address = address }
}

/// How to make a kernel.
public struct GPUKernelDescriptor: Sendable {
    public var shader: Shader
    /// Functions that the shader may call without knowing them, see ``GPUFunctions``.
    public var functions: [Shader]
    /// Whether commands use it that a shader has written.
    public var isForCommands = false
    /// How often its SIMD groups wait in a loop until another one has done something, as for a lock, or for a number that comes from the group before.
    public enum Waiting: Sendable { case unknown, seldom, often }
    /// If nobody says so, the compiler looks for such loops. Whether waiting always ends is another question: see ``GPUAbilities/waiting``.
    public var waiting = Waiting.unknown
    public init(_ shader: Shader, calling functions: [Shader] = []) { self.shader = shader; self.functions = functions }
}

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
public struct GPUPipelineDescriptor: Sendable {
    /// What works out where the corners are, one after another, or what makes whole triangles by itself, in groups. `object` decides how many groups there are.
    public enum Corners: Sendable { case vertex(Shader), mesh(Shader, object: Shader?) }
    public var corners: Corners
    /// The colours of the pixels. Without one, only depth is drawn.
    public var fragment: Shader?
    /// The formats of what it draws into.
    public var targets: [GPUPixelFormat]
    public var depth: GPUPixelFormat?
    public var blending: GPUBlending
    /// How many samples a pixel has.
    public var sampleCount = 1
    /// Functions that the shader for pixels may call without knowing them, see ``GPUFunctions``.
    public var functions: [Shader] = []
    /// Whether commands use it that a shader has written.
    public var isForCommands = false

    public init(vertex: Shader, fragment: Shader, target: GPUPixelFormat = .bgra8, blending: GPUBlending = .over) { self.init(vertex: vertex, fragment: fragment, targets: [target], blending: blending) }
    public init(vertex: Shader, fragment: Shader? = nil, targets: [GPUPixelFormat], depth: GPUPixelFormat? = nil, blending: GPUBlending = .over) {
        corners = .vertex(vertex); self.fragment = fragment; self.targets = targets; self.depth = depth; self.blending = blending
    }
    public init(mesh: Shader, object: Shader? = nil, fragment: Shader? = nil, targets: [GPUPixelFormat], depth: GPUPixelFormat? = nil, blending: GPUBlending = .over) {
        corners = .mesh(mesh, object: object); self.fragment = fragment; self.targets = targets; self.depth = depth; self.blending = blending
    }
    /// All of its shaders, the one for pixels last.
    public var shaders: [Shader] {
        let first = switch corners { case .vertex(let s): [s]; case .mesh(let m, let object): (object.map { [$0] } ?? []) + [m] }
        return first + (fragment.map { [$0] } ?? [])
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

/// A shader that runs many times at once, on what is in its arguments.
@frozen public struct GPUJob: Sendable {
    public var kernel: GPUKernel
    /// How often it runs, along each axis. The shader is told which time it is.
    public var count: GPUCount
    public var arguments: GPUArguments

    @inlinable public init(_ kernel: GPUKernel, count: GPUCount, _ arguments: consuming GPUArguments) { self.kernel = kernel; self.count = count; self.arguments = arguments }
    @inlinable public init(_ kernel: GPUKernel, count: Int, _ arguments: consuming GPUArguments) { self.init(kernel, count: .exactly(SIMD3(count, 1, 1)), arguments) }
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
    /// What all of its shaders get.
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
