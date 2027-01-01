// GPU/Shaders.swift
// Shaders as structs: what they ask for and what they are given can't differ, because both are written from the same lines.

public import Shaders

/// Makes a struct a kernel. Its constants are what the kernel is given, and `body` is what each thread does:
///
///     @Kernel struct Scale {
///         let from: Reads<Float>, to: Writes<Float>, factor: float
///         func body(_ thread: KernelInputs) { to[thread.own] = from[thread.index] * factor }
///     }
///
/// The program calls it with arrays, textures and numbers, and gets a job. Anything that doesn't fit doesn't compile:
///
///     let scale = try gpu.makeKernel(Scale.self)
///     try await gpu.run(scale(count: n, from: numbers, to: results, factor: 2))
///
/// With memory that has an owner (``GPUUniqueArray``) it goes into `perform`, which then knows by itself what is read and what is written, and so what can run at the same time:
///
///     try await gpu.perform { work throws(GPUError) in
///         try work.run(scale(count: n, from: numbers, to: &twice, factor: 2))
///         try work.run(scale(count: n, from: numbers, to: &thrice, factor: 3))
///     }
///
/// The type of each constant has to be written down. One that has a value already is none that is given.
/// - Parameters:
///   - group: How many threads run together and share memory. 0 leaves it to the device.
///   - precise: Whether nothing may be computed in another order.
@attached(member, names: named(init), named(shader), named(Kernel)) @attached(extension, conformances: GPUShaderOfKernel)
public macro Kernel(group: Int = 0, precise: Bool = false) = #externalMacro(module: "ShaderDialectPlugin", type: "Kernel")

/// Makes a struct something that can be drawn. Its constants are what both of its shaders are given, `corner` says where the corners of its triangles are, and `pixel` which colour a pixel has:
///
///     @Drawing struct Dots {
///         let centers: Reads<SIMD2<Float>>, radius: float, color: float4
///         struct Corner: Varyings { … }
///         func corner(_ v: VertexInputs) -> (float4, Corner) { … }
///         func pixel(_ p: FragmentInputs, _ c: Corner) -> float4 { … }
///     }
///     let dots = try gpu.makePipeline(Dots.self, target: .bgra8)
///     try d.draw(dots(count: n, centers: places, radius: 0.1, color: [1, 0, 0, 1]))
@attached(member, names: named(init), named(corners), named(pixels), named(Pipeline)) @attached(extension, conformances: GPUShadersOfDrawing)
public macro Drawing() = #externalMacro(module: "ShaderDialectPlugin", type: "Drawing")

/// A struct with `@Kernel`.
public protocol GPUShaderOfKernel {
    associatedtype Kernel: GPUKernelOfShader
    static var shader: Shader { get }
}
/// A kernel that knows what it has to be given: call it to get a job.
public protocol GPUKernelOfShader: BitwiseCopyable, Sendable {
    var kernel: GPUKernel { get }
    init(_ kernel: GPUKernel)
}
/// A struct with `@Drawing`.
public protocol GPUShadersOfDrawing {
    associatedtype Pipeline: GPUPipelineOfShaders
    static var corners: Shader { get }
    static var pixels: Shader { get }
}
/// A pipeline that knows what it has to be given: call it to get a draw.
public protocol GPUPipelineOfShaders: BitwiseCopyable, Sendable {
    var pipeline: GPUPipeline { get }
    init(_ pipeline: GPUPipeline)
}
extension GPUDevice {
    /// - Parameter functions: Those that the shader may call by number. See ``makeFunctions(_:for:)``.
    @inlinable public func makeKernel<K: GPUShaderOfKernel>(_ type: K.Type, calling functions: [Shader] = []) throws(GPUError) -> K.Kernel { K.Kernel(try makeKernel(GPUKernelDescriptor(K.shader, calling: functions))) }
    @inlinable public func makePipeline<D: GPUShadersOfDrawing>(_ type: D.Type, target: GPUPixelFormat = .bgra8, blending: GPUBlending = .over) throws(GPUError) -> D.Pipeline {
        try makePipeline(type, targets: [target], blending: blending)
    }
    @inlinable public func makePipeline<D: GPUShadersOfDrawing>(_ type: D.Type, targets: [GPUPixelFormat], depth: GPUPixelFormat? = nil, blending: GPUBlending = .over) throws(GPUError) -> D.Pipeline {
        D.Pipeline(try makePipeline(GPUPipelineDescriptor(vertex: D.corners, fragment: D.pixels, targets: targets, depth: depth, blending: blending)))
    }
}

// MARK: How often, and with what

/// How often a job is done: `n`, `SIMD2(width, height)`, `SIMD3(width, height, depth)`, or an array in which the GPU finds it.
public protocol GPUTimes { var times: GPUCount { get } }
extension Int: GPUTimes { @inlinable public var times: GPUCount { .exactly(SIMD3(self, 1, 1)) } }
extension SIMD2: GPUTimes where Scalar == Int { @inlinable public var times: GPUCount { .exactly(SIMD3(x, y, 1)) } }
extension SIMD3: GPUTimes where Scalar == Int { @inlinable public var times: GPUCount { .exactly(self) } }
extension GPUArray: GPUTimes where Element == UInt32 { @inlinable public var times: GPUCount { .found(self) } }
extension GPUCount: GPUTimes { @inlinable public var times: GPUCount { self } }

/// What a shader can ask for, and what it is given then.
public protocol GPUArgument: ShaderArgument { associatedtype Given: GPUValue }
extension Value: GPUArgument where T: GPUValue { public typealias Given = T }
extension Vector: GPUArgument where T: GPUValue { public typealias Given = T }
extension Reads: GPUArgument { public typealias Given = GPUArray<T>; public typealias Stored = T }
extension Shares: GPUArgument { public typealias Given = GPUArray<T>; public typealias Stored = T }
extension Writes: GPUArgument { public typealias Given = GPUArray<T>; public typealias Stored = T }
// Textures of every form.
extension TextureOf: GPUArgument { public typealias Given = GPUTexture }
extension SamplesOf: GPUArgument { public typealias Given = GPUTexture }
extension CanvasOf: GPUArgument { public typealias Given = GPUTexture }
extension Layers: GPUArgument { public typealias Given = GPUTexture }
extension Sampler: GPUArgument { public typealias Given = GPUSampler }
extension Functions: GPUArgument { public typealias Given = GPUFunctions<Given, Result> }
/// An array with the number of each.
extension Handles: GPUArgument { public typealias Given = GPUArray<Shaders.Stored<H>>; public typealias Stored = Shaders.Stored<H> }

// The same in structs of the program.
extension Stored where H: TextureView { @inlinable public init(_ t: GPUTexture) { self.init(id: t.address) } }
extension Stored where H == Sampler { @inlinable public init(_ s: GPUSampler) { self.init(id: s.address) } }
