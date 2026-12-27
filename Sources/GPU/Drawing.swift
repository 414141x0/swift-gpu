/// Draws that go to one texture.
public struct GPUPass: Sendable {
    public var target: GPUTexture
    /// What the texture is filled with first. `nil` keeps what is there.
    public var clearColor: SIMD4<Float>?
    public var draws: [GPUDraw]
    public init(target: GPUTexture, clearColor: SIMD4<Float>? = nil, draws: [GPUDraw]) { self.target = target; self.clearColor = clearColor; self.draws = draws }
}

/// Instances of one shape, with everything that is read to draw them.
public struct GPUDraw: Sendable {
    public enum Shape: UInt8, Sendable { case triangles, triangleStrip }

    public var pipeline: GPUPipeline
    public var shape: Shape
    public var vertexCount: Int, instanceCount: Int
    /// The struct that both shaders get as their first buffer.
    public var arguments: GPUArguments
    /// What the arguments point to, directly or not.
    public var buffers: [GPUBuffer], textures: [GPUTexture]

    /// Four corners for each instance, unless told otherwise.
    public init(_ pipeline: GPUPipeline, _ shape: Shape = .triangleStrip, vertexCount: Int = 4, instanceCount: Int, arguments: GPUArguments,
                buffers: [GPUBuffer] = [], textures: [GPUTexture] = []) {
        self.pipeline = pipeline; self.shape = shape; self.vertexCount = vertexCount; self.instanceCount = instanceCount
        self.arguments = arguments; self.buffers = buffers; self.textures = textures
    }
}

/// A function that runs many times at once, on what its arguments point to.
public struct GPUJob: Sendable {
    public var kernel: GPUKernel
    /// How often it runs, along each axis. The function is told which time it is.
    public var count: SIMD3<Int>
    /// The struct that it gets as its first buffer.
    public var arguments: GPUArguments
    /// What the arguments point to, directly or not. Buffers may be written.
    public var buffers: [GPUBuffer], textures: [GPUTexture]
    public init(_ kernel: GPUKernel, count: SIMD3<Int>, arguments: GPUArguments, buffers: [GPUBuffer] = [], textures: [GPUTexture] = []) {
        self.kernel = kernel; self.count = count; self.arguments = arguments; self.buffers = buffers; self.textures = textures
    }
    public init(_ kernel: GPUKernel, count: Int, arguments: GPUArguments, buffers: [GPUBuffer] = []) {
        self.init(kernel, count: SIMD3(count, 1, 1), arguments: arguments, buffers: buffers)
    }
}

/// The arguments of a draw or a job, laid out as shaders expect a struct with these members.
///
///     var arguments = GPUArguments()
///     arguments.append(vertices.address)              // const device Vertex* vertices;
///     arguments.append(SIMD2<Float>(width, height))   // float2 size;
public struct GPUArguments: Sendable {
    public private(set) var bytes: [UInt8] = []
    public init() {}

    public mutating func append(_ value: UInt32) { append(UInt64(value), byteCount: 4) }
    public mutating func append(_ value: Float) { append(value.bitPattern) }
    public mutating func append(_ value: UInt64) { append(value, byteCount: 8) }
    public mutating func append(_ value: GPUAddress) { append(value.rawValue) }
    public mutating func append(_ value: SIMD2<Float>) { align(to: 8); append(value.x); append(value.y) }
    public mutating func append(_ value: SIMD4<Float>) { align(to: 16); append(value.lowHalf); append(value.highHalf) }

    /// Fills up to a multiple of `count` bytes. A struct ends at a multiple of its widest member.
    public mutating func align(to count: Int) { while bytes.count % count != 0 { bytes.append(0) } }

    private mutating func append(_ value: UInt64, byteCount: Int) {
        align(to: byteCount)
        for i in 0..<byteCount { bytes.append(UInt8(truncatingIfNeeded: value &>> UInt64(i &* 8))) }
    }
}
