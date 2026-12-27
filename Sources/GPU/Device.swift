/// Where something is in the memory of the GPU.
public struct GPUAddress: RawRepresentable, Hashable, BitwiseCopyable, Sendable {
    public var rawValue: UInt64
    @inlinable public init(rawValue: UInt64) { self.rawValue = rawValue }

    @inlinable public static func + (a: GPUAddress, byteCount: Int) -> GPUAddress { GPUAddress(rawValue: a.rawValue &+ UInt64(byteCount)) }
}

/// Memory that both the program and the GPU see.
public struct GPUBuffer: Hashable, BitwiseCopyable, Sendable {
    public let id: UInt32
    public let address: GPUAddress
    public let byteCount: Int
    public init(id: UInt32, address: GPUAddress, byteCount: Int) { self.id = id; self.address = address; self.byteCount = byteCount }
}

/// A picture that shaders read or draws go to.
public struct GPUTexture: Hashable, BitwiseCopyable, Sendable {
    public let id: UInt32
    public init(id: UInt32) { self.id = id }
}

/// Shaders that draw, ready to run.
public struct GPUPipeline: Hashable, BitwiseCopyable, Sendable {
    public let id: UInt32
    public init(id: UInt32) { self.id = id }
}

/// A shader that computes, ready to run.
public struct GPUKernel: Hashable, BitwiseCopyable, Sendable {
    public let id: UInt32
    public init(id: UInt32) { self.id = id }
}

public enum GPUPixelFormat: UInt8, Sendable {
    case rgba8, bgra8, r8, rgba16Float, r16

    public var bytesPerPixel: Int {
        switch self { case .r8: 1; case .r16: 2; case .rgba8, .bgra8: 4; case .rgba16Float: 8 }
    }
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

/// A point in the work of the GPU. When it gets there, all that was submitted up to then is done.
public struct GPUTicket: Comparable, Hashable, BitwiseCopyable, Sendable {
    public let value: UInt64
    public init(value: UInt64) { self.value = value }
    public static func < (a: GPUTicket, b: GPUTicket) -> Bool { a.value < b.value }
}

public enum GPUError: Error, Sendable {
    /// There is no GPU to work with.
    case unavailable
    case outOfMemory
    /// The source doesn't compile, or doesn't have a function with that name.
    case badShader
    /// A handle that isn't of this device or was released, or a range outside of it.
    case badHandle
    /// The GPU gave up on the work.
    case failed
}

/// A GPU.
///
/// Write what works with any of them for `some GPUDevice`: calls are resolved when the program is compiled, also in Embedded Swift.
public protocol GPUDevice {
    mutating func makeBuffer(byteCount: Int) throws(GPUError) -> GPUBuffer
    /// Copies bytes into a buffer. The GPU must not be reading this part.
    mutating func write(_ bytes: RawSpan, to buffer: GPUBuffer, at offset: Int) throws(GPUError)
    /// Copies bytes out of a buffer. Wait for what writes them first.
    mutating func read(_ buffer: GPUBuffer, at offset: Int, into bytes: inout MutableRawSpan) throws(GPUError)
    /// Gives a buffer back. The GPU must be done with it.
    mutating func release(_ buffer: GPUBuffer)

    mutating func makeTexture(width: Int, height: Int, format: GPUPixelFormat) throws(GPUError) -> GPUTexture
    /// Replaces part of a texture with rows of pixels that start `bytesPerRow` apart.
    mutating func write(_ pixels: RawSpan, bytesPerRow: Int, to texture: GPUTexture, x: Int, y: Int, width: Int, height: Int) throws(GPUError)
    /// All pixels, row by row. Wait for what draws them first.
    mutating func pixels(of texture: GPUTexture) throws(GPUError) -> [UInt8]
    /// What a shader finds a texture by, as one of its arguments.
    func address(of texture: GPUTexture) throws(GPUError) -> GPUAddress
    mutating func release(_ texture: GPUTexture)

    mutating func makePipeline(_ descriptor: GPUPipelineDescriptor) throws(GPUError) -> GPUPipeline
    /// - Parameters:
    ///   - source: In the language of the device.
    ///   - function: The name of a function in it that computes.
    mutating func makeKernel(source: String, function: String) throws(GPUError) -> GPUKernel

    /// Hands over work and returns at once. It runs in this order, after everything submitted before.
    mutating func submit(_ passes: [GPUPass]) throws(GPUError) -> GPUTicket
    /// The same for what is computed. Each has all of what those before it have written.
    mutating func submit(_ jobs: [GPUJob]) throws(GPUError) -> GPUTicket
    mutating func wait(for ticket: GPUTicket) throws(GPUError)
    /// How many seconds the GPU worked on what was waited for last.
    var lastDuration: Double { get }
}

extension GPUDevice {
    public mutating func write(_ pixels: Span<UInt8>, bytesPerRow: Int, to texture: GPUTexture, x: Int, y: Int, width: Int, height: Int) throws(GPUError) {
        try write(pixels.bytes, bytesPerRow: bytesPerRow, to: texture, x: x, y: y, width: width, height: height)
    }
    /// The numbers in a buffer.
    public mutating func values<T: ConvertibleFromBytes & ConvertibleToBytes>(of buffer: GPUBuffer, count: Int, repeating zero: T) throws(GPUError) -> [T] {
        var all = [T](repeating: zero, count: count)
        var span = all.mutableSpan, bytes = span.mutableBytes
        try read(buffer, at: 0, into: &bytes)
        return all
    }
    /// Draws into a texture, waits for it, and returns its pixels.
    public mutating func render(_ draws: [GPUDraw], to target: GPUTexture, clearColor: SIMD4<Float>) throws(GPUError) -> [UInt8] {
        try wait(for: submit([GPUPass(target: target, clearColor: clearColor, draws: draws)]))
        return try pixels(of: target)
    }
}
