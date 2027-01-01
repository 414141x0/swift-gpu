// GPU/Tiles.swift
// GPUs that draw a picture tile by tile have all of a tile on the chip. Shaders can keep things there for each pixel, and kernels can work on them in between, without any of it going to memory.

public import Shaders

/// How large the tiles of a pass are, and what is kept in them. ``GPUTileDevice/makeTile(for:_:)`` says what some shaders need.
public struct GPUTile: Hashable, Sendable {
    public var width: Int, height: Int
    /// What a pixel keeps, with the colours that it is painted with.
    public var bytesPerPixel: Int
    /// How many bytes each room has that all shaders of a tile share.
    public var rooms: [Int]
    public init(width: Int = 32, height: Int = 32, bytesPerPixel: Int = 0, rooms: [Int] = []) { self.width = width; self.height = height; self.bytesPerPixel = bytesPerPixel; self.rooms = rooms }
}
/// A kernel that runs in the middle of a pass, once for each pixel of each tile.
public struct GPUTileKernel: Hashable, BitwiseCopyable, Sendable {
    public let id: UInt32
    @inlinable public init(id: UInt32) { self.id = id }
}

/// A GPU that draws tile by tile.
///
///     let fill = try gpu.makePipeline(…)          // its pixels return Targets(keeping: Surface(…))
///     let light = try gpu.makeTileKernel(lighting, targets: [.rgba8])
///     var targets = GPUTargets(picture, clearColor: .zero)
///     targets.tile = try gpu.makeTile(for: [fill], [light])
///     try c.draw(into: targets) { d throws(GPUError) in
///         for thing in things { try d.draw(thing) }
///         try d.run(light, GPUArguments(lamps))   // sees what all of them have kept
///     }
public protocol GPUTileDevice: GPUDevice where Commands.Drawing: GPUTileDrawing {
    /// - Parameter targets: What the pass draws into in which the kernel runs.
    func makeTileKernel(_ shader: Shader, targets: [GPUPixelFormat], sampleCount: Int) throws(GPUError) -> GPUTileKernel
    /// Tiles in which all of these have enough room: the largest there are, as the less is kept for a pixel, the more of them fit.
    func makeTile(for pipelines: [GPUPipeline], _ kernels: [GPUTileKernel]) throws(GPUError) -> GPUTile
}
extension GPUTileDevice {
    @inlinable public func makeTileKernel(_ shader: Shader, targets: [GPUPixelFormat]) throws(GPUError) -> GPUTileKernel { try makeTileKernel(shader, targets: targets, sampleCount: 1) }
}
public protocol GPUTileDrawing: GPUDrawing {
    /// Runs after all that was drawn before, and before all that is drawn after.
    mutating func run(_ kernel: GPUTileKernel, _ arguments: borrowing GPUArguments) throws(GPUError)
}
