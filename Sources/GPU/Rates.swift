// GPU/Rates.swift
// Pictures that are drawn with fewer pixels where nobody looks so closely.

public import Shaders

/// How many pixels are really drawn, from 0 to 1 of what is seen: across from left to right and down from top to bottom. Between two numbers it goes evenly.
///
///     GPURates(across: [0.25, 1, 1, 0.25], down: [0.5, 1, 0.5])   // the middle is what counts
public struct GPURates: Hashable, Sendable {
    public var across: [Float], down: [Float]
    public init(across: [Float], down: [Float]) { self.across = across; self.down = down }
}

/// A picture that is drawn with fewer pixels than are seen of it. The GPU squeezes what is drawn by itself: corners and clips are where they always are.
/// Only the `position` that a pixel's shader gets is the place where it is drawn.
///
///     let map = try gpu.makeRateMap(width: 2000, height: 1000, [GPURates(across: [0.25, 1, 0.25], down: [0.5, 1, 0.5])])
///     let small = try gpu.makeTexture(width: map.drawn[0].x, height: map.drawn[0].y, format: .bgra8)
///     var targets = GPUTargets(small, clearColor: .zero)
///     targets.rates = map
///
/// Whoever shows the picture afterwards gives the map to a shader, which finds each place with it: see `RateMap`.
public struct GPURateMap: Hashable, Sendable {
    public let id: UInt32
    /// How large the picture looks.
    public let width: Int, height: Int
    /// How many pixels are drawn, for each of its layers. A texture for it has to be as large as that at least.
    public let drawn: [SIMD2<Int>]
    /// What shaders know about it.
    public let data: GPUArray<UInt8>
    public init(id: UInt32, width: Int, height: Int, drawn: [SIMD2<Int>], data: GPUArray<UInt8>) { self.id = id; self.width = width; self.height = height; self.drawn = drawn; self.data = data }
}
extension GPURateMap: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(array: data) } }
extension RateMap: GPUArgument { public typealias Given = GPURateMap }

/// A device that can draw so.
public protocol GPURateDevice: GPUDevice {
    /// - Parameter layers: One for each layer of the texture that is drawn into: two for two eyes.
    func makeRateMap(width: Int, height: Int, _ layers: [GPURates]) throws(GPUError) -> GPURateMap
    func release(_ map: GPURateMap)
}
