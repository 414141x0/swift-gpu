// GPU/Textures.swift
// Pictures: what they are made of, how shaders look at them, and what draws go to.

/// How to make a texture.
///
///     var d = GPUTextureDescriptor(width: 1024, height: 1024, format: .rgba8)
///     d.levels = d.allLevels
public struct GPUTextureDescriptor: Hashable, Sendable {
    public enum Shape: Hashable, Sendable {
        case flat
        /// Several of the same size, which a shader picks from by number.
        case layers(Int)
        /// Six squares around a point.
        case cube
        case volume(depth: Int)
    }
    /// Where the pixels are kept.
    public enum Storage: UInt8, Sendable {
        /// Both the program and the GPU get at them.
        case shared
        /// Only the GPU does. It may pack them, which makes everything faster that fills or reads the whole texture.
        case gpuOnly
        /// They are never kept: they are there while a pass draws, on the chip. For depth and samples that nobody wants afterwards.
        case passOnly
    }
    public var width: Int, height: Int, format: GPUPixelFormat
    public var shape = Shape.flat
    /// How many sizes there are of it, each half as large as the one before.
    public var levels = 1
    /// How many samples a pixel has. With more than one, a pass makes smooth edges of them, see ``GPUTargets/Color/resolve``.
    public var sampleCount = 1
    /// Whether kernels write into it. The GPU then keeps it in a way that takes a little longer to read.
    public var isWritable = false
    /// `nil` leaves it to the device: shared, unless it is for depth or has several samples.
    public var storage: Storage?

    public init(width: Int, height: Int, format: GPUPixelFormat, isWritable: Bool = false) { self.width = width; self.height = height; self.format = format; self.isWritable = isWritable }
    /// How many there are down to a single pixel.
    public var allLevels: Int { Int.bitWidth &- max(width, height, 1).leadingZeroBitCount }
}

public enum GPUPixelFormat: UInt8, Sendable {
    case rgba8, bgra8, r8, rgba16Float, r16, rg8, r32Float
    /// Numbers that stand for light as the eye sees it. Shaders get and give amounts of light.
    case rgba8sRGB, bgra8sRGB
    case rgb10a2, r16Float, rg16Float, rgba32Float, r32UInt
    /// How far away a pixel is, and a number to count with.
    case depth32Float, depth32FloatStencil8

    public var bytesPerPixel: Int {
        switch self {
        case .r8: 1
        case .r16, .rg8, .r16Float: 2
        case .rgba8, .bgra8, .r32Float, .rgba8sRGB, .bgra8sRGB, .rgb10a2, .rg16Float, .r32UInt, .depth32Float: 4
        case .rgba16Float, .depth32FloatStencil8: 8
        case .rgba32Float: 16
        }
    }
    public var isDepth: Bool { self == .depth32Float || self == .depth32FloatStencil8 }
}

/// How shaders get a colour at a place between pixels.
public struct GPUSamplerDescriptor: Hashable, Sendable {
    public enum Filter: UInt8, Sendable { case nearest, linear }
    /// What is outside of the picture.
    public enum Edge: UInt8, Sendable { case clamp, `repeat`, mirror, transparent }
    /// Between pixels, and between levels. Not every device mixes pixels of 32 bits for each colour: see ``GPUAbilities/smoothFloats``.
    public var filter = Filter.linear, levels = Filter.nearest
    public var edge = Edge.clamp
    /// How many samples it may take where a surface is seen from the side, up to 16.
    public var anisotropy = 1
    /// What the texture's depth is compared with. The shader gets how much of it passes.
    public var compare: GPUCompare?
    public init(_ filter: Filter = .linear, edge: Edge = .clamp) { self.filter = filter; self.edge = edge }
}
/// A sampler, as shaders know it. Members of a shader's struct are `sampler`.
public struct GPUSampler: Hashable, BitwiseCopyable, Sendable {
    public let address: UInt64
    /// Devices make them.
    @inlinable public init(address: UInt64) { self.address = address }
}

public enum GPUCompare: UInt8, BitwiseCopyable, Sendable { case never, less, equal, lessOrEqual, greater, notEqual, greaterOrEqual, always }

/// Which pixels a draw paints, by how far away they are.
public struct GPUDepth: Hashable, BitwiseCopyable, Sendable {
    /// What a pixel's depth has to be, next to the one that is there.
    public var compare: GPUCompare
    /// Whether it takes the place of the one that is there.
    public var writes: Bool
    @inlinable public init(_ compare: GPUCompare, writes: Bool) { self.compare = compare; self.writes = writes }
    /// Everything is painted, in the order of the draws.
    @inlinable public static var ignored: Self { Self(.always, writes: false) }
    /// What is closest stays.
    @inlinable public static var closest: Self { Self(.less, writes: true) }
    /// For what one can see through: things in front of it hide it, but it hides nothing.
    @inlinable public static var behindOthers: Self { Self(.less, writes: false) }
}
/// Which pixels a draw paints, by a number that each has, and how draws change that number.
public struct GPUStencil: Hashable, BitwiseCopyable, Sendable {
    public enum Change: UInt8, BitwiseCopyable, Sendable { case keep, zero, replace, increment, decrement, invert, incrementWrapping, decrementWrapping }
    /// What `reference` has to be, next to the pixel's number.
    public var compare: GPUCompare, reference: UInt8
    /// What happens to the number if all is well, if this comparison fails, and if the depth's does.
    public var pass: Change, fail: Change, depthFail: Change
    /// Which bits are compared and changed.
    public var mask: UInt8
    @inlinable public init(_ compare: GPUCompare, _ reference: UInt8 = 0, pass: Change = .keep, fail: Change = .keep, depthFail: Change = .keep, mask: UInt8 = 0xFF) {
        self.compare = compare; self.reference = reference; self.pass = pass; self.fail = fail; self.depthFail = depthFail; self.mask = mask
    }
}

/// What a pass draws into.
///
///     GPUTargets(samples, clearColor: .zero, resolve: picture, depth: depth)
public struct GPUTargets: Sendable {
    public struct Color: Sendable {
        public var texture: GPUTexture
        /// What it is filled with first. `nil` keeps what is there.
        public var clear: SIMD4<Float>?
        /// Where the pixels go when each has been made from its samples. The samples are gone then.
        public var resolve: GPUTexture?
        public init(_ texture: GPUTexture, clear: SIMD4<Float>? = nil, resolve: GPUTexture? = nil) { self.texture = texture; self.clear = clear; self.resolve = resolve }
    }
    /// In the order in which the shader returns them.
    public var colors: [Color]
    public var depth: GPUTexture?
    /// How far away everything is at first. `nil` keeps what is there.
    public var clearDepth: Float? = 1
    public var clearStencil: UInt8? = 0
    /// What the pass keeps for each pixel while it draws. Without one, there are only the colours.
    public var tile: GPUTile?
    /// Draws fewer pixels where nobody looks so closely. The textures are as small as it says.
    public var rates: GPURateMap?

    public init(colors: [Color] = [], depth: GPUTexture? = nil) { self.colors = colors; self.depth = depth }
    public init(_ texture: GPUTexture, clearColor: SIMD4<Float>? = nil, resolve: GPUTexture? = nil, depth: GPUTexture? = nil) {
        self.init(colors: [Color(texture, clear: clearColor, resolve: resolve)], depth: depth)
    }
}
