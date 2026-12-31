// GPU/Arguments.swift
// What shaders are told.

/// Something that a shader can get as an argument.
public protocol GPUValue: Sendable {
    func append(to arguments: inout GPUArguments)
}

/// The arguments of a draw or a job: the members of the struct that the shader gets as its first buffer, in the same order.
///
///     struct Arguments { device float *numbers; float2 size; float radius; };             // in the shader
///     GPUArguments(numbers.pointer, SIMD2<Float>(width, height), Float(3))                // in the program
///
/// They are laid out as shaders expect them. If one is missing or is of another type than in the shader, the device throws an error instead of running it.
@frozen public struct GPUArguments: Sendable {
    /// How many bytes fit. Put more into an array, and give the shader a pointer to it.
    public static var capacity: Int { 512 }

    @usableFromInline var storage = InlineArray<64, UInt64>(repeating: 0)
    @usableFromInline var used = 0
    @inlinable public var byteCount: Int { used }
    /// Which members there are, for the device to compare with those of the shader.
    @usableFromInline var members = GPUShape()
    @inlinable public var shape: GPUShape { members }
    /// The textures, for a device that can't tell shaders where they are.
    @usableFromInline var bound: [GPUTexture] = []
    @inlinable public var textures: [GPUTexture] { bound }
    @usableFromInline var places = 0

    @inlinable public init() {}
    /// Up to eight at once, and more with `append`.
    @inlinable public init<A: GPUValue, B: GPUValue, C: GPUValue, D: GPUValue, E: GPUValue, F: GPUValue, G: GPUValue, H: GPUValue>(
        _ a: A, _ b: B = GPUNothing(), _ c: C = GPUNothing(), _ d: D = GPUNothing(), _ e: E = GPUNothing(), _ f: F = GPUNothing(), _ g: G = GPUNothing(), _ h: H = GPUNothing()
    ) {
        self.init()
        a.append(to: &self); b.append(to: &self); c.append(to: &self); d.append(to: &self)
        e.append(to: &self); f.append(to: &self); g.append(to: &self); h.append(to: &self)
    }

    public var bytes: RawSpan {
        @_lifetime(borrow self) borrowing get { storage.span.bytes.extracting(first: (byteCount &+ 15) & ~15) }
    }

    @inlinable public mutating func append(_ value: some GPUValue) { value.append(to: &self) }
    /// Adds something that the shader has to leave as it is. If it is declared without `const` there, the device throws an error.
    @inlinable public mutating func append(reading value: some GPUValue) { value.append(to: &self); members.lendLast() }

    /// Adds a member of `size` bytes, which starts at a multiple of `alignment`.
    @inlinable mutating func append<T: ConvertibleToBytes & BitwiseCopyable>(_ value: T, _ kind: GPUShape.Kind, size: Int, alignment: Int, stride: Int = 0) {
        let place = (used &+ alignment &- 1) & ~(alignment &- 1)
        precondition(place &+ size <= Self.capacity, "too many arguments: put some into an array")
        var span = storage.mutableSpan, bytes = span.mutableBytes
        bytes.storeBytes(of: value, toByteOffset: place, as: T.self)
        used = place &+ size
        members.append(kind, stride: stride)
    }
    @inlinable mutating func append(texture t: GPUTexture) {
        append(t.address, .ulong, size: 8, alignment: 8)
        if t.address != 0 { return }
        if t == .none, bound.isEmpty { places &+= 1; return }
        while bound.count < places { bound.append(.none) }
        bound.append(t); places &+= 1
    }
}

/// Which members a struct has, as two numbers that are the same for the same members.
@frozen public struct GPUShape: Hashable, BitwiseCopyable, Sendable {
    public enum Kind: UInt8, Sendable {
        case float, float2, float3, float4, uint, uint2, uint3, uint4, int, int2, int3, int4, ulong, pointer, other
        /// The same with more numbers.
        @inlinable public func larger(by n: UInt8) -> Kind { Kind(rawValue: rawValue + n) ?? .other }
    }
    /// With and without the sizes of what pointers point to.
    @usableFromInline var strict: UInt64 = 0xCBF2_9CE4_8422_2325, loose: UInt64 = 0xCBF2_9CE4_8422_2325
    /// Whether all of these sizes are known.
    @usableFromInline var isStrict = true
    /// Which members are only lent for reading, and which ones a shader may write through. There is a bit for each of the first 64.
    @usableFromInline var lent: UInt64 = 0, changed: UInt64 = 0, count: UInt64 = 0

    @inlinable public init() {}
    /// - Parameter stride: How far apart the values are that a pointer points to, or 0 if anything may be there.
    @inlinable public mutating func append(_ kind: Kind, stride: Int = 0) {
        strict = (strict ^ UInt64(kind.rawValue) ^ UInt64(stride) &<< 8) &* 0x100_0000_01B3
        loose = (loose ^ UInt64(kind.rawValue)) &* 0x100_0000_01B3
        if kind == .pointer, stride == 0 { isStrict = false }
        count &+= 1
    }
    /// The last member is only lent for reading.
    @inlinable public mutating func lendLast() { lent |= 1 << (count &- 1) }
    /// The shader may write through the last member.
    @inlinable public mutating func changeLast() { changed |= 1 << (count &- 1) }
    /// Whether arguments with the shape `other` are what a shader has declared that has this shape.
    public func fits(_ other: GPUShape) -> Bool { isStrict && other.isStrict ? strict == other.strict : loose == other.loose }
    /// Whether the shader would write to something that is only lent for reading.
    public func changesWhatIsLent(_ other: GPUShape) -> Bool { changed & other.lent != 0 }
    public static func == (a: Self, b: Self) -> Bool { a.strict == b.strict && a.loose == b.loose }
    public func hash(into h: inout Hasher) { h.combine(strict) }
}

/// The argument that isn't there.
public struct GPUNothing: GPUValue {
    @inlinable public init() {}
    @inlinable public func append(to arguments: inout GPUArguments) {}
}

extension Float: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(self, .float, size: 4, alignment: 4) } }
extension UInt32: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(self, .uint, size: 4, alignment: 4) } }
extension Int32: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(self, .int, size: 4, alignment: 4) } }
extension UInt64: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(self, .ulong, size: 8, alignment: 8) } }
extension GPUTexture: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(texture: self) } }
extension GPUPointer: GPUValue {
    /// Bytes stand for anything.
    @inlinable public func append(to a: inout GPUArguments) { a.append(rawValue, .pointer, size: 8, alignment: 8, stride: MemoryLayout<Pointee>.stride == 1 ? 0 : MemoryLayout<Pointee>.stride) }
}
extension GPUArray: GPUValue { @inlinable public func append(to a: inout GPUArguments) { pointer.append(to: &a) } }

/// Numbers of four bytes that shaders have vectors of.
public protocol GPUScalar: Sendable {
    var gpuBits: UInt32 { get }
    /// What a vector of two is.
    static var gpuPair: GPUShape.Kind { get }
}
extension Float: GPUScalar {
    @inlinable public var gpuBits: UInt32 { bitPattern }
    @inlinable public static var gpuPair: GPUShape.Kind { .float2 }
}
extension UInt32: GPUScalar {
    @inlinable public var gpuBits: UInt32 { self }
    @inlinable public static var gpuPair: GPUShape.Kind { .uint2 }
}
extension Int32: GPUScalar {
    @inlinable public var gpuBits: UInt32 { UInt32(bitPattern: self) }
    @inlinable public static var gpuPair: GPUShape.Kind { .int2 }
}
extension SIMD2: GPUValue where Scalar: GPUScalar {
    @inlinable public func append(to a: inout GPUArguments) { a.append(SIMD2<UInt32>(x.gpuBits, y.gpuBits), Scalar.gpuPair, size: 8, alignment: 8) }
}
extension SIMD3: GPUValue where Scalar: GPUScalar {
    @inlinable public func append(to a: inout GPUArguments) { a.append(SIMD4<UInt32>(x.gpuBits, y.gpuBits, z.gpuBits, 0), Scalar.gpuPair.larger(by: 1), size: 16, alignment: 16) }
}
extension SIMD4: GPUValue where Scalar: GPUScalar {
    @inlinable public func append(to a: inout GPUArguments) { a.append(SIMD4<UInt32>(x.gpuBits, y.gpuBits, z.gpuBits, w.gpuBits), Scalar.gpuPair.larger(by: 2), size: 16, alignment: 16) }
}
