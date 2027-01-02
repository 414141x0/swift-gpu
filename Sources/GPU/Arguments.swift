// GPU/Arguments.swift
// What shaders are told.

public import ShaderIR
public import Shaders

/// Something that a shader can get as an argument: a number, a vector, an array, a texture or a sampler.
public protocol GPUValue: Sendable {
    func append(to arguments: inout GPUArguments)
}

/// The arguments of a draw or a job, in the order in which the shader asks for them.
///
///     GPUArguments(numbers, results, Float(3))                                                             // in the program
///     let from = p.reads(float.self), to = p.writes(float.self), by = p.value(float.self)                   // in the shader
///
/// If one is missing, or of another type than the shader has asked for, the device throws an error instead of running it.
@frozen public struct GPUArguments: Sendable {
    /// How many bytes fit. Put more into an array.
    public static var capacity: Int { 512 }

    @usableFromInline var storage = InlineArray<64, UInt64>(repeating: 0)
    @usableFromInline var used = 0
    @inlinable public var byteCount: Int { used }
    /// What they are, for the device to compare with what the shader wants.
    @usableFromInline var members = GPUShape()
    @inlinable public var shape: GPUShape { members }
    /// Which of its words say where an array is that has nothing in it. The device has a place for shaders to look at instead.
    @usableFromInline var empty: UInt64 = 0
    @inlinable public var emptyWords: UInt64 { empty }
    /// Which of its words say where an array is.
    @usableFromInline var arrays: UInt64 = 0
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

    /// All of them, up to a multiple of eight.
    public var bytes: RawSpan {
        @_lifetime(borrow self) borrowing get { storage.span.bytes.extracting(first: (used &+ 7) & ~7) }
    }
    /// The 64 bits from a place on that is a multiple of eight.
    @inlinable func word(at byte: Int) -> UInt64 { storage[byte >> 3] }

    @inlinable public mutating func append(_ value: some GPUValue) { value.append(to: &self) }
    /// Adds something that the shader has to leave as it is. If it could write there, the device throws an error.
    @inlinable public mutating func append(reading value: some GPUValue) { let n = members.count; value.append(to: &self); members.lend(from: n) }

    /// Adds `size` bytes at a multiple of `alignment`.
    @inlinable mutating func put<T: ConvertibleToBytes & BitwiseCopyable>(_ value: T, size: Int, alignment: Int) {
        let place = (used &+ alignment &- 1) & ~(alignment &- 1)
        precondition(place &+ size <= Self.capacity, "too many arguments: put some into an array")
        var span = storage.mutableSpan, bytes = span.mutableBytes
        bytes.storeBytes(of: value, toByteOffset: place, as: T.self)
        used = place &+ size
    }
    /// Adds a number or a vector.
    @inlinable mutating func append<T: HostValue>(value x: T) {
        let type = T.shaderType, size = type.byteCount, bits = x.shaderBits
        switch type.scalar.byteCount {
        case 8:
            if size == 8 { put(bits.x, size: 8, alignment: 8) } else if size == 16 { put(bits.lowHalf, size: 16, alignment: 16) } else { put(bits, size: 32, alignment: 32) }
        case 4:
            let b = SIMD4<UInt32>(truncatingIfNeeded: bits)
            if size == 4 { put(b.x, size: 4, alignment: 4) } else if size == 8 { put(b.lowHalf, size: 8, alignment: 8) } else { put(b, size: 16, alignment: 16) }
        case 2:
            let b = SIMD4<UInt16>(truncatingIfNeeded: bits)
            if size == 2 { put(b.x, size: 2, alignment: 2) } else if size == 4 { put(b.lowHalf, size: 4, alignment: 4) } else { put(b, size: 8, alignment: 8) }
        default:
            let b = SIMD4<UInt8>(truncatingIfNeeded: bits)
            if size == 1 { put(b.x, size: 1, alignment: 1) } else if size == 2 { put(b.lowHalf, size: 2, alignment: 2) } else { put(b, size: 4, alignment: 4) }
        }
        members.append(type.key)
    }
    @inlinable mutating func append<T>(array a: GPUArray<T>) {
        put(a.pointer.rawValue, size: 8, alignment: 8)
        arrays |= 1 &<< UInt64((used &- 8) >> 3)
        if a.count == 0 { empty |= 1 &<< UInt64((used &- 8) >> 3) }
        put(UInt32(truncatingIfNeeded: min(a.count, Int(UInt32.max))), size: 4, alignment: 4)
        members.append(GPUShape.array, stride: MemoryLayout<T>.stride)
        members.append(UInt32.shaderType.key)
    }
    /// Where the array is whose address is at a place, and how many values it has.
    func array(at byte: Int) -> (start: UInt64, count: Int) { (word(at: byte), Int(UInt32(truncatingIfNeeded: word(at: byte + 8)))) }
    /// Texture number `n` of all, which is at a place: by its address, or by its number if the device can't tell shaders where it is.
    func texture(_ n: Int, at byte: Int) -> GPUTexture { let a = word(at: byte); return a != 0 ? GPUTexture(id: .max, address: a) : n < bound.count ? bound[n] : .none }
    /// Adds an array of which only this is known.
    mutating func append(array address: UInt64, count: Int, stride: Int, isLent: Bool) {
        let n = members.count
        put(address, size: 8, alignment: 8)
        arrays |= 1 &<< UInt64((used &- 8) >> 3)
        if count == 0 { empty |= 1 &<< UInt64((used &- 8) >> 3) }
        put(UInt32(truncatingIfNeeded: count), size: 4, alignment: 4)
        members.append(GPUShape.array, stride: stride)
        members.append(UInt32.shaderType.key)
        if isLent { members.lend(from: n) }
    }
    /// Adds something that the program only knows by a number: a sampler, what rays can hit, functions.
    @inlinable public mutating func append(handle: UInt64, of type: ValueType) { put(handle, size: 8, alignment: 8); members.append(type.key) }
    @inlinable mutating func append(texture t: GPUTexture) {
        put(t.address, size: 8, alignment: 8)
        members.append(GPUShape.texture)
        if t.address != 0 { return }
        if t == .none, bound.isEmpty { places &+= 1; return }
        while bound.count < places { bound.append(.none) }
        bound.append(t); places &+= 1
    }
}

/// What arguments are, as a number that is the same for the same ones.
@frozen public struct GPUShape: Hashable, BitwiseCopyable, Sendable {
    @usableFromInline var hash: UInt64 = 0xCBF2_9CE4_8422_2325
    /// Which of them are only lent for reading, and which ones a shader may write to. There is a bit for each of the first 64.
    @usableFromInline var lent: UInt64 = 0, changed: UInt64 = 0, count: UInt64 = 0
    @inlinable public init() {}

    @usableFromInline static var array: UInt32 { 1 << 30 }
    @usableFromInline static var texture: UInt32 { 2 << 30 }
    /// - Parameter stride: How far one value is from the next in an array.
    @inlinable mutating func append(_ key: UInt32, stride: Int = 0) { hash = (hash ^ UInt64(key) ^ UInt64(stride) &<< 32) &* 0x100_0000_01B3; count &+= 1 }
    @inlinable mutating func lend(from n: UInt64) { lent |= ~0 &<< n & ~(~0 &<< count) }

    /// Whether arguments with the shape `other` are what a shader wants that has this shape.
    @inlinable public func fits(_ other: GPUShape) -> Bool { hash == other.hash }
    /// Whether the shader would write to something that is only lent for reading.
    @inlinable public func changesWhatIsLent(_ other: GPUShape) -> Bool { changed & other.lent != 0 }

    public static func == (a: Self, b: Self) -> Bool { a.hash == b.hash }
    public func hash(into h: inout Hasher) { h.combine(hash) }
}

/// What the shaders of a kernel or a pipeline want to be told. Devices check the arguments of every job and every draw with it.
public final class GPUSignature: Sendable {
    public let shape: GPUShape, byteCount: Int
    /// The same in words, for whoever got it wrong.
    public let description: String
    /// Which words say where an array is that the shaders write to.
    public let writtenWords: UInt64
    /// Arrays of which every thread writes its own part: where they are among the arguments, and how many values a thread has.
    @usableFromInline let owned: [(place: Int, each: Int)]

    /// - Parameter shaders: They get the same arguments. One may ask for fewer than another, but not for others.
    public init(_ shaders: [Shader]) throws(GPUError) {
        let all = shaders.max { $0.program.fields.count < $1.program.fields.count }?.program.fields ?? []
        var shape = GPUShape(), text = "", written: UInt64 = 0, owned: [(place: Int, each: Int)] = [], isCount = false
        for (i, f) in all.enumerated() {
            for s in shaders where i < s.program.fields.count {
                let g = s.program.fields[i]
                guard g.type == f.type, g.stride == f.stride, g.count == f.count else { throw .badShader("The shaders of one pipeline want different arguments, from number \(i + 1) on.") }
                // One may read what the other changes.
                if g.kind == .writes || (g.kind == .texture && g.type.access.rawValue >= TextureAccess.write.rawValue) { shape.changed |= 1 &<< shape.count; if f.stride > 0 { written |= 1 << UInt64(f.offset >> 3) } }
                if g.kind == .writes, g.each > 0 { owned.append((f.offset, g.each)) }
            }
            for _ in 0..<f.count {
                switch f.kind {
                case .reads, .writes: shape.append(GPUShape.array, stride: f.stride)
                case .texture: shape.append(GPUShape.texture)
                case .value, .sampler, .scene, .functions, .commands, .pipeline: shape.append(f.type.key)
                }
            }
            if isCount { isCount = false; continue }
            isCount = f.stride > 0
            text += (text.isEmpty ? "" : ", ") + Self.name(f)
        }
        self.shape = shape; description = text.isEmpty ? "nothing" : text; writtenWords = written; self.owned = owned
        byteCount = shaders.reduce(0) { max($0, $1.program.argumentBytes) }
    }
    private static func name(_ f: Field) -> String {
        let t = f.type
        if f.stride > 0 {
            let what = t.pointee == ValueType(.uint8) && f.stride > 1 ? "structs of \(f.stride) bytes" : name(t.pointee)
            return "an array of \(what)\(f.kind == .writes ? " to write to" : "")"
        }
        return switch f.kind {
        case .texture: f.count > 1 ? "\(f.count) textures" : "a texture"
        case .sampler: "a sampler"
        case .scene: t.detail == 0 ? "a shape for rays" : "a scene for rays"
        case .functions: "functions"
        case .commands: "a list of commands"
        case .pipeline: t.detail == 0 ? "a pipeline for commands" : "a kernel for commands"
        case .reads, .writes, .value: name(t)
        }
    }
    private static func name(_ t: ValueType) -> String {
        let s = switch t.scalar {
        case .bool: "Bool"; case .int8: "Int8"; case .uint8: "UInt8"; case .int16: "Int16"; case .uint16: "UInt16"; case .int32: "Int32"; case .uint32: "UInt32"
        case .int64: "Int64"; case .uint64: "UInt64"; case .half: "Float16"; case .bfloat: "BFloat16"; case .float: "Float"
        }
        return t.lanes == 1 ? s : "SIMD\(t.lanes)<\(s)>"
    }

    /// Throws if these aren't the arguments that the shaders want.
    @inlinable public func check(_ a: borrowing GPUArguments) throws(GPUError) { if !shape.fits(a.shape) || shape.changesWhatIsLent(a.shape) { throw complaint(a.shape) } }
    @usableFromInline func complaint(_ other: GPUShape) -> GPUError {
        shape.fits(other) ? .badArguments("The shader writes to something that it was only given to read. It wants \(description).") : .badArguments("The shader wants \(description).")
    }
    /// Throws if threads would have no place of their own in an array that each of them writes to.
    @inlinable public func check(_ a: borrowing GPUArguments, threads: Int) throws(GPUError) {
        for o in owned {
            let count = Int(UInt32(truncatingIfNeeded: a.word(at: o.place + 8)))
            if threads * o.each > count { throw .badArguments("\(threads) threads write \(o.each) values each into an array of \(count).") }
        }
    }
}

/// The argument that isn't there.
public struct GPUNothing: GPUValue {
    @inlinable public init() {}
    @inlinable public func append(to arguments: inout GPUArguments) {}
}

extension GPUArray: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(array: self) } }
extension GPUTexture: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(texture: self) } }
extension GPUSampler: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(handle: address, of: Sampler.handleType) } }
extension GPUFunctions: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(handle: address, of: Functions<Given, Result>.handleType) } }
/// Several textures, of which the shader picks by number.
extension Array: GPUValue where Element == GPUTexture { @inlinable public func append(to a: inout GPUArguments) { for t in self { a.append(texture: t) } } }

extension Float: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(value: self) } }
extension Float16: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(value: self) } }
extension UInt32: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(value: self) } }
extension Int32: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(value: self) } }
extension UInt64: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(value: self) } }
extension Int64: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(value: self) } }
extension BFloat16: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(value: self) } }
extension UInt16: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(value: self) } }
extension Int16: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(value: self) } }
extension UInt8: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(value: self) } }
extension Int8: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(value: self) } }
extension SIMD2: GPUValue where Scalar: HostNumber { @inlinable public func append(to a: inout GPUArguments) { a.append(value: self) } }
extension SIMD3: GPUValue where Scalar: HostNumber { @inlinable public func append(to a: inout GPUArguments) { a.append(value: self) } }
extension SIMD4: GPUValue where Scalar: HostNumber { @inlinable public func append(to a: inout GPUArguments) { a.append(value: self) } }
