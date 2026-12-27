// GPU/Memory.swift
// What a GPU knows things by.

/// Where values of a type are in the memory of the GPU.
///
/// Shaders get it as `device T *` or `constant T *`.
public struct GPUPointer<Pointee>: RawRepresentable, Hashable, BitwiseCopyable, Sendable {
    public var rawValue: UInt64
    @inlinable public init(rawValue: UInt64) { self.rawValue = rawValue }
    /// Points nowhere.
    @inlinable public static var null: Self { Self(rawValue: 0) }

    @inlinable public static func + (a: Self, count: Int) -> Self { Self(rawValue: a.rawValue &+ UInt64(bitPattern: Int64(count &* MemoryLayout<Pointee>.stride))) }
    /// The same place, for a shader that reads something else there.
    @inlinable public func bound<T>(to type: T.Type) -> GPUPointer<T> { GPUPointer<T>(rawValue: rawValue) }
}

/// Values in memory that both the program and the GPU see, or some of them.
///
/// It is a handle, as light as a number: copies stand for the same memory, until the device releases it.
public struct GPUArray<Element>: Hashable, BitwiseCopyable, Sendable {
    public let id: UInt32
    /// Where in the memory with this number it starts, in bytes.
    public let byteOffset: Int
    public let pointer: GPUPointer<Element>
    public let count: Int

    /// Devices make them.
    @inlinable public init(id: UInt32, byteOffset: Int = 0, pointer: GPUPointer<Element>, count: Int) { self.id = id; self.byteOffset = byteOffset; self.pointer = pointer; self.count = count }

    @inlinable public var byteCount: Int { count &* MemoryLayout<Element>.stride }
    @inlinable public var indices: Range<Int> { 0..<count }
    /// A part of it.
    @inlinable public subscript(_ range: some RangeExpression<Int>) -> Self {
        let r = range.relative(to: 0..<count)
        precondition(r.lowerBound >= 0 && r.upperBound <= count, "outside of the array")
        return Self(id: id, byteOffset: byteOffset &+ r.lowerBound &* MemoryLayout<Element>.stride, pointer: pointer + r.lowerBound, count: r.count)
    }
    /// The same memory, as values of another type. What is left over at the end is left out.
    @inlinable public func bound<T>(to type: T.Type) -> GPUArray<T> {
        GPUArray<T>(id: id, byteOffset: byteOffset, pointer: pointer.bound(to: T.self), count: byteCount / MemoryLayout<T>.stride)
    }
}

/// A picture that shaders read or write, or draws go to.
public struct GPUTexture: Hashable, BitwiseCopyable, Sendable {
    public let id: UInt32
    /// What shaders know it by, or 0 if this device can't tell.
    public let address: UInt64
    /// Devices make them.
    @inlinable public init(id: UInt32, address: UInt64) { self.id = id; self.address = address }
    /// No texture, for a place that a shader doesn't look at.
    @inlinable public static var none: Self { Self(id: .max, address: 0) }
}

public enum GPUPixelFormat: UInt8, Sendable {
    case rgba8, bgra8, r8, rgba16Float, r16, rg8, r32Float

    public var bytesPerPixel: Int {
        switch self { case .r8: 1; case .r16, .rg8: 2; case .rgba8, .bgra8, .r32Float: 4; case .rgba16Float: 8 }
    }
}

/// A point in the work of the GPU. When it gets there, all that was submitted up to then is done.
public struct GPUTicket: Comparable, Hashable, BitwiseCopyable, Sendable {
    public let value: UInt64
    @inlinable public init(value: UInt64) { self.value = value }
    @inlinable public static func < (a: GPUTicket, b: GPUTicket) -> Bool { a.value < b.value }
}

public enum GPUError: Error, Equatable, Sendable {
    /// There is no GPU to work with.
    case unavailable
    case outOfMemory
    /// The source doesn't compile, or has no function with that name. It says why.
    case badShader(String)
    /// The arguments aren't what the shader has declared. It says what it wants.
    case badArguments(String)
    /// A handle that isn't of this device or was released, or a range outside of it.
    case badHandle
    /// The GPU gave up on the work.
    case failed
}
