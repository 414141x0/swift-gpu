// GPU/Memory.swift
// What a GPU knows things by.

public import Shaders

/// Where values of a type are in the memory of the GPU. Shaders only get whole arrays, which know how much is in them.
public struct GPUPointer<Pointee>: RawRepresentable, Hashable, BitwiseCopyable, Sendable {
    public var rawValue: UInt64
    @inlinable public init(rawValue: UInt64) { self.rawValue = rawValue }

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
    /// Where it is, to be kept in another array or in a struct. A shader that finds it there reads it as it would read an argument, and never leaves it.
    @inlinable public var stored: StoredArray<Element> { StoredArray(address: count == 0 ? 0 : pointer.rawValue, count: UInt32(truncatingIfNeeded: min(count, Int(UInt32.max)))) }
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

/// A line in which work waits for the GPU. What is in one is done in order; what is in different ones can be done at the same time.
public struct GPUQueue: Hashable, BitwiseCopyable, Sendable {
    public let id: UInt8
    @inlinable public init(id: UInt8) { self.id = id }
    /// The one that is always there.
    @inlinable public static var first: Self { Self(id: 0) }
}
/// A point in the work of the GPU. When it gets there, all that was submitted to this queue up to then is done.
public struct GPUTicket: Hashable, BitwiseCopyable, Sendable {
    public let queue: GPUQueue, value: UInt64
    @inlinable public init(queue: GPUQueue = .first, value: UInt64) { self.queue = queue; self.value = value }
}

public enum GPUError: Error, Equatable, Sendable {
    /// There is no GPU to work with.
    case unavailable
    case outOfMemory
    /// The GPU can't do this. It says why.
    case badShader(String)
    /// The arguments aren't what the shader has asked for. It says what it wants.
    case badArguments(String)
    /// A handle that isn't of this device or was released, or a range outside of it.
    case badHandle
    /// The GPU gave up on the work.
    case failed
    /// A shader was given an index that there isn't. Shaders only tell if the device was made for that, with `reportsMistakes: true`.
    case badIndex(String)
}
extension GPUError {
    /// What a shader has told of an index that there isn't.
    /// - Parameter array: Which of its arrays, counted from 1, or 0 for memory of its own.
    public static func badIndex(_ shader: String, wants index: UInt32, of array: UInt32, count: UInt32, _ signature: GPUSignature) -> GPUError {
        .badIndex("\(shader) wanted number \(index) of \(array == 0 ? "a room" : "array \(array)"), which has \(count). It gets \(signature.description).")
    }
}
