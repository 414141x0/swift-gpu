// GPU/Written.swift
// Jobs that are written down where they are needed: what the program gives and what the threads do with it, in one place.

public import Shaders

/// One of the threads of a job, and what they all get.
///
/// What it is given is the real thing, and what it gives back is what the shader sees of it:
///
///     try work.run(count: n) { t in
///         let a = t.reads(numbers), b = t.writes(&twice)      // arrays of the program, and the same in the shader
///         b[t.own] = a[t.index] * 2
///     }
public struct GPUThread: ~Copyable {
    @usableFromInline var access = GPUAccess()
    /// What a thread knows about itself, for functions that want all of it.
    public let inputs: KernelInputs
    @inlinable init(_ inputs: KernelInputs) { self.inputs = inputs }

    /// The place that only this thread writes to, and where it is in the grid of all.
    public var own: Own { inputs.own }
    public var index: uint { inputs.index }
    public var position: uint3 { inputs.position }
    /// How many threads there are in each direction.
    public var size: uint3 { inputs.size }
    /// Which group it is in, where it is in there, and how large groups are.
    public var group: uint3 { inputs.group }
    public var indexInGroup: uint { inputs.indexInGroup }
    public var positionInGroup: uint3 { inputs.positionInGroup }
    public var groupSize: uint3 { inputs.groupSize }

    /// A number of the program. It may be another one each time, without another shader.
    public mutating func value<T: GPUValue & HostNumber>(_ x: T) -> Value<T> { access.value(x); return inputs.value() }
    public mutating func value<V: GPUValue & HostVector>(_ x: V) -> Vector<V> { access.value(x); return inputs.value() }
    /// Anything else that a shader can ask for.
    /// - Parameter type: What it is there.
    public mutating func value<A: GPUArgument>(_ x: A.Given, as type: A.Type = A.self) -> A { access.value(x); return inputs.next() }

    public mutating func reads<T, D: GPUDevice>(_ a: borrowing GPUUniqueArray<T, D>) -> Reads<T> { reads(a.array) }
    /// What each thread writes at its own place.
    public mutating func writes<T, D: GPUDevice>(_ a: inout GPUUniqueArray<T, D>) -> Writes<T> { writes(a.array) }
    /// What all threads read and write anywhere.
    public mutating func shares<T, D: GPUDevice>(_ a: inout GPUUniqueArray<T, D>) -> Shares<T> { shares(a.array) }
    public mutating func reads<D: GPUDevice, T: HostNumber>(_ t: borrowing GPUUniqueTexture<D>, as type: T.Type = Float16.self) -> Texture<T> { reads(t.texture, as: type) }
    public mutating func writes<D: GPUDevice, T: HostNumber>(_ t: inout GPUUniqueTexture<D>, as type: T.Type = Float16.self) -> Canvas<T> { writes(t.texture, as: type) }

    /// The same with handles, which nobody keeps from being used elsewhere.
    public mutating func reads<T>(_ a: GPUArray<T>) -> Reads<T> { access.reads(a); return inputs.next() }
    public mutating func writes<T>(_ a: GPUArray<T>) -> Writes<T> { access.writes(a); return inputs.next() }
    public mutating func shares<T>(_ a: GPUArray<T>) -> Shares<T> { access.writes(a); return inputs.next() }
    public mutating func reads<T: HostNumber>(_ t: GPUTexture, as type: T.Type = Float16.self) -> Texture<T> { access.reads(t); return inputs.next() }
    public mutating func writes<T: HostNumber>(_ t: GPUTexture, as type: T.Type = Float16.self) -> Canvas<T> { access.writes(t); return inputs.next() }
    /// Something that has more to it than the array in which it is.
    /// - Parameters:
    ///   - type: What it is in the shader.
    ///   - writes: Whether it is changed. If several threads read what others write, see to it that they don't do so at the same time.
    public mutating func use<A: GPUArgument, T>(_ x: A.Given, as type: A.Type = A.self, of a: GPUArray<T>, writes: Bool) -> A { access.use(x, of: a, writes: writes); return inputs.next() }
}

extension GPUThread {
    /// Writes a job down that nobody will do, to find out what it is going to ask for.
    public static func rehearse(group: Int = 0, _ body: (inout GPUThread) -> Void) {
        _ = Shader.kernel("rehearsal", group: group, tells: false) { inputs in var t = GPUThread(inputs); body(&t) }
    }
}
extension GPUWork {
    /// A job that is written down right where it is given.
    ///
    /// The body runs here, once, and says what each thread does. That takes some microseconds; the kernel is made only if none was made of the same shader before, which takes some
    /// milliseconds. Numbers of the program that the body uses are a part of the shader, and other numbers make another one, which can be wanted: it is made for them alone. What is
    /// different each time goes through `value`.
    /// - Parameters:
    ///   - count: How often it is done: `n`, `SIMD2(width, height)`, or whatever has a shape.
    ///   - group: How many threads run together and share memory, for jobs that count on it. All groups are whole then.
    ///   - name: What mistakes are told with.
    public mutating func run(count: some GPUTimes, group: Int = 0, precise: Bool = false, named name: String = "job", _ body: (inout GPUThread) -> Void) throws(GPUError) {
        try run(job(count: count, group: group, precise: precise, named: name, body))
    }
    /// The same, to be done later or several times.
    public func job(count: some GPUTimes, group: Int = 0, precise: Bool = false, named name: String = "job", _ body: (inout GPUThread) -> Void) throws(GPUError) -> GPUOwnedJob {
        var access = GPUAccess()
        let shader = Shader.kernel(name, group: group, precise: precise, tells: commands.tellsMistakes) { inputs in
            var t = GPUThread(inputs)
            body(&t)
            access = t.access
        }
        return GPUOwnedJob(try commands.kernel(of: shader), count: count.times, access)
    }
}
