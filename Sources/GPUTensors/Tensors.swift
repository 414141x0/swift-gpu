// GPUTensors/Tensors.swift
// Arrays with several indices, for shaders that ask for a `Tensor`. A tensor is an array, a shape and distances, so that rows, parts and turned matrices need no copy.

public import GPU
public import ShaderTensors
public import Shaders

/// Numbers with `rank` indices in the memory of a GPU. It is a handle, as light as a few numbers.
///
///     let m = try gpu.makeTensor(of: Float16.self, 1024, 4096)
///     m[17]                       // a row, with one index less
///     m.part(0, 0..<512)          // the upper half
///     try await gpu.run(scale(count: m, from: m, to: twice, factor: 2))
@frozen public struct GPUTensor<Element: HostNumber, let rank: Int>: BitwiseCopyable, Sendable {
    /// The numbers, from the first to the last that belongs to it.
    public let array: GPUArray<Element>
    /// How many there are of each index, and how far one is from the next in memory. In a row they lie without gaps.
    public let shape: InlineArray<rank, Int>, strides: InlineArray<rank, Int>

    @inlinable init(array: GPUArray<Element>, shape: InlineArray<rank, Int>, strides: InlineArray<rank, Int>) { self.array = array; self.shape = shape; self.strides = strides }
    /// An array as a tensor, row after row.
    public init(_ array: GPUArray<Element>, shape: InlineArray<rank, Int>) {
        var strides = InlineArray<rank, Int>(repeating: 1), count = 1
        for i in (0..<rank).reversed() { precondition(shape[i] >= 0, "there can't be fewer than none"); strides[i] = count; count *= shape[i] }
        precondition(count <= array.count, "the array is too small")
        self.init(array: array[..<count], shape: shape, strides: strides)
    }
    /// Some of the numbers of an array, such as those of a picture whose rows have something else between them.
    /// - Parameter strides: How many numbers one is from the next. In a row they lie without gaps, so the last one is 1.
    public init(_ array: GPUArray<Element>, shape: InlineArray<rank, Int>, strides: InlineArray<rank, Int>) {
        precondition(rank > 0 && strides[rank - 1] == 1, "the numbers of a row have no gaps")
        for i in 0..<rank { precondition(shape[i] >= 0 && strides[i] >= 0, "there can't be fewer than none") }
        self = GPUTensor(array: array, shape: shape, strides: strides).view(from: 0, shape, strides)
    }
    public var count: Int { var n = 1; for i in 0..<rank { n *= shape[i] }; return n }
    /// Whether it has all numbers from its first to its last.
    public var isWhole: Bool { array.count == count }

    /// Those of one index that are in `range`.
    public func part(_ index: Int, _ range: Range<Int>) -> Self {
        precondition(range.lowerBound >= 0 && range.upperBound <= shape[index], "outside of the tensor")
        var s = shape
        s[index] = range.count
        return view(from: range.lowerBound * strides[index], s, strides)
    }
    /// With its indices in another order. The last one stays the last, as the numbers of a row have no gaps.
    public func ordered(_ order: InlineArray<rank, Int>) -> Self {
        precondition(order[rank - 1] == rank - 1, "the last index stays the last")
        var s = shape, d = strides, seen = 0
        for i in 0..<rank { precondition(order[i] >= 0 && order[i] < rank, "there is no index \(order[i])"); s[i] = shape[order[i]]; d[i] = strides[order[i]]; seen |= 1 << order[i] }
        precondition(seen == 1 << rank - 1, "each index has its place")
        return Self(array: array, shape: s, strides: d)
    }
    func view<let r: Int>(from start: Int, _ shape: InlineArray<r, Int>, _ strides: InlineArray<r, Int>) -> GPUTensor<Element, r> {
        var last = 0, isEmpty = false
        for i in 0..<r { if shape[i] == 0 { isEmpty = true }; last += (shape[i] - 1) * strides[i] }
        return GPUTensor<Element, r>(array: isEmpty ? array[0..<0] : array[start...(start + last)], shape: shape, strides: strides)
    }
    /// The same numbers with other indices. It has to be whole.
    public func shaped<let r: Int>(_ shape: InlineArray<r, Int>) -> GPUTensor<Element, r> {
        precondition(isWhole, "only a tensor without gaps can be given another shape")
        let t = GPUTensor<Element, r>(array, shape: shape)
        precondition(t.count == count, "there have to be as many numbers")
        return t
    }
}
extension GPUTensor {
    fileprivate func less<let r: Int>(_ i: Int) -> GPUTensor<Element, r> {
        precondition(i >= 0 && i < shape[0], "outside of the tensor")
        var s = InlineArray<r, Int>(repeating: 0), d = s
        for k in 0..<r { s[k] = shape[k + 1]; d[k] = strides[k + 1] }
        return view(from: i * strides[0], s, d)
    }
}
extension GPUTensor where rank == 2 { public subscript(i: Int) -> GPUTensor<Element, 1> { less(i) } }
extension GPUTensor where rank == 3 { public subscript(i: Int) -> GPUTensor<Element, 2> { less(i) } }
extension GPUTensor where rank == 4 { public subscript(i: Int) -> GPUTensor<Element, 3> { less(i) } }

/// The memory, how many there are of each index, and the distances of all but the last.
extension GPUTensor: GPUValue {
    @inlinable public func append(to a: inout GPUArguments) {
        a.append(array)
        for i in 0..<rank { a.append(UInt32(truncatingIfNeeded: shape[i])) }
        for i in 0..<(rank &- 1) { a.append(UInt32(truncatingIfNeeded: strides[i])) }
    }
}
/// A thread for each number: the last index goes along the first direction of the threads, as an `OwnTensor` has it.
extension GPUTensor: GPUTimes {
    public var times: GPUCount {
        precondition(rank <= 3, "threads have three directions")
        var n = SIMD3(1, 1, 1)
        for i in 0..<rank { n[rank - 1 - i] = shape[i] }
        return .exactly(n)
    }
}
extension TensorOf: GPUArgument { public typealias Given = GPUTensor<T, rank> }

extension GPUDevice {
    /// What is in it is left from before.
    public func makeTensor<T: HostNumber, let rank: Int>(of type: T.Type, _ shape: InlineArray<rank, Int>) throws(GPUError) -> GPUTensor<T, rank> {
        var n = 1
        for i in 0..<rank { let (m, isTooLarge) = n.multipliedReportingOverflow(by: shape[i]); if isTooLarge || shape[i] < 0 { throw .outOfMemory }; n = m }
        return GPUTensor(try makeArray(of: type, count: n), shape: shape)
    }
    public func makeTensor<T: HostNumber & ConvertibleToBytes, let rank: Int>(_ values: Span<T>, _ shape: InlineArray<rank, Int>) throws(GPUError) -> GPUTensor<T, rank> {
        let t = try makeTensor(of: T.self, shape)
        guard values.count == t.count else { release(t); throw .badArguments("\(values.count) numbers for a tensor of \(t.count)") }
        try write(values, to: t.array)
        return t
    }
    public func makeTensor<T: HostNumber & ConvertibleToBytes, let rank: Int>(_ values: [T], _ shape: InlineArray<rank, Int>) throws(GPUError) -> GPUTensor<T, rank> { try makeTensor(values.span, shape) }
    // For generic code, and for numbers that only the GPU knows, one after the other.
    @_disfavoredOverload public func makeTensor<T: HostNumber, let rank: Int>(_ values: Span<T>, _ shape: InlineArray<rank, Int>) throws(GPUError) -> GPUTensor<T, rank> {
        let t = try makeTensor(of: T.self, shape)
        guard values.count == t.count else { release(t); throw .badArguments("\(values.count) numbers for a tensor of \(t.count)") }
        try write(values, to: t.array)
        return t
    }
    @_disfavoredOverload public func makeTensor<T: HostNumber, let rank: Int>(_ values: [T], _ shape: InlineArray<rank, Int>) throws(GPUError) -> GPUTensor<T, rank> { try makeTensor(values.span, shape) }
    public func release<T: HostNumber, let rank: Int>(_ t: GPUTensor<T, rank>) { release(t.array) }
}

/// A tensor that is given back when nobody has it any more. See ``GPUUniqueArray``.
public struct GPUUniqueTensor<Element: HostNumber, let rank: Int, Device: GPUDevice>: ~Copyable {
    @usableFromInline let device: Device
    // Swift 6.4.2 crashes if something that borrows is made from this in a closure and there is an `InlineArray` in here, such as the shape. So it is behind a box.
    private let box: UniqueBox<GPUTensor<Element, rank>>
    public var tensor: GPUTensor<Element, rank> { box.value }
    public init(_ shape: InlineArray<rank, Int>, on device: Device) throws(GPUError) { self.init(try device.makeTensor(of: Element.self, shape), of: device) }
    public init(_ tensor: GPUTensor<Element, rank>, of device: Device) { box = UniqueBox(tensor); self.device = device }
    deinit { device.release(tensor) }
}
extension GPUUniqueTensor where Element: ConvertibleFromBytes & ConvertibleToBytes {
    /// A copy of all of its numbers, row after row. Waits until the GPU has nothing left to do.
    public borrowing func values() throws(GPUError) -> [Element] { device.waitUntilIdle(); return try device.withContents(of: tensor.array) { s in s.indices.map { s[$0] } } }
}
extension GPUUniqueTensor {
    @_disfavoredOverload public borrowing func values() throws(GPUError) -> [Element] { device.waitUntilIdle(); return try device.values(of: tensor.array) }
}
extension GPUAccess {
    public mutating func reads<T: HostNumber, let rank: Int, D: GPUDevice>(_ t: borrowing GPUUniqueTensor<T, rank, D>) { reads(t.tensor) }
    public mutating func writes<T: HostNumber, let rank: Int, D: GPUDevice>(_ t: inout GPUUniqueTensor<T, rank, D>) { writes(t.tensor) }
    public mutating func reads<T: HostNumber, let rank: Int>(_ t: GPUTensor<T, rank>) { use(t, of: t.array, writes: false) }
    public mutating func writes<T: HostNumber, let rank: Int>(_ t: GPUTensor<T, rank>) { use(t, of: t.array, writes: true) }
}
extension GPUWork {
    /// Room for what one job leaves for the next, as a tensor: see ``GPU/GPUWork/scratch(of:count:)``.
    public mutating func scratch<T: HostNumber, let rank: Int>(of type: T.Type = T.self, _ shape: InlineArray<rank, Int>) throws(GPUError) -> GPUTensor<T, rank> {
        var n = 1
        for i in 0..<rank { let (m, isTooLarge) = n.multipliedReportingOverflow(by: shape[i]); if isTooLarge || shape[i] < 0 { throw .outOfMemory }; n = m }
        return GPUTensor(try scratch(of: type, count: n), shape: shape)
    }
    /// Says that no job that is still to come needs this room: see ``GPU/GPUWork/giveBack(_:)``.
    public mutating func giveBack<T: HostNumber, let rank: Int>(_ t: GPUTensor<T, rank>) { giveBack(t.array) }
    /// How much a tensor changes, as far as the work has come: see ``GPU/GPUWork/following(_:_:)``. Nil if it doesn't.
    public func direction<T: HostNumber, let rank: Int>(of t: GPUTensor<T, rank>) -> GPUTensor<T, rank>? { direction(of: t.array).map { GPUTensor(array: $0, shape: t.shape, strides: t.strides) } }
}
extension GPUDirections {
    /// Says that `changes` has what the values of a tensor change by. They lie in memory as those do.
    public mutating func put<T: HostNumber, let rank: Int>(_ changes: GPUTensor<T, rank>, for t: GPUTensor<T, rank>) {
        for i in 0..<rank { precondition(changes.shape[i] == t.shape[i] && changes.strides[i] == t.strides[i], "the changes don't lie as the values do") }
        put(changes.array, for: t.array)
    }
}
extension GPUThread {
    public mutating func reads<T: HostNumber, let rank: Int, D: GPUDevice>(_ t: borrowing GPUUniqueTensor<T, rank, D>) -> Tensor<T, rank> { reads(t.tensor) }
    /// What each thread writes at its own place, if there is one for each number: see ``GPUTensor/times``.
    public mutating func writes<T: HostNumber, let rank: Int, D: GPUDevice>(_ t: inout GPUUniqueTensor<T, rank, D>) -> OwnTensor<T, rank> { writes(t.tensor) }
    /// What all threads read and write anywhere.
    public mutating func shares<T: HostNumber, let rank: Int, D: GPUDevice>(_ t: inout GPUUniqueTensor<T, rank, D>) -> MutableTensor<T, rank> { shares(t.tensor) }
    public mutating func reads<T: HostNumber, let rank: Int>(_ t: GPUTensor<T, rank>) -> Tensor<T, rank> { use(t, of: t.array, writes: false) }
    public mutating func writes<T: HostNumber, let rank: Int>(_ t: GPUTensor<T, rank>) -> OwnTensor<T, rank> { use(t, of: t.array, writes: true) }
    public mutating func shares<T: HostNumber, let rank: Int>(_ t: GPUTensor<T, rank>) -> MutableTensor<T, rank> { use(t, of: t.array, writes: true) }
}
