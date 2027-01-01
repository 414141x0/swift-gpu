// GPU/Scan.swift
// Running totals, and which of many things are wanted: what most work that can't be split up by itself is made of.

public import Shaders

/// How two values become one. It has to be the same however the values are put together: (a, b), c or a, (b, c). But a, b may be something else than b, a.
///
///     let largest = GPUMonoid<uint>(identity: 0) { max($0, $1) }
public struct GPUMonoid<Value: StoredValue>: Sendable {
    /// The value that changes nothing.
    public var identity: Value
    public var combine: @Sendable (Value, Value) -> Value
    public init(identity: Value, combine: @escaping @Sendable (Value, Value) -> Value) { self.identity = identity; self.combine = combine }
}
extension GPUMonoid where Value: NumberValue { public static var sum: Self { Self(identity: Value()) { $0 + $1 } } }
extension GPUMonoid where Value == uint {
    public static var min: Self { Self(identity: uint(UInt32.max)) { Shaders.min($0, $1) } }
    public static var max: Self { Self(identity: 0) { Shaders.max($0, $1) } }
}

/// Running totals of an array: for each value, that of all before it.
///
///     let sums = try GPUScanPipeline(device: gpu, monoid: GPUMonoid<uint>.sum)
///     try sums.scan(input: lengths, output: starts, count: n)
///
/// Each group of 256 threads looks at 1,024 values, so a million take three jobs. That is as fast as one core of the CPU: use it for more, or for
/// what is with the GPU anyway.
public struct GPUScanPipeline<Device: GPUDevice, Value: StoredValue> {
    public typealias Element = Value.Host
    static var group: Int { 1024 }
    public let device: Device
    private let within: GPUKernel, across: GPUKernel

    public init(device: Device, monoid: GPUMonoid<Value>) throws(GPUError) { try self.init(device: device, monoid: monoid) { $0 } }
    /// - Parameter value: What to count for a value.
    init(device: Device, monoid: GPUMonoid<Value>, value: @escaping @Sendable (Value) -> Value) throws(GPUError) {
        self.device = device
        within = try device.makeKernel(Self.within(monoid, value)); across = try device.makeKernel(Self.across(monoid))
    }

    /// Takes down the jobs, between others of the same submission.
    /// - Parameters:
    ///   - output: May be the same array.
    ///   - exclusive: Whether a value doesn't count for its own total.
    public func recordScan(into c: inout Device.Commands, input: GPUArray<Element>, output: GPUArray<Element>, count n: Int, exclusive: Bool = true) throws(GPUError) {
        guard n <= input.count, n <= output.count, n <= Int(UInt32.max) - Self.group else { throw .badHandle }
        if n > 0 { try record(&c, input[..<n], output[..<n], exclusive, isFirst: true) }
    }
    private func record(_ c: inout Device.Commands, _ input: GPUArray<Element>, _ output: GPUArray<Element>, _ exclusive: Bool, isFirst: Bool) throws(GPUError) {
        let groups = (input.count + Self.group - 1) / Self.group, totals = try device.makeArray(of: Element.self, count: groups)
        defer { device.release(totals) }
        try c.run(within, count: groups * 256, input, output, totals, UInt32(exclusive ? 1 : 0), UInt32(isFirst ? 1 : 0))
        if groups == 1 { return }
        // Each group is one value now. What all before it have is added to those in it.
        try record(&c, totals, totals, true, isFirst: false)
        try c.run(across, count: groups * 256, output, totals)
    }
    /// The same as a submission of its own, for which it waits.
    public func scan(input: GPUArray<Element>, output: GPUArray<Element>, count n: Int, exclusive: Bool = true) throws(GPUError) {
        try device.wait(for: try device.submit { c throws(GPUError) in try recordScan(into: &c, input: input, output: output, count: n, exclusive: exclusive) })
    }

    /// Four values for each of 256 threads. They add up their own, then all of them as a tree, up and down again.
    private static func within(_ m: GPUMonoid<Value>, _ value: @escaping @Sendable (Value) -> Value) -> Shader {
        .kernel("scan_within", group: 256) { p in
            let from = p.reads(Value.self), to = p.shares(Value.self), totals = p.shares(Value.self), isExclusive = p.value(uint.self) != 0, isFirst = p.value(uint.self) != 0
            let me = p.indexInGroup, start = p.group.x * 1024 + me * 4, tree = groupRoom(Value.self, count: 256)
            @Local var sum = m.identity
            var sums: [Value] = []
            for i in 0..<4 {
                If(start + uint(i) < from.count) { let x = from[start + uint(i)]; sum = m.combine(sum, select(isFirst, value(x), x)) }
                sums.append(sum)
            }
            tree[me] = sum
            barrier()
            func meet(_ i: uint, _ step: Int) { If(i < 256) { tree[i] = m.combine(tree[i - uint(step)], tree[i]) }; barrier() }
            for bit in 0..<8 { let step = 1 << bit; meet((me + 1) * uint(step * 2) - 1, step) }
            for bit in (0..<7).reversed() { let step = 1 << bit; meet((me * 2 + 3) * uint(step) - 1, step) }
            If(me == 255) { totals[p.group.x] = tree[255] }
            @Local var before = m.identity
            If(me > 0) { before = tree[me - 1] }
            for i in 0..<4 {
                If(start + uint(i) < from.count) {
                    let without = i == 0 ? before : m.combine(before, sums[i - 1])
                    to[start + uint(i)] = select(isExclusive, without, m.combine(before, sums[i]))
                }
            }
        }
    }
    private static func across(_ m: GPUMonoid<Value>) -> Shader {
        .kernel("scan_across", group: 256) { p in
            let to = p.shares(Value.self), starts = p.reads(Value.self), group = p.group.x, first = group * 1024 + p.indexInGroup * 4
            If(group > 0) {
                let before = starts[group]
                For(first..<min(first + 4, to.count)) { i in to[i] = m.combine(before, to[i]) }
            }
        }
    }
}

/// The places of all that are wanted, one after the other.
///
///     let found = try GPUCompactPipeline(device: gpu).compactIndices(flags: isVisible, count: n)
public struct GPUCompactPipeline<Device: GPUDevice> {
    public let device: Device
    private let count: GPUScanPipeline<Device, uint>, total: GPUKernel, scatter: GPUKernel

    public init(device: Device) throws(GPUError) {
        self.device = device
        // Any number but 0 counts once.
        count = try GPUScanPipeline(device: device, monoid: .sum) { uint($0 != 0) }
        total = try device.makeKernel(.kernel("compact_total") { p in
            let flags = p.reads(uint.self), offsets = p.reads(uint.self), total = p.writes(uint.self), last = offsets.count - 1
            total[p.own] = select(offsets.count == 0, 0, offsets[last] + uint(flags[last] != 0))
        })
        scatter = try device.makeKernel(.kernel("compact_scatter") { p in
            let flags = p.reads(uint.self), offsets = p.reads(uint.self), found = p.shares(uint.self), i = p.index
            If(flags[i] != 0) { found[offsets[i]] = i }
        })
    }

    /// Where `flags` isn't 0, in order. Release the array when you are done.
    public func compactIndices(flags: GPUArray<UInt32>, count n: Int) throws(GPUError) -> GPUArray<UInt32> {
        let offsets = try device.makeArray(of: UInt32.self, count: n), found = try device.makeArray(of: UInt32.self, count: n), total = try device.makeArray(of: UInt32.self, count: 1)
        defer { device.release(offsets); device.release(total) }
        if n == 0 { return found }
        try device.wait(for: try device.submit { c throws(GPUError) in
            try recordScanAndTotal(into: &c, flags: flags, offsets: offsets, totalOut: total, count: n)
            try recordScatter(into: &c, flags: flags, offsets: offsets, outIndices: found, count: n)
        })
        return found[..<Int(try device.values(of: total)[0])]
    }

    // The two halves, for a submission that goes on with what it found.
    /// How many are wanted before each, and in all.
    public func recordScanAndTotal(into c: inout Device.Commands, flags: GPUArray<UInt32>, offsets: GPUArray<UInt32>, totalOut: GPUArray<UInt32>, count n: Int) throws(GPUError) {
        try count.recordScan(into: &c, input: flags, output: offsets, count: n)
        try c.run(total, count: 1, flags[..<n], offsets[..<n], totalOut)
    }
    /// - Parameter outIndices: With room for as many as there are.
    public func recordScatter(into c: inout Device.Commands, flags: GPUArray<UInt32>, offsets: GPUArray<UInt32>, outIndices: GPUArray<UInt32>, count n: Int) throws(GPUError) {
        try c.run(scatter, count: n, flags, offsets, outIndices)
    }
}
