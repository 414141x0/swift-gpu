// GPU/Scan.swift
// Running totals, and which of many things are wanted: what most work that can't be split up by itself is made of.

/// How two values become one, in the language of the shaders. It has to be the same however the values are put together: (a, b), c or a, (b, c).
/// But a, b may be something else than b, a.
///
///     let largest = GPUMonoid("uint", identity: "0", combine: "return max(a, b);")
public struct GPUMonoid: Hashable, Sendable {
    /// The type of the values, and what has to be declared for it. It must be laid out like the Swift type of the arrays.
    public var type: String, declarations: String
    /// The value that changes nothing.
    public var identity: String
    /// The body of a function of `a` and `b`.
    public var combine: String

    public init(_ type: String, declarations: String = "", identity: String, combine: String) {
        self.type = type; self.declarations = declarations; self.identity = identity; self.combine = combine
    }
    public static let sumUInt32 = GPUMonoid("uint", identity: "0", combine: "return a + b;"), sumInt32 = GPUMonoid("int", identity: "0", combine: "return a + b;")
    public static let minUInt32 = GPUMonoid("uint", identity: "0xFFFFFFFF", combine: "return min(a, b);"), maxUInt32 = GPUMonoid("uint", identity: "0", combine: "return max(a, b);")
}

/// Running totals of an array: for each value, that of all before it.
///
///     let sums = try GPUScanPipeline(device: gpu, monoid: .sumUInt32)
///     try sums.scan(input: lengths, output: starts, count: n)
///
/// Each group of 256 threads looks at 1,024 values, so a million take three jobs. That is as fast as one core of the CPU: use it for more, or for
/// what is with the GPU anyway.
public struct GPUScanPipeline<Device: GPUDevice> {
    static var group: Int { 1024 }
    public let device: Device, monoid: GPUMonoid
    private let within: GPUKernel, across: GPUKernel

    public init(device: Device, monoid: GPUMonoid) throws(GPUError) { try self.init(device: device, monoid: monoid, value: "x") }
    /// - Parameter value: What to count for `x`.
    init(device: Device, monoid: GPUMonoid, value: String) throws(GPUError) {
        self.device = device; self.monoid = monoid
        let source = Self.source(monoid, value)
        within = try device.makeKernel(source: source, function: "scan_within"); across = try device.makeKernel(source: source, function: "scan_across")
    }

    /// Takes down the jobs, between others of the same submission.
    /// - Parameters:
    ///   - output: May be the same array.
    ///   - exclusive: Whether a value doesn't count for its own total.
    public func recordScan<T>(into c: inout Device.Commands, input: GPUArray<T>, output: GPUArray<T>, count n: Int, exclusive: Bool = true) throws(GPUError) {
        guard n <= input.count, n <= output.count, n <= Int(UInt32.max) - Self.group else { throw .badHandle }
        try record(&c, input, output, n, [exclusive ? .isExclusive : [], .isFirst])
    }
    private struct Options: OptionSet { let rawValue: UInt32; static var isExclusive: Self { Self(rawValue: 1) }; static var isFirst: Self { Self(rawValue: 2) } }
    private func record<T>(_ c: inout Device.Commands, _ input: GPUArray<T>, _ output: GPUArray<T>, _ n: Int, _ options: Options) throws(GPUError) {
        if n <= 0 { return }
        let groups = (n + Self.group - 1) / Self.group, totals = try device.makeArray(of: T.self, count: groups)
        defer { device.release(totals) }
        try c.run(GPUJob(within, count: groups * 256, groupSize: 256, GPUArguments(input, output, totals, UInt32(n), options.rawValue)))
        if groups == 1 { return }
        // Each group is one value now. What all before it have is added to those in it.
        try record(&c, totals, totals, groups, .isExclusive)
        try c.run(GPUJob(across, count: groups * 256, groupSize: 256, GPUArguments(output, totals, UInt32(n))))
    }
    /// The same as a submission of its own, for which it waits.
    public func scan<T>(input: GPUArray<T>, output: GPUArray<T>, count n: Int, exclusive: Bool = true) throws(GPUError) {
        try device.wait(for: try device.submit { c throws(GPUError) in try recordScan(into: &c, input: input, output: output, count: n, exclusive: exclusive) })
    }

    private static func source(_ m: GPUMonoid, _ value: String) -> String {
        """
        #include <metal_stdlib>
        using namespace metal;
        \(m.declarations)
        typedef \(m.type) T;
        static inline T combined(T a, T b) { \(m.combine) }

        struct Within { const device T* from; device T* to; device T* totals; uint count, options; };
        // Four values for each of 256 threads. They add up their own, then all of them as a tree, up and down again.
        kernel void scan_within(constant Within& a [[buffer(0)]], uint me [[thread_position_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
            threadgroup T tree[256];
            uint start = group * 1024 + me * 4;
            T sums[4], sum = \(m.identity);
            for (uint i = 0; i < 4; i++) {
                if (start + i < a.count) { T x = a.from[start + i]; if (a.options & 2) x = \(value); sum = combined(sum, x); }
                sums[i] = sum;
            }
            tree[me] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint step = 1; step < 256; step *= 2) {
                uint i = (me + 1) * step * 2 - 1;
                if (i < 256) tree[i] = combined(tree[i - step], tree[i]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint step = 64; step > 0; step /= 2) {
                uint i = (me * 2 + 3) * step - 1;
                if (i < 256) tree[i] = combined(tree[i - step], tree[i]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (me == 255) a.totals[group] = tree[255];
            T before = \(m.identity);
            if (me > 0) before = tree[me - 1];
            for (uint i = 0; i < 4 && start + i < a.count; i++)
                a.to[start + i] = !(a.options & 1) ? combined(before, sums[i]) : i == 0 ? before : combined(before, sums[i - 1]);
        }

        struct Across { device T* to; const device T* starts; uint count; };
        kernel void scan_across(constant Across& a [[buffer(0)]], uint me [[thread_position_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
            if (group == 0) return;
            T before = a.starts[group];
            for (uint i = group * 1024 + me * 4, end = min(i + 4, a.count); i < end; i++) a.to[i] = combined(before, a.to[i]);
        }
        """
    }
}

/// The places of all that are wanted, one after the other.
///
///     let found = try GPUCompactPipeline(device: gpu).compactIndices(flags: isVisible, count: n)
public struct GPUCompactPipeline<Device: GPUDevice> {
    public let device: Device
    private let count: GPUScanPipeline<Device>, total: GPUKernel, scatter: GPUKernel

    public init(device: Device) throws(GPUError) {
        self.device = device
        // Any number but 0 counts once.
        count = try GPUScanPipeline(device: device, monoid: .sumUInt32, value: "uint(x != 0)")
        total = try device.makeKernel(source: Self.source, function: "compact_total"); scatter = try device.makeKernel(source: Self.source, function: "compact_scatter")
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
        try c.run(GPUJob(total, count: 1, GPUArguments(flags, offsets, totalOut, UInt32(n))))
    }
    /// - Parameter outIndices: With room for as many as there are.
    public func recordScatter(into c: inout Device.Commands, flags: GPUArray<UInt32>, offsets: GPUArray<UInt32>, outIndices: GPUArray<UInt32>, count n: Int) throws(GPUError) {
        try c.run(GPUJob(scatter, count: n, GPUArguments(flags, offsets, outIndices)))
    }

    private static var source: String { """
        #include <metal_stdlib>
        using namespace metal;
        struct Total { const device uint* flags; const device uint* offsets; device uint* total; uint count; };
        kernel void compact_total(constant Total& a [[buffer(0)]]) { *a.total = a.count == 0 ? 0 : a.offsets[a.count - 1] + uint(a.flags[a.count - 1] != 0); }
        struct Scatter { const device uint* flags; const device uint* offsets; device uint* found; };
        kernel void compact_scatter(constant Scatter& a [[buffer(0)]], uint i [[thread_position_in_grid]]) { if (a.flags[i] != 0) a.found[a.offsets[i]] = i; }
        """ }
}
