// GPU/MatrixProduct.swift
// Products of large matrices.

import Shaders

/// Multiplies matrices that lie in arrays row by row, without gaps.
///
///     let multiplier = try GPUMatrixMultiplier(device: gpu)
///     try gpu.wait(for: multiplier.submitMultiply(a: a, b: b, c: c, rows: 2048, inner: 2048, columns: 2048))
///
/// It is worth it from about a million values in the result on. Below that, one core of the CPU with a matrix unit is faster. As both see the same
/// memory, the CPU can do some of the rows at the same time.
public struct GPUMatrixMultiplier<Device: GPUDevice> {
    public let device: Device
    private let kernel: GPUKernel
    public init(device: Device) throws(GPUError) { self.device = device; kernel = try device.makeKernel(Self.multiply) }

    /// Takes down c = a × b.
    /// - Parameters:
    ///   - a: `rows` × `inner` values from `rowOffset` on, and `b` has `inner` × `columns`.
    ///   - rowOffset: The first row of `a` and of `output` to do.
    ///   - accumulate: Whether to add to what is there.
    public func recordMultiply(into c: inout Device.Commands, a: GPUArray<Float>, b: GPUArray<Float>, c output: GPUArray<Float>, rows: Int, inner: Int, columns: Int, rowOffset: Int = 0, accumulate: Bool = false) throws(GPUError) {
        guard rows > 0, inner > 0, columns > 0 else { return }
        let last = rowOffset + rows
        guard rowOffset >= 0, last * inner <= a.count, inner * columns <= b.count, last * columns <= output.count, max(last * inner, inner * columns, last * columns) <= Int(UInt32.max) else { throw .badHandle }
        let wide = (columns + 31) / 32, tiles = wide * ((rows + 31) / 32)
        try c.run(kernel, count: tiles * 128, a[(rowOffset * inner)...], b, output[(rowOffset * columns)...], SIMD4(UInt32(rows), UInt32(inner), UInt32(columns), UInt32(wide)), UInt32(accumulate ? 1 : 0))
    }
    /// The same as a submission of its own.
    public func submitMultiply(a: GPUArray<Float>, b: GPUArray<Float>, c output: GPUArray<Float>, rows: Int, inner: Int, columns: Int, rowOffset: Int = 0, accumulate: Bool = false) throws(GPUError) -> GPUTicket {
        try device.submit { c throws(GPUError) in try recordMultiply(into: &c, a: a, b: b, c: output, rows: rows, inner: inner, columns: columns, rowOffset: rowOffset, accumulate: accumulate) }
    }

    /// A group does 32 x 32 values of the result with 128 threads, which are four times 32 that work as one: each does 16 x 16, as four squares.
    private static var multiply: Shader {
        .kernel("multiply", group: 128) { p in
            let a = p.reads(float.self), b = p.reads(float.self), c = p.shares(float.self), size = p.value(uint4.self), adds = p.value(uint.self) != 0
            let rows = size.x, inner = size.y, columns = size.z, me = p.indexInGroup, group = p.group.x, top = group / size.w * 32, left = group % size.w * 32
            let left32 = groupRoom(float.self, count: 1024), right32 = groupRoom(float.self, count: 1024), row = me / 64 * 16, column = me / 32 % 2 * 16
            @Local var s0 = float8x8(); @Local var s1 = float8x8(); @Local var s2 = float8x8(); @Local var s3 = float8x8()
            For((0..<inner).by(32)) { k in
                // Everybody fetches eight values of both.
                for n in 0..<8 {
                    let i = me + uint(128 * n), y = i / 32, x = i % 32
                    @Local var l = float(0); @Local var r = float(0)
                    If(top + y < rows && k + x < inner) { l = a[(top + y) * inner + k + x] }
                    If(k + y < inner && left + x < columns) { r = b[(k + y) * columns + left + x] }
                    left32[i] = l; right32[i] = r
                }
                barrier()
                for n in 0..<4 {
                    let n = uint(8 * n)
                    let above = left32.matrix(at: row * 32 + n, row: 32), below = left32.matrix(at: (row + 8) * 32 + n, row: 32)
                    let first = right32.matrix(at: n * 32 + column, row: 32), second = right32.matrix(at: n * 32 + column + 8, row: 32)
                    s0.add(above, times: first); s1.add(above, times: second); s2.add(below, times: first); s3.add(below, times: second)
                }
                barrier()
            }
            for (i, s) in [s0, s1, s2, s3].enumerated() { left32.setMatrix(s, at: (row + uint(i / 2 * 8)) * 32 + column + uint(i % 2 * 8), row: 32) }
            barrier()
            for n in 0..<8 {
                let i = me + uint(128 * n), y = top + i / 32, x = left + i % 32
                If(y < rows && x < columns) { let at = y * columns + x, v = left32[i]; c[at] = select(adds, c[at], 0) + v }
            }
        }
    }
}
