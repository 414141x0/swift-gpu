// GPU/MatrixProduct.swift
// Products of large matrices.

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
    public init(device: Device) throws(GPUError) { self.device = device; kernel = try device.makeKernel(source: Self.source, function: "multiply") }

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
        try c.run(GPUJob(kernel, count: tiles * 128, groupSize: 128, GPUArguments(a[(rowOffset * inner)...], b, output[(rowOffset * columns)...], SIMD4(UInt32(rows), UInt32(inner), UInt32(columns), UInt32(wide)), UInt32(accumulate ? 1 : 0))))
    }
    /// The same as a submission of its own.
    public func submitMultiply(a: GPUArray<Float>, b: GPUArray<Float>, c output: GPUArray<Float>, rows: Int, inner: Int, columns: Int, rowOffset: Int = 0, accumulate: Bool = false) throws(GPUError) -> GPUTicket {
        try device.submit { c throws(GPUError) in try recordMultiply(into: &c, a: a, b: b, c: output, rows: rows, inner: inner, columns: columns, rowOffset: rowOffset, accumulate: accumulate) }
    }

    private static var source: String { """
        #include <metal_stdlib>
        #include <metal_simdgroup_matrix>
        using namespace metal;
        struct Arguments { const device float* a; const device float* b; device float* c; uint4 size; uint adds; };

        // A group does 32 x 32 values of the result with 128 threads, which are four times 32 that work as one: each does 16 x 16, as four squares.
        kernel void multiply(constant Arguments& g [[buffer(0)]], uint me [[thread_position_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
            threadgroup float a[32][32], b[32][32];
            uint rows = g.size.x, inner = g.size.y, columns = g.size.z, top = group / g.size.w * 32, left = group % g.size.w * 32;
            uint row = me / 64 * 16, column = me / 32 % 2 * 16;
            simdgroup_float8x8 sums[2][2];
            for (uint i = 0; i < 2; i++) for (uint j = 0; j < 2; j++) sums[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
            for (uint k = 0; k < inner; k += 32) {
                // Everybody fetches eight values of both.
                for (uint i = me; i < 1024; i += 128) {
                    uint y = i / 32, x = i % 32;
                    a[y][x] = top + y < rows && k + x < inner ? g.a[(top + y) * inner + k + x] : 0;
                    b[y][x] = k + y < inner && left + x < columns ? g.b[(k + y) * columns + left + x] : 0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint n = 0; n < 32; n += 8) {
                    simdgroup_float8x8 above, below, first, second;
                    simdgroup_load(above, &a[row][n], 32); simdgroup_load(below, &a[row + 8][n], 32);
                    simdgroup_load(first, &b[n][column], 32); simdgroup_load(second, &b[n][column + 8], 32);
                    simdgroup_multiply_accumulate(sums[0][0], above, first, sums[0][0]); simdgroup_multiply_accumulate(sums[0][1], above, second, sums[0][1]);
                    simdgroup_multiply_accumulate(sums[1][0], below, first, sums[1][0]); simdgroup_multiply_accumulate(sums[1][1], below, second, sums[1][1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint i = 0; i < 2; i++) for (uint j = 0; j < 2; j++) simdgroup_store(sums[i][j], &a[row + i * 8][column + j * 8], 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = me; i < 1024; i += 128) {
                uint y = top + i / 32, x = left + i % 32;
                if (y < rows && x < columns) { device float& c = g.c[y * columns + x]; c = g.adds ? c + a[i / 32][i % 32] : a[i / 32][i % 32]; }
            }
        }
        """ }
}
