// GPU/Primitives.swift
// High-throughput, composable GPU data-parallel primitives inspired by `pleasant` & Brent-Kung
// workgroup prefix scans: 4× thread-coarsened 256-thread workgroup Monoid Prefix Scan (1,024 elements/group)
// and single-submit Stream Compaction. Generic over `some GPUDevice` — zero direct Metal imports!

/// An associative binary operation `(a • b) • c == a • (b • c)` with a two-sided identity,
/// expressed in Metal Shading Language (MSL) so `GPUScanPipeline` can synthesize high-throughput
/// workgroup scans for arbitrary monoids (sums, extrema, non-commutative FSM transitions).
public struct GPUMonoid: Hashable, Sendable {
    public let name: String
    public let mslType: String
    public let mslTypeDefinition: String
    public let identityExpr: String
    public let combineBody: String

    public init(
        name: String,
        mslType: String,
        mslTypeDefinition: String = "",
        identityExpr: String,
        combineBody: String
    ) {
        self.name = name
        self.mslType = mslType
        self.mslTypeDefinition = mslTypeDefinition
        self.identityExpr = identityExpr
        self.combineBody = combineBody
    }

    public static let sumUInt32 = GPUMonoid(name: "sum_u32", mslType: "uint", identityExpr: "0u", combineBody: "return a + b;")
    public static let sumInt32 = GPUMonoid(name: "sum_i32", mslType: "int", identityExpr: "0", combineBody: "return a + b;")
    public static let maxUInt32 = GPUMonoid(name: "max_u32", mslType: "uint", identityExpr: "0u", combineBody: "return max(a, b);")
    public static let minUInt32 = GPUMonoid(name: "min_u32", mslType: "uint", identityExpr: "0xFFFFFFFFu", combineBody: "return min(a, b);")
}

/// Result of a GPU stream compaction (`compactIndices`): dense matching indices + exact count.
public struct GPUCompactedIndices: Sendable {
    public let indices: GPUArray<UInt32>
    public let count: Int
    public init(indices: GPUArray<UInt32>, count: Int) { self.indices = indices; self.count = count }
}

/// Compiled, reusable 4× thread-coarsened workgroup Brent-Kung prefix-scan pipeline (`1,024` elements/workgroup).
///
/// Scans up to **1,048,576 elements in just 3 GPU dispatches** recorded into a **single command buffer**
/// (and up to 1,024 elements in **1 dispatch**), handling arbitrary non-commutative associative ``GPUMonoid``s.
public struct GPUScanPipeline<Device: GPUDevice> {
    /// Threads per workgroup (`256`) × items per thread (`4`) = `1,024` elements per workgroup!
    public static var groupThreads: Int { 256 }
    public static var elementsPerGroup: Int { 1024 }

    public let device: Device
    public let monoid: GPUMonoid
    private let blockScanKernel: GPUKernel
    private let addOffsetsKernel: GPUKernel

    public init(device: Device, monoid: GPUMonoid) throws(GPUError) {
        self.device = device
        self.monoid = monoid
        let source = Self.generateScanMSL(for: monoid)
        self.blockScanKernel = try device.makeKernel(source: source, function: "gpu_bk_block_scan")
        self.addOffsetsKernel = try device.makeKernel(source: source, function: "gpu_bk_add_offsets")
    }

    /// Records the entire multi-level hierarchical prefix scan into an open command encoder `c`,
    /// returning temporary intermediate arrays that the caller releases after `device.wait(for:)`.
    ///
    /// Use this to fuse a prefix scan directly inside a larger multi-stage `device.submit { ... }`
    /// with ZERO intermediate CPU stalls!
    public func recordScan<T: ConvertibleToBytes & ConvertibleFromBytes>(
        into c: inout Device.Commands,
        input: GPUArray<T>,
        output: GPUArray<T>,
        count n: Int,
        exclusive: Bool = true,
        temps: inout [GPUArray<T>]
    ) throws(GPUError) {
        guard n > 0 else { return }
        let span = Self.elementsPerGroup
        let numBlocks = (n &+ span &- 1) / span
        let blockTotals = try device.makeArray(of: T.self, count: max(1, numBlocks))
        temps.append(blockTotals)

        let exclFlag: UInt32 = exclusive ? 1 : 0
        let pass1Args = GPUArguments(input.pointer, output.pointer, blockTotals.pointer, UInt32(n), exclFlag)
        try c.run(GPUJob(blockScanKernel, count: numBlocks &* Self.groupThreads, groupSize: Self.groupThreads, pass1Args))

        if numBlocks > 1 {
            let blockOffsets = try device.makeArray(of: T.self, count: numBlocks)
            temps.append(blockOffsets)
            try recordScan(into: &c, input: blockTotals, output: blockOffsets, count: numBlocks, exclusive: true, temps: &temps)

            let pass2Args = GPUArguments(output.pointer, blockOffsets.pointer, UInt32(n))
            try c.run(GPUJob(addOffsetsKernel, count: numBlocks &* Self.groupThreads, groupSize: Self.groupThreads, pass2Args))
        }
    }

    /// Executes an exclusive (or inclusive) parallel prefix scan of `input` into `output` in ONE GPU submit.
    public func scan<T: ConvertibleToBytes & ConvertibleFromBytes>(
        input: GPUArray<T>,
        output: GPUArray<T>,
        count n: Int,
        exclusive: Bool = true
    ) throws(GPUError) {
        guard n > 0 else { return }
        var temps: [GPUArray<T>] = []
        defer { for t in temps { device.release(t) } }
        let ticket = try device.submit { c throws(GPUError) in
            try recordScan(into: &c, input: input, output: output, count: n, exclusive: exclusive, temps: &temps)
        }
        try device.wait(for: ticket)
    }

    /// Generates 4× coarsened 256-thread workgroup Brent-Kung scan shaders (1,024 elements per workgroup!).
    public static func generateScanMSL(for m: GPUMonoid) -> String {
        """
        #include <metal_stdlib>
        using namespace metal;

        \(m.mslTypeDefinition)

        inline \(m.mslType) monoid_id() {
            return \(m.identityExpr);
        }

        inline \(m.mslType) monoid_combine(\(m.mslType) a, \(m.mslType) b) {
            \(m.combineBody)
        }

        struct BlockScanArgs {
            device const \(m.mslType)* input;
            device \(m.mslType)* output;
            device \(m.mslType)* blockTotals;
            uint count;
            uint exclusive;
        };

        // 256 threads × 4 elements/thread = 1,024 elements scanned per workgroup in shared memory!
        kernel void gpu_bk_block_scan(
            constant BlockScanArgs& args [[buffer(0)]],
            uint lid [[thread_position_in_threadgroup]],
            uint bid [[threadgroup_position_in_grid]]
        ) {
            threadgroup \(m.mslType) scratch[256];
            uint base = bid * 1024u + lid * 4u;

            \(m.mslType) v0 = (base + 0u < args.count) ? args.input[base + 0u] : monoid_id();
            \(m.mslType) v1 = (base + 1u < args.count) ? args.input[base + 1u] : monoid_id();
            \(m.mslType) v2 = (base + 2u < args.count) ? args.input[base + 2u] : monoid_id();
            \(m.mslType) v3 = (base + 3u < args.count) ? args.input[base + 3u] : monoid_id();

            // Local 4-element scan in registers (zero shared memory traffic!)
            \(m.mslType) p0 = v0;
            \(m.mslType) p1 = monoid_combine(p0, v1);
            \(m.mslType) p2 = monoid_combine(p1, v2);
            \(m.mslType) p3 = monoid_combine(p2, v3);

            scratch[lid] = p3;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Brent-Kung up-sweep over 256 per-thread totals (only 8 barriers!)
            for (uint stride = 1u; stride < 256u; stride <<= 1u) {
                uint right = (lid + 1u) * (stride << 1u) - 1u;
                if (right < 256u) {
                    scratch[right] = monoid_combine(scratch[right - stride], scratch[right]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Brent-Kung down-sweep (only 6 barriers!)
            for (uint stride = 64u; stride > 0u; stride >>= 1u) {
                uint right = (lid * 2u + 3u) * stride - 1u;
                if (right < 256u) {
                    scratch[right] = monoid_combine(scratch[right - stride], scratch[right]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (lid == 255u) {
                args.blockTotals[bid] = scratch[255u];
            }

            \(m.mslType) threadPrefix = (lid == 0u) ? monoid_id() : scratch[lid - 1u];

            if (args.exclusive != 0u) {
                if (base + 0u < args.count) args.output[base + 0u] = threadPrefix;
                if (base + 1u < args.count) args.output[base + 1u] = monoid_combine(threadPrefix, p0);
                if (base + 2u < args.count) args.output[base + 2u] = monoid_combine(threadPrefix, p1);
                if (base + 3u < args.count) args.output[base + 3u] = monoid_combine(threadPrefix, p2);
            } else {
                if (base + 0u < args.count) args.output[base + 0u] = monoid_combine(threadPrefix, p0);
                if (base + 1u < args.count) args.output[base + 1u] = monoid_combine(threadPrefix, p1);
                if (base + 2u < args.count) args.output[base + 2u] = monoid_combine(threadPrefix, p2);
                if (base + 3u < args.count) args.output[base + 3u] = monoid_combine(threadPrefix, p3);
            }
        }

        struct AddOffsetsArgs {
            device \(m.mslType)* data;
            device const \(m.mslType)* blockOffsets;
            uint count;
        };

        kernel void gpu_bk_add_offsets(
            constant AddOffsetsArgs& args [[buffer(0)]],
            uint lid [[thread_position_in_threadgroup]],
            uint bid [[threadgroup_position_in_grid]]
        ) {
            if (bid == 0u) return;
            \(m.mslType) off = args.blockOffsets[bid];
            uint base = bid * 1024u + lid * 4u;
            if (base + 0u < args.count) args.data[base + 0u] = monoid_combine(off, args.data[base + 0u]);
            if (base + 1u < args.count) args.data[base + 1u] = monoid_combine(off, args.data[base + 1u]);
            if (base + 2u < args.count) args.data[base + 2u] = monoid_combine(off, args.data[base + 2u]);
            if (base + 3u < args.count) args.data[base + 3u] = monoid_combine(off, args.data[base + 3u]);
        }
        """
    }
}

/// Reusable GPU stream compaction (`flags -> dense UInt32 indices`) built on 4× coarsened ``GPUScanPipeline``.
public struct GPUCompactPipeline<Device: GPUDevice> {
    public let device: Device
    private let sumScan: GPUScanPipeline<Device>
    private let totalKernel: GPUKernel
    private let scatterKernel: GPUKernel

    private static var compactMSL: String { """
    #include <metal_stdlib>
    using namespace metal;

    struct TotalArgs {
        device const uint* flags;
        device const uint* offsets;
        device uint* totalOut;
        uint lastIndex;
    };

    kernel void gpu_compact_total(
        constant TotalArgs& args [[buffer(0)]],
        uint gid [[thread_position_in_grid]]
    ) {
        if (gid == 0u) {
            args.totalOut[0] = args.offsets[args.lastIndex] + (args.flags[args.lastIndex] != 0u ? 1u : 0u);
        }
    }

    struct ScatterArgs {
        device const uint* flags;
        device const uint* offsets;
        device uint* outIndices;
        uint count;
    };

    kernel void gpu_compact_scatter(
        constant ScatterArgs& args [[buffer(0)]],
        uint gid [[thread_position_in_grid]]
    ) {
        uint base = gid * 4u;
        for (uint k = 0u; k < 4u; k++) {
            uint i = base + k;
            if (i < args.count && args.flags[i] != 0u) {
                args.outIndices[args.offsets[i]] = i;
            }
        }
    }
    """ }

    public init(device: Device) throws(GPUError) {
        self.device = device
        self.sumScan = try GPUScanPipeline(device: device, monoid: .sumUInt32)
        self.totalKernel = try device.makeKernel(source: Self.compactMSL, function: "gpu_compact_total")
        self.scatterKernel = try device.makeKernel(source: Self.compactMSL, function: "gpu_compact_scatter")
    }

    /// Compacts all indices `i` in `0..<count` where `flags[i] != 0` into a dense `GPUArray<UInt32>`.
    ///
    /// Fuses the entire multi-level prefix scan + 4-byte total write into ONE `device.submit`,
    /// then scatters matching indices in a single 4×-coarsened pass.
    public func compactIndices(flags: GPUArray<UInt32>, count: Int) throws(GPUError) -> GPUCompactedIndices {
        guard count > 0 else {
            return GPUCompactedIndices(indices: try device.makeArray(of: UInt32.self, count: 1), count: 0)
        }
        let offsets = try device.makeArray(of: UInt32.self, count: count)
        let totalBuf = try device.makeArray(of: UInt32.self, count: 1)
        var scanTemps: [GPUArray<UInt32>] = []
        defer {
            device.release(offsets)
            device.release(totalBuf)
            for t in scanTemps { device.release(t) }
        }

        let t1 = try device.submit { c throws(GPUError) in
            try sumScan.recordScan(into: &c, input: flags, output: offsets, count: count, exclusive: true, temps: &scanTemps)
            let totalArgs = GPUArguments(flags.pointer, offsets.pointer, totalBuf.pointer, UInt32(count &- 1))
            try c.run(GPUJob(totalKernel, count: 1, totalArgs))
        }
        try device.wait(for: t1)
        let total = Int((try device.values(of: totalBuf))[0])

        let out = try device.makeArray(of: UInt32.self, count: max(1, total))
        if total > 0 {
            let scatterArgs = GPUArguments(flags.pointer, offsets.pointer, out.pointer, UInt32(count))
            let t2 = try device.submit { c throws(GPUError) in
                try c.run(GPUJob(scatterKernel, count: (count &+ 3) / 4, scatterArgs))
            }
            try device.wait(for: t2)
        }
        return GPUCompactedIndices(indices: out, count: total)
    }

    /// Records the prefix scan + total computation into an already-open command encoder `c`.
    public func recordScanAndTotal(
        into c: inout Device.Commands,
        flags: GPUArray<UInt32>,
        offsets: GPUArray<UInt32>,
        totalOut: GPUArray<UInt32>,
        count: Int,
        temps: inout [GPUArray<UInt32>]
    ) throws(GPUError) {
        guard count > 0 else { return }
        try sumScan.recordScan(into: &c, input: flags, output: offsets, count: count, exclusive: true, temps: &temps)
        let totalArgs = GPUArguments(flags.pointer, offsets.pointer, totalOut.pointer, UInt32(count &- 1))
        try c.run(GPUJob(totalKernel, count: 1, totalArgs))
    }

    /// Records the 4×-coarsened index scatter pass into an open command encoder `c`.
    public func recordScatter(
        into c: inout Device.Commands,
        flags: GPUArray<UInt32>,
        offsets: GPUArray<UInt32>,
        outIndices: GPUArray<UInt32>,
        count: Int
    ) throws(GPUError) {
        guard count > 0 else { return }
        let scatterArgs = GPUArguments(flags.pointer, offsets.pointer, outIndices.pointer, UInt32(count))
        try c.run(GPUJob(scatterKernel, count: (count &+ 3) / 4, scatterArgs))
    }
}

// MARK: - Hardware-Accelerated Tiled Matrix Multiply (simdgroup_float8x8)

/// Reusable 32×32 threadgroup-tiled single-precision matrix multiplier powered by Apple Silicon's
/// hardware `simdgroup_float8x8` matrix instructions.
///
/// Supports arbitrary `(rows, inner, columns)` dimensions and an optional `rowOffset` so the GPU
/// and CPU (`MatrixKit` AMX/SME + NEON) can co-execute on disjoint row strips of the exact same
/// unified-memory `GPUArray<Float>` with zero extra copies.
public struct GPUMatrixMultiplier<Device: GPUDevice> {
    public let device: Device
    private let kernel: GPUKernel

    private static var gemmMSL: String { """
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;

    struct GemmArgs {
        device const float* A;
        device const float* B;
        device float* C;
        uint4 dims;      // (rows, inner, cols, rowOffset)
        uint2 dispatch;  // (gridX, accumulate)
    };

    // 128 threads = 4 simdgroups per 32x32 output tile; each simdgroup computes a 16x16 quadrant
    // via 4 hardware simdgroup_float8x8 matrix accumulators.
    kernel void gpu_gemm_f32_sg8x8(
        constant GemmArgs& args [[buffer(0)]],
        uint lid [[thread_position_in_threadgroup]],
        uint bid [[threadgroup_position_in_grid]]
    ) {
        // 32-float row stride keeps every simdgroup_load 8-float row aligned to 32 bytes on Apple Silicon GPUs.
        threadgroup float As[32][32];
        threadgroup float Bs[32][32];

        uint rows = args.dims.x;
        uint inner = args.dims.y;
        uint cols = args.dims.z;
        uint rowOffset = args.dims.w;
        uint gridX = args.dispatch.x;
        uint accumulate = args.dispatch.y;

        uint tileY = bid / gridX;
        uint tileX = bid % gridX;
        uint tileRow = tileY * 32u;
        uint tileCol = tileX * 32u;
        if (tileRow >= rows || tileCol >= cols) return;

        uint sg = lid >> 5u;
        uint sgRow = (sg >> 1u) * 16u;
        uint sgCol = (sg & 1u) * 16u;

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        uint globalRowBase = rowOffset + tileRow;
        for (uint k0 = 0u; k0 < inner; k0 += 32u) {
            // Each of the 128 threads loads 8 floats of A and 8 floats of B (1024 floats = 32x32).
            for (uint t = 0u; t < 8u; t++) {
                uint idx = lid + t * 128u;
                uint r = idx >> 5u;
                uint c = idx & 31u;
                uint aRow = tileRow + r;
                uint aCol = k0 + c;
                As[r][c] = (aRow < rows && aCol < inner) ? args.A[(globalRowBase + r) * inner + aCol] : 0.0f;

                uint bRow = k0 + r;
                uint bCol = tileCol + c;
                Bs[r][c] = (bRow < inner && bCol < cols) ? args.B[bRow * cols + bCol] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, &As[sgRow + 0u][kk], 32);
                simdgroup_load(a1, &As[sgRow + 8u][kk], 32);
                simdgroup_load(b0, &Bs[kk][sgCol + 0u], 32);
                simdgroup_load(b1, &Bs[kk][sgCol + 8u], 32);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Stage through shared memory for exact arbitrary-dimension bounds-checked writeback.
        simdgroup_store(acc00, &As[sgRow + 0u][sgCol + 0u], 32);
        simdgroup_store(acc01, &As[sgRow + 0u][sgCol + 8u], 32);
        simdgroup_store(acc10, &As[sgRow + 8u][sgCol + 0u], 32);
        simdgroup_store(acc11, &As[sgRow + 8u][sgCol + 8u], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0u; t < 8u; t++) {
            uint idx = lid + t * 128u;
            uint r = idx >> 5u;
            uint c = idx & 31u;
            if (tileRow + r < rows && tileCol + c < cols) {
                uint outIdx = (globalRowBase + r) * cols + (tileCol + c);
                if (accumulate != 0u) {
                    args.C[outIdx] += As[r][c];
                } else {
                    args.C[outIdx] = As[r][c];
                }
            }
        }
    }
    """ }

    public init(device: Device) throws(GPUError) {
        self.device = device
        self.kernel = try device.makeKernel(source: Self.gemmMSL, function: "gpu_gemm_f32_sg8x8")
    }

    /// Records `C[rowOffset ..< rowOffset + rows, 0..<columns] = (or +=) A[...] * B` into an open encoder `c`.
    public func recordMultiply(
        into c: inout Device.Commands,
        a: GPUArray<Float>,
        b: GPUArray<Float>,
        c output: GPUArray<Float>,
        rows: Int,
        inner: Int,
        columns: Int,
        rowOffset: Int = 0,
        accumulate: Bool = false
    ) throws(GPUError) {
        guard rows > 0, inner > 0, columns > 0 else { return }
        let gridX = (columns &+ 31) / 32
        let gridY = (rows &+ 31) / 32
        let groups = gridX &* gridY
        let args = GPUArguments(
            a.pointer, b.pointer, output.pointer,
            SIMD4<UInt32>(UInt32(rows), UInt32(inner), UInt32(columns), UInt32(rowOffset)),
            SIMD2<UInt32>(UInt32(gridX), UInt32(accumulate ? 1 : 0))
        )
        try c.run(GPUJob(kernel, count: groups &* 128, groupSize: 128, args))
    }

    /// Submits an asynchronous GPU matrix multiplication for `rows` starting at `rowOffset` and returns its ticket immediately
    /// so CPU engines (`MatrixKit` AMX/SME + NEON) can run concurrently on the remaining rows in unified memory!
    public func submitMultiply(
        a: GPUArray<Float>,
        b: GPUArray<Float>,
        c output: GPUArray<Float>,
        rows: Int,
        inner: Int,
        columns: Int,
        rowOffset: Int = 0,
        accumulate: Bool = false
    ) throws(GPUError) -> GPUTicket {
        try device.submit { enc throws(GPUError) in
            try recordMultiply(into: &enc, a: a, b: b, c: output, rows: rows, inner: inner, columns: columns, rowOffset: rowOffset, accumulate: accumulate)
        }
    }
}
