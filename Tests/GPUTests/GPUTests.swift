import GPU
import Testing
#if canImport(Metal)
import GPUMetal
import Metal
#endif

@Suite("Arguments")
struct ArgumentTests {
    @Test("Members are laid out like those of a struct")
    func layout() {
        let a = GPUArguments(UInt32(0x0403_0201), GPUPointer<Float>(rawValue: 5), Float(1), SIMD2<Float>(2, 3), SIMD4<Float>(4, 5, 6, 7))
        let bytes = a.bytes
        let all = (0..<bytes.byteCount).map { bytes.load(fromByteOffset: $0, as: UInt8.self) }
        #expect(all.count == 48)
        #expect(Array(all[0..<9]) == [1, 2, 3, 4, 0, 0, 0, 0, 5])
        #expect(Array(all[16..<32]) == [0, 0, 128, 63, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 64, 64])
    }
    @Test("Shapes are the same for the same members")
    func shapes() {
        let a = GPUArguments(GPUPointer<Float>.null, UInt32(1)).shape
        #expect(a.fits(GPUArguments(GPUPointer<Int32>.null, UInt32(7)).shape))
        #expect(!a.fits(GPUArguments(GPUPointer<SIMD2<Float>>.null, UInt32(1)).shape))
        #expect(a.fits(GPUArguments(GPUPointer<UInt8>.null, UInt32(1)).shape))
        #expect(!a.fits(GPUArguments(GPUPointer<Float>.null, Float(1)).shape))
        #expect(!a.fits(GPUArguments(UInt32(1), GPUPointer<Float>.null).shape))
    }
    @Test("Parts of arrays know where they are")
    func parts() {
        let a = GPUArray<Float>(id: 1, pointer: GPUPointer(rawValue: 1000), count: 10), b = a[2...][1..<4]
        #expect(b.pointer.rawValue == 1012 && b.byteOffset == 12 && b.count == 3)
        #expect(b.bound(to: UInt64.self).count == 1)
    }
}

#if canImport(Metal)
@Suite("Metal")
struct MetalTests {
    static let head = "#include <metal_stdlib>\nusing namespace metal;\n"
    static let source = head + """
        struct Arguments { const device float4* corners; float4 color; texture2d<float> picture; };
        struct Corner { float4 position [[position]]; };
        vertex Corner corner(uint v [[vertex_id]], constant Arguments& a [[buffer(0)]]) { return { a.corners[v] }; }
        fragment float4 color(Corner c [[stage_in]], constant Arguments& a [[buffer(0)]]) { return a.color * a.picture.read(uint2(c.position.xy)).r; }
        """
    static let corners: [SIMD4<Float>] = [[-1, -1, 0, 1], [1, -1, 0, 1], [-1, 1, 0, 1], [1, 1, 0, 1]]
    static let scale = head + """
        struct Arguments { const device float* from; device float* to; float factor; };
        kernel void scale(uint3 at [[thread_position_in_grid]], constant Arguments& a [[buffer(0)]]) { a.to[at.x] = a.from[at.x] * a.factor + 1; }
        """

    @Test("Draws what arrays and textures say")
    func draw() throws {
        guard let gpu = try? MetalDevice() else { return }
        let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(source: Self.source, vertex: "corner", fragment: "color", target: .rgba8))
        let picture = try gpu.makeTexture(width: 4, height: 2, format: .r8), target = try gpu.makeTexture(width: 4, height: 2, format: .rgba8)
        let light: [UInt8] = [255, 0, 255, 0, 0, 255, 0, 255]
        try gpu.write(light.span, bytesPerRow: 4, to: picture, x: 0, y: 0, width: 4, height: 2)
        let a = GPUArguments(try gpu.temporary(Self.corners.span), SIMD4<Float>(1, 0, 0, 1), picture)
        let pixels = try gpu.render([GPUDraw(pipeline, instanceCount: 1, a)], to: target, clearColor: [0, 0, 1, 1])
        for i in 0..<8 { #expect(Array(pixels[i * 4..<i * 4 + 4]) == [light[i], 0, 255 - (light[i] == 255 ? 255 : 0), 255]) }
        #expect(gpu.lastDuration > 0)
    }

    @Test("Each sees what those before it have written, and results can be awaited")
    func compute() async throws {
        guard let gpu = try? MetalDevice() else { return }
        let kernel = try gpu.makeKernel(source: Self.scale, function: "scale")
        let numbers = (0..<100_003).map(Float.init), a = try gpu.makeArray(numbers.span), b = try gpu.makeArray(of: Float.self, count: numbers.count)
        for _ in 0..<20 {
            try gpu.write(numbers.span, to: a)
            try gpu.submit { c throws(GPUError) in
                try c.run(GPUJob(kernel, count: a.count, GPUArguments(a, b, Float(2))))
                try c.run(GPUJob(kernel, count: a.count, GPUArguments(b, a, Float(0.5))))
            }
            // Another submission sees it as well.
            try await gpu.run(GPUJob(kernel, count: a.count, GPUArguments(a, b, Float(1))))
            #expect(try gpu.values(of: b) == numbers.map { ($0 * 2 + 1) * 0.5 + 2 })
        }
        let changed: Float = try gpu.withContents(of: b[1..<3]) { $0[1] += 1; return $0[1] }
        #expect(changed == 5.5)
        #expect(try gpu.values(of: b[2..<3]) == [5.5])
    }

    @Test("Jobs at the same time, copies, and numbers that the GPU finds")
    func together() throws {
        guard let gpu = try? MetalDevice() else { return }
        let kernel = try gpu.makeKernel(source: Self.scale, function: "scale"), n = 64
        let from = try gpu.makeArray([Float](repeating: 1, count: n).span), to = try gpu.makeArray(of: Float.self, count: n * 50), last = try gpu.makeArray(of: Float.self, count: n * 50)
        let groups = try gpu.makeArray(([1, 1, 1] as [UInt32]).span)
        let ticket = try gpu.submit { c throws(GPUError) in
            try c.concurrently { c throws(GPUError) in for i in 0..<50 { try c.run(GPUJob(kernel, count: n, GPUArguments(from, to[(i * n)...], Float(i)))) } }
            try c.copy(to, to: last)
            try c.run(GPUJob(kernel, count: .found(groups), GPUArguments(last, last, Float(0))))
        }
        try gpu.wait(for: ticket)
        let all = try gpu.values(of: last), changed = all.prefix { $0 == 1 }.count
        #expect(changed > 0 && changed <= n)
        #expect((changed..<all.count).allSatisfy { all[$0] == Float($0 / n + 1) })
    }

    @Test("Temporary memory isn't used again too early, and what is released stays as long as it is needed")
    func lifetimes() throws {
        guard let gpu = try? MetalDevice() else { return }
        let kernel = try gpu.makeKernel(source: Self.scale, function: "scale"), n = 50_000
        var results: [GPUArray<Float>] = []
        for i in 0..<60 {
            let values = [Float](repeating: Float(i), count: n), from = try gpu.temporary(values.span), other = try gpu.makeArray(values.span), to = try gpu.makeArray(of: Float.self, count: n * 2)
            try gpu.submit { c throws(GPUError) in
                try c.run(GPUJob(kernel, count: n, GPUArguments(from, to, Float(1))))
                try c.run(GPUJob(kernel, count: n, GPUArguments(other, to[n...], Float(2))))
            }
            gpu.release(other)
            #expect(throws: GPUError.badHandle) { try gpu.values(of: other) }
            results.append(to)
        }
        for (i, r) in results.enumerated() {
            try gpu.wait(for: GPUTicket(value: UInt64(i + 1)))
            let v = try gpu.values(of: r)
            #expect(v[..<n].allSatisfy { $0 == Float(i + 1) } && v[n...].allSatisfy { $0 == Float(i * 2 + 1) })
        }
    }

    @Test("Passes read what others have drawn, and kernels write into textures")
    func passes() throws {
        guard let gpu = try? MetalDevice(), gpu.device.supportsFamily(.apple6) else { return }
        let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(source: Self.source, vertex: "corner", fragment: "color", target: .rgba8))
        let fill = try gpu.makeKernel(source: Self.head + """
            struct Arguments { texture2d<float, access::write> to; float light; };
            kernel void fill(uint3 at [[thread_position_in_grid]], constant Arguments& a [[buffer(0)]]) { a.to.write(float4(a.light, 0, 0, 1), at.xy); }
            """, function: "fill")
        let size = 64, first = try gpu.makeTexture(width: size, height: size, format: .rgba8, isWritable: true), second = try gpu.makeTexture(width: size, height: size, format: .rgba8), third = try gpu.makeTexture(width: size, height: size, format: .rgba8)
        for _ in 0..<30 {
            let corners = try gpu.temporary(Self.corners.span)
            let ticket = try gpu.submit { c throws(GPUError) in
                try c.run(GPUJob(fill, width: size, height: size, GPUArguments(first, Float(1))))
                try c.draw(GPUPass(target: second, clearColor: .zero, draws: [GPUDraw(pipeline, instanceCount: 1, GPUArguments(corners, SIMD4<Float>(1, 0, 0, 1), first))]))
                try c.draw(into: third, clearColor: .zero) { d throws(GPUError) in
                    d.clip(x: 0, y: 0, width: size / 2, height: size * 2)
                    try d.draw(GPUDraw(pipeline, instanceCount: 1, GPUArguments(corners, SIMD4<Float>(0, 1, 0, 1), second)))
                }
                try c.run(GPUJob(fill, width: size, height: size, GPUArguments(first, Float(0))))
            }
            try gpu.wait(for: ticket)
            let p = try gpu.pixels(of: third)
            #expect((0..<size * size).allSatisfy { p[$0 * 4 + 1] == ($0 % size < size / 2 ? 255 : 0) })
        }
    }

    @Test("Refuses what is wrong, and says why")
    func mistakes() throws {
        guard let gpu = try? MetalDevice() else { return }
        let array = try gpu.makeArray(of: UInt8.self, count: 16), bytes = [UInt8](repeating: 0, count: 17), texture = try gpu.makeTexture(width: 2, height: 2, format: .r8)
        #expect(throws: GPUError.badHandle) { try gpu.write(bytes.span, to: array) }
        #expect(throws: GPUError.badHandle) { try gpu.write(bytes.span, bytesPerRow: 2, to: texture, x: 1, y: 0, width: 2, height: 2) }
        #expect(throws: GPUError.badShader("There is no function nothing. There are: color, corner.")) { try gpu.makePipeline(GPUPipelineDescriptor(source: Self.source, vertex: "corner", fragment: "nothing")) }
        #expect(throws: GPUError.self) { try gpu.makeKernel(source: "kernel void f() { nonsense }", function: "f") }
        gpu.release(texture)
        #expect(throws: GPUError.badHandle) { try gpu.pixels(of: texture) }
        #expect(try gpu.makeTexture(width: 1, height: 1, format: .r8) != texture)

        let kernel = try gpu.makeKernel(source: Self.scale, function: "scale"), floats = try gpu.makeArray(of: Float.self, count: 4), pairs = try gpu.makeArray(of: SIMD2<Float>.self, count: 4)
        for wrong in [GPUArguments(floats, floats), GPUArguments(floats, floats, UInt32(1)), GPUArguments(floats, pairs, Float(1)), GPUArguments(floats, Float(1), floats)] {
            #expect(throws: GPUError.badArguments("a: from to factor ")) { try gpu.submit { c throws(GPUError) in try c.run(GPUJob(kernel, count: 1, wrong)) } }
        }
        // It works on afterwards.
        try gpu.wait(for: gpu.submit { c throws(GPUError) in try c.run(GPUJob(kernel, count: 4, GPUArguments(floats, floats, Float(1)))) })
        #expect(try gpu.values(of: floats) == [1, 1, 1, 1])
    }

    @Test("Running totals are those of a loop", arguments: [1, 4, 5, 1023, 1024, 1025, 100_000, 1_048_577])
    func scan(n: Int) throws {
        guard let gpu = try? MetalDevice() else { return }
        let values = (0..<n).map { UInt32($0 &* 7919 % 9) }, input = try gpu.makeArray(values.span), output = try gpu.makeArray(of: UInt32.self, count: n)
        // The last one that isn't 0: here the order counts.
        let last = GPUMonoid("uint", identity: "0", combine: "return b != 0 ? b : a;"), sum = try GPUScanPipeline(device: gpu, monoid: .sumUInt32), latest = try GPUScanPipeline(device: gpu, monoid: last)
        for exclusive in [true, false] {
            func totals(_ f: (UInt32, UInt32) -> UInt32) -> [UInt32] { var t: UInt32 = 0; return values.map { let before = t; t = f(t, $0); return exclusive ? before : t } }
            try sum.scan(input: input, output: output, count: n, exclusive: exclusive)
            #expect(try gpu.values(of: output) == totals { $0 + $1 })
            try latest.scan(input: input, output: output, count: n, exclusive: exclusive)
            #expect(try gpu.values(of: output) == totals { $1 != 0 ? $1 : $0 })
        }
        // Flags may be any numbers.
        let found = try GPUCompactPipeline(device: gpu).compactIndices(flags: input, count: n)
        #expect(try gpu.values(of: found) == values.indices.filter { values[$0] != 0 }.map { UInt32($0) })
        #expect(throws: GPUError.badHandle) { try sum.scan(input: input, output: output, count: n + 1) }
    }
    @Test("Products of matrices are right", arguments: [[1, 1, 1], [5, 9, 3], [65, 97, 51], [128, 32, 200]])
    func multiply(size: [Int]) throws {
        guard let gpu = try? MetalDevice() else { return }
        let (rows, inner, columns) = (size[0], size[1], size[2])
        let a = (0..<rows * inner).map { Float($0 * 7919 % 17) - 8 }, b = (0..<inner * columns).map { Float($0 * 104_729 % 13) - 6 }
        var c = [Float](repeating: 1, count: rows * columns)
        let out = try gpu.makeArray(c.span), m = try GPUMatrixMultiplier(device: gpu), first = rows / 3
        for r in first..<rows { for k in 0..<inner { for i in 0..<columns { c[r * columns + i] += a[r * inner + k] * b[k * columns + i] } } }
        // The rows from the first third on, added to what is there.
        try gpu.wait(for: m.submitMultiply(a: gpu.makeArray(a.span), b: gpu.makeArray(b.span), c: out, rows: rows - first, inner: inner, columns: columns, rowOffset: first, accumulate: true))
        #expect(try gpu.values(of: out) == c)
    }
    @Test("What is released while it is taken down stays until it is done")
    func releaseEarly() throws {
        guard let gpu = try? MetalDevice() else { return }
        let kernel = try gpu.makeKernel(source: Self.scale, function: "scale"), n = 50_000, from = try gpu.makeArray([Float](repeating: 1, count: n).span)
        var outs: [GPUArray<Float>] = []
        try gpu.wait(for: gpu.submit { c throws(GPUError) in
            for i in 0..<20 {
                let middle = try gpu.makeArray(of: Float.self, count: n), to = try gpu.makeArray(of: Float.self, count: n)
                try c.run(GPUJob(kernel, count: n, GPUArguments(from, middle, Float(i))))
                gpu.release(middle)
                try c.run(GPUJob(kernel, count: n, GPUArguments(middle, to, Float(2))))
                outs.append(to)
            }
        })
        for (i, o) in outs.enumerated() { #expect(try gpu.values(of: o).allSatisfy { $0 == Float(i + 1) * 2 + 1 }) }
    }
}
#endif
