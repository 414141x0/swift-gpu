import GPU
import Testing
#if canImport(Metal)
import GPUMetal
import Metal

@Suite("Pictures")
struct PictureTests {
    static let head = "#include <metal_stdlib>\nusing namespace metal;\n"
    /// A square from corner to corner, as far away as it is told.
    static let flat = head + """
        struct Arguments { float4 color; float4 area; float depth; };
        struct Corner { float4 position [[position]]; };
        vertex Corner corner(uint v [[vertex_id]], constant Arguments& a [[buffer(0)]]) { return { float4(v & 1 ? a.area.z : a.area.x, v & 2 ? a.area.w : a.area.y, a.depth, 1) }; }
        fragment float4 color(constant Arguments& a [[buffer(0)]]) { return a.color; }
        struct Two { float4 a [[color(0)]]; uint b [[color(1)]]; };
        fragment Two both(constant Arguments& a [[buffer(0)]]) { return { a.color, uint(a.area.z * 7) }; }
        """
    static let all = SIMD4<Float>(-1, -1, 1, 1), left = SIMD4<Float>(-1, -1, 0, 1)
    static let red = SIMD4<Float>(1, 0, 0, 1), green = SIMD4<Float>(0, 1, 0, 1), blue = SIMD4<Float>(0, 0, 1, 1)
    let gpu: MetalDevice
    init() throws { gpu = try MetalDevice() }

    func arguments(_ color: SIMD4<Float>, _ area: SIMD4<Float> = all, depth: Float = 0) -> GPUArguments { GPUArguments(color, area, depth) }
    func pixel(_ all: [UInt8], _ x: Int, _ y: Int, width: Int) -> [UInt8] { Array(all[(y * width + x) * 4..<(y * width + x) * 4 + 4]) }

    @Test("What is closer stays, whichever comes first", arguments: [GPUTextureDescriptor.Storage.gpuOnly, .passOnly])
    func depth(_ storage: GPUTextureDescriptor.Storage) throws {
        let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(source: Self.flat, vertex: "corner", fragment: "color", targets: [.rgba8], depth: .depth32Float))
        let target = try gpu.makeTexture(width: 4, height: 2, format: .rgba8)
        var d = GPUTextureDescriptor(width: 4, height: 2, format: .depth32Float)
        d.storage = storage
        let depth = try gpu.makeTexture(d)
        try gpu.wait(for: gpu.submit { c throws(GPUError) in
            try c.draw(into: GPUTargets(target, clearColor: .zero, depth: depth)) { p throws(GPUError) in
                for (color, area, z, how) in [(Self.red, Self.left, Float(0.2), GPUDepth.closest), (Self.green, Self.all, 0.5, .closest), (Self.blue, Self.all, 0.9, .behindOthers)] {
                    var draw = GPUDraw(pipeline, instanceCount: 1, arguments(color, area, depth: z))
                    draw.depth = how
                    try p.draw(draw)
                }
            }
        })
        let out = try gpu.pixels(of: target)
        #expect(pixel(out, 0, 0, width: 4) == [255, 0, 0, 255] && pixel(out, 3, 1, width: 4) == [0, 255, 0, 255])
    }

    @Test("Draws go where others have left a number")
    func stencil() throws {
        let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(source: Self.flat, vertex: "corner", fragment: "color", targets: [.rgba8], depth: .depth32FloatStencil8))
        let target = try gpu.makeTexture(width: 4, height: 2, format: .rgba8), depth = try gpu.makeTexture(width: 4, height: 2, format: .depth32FloatStencil8)
        try gpu.wait(for: gpu.submit { c throws(GPUError) in
            try c.draw(into: GPUTargets(target, clearColor: Self.blue, depth: depth)) { p throws(GPUError) in
                var mark = GPUDraw(pipeline, instanceCount: 1, arguments(.zero, Self.left))
                mark.stencil = GPUStencil(.always, 3, pass: .replace)
                try p.draw(mark)
                var fill = GPUDraw(pipeline, instanceCount: 1, arguments(Self.red))
                fill.stencil = GPUStencil(.equal, 3)
                try p.draw(fill)
            }
        })
        let out = try gpu.pixels(of: target)
        #expect(pixel(out, 1, 0, width: 4) == [255, 0, 0, 255] && pixel(out, 2, 0, width: 4) == [0, 0, 255, 255])
    }

    @Test("Edges between pixels are smooth with several samples")
    func samples() throws {
        var p = GPUPipelineDescriptor(source: Self.flat, vertex: "corner", fragment: "color", targets: [.rgba8])
        p.sampleCount = 4
        let pipeline = try gpu.makePipeline(p), target = try gpu.makeTexture(width: 4, height: 1, format: .rgba8)
        var d = GPUTextureDescriptor(width: 4, height: 1, format: .rgba8)
        d.sampleCount = 4; d.storage = .passOnly
        let samples = try gpu.makeTexture(d)
        // It ends in the middle of the second pixel.
        try gpu.wait(for: gpu.submit { c throws(GPUError) in
            try c.draw(into: GPUTargets(samples, clearColor: .zero, resolve: target)) { p throws(GPUError) in try p.draw(GPUDraw(pipeline, instanceCount: 1, arguments([1, 1, 1, 1], [-1, -1, -0.25, 1]))) }
        })
        let out = try gpu.pixels(of: target)
        #expect(out[0] == 255 && (100...156).contains(out[4]) && out[8] == 0)
    }

    @Test("One pass fills two textures, and colours come together as they are told")
    func targets() throws {
        let a = try gpu.makeTexture(width: 2, height: 2, format: .rgba8), b = try gpu.makeTexture(width: 2, height: 2, format: .r32UInt)
        let both = try gpu.makePipeline(GPUPipelineDescriptor(source: Self.flat, vertex: "corner", fragment: "both", targets: [.rgba8, .r32UInt], blending: .add))
        let dim = try gpu.makePipeline(GPUPipelineDescriptor(source: Self.flat, vertex: "corner", fragment: "color", targets: [.rgba8], blending: .multiply))
        try gpu.wait(for: gpu.submit { c throws(GPUError) in
            try c.draw(into: GPUTargets(colors: [.init(a, clear: Self.blue), .init(b, clear: .zero)])) { p throws(GPUError) in try p.draw(GPUDraw(both, instanceCount: 1, arguments(Self.red))) }
            try c.draw(into: a, clearColor: nil) { p throws(GPUError) in try p.draw(GPUDraw(dim, instanceCount: 1, arguments([1, 1, 0, 1]))) }
        })
        #expect(try gpu.pixels(of: a) == Array(repeating: [255, 0, 0, 255], count: 4).flatMap { $0 })
        #expect(try gpu.pixels(of: b) == Array(repeating: [7, 0, 0, 0], count: 4).flatMap { $0 })
    }

    @Test("Corners by number, the side one sees, and a part of the picture")
    func indices() throws {
        let source = Self.head + """
            struct Arguments { const device float2* corners; };
            struct Corner { float4 position [[position]]; };
            vertex Corner corner(uint v [[vertex_id]], constant Arguments& a [[buffer(0)]]) { return { float4(a.corners[v], 0, 1) }; }
            fragment float4 color() { return 1; }
            """
        let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(source: source, vertex: "corner", fragment: "color", target: .r8))
        let corners: [SIMD2<Float>] = [[-1, -1], [-1, 1], [1, 1], [1, -1]], round: [UInt16] = [9, 0, 1, 2, 0, 2, 3], other: [UInt32] = [0, 2, 1, 0, 3, 2]
        let a = GPUArguments(try gpu.temporary(corners.span)), small = try gpu.makeArray(round.span), large = try gpu.makeArray(other.span)
        let found = try gpu.makeArray(([3, 1, 3, 0, 0] as [UInt32]).span)
        func count(_ indices: GPUDraw.Indices, _ culling: GPUDraw.Culling, found: GPUArray<UInt32>? = nil, isHalf: Bool = false) throws -> Int {
            let target = try gpu.makeTexture(width: 8, height: 8, format: .r8)
            defer { gpu.release(target) }
            var draw = GPUDraw(pipeline, indices: indices, a)
            draw.culling = culling
            if let found { draw.count = .found(found) }
            try gpu.wait(for: gpu.submit { c throws(GPUError) in
                try c.draw(into: target, clearColor: .zero) { p throws(GPUError) in
                    if isHalf { p.viewport(x: 4, y: 0, width: 4, height: 8) }
                    try p.draw(draw)
                }
            })
            return try gpu.pixels(of: target).count { $0 == 255 }
        }
        #expect(try count(.small(small[1...]), .back) == 64 && count(.small(small[1...]), .front) == 0)
        #expect(try count(.large(large), .back) == 0 && count(.large(large), .front) == 64 && count(.large(large), .none) == 64)
        #expect(try count(.small(small[1...]), .none, isHalf: true) == 32)
        // Only one of the two triangles, as an array on the GPU says.
        #expect((28...36).contains(try count(.large(large), .none, found: found)))
    }

    @Test("Smaller levels, layers and samplers")
    func levels() throws {
        let source = Self.head + """
            struct Picture { texture2d_array<float> texture; };
            struct Arguments { const device Picture* pictures; sampler smooth; device float4* out; };
            kernel void look(uint3 at [[thread_position_in_grid]], constant Arguments& a [[buffer(0)]]) {
                a.out[at.x] = a.pictures[at.x >> 1].texture.sample(a.smooth, float2(0.5), at.x & 1, level(1));
            }
            """
        var d = GPUTextureDescriptor(width: 4, height: 4, format: .rgba8)
        #expect(d.allLevels == 3)
        d.shape = .layers(2); d.levels = d.allLevels; d.storage = .gpuOnly
        let first = try gpu.makeTexture(d), second = try gpu.makeTexture(d)
        let from = try gpu.makeArray(of: UInt8.self, count: 64), back = try gpu.makeArray(of: UInt8.self, count: 16), out = try gpu.makeArray(of: SIMD4<Float>.self, count: 4)
        // Half black and half white, so that the smaller ones are grey where a sampler looks between pixels.
        let half: [UInt8] = (0..<64).map { ($0 / 4) % 4 < 2 ? 0 : 255 }
        try gpu.write(half.span, to: from)
        let light = try gpu.makeArray([UInt8](repeating: 255, count: 64).span)
        let pictures = try gpu.makeArray([first.address, second.address].span)
        let smooth = try gpu.makeSampler(GPUSamplerDescriptor(.linear))
        #expect(try gpu.makeSampler(GPUSamplerDescriptor(.linear)) == smooth && gpu.makeSampler(GPUSamplerDescriptor(.nearest)) != smooth)
        let kernel = try gpu.makeKernel(source: source, function: "look")
        try gpu.wait(for: gpu.submit { c throws(GPUError) in
            for (t, l, a) in [(first, 0, from), (first, 1, light), (second, 0, light), (second, 1, from)] { try c.copy(a, bytesPerRow: 16, to: t, level: 0, layer: l) }
            try c.makeLevels(of: first); try c.makeLevels(of: second)
            try c.run(GPUJob(kernel, count: 4, GPUArguments(pictures, smooth, out)))
            try c.copy(first, level: 1, layer: 0, to: back, bytesPerRow: 8)
        })
        var values = [Float]()
        try gpu.withContents(of: out.bound(to: Float.self)) { s in for i in 0..<4 { values.append(s[i * 4]) } }
        #expect(abs(values[0] - 0.5) < 0.01 && values[1] == 1 && values[2] == 1 && abs(values[3] - 0.5) < 0.01)
        #expect(try gpu.values(of: back) == [0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255])
        #expect(throws: GPUError.badHandle) { try gpu.submit { c throws(GPUError) in try c.copy(first, level: 3, layer: 0, to: back, bytesPerRow: 8) } }
        #expect(throws: GPUError.badHandle) { try gpu.submit { c throws(GPUError) in try c.copy(first, level: 0, layer: 2, to: from, bytesPerRow: 16) } }
        #expect(throws: GPUError.badHandle) { try gpu.submit { c throws(GPUError) in try c.copy(first, level: 0, layer: 0, to: back, bytesPerRow: 16) } }
        #expect(throws: GPUError.badHandle) { try gpu.pixels(of: first) }
    }

    @Test("Meshes make their own triangles, and constants are known when shaders are compiled")
    func meshes() throws {
        guard gpu.device.supportsFamily(.apple7) else { return }
        let source = Self.head + """
            constant float brightness [[function_constant(0)]];
            constant bool isWhole [[function_constant(1)]];
            struct Arguments { float2 size; };
            struct Corner { float4 position [[position]]; };
            struct Empty {};
            using Square = mesh<Corner, Empty, 4, 2, topology::triangle>;
            [[mesh]] void squares(Square out, uint at [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]], constant Arguments& a [[buffer(0)]]) {
                float left = -1 + a.size.x * group;
                if (at < 4) out.set_vertex(at, { float4(at & 1 ? left + a.size.x : left, at & 2 ? 1 : -1, 0, 1) });
                if (at < 6) out.set_index(at, at < 3 ? at : 6 - at);
                if (at == 0) out.set_primitive_count(isWhole ? 2 : 1);
            }
            fragment float4 color() { return brightness; }
            """
        for (light, isWhole) in [(Float(1), true), (0.6, false)] {
            var d = GPUPipelineDescriptor(source: source, mesh: .init("squares", threads: 6), fragment: "color", targets: [.r8])
            d.constants = [.float(light), .bool(isWhole)]
            let pipeline = try gpu.makePipeline(d), target = try gpu.makeTexture(width: 8, height: 8, format: .r8)
            // Three of four squares, as many as an array on the GPU says.
            let count = try gpu.makeArray(([3, 1, 1] as [UInt32]).span)
            let out = try gpu.render([GPUDraw(pipeline, count: .found(count), GPUArguments(SIMD2<Float>(0.5, 0)))], to: target, clearColor: .zero)
            let n = out.count { $0 == UInt8((light * 255).rounded()) }
            #expect(isWhole ? n == 48 : (18...30).contains(n))
            #expect(out[7] == 0)
        }
    }

    @Test("Meshes wait for the kernel that says where they are")
    func meshesAfterKernels() throws {
        guard gpu.device.supportsFamily(.apple7) else { return }
        let source = Self.head + """
            struct Move { device float* to; float place; };
            kernel void place(uint3 at [[thread_position_in_grid]], constant Move& a [[buffer(0)]]) {
                float x = a.place;
                for (uint i = 0; i < 20000; i++) x = fract(x * 1.37f + 0.1f);      // so that the mesh can overtake it
                a.to[at.x] = a.place + (x == 0.123f ? 1 : 0);
            }
            struct Arguments { const device float* lefts; };
            struct Corner { float4 position [[position]]; };
            struct Empty {};
            using Square = mesh<Corner, Empty, 4, 2, topology::triangle>;
            [[mesh]] void squares(Square out, uint at [[thread_index_in_threadgroup]], constant Arguments& a [[buffer(0)]]) {
                float left = a.lefts[4095];
                if (at < 4) out.set_vertex(at, { float4(at & 1 ? left + 1 : left, at & 2 ? 1 : -1, 0, 1) });
                if (at < 6) out.set_index(at, at < 3 ? at : 6 - at);
                if (at == 0) out.set_primitive_count(2);
            }
            fragment float4 color() { return 1; }
            """
        let place = try gpu.makeKernel(source: source, function: "place")
        let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(source: source, mesh: .init("squares", threads: 6), fragment: "color", targets: [.r8]))
        let target = try gpu.makeTexture(width: 8, height: 1, format: .r8), lefts = try gpu.makeArray(of: Float.self, count: 4096)
        for round in 0..<20 {
            let isLeft = round % 2 == 0
            try gpu.wait(for: gpu.submit { c throws(GPUError) in
                try c.run(GPUJob(place, count: 4096, GPUArguments(lefts, Float(isLeft ? -1 : 0))))
                try c.draw(into: target, clearColor: .zero) { p throws(GPUError) in try p.draw(GPUDraw(pipeline, count: .exactly([1, 1, 1]), GPUArguments(lefts))) }
            })
            #expect(try gpu.pixels(of: target) == (0..<8).map { ($0 < 4) == isLeft ? 255 : 0 })
        }
    }

    @Test("Refuses what doesn't fit together")
    func refusals() throws {
        let target = try gpu.makeTexture(width: 2, height: 2, format: .rgba8)
        let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(source: Self.flat, vertex: "corner", fragment: "color", target: .rgba8))
        var draw = GPUDraw(pipeline, instanceCount: 1, arguments(Self.red))
        draw.depth = .closest
        #expect(throws: GPUError.badArguments("The pass has no texture for depth.")) { try gpu.submit([GPUPass(target: target, draws: [draw])]) }
        #expect(throws: GPUError.self) { try gpu.makePipeline(GPUPipelineDescriptor(source: Self.flat, vertex: "corner", fragment: "colour", target: .rgba8)) }
        // The device still works afterwards.
        #expect(try gpu.render([GPUDraw(pipeline, instanceCount: 1, arguments(Self.red))], to: target, clearColor: .zero)[0] == 255)
    }
}

@Suite("Ownership")
struct OwnershipTests {
    static let source = PictureTests.head + """
        struct Step { const device uint* from; device uint* to; uint add; };
        kernel void step(uint3 at [[thread_position_in_grid]], constant Step& a [[buffer(0)]]) {
            uint x = a.from[at.x];
            for (uint i = 0; i < 200; i++) x = x * 1664525u + 1013904223u;      // so that others can overtake it
            a.to[at.x] = a.from[at.x] + a.add + (x == 12345u ? 1 : 0);
        }
        struct Sum { const device uint* a; const device uint* b; device uint* to; };
        kernel void sum(uint3 at [[thread_position_in_grid]], constant Sum& s [[buffer(0)]]) { s.to[at.x] = s.a[at.x] + s.b[at.x]; }
        struct Count { device uint* to; };
        kernel void count(uint3 at [[thread_position_in_grid]], constant Count& s [[buffer(0)]]) { s.to[at.x] = at.x == 0 ? 2 : 1; }
        struct Loose { device uint* from; device uint* to; uint add; };
        kernel void loose(uint3 at [[thread_position_in_grid]], constant Loose& a [[buffer(0)]]) { a.to[at.x] = a.from[at.x] + a.add; }
        """
    let gpu: MetalDevice, step: GPUKernel, sum: GPUKernel
    init() throws { gpu = try MetalDevice(); step = try gpu.makeKernel(source: Self.source, function: "step"); sum = try gpu.makeKernel(source: Self.source, function: "sum") }

    @Test("The order follows from what is read and written")
    func order() async throws {
        let n = 200_000, start = [UInt32](repeating: 1, count: n)
        let first = try GPUUniqueArray(start.span, on: gpu)
        var a = try GPUUniqueArray<UInt32, _>(count: n, on: gpu), b = try GPUUniqueArray<UInt32, _>(count: n, on: gpu), c = try GPUUniqueArray<UInt32, _>(count: n, on: gpu)
        for round in 0..<20 {
            try await gpu.perform { work throws(GPUError) in
                try work.run(step, count: n) { $0.reads(first); $0.writes(&a); $0.value(UInt32(round)) }
                try work.run(step, count: n) { $0.reads(first); $0.writes(&b); $0.value(UInt32(10)) }
                try work.run(sum, count: n) { $0.reads(a); $0.reads(b); $0.writes(&c) }
                try work.run(step, count: n) { $0.reads(c); $0.writes(&a); $0.value(UInt32(100)) }
                try work.run(sum, count: n) { $0.reads(a); $0.reads(c); $0.writes(&b) }
            }
            let right = 2 * UInt32(12 + round) + 100
            #expect(try b.withSpan { s in s.indices.allSatisfy { s[$0] == right } })
        }
    }
    @Test("Parts of one array at the same time, and jobs as large as those before them say")
    func parts() throws {
        let n = 1000, count = try gpu.makeKernel(source: Self.source, function: "count")
        let ones = try GPUUniqueArray([UInt32](repeating: 1, count: n).span, on: gpu)
        var out = try GPUUniqueArray([UInt32](repeating: 0, count: n).span, on: gpu), groups = try GPUUniqueArray([UInt32](repeating: 0, count: 3).span, on: gpu)
        try gpu.performAndWait { work throws(GPUError) in
            for i in 0..<4 { try work.run(step, count: 100) { $0.reads(ones); $0.writes(&out, i * 100..<(i + 1) * 100); $0.value(UInt32(i)) } }
            try work.run(count, count: 3) { $0.writes(&groups) }
            // Two groups, but none if it doesn't wait for the job before.
            try work.run(step, count: .found(groups.array)) { $0.reads(ones); $0.writes(&out, 500...); $0.value(UInt32(9)) }
        }
        let all = try out.values()
        #expect((0..<4).allSatisfy { i in all[i * 100..<(i + 1) * 100].allSatisfy { $0 == UInt32(i + 1) } })
        #expect(all[400..<500].allSatisfy { $0 == 0 } && all[500] == 10 && all[999] == 0)
    }
    @Test("A shader can't write to what it was only given to read")
    func lending() throws {
        let loose = try gpu.makeKernel(source: Self.source, function: "loose")
        let a = try GPUUniqueArray([UInt32](repeating: 1, count: 4).span, on: gpu)
        var b = try GPUUniqueArray<UInt32, _>(count: 4, on: gpu)
        #expect(throws: GPUError.self) { try gpu.performAndWait { work throws(GPUError) in try work.run(loose, count: 4) { $0.reads(a); $0.writes(&b); $0.value(UInt32(1)) } } }
        // With handles it is up to the caller.
        try gpu.wait(for: gpu.submit { c throws(GPUError) in try c.run(GPUJob(loose, count: 4, GPUArguments(a.array, b.array, UInt32(1)))) })
        #expect(try b.values() == [2, 2, 2, 2])
    }
    /// Something with an array, as an app has it.
    final class Model {
        var numbers: GPUUniqueArray<UInt32, MetalDevice>
        init(_ gpu: MetalDevice, count: Int) throws { numbers = try GPUUniqueArray([UInt32](repeating: 0, count: count).span, on: gpu) }
    }
    @Test("Whoever asks for values while the GPU writes them waits for it")
    func waiting() throws {
        let n = 1_000_000, model = try Model(gpu, count: n), ones = try GPUUniqueArray([UInt32](repeating: 1, count: n).span, on: gpu)
        var last: UInt32 = 0
        try gpu.performAndWait { work throws(GPUError) in
            for i in 0..<20 { try work.run(step, count: n) { $0.reads(ones); $0.writes(&model.numbers); $0.value(UInt32(i)) } }
        } meanwhile: { last = (try? model.numbers.withSpan { $0[n - 1] }) ?? 0 }
        #expect(last == 20)
    }
    @Test("Memory goes back by itself")
    func giving() throws {
        var handle: GPUArray<UInt32>?
        do {
            let a = try GPUUniqueArray(([7, 8, 9] as [UInt32]).span, on: gpu)
            handle = a.array
            #expect(try a.values() == [7, 8, 9] && gpu.values(of: a.array) == [7, 8, 9])
        }
        let gone = try #require(handle)
        #expect(throws: GPUError.badHandle) { try gpu.values(of: gone) }
    }
}
#endif
