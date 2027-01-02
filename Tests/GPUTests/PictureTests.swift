import GPU
import ShaderDialect
import Shaders
import Testing
#if canImport(Metal)
import GPUMetal
import Metal

@Suite("Pictures")
struct PictureTests {
    /// A square from corner to corner, as far away as it is told.
    struct Flat: Sendable { let color: float4, area: float4, depth: float; init(_ p: some ShaderInputs) { color = p.value(); area = p.value(); depth = p.value() } }
    static let corner = Shader.vertex("corner") { v in let a = Flat(v); return float4(select(v.vertex & 1 != 0, a.area.z, a.area.x), select(v.vertex & 2 != 0, a.area.w, a.area.y), a.depth, 1) }
    static let color = Shader.fragment("color") { Flat($0).color }
    static let both = Shader.fragment("both") { p in let a = Flat(p); return Targets(a.color, uint(a.area.z * 7)) }
    static let all = SIMD4<Float>(-1, -1, 1, 1), left = SIMD4<Float>(-1, -1, 0, 1)
    static let red = SIMD4<Float>(1, 0, 0, 1), green = SIMD4<Float>(0, 1, 0, 1), blue = SIMD4<Float>(0, 0, 1, 1)

    func arguments(_ color: SIMD4<Float>, _ area: SIMD4<Float> = all, depth: Float = 0) -> GPUArguments { GPUArguments(color, area, depth) }
    func pixel(_ all: [UInt8], _ x: Int, _ y: Int, width: Int) -> [UInt8] { Array(all[(y * width + x) * 4..<(y * width + x) * 4 + 4]) }

    @Test("What is closer stays, whichever comes first", arguments: [GPUTextureDescriptor.Storage.gpuOnly, .passOnly], ways)
    func depth(_ storage: GPUTextureDescriptor.Storage, _ metal4: Bool) throws {
        let gpu = try MetalDevice(metal4: metal4)
        let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(vertex: Self.corner, fragment: Self.color, targets: [.rgba8], depth: .depth32Float))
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

    /// Where each pixel is in the picture, and where the map says that it is.
    @Kernel struct Places {
        let drawn: Texture<Float>, map: RateMap, out: Writes<SIMD4<Float>>, width: uint
        func body(_ t: KernelInputs) {
            let at = uint2(t.index % width, t.index / width), drawn = drawn.read(at), place = map.inPicture(drawn.zw)
            // The last ones may lie outside of it, and nobody draws there.
            let isInside = drawn.z > 0
            out[t.own] = float4(drawn.xy - place, map.asDrawn(place) - float2(at) - 0.5) * float(isInside)
        }
    }
    /// What a picture has between its pixels.
    @Kernel struct Between {
        let picture: Texture<Float>, how: Sampler, out: Writes<Float>, size: uint2
        func body(_ t: KernelInputs) { out[t.own] = picture.sample(float2(uint2(t.index % size.x, t.index / size.x)) / float2(size), how, level: 0).x * 255 }
    }
    @Test("An array is a picture", arguments: ways) func arrays(_ metal4: Bool) async throws {
        let gpu = try MetalDevice(metal4: metal4), (width, height, row) = (19, 6, 32), all = try gpu.makeArray(of: UInt8.self, count: 16 + row * height), bytes = all[16...]
        let seen = try gpu.makeTexture(GPUTextureDescriptor(width: width, height: height, format: .r8), in: bytes, bytesPerRow: row)
        let between = try gpu.makeKernel(Between.self), how = try gpu.makeSampler(GPUSamplerDescriptor()), out = try gpu.makeArray(of: Float.self, count: width * height)
        for turn in 0..<2 {
            // The second time only the numbers change, and the picture is the same one.
            func value(_ x: Int, _ y: Int) -> Int { turn == 0 ? x * 5 + y * 20 : 200 - x * 7 - y * 10 }
            try gpu.withContents(of: bytes) { for y in 0..<height { for x in 0..<row { $0[y * row + x] = x < width ? UInt8(value(x, y)) : 255 } } }
            try await gpu.finish(gpu.submit { c throws(GPUError) in try c.run(between(count: width * height, picture: seen, how: how, out: out, size: [UInt32(width), UInt32(height)])) })
            let found = try gpu.values(of: out)
            for y in 0..<height { for x in 0..<width {
                // The corner of a pixel is between it and those before.
                let (a, b) = (max(x - 1, 0), max(y - 1, 0)), expected = Float(value(a, b) + value(x, b) + value(a, y) + value(x, y)) / 4
                #expect(abs(found[y * width + x] - expected) < 0.6)
            } }
        }
        #expect(try gpu.pixels(of: seen)[0..<2] == [200, 193])
        // A row that is too short, one that begins at an odd place, and one row too many.
        for (w, h, at, row) in [(33, 2, 0, 32), (19, 2, 0, 24), (19, 2, 3, 32), (19, 8, 0, 32)] {
            #expect(throws: GPUError.self) { try gpu.makeTexture(GPUTextureDescriptor(width: w, height: h, format: .r8), in: all[at...], bytesPerRow: row) }
        }
        // Rows that lie closer together than in the array.
        let close = (0..<7 * 3).map { UInt8($0) }
        try gpu.write(close.span.bytes, bytesPerRow: 7, to: bytes, bytesPerRow: row)
        #expect(try gpu.withContents(of: bytes) { [$0[0], $0[6], $0[row], $0[2 * row + 6]] } == [0, 6, 7, 20])
        // Who gives the picture back keeps the array.
        gpu.release(seen)
        #expect(try gpu.withContents(of: bytes) { $0[1] } == 1)
    }
    /// Paints where in the picture each pixel is.
    @Drawing struct Where {
        let size: float2
        struct Corner: Varyings { var at = float2(); mutating func visit(_ v: inout VaryingVisitor) { v.straight(&at) } }
        func corner(_ v: VertexInputs) -> (float4, Corner) { let at = float2(float(v.vertex & 1), float(v.vertex >> 1)) * 2; return (float4(at.x * 2 - 1, 1 - at.y * 2, 0, 1), Corner(at: at * size)) }
        func pixel(_ p: FragmentInputs, _ c: Corner) -> float4 { float4(c.at, p.position.xy) }
    }
    @Test("Fewer pixels are drawn at the edge, and shaders know where they belong", arguments: ways)
    func rates(_ metal4: Bool) async throws {
        let gpu = try MetalDevice(metal4: metal4), map = try gpu.makeRateMap(width: 256, height: 128, [GPURates(across: [0.25, 1, 1, 0.25], down: [0.5, 1, 0.5])]), size = map.drawn[0]
        #expect(size.x < 256); #expect(size.y < 128)
        let paint = try gpu.makePipeline(Where.self, target: .rgba32Float, blending: .replace)
        let small = try gpu.makeTexture(width: size.x, height: size.y, format: .rgba32Float), out = try gpu.makeArray(of: SIMD4<Float>.self, count: size.x * size.y), places = try gpu.makeKernel(Places.self)
        var targets = GPUTargets(small, clearColor: .zero)
        targets.rates = map
        try await gpu.finish(gpu.submit { [targets] c throws(GPUError) in
            try c.draw(into: targets) { d throws(GPUError) in try d.draw(paint(count: 3, size: [256, 128])) }
            try c.run(places(count: size.x * size.y, drawn: small, map: map, out: out, width: UInt32(size.x)))
        })
        let wrong = try gpu.values(of: out, repeating: .zero)
        #expect(wrong.allSatisfy { max(abs($0.x), abs($0.y)) < 0.02 && max(abs($0.z), abs($0.w)) < 0.02 })
        targets.colors[0].texture = try gpu.makeTexture(width: 16, height: 16, format: .rgba32Float)
        func draw() throws { try gpu.submit { [targets] c throws(GPUError) in try c.draw(into: targets) { d throws(GPUError) in d.clip(x: 0, y: 0, width: 1, height: 1) } } }
        #expect(throws: GPUError.self) { try draw() }
        gpu.release(map)
        #expect(throws: GPUError.badHandle) { try draw() }
    }

    @Test("Draws go where others have left a number", arguments: ways)
    func stencil(_ metal4: Bool) throws {
        let gpu = try MetalDevice(metal4: metal4)
        let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(vertex: Self.corner, fragment: Self.color, targets: [.rgba8], depth: .depth32FloatStencil8))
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

    @Test("Edges between pixels are smooth with several samples", arguments: ways)
    func samples(_ metal4: Bool) throws {
        let gpu = try MetalDevice(metal4: metal4)
        var p = GPUPipelineDescriptor(vertex: Self.corner, fragment: Self.color, targets: [.rgba8])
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

    @Test("One pass fills two textures, and colours come together as they are told", arguments: ways)
    func targets(_ metal4: Bool) throws {
        let gpu = try MetalDevice(metal4: metal4)
        let a = try gpu.makeTexture(width: 2, height: 2, format: .rgba8), b = try gpu.makeTexture(width: 2, height: 2, format: .r32UInt)
        let both = try gpu.makePipeline(GPUPipelineDescriptor(vertex: Self.corner, fragment: Self.both, targets: [.rgba8, .r32UInt], blending: .add))
        let dim = try gpu.makePipeline(GPUPipelineDescriptor(vertex: Self.corner, fragment: Self.color, targets: [.rgba8], blending: .multiply))
        try gpu.wait(for: gpu.submit { c throws(GPUError) in
            try c.draw(into: GPUTargets(colors: [.init(a, clear: Self.blue), .init(b, clear: .zero)])) { p throws(GPUError) in try p.draw(GPUDraw(both, instanceCount: 1, arguments(Self.red))) }
            try c.draw(into: a, clearColor: nil) { p throws(GPUError) in try p.draw(GPUDraw(dim, instanceCount: 1, arguments([1, 1, 0, 1]))) }
        })
        #expect(try gpu.pixels(of: a) == Array(repeating: [255, 0, 0, 255], count: 4).flatMap { $0 })
        #expect(try gpu.pixels(of: b) == Array(repeating: [7, 0, 0, 0], count: 4).flatMap { $0 })
    }

    @Test("Corners by number, the side one sees, and a part of the picture", arguments: ways)
    func indices(_ metal4: Bool) throws {
        let gpu = try MetalDevice(metal4: metal4)
        let corner = Shader.vertex("corner") { v in float4(v.reads(float2.self)[v.vertex], float2(0, 1)) }, white = Shader.fragment("white") { _ in float4(1) }
        let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(vertex: corner, fragment: white, target: .r8))
        let corners: [SIMD2<Float>] = [[-1, -1], [-1, 1], [1, 1], [1, -1]], round: [UInt16] = [9, 0, 1, 2, 0, 2, 3], other: [UInt32] = [0, 2, 1, 0, 3, 2]
        let a = GPUArguments(try gpu.makeArray(corners.span)), small = try gpu.makeArray(round.span), large = try gpu.makeArray(other.span)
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

    @Test("Smaller levels, layers and samplers", arguments: ways)
    func levels(_ metal4: Bool) throws {
        let gpu = try MetalDevice(metal4: metal4)
        let look = Shader.kernel("look") { p in
            let first = p.next(Layers<Texture<Float>>.self), second = p.next(Layers<Texture<Float>>.self), smooth = p.sampler(), out = p.writes(float4.self)
            let a = first[p.index & 1].sample(float2(0.5), smooth, level: 1), b = second[p.index & 1].sample(float2(0.5), smooth, level: 1)
            out[p.own] = select(p.index < 2, a, b)
        }
        var d = GPUTextureDescriptor(width: 4, height: 4, format: .rgba8)
        #expect(d.allLevels == 3)
        d.shape = .layers(2); d.levels = d.allLevels; d.storage = .gpuOnly
        let first = try gpu.makeTexture(d), second = try gpu.makeTexture(d)
        let from = try gpu.makeArray(of: UInt8.self, count: 64), back = try gpu.makeArray(of: UInt8.self, count: 16), out = try gpu.makeArray(of: SIMD4<Float>.self, count: 4)
        // Half black and half white, so that the smaller ones are grey where a sampler looks between pixels.
        let half: [UInt8] = (0..<64).map { ($0 / 4) % 4 < 2 ? 0 : 255 }
        try gpu.write(half.span, to: from)
        let light = try gpu.makeArray([UInt8](repeating: 255, count: 64).span)
        let smooth = try gpu.makeSampler(GPUSamplerDescriptor(.linear))
        #expect(try gpu.makeSampler(GPUSamplerDescriptor(.linear)) == smooth && gpu.makeSampler(GPUSamplerDescriptor(.nearest)) != smooth)
        let kernel = try gpu.makeKernel(look)
        try gpu.wait(for: gpu.submit { c throws(GPUError) in
            for (t, l, a) in [(first, 0, from), (first, 1, light), (second, 0, light), (second, 1, from)] { try c.copy(a, bytesPerRow: 16, to: t, level: 0, layer: l) }
            try c.makeLevels(of: first); try c.makeLevels(of: second)
            try c.run(GPUJob(kernel, count: 4, GPUArguments(first, second, smooth, out)))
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

    /// A square of two triangles, one unit of `width` wide.
    static func square(_ out: Mesh<Nothing, Nothing>, _ at: uint, left: float, width: float, triangles: uint = 2) {
        If(at < 4) { out.setCorner(at, at: float4(select(at & 1 != 0, left + width, left), select(at & 2 != 0, float(1), -1), 0, 1)) }
        If(at < 6) { out.setIndex(at, select(at < 3, at, 6 - at)) }
        If(at == 0) { out.setTriangleCount(triangles) }
    }
    @Test("Meshes make their own triangles, and what Swift knows is a part of the shader", arguments: ways)
    func meshes(_ metal4: Bool) throws {
        let gpu = try MetalDevice(metal4: metal4)
        for (light, isWhole) in [(Float(1), true), (0.6, false)] {
            let squares = Shader.mesh("squares", group: 6, corners: 4, triangles: 2, of: Nothing.self) { p, out in
                let width = p.value(float2.self).x
                Self.square(out, p.indexInGroup, left: width * float(p.group.x) - 1, width: width, triangles: isWhole ? 2 : 1)
            }
            let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(mesh: squares, fragment: .fragment("color") { _ in float(light) }, targets: [.r8])), target = try gpu.makeTexture(width: 8, height: 8, format: .r8)
            // Three of four squares, as many as an array on the GPU says, if it can look there.
            let count = try gpu.makeArray(([3, 1, 1] as [UInt32]).span)
            let out = try gpu.render([GPUDraw(pipeline, count: gpu.abilities.contains(.foundMeshes) ? .found(count) : .exactly([3, 1, 1]), GPUArguments(SIMD2<Float>(0.5, 0)))], to: target, clearColor: .zero)
            let n = out.count { $0 == UInt8((light * 255).rounded()) }
            #expect(isWhole ? n == 48 : (18...30).contains(n))
            #expect(out[7] == 0)
        }
    }

    @Test("Meshes wait for the kernel that says where they are", arguments: ways)
    func meshesAfterKernels(_ metal4: Bool) throws {
        let gpu = try MetalDevice(metal4: metal4)
        let place = try gpu.makeKernel(.kernel("place") { p in
            let to = p.writes(float.self), place = p.value(float.self)
            @Local var x = place
            For(0..<20_000) { _ in x = fract(x * 1.37 + 0.1) }      // so that the mesh can overtake it
            to[p.own] = place + float(x == 0.123)
        })
        let squares = Shader.mesh("squares", group: 6, corners: 4, triangles: 2, of: Nothing.self) { p, out in Self.square(out, p.indexInGroup, left: p.reads(float.self)[4095], width: 1) }
        let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(mesh: squares, fragment: .fragment("color") { _ in float(1) }, targets: [.r8]))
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

    @Test("Refuses what doesn't fit together", arguments: ways)
    func refusals(_ metal4: Bool) throws {
        let gpu = try MetalDevice(metal4: metal4)
        let target = try gpu.makeTexture(width: 2, height: 2, format: .rgba8)
        let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(vertex: Self.corner, fragment: Self.color, target: .rgba8))
        var draw = GPUDraw(pipeline, instanceCount: 1, arguments(Self.red))
        draw.depth = .closest
        #expect(throws: GPUError.badArguments("The pass has no texture for depth.")) { try gpu.submit([GPUPass(target: target, draws: [draw])]) }
        // The device still works afterwards.
        #expect(try gpu.render([GPUDraw(pipeline, instanceCount: 1, arguments(Self.red))], to: target, clearColor: .zero)[0] == 255)
    }
}

@Suite("Ownership")
struct OwnershipTests {
    static let step = Shader.kernel("step") { p in
        let from = p.reads(uint.self), to = p.writes(uint.self), add = p.value(uint.self)
        @Local var x = from[p.index]
        For(0..<200) { _ in x = x * 1_664_525 + 1_013_904_223 }      // so that others can overtake it
        to[p.own] = from[p.index] + add + uint(x == 12345)
    }
    static let sum = Shader.kernel("sum") { p in let a = p.reads(uint.self), b = p.reads(uint.self), to = p.writes(uint.self); to[p.own] = a[p.index] + b[p.index] }
    let gpu: MetalDevice, step: GPUKernel, sum: GPUKernel
    init() throws { gpu = try MetalDevice(); step = try gpu.makeKernel(Self.step); sum = try gpu.makeKernel(Self.sum) }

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
        let n = 1000, count = try gpu.makeKernel(.kernel("count") { p in let to = p.writes(uint.self); to[p.own] = select(p.index == 0, 2, 1) })
        let ones = try GPUUniqueArray([UInt32](repeating: 1, count: n).span, on: gpu)
        var out = try GPUUniqueArray([UInt32](repeating: 0, count: n).span, on: gpu), groups = try GPUUniqueArray([UInt32](repeating: 0, count: 3).span, on: gpu)
        try gpu.performAndWait { work throws(GPUError) in
            for i in 0..<4 { try work.run(step, count: 100) { $0.reads(ones); $0.writes(&out, i * 100..<(i + 1) * 100); $0.value(UInt32(i)) } }
            try work.run(count, count: 3) { $0.writes(&groups) }
            // Two groups, but none if it doesn't wait for the job before.
            try work.run(step, count: .found(groups.array)) { $0.reads(ones); $0.writes(&out, 500...); $0.value(UInt32(9)) }
        }
        let all = try out.values()
        for i in 0..<4 { let part = all[i * 100..<i * 100 + 100], right = UInt32(i + 1); #expect(part.allSatisfy { $0 == right }) }
        #expect(all[400..<500].allSatisfy { $0 == 0 } && all[500] == 10 && all[999] == 0)
    }
    @Test("A shader can't write to what it was only given to read")
    func lending() throws {
        let loose = try gpu.makeKernel(.kernel("loose") { p in let from = p.shares(uint.self), to = p.writes(uint.self), add = p.value(uint.self); to[p.own] = from[p.index] + add })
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
