// What happens inside of a pass, and what the GPU decides by itself.

#if canImport(Metal)
import GPU
import GPULists
import GPUMetal
import ShaderCommands
import ShaderDialect
import Shaders
import Sync
import Testing

private struct Place: Varyings { var at = float2(); mutating func visit(_ v: inout VaryingVisitor) { v.straight(&at) } }
private struct Surface: Parts { var color = half4(), height = float(); mutating func visit(_ v: inout PartVisitor) { v(&color); v(&height) } }
private let everywhere = Shader.vertex("everywhere") { v in let at = float2(float(v.vertex & 1), float(v.vertex >> 1)); return (float4(at * 2 - 1, 0, 1), Place(at: at)) }

/// Squares of one colour, each at a place of its own.
@Drawing struct Squares {
    let places: Reads<SIMD2<Float>>, color: float4
    struct Corner: Varyings { var number = uint(); mutating func visit(_ v: inout VaryingVisitor) { v.flat(&number) } }
    func corner(_ v: VertexInputs) -> (float4, Corner) {
        let n = v.vertex, at = float2(select(n == 1 || n >= 4, float(1), 0), select(n == 2 || n == 3 || n == 5, float(1), 0))
        return (float4(places[v.instance] + at * 0.5, 0, 1), Corner(number: v.instance))
    }
    func pixel(_ p: FragmentInputs, _ c: Corner) -> float4 { color * (float(c.number) + 1) }
}
/// Draws only what lies to the right, without asking the program.
@Kernel struct Cull {
    let places: Reads<SIMD2<Float>>, draws: DrawList, look: DrawPipeline, given: Reads<UInt8>
    @OnGPU func body(_ t: KernelInputs) {
        let draw = draws[t.index]
        if places[t.index].x >= 0 { draw.use(look); draw.give(given); draw.corners(6, firstInstance: t.index) } else { draw.leave() }
    }
}
@Kernel struct Plan {
    let jobs: DispatchList, scale: KernelPipeline, given: Reads<UInt8>
    func body(_ t: KernelInputs) { let job = jobs[t.index]; job.use(scale); job.give(given); job.wait(); job.threads(uint3(t.index + 1, 1, 1), group: uint3(1, 1, 1)) }
}
@Kernel struct Shade {
    struct Hit: Parts { var x = float(), lamp = Reads<Float>(); mutating func visit(_ v: inout PartVisitor) { v(&x); v(&lamp) } }
    let materials: Functions<Hit, float>, lamps: Reads<Float>, out: Writes<Float>
    func body(_ t: KernelInputs) { out[t.own] = materials[t.index % 3](Hit(x: float(t.index), lamp: lamps)) }
}
@Kernel struct Speak {
    let from: Reads<Float>
    func body(_ t: KernelInputs) { If(from[t.index] > 2) { note("\(from[t.index]) at \(t.index)") } }
}

@Suite("Passes and lists") struct PassTests {
    private func floats(_ gpu: MetalDevice, _ t: GPUTexture) throws -> [SIMD4<Float>] { try gpu.pixels(of: t).withUnsafeBytes { unsafe Array($0.bindMemory(to: SIMD4<Float>.self)) } }

    @Test("Pixels keep something on the chip, and a kernel works on it", arguments: ways) func tiles(_ metal4: Bool) throws {
        let gpu = try MetalDevice(metal4: metal4)
        let fill = Shader.fragment("fill", of: Place.self) { f, v in Targets(float4(0, 0, 0, 1)).keeping(Surface(color: half4(1, 0.5, 0, 1), height: v.at.x)) }
        let light = Shader.kernel("light") { t in
            let strength = t.value(float.self), all = TileMemory<Surface>(), colors = TileColor<float4>(), s = all[t.pixel]
            let sum = t.tileRoom(uint.self, count: 4)
            If(s.height > 0.5) { sum.atomic(0).add(1) }
            colors[t.pixel] = float4(s.color) * strength + float4(0, 0, s.height, 0)
        }
        let begin = Shader.kernel("begin") { t in let all = t.tileRoom(uint.self, count: 4); If(t.indexInGroup == 0) { all.atomic(0).store(0) } }
        let shows = Shader.fragment("shows") { f in f.painted(float4.self) + float4(0, 0, 0, float(f.tileRoom(uint.self, count: 4)[0 as uint])) }
        let target = try gpu.makeTexture(width: 64, height: 64, format: .rgba32Float), formats = [GPUPixelFormat.rgba32Float]
        let first = try gpu.makePipeline(GPUPipelineDescriptor(vertex: everywhere, fragment: fill, targets: formats, blending: .replace)), last = try gpu.makePipeline(GPUPipelineDescriptor(vertex: everywhere, fragment: shows, targets: formats, blending: .replace))
        let begins = try gpu.makeTileKernel(begin, targets: formats), lights = try gpu.makeTileKernel(light, targets: formats)
        var targets = GPUTargets(target, clearColor: .zero)
        targets.tile = try gpu.makeTile(for: [first, last], [begins, lights])
        #expect(targets.tile == GPUTile(width: 32, height: 16, bytesPerPixel: 32, rooms: [16]))
        try gpu.wait(for: gpu.submit { c throws(GPUError) in
            try c.draw(into: targets) { d throws(GPUError) in
                try d.run(begins, GPUArguments())
                try d.draw(GPUDraw(first, instanceCount: 1, GPUArguments()))
                try d.run(lights, GPUArguments(Float(3)))
                try d.draw(GPUDraw(last, instanceCount: 1, GPUArguments()))
            }
        })
        let all = try floats(gpu, target), a = all[0], b = all[63]
        #expect(a.x == 3 && a.y == 1.5 && abs(a.z - 0.5 / 64) < 1e-6 && a.w == 3)
        #expect(b.x == 3 && abs(b.z - 63.5 / 64) < 1e-6 && b.w == 3 + 512)
        #expect(throws: GPUError.self) { try gpu.submit { c throws(GPUError) in try c.draw(into: target, clearColor: nil) { d throws(GPUError) in try d.run(lights, GPUArguments(Float(3))) } } }
    }
    @Test("The GPU decides what is drawn", arguments: ways) func culling(_ metal4: Bool) async throws {
        let gpu = try MetalDevice(metal4: metal4), cull = try gpu.makeKernel(Cull.self), target = try gpu.makeTexture(width: 4, height: 4, format: .rgba32Float)
        var d = GPUPipelineDescriptor(vertex: Squares.corners, fragment: Squares.pixels, targets: [.rgba32Float], blending: .replace)
        d.isForCommands = true
        let look = try gpu.makePipeline(d), places = try gpu.makeArray([[-1, -1], [0, 0], [-0.5, 0], [0, -1]] as [SIMD2<Float>]), draws = try gpu.makeList(of: Draws.self, count: 4)
        let given = try gpu.makeArguments(GPUArguments(places, SIMD4<Float>(1, 0, 0, 1)), for: look)
        #expect(throws: GPUError.self) { try gpu.makeArguments(GPUArguments(places), for: look) }
        try await gpu.finish(gpu.submit { c throws(GPUError) in
            try c.run(cull(count: 4, places: places, draws: draws, look: GPUCommandPipeline(look), given: given))
            try c.draw(into: target, clearColor: .zero) { d throws(GPUError) in try d.draw(draws) }
        })
        let red = try floats(gpu, target).map(\.x)
        // Number 1 is above on the right, and number 3 is below it. The others are on the left.
        #expect(Set(red) == [0, 2, 4] && red[0] == 0 && red[2] == 0 && red[6] == 2 && red[14] == 4, "\(red)")
        gpu.release(draws)
    }
    @Test("The GPU decides which jobs there are", arguments: ways) func jobs(_ metal4: Bool) async throws {
        let gpu = try MetalDevice(metal4: metal4), plan = try gpu.makeKernel(Plan.self), list = try gpu.makeList(of: Dispatches.self, count: 3), sums = try gpu.makeArray([0, 0, 0, 0] as [UInt32])
        var d = GPUKernelDescriptor(.kernel("adds") { t in t.shares(uint.self).atomic(t.index).add(1) })
        d.isForCommands = true
        let adds = try gpu.makeKernel(d), given = try gpu.makeArguments(GPUArguments(sums), for: adds)
        try await gpu.finish(gpu.submit { c throws(GPUError) in
            try c.run(plan(count: 3, jobs: list, scale: GPUCommandPipeline(adds), given: given))
            try c.run(list)
            try c.run(list, 1..<2)
        })
        #expect(try gpu.values(of: sums) == [4, 3, 1, 0])
    }
    @Test("A kernel calls functions by number", arguments: ways) func functions(_ metal4: Bool) async throws {
        let gpu = try MetalDevice(metal4: metal4)
        let twice = Shader.function("twice", of: Shade.Hit.self) { $0.x * 2 }, lit = Shader.function("lit", of: Shade.Hit.self) { $0.lamp[uint($0.x)] }, none = Shader.function("none", of: Shade.Hit.self) { _ in float(-1) }
        let shade = try gpu.makeKernel(Shade.self, calling: [twice.shader, lit.shader, none.shader]), lamps = try gpu.makeArray((0..<6).map { Float($0) * 100 }), out = try gpu.makeArray(of: Float.self, count: 6)
        let materials = try gpu.makeFunctions([twice, lit, none], for: shade.kernel), others = try gpu.makeFunctions([none, twice], for: shade.kernel)
        try await gpu.run(shade(count: 6, materials: materials, lamps: lamps, out: out))
        #expect(try gpu.values(of: out) == [0, 100, -1, 6, 400, -1])
        try await gpu.run(shade(count: 6, materials: others, lamps: lamps, out: out))
        #expect(try gpu.values(of: out) == [-1, 2, 4, -1, 8, 10])
        let fourth = Shader.function("fourth", of: Shade.Hit.self) { $0.x }
        #expect(throws: GPUError.self) { try gpu.makeFunctions([fourth], for: shade.kernel) }
        #expect(throws: GPUError.self) { try gpu.makeKernel(Shade.self, calling: [twice.shader, twice.shader]) }
        gpu.release(materials)
    }
    @Test("Pixels call functions by number") func painted() throws {
        let gpu = try MetalDevice(), red = Shader.function("red", of: float.self) { x in float4(x, 0, 0, 1) }, blue = Shader.function("blue", of: float.self) { x in float4(0, 0, x, 1) }
        let pixel = Shader.fragment("chooses", of: Place.self) { f, v in f.next(Functions<float, float4>.self)[uint(v.at.x * 2)](v.at.x) }
        var d = GPUPipelineDescriptor(vertex: everywhere, fragment: pixel, targets: [.rgba32Float], blending: .replace)
        d.functions = [red.shader, blue.shader]
        let p = try gpu.makePipeline(d), all = try gpu.makeFunctions([red, blue], for: p), target = try gpu.makeTexture(width: 4, height: 1, format: .rgba32Float)
        try gpu.wait(for: gpu.submit { c throws(GPUError) in try c.draw(into: target, clearColor: nil) { d throws(GPUError) in try d.draw(GPUDraw(p, instanceCount: 1, GPUArguments(all))) } })
        #expect(try floats(gpu, target) == [[0.125, 0, 0, 1], [0.375, 0, 0, 1], [0, 0, 0.625, 1], [0, 0, 0.875, 1]])
    }
    @Test("Shaders write lines", arguments: ways) func notes(_ metal4: Bool) async throws {
        let lines = Mutex<[String]>([]), gpu = try MetalDevice(metal4: metal4, notes: { line, by in lines.withLock { $0.append("\(by): \(line)") } }), speak = try gpu.makeKernel(Speak.self)
        try await gpu.run(speak(count: 4, from: gpu.makeArray([1, 2.5, 2, 4] as [Float])))
        for _ in 0..<100 where lines.withLock({ $0.count }) < 2 { try await Task.sleep(for: .milliseconds(10)) }
        #expect(lines.withLock { Set($0) } == ["Speak: 2.500000 at 1", "Speak: 4.000000 at 3"])
    }
    @Test("Each sample of a pixel") func samples() async throws {
        let gpu = try MetalDevice()
        var d = GPUTextureDescriptor(width: 4, height: 4, format: .rgba32Float)
        d.sampleCount = 4
        let many = try gpu.makeTexture(d), slope = Shader.vertex("slope") { v in let at = float2(float(v.vertex & 1), float(v.vertex >> 1)); return float4(at.x * 2.5 - 1, at.y * 2 - 1, 0, 1) }
        var p = GPUPipelineDescriptor(vertex: slope, fragment: .fragment("white") { _ in float4(1, 1, 1, 1) }, targets: [.rgba32Float], blending: .replace)
        p.sampleCount = 4
        let draws = try gpu.makePipeline(p), counts = try gpu.makeKernel(.kernel("counts") { t in
            let from = t.next(TextureSamples<Float>.self), out = t.writes(float.self), at = uint2(t.index % 4, t.index / 4)
            out[t.own] = (0..<4).reduce(float(0)) { $0 + from[at, sample: uint(UInt32($1))].x }
        }), out = try gpu.makeArray(of: Float.self, count: 16)
        try await gpu.finish(gpu.submit { c throws(GPUError) in
            try c.draw(into: many, clearColor: .zero) { d throws(GPUError) in try d.draw(GPUDraw(draws, .triangles, vertexCount: 3, instanceCount: 1, GPUArguments())) }
            try c.run(counts, count: 16, many, out)
        })
        let found = try gpu.values(of: out)
        #expect(Set(found).isSubset(of: [0, 1, 2, 3, 4]) && found.contains(4) && found.contains(0) && found.contains { $0 > 0 && $0 < 4 }, "\(found)")
    }
}
#endif
