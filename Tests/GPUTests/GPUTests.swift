import GPU
import GPUOnCPU
import Shaders
import Testing
#if canImport(Metal)
import GPUMetal
import Metal
// C has a type of this name too.
typealias uint = Shaders.uint

/// Every test runs with Metal 4 and with what was before it.
let ways = [true, false]
#endif

/// Everybody who does what is in shaders. With arrays, all of them have to find the same.
enum Way: CaseIterable, Sendable {
    #if canImport(Metal)
    case metal4, metal
    #endif
    case processor
    func device(reportsMistakes: Bool = false) throws -> any GPUDevice {
        switch self {
        #if canImport(Metal)
        case .metal4, .metal: try MetalDevice(metal4: self == .metal4, reportsMistakes: reportsMistakes)
        #endif
        case .processor: CPUDevice(reportsMistakes: reportsMistakes)
        }
    }
}

func array<T>(_ type: T.Type = T.self, at place: UInt64 = 64, count: Int = 3) -> GPUArray<T> { GPUArray(id: 1, pointer: GPUPointer(rawValue: place), count: count) }

@Suite("Arguments")
struct ArgumentTests {
    @Test("They are laid out as the shader expects them")
    func layout() {
        let a = GPUArguments(UInt32(0x0403_0201), array(Float.self, at: 5, count: 7), Float(1), SIMD2<Float>(2, 3), SIMD4<UInt8>(9, 8, 7, 6), SIMD4<Float>(4, 5, 6, 7))
        let bytes = a.bytes
        let all = (0..<bytes.byteCount).map { bytes.load(fromByteOffset: $0, as: UInt8.self) }
        #expect(all.count == 64)
        #expect(Array(all[0..<9]) == [1, 2, 3, 4, 0, 0, 0, 0, 5])
        #expect(Array(all[16..<36]) == [7, 0, 0, 0, 0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64, 9, 8, 7, 6])
    }
    @Test("Shapes are the same for the same arguments")
    func shapes() throws {
        let s = Shader.kernel("f") { p in _ = p.reads(float.self); _ = p.value(uint.self); _ = p.value(uchar4.self); _ = p.texture() }
        let wanted = try GPUSignature([s]), bytes = SIMD4<UInt8>(1, 2, 3, 4), t = GPUTexture(id: 1, address: 3)
        #expect(wanted.description == "an array of Float, UInt32, SIMD4<UInt8>, a texture")
        #expect(wanted.shape == GPUArguments(array(Float.self), UInt32(7), bytes, t).shape && wanted.byteCount == GPUArguments(array(Float.self), UInt32(7), bytes, t).byteCount)
        #expect(wanted.shape != GPUArguments(array(SIMD2<Float>.self), UInt32(1), bytes, t).shape)
        #expect(wanted.shape != GPUArguments(array(Float.self), Float(1), bytes, t).shape)
        #expect(wanted.shape != GPUArguments(UInt32(1), array(Float.self), bytes, t).shape)
        #expect(wanted.shape != GPUArguments(array(Float.self), UInt32(7), bytes).shape)
        #expect(throws: GPUError.self) { try GPUSignature([s, .vertex("g") { p in _ = p.reads(half.self); return float4() }]) }
    }
    @Test("Parts of arrays know where they are")
    func parts() {
        let a = GPUArray<Float>(id: 1, pointer: GPUPointer(rawValue: 1000), count: 10), b = a[2...][1..<4]
        #expect(b.pointer.rawValue == 1012 && b.byteOffset == 12 && b.count == 3)
        #expect(b.bound(to: UInt64.self).count == 1)
    }
}

@Suite("Arrays")
struct ArrayTests {
    static let scale = Shader.kernel("scale") { p in
        let from = p.reads(float.self), to = p.writes(float.self), factor = p.value(float.self)
        to[p.own] = from[p.index] * factor + 1
    }

    @Test("Each sees what those before it have written, and results can be awaited", arguments: Way.allCases)
    func compute(_ way: Way) async throws { try await compute(on: way.device()) }
    private func compute(on gpu: some GPUDevice) async throws {
        let kernel = try gpu.makeKernel(Self.scale)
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

    @Test("Jobs at the same time, copies, and numbers that the GPU finds", arguments: Way.allCases)
    func together(_ way: Way) throws { try together(on: way.device()) }
    private func together(on gpu: some GPUDevice) throws {
        let kernel = try gpu.makeKernel(Self.scale), n = 64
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

    @Test("Running totals are those of a loop", arguments: Way.allCases, [1, 4, 5, 1023, 1024, 1025, 100_000, 1_048_577])
    func scan(_ way: Way, n: Int) throws { try scan(on: way.device(), n: n) }
    private func scan(on gpu: some GPUDevice, n: Int) throws {
        let values = (0..<n).map { UInt32($0 &* 7919 % 9) }, input = try gpu.makeArray(values.span), output = try gpu.makeArray(of: UInt32.self, count: n)
        // The last one that isn't 0: here the order counts.
        let last = GPUMonoid<uint>(identity: 0) { select($1 != 0, $1, $0) }, sum = try GPUScanPipeline(device: gpu, monoid: GPUMonoid<uint>.sum), latest = try GPUScanPipeline(device: gpu, monoid: last)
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

    /// Running totals in one job: each group waits until the one before says what it has.
    /// Each group waits for the one before, but not for ever: where nobody promises that the others go on, a system may end work that takes too long, and that of everybody else with it.
    static func chain(rounds most: Int) -> Shader { .kernel("chain", group: 32) { p in
        let numbers = p.reads(uint.self), totals = p.shares(uint.self), ours = SIMDGroup.sum(numbers[p.index])
        If(p.indexInGroup == 0) {
            @Local var before: uint = 1
            If(p.group.x > 0) {
                @Local var rounds: uint = 0
                Repeat({ before = totals.atomic(p.group.x - 1).load(); rounds += 1 }, while: before & 1 == 0 && rounds < uint(UInt32(most)))
            }
            // The lowest bit says that it is there. Whoever has waited in vain says so, and then nobody behind it waits.
            totals.atomic(p.group.x).store(select(before & 1 == 0 || before == uint(UInt32.max), uint(UInt32.max), (before + ours * 2) | 1))
        }
    } }
    @Test("Groups wait for each other", arguments: Way.allCases, [GPUKernelDescriptor.Waiting.unknown, .seldom, .often])
    func waiting(_ way: Way, _ how: GPUKernelDescriptor.Waiting) throws { try waiting(on: way.device(), how) }
    private func waiting(on gpu: some GPUDevice, _ waiting: GPUKernelDescriptor.Waiting) throws {
        let isSure = gpu.abilities.contains(.waiting), groups = isSure ? 5000 : 500, numbers = (0..<groups * 32).map { UInt32($0 % 7) }, totals = try gpu.makeArray([UInt32](repeating: 0, count: groups).span)
        var k = GPUKernelDescriptor(Self.chain(rounds: isSure ? 1 << 24 : 1 << 10))
        k.waiting = waiting
        let kernel = try gpu.makeKernel(k), x = try gpu.makeArray(numbers.span)
        try gpu.wait(for: gpu.submit { c throws(GPUError) in try c.run(kernel, count: numbers.count, x, totals) })
        var sum: UInt32 = 0
        let right = (0..<groups).map { g in for i in 0..<32 { sum += numbers[g * 32 + i] }; return sum * 2 + 1 }, found = try gpu.values(of: totals)
        if isSure { #expect(found == right) } else { #expect(zip(found, right).allSatisfy { $0 == $1 || $0 == .max }) }
    }
    @Test("It says what it can do", arguments: Way.allCases)
    func abilities(_ way: Way) throws { try abilities(on: way.device()) }
    private func abilities(on gpu: some GPUDevice) throws {
        let d = GPUTextureDescriptor(width: 4, height: 4, format: .rgba8)
        if gpu.abilities.contains(.pictures) { gpu.release(try gpu.makeTexture(d)) } else { #expect(throws: GPUError.unavailable) { try gpu.makeTexture(d) } }
    }

    @Test("What is released while it is taken down stays until it is done", arguments: Way.allCases)
    func releaseEarly(_ way: Way) throws { try releaseEarly(on: way.device()) }
    private func releaseEarly(on gpu: some GPUDevice) throws {
        let kernel = try gpu.makeKernel(Self.scale), n = 50_000, from = try gpu.makeArray([Float](repeating: 1, count: n).span)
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

    private struct Shelf { var books: StoredArray<Float>, number: UInt32, name: SIMD2<Float> }
    private static func words(_ a: StoredArray<Float>, _ n: UInt32) -> [UInt32] { [UInt32(truncatingIfNeeded: a.address), UInt32(a.address >> 32), a.count, n, 0, Float(2 * n).bitPattern] }
    @Test("Arrays can be found in memory, and shaders don't leave them either", arguments: Way.allCases)
    func storedArrays(_ way: Way) throws { try storedArrays(on: way.device()) }
    private func storedArrays(on gpu: some GPUDevice) throws {
        let numbers = (0..<100).map { Float($0) }, all = try gpu.makeArray(numbers.span)
        let shelves = Self.words(all[10..<20].stored, 1) + Self.words(all[40..<43].stored, 2) + Self.words(StoredArray(address: 0, count: 0), 3)
        let shader = Shader.kernel("sums") { p in
            let shelf = p.reads(of: Shelf.self)[p.index], books = shelf.books, pairs = books.bound(to: SIMD2<Float>.self), out = p.shares(float4.self)
            @Local var sum: float = 0
            For(0..<books.count) { sum += books[$0] }
            out[p.index] = float4(sum, books[1000], float(shelf.number) + shelf.name.y, pairs.from(1)[1].x + float(pairs.count) * 1000)
            // Larger than what says that there is none, and arrays in structs that aren't there. Of an array of numbers nobody may take them for addresses.
            let wide = books.bound(to: SIMD4<Float>.self), shelves = books.bound(to: Shelf.self)
            If(books.count == 0) { out[p.index + 3] = float4(wide[7].w, shelves[3].name.y, shelves[3].books[5], float(shelves[3].books.count)) }
        }
        let out = try gpu.makeArray([SIMD4<Float>](repeating: .one, count: 6)), kernel = try gpu.makeKernel(shader)
        let words = try gpu.makeArray(shelves.span), from = words.bound(to: Shelf.self)
        try gpu.wait(for: gpu.submit { c throws(GPUError) in try c.run(kernel, count: 3, from, out) })
        let found = try gpu.values(of: out, repeating: .zero)
        #expect(found[0] == [145, 19, 3, 5014] && found[1] == [123, 42, 6, 1040])
        #expect(found[2] == [0, 0, 9, 0] && found[5] == .zero)
        #expect(all[10..<10].stored.address == 0)
    }

    static let far = Shader.kernel("far") { p in let from = p.reads(float.self), to = p.shares(float.self), by = p.value(uint.self); to[p.index + by] = from[p.index + by] + 1 }
    @Test("An index that there isn't leads nowhere", arguments: Way.allCases)
    func indices(_ way: Way) throws { try indices(on: way.device()) }
    private func indices(on gpu: some GPUDevice) throws {
        let quiet = try gpu.makeKernel(Self.far)
        let all = try gpu.makeArray(([1, 2, 3, 4, 5, 6] as [Float]).span), from = all[..<2], to = all[3..<5]
        try gpu.wait(for: gpu.submit { c throws(GPUError) in try c.run(GPUJob(quiet, count: 2, GPUArguments(from, to, UInt32(1000)))) })
        #expect(try gpu.values(of: all) == [1, 2, 3, 4, 3, 6])
        // Arrays without values give zero, and what is written to them is gone.
        try gpu.wait(for: gpu.submit { c throws(GPUError) in
            try c.run(GPUJob(quiet, count: 2, GPUArguments(from, all[2..<2], UInt32(0)))); try c.run(GPUJob(quiet, count: 2, GPUArguments(all[6...], to, UInt32(0))))
        })
        #expect(try gpu.values(of: all) == [1, 2, 3, 1, 1, 6])
    }

    @Test("If a device is asked to, its shaders tell of an index that there isn't", arguments: Way.allCases)
    func reports(_ way: Way) throws { try reports(on: way.device(reportsMistakes: true)) }
    private func reports(on gpu: some GPUDevice) throws {
        let all = try gpu.makeArray(([1, 2, 3, 4, 5, 6] as [Float]).span), from = all[..<2], to = all[3..<5]
        let strict = try gpu.makeKernel(Self.far)
        for _ in 0..<2 {
            #expect(throws: GPUError.badIndex("far wanted number 7 of array 1, which has 2. It gets an array of Float, an array of Float to write to, UInt32.")) {
                try gpu.wait(for: gpu.submit { c throws(GPUError) in try c.run(GPUJob(strict, count: 1, GPUArguments(from, to, UInt32(7)))) })
            }
        }
        try gpu.wait(for: gpu.submit { c throws(GPUError) in try c.run(GPUJob(strict, count: 2, GPUArguments(from, to, UInt32(0)))) })
    }
}

#if canImport(Metal)
@Suite("Metal")
struct MetalTests {
    struct Look: Sendable {
        var corners: Reads<SIMD4<Float>>, color: float4, picture: Texture<Float>
        init(_ p: some ShaderInputs) { corners = p.reads(float4.self); color = p.value(); picture = p.texture(of: Float.self) }
    }
    static let corner = Shader.vertex("corner") { Look($0).corners[$0.vertex] }
    static let color = Shader.fragment("color") { p in let a = Look(p); return a.color * a.picture[uint2(p.position.xy)].r }
    static let corners: [SIMD4<Float>] = [[-1, -1, 0, 1], [1, -1, 0, 1], [-1, 1, 0, 1], [1, 1, 0, 1]]

    @Test("Draws what arrays and textures say", arguments: ways)
    func draw(_ metal4: Bool) throws {
        let gpu = try MetalDevice(metal4: metal4)
        let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(vertex: Self.corner, fragment: Self.color, target: .rgba8))
        let picture = try gpu.makeTexture(width: 4, height: 2, format: .r8), target = try gpu.makeTexture(width: 4, height: 2, format: .rgba8)
        let light: [UInt8] = [255, 0, 255, 0, 0, 255, 0, 255]
        try gpu.write(light.span, bytesPerRow: 4, to: picture, x: 0, y: 0, width: 4, height: 2)
        let a = GPUArguments(try gpu.temporary(Self.corners.span), SIMD4<Float>(1, 0, 0, 1), picture)
        let pixels = try gpu.render([GPUDraw(pipeline, instanceCount: 1, a)], to: target, clearColor: [0, 0, 1, 1])
        for i in 0..<8 { #expect(Array(pixels[i * 4..<i * 4 + 4]) == [light[i], 0, 255 - (light[i] == 255 ? 255 : 0), 255]) }
        #expect(gpu.lastDuration > 0)
    }

    @Test("Temporary memory isn't used again too early, and what is released stays as long as it is needed", arguments: ways)
    func lifetimes(_ metal4: Bool) throws {
        let gpu = try MetalDevice(metal4: metal4)
        let kernel = try gpu.makeKernel(ArrayTests.scale), n = 50_000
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

    @Test("Passes read what others have drawn, and kernels write into textures", arguments: ways)
    func passes(_ metal4: Bool) throws {
        let gpu = try MetalDevice(metal4: metal4)
        let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(vertex: Self.corner, fragment: Self.color, target: .rgba8))
        let fill = try gpu.makeKernel(.kernel("fill") { p in let to = p.canvas(of: Float.self), light = p.value(float.self); to[p.own] = float4(light, 0, 0, 1) })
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

    @Test("Refuses what is wrong, and says why", arguments: ways)
    func mistakes(_ metal4: Bool) throws {
        let gpu = try MetalDevice(metal4: metal4)
        let array = try gpu.makeArray(of: UInt8.self, count: 16), bytes = [UInt8](repeating: 0, count: 17), texture = try gpu.makeTexture(width: 2, height: 2, format: .r8)
        #expect(throws: GPUError.badHandle) { try gpu.write(bytes.span, to: array) }
        #expect(throws: GPUError.badHandle) { try gpu.write(bytes.span, bytesPerRow: 2, to: texture, x: 1, y: 0, width: 2, height: 2) }
        // The shaders of a pipeline have to want the same.
        #expect(throws: GPUError.self) { try gpu.makePipeline(GPUPipelineDescriptor(vertex: Self.corner, fragment: .fragment("other") { $0.value(float4.self) })) }
        gpu.release(texture)
        #expect(throws: GPUError.badHandle) { try gpu.pixels(of: texture) }
        #expect(try gpu.makeTexture(width: 1, height: 1, format: .r8) != texture)

        let kernel = try gpu.makeKernel(ArrayTests.scale), floats = try gpu.makeArray(of: Float.self, count: 4), pairs = try gpu.makeArray(of: SIMD2<Float>.self, count: 4)
        for wrong in [GPUArguments(floats, floats), GPUArguments(floats, floats, UInt32(1)), GPUArguments(floats, pairs, Float(1)), GPUArguments(floats, Float(1), floats)] {
            #expect(throws: GPUError.badArguments("The shader wants an array of Float, an array of Float to write to, Float.")) { try gpu.submit { c throws(GPUError) in try c.run(GPUJob(kernel, count: 1, wrong)) } }
        }
        #expect(throws: GPUError.badArguments("5 threads write 1 values each into an array of 4.")) { try gpu.submit { c throws(GPUError) in try c.run(GPUJob(kernel, count: 5, GPUArguments(floats, floats, Float(1)))) } }
        // It works on afterwards.
        try gpu.wait(for: gpu.submit { c throws(GPUError) in try c.run(GPUJob(kernel, count: 4, GPUArguments(floats, floats, Float(1)))) })
        #expect(try gpu.values(of: floats) == [1, 1, 1, 1])
    }

    @Test("Queues work at the same time, and wait for each other when they are told", arguments: ways)
    func queues(_ metal4: Bool) async throws {
        let gpu = try MetalDevice(metal4: metal4), n = 200_000
        let slow = try gpu.makeKernel(.kernel("slow") { p in
            let from = p.reads(uint.self), to = p.writes(uint.self)
            @Local var x = from[p.index]
            For(0..<2000) { _ in x = x * 1_664_525 + 1_013_904_223 }
            to[p.own] = from[p.index] + 1 + uint(x == 12345)
        })
        let ones = try gpu.makeArray([UInt32](repeating: 1, count: n).span), a = try gpu.makeArray(of: UInt32.self, count: n), b = try gpu.makeArray(of: UInt32.self, count: n), c = try gpu.makeArray(of: UInt32.self, count: n)
        try gpu.write([UInt32](repeating: 0, count: n).span, to: b)
        let first = try gpu.submit { k throws(GPUError) in try k.run(GPUJob(slow, count: n, GPUArguments(ones, a))) }
        // A queue that comes later can wait for what was there before it.
        let second = try gpu.makeQueue(), third = try gpu.makeQueue()
        let middle = try gpu.submit(on: second, after: [first]) { k throws(GPUError) in try k.run(GPUJob(slow, count: n, GPUArguments(a, b))) }
        let last = try gpu.submit(on: third, after: [first, middle]) { k throws(GPUError) in try k.run(GPUJob(slow, count: n, GPUArguments(b, c))) }
        // What is released stays until all of them are done.
        for x in [a, b] { gpu.release(x) }
        try await gpu.finish(last)
        #expect(try gpu.values(of: c).allSatisfy { $0 == 4 })
        #expect(gpu.behind == 0)
        // Something short needn't wait for something long in another queue. When the GPU has much else to do it may happen nevertheless, but not always.
        let out = try gpu.makeArray(of: UInt32.self, count: 8)
        var overtook = false
        for _ in 0..<20 where !overtook {
            let long = try gpu.submit { k throws(GPUError) in for _ in 0..<40 { try k.run(slow, count: n, ones, c) } }
            try gpu.wait(for: gpu.submit(on: second) { k throws(GPUError) in try k.run(slow, count: 8, ones, out) })
            overtook = gpu.behind == 1
            try gpu.wait(for: long)
        }
        #expect(overtook)
    }
}
#endif
