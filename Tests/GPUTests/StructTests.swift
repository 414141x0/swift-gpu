// Shaders as structs, which are checked by the compiler.

import GPU
import GPUMetal
import ShaderDialect
import Shaders
import Testing

@Kernel struct Scale {
    /// What comes from elsewhere, and where it goes.
    let from: Reads<Float>, to: Writes<Float>, factor: float
    static let most: Float = 1000
    @OnGPU func body(_ thread: KernelInputs) {
        var x = from[thread.index] * factor
        if x > float(Self.most) { x = 0 }
        to[thread.own] = x
    }
}
/// All kinds of arguments, over several lines, and threads that share memory.
@Kernel(group: 8) struct Mixture<T: HostNumber & BitwiseCopyable> {
    @Storable struct Row: BitwiseCopyable { var low: SIMD2<Float>, high: UInt32 }
    let rows: Reads<Row>
    let totals: Shares<UInt32>,
        extra: Reads<T>
    let picture: Texture<Float>; let canvas: Canvas<Float>
    let shift: uint2
    let isNothing = false, count: uint
    func body(_ thread: KernelInputs) {
        let row = rows[thread.index & 1]
        totals.atomic(0).add(row.high + shift.x)
        canvas[thread.position.xy] = picture[uint2(0, 0)] + float4(row.low.y)
        If(thread.index == 0) { totals[1] = extra.count + shift.y + count }
    }
}
@Drawing struct Halves {
    let colors: Reads<SIMD4<Float>>, border: float
    struct Corner: Varyings { var at = float(); mutating func visit(_ v: inout VaryingVisitor) { v.straight(&at) } }
    func corner(_ v: VertexInputs) -> (float4, Corner) { let p = float2(float(v.vertex & 1), float(v.vertex >> 1)) * 2 - 1; return (float4(p, 0, 1), Corner(at: p.x)) }
    func pixel(_ p: FragmentInputs, _ c: Corner) -> float4 { colors[select(c.at < border, uint(0), 1)] }
}

/// Circles of one of many pictures. That of the README, with pictures.
@Drawing struct Dots {
    let centers: Reads<SIMD2<Float>>, pictures: Textures<Float>, radius: float, color: float4

    struct Corner: Varyings {
        var place = float2(), number = uint()
        mutating func visit(_ v: inout VaryingVisitor) { v.straight(&place); v.flat(&number) }
    }
    func corner(_ v: VertexInputs) -> (float4, Corner) {
        let place = float2(float(v.vertex & 1), float(v.vertex >> 1)) * 2 - 1
        return (float4(centers[v.instance] + place * radius, 0, 1), Corner(place: place, number: v.instance))
    }
    func pixel(_ p: FragmentInputs, _ c: Corner) -> float4 {
        let far = length(c.place)
        return color * pictures[c.number].sample(c.place) * saturate((1 - far) / fwidth(far))
    }
}

@Suite("Shaders as structs") struct StructTests {
    @Test("A kernel is called with what its constants say") func kernels() async throws {
        let gpu = try MetalDevice(), scale = try gpu.makeKernel(Scale.self)
        let from = try gpu.makeArray(([1, 2, 3, 400] as [Float]).span), to = try gpu.makeArray(of: Float.self, count: 4)
        try await gpu.run(scale(count: 4, from: from, to: to, factor: 3))
        #expect(try gpu.values(of: to) == [3, 6, 9, 0])
        try await gpu.run(scale(count: 2, from: from[2...], to: to[1..<3], factor: 2))
        #expect(try gpu.values(of: to) == [3, 6, 800, 0])
    }
    @Test("All kinds of arguments get where they belong") func mixture() async throws {
        let gpu = try MetalDevice(), mix = try gpu.makeKernel(Mixture<UInt16>.self)
        let picture = try gpu.makeTexture(width: 1, height: 1, format: .rgba32Float), canvas = try gpu.makeTexture(width: 8, height: 2, format: .rgba32Float)
        try gpu.write(([1, 2, 3, 4] as [Float]).span.bytes, bytesPerRow: 16, to: picture, x: 0, y: 0, width: 1, height: 1)
        let rows = try gpu.makeArray([Mixture<UInt16>.Row(low: [1, 10], high: 5), .init(low: [2, 20], high: 7)]), totals = try gpu.makeArray(([0, 0] as [UInt32]).span), extra = try gpu.makeArray(of: UInt16.self, count: 9)
        try await gpu.run(mix(count: SIMD2(8, 2), rows: rows, totals: totals, extra: extra, picture: picture, canvas: canvas, shift: [1, 100], count: 1000))
        #expect(try gpu.values(of: totals) == [16 * 7, 1109])
        let pixels = try gpu.pixels(of: canvas), last = pixels.count - 16
        #expect(pixels.withUnsafeBytes { unsafe $0.loadUnaligned(fromByteOffset: last, as: SIMD4<Float>.self) } == [21, 22, 23, 24])
    }
    @Test("What is read and written follows from the types") func owned() async throws {
        let gpu = try MetalDevice(), scale = try gpu.makeKernel(Scale.self), n = 1000, numbers = (0..<n).map { Float($0 % 100) }
        let from = try GPUUniqueArray(numbers.span, on: gpu)
        var twice = try GPUUniqueArray<Float, _>(count: n, on: gpu), thrice = try GPUUniqueArray<Float, _>(count: n, on: gpu), six = try GPUUniqueArray<Float, _>(count: n, on: gpu)
        try await gpu.perform { work throws(GPUError) in
            try work.run(scale(count: n, from: from, to: &twice, factor: 2))
            try work.run(scale(count: n, from: from, to: &thrice, factor: 3))
            try work.run(scale(count: n, from: twice, to: &six, factor: 3))
        }
        #expect(try six.values() == numbers.map { $0 * 6 })
        #expect(try thrice.values()[99] == 297)
    }
    @Test("A job is written down where it is needed", arguments: [true, false]) func written(_ tells: Bool) async throws {
        let gpu = try MetalDevice(reportsMistakes: tells), n = 300
        let numbers = try GPUUniqueArray((0..<n).map { Float($0) }, on: gpu)
        var twice = try GPUUniqueArray<Float, _>(count: n, on: gpu), sums = try GPUUniqueArray<UInt32, _>(count: 4, on: gpu)
        func scale(_ x: Float, _ fixed: Int) throws(GPUError) {
            try gpu.performAndWait { work throws(GPUError) in
                try work.run(count: n, named: "scale") { t in
                    let from = t.reads(numbers), to = t.writes(&twice), x = t.value(x)
                    to[t.own] = from[t.index] * x + float(fixed)
                }
                // It waits for the other, because it reads what that one writes.
                try work.run(count: n) { t in
                    let from = t.reads(twice), to = t.shares(&sums)
                    to.atomic(t.index % 4).add(uint(from[t.index]))
                }
            }
        }
        try gpu.write([0, 0, 0, 0] as [UInt32], to: sums.array)
        try scale(2, 1)
        #expect(try twice.values() == (0..<n).map { Float($0) * 2 + 1 })
        let want = (0..<4).map { k in stride(from: k, to: n, by: 4).reduce(0) { $0 + UInt32($1 * 2 + 1) } }
        #expect(try sums.values() == want)
        // Another number that is given makes no other shader, but one that is part of it does.
        let before = gpu.writtenCount
        try scale(3, 1)
        #expect(gpu.writtenCount == before)
        #expect(try twice.values()[10] == 31)
        try scale(3, 2)
        #expect(gpu.writtenCount == before + 1)
        #expect(try twice.values()[10] == 32)
        // Thought of once, and done three times.
        var plan: GPUPlan?
        for _ in 0..<3 {
            try await gpu.perform { work throws(GPUError) in
                if plan == nil {
                    plan = try work.plan { work throws(GPUError) in
                        try work.run(count: n) { t in let to = t.shares(&twice); to[t.index] = to[t.index] + 1 }
                        let between = try work.scratch(of: Float.self, count: 4)
                        try work.run(count: 4) { t in let from = t.reads(twice), to = t.writes(between); to[t.own] = from[t.index] }
                        try work.run(count: 4) { t in let from = t.reads(between), to = t.writes(&sums); to[t.own] = uint(from[t.index]) }
                    }
                }
                try work.run(plan!)
            }
        }
        #expect(try twice.values()[10] == 35 && sums.values() == [5, 8, 11, 14])
        #expect(throws: GPUError.self) { try gpu.performAndWait { work throws(GPUError) in _ = try work.plan { work throws(GPUError) in try work.alone { _ throws(GPUError) in } } } }
        // Threads that read what others write.
        #expect(throws: GPUError.self) { try gpu.performAndWait { work throws(GPUError) in try work.run(count: n) { t in let from = t.reads(twice), to = t.writes(&twice); to[t.own] = from[t.index + 1] } } }
        // An index that there isn't.
        if tells { #expect(throws: GPUError.self) { try gpu.performAndWait { work throws(GPUError) in try work.run(count: n) { t in let from = t.reads(numbers), to = t.writes(&twice); to[t.own] = from[t.index + 1] } } } }
    }
    @Test("A shader chooses among textures") func dots() throws {
        let gpu = try MetalDevice(), dots = try gpu.makePipeline(Dots.self, target: .rgba8), target = try gpu.makeTexture(width: 16, height: 8, format: .rgba8)
        let pictures = try [SIMD4<UInt8>(255, 0, 0, 255), [0, 255, 0, 255]].map { c in
            let t = try gpu.makeTexture(width: 1, height: 1, format: .rgba8), bytes = [c.x, c.y, c.z, c.w]
            try gpu.write(bytes.span.bytes, bytesPerRow: 4, to: t, x: 0, y: 0, width: 1, height: 1)
            return Stored<Texture<Float>>(t)
        }
        let places = try gpu.makeArray(([[-0.5, 0], [0.5, 0]] as [SIMD2<Float>]).span), all = try gpu.makeArray(pictures)
        try gpu.wait(for: gpu.submit { c throws(GPUError) in
            try c.draw(into: target, clearColor: .zero) { d throws(GPUError) in try d.draw(dots(count: 2, centers: places, pictures: all, radius: 0.5, color: [1, 1, 1, 1])) }
        })
        let pixels = try gpu.pixels(of: target), row = (4 * 16) * 4
        #expect(pixels[row + 16..<row + 20] == [255, 0, 0, 255] && pixels[row + 48..<row + 52] == [0, 255, 0, 255] && pixels[0..<4] == [0, 0, 0, 0])
    }
    @Test("A drawing is called the same way") func drawings() throws {
        let gpu = try MetalDevice(), halves = try gpu.makePipeline(Halves.self, target: .rgba8), target = try gpu.makeTexture(width: 4, height: 1, format: .rgba8)
        let colors = try gpu.makeArray(([[1, 0, 0, 1], [0, 1, 0, 1]] as [SIMD4<Float>]).span)
        try gpu.wait(for: gpu.submit { c throws(GPUError) in try c.draw(into: target, clearColor: .zero) { d throws(GPUError) in try d.draw(halves(colors: colors, border: 0.5)) } })
        #expect(try gpu.pixels(of: target) == [255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255])
    }
    @Test("A plan does the same with other memory, and with a plan within it") func replacing() async throws {
        let gpu = try MetalDevice(reportsMistakes: true), n = 100, from: [[Float]] = [0, 1000, 2000].map { k in [Int](0..<n).map { Float($0 + k) } }, x = try from.map { try gpu.makeArray($0) }, y = try [0, 1, 2].map { _ in try gpu.makeArray(of: Float.self, count: n) }
        var all: GPUPlan?
        for round in 0..<2 {
            try await gpu.perform { work throws(GPUError) in
                if all == nil {
                    all = try work.plan { work throws(GPUError) in
                        // Twice as much, and then one more, in the second half only. What is between both is nobody's.
                        let one = try work.plan { work throws(GPUError) in
                            let between = try work.scratch(of: Float.self, count: n)
                            try work.run(count: n) { t in let x = t.reads(x[0]), y = t.writes(between); y[t.own] = x[t.index] * 2 }
                            try work.run(count: n / 2) { t in let x = t.reads(between[(n / 2)...]), y = t.writes(y[0][(n / 2)...]); y[t.own] = x[t.index] + 1 }
                        }
                        for k in 0..<3 { var other = GPUReplacements(); if k > 0 { other.put(x[k], for: x[0]); other.put(y[k], for: y[0]) }; try work.run(one, replacing: other) }
                    }
                    #expect(all?.count == 6)
                }
                // Room that was given back would be used for this.
                let other = try work.scratch(of: Float.self, count: n)
                try work.run(count: n) { t in let y = t.writes(other); y[t.own] = -1 }
                try work.run(all!)
            }
            for k in 0..<3 { #expect(try Array(gpu.values(of: y[k])[(n / 2)...]) == from[k][(n / 2)...].map { $0 * 2 + 1 }, "\(round)") }
        }
    }

    /// Forty steps, each of which needs room of its own, and the sum of them all.
    private func steps<C: GPUCommands>(_ work: inout GPUWork<C>, _ x: GPUArray<Float>, into y: GPUArray<Float>, _ how: Int) throws(GPUError) {
        func step(_ work: inout GPUWork<C>, _ x: GPUArray<Float>, _ k: Float) throws(GPUError) -> GPUArray<Float> {
            let a = try work.scratch(of: Float.self, count: x.count), b = try work.scratch(of: Float.self, count: x.count)
            try work.run(count: x.count) { t in let x = t.reads(x), a = t.writes(a); a[t.own] = x[t.index] + t.value(k) }
            try work.run(count: x.count) { t in let a = t.reads(a), b = t.writes(b); b[t.own] = a[t.index] * 2 - t.value(k) }
            if how == 1 { work.giveBack(a) }
            return b
        }
        var last = x
        for k in 0..<40 {
            let before = last
            last = how == 2 ? try work.reusingScratch(keeping: { [$0.bound(to: UInt8.self)] }) { work throws(GPUError) in try step(&work, before, Float(k % 3)) } : try step(&work, before, Float(k % 3))
            if how > 0 { work.giveBack(before) }
            try work.run(count: x.count) { t in let l = t.reads(last), y = t.shares(y); y[t.index] = (y[t.index] + l[t.index]) * 0.5 }
        }
        try work.run(count: x.count) { t in let l = t.reads(last), y = t.shares(y); y[t.index] = y[t.index] + l[t.index] }
    }
    @Test("Room that nobody needs any more is used again, and nothing else changes", arguments: [false, true]) func rooms(large: Bool) async throws {
        let gpu = try MetalDevice(reportsMistakes: true), n = large ? 200_000 : 1000, x = try gpu.makeArray((0..<n).map { Float($0 % 17) })
        var all: [[Float]] = [], sizes: [Int] = []
        for how in 0..<3 {
            for isPlanned in [false, true] {
                let y = try gpu.makeArray([Float](repeating: 0, count: n))
                try await gpu.perform { work throws(GPUError) in
                    if isPlanned {
                        let other = try work.scratch(of: Float.self, count: n)
                        work.giveBack(other)
                        let plan = try work.plan { work throws(GPUError) in
                            try steps(&work, x, into: y, how)
                            sizes.append(work.scratchByteCount)
                        }
                        #expect(work.scratchByteCount == 4 * n)
                        try work.run(plan)
                    } else {
                        try steps(&work, x, into: y, how)
                        // Memory of somebody else isn't touched.
                        work.giveBack(x); work.giveBack(y[(n / 2)...])
                        let z = try work.scratch(of: Float.self, count: n)
                        try work.run(count: n) { t in let z = t.writes(z); z[t.own] = 7 }
                        sizes.append(work.scratchByteCount)
                    }
                }
                all.append(try gpu.values(of: y))
            }
        }
        #expect(all.allSatisfy { $0 == all[0] } && all[0][1] != all[0][2])
        #expect(sizes == [81, 80, 3, 3, 3, 3].map { $0 * 4 * n }, "\(sizes.map { Double($0) / Double(4 * n) })")
    }
    @Test("What is as large as it has to be, and not much larger") func sizes() throws {
        let gpu = try MetalDevice()
        try gpu.performAndWait { work throws(GPUError) in
            func bytes(_ n: Int) throws(GPUError) -> GPUArray<UInt8> { try work.scratch(of: UInt8.self, count: n) }
            let a = try bytes(100), b = try bytes(1000)
            work.giveBack(a); work.giveBack(b); work.giveBack(b)
            let c = try bytes(600)                                  // would waste too much
            #expect(c.pointer != b.pointer && work.scratchByteCount == 1700)
            let d = try bytes(700), e = try bytes(100), f = try bytes(0)
            #expect(d.pointer == b.pointer && d.count == 700 && e.pointer == a.pointer && f.count == 0 && work.scratchByteCount == 1700)
            work.giveBack(d)
            #expect(try bytes(1000).pointer == b.pointer)           // the room is whole again
            // Of what is made in there, a part is kept. It stands for all of its room.
            let part = try work.reusingScratch(keeping: { [$0] }) { work throws(GPUError) in _ = try work.scratch(of: UInt8.self, count: 300); return try work.scratch(of: UInt8.self, count: 300)[100..<200] }
            let next = try [bytes(300), bytes(300)]
            #expect(!next.contains { $0.byteOffset == part.byteOffset - 100 && $0.id == part.id })
        }
    }
    @Test("One is told of what was compiled") func compiled() throws {
        var all: [String] = []
        let gpu = try MetalDevice(compiled: { shaders, duration in all += shaders.map { $0.program.name }; #expect(duration > 0 && shaders[0].program.text.contains("store")) })
        let y = try gpu.makeArray(of: Float.self, count: 4)
        for _ in 0..<2 { try gpu.performAndWait { work throws(GPUError) in try work.run(count: 4, named: "ones") { t in let y = t.writes(y); y[t.own] = 1 } } }
        #expect(all == ["ones"])
    }
}
