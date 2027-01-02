// What the GPU finds, the processor finds as well.

#if canImport(Metal)
import GPU
import GPUMetal
import GPUOnCPU
import ShaderDialect
import Shaders
import Testing

@Suite("The same on the processor")
struct SameTests {
    static let n = 1000
    static let words: [UInt32] = (0..<4 * n).map { k in
        let special: [UInt32] = [0, 1, 2, 7, 31, 32, 255, 256, 65535, 65536, .max, 1 << 31, 1 << 31 - 1, .max - 1, 0xFFFF_FF80, 0x8000_0001]
        return k % 5 == 0 ? special[k / 5 % 16] : UInt32(truncatingIfNeeded: k &* 2_654_435_761) >> UInt32(k % 31)
    }
    static let fractions: [Float] = (0..<4 * n).map { k in Float((k &* 7919) % 4001 - 2000) / [Float(100), 7, 2000, 1][k % 4] }

    /// What a kernel makes of numbers, on both.
    private func results(of shader: Shader, count: Int, each: Int, reads: [[UInt32]]) throws -> [[UInt32]] {
        func find(_ gpu: some GPUDevice) throws -> [UInt32] {
            let kernel = try gpu.makeKernel(shader), given = try reads.map { try gpu.makeArray($0) }, out = try gpu.makeArray([UInt32](repeating: 0xABAB, count: each))
            try gpu.wait(for: gpu.submit { c throws(GPUError) in
                if given.count == 1 { try c.run(kernel, count: count, given[0], out) } else { try c.run(kernel, count: count, given[0], given[1], out) }
            })
            return try gpu.values(of: out)
        }
        return [try find(MetalDevice()), try find(CPUDevice())]
    }
    /// Compares fractions as well as they are known.
    private func areNear(_ a: UInt32, _ b: UInt32, _ bits: Float = 3e-6) -> Bool {
        let x = Float(bitPattern: a), y = Float(bitPattern: b)
        return a == b || x.isNaN && y.isNaN || abs(x - y) <= max(abs(y) * bits, 1e-7)
    }

    private func whole<S: HostInteger & FixedWidthInteger>(_ type: S.Type) throws {
        let shader = Shader.kernel("whole") { p in
            let from = p.reads(uint.self), to = p.writes(uint.self, each: 24), at = p.index * 4
            let a = Value<S>(from[at]), b = Value<S>(from[at + 1]), c = Value<S>(from[at + 2]), s = Value<S>(from[at + 3] % uint(S.bitWidth)), d = b | 1
            var all: [Value<S>] = [a + b, a - b, a * b, a / d, a % d, a & b, a | b, a ^ b]
            all += [a << s, a >> s, min(a, b), max(a, b), clamp(a, min(b, c), max(b, c)), addSaturated(a, b), subtractSaturated(a, b), multiplyHigh(a, b)]
            all += [popcount(a), leadingZeros(a), trailingZeros(a), reverseBits(a), rotate(a, s), select(a < b, c, a), select(a == b, b, a), halfSum(a, b)]
            let half = Value<S>(uint(S.bitWidth / 2))
            for (k, x) in all.enumerated() { to[p.own, uint(k)] = uint(x) ^ uint(x >> half) }
        }
        let all = try results(of: shader, count: Self.n, each: 24 * Self.n, reads: [Self.words])
        for k in 0..<24 {
            guard let t = (0..<Self.n).first(where: { all[0][$0 * 24 + k] != all[1][$0 * 24 + k] }) else { continue }
            Issue.record("\(S.self), \(k): \(Self.words[4 * t..<4 * t + 4]) gives \(all[0][t * 24 + k]), and \(all[1][t * 24 + k]) here")
        }
    }
    @Test func wholeNumbers() throws {
        try whole(Int32.self); try whole(UInt32.self); try whole(Int16.self); try whole(UInt16.self); try whole(Int8.self); try whole(UInt8.self); try whole(Int64.self); try whole(UInt64.self)
    }

    /// Arithmetic of fractions, and some of their functions.
    private func fractions<S: HostFraction>(_ type: S.Type, _ bits: Float) throws {
        let shader = Shader.kernel("fractions") { p in
            let from = p.reads(float.self), to = p.writes(float.self, each: 20), at = p.index * 4
            let a = Value<S>(from[at]), b = Value<S>(from[at + 1]), c = Value<S>(from[at + 2])
            var all: [Value<S>] = [a + b, a - b, a * b, a / b, a * b + c, c - a * b, min(a, b), max(a, b), abs(a), floor(a), ceil(a), fract(a)]
            all += [sqrt(abs(a)), precisely { sin(c) }, exp(c), log(abs(a) + 1), pow(abs(b) + 0.5, c), tanh(c), select(a < b, a, c), Value<S>(int(a))]
            for (k, x) in all.enumerated() { to[p.own, uint(k)] = float(x) }
        }
        let all = try results(of: shader, count: Self.n, each: 20 * Self.n, reads: [Self.fractions.map(\.bitPattern)])
        for k in 0..<20 {
            guard let t = (0..<Self.n).first(where: { !areNear(all[0][$0 * 20 + k], all[1][$0 * 20 + k], bits) }) else { continue }
            let (x, y) = (Float(bitPattern: all[0][t * 20 + k]), Float(bitPattern: all[1][t * 20 + k]))
            Issue.record("\(S.self), \(k): \(Self.fractions[4 * t..<4 * t + 4]) gives \(x), and \(y) here")
        }
    }
    @Test func numbersWithFractions() throws { try fractions(Float.self, 4e-6); try fractions(Float16.self, 3e-3) }

    @Kernel struct Ways {
        let from: Reads<UInt32>, other: Reads<UInt32>, to: Writes<UInt32>
        /// Everything that leads threads different ways, and brings them together again.
        @OnGPU func body(_ t: KernelInputs) {
            var x = from[t.index], sum = uint(0), steps = uint(0)
            while x > 1 {
                x = x % 2 == 0 ? x / 2 : x / 3 + 1
                steps += 1
                if steps > 40 { break }
                if x % 5 == 0 { continue }
                for i in 0..<(x % 7) {
                    if i == other[t.index] % 7 { break }
                    sum += i * x
                }
                switch x % 4 {
                case 0: sum ^= 21
                case 1, 2: sum += 3
                default: if sum > 1000 { sum -= 1000 }
                }
            }
            to[t.own] = sum * 64 + steps
        }
    }
    @Test func ways() throws {
        func find(_ gpu: some GPUDevice) throws -> [UInt32] {
            let kernel = try gpu.makeKernel(Ways.self), a = try gpu.makeArray(Self.words), b = try gpu.makeArray(Array(Self.words.reversed())), to = try gpu.makeArray(of: UInt32.self, count: a.count)
            try gpu.wait(for: gpu.submit { c throws(GPUError) in try c.run(kernel(count: a.count, from: a, other: b, to: to)) })
            return try gpu.values(of: to)
        }
        #expect(try find(MetalDevice()) == find(CPUDevice()))
    }

    /// Groups that aren't a multiple of 32, memory that they share, and what the threads of a SIMD group and of a square do together.
    @Test(arguments: [8, 32, 64, 100, 256]) func groups(_ size: Int) throws {
        let shader = Shader.kernel("groups", group: size) { p in
            let from = p.reads(uint.self), to = p.writes(uint.self, each: 8), all = p.shares(uint.self), room = groupRoom(uint.self, count: size + 1), x = from[p.index]
            room[p.indexInGroup] = x
            barrier()
            let next = room[(p.indexInGroup + 1) % uint(size)]
            room.atomic(uint(size)).store(0)
            barrier()
            room.atomic(uint(size)).add(x % 1000)
            barrier()
            all.atomic(x % 4).add(1)
            all.atomic(4).max(x)
            let values: [uint] = [next, room.atomic(uint(size)).load(), SIMDGroup.sum(x), SIMDGroup.max(x), SIMDGroup.sumBefore(x), QuadGroup.xor(x), QuadGroup.first(x), p.indexInGroup + p.simdLane * 1000]
            for (k, x) in values.enumerated() { to[p.own, uint(k)] = x }
        }
        func find(_ gpu: some GPUDevice) throws -> ([UInt32], [UInt32]) {
            let n = size * 7, kernel = try gpu.makeKernel(shader), from = try gpu.makeArray(Array(Self.words[..<n])), to = try gpu.makeArray(of: UInt32.self, count: 8 * n), all = try gpu.makeArray([0, 0, 0, 0, 0] as [UInt32])
            try gpu.wait(for: gpu.submit { c throws(GPUError) in try c.run(kernel, count: n, from, to, all) })
            return try (gpu.values(of: to), gpu.values(of: all))
        }
        let a = try find(MetalDevice()), b = try find(CPUDevice())
        #expect(a.1 == b.1)
        for k in 0..<8 { #expect(stride(from: k, to: a.0.count, by: 8).allSatisfy { a.0[$0] == b.0[$0] }, "\(k)") }
    }
}
#endif
