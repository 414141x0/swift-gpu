// Products of matrices that a SIMD group makes at once, on every device.

import GPU
import GPUOnCPU
import GPUTensors
#if canImport(Metal)
import GPUMetal
#endif
import ShaderTensors
import Shaders
import Testing

@Suite("Sums of a SIMD group")
struct SumTests {
    /// (64, 53) times (53, 96), with the left matrix in any way and the right one through the memory of the group.
    private func product<A: Written>(_ type: A.Type, _ a: GPUTensor<A, 2>, _ b: GPUTensor<Float, 2>, into c: GPUTensor<Float, 2>, isTurned: Bool, isNear: Bool, _ work: inout GPUWork<some GPUCommands>) throws(GPUError) {
        try work.run(count: SIMD3(96 / 48 * 64, 2, 1), group: 64) { t in
            let a = t.reads(a), b = t.reads(b), c = t.shares(c), inner = b.shape[0], me = t.indexInGroup, top = uint(t.group.y * 32), left = t.group.x * 48 + me / 32 * 24
            func part(_ k: uint) -> TensorTile<A> { a.tile(at: isTurned ? [k, top] : [top, k]) }
            if isNear {
                // Both SIMD groups have half of the columns, and share what is put there.
                let sums = SIMDGroupSums(of: Value<A>.self, Value<A>.self, rows: 32, columns: 24, turned: (isTurned, true)), near = groupTensor(Value<A>.self, [48, 16])
                For((0..<inner).by(16)) { k in
                    barrier()
                    For((me..<48 * 16).by(64)) { n in let i = k + n % 16; near[n / 16, n % 16] = Value<A>(select(i < inner, b[min(i, inner - 1), t.group.x * 48 + n / 16], 0)) }
                    barrier()
                    sums.add(part(k), times: near.tile(at: [me / 32 * 24, 0]), count: 16)
                }
                sums.forEach { i, j, sum in c[top + i, left + j] = sum }
            } else {
                let sums = SIMDGroupSums(of: Value<A>.self, float.self, rows: 32, columns: 24, turned: (isTurned, false))
                sums.add(part(0), times: b.tile(at: [0, left]), count: 21)
                sums.add(part(21), times: b.tile(at: [21, left]), count: 99)
                sums.forEach { i, j, sum in c[top + i, left + j] = sum }
            }
        }
    }
    private func check<A: Written>(_ type: A.Type, _ gpu: some GPUDevice) throws {
        let (rows, inner, columns) = (64, 53, 96)
        func numbers(_ n: Int, _ seed: Int) -> [Float] { (0..<n).map { Float(($0 &* 7919 + seed) % 15 - 7) } }
        let a = numbers(rows * inner, 3), b = numbers(inner * columns, 8), da = numbers(rows * inner, 1), db = numbers(inner * columns, 5)
        func times(_ a: [Float], _ b: [Float]) -> [Float] { (0..<rows * columns).map { n in (0..<inner).reduce(0) { $0 + a[n / columns * inner + $1] * b[$1 * columns + n % columns] } } }
        let right = times(a, b), change = zip(times(da, b), times(a, db)).map { $0 + $1 }
        for isTurned in [false, true] {
            func left(_ x: [Float]) throws(GPUError) -> GPUTensor<A, 2> { try gpu.makeTensor((0..<rows * inner).map { A(isTurned ? x[$0 % rows * inner + $0 / rows] : x[$0]) }, isTurned ? [inner, rows] : [rows, inner]) }
            for isNear in [false, true] {
                let c = try gpu.makeTensor(of: Float.self, [rows, columns]), dc = try gpu.makeTensor(of: Float.self, [rows, columns]), x = try left(a), y = try gpu.makeTensor(b, [inner, columns])
                let dx = try left(da), dy = try gpu.makeTensor(db, [inner, columns])
                try gpu.performAndWait { work throws(GPUError) in try product(type, x, y, into: c, isTurned: isTurned, isNear: isNear, &work) }
                #expect(try gpu.values(of: c.array) == right, "\(A.self), \(isTurned ? "turned" : "straight"), \(isNear ? "near" : "in place")")
                var directions = GPUDirections()
                directions.put(dx.array, for: x.array); directions.put(dy.array, for: y.array); directions.put(dc.array, for: c.array)
                try gpu.performAndWait { work throws(GPUError) in try work.following(directions) { work throws(GPUError) in try product(type, x, y, into: c, isTurned: isTurned, isNear: isNear, &work) } }
                #expect(try gpu.values(of: dc.array) == change, "the change of \(A.self), \(isTurned ? "turned" : "straight"), \(isNear ? "near" : "in place")")
            }
        }
    }
    /// Parts that begin too far on are moved back, and those that are too small add nothing.
    private func checkEdges(_ gpu: some GPUDevice) throws {
        let (size, inner) = (40, 20)
        func numbers(_ n: Int, _ seed: Int) -> [Float] { (0..<n).map { Float(($0 &* 7919 + seed) % 15 - 7) } }
        let a = numbers(size * inner, 3), b = numbers(inner * size, 8), da = numbers(size * inner, 1), db = numbers(inner * size, 5)
        /// What 32 rows from the eighth on make of 32 columns from there on, each times one more than its row.
        func times(_ a: [Float], _ b: [Float], _ over: Range<Int>) -> [Float] { (0..<32 * 32).map { n in let (i, j) = (n / 32, n % 32); return over.reduce(0) { $0 + a[(8 + i) * inner + $1] * b[$1 * size + 8 + j] } * Float(i + 1) } }
        let x = try gpu.makeTensor(a, [size, inner]), y = try gpu.makeTensor(b, [inner, size]), dx = try gpu.makeTensor(da, [size, inner]), dy = try gpu.makeTensor(db, [inner, size]), low = try gpu.makeTensor(a.dropLast(16 * inner), [size - 16, inner])
        for (isExact, over) in [(true, 8..<20), (false, 15..<20)] {
            let c = try gpu.makeTensor(of: Float.self, [32, 32]), dc = try gpu.makeTensor(of: Float.self, [32, 32])
            func product(_ work: inout GPUWork<some GPUCommands>) throws(GPUError) {
                try work.run(count: 32, group: 32) { t in
                    let x = t.reads(x), y = t.reads(y), low = t.reads(low), c = t.shares(c), sums = SIMDGroupSums(of: float.self, float.self), left = x.tile(at: [16, 15]), right = y.tile(at: [15, 1000])
                    if isExact { sums.add(left, times: right, exactly: 12); sums.add(x.tile(at: [0, 0]), times: right, exactly: 24) } else { sums.add(left, times: right, count: 30); sums.add(left, times: right, count: 0) }
                    sums.add(low.tile(at: [0, 0]), times: right, count: 5)
                    sums.update { i, _, sum in sum * float(i + 1) }
                    sums.forEach { i, j, sum in c[i, j] = sum }
                }
            }
            try gpu.performAndWait { work throws(GPUError) in try product(&work) }
            #expect(try gpu.values(of: c.array) == times(a, b, over))
            var directions = GPUDirections()
            directions.put(dx.array, for: x.array); directions.put(dy.array, for: y.array); directions.put(dc.array, for: c.array)
            try gpu.performAndWait { work throws(GPUError) in try work.following(directions) { work throws(GPUError) in try product(&work) } }
            #expect(try gpu.values(of: dc.array) == zip(times(da, b, over), times(a, db, over)).map { $0 + $1 })
        }
    }
    @Test func processor() throws { let cpu = CPUDevice(); try check(Float.self, cpu); try check(Float16.self, cpu); try check(BFloat16.self, cpu); try checkEdges(cpu) }
    #if canImport(Metal)
    @Test(arguments: [true, false]) func metal(isNew: Bool) throws {
        let gpu = try MetalDevice(metal4: isNew)
        guard gpu.abilities.contains(.sums) else { return }
        try check(Float.self, gpu); try check(Float16.self, gpu); try checkEdges(gpu)
    }
    #endif
}
