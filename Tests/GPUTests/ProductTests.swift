// Matrices in memory, whatever their numbers look like there.

import GPU
import GPUOnCPU
#if canImport(Metal)
import GPUMetal
#endif
import Shaders
import Testing

/// Numbers that tests make from a `Float`.
protocol Written: HostFraction, BitwiseCopyable { init(_ x: Float); var asFloat: Float { get } }
extension Float: Written { var asFloat: Float { self } }
extension Float16: Written { var asFloat: Float { Float(self) } }
extension BFloat16: Written { var asFloat: Float { Float(self) } }

@Suite("Products of matrices in memory")
struct ProductTests {
    struct Size: Sendable { var rows: Int, inner: Int, columns: Int, matrices = 1, uses = 1 }
    /// From a single row, which cores add up, to as many as a unit for matrices wants, and more than one of them.
    static let sizes = [Size(rows: 1, inner: 64, columns: 130), Size(rows: 3, inner: 128, columns: 33, matrices: 4, uses: 2), Size(rows: 37, inner: 64, columns: 71), Size(rows: 20, inner: 192, columns: 90, matrices: 6, uses: 3), Size(rows: 200, inner: 256, columns: 300)]

    /// Multiplies on a device, with something between the rows and behind them that has to stay.
    private func check(_ gpu: some GPUDevice, _ s: Size, _ b: GPUMatrices, _ what: String, _ number: (_ matrix: Int, _ row: Int, _ column: Int) -> Float) throws {
        let (apartA, apartC) = (s.inner + 3, s.columns + 5), (nextA, nextC) = (s.rows * apartA + 7, s.rows * apartC + 1)
        let a = (0..<s.matrices * nextA).map { Float(($0 &* 7919) % 201 - 100) / 64 }, given = try gpu.makeArray(a), out = try gpu.makeArray([Float](repeating: -77, count: s.matrices * nextC))
        try gpu.performAndWait { work throws(GPUError) in
            try work.multiply(GPUMatrices(given, stride: apartA, matrixStride: nextA), b, into: GPUMatrices(out, stride: apartC, matrixStride: nextC), rows: s.rows, inner: s.inner, columns: s.columns, matrices: s.matrices)
        }
        let found = try gpu.values(of: out)
        for m in 0..<s.matrices {
            for y in 0..<s.rows {
                for x in 0..<apartC {
                    let is_ = found[m * nextC + y * apartC + x]
                    guard x < s.columns else { if is_ != -77 { Issue.record("\(what), \(s): something was written beside row \(y)"); return }; continue }
                    var sum = 0.0, size = 0.0
                    for k in 0..<s.inner { let p = Double(a[m * nextA + y * apartA + k]) * Double(b.isTurned ? number(m / s.uses, x, k) : number(m / s.uses, k, x)); sum += p; size += abs(p) }
                    if abs(Double(is_) - sum) > size * 2e-6 + 1e-6 { Issue.record("\(what), \(s): \(is_) at \(m), \(y), \(x), and not \(sum)"); return }
                }
            }
        }
    }
    private func written<T: Written>(_ type: T.Type, _ gpu: some GPUDevice, _ s: Size, isTurned: Bool) throws {
        let (rows, width) = isTurned ? (s.columns, s.inner) : (s.inner, s.columns), apart = width + 2, next = rows * apart + 9
        let numbers = (0..<(s.matrices + s.uses - 1) / s.uses * next).map { T(Float(($0 &* 104_729) % 511 - 255) / 128) }
        var b = GPUMatrices(try gpu.makeArray(numbers), stride: apart, matrixStride: next)
        b.isTurned = isTurned; b.uses = s.uses
        try check(gpu, s, b, "\(T.self)\(isTurned ? ", turned" : "")") { numbers[$0 * next + $1 * apart + $2].asFloat }
    }
    private func packed<T: Written>(_ type: T.Type, _ gpu: some GPUDevice, _ s: Size, isTurned: Bool, bits: Int, group: Int) throws {
        let (rows, width) = isTurned ? (s.columns, s.inner) : (s.inner, s.columns)
        guard width % group == 0 else { return }
        let apart = width * bits / 32 + 1, groups = width / group + 2
        let words = (0..<rows * apart).map { UInt32(truncatingIfNeeded: $0 &* 2_654_435_761 ^ $0 >> 3) }, scales = (0..<rows * groups).map { T(Float($0 % 7 + 1) / 64) }, offsets = (0..<rows * groups).map { T(Float($0 % 5) / 8 - 0.25) }
        var b = GPUMatrices(words: try gpu.makeArray(words), stride: apart, scales: try gpu.makeArray(scales), offsets: try gpu.makeArray(offsets), groupStride: groups, bits: bits, group: group)
        b.isTurned = isTurned; b.uses = s.uses
        try check(gpu, s, b, "\(bits) bits, \(group) with a scale of \(T.self)\(isTurned ? ", turned" : "")") { _, row, k in
            let n = words[row * apart + k * bits / 32] >> UInt32(k * bits % 32) & (1 << UInt32(bits) - 1)
            return Float(n) * scales[row * groups + k / group].asFloat + offsets[row * groups + k / group].asFloat
        }
    }

    @Test(arguments: Way.allCases, sizes) func numbersAsTheyAre(_ way: Way, _ s: Size) throws {
        let gpu = try way.device()
        for isTurned in [false, true] { try written(Float.self, gpu, s, isTurned: isTurned); try written(Float16.self, gpu, s, isTurned: isTurned); try written(BFloat16.self, gpu, s, isTurned: isTurned) }
    }
    @Test(arguments: Way.allCases, sizes) func numbersWithFewBits(_ way: Way, _ s: Size) throws {
        let gpu = try way.device()
        for isTurned in [false, true] {
            for (bits, group) in [(4, 64), (4, 8), (8, 32), (2, 64), (2, 16)] { try packed(Float16.self, gpu, s, isTurned: isTurned, bits: bits, group: group) }
            try packed(Float.self, gpu, s, isTurned: isTurned, bits: 4, group: 32); try packed(BFloat16.self, gpu, s, isTurned: isTurned, bits: 4, group: 64)
        }
    }
    /// What isn't there is as it always is, and no other memory is touched.
    @Test(arguments: Way.allCases) func numbersThatAreNot(_ way: Way) throws {
        func run(_ gpu: some GPUDevice) throws {
            let a = try gpu.makeArray([Float](repeating: 1, count: 64 * 64)), b = try gpu.makeArray([Float](repeating: 1, count: 64 * 60)), c = try gpu.makeArray([Float](repeating: 5, count: 64 * 64))
            try gpu.performAndWait { work throws(GPUError) in try work.multiply(GPUMatrices(a, stride: 64), GPUMatrices(b, stride: 64), into: GPUMatrices(c, stride: 64), rows: 64, inner: 64, columns: 64) }
            #expect(try gpu.values(of: c).allSatisfy { $0 >= 60 && $0 <= 64 })
        }
        try run(way.device())
    }
}
