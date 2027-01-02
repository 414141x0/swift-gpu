// How much what jobs make changes, compared with going a little in both directions.

#if canImport(Metal)
import GPU
import GPUMetal
import GPUOnCPU
import Shaders
import Testing

@Suite("Changes beside the values")
struct FollowingTests {
    enum How: CaseIterable { case jobs, plan, planned, inPlan, reused }
    static let n = 96, start: [Float] = (0..<n).map { Float($0 % 13) * 0.2 - 1.1 }, along: [Float] = (0..<n).map { Float($0 * 5 % 11) * 0.25 - 1.3 }

    /// A few jobs with room between them: one that has nothing to do with `w`, a product, and one that is written in two parts.
    private func jobs<C: GPUCommands>(_ work: inout GPUWork<C>, _ w: GPUArray<Float>, into y: GPUArray<Float>, _ total: GPUArray<Float>, reuses: Bool) throws(GPUError) {
        let n = Self.n, a = try work.scratch(of: Float.self, count: n), c = try work.scratch(of: Float.self, count: n)
        try work.run(count: n) { t in let w = t.reads(w), a = t.writes(a), i = t.index; a[t.own] = tanh(w[i] * w[(i + 7) % uint(n)]) }
        try work.run(count: n) { t in let c = t.writes(c); c[t.own] = float(t.index % 5) * 0.3 }
        let p = try work.scratch(of: Float.self, count: 64)
        // (8, 12) times (12, 8).
        try work.multiply(GPUMatrices(a, stride: 12), GPUMatrices(w, stride: 8), into: GPUMatrices(p, stride: 8), rows: 8, inner: 12, columns: 8)
        if reuses { work.giveBack(a) }
        // The same room again, with something in it that doesn't change, and then with something that does.
        let b = try work.scratch(of: Float.self, count: n)
        try work.run(count: n) { t in let b = t.writes(b); b[t.own] = 1.5 }
        try work.run(count: 64) { t in let p = t.reads(p), c = t.reads(c), b = t.shares(b), i = t.index; b[i] = b[i] + sin(p[i]) * c[i] }
        // Two halves of an array, which is read as one.
        let halves = try work.scratch(of: Float.self, count: n)
        for k in 0..<2 { try work.run(count: n / 2) { t in let b = t.reads(b), to = t.writes(halves[(k * n / 2)..<((k + 1) * n / 2)]), i = t.index + uint(k * n / 2); to[t.own] = b[i] * b[i] } }
        try work.run(count: n) { t in let h = t.reads(halves), c = t.reads(c), y = t.writes(y), i = t.index; y[t.own] = h[uint(n) - 1 - i] * (c[i] + 1) }
        // All threads together.
        try work.run(count: n, group: 32) { t in
            let y = t.reads(y), sums = groupRoom(float.self, count: 1), total = t.shares(total)
            let sum = SIMDGroup.sum(y[t.index])
            If(t.indexInGroup == 0) { sums[0] = sum }
            barrier()
            total.atomic(0).add(select(t.indexInGroup == 3, sums[0], 0))
        }
    }
    private func check(_ gpu: some GPUDevice, _ how: How) throws {
        let n = Self.n
        func run(_ h: Float, follows: Bool) throws -> (y: [Float], total: Float, changes: [Float], change: Float) {
            let w = try gpu.makeArray(zip(Self.start, Self.along).map { $0 + h * $1 }), v = try gpu.makeArray(Self.along), y = try gpu.makeArray([Float](repeating: 9, count: n)), dy = try gpu.makeArray([Float](repeating: 9, count: n))
            let total = try gpu.makeArray([Float(0)]), change = try gpu.makeArray([Float(0)])
            try gpu.performAndWait { work throws(GPUError) in
                guard follows else { return try jobs(&work, w, into: y, total, reuses: how == .reused) }
                var directions = GPUDirections()
                directions.put(v, for: w); directions.put(dy, for: y)
                func these(_ work: inout GPUWork<some GPUCommands>) throws(GPUError) { try jobs(&work, w, into: y, total, reuses: how == .reused) }
                func copyChange(_ work: inout GPUWork<some GPUCommands>, _ found: GPUArray<Float>?) throws(GPUError) { let found = found!; try work.run(count: 1) { t in let a = t.reads(found), b = t.writes(change); b[t.own] = a[0] } }
                switch how {
                case .jobs, .reused:
                    let found = try work.following(directions) { work throws(GPUError) in
                        #expect(work.direction(of: total) == nil)
                        try these(&work)
                        return work.direction(of: total)
                    }
                    try copyChange(&work, found)
                // What was planned before is followed when it is done, in the same way.
                case .plan, .planned:
                    let plan = try work.plan { work throws(GPUError) in try these(&work) }
                    let found = try work.following(directions) { work throws(GPUError) in
                        if how == .plan { try work.run(plan) } else { let other = try work.plan { work throws(GPUError) in try work.run(plan) }; try work.run(other) }
                        return work.direction(of: total)
                    }
                    try copyChange(&work, found)
                // And a plan may be one of following.
                case .inPlan:
                    let plan = try work.plan { work throws(GPUError) in
                        let found = try work.following(directions) { work throws(GPUError) in try these(&work); return work.direction(of: total) }
                        try copyChange(&work, found)
                    }
                    try work.run(plan)
                }
            }
            return try (gpu.values(of: y), gpu.values(of: total)[0], gpu.values(of: dy), gpu.values(of: change)[0])
        }
        let more = try run(1 / 64, follows: false), less = try run(-1 / 64, follows: false), here = try run(0, follows: false), all = try run(0, follows: true)
        #expect(zip(here.y, all.y).allSatisfy { abs($0 - $1) <= 1e-5 * max(1, abs($0)) })
        for i in 0..<n { let found = (more.y[i] - less.y[i]) * 32; if abs(found - all.changes[i]) > 5e-3 * max(1, abs(found)) { Issue.record("\(how) at \(i): \(all.changes[i]), and not \(found)"); break } }
        let sum = all.changes.reduce(0, +)
        #expect(abs(all.change - sum) < 1e-4 * max(1, abs(sum)) && all.changes.contains { abs($0) > 0.1 }, "\(how)")
    }
    @Test(arguments: How.allCases) func onTheGPU(how: How) throws { try check(MetalDevice(reportsMistakes: true), how) }
    @Test(arguments: How.allCases) func onTheProcessor(how: How) throws { try check(CPUDevice(reportsMistakes: true), how) }

    @Test func mistakes() throws {
        let gpu = try MetalDevice(), x = try gpu.makeArray([Float](repeating: 1, count: 64)), v = try gpu.makeArray([Float](repeating: 1, count: 64)), y = try gpu.makeArray(of: Float.self, count: 64)
        func message(_ body: (inout GPUWork<MetalCommands>) throws(GPUError) -> Void) -> String { do throws(GPUError) { try gpu.performAndWait(body); return "none" } catch { return "\(error)" } }
        #expect(message { work throws(GPUError) in
            var d = GPUDirections()
            d.put(v[..<32], for: x[..<32])
            try work.following(d) { work throws(GPUError) in try work.run(count: 64) { t in let x = t.reads(x), y = t.writes(y); y[t.own] = x[t.index] } }
        }.contains("only a part has a direction"))
        #expect(message { work throws(GPUError) in try work.following(GPUDirections()) { work throws(GPUError) in try work.alone { c throws(GPUError) in try c.copy(x, to: y) } } }.contains("followed"))
        // Nothing has a direction: nothing else is made.
        try gpu.performAndWait { work throws(GPUError) in
            try work.following(GPUDirections()) { work throws(GPUError) in
                try work.run(count: 64) { t in let x = t.reads(x), y = t.writes(y); y[t.own] = x[t.index] * 2 }
                #expect(work.direction(of: y) == nil)
            }
        }
        #expect(try gpu.values(of: y) == [Float](repeating: 2, count: 64))
    }
}
#endif
