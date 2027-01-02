// GPUOnCPU/Products.swift
// Products of matrices, which processors have a unit for.

import GPU
import MatrixKit
import Parallel
import ShaderIR
import Shaders
import Sync

/// Where the arguments of one of the shaders of ``GPUMatrices`` are. The shader says so itself.
struct ProductPlaces: Sendable {
    private let type: Scalar, isPacked: Bool, isTurned: Bool, at: [Int]
    /// Where the changes are of what is on the left, of what is on the right, and of the result, if the shader was followed.
    private var changes: (left: Int?, right: Int?, result: Int)?
    /// Nothing if it is another shader.
    init?(_ shader: Shader) {
        guard shader.program.name == "product", let known = GPUMatrices.shaders.first(where: { shader.program.key == $0.shader.program.key && shader.program.isSame(as: $0.shader.program) }) else { return nil }
        type = known.type; isPacked = known.isPacked; isTurned = known.isTurned
        at = known.shader.program.fields.map { Int($0.offset) }
        guard at.count == (isPacked ? 14 : 10) else { return nil }
    }
    /// The same with changes beside some of its arrays. Nothing if that isn't made of products: scales and offsets that change belong to each number.
    func followed(_ f: GPUFollowed, _ program: Program) -> Self? {
        let more = program.fields.dropFirst(at.count).filter { $0.stride > 0 }.map { Int($0.offset) }
        func place(_ offset: Int) -> Int? { f.places.firstIndex { $0.offset == offset }.map { more[$0] } }
        guard more.count == f.places.count, let result = place(at[2]), case let left = place(at[0]), case let right = isPacked ? nil : place(at[4]), 1 + (left == nil ? 0 : 1) + (right == nil ? 0 : 1) == more.count else { return nil }
        var all = self
        all.changes = (left, right, result)
        return all
    }

    /// Multiplies with what the processor has for it. `false` if numbers would be outside of their arrays: the shader knows what to do then.
    func multiply(_ size: SIMD3<Int>, _ arguments: UInt64, workers: Int, crew: Crew, in memory: SharedMemory) -> Bool {
        let given = memory[arguments], rest = at.count - 4
        func number(_ field: Int, _ k: Int = 0) -> Int { Int(given.load(at: at[field] + 4 * k, as: UInt32.self)) }
        /// Where an array is, if it has so many bytes. Behind its address there is how many values it has.
        func array(at place: Int, _ type: Scalar, _ byteCount: Int) -> UInt64? { Int(given.load(at: place + 8, as: UInt32.self)) * type.byteCount >= byteCount ? given.load(at: place, as: UInt64.self) : nil }
        func array(_ field: Int, _ type: Scalar, _ byteCount: Int) -> UInt64? { array(at: at[field], type, byteCount) }
        let inner = number(rest), word: Scalar = isPacked ? .uint32 : type, uses = number(rest + 3)
        var p = Product(
            rows: size.y, inner: inner, columns: size.x, matrices: size.z,
            left: Plain(apart: number(rest + 1), next: number(rest + 2)), result: Plain(apart: number(rest + 1, 1), next: number(rest + 2, 1)),
            right: Rows(type: type, bits: isPacked ? number(rest + 3, 1) : type.byteCount * 8, group: isPacked ? number(rest + 3, 2) : nil, width: isTurned ? inner : size.x, apart: number(rest + 1, 2) * word.byteCount, groupsApart: number(rest + 1, 3) * type.byteCount),
            next: number(rest + 2, 2) * word.byteCount, uses: uses, isTurned: isTurned, memory: memory)
        guard inner > 0, uses > 0, p.left.apart >= inner, p.result.apart >= p.columns, p.right.makeSense, !isPacked || p.next == 0 else { return false }
        let taken = p.right.byteCount(isTurned ? p.columns : inner)
        guard let a = array(0, .float, p.left.byteCount(p.matrices, p.rows, inner)), let c = array(2, .float, p.result.byteCount(p.matrices, p.rows, p.columns)),
            let numbers = array(4, word, (p.matrices - 1) / uses * p.next + taken.numbers), let scales = isPacked ? array(6, type, taken.scales) : 0, let offsets = isPacked ? array(8, type, taken.scales) : 0 else { return false }
        p.left.place = a; p.result.place = c; p.right.numbers = numbers; p.right.scales = scales; p.right.offsets = offsets
        var all = [p]
        if let changes {
            // c = a · b changes by a′ · b + a · b′.
            guard let result = array(at: changes.result, .float, p.result.byteCount(p.matrices, p.rows, p.columns)) else { return false }
            p.result.place = result
            if let left = changes.left { guard let left = array(at: left, .float, p.left.byteCount(p.matrices, p.rows, inner)) else { return false }; var q = p; q.left.place = left; all.append(q) }
            if let right = changes.right { guard let right = array(at: right, word, (p.matrices - 1) / uses * p.next + taken.numbers) else { return false }; p.right.numbers = right; p.adds = all.count > 1; all.append(p) }
        }
        for p in all { p.make(workers: workers, crew: crew) }
        return true
    }
}

/// Matrices of `Float` that follow each other.
private struct Plain: Sendable {
    /// How many numbers there are from one row to the next, and from one matrix to the next.
    let apart: Int, next: Int
    var place: UInt64 = 0
    init(apart: Int, next: Int) { self.apart = apart; self.next = next }
    func byteCount(_ rows: Int, _ columns: Int) -> Int { 4 * ((rows - 1) * apart + columns) }
    func byteCount(_ matrices: Int, _ rows: Int, _ columns: Int) -> Int { 4 * (matrices - 1) * next + byteCount(rows, columns) }
    func address(_ matrix: Int, _ row: Int, _ column: Int = 0) -> UInt64 { place + UInt64(4 * (matrix * next + row * apart + column)) }
}

/// A product, and which way is the best for it.
private struct Product: Sendable {
    let rows: Int, inner: Int, columns: Int, matrices: Int
    var left: Plain, result: Plain
    var right: Rows
    /// How many bytes there are from one matrix on the right to the next, for how many products each is, and whether its rows are the columns.
    let next: Int, uses: Int, isTurned: Bool
    let memory: SharedMemory
    /// Whether it is added to what the result has already.
    var adds = false

    private func right(_ matrix: Int) -> Rows { var all = right; all.numbers += UInt64(matrix / uses * next); return all }
    /// Calls `body` for some things at a time, so that each core has enough to do for some microseconds.
    /// - Parameter work: How many numbers are multiplied for each.
    private func forEach(_ count: Int, work: Int, workers: Int, perCore: Int, _ body: @Sendable (Range<Int>) -> Void) { (0..<count).concurrentRanges(atLeast: max(perCore / max(work, 1), 1), workers: workers, body) }

    func make(workers: Int, crew: Crew) {
        // The matrix unit is for several cores together, and a few of them keep it busy. Without it each core has what it needs.
        let few = Float.bestEngine == .vectors ? workers : min(workers, 4)
        if rows < 4 { if isTurned { sumUp(workers) } else { mix(workers) } } else if isTurned { multiplyTurned(workers, crew) } else if right.type == .float, right.group == nil { multiplyInPlace(few) } else { multiplyWrittenOut(few, crew) }
    }

    /// A few rows, and rows on the right as well: each number is the sum of what two rows make.
    private func sumUp(_ workers: Int) {
        forEach(matrices * rows, work: inner * columns, workers: workers, perCore: 1 << 18) { some in
            for n in some {
                let m = n / rows, y = n % rows, right = right(m)
                _ = memory[left.address(m, y)].withSpan(4 * inner) { x in
                    let factors = Rows.Factors(x, for: right)
                    forEach(columns, work: inner, workers: workers, perCore: 1 << 16) { some in
                        _ = memory[left.address(m, y)].withSpan(4 * inner) { x in
                            _ = memory[result.address(m, y, some.lowerBound)].withBytes(4 * some.count) { out in
                                for k in some { let at = 4 * (k - some.lowerBound); out.storeBytes(of: right.dot(k, x, factors, from: memory) + (adds ? out.bytes.load(fromByteOffset: at, as: Float.self) : 0), toByteOffset: at, as: Float.self) }
                            }
                        }
                    }
                }
            }
        }
    }
    /// A few rows, and columns on the right: each row of the result is a mixture of the rows on the right.
    private func mix(_ workers: Int) {
        forEach(matrices * rows, work: inner * columns, workers: workers, perCore: 1 << 15) { some in
            for n in some {
                let m = n / rows, y = n % rows, right = right(m)
                _ = memory[left.address(m, y)].withSpan(4 * inner) { x in
                    _ = memory[result.address(m, y)].withBytes(4 * columns) { out in
                        if !adds { for k in 0..<columns { out.storeBytes(of: 0, toByteOffset: 4 * k, as: Float.self) } }
                        for k in 0..<inner { right.add(k, times: x.load(fromByteOffset: 4 * k, as: Float.self), to: &out, from: memory) }
                    }
                }
            }
        }
    }

    /// Everything is there: each core takes some rows.
    private func multiplyInPlace(_ workers: Int) {
        let work = rows * inner * columns, parts = max(min(workers, work >> 20 + 1, rows / 16), 1), high = ((rows + parts - 1) / parts + 31) & ~31, bands = (rows + high - 1) / high
        let apart = right.apart / 4, byteCount = right.byteCount(inner).numbers
        forEach(matrices * bands, work: work / bands, workers: workers, perCore: 1 << 20) { some in
            for n in some {
                let m = n / bands, top = n % bands * high, count = min(high, rows - top)
                _ = memory[right(m).numbers].withSpan(byteCount) { b in multiply(m, top, count, MatrixSpan(Span<Float>(viewing: b), rows: inner, columns: columns, stride: apart)) }
            }
        }
    }
    /// What is on the right is written out first, in which each core is on its own.
    private func multiplyWrittenOut(_ workers: Int, _ crew: Crew) {
        forEach(matrices, work: rows * inner * columns, workers: workers, perCore: 1 << 20) { some in
            crew.desks.withFirstFree { desk in
                for m in some {
                    desk.writeOut(right(m), 0..<inner, memory)
                    multiply(m, 0, rows, MatrixSpan(desk.numbers.span, rows: inner, columns: columns, stride: columns))
                }
            }
        }
    }
    /// Some rows on the left times all of a matrix on the right.
    private func multiply(_ m: Int, _ top: Int, _ count: Int, _ b: MatrixSpan<Float>) {
        _ = memory[left.address(m, top)].withSpan(left.byteCount(count, inner)) { a in
            _ = memory[result.address(m, top)].withBytes(result.byteCount(count, columns)) { bytes in
                var sums = MutableSpan<Float>(mutating: &bytes)
                if !adds { for y in 0..<count { for x in y * result.apart..<y * result.apart + columns { sums[x] = 0 } } }
                sums.add(product: MatrixSpan(Span<Float>(viewing: a), rows: count, columns: inner, stride: left.apart), b, stride: result.apart)
            }
        }
    }

    /// All is turned: some rows on the right times the columns on the left make some columns of the result.
    private func multiplyTurned(_ workers: Int, _ crew: Crew) {
        var all = [Float](repeating: 0, count: matrices * inner * rows)
        do {
            var all = all.mutableSpan
            // A few columns at a time, which are next to each other in memory.
            all.concurrentForEach(partsOf: 16 * rows, workers: workers) { place, part in
                let first = place.lowerBound / rows, end = first + part.count / rows
                var n = first
                while n < end {
                    let m = n / inner, count = min((m + 1) * inner, end) - n, to = (n - first) * rows
                    for y in 0..<rows { _ = memory[left.address(m, y, n % inner)].withSpan(4 * count) { row in for k in 0..<count { part[to + k * rows + y] = row.load(fromByteOffset: 4 * k, as: Float.self) } } }
                    n += count
                }
            }
        }
        let turned = all, high = 64, bands = (columns + high - 1) / high
        forEach(matrices * bands, work: high * inner * rows, workers: workers, perCore: 1 << 19) { some in
            crew.desks.withFirstFree { desk in
                for n in some {
                    let m = n / bands, first = n % bands * high, count = min(high, columns - first)
                    desk.writeOut(right(m), first..<first + count, memory)
                    desk.clearSums(count * rows)
                    do {
                        var sums = desk.sums.mutableSpan
                        sums.add(product: MatrixSpan(desk.numbers.span, rows: count, columns: inner, stride: inner), MatrixSpan(turned.span.extracting(m * inner * rows..<(m + 1) * inner * rows), rows: inner, columns: rows, stride: rows), stride: rows)
                    }
                    for y in 0..<rows { _ = memory[result.address(m, y, first)].withBytes(4 * count) { out in for k in 0..<count { out.storeBytes(of: desk.sums[k * rows + y] + (adds ? out.bytes.load(fromByteOffset: 4 * k, as: Float.self) : 0), toByteOffset: 4 * k, as: Float.self) } } }
                }
            }
        }
    }
}

extension Desk {
    /// Writes rows out as `Float`, one after the other.
    fileprivate mutating func writeOut(_ rows: Rows, _ which: Range<Int>, _ memory: borrowing SharedMemory) {
        if numbers.count < which.count * rows.width { numbers = [Float](repeating: 0, count: which.count * rows.width) }
        var all = numbers.mutableSpan, bytes = all.mutableBytes
        for n in which { let at = 4 * (n - which.lowerBound) * rows.width; var row = bytes._mutatingExtracting(at..<at + 4 * rows.width); rows.write(n, to: &row, from: memory) }
    }
    fileprivate mutating func clearSums(_ count: Int) {
        if sums.count < count { sums = [Float](repeating: 0, count: count) }
        for i in 0..<count { sums[i] = 0 }
    }
}
