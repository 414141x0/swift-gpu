// GPUOnCPU/Sums.swift
// Sums that 32 threads make together of products of matrices. The processor has a unit for those as well.

import MatrixKit
import ShaderIR
import Sync

extension Tape {
    /// Adds a product to sums that lie in the memory of the threads, where each one has as many of them as any other. `a` and `c` are how many numbers the rows are apart, `b` and `e` where the matrices
    /// are, and `f` how many numbers of each are multiplied. All threads say the same.
    @inline(never) func addProduct(_ s: Step, _ r: Span<Lanes>, _ sums: UInt64, _ mask: UInt32, _ memory: borrowing SharedMemory) {
        let form = forms[Int(s.y)], lane = mask.trailingZeroBitCount, (rows, columns) = (form.rows, form.columns), each = rows * columns / 32
        func number(_ n: Int32) -> Int { Int(r[Int(n)][lane: lane]) }
        let left = (at: r.wide(Int(s.b))[lane], row: number(s.a)), right = (at: r.wide(Int(s.e))[lane], row: number(s.c)), count = number(s.f)
        var all = [Float](repeating: 0, count: rows * columns)
        // As much at once as stays in the nearest memory.
        let most = 128
        var a = [Float](repeating: 0, count: rows * most), b = [Float](repeating: 0, count: most * columns), k = 0
        while k < count {
            let n = min(most, count - k)
            for i in 0..<rows { read(form.left.scalar, left, !form.left.isTurned, i, k, n, memory) { a[i * n + $0] = $1 } }
            for j in 0..<columns { read(form.right.scalar, right, form.right.isTurned, j, k, n, memory) { b[$0 * columns + j] = $1 } }
            var out = all.mutableSpan
            out.add(product: MatrixSpan(a.span, rows: rows, columns: n), MatrixSpan(b.span, rows: n, columns: columns))
            k += n
        }
        for l in 0..<32 {
            let view = memory[sums &+ UInt64(Int(s.z) + l * Int(s.w))]
            for i in 0..<each { let old: Float = view.load(at: 4 * i); view.store(old + all[l * each + i], at: 4 * i) }
        }
    }
    /// Reads some of the numbers that are multiplied, of row `i` on the left or column `i` on the right. They may follow each other in memory.
    @inline(__always) private func read(_ k: Scalar, _ m: (at: UInt64, row: Int), _ isAlong: Bool, _ i: Int, _ first: Int, _ n: Int, _ memory: borrowing SharedMemory, _ body: (Int, Float) -> Void) {
        let size = k.byteCount, view = memory[m.at &+ UInt64(size * (isAlong ? i * m.row + first : first * m.row + i))], step = size * (isAlong ? 1 : m.row)
        switch k {
        case .half: for l in 0..<n { body(l, Float(Float16(bitPattern: view.load(at: l * step)))) }
        case .bfloat: for l in 0..<n { body(l, Float(bitPattern: UInt32(view.load(at: l * step, as: UInt16.self)) << 16)) }
        default: for l in 0..<n { body(l, view.load(at: l * step)) }
        }
    }
    /// The row, the column and the existence of sum `a` of each thread, of which each has `x`, in rows of `y`.
    func placeOfSum(_ s: Step, _ r: inout MutableSpan<Lanes>) {
        let i = r[Int(s.a)]
        var row = Lanes.none, column = Lanes.none, isThere = Lanes.none
        for l in 0..<32 {
            let mine = i[lane: l], n = UInt32(l) &* UInt32(s.x) &+ mine
            row[lane: l] = n / UInt32(s.y); column[lane: l] = n % UInt32(s.y); isThere[lane: l] = mine < UInt32(s.x) ? 1 : 0
        }
        r[Int(s.d)] = row; r[Int(s.d) + 1] = column; r[Int(s.d) + 2] = isThere
    }
}
