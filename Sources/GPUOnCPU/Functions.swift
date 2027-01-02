// GPUOnCPU/Functions.swift
// What takes more than one instruction: functions of numbers, what the threads of a SIMD group do together, and numbers of 64 bits.

import _Builtin_intrinsics.arm.neon
import ShaderIR
import SIMDKit
import Sync

private typealias Eight = SIMD8<Float>

extension Lanes {
    /// A function of fractions, eight at a time.
    @inline(__always) fileprivate func eights(_ f: (Eight) -> Eight) -> Lanes {
        var out = Lanes.none
        for q in 0..<4 { let y = f(Eight(lowHalf: fractions(self[2 * q]), highHalf: fractions(self[2 * q + 1]))); out[2 * q] = bits(y.lowHalf); out[2 * q + 1] = bits(y.highHalf) }
        return out
    }
    @inline(__always) fileprivate func eights(_ b: Lanes, _ f: (Eight, Eight) -> Eight) -> Lanes {
        var out = Lanes.none
        for q in 0..<4 {
            let y = f(Eight(lowHalf: fractions(self[2 * q]), highHalf: fractions(self[2 * q + 1])), Eight(lowHalf: fractions(b[2 * q]), highHalf: fractions(b[2 * q + 1])))
            out[2 * q] = bits(y.lowHalf); out[2 * q + 1] = bits(y.highHalf)
        }
        return out
    }
    @inline(__always) fileprivate func floats(_ f: (Float) -> Float) -> Lanes { each { f(Float(bitPattern: $0)).bitPattern } }
    @inline(__always) fileprivate func floats(_ b: Lanes, _ f: (Float, Float) -> Float) -> Lanes { each(b) { f(Float(bitPattern: $0), Float(bitPattern: $1)).bitPattern } }
}

/// The power of e, also where its logarithm to the base 2 has more digits than a `Float`.
@inline(__always) private func exponential(_ x: Eight, _ log2: Float = 1.44269504, _ rest: Float = 1.92596299e-8) -> Eight {
    let p = x * log2
    let error = (-p).addingProduct(x, Eight(repeating: log2)) + x * rest
    let y = p.exp2(), z = y.addingProduct(y, error * 0.693147181)
    return z.replacing(with: .infinity, where: p .>= 128).replacing(with: 0, where: p .< -149).replacing(with: x, where: x .!= x)
}
@inline(__always) private func logarithm(_ x: Eight) -> Eight {
    x.log2().replacing(with: -.infinity, where: x .== 0).replacing(with: .nan, where: x .< 0).replacing(with: .infinity, where: x .== .infinity).replacing(with: x, where: x .!= x)
}

extension Tape {
    @inline(never) func function(_ s: Step, _ r: inout MutableSpan<Lanes>) {
        let a = r[Int(s.a)], b = s.b < 0 ? Lanes.none : r[Int(s.b)], c = s.c < 0 ? Lanes.none : r[Int(s.c)]
        if s.x >= 256 {
            // Whole numbers divided. Nobody knows what comes of a zero, except that nothing stops.
            let isRest = s.x == Int32(Op.remainder.rawValue) + 256
            r[Int(s.d)] = s.k.isSigned
                ? a.each(b) { let x = Int32(bitPattern: $0), y = Int32(bitPattern: $1); return UInt32(bitPattern: y == 0 ? 0 : isRest ? x.remainderReportingOverflow(dividingBy: y).partialValue : x.dividedReportingOverflow(by: y).partialValue) }
                : a.each(b) { $1 == 0 ? 0 : isRest ? $0 % $1 : $0 / $1 }
            return
        }
        let width = UInt32(s.k.byteCount * 8), f = Function(rawValue: UInt8(truncatingIfNeeded: s.x)) ?? .sin, isSigned = s.k.isSigned
        let y: Lanes = switch f {
        case .sin: a.eights { $0.sineAndCosine().sine }
        case .cos: a.eights { $0.sineAndCosine().cosine }
        case .tan: a.eights { let (s, c) = $0.sineAndCosine(); return s / c }
        case .sinpi: a.floats { Self.ofTurn($0).0 }
        case .cospi: a.floats { Self.ofTurn($0).1 }
        case .tanpi: a.floats { let (s, c) = Self.ofTurn($0); return s / c }
        case .asin: a.eights { Eight.angle(y: $0, x: ((1 - $0) * (1 + $0)).squareRoot()) }
        case .acos: a.eights { Eight.angle(y: ((1 - $0) * (1 + $0)).squareRoot(), x: $0) }
        case .atan: a.eights { Eight.angle(y: $0, x: Eight(repeating: 1)) }
        case .atan2: a.eights(b) { Eight.angle(y: $0, x: $1) }
        case .exp: a.eights { exponential($0) }
        case .exp2: a.eights { exponential($0, 1, 0) }
        case .exp10: a.eights { exponential($0, 3.32192802, 7.23e-8) }
        case .log: a.eights { logarithm($0) * 0.693147181 }
        case .log2: a.eights { logarithm($0) }
        case .log10: a.eights { logarithm($0) * 0.301029996 }
        case .pow, .powr: a.eights(b) { (x: Eight, p: Eight) -> Eight in
            let y = (x.magnitudes.log2() * p).exp2().replacing(with: 0, where: x .== 0).replacing(with: .infinity, where: (x .== 0) .& (p .< 0))
            if f == .powr { return y.replacing(with: 1, where: p .== 0) }
            // Of a negative number there are only whole powers, and the odd ones are negative.
            let half = p * 0.5, isWhole = p.rounded(.down) .== p, isOdd = isWhole .& (half.rounded(.down) .!= half)
            return y.replacing(with: -y, where: (x .< 0) .& isOdd).replacing(with: .nan, where: (x .< 0) .& .!isWhole).replacing(with: 1, where: p .== 0)
        }
        case .sinh: a.eights { x in let e = exponential(x), z = x * x; return ((e - 1 / e) * 0.5).replacing(with: x + x * z * (0.166666667 + z * (8.33333377e-3 + z * 1.98412701e-4)), where: x.magnitudes .< 0.5) }
        case .cosh: a.eights { let e = exponential($0); return (e + 1 / e) * 0.5 }
        case .tanh: a.eights { x in
            let y = x.greater(Eight(repeating: -10)).lesser(Eight(repeating: 10)), e = exponential(y * 2), z = y * y
            let small = y + y * z * (-0.333333333 + z * (0.133333333 + z * (-0.0539682540 + z * 0.0218694885)))
            return ((e - 1) / (e + 1)).replacing(with: small, where: y.magnitudes .< 0.25).replacing(with: x, where: x .!= x)
        }
        case .asinh: a.eights { x in let m = x.magnitudes, z = x * x; return (logarithm(m + (z + 1).squareRoot()) * 0.693147181).replacing(with: m - m * z * (0.166666667 - z * (0.075 - z * 0.0446428571)), where: m .< 0.2).signed(as: x) }
        case .acosh: a.eights { logarithm($0 + (($0 - 1) * ($0 + 1)).squareRoot()) * 0.693147181 }
        case .atanh: a.eights { x in let z = x * x; return (logarithm((1 + x) / (1 - x)) * 0.34657359).replacing(with: x + x * z * (0.333333333 + z * (0.2 + z * 0.142857143)), where: x.magnitudes .< 0.2) }
        case .round: a.floats { $0.rounded(.toNearestOrAwayFromZero) }
        case .sign: s.k.isFloat ? a.floats { $0 > 0 ? 1 : $0 < 0 ? -1 : 0 } : a.each { UInt32(bitPattern: Int32(bitPattern: $0).signum()) }
        case .fmod: a.floats(b) { $0.truncatingRemainder(dividingBy: $1) }
        case .ldexp: a.each(b) { Self.scaled(Float(bitPattern: $0), Int32(bitPattern: $1)).bitPattern }
        case .frexp:
            s.k == .float ? a.floats { $0 == 0 || !$0.isFinite ? $0 : $0 / Self.scaled(1, Int32($0.exponent) + 1) } : a.each { let x = Float(bitPattern: $0); return x == 0 || !x.isFinite ? 0 : UInt32(bitPattern: Int32(x.exponent) + 1) }
        case .ilogb: a.each { let x = Float(bitPattern: $0); return UInt32(bitPattern: x == 0 || x.isNaN ? .min : x.isFinite ? Int32(x.exponent) : .max) }
        case .nextafter: a.floats(b) { $0 == $1 || $0.isNaN ? $1 : $1.isNaN ? $1 : $0 < $1 ? $0.nextUp : $0.nextDown }

        case .popcount: a.closed(as: s.k).each { UInt32($0.nonzeroBitCount) }
        case .clz: a.closed(as: s.k).each { UInt32($0.leadingZeroBitCount) &- (32 &- width) }
        case .ctz: a.closed(as: s.k).each { min(UInt32($0.trailingZeroBitCount), width) }
        case .reverseBits: a.each { x in var y: UInt32 = 0; for i in 0..<32 { y |= (x &>> UInt32(i) & 1) &<< UInt32(31 - i) }; return y &>> (32 &- width) }
        case .rotate: a.closed(as: s.k).each(b) { let n = $1 % width; return n == 0 ? $0 : $0 &<< n | $0 &>> (width &- n) }
        case .multiplyHigh: isSigned ? a.each(b) { UInt32(truncatingIfNeeded: (Int64(Int32(bitPattern: $0)) &* Int64(Int32(bitPattern: $1))) >> Int64(width)) } : a.each(b) { UInt32(truncatingIfNeeded: (UInt64($0) &* UInt64($1)) >> UInt64(width)) }
        case .multiplyHighAdd: isSigned ? a.each(b, c) { UInt32(truncatingIfNeeded: (Int64(Int32(bitPattern: $0)) &* Int64(Int32(bitPattern: $1))) >> Int64(width)) &+ $2 } : a.each(b, c) { UInt32(truncatingIfNeeded: (UInt64($0) &* UInt64($1)) >> UInt64(width)) &+ $2 }
        case .extractBits: a.closed(as: s.k).each(b, c) { let n = min($2, width); return n == 0 || $1 >= width ? 0 : isSigned ? UInt32(bitPattern: Int32(bitPattern: ($0 &>> $1) &<< (32 &- n)) >> Int32(32 &- n)) : n == 32 ? $0 &>> $1 : $0 &>> $1 & (1 &<< n &- 1) }
        case .addSaturated: a.each(b) { Self.clamped(Self.whole($0, isSigned) + Self.whole($1, isSigned), width, isSigned) }
        case .subtractSaturated: a.each(b) { Self.clamped(Self.whole($0, isSigned) - Self.whole($1, isSigned), width, isSigned) }
        case .multiplyAddSaturated: a.each(b, c) { Self.clamped(Self.whole($0, isSigned).multipliedFully(by: Self.whole($1, isSigned), plus: Self.whole($2, isSigned)), width, isSigned) }
        case .halfSum: a.each(b) { UInt32(truncatingIfNeeded: (Self.whole($0, isSigned) + Self.whole($1, isSigned)) >> 1) }
        case .halfSumUp: a.each(b) { UInt32(truncatingIfNeeded: (Self.whole($0, isSigned) + Self.whole($1, isSigned) + 1) >> 1) }
        case .multiply24: a.each(b) { Self.short($0, isSigned) &* Self.short($1, isSigned) }
        case .multiplyAdd24: a.each(b, c) { Self.short($0, isSigned) &* Self.short($1, isSigned) &+ $2 }
        default: .none
        }
        r[Int(s.d)] = y
    }
    /// Sine and cosine of so many halves of a turn.
    private static func ofTurn(_ x: Float) -> (Float, Float) { let (s, c) = Maths.sineAndCosine(Double(x.truncatingRemainder(dividingBy: 2)) * .pi); return (Float(s), Float(c)) }
    private static func scaled(_ x: Float, _ n: Int32) -> Float { x * Float(sign: .plus, exponent: Int(max(min(n / 2, 127), -126)), significand: 1) * Float(sign: .plus, exponent: Int(max(min(n - n / 2, 127), -126)), significand: 1) }
    @inline(__always) private static func whole(_ x: UInt32, _ isSigned: Bool) -> Int64 { isSigned ? Int64(Int32(bitPattern: x)) : Int64(x) }
    @inline(__always) private static func clamped(_ x: Int64, _ width: UInt32, _ isSigned: Bool) -> UInt32 {
        let most = isSigned ? Int64(1) << Int64(width - 1) - 1 : Int64(1) << Int64(width) - 1
        return UInt32(truncatingIfNeeded: min(max(x, isSigned ? -most - 1 : 0), most))
    }
    @inline(__always) private static func short(_ x: UInt32, _ isSigned: Bool) -> UInt32 { isSigned ? UInt32(bitPattern: Int32(bitPattern: x &<< 8) >> 8) : x & 0xFF_FFFF }

    // MARK: Few bits

    /// Several numbers in one of 32 bits, or the number `z` of those that are in one.
    @inline(never) func packing(_ s: Step, _ r: inout MutableSpan<Lanes>) {
        let p = Packing(rawValue: s.x) ?? .unorm4x8, a = r[Int(s.a)]
        if s.y < 0 {
            r[Int(s.d)] = a.each { p.unpacked($0, Int(s.z)).bitPattern }
            return
        }
        let b = s.b < 0 ? a : r[Int(s.b)], c = s.c < 0 ? a : r[Int(s.c)], d = s.e < 0 ? a : r[Int(s.e)]
        var out = Lanes.none
        for l in 0..<32 {
            out[lane: l] = p.packed(SIMD4(Float(bitPattern: a[lane: l]), Float(bitPattern: b[lane: l]), Float(bitPattern: c[lane: l]), Float(bitPattern: d[lane: l])), s.y & 255, clamps: s.y >> 8 != 0)
        }
        r[Int(s.d)] = out
    }

    // MARK: The threads of a SIMD group

    @inline(never) func together(_ s: Step, _ r: inout MutableSpan<Lanes>, _ mask: UInt32) {
        let f = Function(rawValue: UInt8(truncatingIfNeeded: s.x)) ?? .simdSum, isQuad = f.rawValue >= Function.quadSum.rawValue, width = isQuad ? 4 : 32
        let a = s.a < 0 ? Lanes.none : r[Int(s.a)], b = s.b < 0 ? Lanes.none : r[Int(s.b)], k = s.k
        // What four do is what all do, only with fewer.
        let all = isQuad ? f.ofAll : f
        @inline(__always) func here(_ l: Int) -> Bool { mask &>> UInt32(l) & 1 != 0 }
        @inline(__always) func combined(_ f: Function, _ x: UInt32, _ y: UInt32) -> UInt32 {
            if k.isFloat {
                let p = Float(bitPattern: x), q = Float(bitPattern: y)
                let z: Float = switch f { case .simdSum: p + q; case .simdProduct: p * q; case .simdMin: Float.minimum(p, q); default: Float.maximum(p, q) }
                return z.bitPattern
            }
            return switch f {
            case .simdSum: x &+ y
            case .simdProduct: x &* y
            case .simdMin: k.isSigned ? UInt32(bitPattern: min(Int32(bitPattern: x), Int32(bitPattern: y))) : min(x, y)
            case .simdMax: k.isSigned ? UInt32(bitPattern: max(Int32(bitPattern: x), Int32(bitPattern: y))) : max(x, y)
            case .simdAnd: x & y
            case .simdOr: x | y
            default: x ^ y
            }
        }
        /// What changes nothing.
        func neutral(_ f: Function) -> UInt32 {
            switch f {
            case .simdSum, .simdOr, .simdXor: 0
            case .simdProduct: k.isFloat ? Float(1).bitPattern : 1
            case .simdMin: k.isFloat ? Float.infinity.bitPattern : k.isSigned ? UInt32(bitPattern: .max) : .max
            case .simdMax: k.isFloat ? (-Float.infinity).bitPattern : k.isSigned ? UInt32(bitPattern: .min) : 0
            default: .max
            }
        }
        var out = Lanes.none
        switch all {
        case .simdSum where k.isFloat && !isQuad:
            let x = a.or(.none, mask: mask)
            var sum = Fractions.zero
            for q in 0..<8 { sum = vaddq_f32(sum, fractions(x[q])) }
            out = Lanes(all: vaddvq_f32(sum).bitPattern)
        case .simdSum, .simdProduct, .simdMin, .simdMax, .simdAnd, .simdOr, .simdXor:
            for g in stride(from: 0, to: 32, by: width) {
                var x = neutral(all)
                for l in g..<g + width where here(l) { x = combined(all, x, a[lane: l]) }
                for l in g..<g + width { out[lane: l] = x }
            }
            if k.byteCount < 4 && k.isInteger { out = out.cut(to: k) }
        case .simdPrefixSum, .simdPrefixSumInclusive, .simdPrefixProduct, .simdPrefixProductInclusive:
            let what: Function = all == .simdPrefixSum || all == .simdPrefixSumInclusive ? .simdSum : .simdProduct, isInclusive = all == .simdPrefixSumInclusive || all == .simdPrefixProductInclusive
            for g in stride(from: 0, to: 32, by: width) {
                var x = neutral(what)
                for l in g..<g + width where here(l) { let y = combined(what, x, a[lane: l]); out[lane: l] = isInclusive ? y : x; x = y }
            }
            if k.byteCount < 4 && k.isInteger { out = out.cut(to: k) }
        case .simdBroadcastFirst: for g in stride(from: 0, to: 32, by: width) { let x = a[lane: (g..<g + width).first(where: here) ?? g]; for l in g..<g + width { out[lane: l] = x } }
        case .simdBroadcast, .simdShuffle: for l in 0..<32 { out[lane: l] = a[lane: l & ~(width - 1) | Int(b[lane: l]) & (width - 1)] }
        case .simdShuffleXor: for l in 0..<32 { out[lane: l] = a[lane: l & ~(width - 1) | (l ^ Int(b[lane: l])) & (width - 1)] }
        // Down is towards the first one: each gets what one further up has.
        case .simdShuffleDown, .simdRotateDown, .simdShuffleUp, .simdRotateUp:
            let isDown = all == .simdShuffleDown || all == .simdRotateDown
            for l in 0..<32 { let by = Int(b[lane: l]); out[lane: l] = a[lane: l & ~(width - 1) | (isDown ? l &+ by : l &- by) & (width - 1)] }
        case .simdFillDown, .simdFillUp:
            let c = r[Int(s.c)], isDown = all == .simdFillDown
            for l in 0..<32 {
                let by = Int(c[lane: l]) & (width - 1), g = l & ~(width - 1), at = l - g
                out[lane: l] = isDown ? (at + by < width ? a[lane: l + by] : b[lane: g + at + by - width]) : (at >= by ? a[lane: l - by] : b[lane: g + width + at - by])
            }
        case .simdAny, .simdAll, .simdBallot, .simdActive:
            let these = all == .simdActive ? mask : a.mask & mask
            for g in stride(from: 0, to: 32, by: width) {
                let part: UInt32 = width == 32 ? .max : 15 << UInt32(g), x = these & part
                let y: UInt32 = switch all { case .simdAny: x != 0 ? .max : 0; case .simdAll: x == mask & part ? .max : 0; default: x >> UInt32(g) }
                for l in g..<g + width { out[lane: l] = y }
            }
        case .simdIsFirst: for g in stride(from: 0, to: 32, by: width) { if let l = (g..<g + width).first(where: here) { out[lane: l] = .max } }
        default: break
        }
        r[Int(s.d)] = out
    }

    /// Eight by eight numbers, which are in two registers row by row.
    @inline(never) func matrix(_ s: Step, _ r: inout MutableSpan<Lanes>, _ memory: borrowing SharedMemory) {
        let f = Function(rawValue: UInt8(truncatingIfNeeded: s.x)) ?? .matrixFill, d = Int(s.d)
        /// The two halves of a row.
        @inline(__always) func row(_ m: (Lanes, Lanes), _ i: Int) -> (Fractions, Fractions) { let h = i < 4 ? m.0 : m.1, q = 2 * (i & 3); return (fractions(h[q]), fractions(h[q + 1])) }
        @inline(__always) func both(_ n: Int32) -> (Lanes, Lanes) { (r[Int(n)], r[Int(n) + 1]) }
        switch f {
        case .matrixMultiply, .matrixMultiplyAdd:
            let a = both(s.a), b = both(s.b), c = s.c < 0 ? (Lanes.none, Lanes.none) : both(s.c)
            let (b0, b1, b2, b3, b4, b5, b6, b7) = (row(b, 0), row(b, 1), row(b, 2), row(b, 3), row(b, 4), row(b, 5), row(b, 6), row(b, 7))
            var out = c
            for i in 0..<8 {
                let (x, y) = row(a, i)
                var (p, q) = row(c, i)
                p = vfmaq_n_f32(p, b0.0, x[0]); q = vfmaq_n_f32(q, b0.1, x[0]); p = vfmaq_n_f32(p, b1.0, x[1]); q = vfmaq_n_f32(q, b1.1, x[1])
                p = vfmaq_n_f32(p, b2.0, x[2]); q = vfmaq_n_f32(q, b2.1, x[2]); p = vfmaq_n_f32(p, b3.0, x[3]); q = vfmaq_n_f32(q, b3.1, x[3])
                p = vfmaq_n_f32(p, b4.0, y[0]); q = vfmaq_n_f32(q, b4.1, y[0]); p = vfmaq_n_f32(p, b5.0, y[1]); q = vfmaq_n_f32(q, b5.1, y[1])
                p = vfmaq_n_f32(p, b6.0, y[2]); q = vfmaq_n_f32(q, b6.1, y[2]); p = vfmaq_n_f32(p, b7.0, y[3]); q = vfmaq_n_f32(q, b7.1, y[3])
                let at = 2 * (i & 3)
                if i < 4 { out.0[at] = bits(p); out.0[at + 1] = bits(q) } else { out.1[at] = bits(p); out.1[at + 1] = bits(q) }
            }
            r[d] = out.0; r[d + 1] = out.1
        case .matrixOfLanes:
            let x = r[Int(s.a)], y = r[Int(s.b)]
            for h in 0..<2 {
                r[d + h] = Lanes { q in
                    // Row and half of a row; threads next to each other have numbers next to each other.
                    let row = q >> 1, from = 4 * h + 2 * (q & 1) + row >> 1
                    return row & 1 == 0 ? vzip1q_u32(x[from], y[from]) : vzip2q_u32(x[from], y[from])
                }
            }
        case .lanesOfMatrix:
            let m = both(s.a)
            @inline(__always) func half(_ from: Int, _ isUpper: Int) -> Quad { let h = from < 4 ? m.0 : m.1; return h[2 * (2 * (from & 1) + isUpper) + (from >> 1 & 1)] }
            r[d] = Lanes { vuzp1q_u32(half($0, 0), half($0, 1)) }
            r[d + 1] = Lanes { vuzp2q_u32(half($0, 0), half($0, 1)) }
        case .matrixFill:
            let x = r[Int(s.a)][0][0]
            for h in 0..<2 { r[d + h] = Lanes { q in var v = Quad.zero; let row = 4 * h + q >> 1; if row >> 2 == q & 1 { v[row & 3] = x }; return v } }
        default:
            // All threads have the same place.
            let place = r.span.wide(Int(s.b))[0], step = s.c < 0 ? Int(s.z) : Int(r[Int(s.c)][0][0]), size = s.k.byteCount, view = memory[place]
            if f == .matrixLoad {
                var rows: InlineArray<8, (Quad, Quad)> = InlineArray(repeating: (.zero, .zero))
                for i in 0..<8 {
                    let at = i * step * size
                    rows[i] = size == 4 ? (view.load(at: at, else: .zero), view.load(at: at + 16, else: .zero)) : (vmovl_u16(view.load(at: at, else: .zero)), vmovl_u16(view.load(at: at + 8, else: .zero)))
                }
                if s.y == 1 { Self.turn(&rows) }
                for h in 0..<2 { let m: Lanes = [rows[4 * h].0, rows[4 * h].1, rows[4 * h + 1].0, rows[4 * h + 1].1, rows[4 * h + 2].0, rows[4 * h + 2].1, rows[4 * h + 3].0, rows[4 * h + 3].1]; r[d + h] = m.opened(from: s.k) }
            } else {
                let m = (r[Int(s.a)].closed(as: s.k), r[Int(s.a) + 1].closed(as: s.k))
                var rows: InlineArray<8, (Quad, Quad)> = InlineArray(repeating: (.zero, .zero))
                for i in 0..<8 { let h = i < 4 ? m.0 : m.1; rows[i] = (h[2 * (i & 3)], h[2 * (i & 3) + 1]) }
                if s.y == 1 { Self.turn(&rows) }
                for i in 0..<8 {
                    let at = i * step * size
                    if size == 4 { view.store(rows[i].0, at: at); view.store(rows[i].1, at: at + 16) } else { view.store(vmovn_u32(rows[i].0), at: at); view.store(vmovn_u32(rows[i].1), at: at + 8) }
                }
            }
        }
    }
    private static func turn(_ m: inout InlineArray<8, (Quad, Quad)>) {
        let a = turned(m[0].0, m[1].0, m[2].0, m[3].0), b = turned(m[0].1, m[1].1, m[2].1, m[3].1), c = turned(m[4].0, m[5].0, m[6].0, m[7].0), d = turned(m[4].1, m[5].1, m[6].1, m[7].1)
        m = [(a.0, c.0), (a.1, c.1), (a.2, c.2), (a.3, c.3), (b.0, d.0), (b.1, d.1), (b.2, d.2), (b.3, d.3)]
    }

    // MARK: 64 bits

    func widen(_ s: Step, _ r: inout MutableSpan<Lanes>) {
        let a = r[Int(s.a)], b = s.b >= 0 ? r[Int(s.b)] : s.k.isSigned ? a.map { bits(vshlq_s32(signed($0), vdupq_n_s32(-31))) } : .none
        for h in 0..<2 { r[Int(s.d) + h] = Lanes { q in let from = 4 * h + q >> 1; return q & 1 == 0 ? vzip1q_u32(a[from], b[from]) : vzip2q_u32(a[from], b[from]) } }
    }
    @inline(never) func wide(_ s: Step, _ r: inout MutableSpan<Lanes>) {
        if s.x == 513 {
            // A fraction as a whole number, as near as there is one.
            let a = r[Int(s.a)], isSigned = s.k.isSigned
            r.put(WideLanes { l in
                let x = Float(bitPattern: a[lane: l])
                if x.isNaN { return 0 }
                return isSigned ? UInt64(bitPattern: x >= 0x1p63 ? .max : x < -0x1p63 ? .min : Int64(x)) : x >= 0x1p64 ? .max : x <= 0 ? 0 : UInt64(x)
            }, at: Int(s.d))
            return
        }
        let a = r.span.wide(Int(s.a)), isSigned = s.k.isSigned
        if s.x == 512 { r[Int(s.d)] = Lanes { q in Quad { l in (isSigned ? Float(Int64(bitPattern: a[4 * q + l])) : Float(a[4 * q + l])).bitPattern } }; return }
        let b = s.b < 0 ? a : r.span.wide(Int(s.b)), c = s.c < 0 ? a : r.span.wide(Int(s.c))
        if s.x < 256, let op = Op(rawValue: UInt8(s.x)) {
            if op.rawValue >= Op.equal.rawValue {
                r[Int(s.d)] = Lanes { q in Quad { l in
                    let x = a[4 * q + l], y = b[4 * q + l], p = Int64(bitPattern: x), q = Int64(bitPattern: y)
                    let isSo = switch op { case .equal: x == y; case .notEqual: x != y; case .less: isSigned ? p < q : x < y; default: isSigned ? p <= q : x <= y }
                    return isSo ? .max : 0
                } }
                return
            }
            r.put(WideLanes { l in
                let x = a[l], y = b[l], p = Int64(bitPattern: x), q = Int64(bitPattern: y)
                return switch op {
                case .add: x &+ y
                case .subtract: x &- y
                case .multiply: x &* y
                case .divide: y == 0 ? 0 : isSigned ? UInt64(bitPattern: p.dividedReportingOverflow(by: q).partialValue) : x / y
                case .remainder: y == 0 ? 0 : isSigned ? UInt64(bitPattern: p.remainderReportingOverflow(dividingBy: q).partialValue) : x % y
                case .and: x & y
                case .or: x | y
                case .xor: x ^ y
                case .shiftLeft: x &<< y
                default: isSigned ? UInt64(bitPattern: p &>> q) : x &>> y
                }
            }, at: Int(s.d))
            return
        }
        let f = Function(rawValue: UInt8(truncatingIfNeeded: s.x - 256)) ?? .min
        let y = WideLanes { l in
            let x = a[l], y = b[l], z = c[l], p = Int64(bitPattern: x), q = Int64(bitPattern: y)
            func least(_ x: UInt64, _ y: UInt64) -> UInt64 { isSigned ? UInt64(bitPattern: min(Int64(bitPattern: x), Int64(bitPattern: y))) : min(x, y) }
            func most(_ x: UInt64, _ y: UInt64) -> UInt64 { isSigned ? UInt64(bitPattern: max(Int64(bitPattern: x), Int64(bitPattern: y))) : max(x, y) }
            return switch f {
            case .min: least(x, y)
            case .max: most(x, y)
            case .clamp: least(most(x, y), z)
            case .min3: least(least(x, y), z)
            case .max3: most(most(x, y), z)
            case .median3: most(least(x, y), least(most(x, y), z))
            case .abs: isSigned ? p.magnitude : x
            case .absDifference: most(x, y) &- least(x, y)
            case .sign: UInt64(bitPattern: p.signum())
            case .popcount: UInt64(x.nonzeroBitCount)
            case .clz: UInt64(x.leadingZeroBitCount)
            case .ctz: UInt64(x.trailingZeroBitCount)
            case .reverseBits: { var v: UInt64 = 0; for i in 0..<64 { v |= (x &>> UInt64(i) & 1) &<< UInt64(63 - i) }; return v }()
            case .rotate: x &<< y | x &>> (64 &- y & 63)
            case .multiplyHigh: isSigned ? UInt64(bitPattern: p.multipliedFullWidth(by: q).high) : x.multipliedFullWidth(by: y).high
            case .multiplyHighAdd: (isSigned ? UInt64(bitPattern: p.multipliedFullWidth(by: q).high) : x.multipliedFullWidth(by: y).high) &+ z
            case .addSaturated: isSigned ? { let (v, o) = p.addingReportingOverflow(q); return UInt64(bitPattern: o ? (p < 0 ? .min : .max) : v) }() : { let (v, o) = x.addingReportingOverflow(y); return o ? .max : v }()
            case .subtractSaturated: isSigned ? { let (v, o) = p.subtractingReportingOverflow(q); return UInt64(bitPattern: o ? (p < 0 ? .min : .max) : v) }() : x > y ? x - y : 0
            case .halfSum: isSigned ? UInt64(bitPattern: (p & q) &+ (p ^ q) >> 1) : (x & y) &+ (x ^ y) >> 1
            case .halfSumUp: isSigned ? UInt64(bitPattern: (p | q) &- (p ^ q) >> 1) : (x | y) &- (x ^ y) >> 1
            default: 0
            }
        }
        if s.n == 2 { r.put(y, at: Int(s.d)) } else { r[Int(s.d)] = Lanes { q in Quad { l in UInt32(truncatingIfNeeded: y[4 * q + l]) } } }
    }
}

// Written as a list in brackets, it would be an array first, on the heap.
extension Quad { @inline(__always) init(_ f: (Int) -> UInt32) { self = SIMD4(f(0), f(1), f(2), f(3)) } }
extension Int64 {
    /// The product and a sum, or the nearest number if that is too large.
    fileprivate func multipliedFully(by o: Int64, plus c: Int64) -> Int64 { let (p, isMore) = multipliedReportingOverflow(by: o); if isMore { return .max }; let (s, o) = p.addingReportingOverflow(c); return o ? .max : s }
}
extension Function {
    /// The same for all threads of a SIMD group, if it is for the four of a square.
    fileprivate var ofAll: Function {
        switch self {
        case .quadSum: .simdSum; case .quadProduct: .simdProduct; case .quadMin: .simdMin; case .quadMax: .simdMax; case .quadAnd: .simdAnd; case .quadOr: .simdOr; case .quadXor: .simdXor
        case .quadPrefixSum: .simdPrefixSum; case .quadPrefixSumInclusive: .simdPrefixSumInclusive; case .quadPrefixProduct: .simdPrefixProduct; case .quadPrefixProductInclusive: .simdPrefixProductInclusive
        case .quadBroadcast: .simdBroadcast; case .quadBroadcastFirst: .simdBroadcastFirst; case .quadShuffle: .simdShuffle; case .quadShuffleDown: .simdShuffleDown; case .quadShuffleUp: .simdShuffleUp
        case .quadRotateDown: .simdRotateDown; case .quadRotateUp: .simdRotateUp; case .quadShuffleXor: .simdShuffleXor; case .quadFillDown: .simdFillDown; case .quadFillUp: .simdFillUp
        case .quadAny: .simdAny; case .quadAll: .simdAll; case .quadIsFirst: .simdIsFirst; case .quadIsHelper: .simdIsHelper; case .quadBallot: .simdBallot; case .quadActive: .simdActive
        default: self
        }
    }
}

// MARK: - Few bits

extension Packing {
    /// How many bits each number has, and whether it is from −1 to 1.
    private func field(_ k: Int) -> (width: Int, shift: Int, isSigned: Bool) {
        switch self {
        case .unorm4x8, .srgb4x8: (8, 8 * k, false)
        case .snorm4x8: (8, 8 * k, true)
        case .unorm2x16: (16, 16 * k, false)
        case .snorm2x16: (16, 16 * k, true)
        case .unorm10a2: (k < 3 ? 10 : 2, 10 * k, false)
        case .snorm10a2: (k < 3 ? 10 : 2, 10 * k, true)
        case .unorm565: k == 0 ? (5, 0, false) : k == 1 ? (6, 5, false) : (5, 11, false)
        case .e4m3x4, .e5m2x4: (8, 8 * k, true)
        case .e2m1x8: (4, 4 * k, true)
        }
    }
    /// How many bits are for the exponent and behind the point.
    private var parts: (exponent: Int, mantissa: Int)? { switch self { case .e4m3x4: (4, 3); case .e5m2x4: (5, 2); case .e2m1x8: (2, 1); default: nil } }

    func packed(_ v: SIMD4<Float>, _ rounding: Int32, clamps: Bool) -> UInt32 {
        var out: UInt32 = 0
        for k in 0..<(self == .unorm2x16 || self == .snorm2x16 ? 2 : self == .unorm565 ? 3 : 4) {
            let (width, shift, isSigned) = field(k), x = v[k], bits: UInt32
            if let (e, m) = parts { bits = Self.small(x, e, m, rounding, clamps: clamps) } else {
                let most = Float(1 << (isSigned ? width - 1 : width) - 1)
                var y = x.isNaN ? 0 : min(max(x, isSigned ? -1 : 0), 1)
                if self == .srgb4x8, k < 3 { y = y <= 0.0031308 ? y * 12.92 : 1.055 * Float(Maths.power(Double(y), 1 / 2.4)) - 0.055 }
                bits = UInt32(bitPattern: Int32((y * most).rounded())) & (1 << UInt32(width) - 1)
            }
            out |= bits << UInt32(shift)
        }
        return out
    }
    func unpacked(_ word: UInt32, _ k: Int) -> Float {
        let (width, shift, isSigned) = field(k), b = word >> UInt32(shift) & (1 << UInt32(width) - 1)
        if let (e, m) = parts { return Self.large(b, e, m) }
        if isSigned { return max(Float(Int32(bitPattern: b << UInt32(32 - width)) >> Int32(32 - width)) / Float(1 << (width - 1) - 1), -1) }
        let x = Float(b) / Float(1 << width - 1)
        return self == .srgb4x8 && k < 3 ? (x <= 0.04045 ? x / 12.92 : Float(Maths.power((Double(x) + 0.055) / 1.055, 2.4))) : x
    }
    /// The largest exponent of e5m2 is for ∞ and what isn't a number, as in `half`. e4m3 has only one number that isn't any, and e2m1 none at all.
    private static func large(_ b: UInt32, _ e: Int, _ m: Int) -> Float {
        let sign: Float = b >> UInt32(e + m) & 1 == 1 ? -1 : 1, exponent = Int(b >> UInt32(m)) & (1 << e - 1), mantissa = Int(b) & (1 << m - 1), bias = 1 << (e - 1) - 1
        if e == 5, exponent == 31 { return mantissa == 0 ? sign * .infinity : .nan }
        if e == 4, exponent == 15, mantissa == 7 { return .nan }
        let x = exponent == 0 ? Float(mantissa) : Float(mantissa + 1 << m)
        return sign * x * Float(sign: .plus, exponent: max(exponent, 1) - bias - m, significand: 1)
    }
    /// - Parameter rounding: To the nearest (0) where the even one wins, towards zero (1), up (2), down (3), or to the nearest where the larger one wins (4).
    private static func small(_ x: Float, _ e: Int, _ m: Int, _ rounding: Int32, clamps: Bool) -> UInt32 {
        let sign: UInt32 = x.sign == .minus ? 1 << UInt32(e + m) : 0, bias = 1 << (e - 1) - 1
        // The largest number that there is, and what stands for more than that.
        let largest: UInt32 = e == 5 ? 0x7B : e == 4 ? 0x7E : 7, more: UInt32 = e == 5 ? 0x7C : e == 4 ? 0x7F : 7
        if x.isNaN { return e == 5 ? sign | 0x7E : e == 4 ? sign | 0x7F : 0 }
        let a = x.magnitude, isNegative = sign != 0
        let rule: FloatingPointRoundingRule = switch rounding { case 0: .toNearestOrEven; case 1: .towardZero; case 2: isNegative ? .down : .up; case 3: isNegative ? .up : .down; default: .toNearestOrAwayFromZero }
        if a.isInfinite { return sign | (clamps ? largest : more) }
        let exponent = max(a == 0 ? 1 - bias : Int(a.exponent), 1 - bias)
        let y = (a * Float(sign: .plus, exponent: min(m - exponent, 120), significand: 1)).rounded(rule)
        // One that became a whole step larger runs over into the exponent, which is just right.
        let b = UInt32(y) + UInt32(exponent - 1 + bias) << UInt32(m)
        if b > largest { return sign | (clamps || rule == .towardZero || rule == .down ? largest : more) }
        return sign | b
    }
}
