// GPUOnCPU/Rows.swift
// Rows of numbers that have few bits or 16, which become `Float` where a core finds them again right away.

import _Builtin_intrinsics.arm.neon
import ShaderIR
import Sync

/// Rows of numbers in memory.
struct Rows: Sendable {
    let type: Scalar, bits: Int, group: Int?
    /// How many numbers a row has, and how many bytes there are from one row to the next.
    let width: Int, apart: Int, groupsApart: Int
    var numbers: UInt64 = 0, scales: UInt64 = 0, offsets: UInt64 = 0

    var makeSense: Bool { [2, 4, 8, 16, 32].contains(bits) && (group.map { $0 > 0 && $0 * bits % 32 == 0 && width % $0 == 0 } ?? true) }
    /// How many bytes of numbers and of scales so many rows take.
    func byteCount(_ rows: Int) -> (numbers: Int, scales: Int) { ((rows - 1) * apart + width * bits / 8, group.map { (rows - 1) * groupsApart + width / $0 * type.byteCount } ?? 0) }

    /// The scale and the offset of a group of a row.
    private struct Scales: ~Copyable, ~Escapable {
        let type: Scalar, scales: RawSpan, offsets: RawSpan
        @_lifetime(copy scales, copy offsets) init(_ type: Scalar, _ scales: RawSpan, _ offsets: RawSpan) { self.type = type; self.scales = scales; self.offsets = offsets }
        subscript(g: Int) -> (scale: Float, offset: Float) { @inline(__always) get { (type.number(scales, g), type.number(offsets, g)) } }
    }
    private func withRow(_ n: Int, in memory: borrowing SharedMemory, _ body: (RawSpan, borrowing Scales) -> Void) {
        _ = memory[numbers + UInt64(n * apart)].withSpan(width * bits / 8) { from in
            guard let group else { return body(from, Scales(type, from, from)) }
            let size = width / group * type.byteCount, here = UInt64(n * groupsApart)
            _ = memory[scales + here].withSpan(size) { scales in _ = memory[offsets + here].withSpan(size) { offsets in body(from, Scales(type, scales, offsets)) } }
        }
    }

    /// Writes a row out as `Float`.
    func write(_ n: Int, to out: inout MutableRawSpan, from memory: borrowing SharedMemory) {
        withRow(n, in: memory) { from, scales in
            guard let group else { return writeOut(from) { x, k in x.store(to: &out, at: k) } one: { x, k in out.storeBytes(of: x, toByteOffset: 4 * k, as: Float.self) } }
            for g in 0..<width / group {
                let (scale, offset) = scales[g]
                unpack(from, g * group, group) { x, y, k in
                    Sixteen(x).map { vfmaq_n_f32(vdupq_n_f32(offset), $0, scale) }.store(to: &out, at: k)
                    Sixteen(y).map { vfmaq_n_f32(vdupq_n_f32(offset), $0, scale) }.store(to: &out, at: k + 16)
                } one: { x, k in out.storeBytes(of: offset.addingProduct(x, scale), toByteOffset: 4 * k, as: Float.self) }
            }
        }
    }
    /// The sum of a row's products with other numbers.
    func dot(_ n: Int, _ others: RawSpan, _ x: borrowing Factors, from memory: borrowing SharedMemory) -> Float {
        var all: Float = 0
        let halves = x.halves.span.bytes, sums = x.sums.span
        withRow(n, in: memory) { from, scales in
            guard let group else {
                var sum = Sixteen.zero
                writeOut(from) { y, k in sum = sum.adding(y, Sixteen(others, at: k)) } one: { y, k in all += y * others.load(fromByteOffset: 4 * k, as: Float.self) }
                all += sum.sum
                return
            }
            for g in 0..<width / group {
                var sum = Sixteen.zero, rest: Float = 0
                if halves.byteCount > 0 {
                    // Two numbers of 16 bits make a `Float` in one go, and nothing is lost.
                    unpack(from, g &* group, group) { y, z, k in
                        let x = halves.load(fromByteOffset: 2 &* k, as: SIMD32<UInt16>.self)
                        sum = sum.adding(y, x.lowHalf).adding(z, x.highHalf)
                    } one: { y, k in rest += y * others.load(fromByteOffset: 4 * k, as: Float.self) }
                } else {
                    unpack(from, g &* group, group) { y, z, k in sum = sum.adding(Sixteen(y), Sixteen(others, at: k)).adding(Sixteen(z), Sixteen(others, at: k &+ 16)) } one: { y, k in rest += y * others.load(fromByteOffset: 4 * k, as: Float.self) }
                }
                let (scale, offset) = scales[g]
                all += (sum.sum + rest) * scale + offset * sums[g]
            }
        }
        return all
    }
    /// What rows are multiplied with, and what has to be known of it only once.
    struct Factors: ~Copyable {
        /// The same as numbers of 16 bits, if nothing is lost that way.
        fileprivate var halves: [Float16] = []
        /// What the numbers of each group make together, so that the offsets don't have to go to each number.
        fileprivate var sums: [Float] = []
        init(_ x: RawSpan, for rows: Rows) {
            guard let group = rows.group else { return }
            let count = rows.width / 16 * 16
            sums = [Float](repeating: 0, count: rows.width / group)
            for g in sums.indices {
                var k = g * group, sum = Sixteen.zero, rest: Float = 0
                let end = k + group
                while k + 16 <= end { sum = sum.adding(Sixteen(x, at: k)); k += 16 }
                while k < end { rest += x.load(fromByteOffset: 4 * k, as: Float.self); k += 1 }
                sums[g] = sum.sum + rest
            }
            halves = [Float16](repeating: 0, count: rows.width)
            var all = halves.mutableSpan, out = all.mutableBytes, areSame = true, k = 0
            while k < count, areSame {
                let y = Sixteen(x, at: k), low = vcombine_f16(vcvt_f16_f32(y.a), vcvt_f16_f32(y.b)), high = vcombine_f16(vcvt_f16_f32(y.c), vcvt_f16_f32(y.d))
                let back = Sixteen(vcvt_f32_f16(vget_low_f16(low)), vcvt_high_f32_f16(low), vcvt_f32_f16(vget_low_f16(high)), vcvt_high_f32_f16(high))
                areSame = back.isSame(as: y)
                out.storeBytes(of: SIMD16(lowHalf: vreinterpretq_u16_f16(low), highHalf: vreinterpretq_u16_f16(high)), toByteOffset: 2 * k, as: SIMD16<UInt16>.self)
                k += 16
            }
            if !areSame { halves = [] }
        }
    }

    /// Adds a row that is multiplied by a number.
    func add(_ n: Int, times y: Float, to sums: inout MutableRawSpan, from memory: borrowing SharedMemory) {
        withRow(n, in: memory) { from, scales in
            func add(_ x: Sixteen, _ k: Int, _ scale: Float, _ offset: Float) {
                let so = Sixteen(sums.bytes, at: k)
                Sixteen(vfmaq_n_f32(so.a, x.a, scale) + offset, vfmaq_n_f32(so.b, x.b, scale) + offset, vfmaq_n_f32(so.c, x.c, scale) + offset, vfmaq_n_f32(so.d, x.d, scale) + offset).store(to: &sums, at: k)
            }
            func one(_ x: Float, _ k: Int) { sums.storeBytes(of: sums.bytes.load(fromByteOffset: 4 * k, as: Float.self) + x, toByteOffset: 4 * k, as: Float.self) }
            guard let group else { return writeOut(from) { x, k in add(x, k, y, 0) } one: { x, k in one(x * y, k) } }
            for g in 0..<width / group {
                let (scale, offset) = scales[g]
                unpack(from, g * group, group) { x, z, k in add(Sixteen(x), k, scale * y, offset * y); add(Sixteen(z), k + 16, scale * y, offset * y) } one: { x, k in one((x * scale + offset) * y, k) }
            }
        }
    }

    /// Hands out the numbers of a row that is written out, 16 at a time, and what is left one by one.
    @inline(__always) private func writeOut(_ from: RawSpan, _ body: (Sixteen, Int) -> Void, one: (Float, Int) -> Void) {
        var n = 0
        while n + 16 <= width {
            if type == .float { body(Sixteen(from, at: n), n) } else {
                let x = from.load(fromByteOffset: 2 * n, as: SIMD8<UInt16>.self), y = from.load(fromByteOffset: 2 * n + 16, as: SIMD8<UInt16>.self)
                body(type == .half ? Sixteen(vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(x))), vcvt_high_f32_f16(vreinterpretq_f16_u16(x)), vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(y))), vcvt_high_f32_f16(vreinterpretq_f16_u16(y)))
                    : Sixteen(vreinterpretq_f32_u32(left(vmovl_u16(vget_low_u16(x)), 16)), vreinterpretq_f32_u32(left(vmovl_high_u16(x), 16)), vreinterpretq_f32_u32(left(vmovl_u16(vget_low_u16(y)), 16)), vreinterpretq_f32_u32(left(vmovl_high_u16(y), 16))), n)
            }
            n += 16
        }
        while n < width { one(type.number(from, n), n); n += 1 }
    }
    /// Hands out the whole numbers of a group, 32 at a time, and what is left one by one.
    @inline(__always) private func unpack(_ from: RawSpan, _ first: Int, _ count: Int, _ body: (SIMD16<UInt8>, SIMD16<UInt8>, Int) -> Void, one: (Float, Int) -> Void) {
        @inline(__always) func down(_ x: SIMD16<UInt8>, _ n: Int8) -> SIMD16<UInt8> { vshlq_u8(x, vdupq_n_s8(-n)) }
        let end = first &+ count, whole = first &+ count & ~31
        var n = first
        switch bits {
        case 4:
            while n < whole {
                let x = from.load(fromByteOffset: n &>> 1, as: SIMD16<UInt8>.self), even = vandq_u8(x, vdupq_n_u8(15)), odd = down(x, 4)
                body(vzip1q_u8(even, odd), vzip2q_u8(even, odd), n)
                n &+= 32
            }
        case 8: while n < whole { let x = from.load(fromByteOffset: n, as: SIMD32<UInt8>.self); body(x.lowHalf, x.highHalf, n); n &+= 32 }
        default:
            while n < whole {
                let x = vcombine_u8(from.load(fromByteOffset: n &>> 2, as: SIMD8<UInt8>.self), vdup_n_u8(0)), three = vdupq_n_u8(3)
                let ab = vreinterpretq_u16_u8(vzip1q_u8(vandq_u8(x, three), vandq_u8(down(x, 2), three))), cd = vreinterpretq_u16_u8(vzip1q_u8(vandq_u8(down(x, 4), three), down(x, 6)))
                body(vreinterpretq_u8_u16(vzip1q_u16(ab, cd)), vreinterpretq_u8_u16(vzip2q_u16(ab, cd)), n)
                n &+= 32
            }
        }
        while n < end { one(Float((from.load(fromByteOffset: n * bits / 32 * 4, as: UInt32.self) >> UInt32(n * bits % 32)) & (1 << UInt32(bits) - 1)), n); n += 1 }
    }
}
extension Scalar {
    /// A number of this type in memory.
    @inline(__always) fileprivate func number(_ from: RawSpan, _ n: Int) -> Float {
        switch self {
        case .float: from.load(fromByteOffset: 4 * n, as: Float.self)
        case .half: Float(Float16(bitPattern: from.load(fromByteOffset: 2 * n, as: UInt16.self)))
        default: Float(bitPattern: UInt32(from.load(fromByteOffset: 2 * n, as: UInt16.self)) << 16)
        }
    }
}
/// 16 numbers in as many registers as it takes. They are fetched and stored together, so that only one look is needed whether they are there.
private struct Sixteen {
    let a: SIMD4<Float>, b: SIMD4<Float>, c: SIMD4<Float>, d: SIMD4<Float>
    @inline(__always) static var zero: Sixteen { let z = vdupq_n_f32(0); return Sixteen(z, z, z, z) }
    @inline(__always) init(_ a: SIMD4<Float>, _ b: SIMD4<Float>, _ c: SIMD4<Float>, _ d: SIMD4<Float>) { self.a = a; self.b = b; self.c = c; self.d = d }
    @inline(__always) init(_ from: RawSpan, at k: Int) {
        let x = from.load(fromByteOffset: 4 * k, as: SIMD16<Float>.self), low = x.lowHalf, high = x.highHalf
        self.init(low.lowHalf, low.highHalf, high.lowHalf, high.highHalf)
    }
    @inline(__always) init(_ x: SIMD16<UInt8>) {
        let low = vmovl_u8(vget_low_u8(x)), high = vmovl_high_u8(x)
        self.init(vcvtq_f32_u32(vmovl_u16(vget_low_u16(low))), vcvtq_f32_u32(vmovl_high_u16(low)), vcvtq_f32_u32(vmovl_u16(vget_low_u16(high))), vcvtq_f32_u32(vmovl_high_u16(high)))
    }
    @inline(__always) func store(to out: inout MutableRawSpan, at k: Int) {
        out.storeBytes(of: SIMD16(lowHalf: SIMD8(lowHalf: a, highHalf: b), highHalf: SIMD8(lowHalf: c, highHalf: d)), toByteOffset: 4 * k, as: SIMD16<Float>.self)
    }
    @inline(__always) func map(_ f: (SIMD4<Float>) -> SIMD4<Float>) -> Sixteen { Sixteen(f(a), f(b), f(c), f(d)) }
    @inline(__always) func adding(_ x: Sixteen, _ y: Sixteen) -> Sixteen { Sixteen(vfmaq_f32(a, x.a, y.a), vfmaq_f32(b, x.b, y.b), vfmaq_f32(c, x.c, y.c), vfmaq_f32(d, x.d, y.d)) }
    @inline(__always) func adding(_ x: Sixteen) -> Sixteen { Sixteen(a + x.a, b + x.b, c + x.c, d + x.d) }
    @inline(__always) func isSame(as x: Sixteen) -> Bool { vminvq_u32(vandq_u32(vandq_u32(vceqq_f32(a, x.a), vceqq_f32(b, x.b)), vandq_u32(vceqq_f32(c, x.c), vceqq_f32(d, x.d)))) != 0 }
    /// Numbers of 8 bits times those whose bits these are.
    @inline(__always) func adding(_ x: SIMD16<UInt8>, _ y: SIMD16<UInt16>) -> Sixteen {
        let p = vreinterpretq_f16_u16(y.lowHalf), q = vreinterpretq_f16_u16(y.highHalf)
        #if os(macOS) || targetEnvironment(simulator)
        let low = vcvtq_f16_u16(vmovl_u8(vget_low_u8(x))), high = vcvtq_f16_u16(vmovl_high_u8(x))
        return Sixteen(vfmlalq_low_f16(a, low, p), vfmlalq_high_f16(b, low, p), vfmlalq_low_f16(c, high, q), vfmlalq_high_f16(d, high, q))
        #else
        // For devices other than a Mac the compiler counts on a processor that may not have that instruction.
        return adding(Sixteen(x), Sixteen(vcvt_f32_f16(vget_low_f16(p)), vcvt_high_f32_f16(p), vcvt_f32_f16(vget_low_f16(q)), vcvt_high_f32_f16(q)))
        #endif
    }
    @inline(__always) var sum: Float { vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d))) }
}
