// GPUOnCPU/Lanes.swift
// 32 threads in step: what each of them has in one register, and what the processor does with it four at a time.

import _Builtin_intrinsics.arm.neon

/// What four threads have, as bits.
typealias Quad = SIMD4<UInt32>
typealias Fractions = SIMD4<Float>
/// What all 32 have: a whole number, a fraction, or all bits for what is so. Numbers in fewer bits are kept as if they had 32, and `half` and `bfloat` as `float`.
typealias Lanes = InlineArray<8, Quad>
/// The same of numbers with 64 bits, which take two registers.
typealias WideLanes = InlineArray<32, UInt64>

@inline(__always) func fractions(_ x: Quad) -> Fractions { vreinterpretq_f32_u32(x) }
@inline(__always) func bits(_ x: Fractions) -> Quad { vreinterpretq_u32_f32(x) }
@inline(__always) func signed(_ x: Quad) -> SIMD4<Int32> { vreinterpretq_s32_u32(x) }
@inline(__always) func bits(_ x: SIMD4<Int32>) -> Quad { vreinterpretq_u32_s32(x) }

/// So many bits down or up.
@inline(__always) func right(_ x: Quad, _ n: Int32) -> Quad { vshlq_u32(x, vdupq_n_s32(-n)) }
@inline(__always) func left(_ x: Quad, _ n: Int32) -> Quad { vshlq_u32(x, vdupq_n_s32(n)) }
/// Down with the sign, after so many bits up.
@inline(__always) func extended(_ x: Quad, _ n: Int32) -> Quad { bits(vshlq_s32(vshlq_s32(signed(x), vdupq_n_s32(n)), vdupq_n_s32(-n))) }

extension Lanes {
    @inline(__always) init(all x: UInt32) { self = Lanes(repeating: vdupq_n_u32(x)) }
    @inline(__always) static var none: Lanes { Lanes(all: 0) }
    /// So much in the first lane, and `step` more in each one after it.
    @inline(__always) init(from first: UInt32, step: UInt32 = 1) {
        let a = vmlaq_n_u32(vdupq_n_u32(first), Quad(0, 1, 2, 3), step), four = vdupq_n_u32(step &* 4)
        let b = vaddq_u32(a, four), c = vaddq_u32(b, four), d = vaddq_u32(c, four), e = vaddq_u32(d, four), f = vaddq_u32(e, four), g = vaddq_u32(f, four)
        self = [a, b, c, d, e, f, g, vaddq_u32(g, four)]
    }
    /// All bits where a bit of `mask` is set.
    @inline(__always) init(mask: UInt32) {
        let m = vdupq_n_u32(mask)
        @inline(__always) func part(_ q: UInt32) -> Quad { vtstq_u32(m, Quad(1, 2, 4, 8) &<< vdupq_n_u32(q &* 4)) }
        self = [part(0), part(1), part(2), part(3), part(4), part(5), part(6), part(7)]
    }
    /// A bit for each lane that has all bits.
    @inline(__always) var mask: UInt32 {
        @inline(__always) func part(_ q: Int) -> Quad { vandq_u32(self[q], Quad(1, 2, 4, 8) &<< vdupq_n_u32(UInt32(q) &* 4)) }
        return vaddvq_u32(vorrq_u32(vorrq_u32(vorrq_u32(part(0), part(1)), vorrq_u32(part(2), part(3))), vorrq_u32(vorrq_u32(part(4), part(5)), vorrq_u32(part(6), part(7)))))
    }
    @inline(__always) func map(_ f: (Quad) -> Quad) -> Lanes { [f(self[0]), f(self[1]), f(self[2]), f(self[3]), f(self[4]), f(self[5]), f(self[6]), f(self[7])] }
    @inline(__always) func with(_ b: Lanes, _ f: (Quad, Quad) -> Quad) -> Lanes {
        [f(self[0], b[0]), f(self[1], b[1]), f(self[2], b[2]), f(self[3], b[3]), f(self[4], b[4]), f(self[5], b[5]), f(self[6], b[6]), f(self[7], b[7])]
    }
    @inline(__always) func with(_ b: Lanes, _ c: Lanes, _ f: (Quad, Quad, Quad) -> Quad) -> Lanes {
        [f(self[0], b[0], c[0]), f(self[1], b[1], c[1]), f(self[2], b[2], c[2]), f(self[3], b[3], c[3]), f(self[4], b[4], c[4]), f(self[5], b[5], c[5]), f(self[6], b[6], c[6]), f(self[7], b[7], c[7])]
    }
    /// These where a bit of `mask` is set, and the `others` elsewhere.
    @inline(__always) func or(_ others: Lanes, mask: UInt32) -> Lanes { mask == .max ? self : with(others, Lanes(mask: mask)) { vbslq_u32($2, $0, $1) } }
    /// One lane. Slower than all of them at once.
    @inline(__always) subscript(lane i: Int) -> UInt32 {
        get { self[i >> 2][i & 3] }
        set { self[i >> 2][i & 3] = newValue }
    }
    /// Whether each lane is `step` more than the one before it.
    @inline(__always) func rises(by step: UInt32) -> Bool {
        if self[0][1] &- self[0][0] != step { return false }
        let w = Lanes(from: self[0][0], step: step)
        let a = vandq_u32(vandq_u32(vceqq_u32(self[0], w[0]), vceqq_u32(self[1], w[1])), vandq_u32(vceqq_u32(self[2], w[2]), vceqq_u32(self[3], w[3])))
        let b = vandq_u32(vandq_u32(vceqq_u32(self[4], w[4]), vceqq_u32(self[5], w[5])), vandq_u32(vceqq_u32(self[6], w[6]), vceqq_u32(self[7], w[7])))
        return vminvq_u32(vandq_u32(a, b)) != 0
    }
    /// Done with each lane by itself, for what the processor has no instruction for.
    @inline(__always) func each(_ f: (UInt32) -> UInt32) -> Lanes { map { q in SIMD4(f(q[0]), f(q[1]), f(q[2]), f(q[3])) } }
    @inline(__always) func each(_ b: Lanes, _ f: (UInt32, UInt32) -> UInt32) -> Lanes { with(b) { p, q in SIMD4(f(p[0], q[0]), f(p[1], q[1]), f(p[2], q[2]), f(p[3], q[3])) } }
    @inline(__always) func each(_ b: Lanes, _ c: Lanes, _ f: (UInt32, UInt32, UInt32) -> UInt32) -> Lanes {
        with(b, c) { p, q, r in SIMD4(f(p[0], q[0], r[0]), f(p[1], q[1], r[1]), f(p[2], q[2], r[2]), f(p[3], q[3], r[3])) }
    }
}
