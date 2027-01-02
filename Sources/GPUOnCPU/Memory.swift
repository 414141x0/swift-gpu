// GPUOnCPU/Memory.swift
// What 32 threads read and write at once. Most of the time they look at places that follow each other, and that is as quick as a copy.

import _Builtin_intrinsics.arm.neon
import ShaderIR
import Sync

extension Lanes {
    /// Each pair of two and two: what comes from these is in the lower half, and what comes from the others in the upper one.
    @inline(__always) func pairs(_ b: Lanes, _ f: (Quad, Quad) -> Quad) -> Lanes { [f(self[0], self[1]), f(self[2], self[3]), f(self[4], self[5]), f(self[6], self[7]), f(b[0], b[1]), f(b[2], b[3]), f(b[4], b[5]), f(b[6], b[7])] }

    /// What becomes of numbers in fewer bits.
    func cut(to k: Scalar) -> Lanes {
        switch k {
        case .uint8: map { vandq_u32($0, vdupq_n_u32(0xFF)) }
        case .uint16: map { vandq_u32($0, vdupq_n_u32(0xFFFF)) }
        case .int8: map { extended($0, 24) }
        case .int16: map { extended($0, 16) }
        case .half: map { bits(vcvt_f32_f16(vcvt_f16_f32(fractions($0)))) }
        case .bfloat: closed(as: .bfloat).map { left($0, 16) }
        default: self
        }
    }
    /// The bits that were in memory, as what is kept in a register.
    func opened(from k: Scalar) -> Lanes {
        switch k {
        case .bool: map { vtstq_u32($0, vdupq_n_u32(0xFF)) }
        case .int8: map { extended($0, 24) }
        case .int16: map { extended($0, 16) }
        case .half: map { bits(vcvt_f32_f16(vreinterpret_f16_u16(vmovn_u32($0)))) }
        case .bfloat: map { left($0, 16) }
        default: self
        }
    }
    /// And back: only the lowest bits are of any use.
    func closed(as k: Scalar) -> Lanes {
        switch k {
        case .bool: map { vandq_u32($0, vdupq_n_u32(1)) }
        case .int8, .uint8: map { vandq_u32($0, vdupq_n_u32(0xFF)) }
        case .int16, .uint16: map { vandq_u32($0, vdupq_n_u32(0xFFFF)) }
        case .half: map { vmovl_u16(vreinterpret_u16_f16(vcvt_f16_f32(fractions($0)))) }
        // To the nearest, and to the even one if both are as near. What isn't a number stays so.
        case .bfloat: map { x in
            let up = vaddq_u32(vaddq_u32(x, vdupq_n_u32(0x7FFF)), vandq_u32(right(x, 16), vdupq_n_u32(1)))
            return right(vbslq_u32(vceqq_f32(fractions(x), fractions(x)), up, vorrq_u32(x, vdupq_n_u32(0x40_0000))), 16)
        }
        default: self
        }
    }
}

/// Rows of four numbers as columns, and back.
@inline(__always) func turned(_ a: Quad, _ b: Quad, _ c: Quad, _ d: Quad) -> (Quad, Quad, Quad, Quad) {
    let (e, f, g, h) = (vtrn1q_u32(a, b), vtrn2q_u32(a, b), vtrn1q_u32(c, d), vtrn2q_u32(c, d))
    @inline(__always) func low(_ x: Quad, _ y: Quad) -> Quad { vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(x), vreinterpretq_u64_u32(y))) }
    @inline(__always) func high(_ x: Quad, _ y: Quad) -> Quad { vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(x), vreinterpretq_u64_u32(y))) }
    return (low(e, g), low(f, h), high(e, g), high(f, h))
}

/// Where each of 32 threads looks.
private protocol Places: ~Copyable, ~Escapable {
    func load<T: ConvertibleFromBytes>(_ lane: Int, _ none: T) -> T
    func store<T: ConvertibleToBytes & BitwiseCopyable>(_ lane: Int, _ x: T, _ more: Int)
}
/// In the same piece of memory.
private struct Near: Places, ~Escapable {
    let view: SharedBytes, index: Lanes, stride: Int, offset: Int, each: Int
    @_lifetime(copy view) @inline(__always) init(_ view: SharedBytes, _ s: Step, _ r: Span<Lanes>) { self.view = view; index = s.a < 0 ? .none : r[Int(s.a)]; stride = Int(s.y); offset = Int(s.z); each = Int(s.w) }
    @inline(__always) func at(_ lane: Int) -> Int { Int(index[lane >> 2][lane & 3]) &* stride &+ offset &+ lane &* each }
    @inline(__always) func load<T: ConvertibleFromBytes>(_ lane: Int, _ none: T) -> T { view.load(at: at(lane), else: none) }
    @inline(__always) func store<T: ConvertibleToBytes & BitwiseCopyable>(_ lane: Int, _ x: T, _ more: Int) { view.store(x, at: at(lane) &+ more) }
}
/// Each with a pointer of its own.
private struct Far: Places, ~Escapable {
    let memory: SharedMemory, pointers: WideLanes, index: Lanes, stride: Int, offset: Int
    @_lifetime(immortal) @inline(__always) init(_ memory: SharedMemory, _ s: Step, _ r: Span<Lanes>) { self.memory = memory; pointers = r.wide(Int(s.b)); index = s.a < 0 ? .none : r[Int(s.a)]; stride = Int(s.y); offset = Int(s.z) }
    @inline(__always) func at(_ lane: Int) -> UInt64 { pointers[lane] &+ UInt64(bitPattern: Int64(Int(index[lane >> 2][lane & 3]) &* stride &+ offset)) }
    @inline(__always) func load<T: ConvertibleFromBytes>(_ lane: Int, _ none: T) -> T { memory[at(lane)].load(else: none) }
    @inline(__always) func store<T: ConvertibleToBytes & BitwiseCopyable>(_ lane: Int, _ x: T, _ more: Int) { memory[at(lane) &+ UInt64(more)].store(x) }
}

extension Tape {

    // MARK: Reading

    @inline(never) func load(_ s: Step, _ r: inout MutableSpan<Lanes>, _ pointer: UInt64, _ memory: borrowing SharedMemory) {
        if s.x < 0 { return loadAnywhere(s, &r, pointer, memory) }
        let view = memory[pointer], size = s.k.byteCount
        if s.w == 0 {
            if s.a < 0 { return loadSame(s, &r, view, Int(s.z)) }
            let i = r[Int(s.a)], first = i[0][0], second = i[0][1]
            let place = Int(first) &* Int(s.y) &+ Int(s.z)
            if s.n == 1, size == 4 || size == 2, second != first, Int(second &- first) &* Int(s.y) == size, i.rises(by: second &- first) {
                if size == 4 { if view.contains(128, at: place) { r[Int(s.d)] = view.load(at: place, else: .none); return } } else if view.contains(64, at: place) {
                    let x = view.load(at: place, else: InlineArray<4, SIMD8<UInt16>>(repeating: .zero))
                    let w: Lanes = [vmovl_u16(vget_low_u16(x[0])), vmovl_high_u16(x[0]), vmovl_u16(vget_low_u16(x[1])), vmovl_high_u16(x[1]), vmovl_u16(vget_low_u16(x[2])), vmovl_high_u16(x[2]), vmovl_u16(vget_low_u16(x[3])), vmovl_high_u16(x[3])]
                    r[Int(s.d)] = w.opened(from: s.k)
                    return
                }
            } else if second == first, i.rises(by: 0) { return loadSame(s, &r, view, place) }
        }
        loadAnywhere(s, &r, pointer, memory)
    }
    /// All threads read the same.
    @inline(never) private func loadSame(_ s: Step, _ r: inout MutableSpan<Lanes>, _ view: SharedBytes, _ place: Int) {
        let d = Int(s.d)
        for k in 0..<Int(s.n) {
            switch s.k.byteCount {
            case 1: r[d + k] = Lanes(all: UInt32(view.load(at: place &+ k, as: UInt8.self))).opened(from: s.k)
            case 2: r[d + k] = Lanes(all: UInt32(view.load(at: place &+ 2 &* k, as: UInt16.self))).opened(from: s.k)
            case 4: r[d + k] = Lanes(all: view.load(at: place &+ 4 &* k))
            default: let x = view.load(at: place &+ 8 &* k, as: UInt64.self), y = Lanes(repeating: vreinterpretq_u32_u64(vdupq_n_u64(x))); r[d + 2 * k] = y; r[d + 2 * k + 1] = y
            }
        }
    }
    @inline(never) private func loadAnywhere(_ s: Step, _ r: inout MutableSpan<Lanes>, _ pointer: UInt64, _ memory: borrowing SharedMemory) {
        if s.b < 0 { loadEach(s, &r, Near(memory[pointer], s, r.span)) } else { loadEach(s, &r, Far(copy memory, s, r.span)) }
    }
    @inline(__always) private func loadEach(_ s: Step, _ r: inout MutableSpan<Lanes>, _ from: borrowing some Places & ~Copyable & ~Escapable) {
        let d = Int(s.d)
        @inline(__always) func get<T: ConvertibleFromBytes>(_ lane: Int, _ none: T) -> T { from.load(lane, none) }
        switch (s.k.byteCount, s.n) {
        case (1, 1): r[d] = Lanes { q in let l = 4 * q; return SIMD4(UInt32(get(l, 0 as UInt8)), UInt32(get(l + 1, 0 as UInt8)), UInt32(get(l + 2, 0 as UInt8)), UInt32(get(l + 3, 0 as UInt8))) }.opened(from: s.k)
        case (2, 1): r[d] = Lanes { q in let l = 4 * q; return SIMD4(UInt32(get(l, 0 as UInt16)), UInt32(get(l + 1, 0 as UInt16)), UInt32(get(l + 2, 0 as UInt16)), UInt32(get(l + 3, 0 as UInt16))) }.opened(from: s.k)
        case (4, 1): r[d] = Lanes { q in let l = 4 * q; return SIMD4(get(l, 0), get(l + 1, 0), get(l + 2, 0), get(l + 3, 0)) }
        case (8, 1): r.put(WideLanes { get($0, 0) }, at: d)
        case (8, 2): for k in 0..<2 { r.put(WideLanes { get($0, SIMD2<UInt64>.zero)[k] }, at: d + 2 * k) }
        case (8, 3): for k in 0..<3 { r.put(WideLanes { l in get(l, InlineArray<3, UInt64>(repeating: 0))[k] }, at: d + 2 * k) }
        case (8, _): for k in 0..<4 { r.put(WideLanes { get($0, SIMD4<UInt64>.zero)[k] }, at: d + 2 * k) }
        default:
            // Four threads at a time get a vector each, which is then turned into a register for each number.
            var out: InlineArray<4, Lanes> = [.none, .none, .none, .none]
            for q in 0..<8 {
                let l = 4 * q, v: (Quad, Quad, Quad, Quad)
                if s.n == 2 {
                    switch s.k.byteCount {
                    case 1: v = (small(get(l, SIMD2<UInt8>.zero)), small(get(l + 1, SIMD2<UInt8>.zero)), small(get(l + 2, SIMD2<UInt8>.zero)), small(get(l + 3, SIMD2<UInt8>.zero)))
                    case 2: v = (small(get(l, SIMD2<UInt16>.zero)), small(get(l + 1, SIMD2<UInt16>.zero)), small(get(l + 2, SIMD2<UInt16>.zero)), small(get(l + 3, SIMD2<UInt16>.zero)))
                    default: v = (small(get(l, SIMD2<UInt32>.zero)), small(get(l + 1, SIMD2<UInt32>.zero)), small(get(l + 2, SIMD2<UInt32>.zero)), small(get(l + 3, SIMD2<UInt32>.zero)))
                    }
                } else {
                    switch s.k.byteCount {
                    case 1: v = (small(get(l, SIMD4<UInt8>.zero)), small(get(l + 1, SIMD4<UInt8>.zero)), small(get(l + 2, SIMD4<UInt8>.zero)), small(get(l + 3, SIMD4<UInt8>.zero)))
                    case 2: v = (vmovl_u16(get(l, .zero)), vmovl_u16(get(l + 1, .zero)), vmovl_u16(get(l + 2, .zero)), vmovl_u16(get(l + 3, .zero)))
                    default: v = (get(l, .zero), get(l + 1, .zero), get(l + 2, .zero), get(l + 3, .zero))
                    }
                }
                let t = turned(v.0, v.1, v.2, v.3)
                out[0][q] = t.0; out[1][q] = t.1; out[2][q] = t.2; out[3][q] = t.3
            }
            for k in 0..<Int(s.n) { r[d + k] = out[k].opened(from: s.k) }
        }
    }
    @inline(__always) private func small<T: FixedWidthInteger & SIMDScalar>(_ x: SIMD2<T>) -> Quad { SIMD4(UInt32(truncatingIfNeeded: x.x), UInt32(truncatingIfNeeded: x.y), 0, 0) }
    @inline(__always) private func small(_ x: SIMD4<UInt8>) -> Quad { SIMD4(UInt32(x.x), UInt32(x.y), UInt32(x.z), UInt32(x.w)) }

    // MARK: Writing

    @inline(never) func store(_ s: Step, _ r: Span<Lanes>, _ pointer: UInt64, _ mask: UInt32, _ memory: borrowing SharedMemory) {
        if s.n == 1, s.k.byteCount == 4, mask == .max, s.x >= 0, s.w == 0, s.a >= 0 {
            let i = r[Int(s.a)]
            if Int(i[0][1] &- i[0][0]) &* Int(s.y) == 4, i.rises(by: i[0][1] &- i[0][0]), memory[pointer].store(r[Int(s.c)], at: Int(i[0][0]) &* Int(s.y) &+ Int(s.z)) { return }
        }
        if s.n == 1, s.k.byteCount == 2, mask == .max, s.x >= 0, s.w == 0, s.a >= 0 {
            let i = r[Int(s.a)]
            if Int(i[0][1] &- i[0][0]) &* Int(s.y) == 2, i.rises(by: i[0][1] &- i[0][0]) {
                let a = r[Int(s.c)].closed(as: s.k)
                @inline(__always) func both(_ q: Int) -> SIMD8<UInt16> { vuzp1q_u16(vreinterpretq_u16_u32(a[q]), vreinterpretq_u16_u32(a[q + 1])) }
                if memory[pointer].store([both(0), both(2), both(4), both(6)] as InlineArray<4, SIMD8<UInt16>>, at: Int(i[0][0]) &* Int(s.y) &+ Int(s.z)) { return }
            }
        }
        storeAnywhere(s, r, pointer, mask, memory)
    }
    @inline(never) private func storeAnywhere(_ s: Step, _ r: Span<Lanes>, _ pointer: UInt64, _ mask: UInt32, _ memory: borrowing SharedMemory) {
        if s.b < 0 { storeEach(s, r, Near(memory[pointer], s, r), mask) } else { storeEach(s, r, Far(copy memory, s, r), mask) }
    }
    @inline(__always) private func storeEach(_ s: Step, _ r: Span<Lanes>, _ to: borrowing some Places & ~Copyable & ~Escapable, _ mask: UInt32) {
        @inline(__always) func put<T: ConvertibleToBytes & BitwiseCopyable>(_ lane: Int, _ x: T, _ more: Int = 0) { if mask &>> UInt32(lane) & 1 != 0 { to.store(lane, x, more) } }
        let size = s.k.byteCount, n = Int(s.n), from: InlineArray<4, Int32> = [s.c, s.e, s.f, s.g]
        if size == 8 {
            for k in 0..<n { let x = r.wide(Int(from[k])); for l in 0..<32 { put(l, x[l], 8 * k) } }
            return
        }
        let a = r[Int(s.c)].closed(as: s.k)
        if n == 1 {
            switch size {
            case 1: for l in 0..<32 { put(l, UInt8(truncatingIfNeeded: a[lane: l])) }
            case 2:
                for l in 0..<32 { put(l, UInt16(truncatingIfNeeded: a[lane: l])) }
            default: for l in 0..<32 { put(l, a[lane: l]) }
            }
            return
        }
        let b = r[Int(s.e)].closed(as: s.k), c = n > 2 ? r[Int(s.f)].closed(as: s.k) : .none, d = n > 3 ? r[Int(s.g)].closed(as: s.k) : .none
        for q in 0..<8 {
            let t = turned(a[q], b[q], c[q], d[q])
            @inline(__always) func putRow(_ lane: Int, _ v: Quad) {
                switch (size, n) {
                case (4, 4): put(lane, v, 0)
                case (4, _): put(lane, vget_low_u32(v), 0); if n == 3 { put(lane, v.z, 8) }
                case (2, 4): put(lane, vmovn_u32(v), 0)
                case (2, _): put(lane, SIMD2<UInt16>(UInt16(truncatingIfNeeded: v.x), UInt16(truncatingIfNeeded: v.y)), 0); if n == 3 { put(lane, UInt16(truncatingIfNeeded: v.z), 4) }
                case (_, 4): put(lane, SIMD4<UInt8>(truncatingIfNeeded: v), 0)
                default: put(lane, SIMD2<UInt8>(UInt8(truncatingIfNeeded: v.x), UInt8(truncatingIfNeeded: v.y)), 0); if n == 3 { put(lane, UInt8(truncatingIfNeeded: v.z), 2) }
                }
            }
            putRow(4 * q, t.0); putRow(4 * q + 1, t.1); putRow(4 * q + 2, t.2); putRow(4 * q + 3, t.3)
        }
    }

    /// The places themselves, as 64 bits.
    @inline(never) func place(_ s: Step, _ r: inout MutableSpan<Lanes>, _ pointer: UInt64) {
        r.put(addresses(s, r.span, pointer), at: Int(s.d))
    }
    @inline(__always) private func addresses(_ s: Step, _ r: Span<Lanes>, _ pointer: UInt64) -> WideLanes {
        let index = s.a < 0 ? Lanes.none : r[Int(s.a)], from = s.b < 0 ? WideLanes(repeating: pointer) : r.wide(Int(s.b))
        return WideLanes { l in from[l] &+ UInt64(bitPattern: Int64(Int(index[l >> 2][l & 3]) &* Int(s.y) &+ Int(s.z) &+ l &* Int(s.w))) }
    }

    // MARK: Together with others

    /// Changes numbers that other threads change as well, one thread after the other. `n` is an `AtomicKind`.
    @inline(never) func change(_ s: Step, _ r: inout MutableSpan<Lanes>, _ pointer: UInt64, _ mask: UInt32, _ memory: borrowing SharedMemory) {
        let places = addresses(s, r.span, pointer), kind = AtomicKind(rawValue: Int32(s.n)) ?? .load
        if s.k.byteCount == 8 {
            let x = s.c < 0 ? WideLanes(repeating: 0) : r.span.wide(Int(s.c)), expected = s.e < 0 ? x : r.span.wide(Int(s.e))
            var out = WideLanes(repeating: 0)
            for l in 0..<32 where mask &>> UInt32(l) & 1 != 0 { out[l] = one(kind, memory[places[l]], x[l], expected[l], isSigned: s.k.isSigned) }
            if s.d >= 0 { r.put(out, at: Int(s.d)) }
            return
        }
        let x = s.c < 0 ? Lanes.none : r[Int(s.c)], expected = s.e < 0 ? x : r[Int(s.e)], isFloat = s.k.isFloat
        var out = Lanes.none
        for l in 0..<32 where mask &>> UInt32(l) & 1 != 0 {
            let here = memory[places[l]]
            if isFloat, kind.rawValue > AtomicKind.compareExchange.rawValue {
                // No processor adds fractions in one go: it is tried until nobody came in between.
                let by = Float(bitPattern: x[lane: l])
                var old = here.load(as: UInt32.self)
                while true {
                    let now = Float(bitPattern: old), new = switch kind { case .add: now + by; case .subtract: now - by; case .min: Float.minimum(now, by); default: Float.maximum(now, by) }
                    guard let (isDone, found) = here.compareExchange(expected: old, desired: new.bitPattern, weak: true, ordering: .relaxed), !isDone else { break }
                    old = found
                }
                out[lane: l] = old
            } else { out[lane: l] = one(kind, here, x[lane: l], expected[lane: l], isSigned: s.k.isSigned) }
        }
        if s.d >= 0 { r[Int(s.d)] = out }
    }
    @inline(__always) private func one<T: AtomicStorage & FixedWidthInteger & ConvertibleFromBytes>(_ kind: AtomicKind, _ here: SharedBytes, _ x: T, _ expected: T, isSigned: Bool) -> T {
        let what: AtomicOperation
        switch kind {
        case .load: return here.update(.or, 0, ordering: .relaxed) ?? 0
        case .compareExchange: return here.compareExchange(expected: expected, desired: x, ordering: .relaxed)?.original ?? 0
        case .store, .exchange: what = .exchange
        case .add: what = .add
        case .subtract: what = .subtract
        case .and: what = .and
        case .or: what = .or
        case .xor: what = .xor
        case .min: what = isSigned ? .signedMin : .unsignedMin
        case .max: what = isSigned ? .signedMax : .unsignedMax
        }
        return here.update(what, x, ordering: .relaxed) ?? 0
    }
}

extension Span<Lanes> {
    /// The 64 bits of each lane, from two registers.
    @inline(__always) func wide(_ n: Int) -> WideLanes {
        let a = self[n], b = self[n + 1]
        return WideLanes { l in
            let q = l < 16 ? a[l >> 1] : b[(l - 16) >> 1], v = vreinterpretq_u64_u32(q)
            return v[l & 1]
        }
    }
}
extension MutableSpan<Lanes> {
    @_lifetime(self: copy self) @inline(__always) mutating func put(_ x: WideLanes, at n: Int) {
        self[n] = Lanes { q in vreinterpretq_u32_u64(SIMD2(x[2 * q], x[2 * q + 1])) }
        self[n + 1] = Lanes { q in vreinterpretq_u32_u64(SIMD2(x[16 + 2 * q], x[17 + 2 * q])) }
    }
}
