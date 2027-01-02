// GPUOnCPU/Runner.swift
// Does the steps of a tape, with 32 threads at a time.

import _Builtin_intrinsics.arm.neon
import ShaderIR
import Sync

/// What one job is, for everybody who works at it.
struct Job: Sendable {
    /// How many threads there are, how many of them are in a group, and how many groups.
    var size: SIMD3<UInt32>, group: UInt32, groups: SIMD3<UInt32>
    /// Where the arguments and the numbers of the program are, and where to tell of mistakes.
    var arguments: UInt64 = 0, tables: UInt64 = 0, report: UInt64 = 0
}

/// 32 threads that are in step: which of them, and how far they have come.
struct Crowd {
    /// What they have, and who waits for the others at the beginning of which block.
    var registers: [Lanes] = [], waiting: [UInt32] = []
    var about = About()
    /// The next step, and who does it.
    var step = 0, mask: UInt32 = 0, block = 0
    /// Who begins when these are done, without groups.
    var others = 0..<0
    mutating func begin(_ mask: UInt32) { step = 0; block = 0; self.mask = mask }
}

/// What threads can be told about themselves.
struct About {
    /// The place of the first one in the group, the group, and how many times 32 threads are in it.
    var first: UInt32 = 0, group = SIMD3<UInt32>.zero, simdCount: UInt32 = 1
    /// Where the first one is among all, if groups don't matter.
    var place = SIMD3<UInt32>.zero
}

/// What one core has for itself while it works.
struct Desk: ~Copyable {
    var pointers: [UInt64] = [], crowds: [Crowd] = []
    /// Memory of the threads and of the group, and how much.
    var room: UInt64 = 0, byteCount = 0
    /// Weights written out, and what they make of something. Only products need them.
    var numbers: [Float] = [], sums: [Float] = []
}

/// A desk for each core.
final class Crew: Sendable { let desks = PerCore<Desk> { Desk() } }

extension Desk {
    /// Puts everything that a tape needs where it is found.
    mutating func prepare(for tape: Tape, _ job: Job, _ memory: borrowing SharedMemory) {
        let count = (Int(job.group) + 31) / 32, ofThreads = (tape.threadBytes * 32 * count + 127) & ~127, needed = ofThreads + tape.groupBytes
        if byteCount < needed {
            if room != 0 { memory.free(room) }
            room = memory.allocate(byteCount: needed) ?? 0; byteCount = needed
        }
        if pointers.count < tape.pointers { pointers = [UInt64](repeating: 0, count: tape.pointers) }
        let all = [job.arguments, room, room + UInt64(ofThreads), job.tables, job.report]
        for k in all.indices { pointers[k] = all[k] }
        while crowds.count < count { crowds.append(Crowd()) }
        for c in 0..<count { crowds[c].prepare(for: tape, c, of: count) }
    }
}
extension Crowd {
    fileprivate mutating func prepare(for tape: Tape, _ c: Int, of count: Int) {
        if registers.count < tape.registers { registers = [Lanes](repeating: .none, count: tape.registers) }
        if waiting.count < tape.blocks.count { waiting = [UInt32](repeating: 0, count: tape.blocks.count) }
        about.first = UInt32(32 * c); about.simdCount = UInt32(count)
        begin(.max)
    }
    /// - Parameter g: The number of the group, if it is one of several, else which 32 threads these are.
    fileprivate mutating func enter(_ g: Int, of job: Job, hasGroups: Bool) {
        let x = Int(hasGroups ? job.groups.x : job.size.x), y = Int(hasGroups ? job.groups.y : job.size.y), n = hasGroups ? g : 32 * g
        let place = SIMD3(UInt32(n % x), UInt32(n / x % y), UInt32(n / (x * y)))
        about.group = hasGroups ? place : SIMD3(UInt32(g), 0, 0); about.place = place
        let here = hasGroups ? Int(job.group) - Int(about.first) : x * y * Int(job.size.z) - n
        begin(here >= 32 ? .max : 1 << UInt32(here) - 1)
    }
}

extension Tape {
    /// Does a few of the groups of a job, which are counted row by row. Without groups, every 32 threads are one.
    func run(_ groups: Range<Int>, of job: Job, at desk: inout Desk, in memory: borrowing SharedMemory) {
        let crowds = (Int(job.group) + 31) / 32, room = desk.room
        for c in 0..<crowds { go(before.span, job, &desk.crowds[c], &desk.pointers, memory) }
        if group == 0 {
            // Nobody waits for anybody, and who is done makes room for the next 32.
            if groups.isEmpty { return }
            desk.crowds[0].enter(groups.lowerBound, of: job, hasGroups: false)
            desk.crowds[0].others = groups.dropFirst()
            go(steps.span, job, &desk.crowds[0], &desk.pointers, memory)
            return
        }
        for g in groups {
            for c in 0..<crowds { desk.crowds[c].enter(g, of: job, hasGroups: true) }
            // Everybody goes on until they have to wait for the others of their group, or are done.
            var left = crowds
            while left > 0 {
                for c in 0..<crowds {
                    if desk.crowds[c].mask == 0 { continue }
                    desk.pointers[Int(Pointer.thread)] = room + UInt64(c * 32 * threadBytes)
                    go(steps.span, job, &desk.crowds[c], &desk.pointers, memory)
                    if desk.crowds[c].mask == 0 { left -= 1 }
                }
            }
        }
    }

    /// Goes on until threads have to wait for others, or all are done: then nobody is left in the mask.
    private func go(_ steps: Span<Step>, _ job: Job, _ crowd: inout Crowd, _ shared: inout [UInt64], _ memory: borrowing SharedMemory) {
        var n = crowd.step, mask = crowd.mask, block = crowd.block
        var about = crowd.about
        let blocks = blocks.span, choices = choices.span
        // Taken out of it for now, so that the rest of it can change as well.
        var mine: [Lanes] = [], who: [UInt32] = []
        swap(&mine, &crowd.registers); swap(&who, &crowd.waiting)
        defer { swap(&mine, &crowd.registers); swap(&who, &crowd.waiting) }
        var r = mine.mutableSpan, waiting = who.mutableSpan, pointers = shared.mutableSpan
        while n < steps.count {
            // Looked at where it is: a copy of the whole step would be as much work as the step.
            let at = n
            n += 1
            switch steps[at].what {
            case .jump, .branch, .choose, .leave:
                var next = blocks.count
                @inline(__always) func send(_ who: UInt32, to k: Int, _ waiting: inout MutableSpan<UInt32>) { if who != 0 { waiting[k] |= who; next = min(next, k) } }
                switch steps[at].what {
                case .jump: send(mask, to: Int(steps[at].x), &waiting)
                case .branch: let yes = r[Int(steps[at].a)].mask & mask; send(yes, to: Int(steps[at].x), &waiting); send(mask & ~yes, to: Int(steps[at].y), &waiting)
                case .choose:
                    let a = r[Int(steps[at].a)], start = Int(steps[at].x)
                    var others = mask
                    for k in stride(from: start + 1, to: start + Int(steps[at].y), by: 2) where others != 0 {
                        let it = vdupq_n_u32(UInt32(bitPattern: choices[k])), those = a.map { vceqq_u32($0, it) }.mask & others
                        send(those, to: Int(choices[k + 1]), &waiting)
                        others &= ~those
                    }
                    send(others, to: Int(choices[start]), &waiting)
                default: break
                }
                // Those who are the least far go on, so that the others catch up with them or wait for them. Nobody is further back than this.
                if next > block { var k = block + 1; while k < next { if waiting[k] != 0 { next = k }; k += 1 } }
                if next >= blocks.count {
                    guard let others = crowd.others.popFirst() else { crowd.mask = 0; return }
                    crowd.enter(others, of: job, hasGroups: false)
                    about = crowd.about; mask = crowd.mask; block = 0; n = 0
                    continue
                }
                mask = waiting[next]; waiting[next] = 0
                block = next; n = Int(blocks[next])
            case .barrier: crowd.step = n; crowd.mask = mask; crowd.block = block; return
            case .copy: r[Int(steps[at].d)] = r[Int(steps[at].a)]
            case .blend: r[Int(steps[at].d)] = r[Int(steps[at].a)].or(r[Int(steps[at].d)], mask: mask)
            case .fill: r[Int(steps[at].d)] = Lanes(all: UInt32(bitPattern: steps[at].x))
            case .fillWide: let x = Lanes(repeating: [UInt32(bitPattern: steps[at].x), UInt32(bitPattern: steps[at].y), UInt32(bitPattern: steps[at].x), UInt32(bitPattern: steps[at].y)]); r[Int(steps[at].d)] = x; r[Int(steps[at].d) + 1] = x
            case .told: r[Int(steps[at].d)] = told(Told(rawValue: steps[at].x) ?? .zero, job, about)

            case .add: two(steps[at], &r) { bits(vaddq_f32(fractions($0), fractions($1))) }
            case .subtract: two(steps[at], &r) { bits(vsubq_f32(fractions($0), fractions($1))) }
            case .multiply: two(steps[at], &r) { bits(vmulq_f32(fractions($0), fractions($1))) }
            case .divide: two(steps[at], &r) { bits(vdivq_f32(fractions($0), fractions($1))) }
            case .multiplyAdd: three(steps[at], &r) { bits(vfmaq_f32(fractions($2), fractions($0), fractions($1))) }
            case .subtractProduct: three(steps[at], &r) { bits(vfmsq_f32(fractions($2), fractions($0), fractions($1))) }
            case .multiplySubtract: three(steps[at], &r) { bits(vnegq_f32(vfmsq_f32(fractions($2), fractions($0), fractions($1)))) }
            case .least: two(steps[at], &r) { bits(vminnmq_f32(fractions($0), fractions($1))) }
            case .most: two(steps[at], &r) { bits(vmaxnmq_f32(fractions($0), fractions($1))) }
            case .magnitude: one(steps[at], &r) { bits(vabsq_f32(fractions($0))) }
            case .root: one(steps[at], &r) { bits(vsqrtq_f32(fractions($0))) }
            case .floor: one(steps[at], &r) { bits(vrndmq_f32(fractions($0))) }
            case .ceiling: one(steps[at], &r) { bits(vrndpq_f32(fractions($0))) }
            case .nearest: one(steps[at], &r) { bits(vrndnq_f32(fractions($0))) }
            case .whole: one(steps[at], &r) { bits(vrndq_f32(fractions($0))) }
            case .less: two(steps[at], &r) { vcltq_f32(fractions($0), fractions($1)) }
            case .lessEqual: two(steps[at], &r) { vcleq_f32(fractions($0), fractions($1)) }
            case .equal: two(steps[at], &r) { vceqq_f32(fractions($0), fractions($1)) }
            case .notEqual: two(steps[at], &r) { vmvnq_u32(vceqq_f32(fractions($0), fractions($1))) }

            case .plus: two(steps[at], &r) { vaddq_u32($0, $1) }
            case .minus: two(steps[at], &r) { vsubq_u32($0, $1) }
            case .times: two(steps[at], &r) { vmulq_u32($0, $1) }
            case .and: two(steps[at], &r) { vandq_u32($0, $1) }
            case .or: two(steps[at], &r) { vorrq_u32($0, $1) }
            case .xor: two(steps[at], &r) { veorq_u32($0, $1) }
            case .up: two(steps[at], &r) { vshlq_u32($0, signed(vandq_u32($1, vdupq_n_u32(31)))) }
            case .downUnsigned: two(steps[at], &r) { vshlq_u32($0, vnegq_s32(signed(vandq_u32($1, vdupq_n_u32(31))))) }
            case .downSigned: two(steps[at], &r) { bits(vshlq_s32(signed($0), vnegq_s32(signed(vandq_u32($1, vdupq_n_u32(31)))))) }
            case .lessUnsigned: two(steps[at], &r) { vcltq_u32($0, $1) }
            case .lessEqualUnsigned: two(steps[at], &r) { vcleq_u32($0, $1) }
            case .lessSigned: two(steps[at], &r) { vcltq_s32(signed($0), signed($1)) }
            case .lessEqualSigned: two(steps[at], &r) { vcleq_s32(signed($0), signed($1)) }
            case .same: two(steps[at], &r) { vceqq_u32($0, $1) }
            case .other: two(steps[at], &r) { vmvnq_u32(vceqq_u32($0, $1)) }
            case .leastUnsigned: two(steps[at], &r) { vminq_u32($0, $1) }
            case .mostUnsigned: two(steps[at], &r) { vmaxq_u32($0, $1) }
            case .leastSigned: two(steps[at], &r) { bits(vminq_s32(signed($0), signed($1))) }
            case .mostSigned: two(steps[at], &r) { bits(vmaxq_s32(signed($0), signed($1))) }
            case .scale:
                let by = vdupq_n_u32(UInt32(bitPattern: steps[at].x))
                if steps[at].b < 0 { one(steps[at], &r) { vmulq_u32($0, by) } } else { two(steps[at], &r) { vmlaq_u32($1, $0, by) } }
            case .select: three(steps[at], &r) { vbslq_u32($2, $0, $1) }

            case .fromUnsigned: one(steps[at], &r) { bits(vcvtq_f32_u32($0)) }
            case .fromSigned: one(steps[at], &r) { bits(vcvtq_f32_s32(signed($0))) }
            case .toUnsigned: one(steps[at], &r) { vcvtq_u32_f32(fractions($0)) }
            case .toSigned: one(steps[at], &r) { bits(vcvtq_s32_f32(fractions($0))) }
            case .fit: r[Int(steps[at].d)] = r[Int(steps[at].a)].cut(to: steps[at].k)
            case .open: r[Int(steps[at].d)] = r[Int(steps[at].a)].opened(from: steps[at].k)
            case .close: r[Int(steps[at].d)] = r[Int(steps[at].a)].closed(as: steps[at].k)
            case .joined: let by = vdupq_n_s32(steps[at].x); two(steps[at], &r) { vorrq_u32($0, vshlq_u32($1, by)) }
            case .part: let by = vdupq_n_s32(-steps[at].x), of = vdupq_n_u32(steps[at].y == 32 ? .max : 1 << UInt32(steps[at].y) - 1); one(steps[at], &r) { vandq_u32(vshlq_u32($0, by), of) }

            case .load: load(steps[at], &r, pointers[max(Int(steps[at].x), 0)], memory)
            case .store: store(steps[at], r.span, pointers[max(Int(steps[at].x), 0)], mask, memory)
            case .atomic: change(steps[at], &r, pointers[max(Int(steps[at].x), 0)], mask, memory)
            case .fence: atomicMemoryFence(ordering: .sequentiallyConsistent)
            case .loadPointer: pointers[Int(steps[at].y)] = memory[pointers[Int(steps[at].x)]].load(at: Int(steps[at].z))
            case .place: place(steps[at], &r, pointers[max(Int(steps[at].x), 0)])

            case .function: function(steps[at], &r)
            case .packing: packing(steps[at], &r)
            case .together: together(steps[at], &r, mask)
            case .matrix: matrix(steps[at], &r, memory)
            case .addProduct: addProduct(steps[at], r.span, pointers[Int(Pointer.thread)], mask, memory)
            case .placeOfSum: placeOfSum(steps[at], &r)
            case .wide: wide(steps[at], &r)
            case .widen: widen(steps[at], &r)
            case .lower: let (a, b) = (r[Int(steps[at].a)], r[Int(steps[at].a) + 1]); r[Int(steps[at].d)] = a.pairs(b) { vuzp1q_u32($0, $1) }
            case .upper: let (a, b) = (r[Int(steps[at].a)], r[Int(steps[at].a) + 1]); r[Int(steps[at].d)] = a.pairs(b) { vuzp2q_u32($0, $1) }
            case .note: note(steps[at], r.span, mask)
            }
        }
        // Only what is done once has no end of its own.
        crowd.mask = 0
    }

    private func told(_ what: Told, _ job: Job, _ c: About) -> Lanes {
        switch what {
        case .positionX, .positionY, .positionZ:
            let axis = Int(what.rawValue)
            if group > 0 { return axis == 0 ? Lanes(from: c.group.x &* job.group &+ c.first) : Lanes(all: c.group[axis]) }
            if c.place.x &+ 32 <= job.size.x { return axis == 0 ? Lanes(from: c.place.x) : Lanes(all: c.place[axis]) }
            // They are in several rows.
            var all = Lanes.none, p = c.place
            for i in 0..<32 {
                all[lane: i] = p[axis]
                p.x &+= 1
                if p.x == job.size.x { p.x = 0; p.y &+= 1; if p.y == job.size.y { p.y = 0; p.z &+= 1 } }
            }
            return all
        case .groupX: return Lanes(all: c.group.x)
        case .groupY: return Lanes(all: c.group.y)
        case .groupZ: return Lanes(all: c.group.z)
        case .indexInGroup: return Lanes(from: c.first)
        case .indexOfSIMD: return Lanes(all: c.first / 32)
        case .lane: return Lanes(from: 0)
        case .quad: return Lanes(from: c.first).map { right($0, 2) }
        case .quadLane: return Lanes(from: 0).map { vandq_u32($0, vdupq_n_u32(3)) }
        case .sizeX: return Lanes(all: job.size.x)
        case .sizeY: return Lanes(all: job.size.y)
        case .sizeZ: return Lanes(all: job.size.z)
        case .groupSize: return Lanes(all: job.group)
        case .groupsX: return Lanes(all: job.groups.x)
        case .groupsY: return Lanes(all: job.groups.y)
        case .groupsZ: return Lanes(all: job.groups.z)
        case .countOfSIMD: return Lanes(all: c.simdCount)
        case .one: return Lanes(all: 1)
        case .zero: return .none
        case .width: return Lanes(all: 32)
        case .own:
            if group == 0 { return Lanes(from: c.place.x &+ job.size.x &* (c.place.y &+ job.size.y &* c.place.z)) }
            return Lanes(from: c.group.x &* job.group &+ c.first &+ job.size.x &* (c.group.y &+ job.size.y &* c.group.z))
        }
    }

    @inline(never) private func note(_ s: Step, _ r: Span<Lanes>, _ mask: UInt32) {
        for lane in 0..<32 where mask >> UInt32(lane) & 1 != 0 {
            var words: [String] = []
            for (t, place) in notes[Int(s.x)..<Int(s.x + s.y)] { words.append(text(r[Int(place)][lane: lane], t.scalar)) }
            print(line(texts[Int(s.z)], words))
        }
    }
    private func text(_ x: UInt32, _ s: Scalar) -> String { s.isFloat ? "\(Float(bitPattern: x))" : s == .bool ? (x != 0 ? "1" : "0") : s.isSigned ? "\(Int32(bitPattern: x))" : "\(x)" }
    /// Puts the words where the text says so, with a percent sign and a letter at the end.
    private func line(_ text: String, _ words: [String]) -> String {
        var out = "", next = words[...], isInside = false
        for c in text.utf8 {
            if isInside { if c == 0x25 { out += "%"; isInside = false } else if c >= 0x61 && c <= 0x7A && c != 0x6C && c != 0x68 && c != 0x76 { out += next.popFirst() ?? ""; isInside = false } } else if c == 0x25 { isInside = true } else { out.append(Character(Unicode.Scalar(c))) }
        }
        return out
    }
}

// What each step is made of. Without optimization they stay by themselves: the compiler takes minutes for a function that has all of them in it.
#if DEBUG
@inline(never)
#else
@inline(__always)
#endif
private func one(_ s: Step, _ r: inout MutableSpan<Lanes>, _ f: (Quad) -> Quad) { r[Int(s.d)] = r[Int(s.a)].map(f) }
#if DEBUG
@inline(never)
#else
@inline(__always)
#endif
private func two(_ s: Step, _ r: inout MutableSpan<Lanes>, _ f: (Quad, Quad) -> Quad) { r[Int(s.d)] = r[Int(s.a)].with(r[Int(s.b)], f) }
#if DEBUG
@inline(never)
#else
@inline(__always)
#endif
private func three(_ s: Step, _ r: inout MutableSpan<Lanes>, _ f: (Quad, Quad, Quad) -> Quad) { r[Int(s.d)] = r[Int(s.a)].with(r[Int(s.b)], r[Int(s.c)], f) }
