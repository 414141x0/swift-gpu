// GPUOnCPU/Translation.swift
// Writes a program down as steps. Vectors fall apart into their numbers here, so that taking one apart or putting it together costs nothing.

import GPU
import ShaderIR

/// Where something is: a pointer that all threads share, or one of two registers for each, with an index and so many bytes.
struct Location {
    /// The shared pointer, or −1, and the registers with pointers, or −1.
    var pointer: Int32 = -1, wide: Int32 = -1
    /// The register with the index, or −1, and how many bytes it counts.
    var index: Int32 = -1, stride: Int32 = 0
    var offset: Int32 = 0
    /// Whether each thread has its own.
    var isOfThread = false
}

struct Translation {
    let program: Program
    private var tape = Tape()
    /// For each register, as long as there are as many as one likes, the first one of those that belong together, and how many those are.
    private var owners: [Int32] = [], sizes: [Int32] = []
    /// The registers of each number of a value, and where a pointer leads to.
    private var registers: [SIMD4<Int32>], locations: [Int: Location] = [:]
    /// Whether a value is the same for all threads, how often it is used, and whether its product is a part of the sum that needs it.
    private var isCommon: [Bool], uses: [Int32], isInSum: [Bool]
    private var constants: [UInt32: Int32] = [:], wideConstants: [UInt64: Int32] = [:]
    /// Where the block of each label begins, where one ends up who is sent there, and from how many places that happens.
    private var begins: [Int32] = [], ends: [Int32] = [], arrivals: [Int32] = []
    /// Whether what comes now is done only once.
    private var isBefore = false

    /// - Throws: `.badShader` if it does something that processors can't do here.
    static func tape(_ p: Program) throws(GPUError) -> Tape {
        var t = Translation(p)
        try t.translate()
        return t.tape.placed(owners: t.owners, sizes: t.sizes)
    }
    private init(_ p: Program) {
        program = p
        let n = p.instructions.count
        registers = [SIMD4<Int32>](repeating: SIMD4(repeating: -1), count: n)
        isCommon = [Bool](repeating: false, count: n); uses = [Int32](repeating: 0, count: n); isInSum = isCommon
        tape.name = p.name; tape.texts = p.texts; tape.group = p.group
    }

    // MARK: Pieces

    private func missing(_ what: String) -> GPUError { .badShader("\(program.name): \(what) is only there on a GPU.") }
    private func type(_ r: Ref) -> ValueType { program.type(of: r) }
    private func operand(_ i: Instruction, _ k: Int) -> Ref { program.operands[Int(i.x) + k] }
    /// What takes two registers.
    private func isWide(_ t: ValueType) -> Bool { t.form != .number || t.scalar.byteCount == 8 }

    private mutating func new(_ n: Int = 1) -> Int32 {
        let first = Int32(owners.count)
        for _ in 0..<n { owners.append(first); sizes.append(Int32(n)) }
        return first
    }
    private mutating func add(_ s: Step) { if isBefore { tape.before.append(s) } else { tape.steps.append(s) } }
    /// Does something to up to three registers.
    private mutating func make(_ what: Do, _ a: Int32, _ b: Int32 = -1, _ c: Int32 = -1, k: Scalar = .float, x: Int32 = 0, y: Int32 = 0, n: Int = 1) -> Int32 {
        let d = new(n)
        add(Step(what: what, k: k, n: UInt8(n), d: d, a: a, b: b, c: c, x: x, y: y))
        return d
    }
    /// The same number in all lanes.
    private mutating func fill(_ x: UInt32) -> Int32 {
        if let r = constants[x] { return r }
        let d = new()
        tape.before.append(Step(what: .fill, d: d, x: Int32(bitPattern: x)))
        constants[x] = d
        return d
    }
    private mutating func fill(_ x: Float) -> Int32 { fill(x.bitPattern) }
    private mutating func fillWide(_ x: UInt64) -> Int32 {
        if let r = wideConstants[x] { return r }
        let d = new(2)
        tape.before.append(Step(what: .fillWide, d: d, x: Int32(truncatingIfNeeded: x), y: Int32(truncatingIfNeeded: x >> 32)))
        wideConstants[x] = d
        return d
    }
    /// The registers of a value.
    private mutating func all(_ r: Ref) -> SIMD4<Int32> {
        if r.isConstant {
            let c = program.constants[r.index], t = c.type
            var out = SIMD4<Int32>(repeating: -1)
            for k in 0..<max(Int(t.lanes), 1) { out[k] = isWide(t) ? fillWide(c.bits[k]) : fill(Self.kept(c.bits[k], t.scalar)) }
            return out
        }
        guard r.isInstruction else { return SIMD4(repeating: -1) }
        if registers[r.index].x < 0, let l = locations[r.index] {
            // One that is the same for all is worked out once. Any other one each time, as nobody may have been where it was wanted before.
            guard isCommon[r.index] else { return [pointer(l), -1, -1, -1] }
            let isBefore = isBefore
            self.isBefore = true
            registers[r.index].x = pointer(l)
            self.isBefore = isBefore
        }
        return registers[r.index]
    }
    private mutating func one(_ r: Ref) -> Int32 { all(r).x }
    /// What is in a register of a number whose bits these are.
    private static func kept(_ b: UInt64, _ s: Scalar) -> UInt32 {
        let x = UInt32(truncatingIfNeeded: b)
        return switch s {
        case .bool: b & 1 != 0 ? .max : 0
        case .int8: UInt32(bitPattern: Int32(Int8(truncatingIfNeeded: x)))
        case .int16: UInt32(bitPattern: Int32(Int16(truncatingIfNeeded: x)))
        case .uint8: x & 0xFF
        case .uint16: x & 0xFFFF
        case .half: Float(Float16(bitPattern: UInt16(truncatingIfNeeded: x))).bitPattern
        case .bfloat: x << 16
        default: x
        }
    }
    /// Cuts numbers to what fits into few bits.
    private mutating func fit(_ r: Int32, _ s: Scalar) -> Int32 { s.byteCount < 4 && s.isInteger ? make(.fit, r, k: s) : r }

    // MARK: Places

    /// Where a pointer leads to.
    private mutating func location(_ r: Ref) -> Location {
        if r.isInstruction, let l = locations[r.index] { return l }
        return Location(wide: one(r))
    }
    /// A location as 64 bits.
    private mutating func pointer(_ l: Location) -> Int32 {
        if l.pointer < 0, l.index < 0, l.offset == 0 { return l.wide }
        let d = new(2)
        add(Step(what: .place, d: d, a: l.index, b: l.wide, x: l.pointer, y: l.stride, z: l.offset, w: l.isOfThread ? 1 : 0))
        return d
    }
    private mutating func address(_ i: Instruction) -> Location {
        var l = location(i.a)
        l.offset &+= i.y
        if i.b == .none { return l }
        if i.b.isConstant, case let c = Int64(truncatingIfNeeded: program.constants[i.b.index].bits.x) &* Int64(i.x) &+ Int64(l.offset), let small = Int32(exactly: c) { l.offset = small; return l }
        var index = one(i.b), stride = i.x
        if isWide(type(i.b)) {
            // Nobody has as much memory as such an index could count.
            index = make(.wide, index, fillWide(UInt64(bitPattern: Int64(i.x))), k: .uint64, x: Int32(Op.multiply.rawValue), n: 2)
            let base = pointer(l)
            return Location(wide: make(.wide, base, index, k: .uint64, x: Int32(Op.add.rawValue), n: 2))
        }
        if l.index >= 0 {
            if l.isOfThread || l.pointer == Tape.Pointer.group {
                // It is little memory: 32 bits are enough to count its bytes.
                index = make(.scale, index, make(.scale, l.index, x: l.stride), x: stride); stride = 1
            } else { l = Location(wide: pointer(l)) }
        }
        l.index = index; l.stride = stride
        return l
    }
    private func step(_ what: Do, _ k: Scalar, _ n: Int, _ l: Location) -> Step { Step(what: what, k: k, n: UInt8(n), a: l.index, b: l.wide, x: l.pointer, y: l.stride, z: l.offset, w: l.isOfThread ? 1 : 0) }
    private mutating func store(_ values: SIMD4<Int32>, _ t: ValueType, at l: Location) {
        var s = step(.store, isWide(t) ? .uint64 : t.scalar, max(Int(t.lanes), 1), l)
        (s.c, s.e, s.f, s.g) = (values[0], values[1], values[2], values[3])
        add(s)
    }

    // MARK: The whole

    private mutating func translate() throws(GPUError) {
        guard program.stage == .kernel, !program.isForTiles else { throw missing("what isn't a kernel") }
        look()
        var labels: [Int32] = []
        var moves: [(to: Int32, label: Int32)] = []
        // What threads are told is there from the beginning.
        tape.blocks.append(0)
        for (n, i) in program.instructions.enumerated() where i.op == .input { isBefore = isCommon[n]; try told(i, n) }
        // So are the values that depend on the way: somebody may come from further down.
        for (n, i) in program.instructions.enumerated() where i.op == .phi {
            for k in 0..<max(Int(i.type.lanes), 1) { registers[n][k] = new(isWide(i.type) || i.type.form == .matrix ? 2 : 1) }
            if i.type.form == .pointer { locations[n] = Location(wide: registers[n].x) }
        }
        var label: Int32 = 0
        var isThere = true, isJoined = false
        for (n, i) in program.instructions.enumerated() {
            if i.op == .block { isThere = n == 0 || arrivals[Int(i.x)] > 0 }
            if !isThere || i.type == .nothing && !i.hasEffect || i.op == .input || i.op == .phi || isInSum[n] { continue }
            isBefore = isCommon[n]
            switch i.op {
            case .block:
                label = i.x
                while labels.count <= Int(i.x) { labels.append(-1) }
                if n > 0, !isJoined { tape.blocks.append(Int32(tape.steps.count)) }
                isJoined = false
                labels[Int(i.x)] = Int32(tape.blocks.count - 1)
            case .jump:
                arrive(at: i.x, from: label)
                let to = ends[Int(i.x)]
                // Whoever goes on where nobody else comes to needs no jump.
                if arrivals[Int(to)] == 1, to == begins.indices.filter({ arrivals[$0] > 0 && begins[$0] > n }).min(by: { begins[$0] < begins[$1] }).map(Int32.init) { isJoined = true; continue }
                add(Step(what: .jump, x: to)); moves.append((Int32(tape.steps.count - 1), to))
            case .branch:
                // The opposite of something leads the other way.
                let not = i.a.isInstruction ? program.instructions[i.a.index] : i, isOpposite = not.op == .xor && not.b.isConstant && not.type.scalar == .bool && program.constants[not.b.index].bits.x & 1 != 0
                let c = one(isOpposite ? not.a : i.a), yes = ends[Int(isOpposite ? i.y : i.x)], no = ends[Int(isOpposite ? i.x : i.y)]
                add(Step(what: .branch, a: c, x: yes, y: no)); moves.append((Int32(tape.steps.count - 1), yes))
            case .choose:
                let c = one(i.a), start = tape.choices.count
                for k in 0..<Int(i.y) { let r = operand(i, k); tape.choices.append(k == 0 || k % 2 == 0 ? ends[Int(r.rawValue)] : Int32(bitPattern: Self.kept(program.constants[r.index].bits.x, program.constants[r.index].type.scalar))) }
                add(Step(what: .choose, a: c, x: Int32(start), y: i.y)); moves.append((Int32(tape.steps.count - 1), -1))
            case .leave: add(Step(what: .leave))
            default: try one(i, n)
            }
        }
        for m in moves {
            let n = Int(m.to)
            switch tape.steps[n].what {
            case .choose: for k in stride(from: Int(tape.steps[n].x), to: Int(tape.steps[n].x + tape.steps[n].y), by: 1) where k == Int(tape.steps[n].x) || (k - Int(tape.steps[n].x)) % 2 == 0 { tape.choices[k] = labels[Int(tape.choices[k])] }
            case .branch: tape.steps[n].x = labels[Int(tape.steps[n].x)]; tape.steps[n].y = labels[Int(tape.steps[n].y)]
            default: tape.steps[n].x = labels[Int(tape.steps[n].x)]
            }
        }
        // Now it is known how much each thread needs for itself.
        tape.threadBytes = (tape.threadBytes + 15) & ~15
        for n in tape.steps.indices where tape.steps[n].w != 0 { tape.steps[n].w = Int32(tape.threadBytes) }
    }

    /// Finds out what is the same for all threads, and which products are parts of sums.
    private mutating func look() {
        func isSame(_ r: Ref) -> Bool { !r.isInstruction || isCommon[r.index] }
        for (n, i) in program.instructions.enumerated() {
            for r in [i.a, i.b, i.c] as InlineArray<3, Ref> where r.isInstruction { uses[r.index] += 1 }
            if i.op.takesMany { for k in stride(from: 0, to: Int(i.y), by: i.op == .phi ? 2 : 1) where operand(i, k).isInstruction { uses[operand(i, k).index] += 1 } }
            if i.op == .block { while begins.count <= Int(i.x) { begins.append(0) }; begins[Int(i.x)] = Int32(n) }
            if i.type == .nothing { continue }
            let isPure = switch i.op {
            case .add, .subtract, .multiply, .divide, .remainder, .and, .or, .xor, .shiftLeft, .shiftRight, .equal, .notEqual, .less, .lessEqual, .select, .convert, .reinterpret, .splat, .extract, .insert, .shuffle, .address, .arguments, .table: true
            case .call: !i.function.isOfMany && !i.function.writesAside
            case .load: type(i.a).space == .constant
            case .input: switch program.inputs[Int(i.x)].0 { case .gridSize, .groupSize, .groupCount, .simdWidth, .simdCount, .report: true; default: false }
            default: false
            }
            isCommon[n] = isPure && isSame(i.a) && isSame(i.b) && isSame(i.c)
        }
        follow()
        if program.isPrecise { return }
        for (n, i) in program.instructions.enumerated() where (i.op == .add || i.op == .subtract) && i.type.scalar.isFloat && i.math != .precise {
            for r in [i.b, i.a] as InlineArray<2, Ref> where r.isInstruction {
                let m = program.instructions[r.index]
                if m.op == .multiply, m.math != .precise, uses[r.index] == 1, isCommon[r.index] == isCommon[n] { isInSum[r.index] = true; break }
            }
        }
    }

    /// Finds out where blocks lead to. Those that only lead on are left out.
    private mutating func follow() {
        ends = begins.indices.map(Int32.init); arrivals = [Int32](repeating: 0, count: begins.count)
        /// Whether some value of a block depends on where one comes from.
        func hasChoice(_ label: Int32) -> Bool { program.instructions[(Int(begins[Int(label)]) + 1)...].prefix { $0.op != .block }.contains { $0.op == .phi } }
        for k in ends.indices {
            // Only so often that a circle has an end as well.
            for _ in begins.indices {
                let n = Int(begins[Int(ends[k])]) + 1
                guard n < program.instructions.count, program.instructions[n].op == .jump, !hasChoice(program.instructions[n].x) else { break }
                ends[k] = program.instructions[n].x
            }
        }
        var next: [Int32] = [], label: Int32 = 0
        for i in program.instructions { if i.op == .block { label = i.x; next = [label]; break } }
        arrivals[Int(label)] = 1
        func targets(_ label: Int32) -> [Int32] {
            var n = Int(begins[Int(label)]) + 1
            while n < program.instructions.count {
                let i = program.instructions[n]
                switch i.op {
                case .jump: return [ends[Int(i.x)]]
                case .branch: return [ends[Int(i.x)], ends[Int(i.y)]]
                case .choose: return (0..<Int(i.y)).filter { $0 == 0 || $0 % 2 == 0 }.map { ends[Int(operand(i, $0).rawValue)] }
                case .leave, .block: return []
                default: n += 1
                }
            }
            return []
        }
        while let from = next.popLast() { for to in targets(from) { if arrivals[Int(to)] == 0 { next.append(to) }; arrivals[Int(to)] += 1 } }
    }
    /// Whether it is the number of a thread among all: `x + width * (y + height * z)`.
    private func isOwn(_ i: Instruction) -> Bool {
        func at(_ r: Ref) -> Instruction? { r.isInstruction ? program.instructions[r.index] : nil }
        func isPart(_ r: Ref, _ k: Int32, of input: Input) -> Bool {
            guard let e = at(r), e.op == .extract, e.b == .none, e.x == k, let from = at(e.a), from.op == .input else { return false }
            return program.inputs[Int(from.x)].0 == input
        }
        guard i.op == .add, i.type == ValueType(.uint32), isPart(i.a, 0, of: .threadPosition), let rows = at(i.b), rows.op == .multiply, isPart(rows.a, 0, of: .gridSize) else { return false }
        guard let row = at(rows.b), row.op == .add, isPart(row.a, 1, of: .threadPosition), let layers = at(row.b), layers.op == .multiply else { return false }
        return isPart(layers.a, 1, of: .gridSize) && isPart(layers.b, 2, of: .threadPosition)
    }

    private mutating func told(_ i: Instruction, _ n: Int) throws(GPUError) {
        let (input, t) = program.inputs[Int(i.x)], first: Told
        switch input {
        case .threadPosition: first = .positionX
        case .groupPosition: first = .groupX
        // Groups are rows.
        case .positionInGroup, .groupSize:
            registers[n] = [make(.told, -1, x: (input == .groupSize ? Told.groupSize : .indexInGroup).rawValue), fill(input == .groupSize ? 1 : 0 as UInt32), fill(input == .groupSize ? 1 : 0 as UInt32), -1]
            return
        case .indexInGroup: first = .indexInGroup
        case .gridSize: first = .sizeX
        case .groupCount: first = .groupsX
        case .simdLane: first = .lane
        case .simdIndex: first = .indexOfSIMD
        case .simdWidth: first = .width
        case .simdCount: first = .countOfSIMD
        case .quadLane: first = .quadLane
        case .quadIndex: first = .quad
        case .report: locations[n] = Location(pointer: Tape.Pointer.report); return
        default: throw missing("something that it wants to be told")
        }
        for k in 0..<Int(t.lanes) { registers[n][k] = make(.told, -1, x: first.rawValue + Int32(k)) }
    }

    /// Brings the values to a block that depend on where one comes from.
    private mutating func arrive(at to: Int32, from: Int32) {
        var n = Int(begins[Int(to)]), moves: [(Int32, Int32)] = []
        n += 1
        while n < program.instructions.count, program.instructions[n].op != .block {
            defer { n += 1 }
            let i = program.instructions[n]
            guard i.op == .phi else { continue }
            for k in stride(from: 0, to: Int(i.y), by: 2) where operand(i, k + 1).rawValue == from {
                let r = all(operand(i, k)), d = registers[n]
                for l in 0..<max(Int(i.type.lanes), 1) where r[l] >= 0 && r[l] != d[l] {
                    moves.append((d[l], r[l]))
                    if isWide(i.type) || i.type.form == .matrix { moves.append((d[l] + 1, r[l] + 1)) }
                }
            }
        }
        // All of them happen at once: what one of them overwrites and another one wants is put aside.
        for m in moves.indices where moves[..<m].contains(where: { $0.0 == moves[m].1 }) { moves[m].1 = make(.copy, moves[m].1) }
        // What was put aside has to be read before the first of them is done, and it was.
        for m in moves { add(Step(what: .blend, d: m.0, a: m.1)) }
    }

    // MARK: Instructions

    private mutating func one(_ i: Instruction, _ n: Int) throws(GPUError) {
        let t = i.type, lanes = max(Int(t.lanes), 1)
        switch i.op {
        case .add, .subtract, .multiply, .divide, .remainder, .and, .or, .xor, .shiftLeft, .shiftRight, .equal, .notEqual, .less, .lessEqual: registers[n] = arithmetic(i)
        case .select:
            let a = all(i.a), b = all(i.b), c = all(i.c), isOne = type(i.c).lanes == 1
            for k in 0..<lanes { registers[n][k] = choose(a[k], b[k], where: c[isOne ? 0 : k], isWide: isWide(t)) }
        case .convert: for k in 0..<lanes { registers[n][k] = convert(all(i.a)[k], type(i.a).scalar, t.scalar) }
        case .reinterpret:
            if t.form == .pointer, type(i.a).form == .pointer { locations[n] = location(i.a); return }
            registers[n] = reinterpret(all(i.a), type(i.a), t)
            if t.form == .pointer { locations[n] = Location(wide: registers[n].x) }
        case .call: try call(i, n)
        case .splat: registers[n] = SIMD4(repeating: one(i.a))
        case .extract:
            let a = all(i.a), from = type(i.a)
            if i.b == .none { registers[n].x = a[Int(i.x)]; return }
            let which = one(i.b)
            var x = a[0]
            for k in 1..<Int(from.lanes) { x = choose(a[k], x, where: make(.same, which, fill(UInt32(k))), isWide: isWide(from)) }
            registers[n].x = x
        case .insert:
            var a = i.a == .none ? SIMD4(repeating: isWide(t) ? fillWide(0) : fill(0 as UInt32)) : all(i.a)
            let b = one(i.b)
            if i.c == .none { a[Int(i.x)] = b } else {
                let which = one(i.c)
                for k in 0..<lanes { a[k] = choose(b, a[k], where: make(.same, which, fill(UInt32(k))), isWide: isWide(t)) }
            }
            registers[n] = a
        case .shuffle:
            let a = all(i.a), b = all(i.b)
            for k in 0..<lanes { let from = Int(UInt32(bitPattern: i.x) >> UInt32(4 * k) & 15); registers[n][k] = from < 8 ? a[from] : b[from - 8] }
        case .arguments: locations[n] = Location(pointer: Tape.Pointer.arguments)
        case .address: locations[n] = address(i)
        case .load:
            let l = location(i.a)
            if t.form != .number, l.pointer >= 0, l.index < 0, isCommon[n] {
                locations[n] = Location(pointer: Int32(tape.pointers))
                add(Step(what: .loadPointer, x: l.pointer, y: Int32(tape.pointers), z: l.offset))
                tape.pointers += 1
                return
            }
            var s = step(.load, isWide(t) ? .uint64 : t.scalar, lanes, l)
            s.d = new(s.made)
            add(s)
            for k in 0..<lanes { registers[n][k] = s.d + Int32(k * (isWide(t) ? 2 : 1)) }
            if t.form == .pointer { locations[n] = Location(wide: s.d) }
        case .store: store(all(i.b), type(i.b), at: location(i.a))
        case .atomic:
            let p = type(i.a).pointee, isWide = isWide(p)
            var s = step(.atomic, p.scalar, Int(i.x), location(i.a))
            s.c = one(i.b); s.e = one(i.c)
            if t != .nothing { s.d = isWide ? new(2) : new(); registers[n].x = s.d }
            add(s)
        case .table:
            let table = program.tables[Int(i.x)], size = table.type.scalar.byteCount
            while tape.tables.count & 15 != 0 { tape.tables.append(0) }
            locations[n] = Location(pointer: Tape.Pointer.tables, offset: Int32(tape.tables.count))
            for (k, b) in table.bits.enumerated() {
                for j in 0..<size { tape.tables.append(UInt8(truncatingIfNeeded: b >> UInt64(8 * j))) }
                if table.type.lanes == 3, k % 3 == 2 { for _ in 0..<size { tape.tables.append(0) } }
            }
        case .room:
            let size = t.pointee.byteCount
            tape.threadBytes = (tape.threadBytes + size - 1) / size * size
            locations[n] = Location(pointer: Tape.Pointer.thread, offset: Int32(tape.threadBytes), isOfThread: true)
            tape.threadBytes += size * Int(i.x)
        case .sums:
            let form = SumForm(i), each = form.rows * form.columns / 32
            tape.threadBytes = (tape.threadBytes + 3) & ~3
            locations[n] = Location(pointer: Tape.Pointer.thread, offset: Int32(tape.threadBytes), isOfThread: true)
            tape.threadBytes += 4 * each
        case .sumCount: registers[n].x = fill(UInt32(each(i)))
        case .sumAt:
            var l = location(i.a)
            l.index = one(i.b); l.stride = 4
            locations[n] = l
        case .placeOfSum:
            let d = make(.placeOfSum, one(i.b), x: Int32(each(i)), y: Int32(SumForm(program.instructions[i.a.index]).columns), n: 3)
            registers[n] = [d, d + 1, d + 2, -1]
        case .addProduct:
            func place(_ k: Int, _ t: inout Translation) -> Int32 { let l = t.location(t.operand(i, k)); return l.pointer < 0 ? l.wide : t.pointer(l) }
            tape.forms.append(SumForm(program.instructions[i.a.index]))
            let left = place(0, &self), right = place(2, &self)
            add(Step(what: .addProduct, a: one(operand(i, 1)), b: left, c: one(operand(i, 3)), e: right, f: one(operand(i, 4)), y: Int32(tape.forms.count - 1), z: location(i.a).offset, w: 1))
        case .groupRoom:
            tape.groupBytes = (tape.groupBytes + 15) & ~15
            locations[n] = Location(pointer: Tape.Pointer.group, offset: Int32(tape.groupBytes))
            tape.groupBytes += t.pointee.byteCount * Int(i.x)
        case .barrier:
            // Threads in step are always at the same place.
            if i.y == 0, program.group > 32 { tape.waits = true; add(Step(what: .barrier)) } else { add(Step(what: .fence)) }
        case .fence: add(Step(what: .fence))
        case .note:
            let start = tape.notes.count
            for k in 0..<Int(i.y) { let r = operand(i, k), t = type(r), a = all(r); for l in 0..<Int(t.lanes) { tape.notes.append((t, a[l])) } }
            add(Step(what: .note, x: Int32(start), y: Int32(tape.notes.count - start), z: Int32(program.constants[i.c.index].uint)))
        case .sample, .readTexture, .writeTexture, .isThere, .otherPixel, .copyTile, .textureFact, .textureAtomic, .textureFence, .handle, .fixedSampler: throw missing("a texture")
        case .trace, .search, .step, .answer, .rayFact, .sceneCount, .sceneShape: throw missing("a ray")
        case .command, .invoke: throw missing("a choice of functions or commands")
        case .tilePixel, .readTarget, .writeTarget, .interpolate, .setMesh, .payload, .discard: throw missing("a picture")
        case .input, .phi, .block, .jump, .branch, .choose, .leave: break
        }
    }

    /// How many sums of a SIMD group each thread has.
    private func each(_ i: Instruction) -> Int { let f = SumForm(program.instructions[i.a.index]); return f.rows * f.columns / 32 }
    private mutating func choose(_ a: Int32, _ b: Int32, where c: Int32, isWide: Bool) -> Int32 {
        if !isWide { return make(.select, a, b, c) }
        let both = make(.widen, c, c, n: 2), d = new(2)
        for k: Int32 in 0..<2 { add(Step(what: .select, d: d + k, a: a + k, b: b + k, c: both + k)) }
        return d
    }

    private mutating func arithmetic(_ i: Instruction) -> SIMD4<Int32> {
        if isOwn(i) { return [make(.told, -1, x: Told.own.rawValue), -1, -1, -1] }
        let of = type(i.a), s = of.scalar, isCompared = i.op.rawValue >= Op.equal.rawValue
        var out = SIMD4<Int32>(repeating: -1)
        // A product that is a part of this sum, and what is added to it.
        var product: (Instruction, Bool)?
        if i.op == .add || i.op == .subtract { if i.b.isInstruction, isInSum[i.b.index] { product = (program.instructions[i.b.index], true) } else if i.a.isInstruction, isInSum[i.a.index] { product = (program.instructions[i.a.index], false) } }
        if let (p, isSecond) = product {
            let a = all(p.a), b = all(p.b), c = all(isSecond ? i.a : i.b)
            for k in 0..<Int(of.lanes) { out[k] = shorter(make(i.op == .add ? .multiplyAdd : isSecond ? .subtractProduct : .multiplySubtract, a[k], b[k], c[k]), s) }
            return out
        }
        let a = all(i.a), b = all(i.b)
        for k in 0..<max(Int(of.lanes), 1) {
            if isWide(of) { out[k] = make(.wide, a[k], b[k], k: of.form == .number ? s : .uint64, x: Int32(i.op.rawValue), n: isCompared ? 1 : 2); continue }
            if s.isFloat, i.op == .remainder { out[k] = shorter(make(.function, a[k], b[k], k: s, x: Int32(Function.fmod.rawValue)), s); continue }
            if !s.isFloat, i.op == .divide || i.op == .remainder { out[k] = make(.function, a[k], b[k], k: s, x: Int32(i.op.rawValue) + 256); continue }
            let what: Do = switch i.op {
            case .add: s.isFloat ? .add : .plus
            case .subtract: s.isFloat ? .subtract : .minus
            case .multiply: s.isFloat ? .multiply : .times
            case .divide: .divide
            case .and: .and
            case .or: .or
            case .xor: .xor
            case .shiftLeft: .up
            case .shiftRight: s.isSigned ? .downSigned : .downUnsigned
            case .equal: s.isFloat ? .equal : .same
            case .notEqual: s.isFloat ? .notEqual : .other
            case .less: s.isFloat ? .less : s.isSigned ? .lessSigned : .lessUnsigned
            default: s.isFloat ? .lessEqual : s.isSigned ? .lessEqualSigned : .lessEqualUnsigned
            }
            let d = make(what, a[k], b[k])
            out[k] = switch i.op {
            case .add, .subtract, .multiply, .divide: s.isFloat ? shorter(d, s) : fit(d, s)
            case .shiftLeft: fit(d, s)
            default: d
            }
        }
        return out
    }

    private mutating func convert(_ a: Int32, _ x: Scalar, _ y: Scalar) -> Int32 {
        if x == y { return a }
        if y == .bool { return x.byteCount == 8 ? make(.wide, a, fillWide(0), k: x, x: Int32(Op.notEqual.rawValue)) : make(x.isFloat ? .notEqual : .other, a, fill(0 as UInt32)) }
        if x == .bool {
            let one = make(.and, a, fill(y.isFloat ? Float(1).bitPattern : 1))
            return y.byteCount == 8 ? make(.widen, one, k: .uint32, n: 2) : one
        }
        // Through 64 bits.
        if x.byteCount == 8 {
            if y.byteCount == 8 { return a }
            return y.isFloat ? shorter(make(.wide, a, k: x, x: 512), y) : fit(make(.lower, a), y)
        }
        if y.byteCount == 8 { return x.isFloat ? make(.wide, a, k: y, x: 513, n: 2) : make(.widen, a, k: x, n: 2) }
        if x.isFloat {
            if y.isFloat { return shorter(a, y) }
            var r = make(y.isSigned ? .toSigned : .toUnsigned, a)
            if y.byteCount < 4 {
                let most = UInt32(truncatingIfNeeded: y.mask >> (y.isSigned ? 1 : 0))
                r = make(y.isSigned ? .leastSigned : .leastUnsigned, r, fill(most))
                if y.isSigned { r = make(.mostSigned, r, fill(~most)) }
            }
            return r
        }
        if y.isFloat { return shorter(make(x.isSigned ? .fromSigned : .fromUnsigned, a), y) }
        return y.byteCount == 4 || (y.byteCount > x.byteCount && (!x.isSigned || y.isSigned)) ? a : fit(a, y)
    }
    /// A `float` as what becomes of it in fewer bits, so that a number is the same before and after it was in memory.
    private mutating func shorter(_ a: Int32, _ y: Scalar) -> Int32 { y == .half || y == .bfloat ? make(.fit, a, k: y) : a }

    /// The same bits as something else, by way of 32 at a time.
    private mutating func reinterpret(_ a: SIMD4<Int32>, _ from: ValueType, _ to: ValueType) -> SIMD4<Int32> {
        let x = from.form == .number ? from : ValueType(.uint64), y = to.form == .number ? to : ValueType(.uint64), n = Int(x.lanes)
        if x.scalar.byteCount == y.scalar.byteCount {
            // Whole numbers of 32 bits and fractions look the same already.
            if x.scalar.byteCount >= 4 || x.scalar == y.scalar { return a }
            var out = a
            for k in 0..<n { out[k] = make(.open, make(.close, a[k], k: x.scalar), k: y.scalar) }
            return out
        }
        var words: [Int32] = []
        switch x.scalar.byteCount {
        case 8: for k in 0..<n { words += [make(.lower, a[k]), make(.upper, a[k])] }
        case 4: for k in 0..<n { words.append(a[k]) }
        case let size:
            let each = 4 / size
            for w in 0..<max(n / each, 1) {
                var word = make(.close, a[w * each], k: x.scalar)
                for k in 1..<each where w * each + k < n { word = make(.joined, word, make(.close, a[w * each + k], k: x.scalar), x: Int32(8 * size * k)) }
                words.append(word)
            }
        }
        var out = SIMD4<Int32>(repeating: -1)
        for k in 0..<Int(y.lanes) {
            switch y.scalar.byteCount {
            case 8: out[k] = make(.widen, words[2 * k], words[2 * k + 1], n: 2)
            case 4: out[k] = words[k]
            case let size: out[k] = make(.open, make(.part, words[k * size / 4], x: Int32(8 * size * (k % (4 / size))), y: Int32(8 * size)), k: y.scalar)
            }
        }
        return out
    }
}

// MARK: - Functions

extension Translation {
    private mutating func call(_ i: Instruction, _ n: Int) throws(GPUError) {
        let t = i.type, of = type(i.a), s = of.scalar, f = i.function
        switch f {
        case .dfdx, .dfdy, .fwidth, .inPicture, .asDrawn: throw missing("a picture")
        case .matrixLoad, .matrixStore, .matrixFill, .matrixMultiply, .matrixMultiplyAdd, .matrixOfLanes, .lanesOfMatrix: matrix(i, n); return
        case .any, .all:
            let a = all(i.a)
            var x = a[0]
            for k in 1..<max(Int(of.lanes), 1) { x = make(f == .any ? .or : .and, x, a[k]) }
            registers[n].x = x
            return
        case .dot:
            let a = all(i.a), b = all(i.b)
            var x = make(s.isFloat ? .multiply : .times, a[0], b[0])
            for k in 1..<Int(of.lanes) { x = s.isFloat ? make(.multiplyAdd, a[k], b[k], x) : make(.plus, x, make(.times, a[k], b[k])) }
            registers[n].x = s.isFloat ? shorter(x, s) : fit(x, s)
            return
        case .pack:
            let p = Packing(rawValue: i.x) ?? .unorm4x8, a = all(i.a)
            registers[n].x = pack(a, i)
            if p == .e2m1x8 { registers[n].x = make(.joined, registers[n].x, pack(all(i.b), i), x: 16) }
            return
        case .unpack:
            let a = one(i.a)
            for k in 0..<Int(t.lanes) {
                registers[n][k] = new()
                add(Step(what: .packing, k: t.scalar, d: registers[n][k], a: a, x: i.x, y: -1, z: Int32(k) + (i.y == 1 && i.x == Packing.e2m1x8.rawValue ? 4 : 0)))
                registers[n][k] = shorter(registers[n][k], t.scalar)
            }
            return
        default: break
        }
        let a = all(i.a), b = all(i.b), c = all(i.c)
        for k in 0..<max(Int(t.lanes), 1) {
            /// The others may have one number for all lanes.
            func second(_ r: SIMD4<Int32>, _ ref: Ref) -> Int32 { ref == .none ? -1 : type(ref).lanes == 1 ? r.x : r[k] }
            let x = function(f, a[type(i.a).lanes == 1 ? 0 : k], second(b, i.b), second(c, i.c), s, t, n: k, i)
            registers[n][k] = t.scalar.isFloat && !f.onlyChooses ? shorter(x, t.scalar) : x
        }
        if f.writesAside {
            // The other result goes where the second operand points to.
            var others = SIMD4<Int32>(repeating: -1)
            for k in 0..<Int(t.lanes) { others[k] = f == .sincos ? make(.function, a[k], x: Int32(Function.cos.rawValue)) : make(.function, a[k], k: .int32, x: Int32(Function.frexp.rawValue)) }
            store(others, type(i.b).pointee, at: location(i.b))
        }
    }
    private mutating func pack(_ a: SIMD4<Int32>, _ i: Instruction) -> Int32 {
        let d = new()
        add(Step(what: .packing, k: type(i.a).scalar, n: type(i.a).lanes, d: d, a: a[0], b: a[1], c: a[2], e: a[3], x: i.x, y: max(i.y, 0)))
        return d
    }

    /// One number of what a function gives.
    private mutating func function(_ f: Function, _ a: Int32, _ b: Int32, _ c: Int32, _ s: Scalar, _ t: ValueType, n: Int, _ i: Instruction) -> Int32 {
        if f.isOfMany {
            let x = make(.together, a, b, c, k: s, x: Int32(f.rawValue), y: t.scalar == .bool ? 1 : 0)
            return t.scalar.byteCount == 8 ? make(.widen, x, k: .uint32, n: 2) : x
        }
        if s.byteCount == 8 { return make(.wide, a, b, c, k: s, x: 256 + Int32(f.rawValue), n: t.scalar.byteCount == 8 ? 2 : 1) }
        let isSigned = s.isSigned, least: Do = s.isFloat ? .least : isSigned ? .leastSigned : .leastUnsigned, most: Do = s.isFloat ? .most : isSigned ? .mostSigned : .mostUnsigned
        switch f {
        case .min: return make(least, a, b)
        case .max: return make(most, a, b)
        case .clamp: return make(least, make(most, a, b), c)
        case .min3: return make(least, make(least, a, b), c)
        case .max3: return make(most, make(most, a, b), c)
        case .median3: return make(most, make(least, a, b), make(least, make(most, a, b), c))
        case .abs: return s.isFloat ? make(.magnitude, a) : make(.mostSigned, a, make(.minus, fill(0 as UInt32), a))
        case .absDifference: return fit(make(.minus, make(most, a, b), make(least, a, b)), t.scalar)
        case .saturate: return make(.least, make(.most, a, fill(0 as Float)), fill(1 as Float))
        case .sqrt: return make(.root, a)
        case .rsqrt: return make(.divide, fill(1 as Float), make(.root, a))
        case .floor: return make(.floor, a)
        case .ceil: return make(.ceiling, a)
        case .rint: return make(.nearest, a)
        case .trunc: return make(.whole, a)
        // Never 1, even if what is missing is too little to be told.
        case .fract: return make(.least, make(.subtract, a, make(.floor, a)), fill(Float(1).nextDown))
        case .fma: return make(.multiplyAdd, a, b, c)
        case .mix: return make(.multiplyAdd, make(.subtract, b, a), c, a)
        case .sincos: return make(.function, a, x: Int32(Function.sin.rawValue))
        case .frexp: return make(.function, a, k: .float, x: Int32(f.rawValue))
        default:
            let d = make(.function, a, b, c, k: s, x: Int32(f.rawValue))
            return s.isInteger && !i.type.scalar.isFloat ? fit(d, i.type.scalar) : d
        }
    }

    private mutating func matrix(_ i: Instruction, _ n: Int) {
        let f = i.function
        /// `y` is 1 if rows are columns; the operand or `x` says how many numbers are from one row to the next.
        func memory(_ p: Ref, _ k: Scalar, _ t: inout Translation) -> Step {
            let l = t.location(p)
            return Step(what: .matrix, k: k, b: l.pointer < 0 ? l.wide : t.pointer(l))
        }
        let t = i.type
        if f == .matrixStore || f == .matrixLoad {
            let isLoad = f == .matrixLoad
            var s = memory(isLoad ? i.a : i.b, isLoad ? t.scalar : type(i.a).scalar, &self)
            if isLoad { s.d = new(2); registers[n].x = s.d } else { s.a = one(i.a) }
            s.n = isLoad ? 2 : 0; s.c = one(i.c); s.x = Int32(f.rawValue); s.y = i.y; s.z = i.x
            add(s)
            return
        }
        if f == .lanesOfMatrix {
            let d = new(2)
            add(Step(what: .matrix, n: 2, d: d, a: one(i.a), x: Int32(f.rawValue)))
            registers[n] = [d, d + 1, -1, -1]
            return
        }
        let a = all(i.a), b = f == .matrixOfLanes ? a[1] : one(i.b)
        registers[n].x = make(.matrix, a[0], b, one(i.c), x: Int32(f.rawValue), n: 2)
    }
}
extension Function {
    /// Whether the result is one of the operands, maybe with another sign, and has as few bits as they have.
    fileprivate var onlyChooses: Bool {
        switch self {
        case .min, .max, .clamp, .min3, .max3, .median3, .abs, .saturate, .floor, .ceil, .rint, .trunc, .round, .sign: true
        default: isOfMany && ![.simdSum, .simdProduct, .simdPrefixSum, .simdPrefixSumInclusive, .simdPrefixProduct, .simdPrefixProductInclusive, .quadSum, .quadProduct, .quadPrefixSum, .quadPrefixSumInclusive, .quadPrefixProduct, .quadPrefixProductInclusive].contains(self)
        }
    }
}
