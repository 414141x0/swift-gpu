// GPUOnCPU/Tape.swift
// What a program becomes before processors do it: steps that each do one thing with 32 threads at once.

import ShaderIR

enum Do: UInt8 {
    // Where to go next. `x` and `y` are blocks; of `choose` they say where in `Tape.choices` the numbers are, and how many.
    case jump, branch, choose, leave, barrier
    /// The register `a`. `blend` only changes what belongs to threads that are here.
    case copy, blend
    /// `x` in all lanes, or `x` and `y` as 64 bits.
    case fill, fillWide
    /// What a thread is told: `x` is a `Told`.
    case told
    // Fractions.
    case add, subtract, multiply, divide, multiplyAdd, multiplySubtract, subtractProduct
    case least, most, magnitude, root, floor, ceiling, nearest, whole
    case less, lessEqual, equal, notEqual
    // Whole numbers, and bits.
    case plus, minus, times, and, or, xor, up, downUnsigned, downSigned
    case lessUnsigned, lessEqualUnsigned, lessSigned, lessEqualSigned, same, other
    case leastUnsigned, mostUnsigned, leastSigned, mostSigned
    /// `a` times `x`, plus `b` if there is one.
    case scale
    /// `a` where `c` is so, else `b`.
    case select
    // From one type to another.
    case fromUnsigned, fromSigned, toUnsigned, toSigned
    /// Cuts a number to what fits into the type `k`.
    case fit
    /// What is in memory of a type `k` as what is in a register, and back.
    case open, close
    /// `a` with `b`, `x` bits further up, and `y` bits of `a` from bit `x` on.
    case joined, part
    // Memory. The place is the pointer `x` of the tape, or the one in `b`; then `a` times `y`, `z` and, for each lane, `w` bytes. `n` numbers of type `k`.
    case load, store, atomic, fence
    /// Keeps a pointer that is at `z` behind the pointer `x` as pointer `y`.
    case loadPointer
    /// The pointer that `load` would use, in two registers.
    case place
    // What takes longer, and has a file of its own. `x` is the `Function`.
    case function, packing, together, matrix
    /// Sums of products: `y` of the first one is the place of its form in `Tape.forms`.
    case addProduct, placeOfSum
    /// 64 bits: `x` is an `Op`, or a `Function` from 256 on. `k` is the type of what it takes.
    case wide
    /// Two registers of the lower and the upper halves, and back. `b` may not be there: then it is 0, or the sign of `a` if `k` has one.
    case widen, lower, upper
    /// Writes a line for the host.
    case note
}

struct Step {
    var what: Do, k = Scalar.float
    /// How many numbers each thread has in this, which are in registers that follow each other if it makes them.
    var n: UInt8 = 1
    /// What it makes, and what it takes. Those that aren't there are −1.
    var d: Int32 = -1, a: Int32 = -1, b: Int32 = -1, c: Int32 = -1, e: Int32 = -1, f: Int32 = -1, g: Int32 = -1
    var x: Int32 = 0, y: Int32 = 0, z: Int32 = 0, w: Int32 = 0

    /// How many registers it writes.
    var made: Int {
        switch what {
        case .load: k.byteCount == 8 ? Int(n) * 2 : Int(n)
        case .fillWide, .place, .widen: 2
        case .wide, .matrix, .placeOfSum: Int(n)
        default: d < 0 ? 0 : 1
        }
    }
}

/// What a thread knows about itself.
enum Told: Int32 {
    case positionX, positionY, positionZ, groupX, groupY, groupZ, indexInGroup, indexOfSIMD, lane, quad, quadLane
    /// What all threads are told alike.
    case sizeX, sizeY, sizeZ, groupSize, groupsX, groupsY, groupsZ, countOfSIMD, one, zero, width, own
    var isCommon: Bool { rawValue >= Told.sizeX.rawValue }
}

struct Tape: Sendable {
    /// What is done once before all else, and then what each thread does.
    var before: [Step] = [], steps: [Step] = []
    /// Where each block begins.
    var blocks: [Int32] = []
    /// The numbers and blocks of each choice, the block for all others first.
    var choices: [Int32] = []
    var registers = 0
    /// Where things are that all threads share. The first three are known before anything is done.
    var pointers = Pointer.firstLoaded
    enum Pointer { static let arguments: Int32 = 0, thread: Int32 = 1, group: Int32 = 2, tables: Int32 = 3, report: Int32 = 4, firstLoaded = 5 }
    /// How many bytes each thread and each group have for themselves.
    var threadBytes = 0, groupBytes = 0
    /// Numbers that the program brings along.
    var tables: [UInt8] = []
    var forms: [SumForm] = []
    var texts: [String] = [], name = ""
    /// Operands of notes: type and registers.
    var notes: [(ValueType, Int32)] = []
    /// How many threads are in a group, if the program counts on it.
    var group = 0
    /// Whether threads of a group wait for each other.
    var waits = false
}
