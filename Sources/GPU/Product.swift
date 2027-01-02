// GPU/Product.swift
// Products of matrices that lie in memory, for devices that know a better way for them than a shader.

public import ShaderIR
public import Shaders

/// Matrices in memory, and how their numbers are written there: as numbers of 32 or 16 bits, or with a few bits, where each group of them has a scale and an offset.
public struct GPUMatrices: Sendable {
    /// The type of the numbers, or else that of the scales and the offsets.
    public let type: Scalar
    /// How many bits a number has, and how many of a row share a scale and an offset. Without groups the numbers are written as they are.
    public let bits: Int, group: Int?
    /// The numbers, or the words that have them, with the first one in the lowest bits. Each row begins `stride` of them after the one before.
    public let numbers: GPUArray<UInt8>, stride: Int
    public let scales: GPUArray<UInt8>, offsets: GPUArray<UInt8>, groupStride: Int
    /// How many numbers there are from one matrix to the next. Zero if it is always the same.
    public var matrixStride: Int
    /// For how many products one after the other each matrix is.
    public var uses = 1
    /// Whether its rows are the columns of what is multiplied. Weights usually are kept that way.
    public var isTurned = false

    /// Numbers as they are.
    public init<T: HostFraction>(_ numbers: GPUArray<T>, stride: Int, matrixStride: Int = 0) {
        type = T.shaderType.scalar; bits = 8 * MemoryLayout<T>.size; group = nil
        self.numbers = numbers.bound(to: UInt8.self); self.stride = stride; self.matrixStride = matrixStride
        scales = self.numbers; offsets = self.numbers; groupStride = 0
    }
    /// One matrix of numbers with a few bits.
    public init<T: HostFraction>(words: GPUArray<UInt32>, stride: Int, scales: GPUArray<T>, offsets: GPUArray<T>, groupStride: Int, bits: Int, group: Int) {
        type = T.shaderType.scalar; self.bits = bits; self.group = group
        numbers = words.bound(to: UInt8.self); self.stride = stride; matrixStride = 0
        self.scales = scales.bound(to: UInt8.self); self.offsets = offsets.bound(to: UInt8.self); self.groupStride = groupStride
    }
    /// Whether these are plain rows of `Float`.
    public var areFloats: Bool { type == .float && group == nil && !isTurned && uses == 1 }

    /// The product as a shader, for each way in which the second matrix may be written. A device that knows a better way compares with them.
    public static let shaders: [(type: Scalar, isPacked: Bool, isTurned: Bool, shader: Shader)] = [false, true].flatMap { isPacked in
        [false, true].flatMap { isTurned in [(.float, isPacked, isTurned, shader(Float.self, isPacked, isTurned)), (.half, isPacked, isTurned, shader(Float16.self, isPacked, isTurned)), (.bfloat, isPacked, isTurned, shader(BFloat16.self, isPacked, isTurned))] }
    }
    private static func shader<T: HostFraction>(_ type: T.Type, _ isPacked: Bool, _ isTurned: Bool) -> Shader {
        .kernel("product") { t in
            let a = t.reads(float.self), c = t.shares(float.self), i = t.position
            /// Gets the place among the numbers of its matrices, and among the groups.
            let number: (_ row: uint, _ column: uint, _ matrix: uint, _ apart: uint4, _ next: uint, _ form: uint3) -> float
            if isPacked {
                let words = t.reads(uint.self), scales = t.reads(Value<T>.self), offsets = t.reads(Value<T>.self)
                number = { row, column, _, apart, _, form in
                    let perWord = 32 / form.y, n = (words[row * apart.z + column / perWord] >> (column % perWord * form.y)) & ((uint(1) << form.y) - 1), g = row * apart.w + column / form.z
                    return float(n) * float(scales[g]) + float(offsets[g])
                }
            } else {
                let b = t.reads(Value<T>.self)
                number = { row, column, matrix, apart, next, form in float(b[matrix / form.x * next + row * apart.z + column]) }
            }
            let inner = t.value(uint.self), apart = t.value(uint4.self), next = t.value(uint3.self), form = t.value(uint3.self)
            @Local var sum = float()
            For(0..<inner) { k in sum = sum + a[i.z * next.x + i.y * apart.x + k] * number(isTurned ? i.x : k, isTurned ? k : i.x, i.z, apart, next.z, form) }
            c[i.z * next.y + i.y * apart.y + i.x] = sum
        }
    }
}
extension GPUWork {
    /// Multiplies matrices that lie in memory: the first ones and the result have plain rows of `Float`, and the second ones whatever they have.
    ///
    ///     if work.commands.hasProducts { try work.multiply(x, weights, into: y, rows: m, inner: k, columns: n) }
    ///
    /// The job is a plain shader, a loop for each number of the result, and every device can do it. But no GPU would be proud of it: what is good for one is a matter of its caches and registers, and
    /// `swift-tensors` writes such shaders. A processor may have a unit for just this, though, and takes it when it meets this shader. ``GPUCommands/hasProducts`` says so.
    public mutating func multiply(_ a: GPUMatrices, _ b: GPUMatrices, into c: GPUMatrices, rows: Int, inner: Int, columns: Int, matrices: Int = 1) throws(GPUError) {
        guard a.areFloats, c.areFloats, b.uses > 0 else { throw .badArguments("The first matrices and the result have plain rows of Float.") }
        if rows == 0 || columns == 0 || matrices == 0 { return }
        guard let shader = GPUMatrices.shaders.first(where: { $0.type == b.type && $0.isPacked == (b.group != nil) && $0.isTurned == b.isTurned })?.shader else { throw .unavailable }
        try run(commands.kernel(of: shader), count: .exactly(SIMD3(columns, rows, matrices))) { t in
            func reads(_ x: GPUArray<UInt8>, _ type: Scalar) { switch type { case .uint32: t.reads(x.bound(to: UInt32.self)); case .float: t.reads(x.bound(to: Float.self)); case .half: t.reads(x.bound(to: Float16.self)); default: t.reads(x.bound(to: BFloat16.self)) } }
            t.reads(a.numbers.bound(to: Float.self)); t.writes(c.numbers.bound(to: Float.self))
            reads(b.numbers, b.group == nil ? b.type : .uint32)
            if b.group != nil { reads(b.scales, b.type); reads(b.offsets, b.type) }
            t.value(UInt32(truncatingIfNeeded: inner)); t.value(SIMD4<UInt32>(truncatingIfNeeded: SIMD4(a.stride, c.stride, b.stride, b.groupStride)))
            t.value(SIMD3<UInt32>(truncatingIfNeeded: SIMD3(a.matrixStride, c.matrixStride, b.matrixStride))); t.value(SIMD3<UInt32>(truncatingIfNeeded: SIMD3(b.uses, b.bits, b.group ?? 1)))
        }
    }
}
