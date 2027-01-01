// Arrays with several indices.

#if canImport(Metal)
import GPU
import GPUMetal
import GPUTensors
import ShaderDialect
import ShaderTensors
import Shaders
import Testing

@Kernel struct Turned {
    let from: Tensor<Float, 2>, to: OwnTensor<Float, 2>, add: float
    func body(_ t: KernelInputs) { to[t.own] = from[t.index, t.position.y] + add }
}
@Kernel struct Sums {
    let from: Tensor<Int16, 3>, to: MutableTensor<Int32, 1>
    @OnGPU func body(_ t: KernelInputs) {
        var all = int(0)
        for i in 0..<from.shape[1] { for j in 0..<from.shape[2] { all += int(from[t.index, i, j]) } }
        to[t.index] = all
    }
}

@Suite("Tensors") struct TensorTests {
    @Test("Parts of a tensor need no copy") func parts() {
        let a = GPUArray<Float>(id: 1, pointer: GPUPointer(rawValue: 1000), count: 30), t = GPUTensor(a, shape: [2, 3, 4])
        #expect(t.count == 24 && t.array.count == 24 && t.strides[0] == 12 && t.strides[1] == 4 && t.strides[2] == 1)
        let m = t[1]
        #expect(m.array.byteOffset == 48 && m.shape[0] == 3 && m.strides[0] == 4 && m.isWhole)
        let p = m.part(1, 1..<3).part(0, 1..<3)
        #expect(p.array.byteOffset == 48 + 20 && p.array.count == 6 && p.count == 4 && !p.isWhole)
        #expect(m[2].array.byteOffset == 48 + 32 && m.part(0, 1..<1).array.count == 0)
        let flat: GPUTensor<Float, 2> = t.shaped([6, 4])
        #expect(flat.strides[0] == 4)
        let n = flat.times
        if case .exactly(let n) = n { #expect(n == [4, 6, 1]) } else { Issue.record("it is known") }
    }
    @Test("Matrices, turned") func turned() async throws {
        let gpu = try MetalDevice(), turned = try gpu.makeKernel(Turned.self), numbers = (0..<12).map { Float($0) }
        let a = try gpu.makeTensor(numbers, [3, 4]), b = try gpu.makeTensor(of: Float.self, [4, 3])
        try await gpu.run(turned(count: b, from: a, to: b, add: 1))
        #expect(try gpu.values(of: b.array) == [1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12])
        // A part of it, into a part.
        try await gpu.run(turned(count: SIMD2(2, 2), from: a.part(0, 1..<3).part(1, 2..<4), to: b.part(0, 2..<4).part(1, 0..<2), add: 100))
        #expect(try gpu.values(of: b.array) == [1, 5, 9, 2, 6, 10, 106, 110, 11, 107, 111, 12])
        #expect(throws: GPUError.self) { try gpu.makeTensor(numbers, [5, 5]) }
    }
    @Test("Tensors with an owner") func owned() async throws {
        let gpu = try MetalDevice(), turned = try gpu.makeKernel(Turned.self), sums = try gpu.makeKernel(Sums.self), numbers = (0..<12).map { Float($0) }
        let a = GPUUniqueTensor(try gpu.makeTensor(numbers, [3, 4]), of: gpu)
        var b = try GPUUniqueTensor<Float, 2, _>([4, 3], on: gpu), c = try GPUUniqueTensor<Float, 2, _>([3, 4], on: gpu)
        try await gpu.perform { work throws(GPUError) in
            try work.run(turned(count: b.tensor, from: a, to: &b, add: 1))
            try work.run(turned(count: c.tensor, from: b, to: &c, add: 1))
        }
        #expect(try c.values() == numbers.map { $0 + 2 })
        try await gpu.perform { work throws(GPUError) in
            try work.run(count: b.tensor) { t in let from = t.reads(c), to = t.writes(&b); to[t.own] = from[t.index, t.position.y] * 10 }
        }
        #expect(try b.values() == [20, 60, 100, 30, 70, 110, 40, 80, 120, 50, 90, 130])
        let s = try gpu.makeTensor((0..<24).map { Int16($0) }, [2, 3, 4]), out = try gpu.makeTensor(of: Int32.self, [2])
        try await gpu.run(sums(count: 2, from: s, to: out))
        #expect(try gpu.values(of: out.array) == [66, 210])
    }
}
#endif
