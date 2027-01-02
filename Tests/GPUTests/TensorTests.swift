import Foundation
import IOSurface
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
        // Two that take turns: what one step has made is where the next one begins.
        var now = try GPUUniqueTensor<Float, 2, _>(gpu.makeTensor([Float](repeating: 0, count: 9), [3, 3]), of: gpu), next = try GPUUniqueTensor<Float, 2, _>([3, 3], on: gpu)
        try await gpu.perform { work throws(GPUError) in
            for _ in 0..<5 { try work.run(turned(count: next.tensor, from: now, to: &next, add: 1)); swap(&now, &next) }
        }
        #expect(try now.values() == [Float](repeating: 5, count: 9))
        let s = try gpu.makeTensor((0..<24).map { Int16($0) }, [2, 3, 4]), out = try gpu.makeTensor(of: Int32.self, [2])
        try await gpu.run(sums(count: 2, from: s, to: out))
        #expect(try gpu.values(of: out.array) == [66, 210])
    }
}
#endif

@Suite struct SharingTests {
    let gpu: MetalDevice
    init() throws { gpu = try MetalDevice(reportsMistakes: true) }
    /// Adds up rows of numbers.
    static func sums(_ x: GPUTensor<UInt8, 2>, _ y: GPUTensor<UInt32, 1>) -> (inout GPUWork<MetalCommands>) throws(GPUError) -> Void {
        { work throws(GPUError) in
            try work.run(count: x.shape[0], group: 1) { t in
                let x = t.reads(x), y = t.shares(y), row = t.index
                @Local var sum = uint()
                For(0..<x.shape[1]) { sum += uint(x[row, $0]) }
                y[row] = sum
            }
        }
    }
    @Test("A file is an array") func files() async throws {
        let path = NSTemporaryDirectory() + "swift-gpu-\(UInt64.random(in: 0...UInt64.max))", numbers = (0..<70_000).map { UInt8(truncatingIfNeeded: $0 * 7) }
        try Data(numbers).write(to: URL(filePath: path))
        defer { try? FileManager.default.removeItem(atPath: path) }
        let file = try gpu.makeArray(mapping: path), sums = try gpu.makeTensor(of: UInt32.self, [7])
        #expect(file.count == 70_000)
        try await gpu.perform(Self.sums(GPUTensor(file, shape: [7, 10_000]), sums))
        #expect(try gpu.values(of: sums.array) == (0..<7).map { r in numbers[(r * 10_000)..<((r + 1) * 10_000)].reduce(0) { $0 + UInt32($1) } })
        #expect(try gpu.withContents(of: file) { $0[69_999] } == numbers[69_999])
        // What was lent isn't used for anything else.
        gpu.release(file)
        let next = try gpu.makeArray(of: UInt8.self, count: 81_920)
        try gpu.write([UInt8](repeating: 1, count: 81_920), to: next)
        #expect(throws: GPUError.self) { try gpu.makeArray(mapping: path + "-no") }
    }
    @Test("A surface is an array") func surfaces() async throws {
        let (width, height) = (33, 5)
        let surface = try #require(IOSurface(properties: [.width: width, .height: height, .bytesPerElement: 1, .pixelFormat: 0x4C303038 as UInt32]))
        surface.lock(options: [], seed: nil)
        for y in 0..<height { for x in 0..<width { unsafe surface.baseAddress.storeBytes(of: UInt8(x + y), toByteOffset: y * surface.bytesPerRow + x, as: UInt8.self) } }
        surface.unlock(options: [], seed: nil)
        let (bytes, row) = try gpu.makeArray(sharing: surface), sums = try gpu.makeTensor(of: UInt32.self, [height]), picture = GPUTensor(bytes, shape: [height, width], strides: [row, 1])
        #expect(row == surface.bytesPerRow && row >= width)
        try await gpu.perform(Self.sums(picture, sums))
        #expect(try gpu.values(of: sums.array) == (0..<height).map { y in UInt32((0..<width).reduce(0) { $0 + $1 + y }) })
        // The other way: what a job writes is in the surface.
        try await gpu.perform { work throws(GPUError) in try work.run(count: picture) { t in let y = t.writes(picture); y[t.own] = uchar(t.position.x * 2 + t.position.y) } }
        #expect(unsafe surface.baseAddress.load(fromByteOffset: 4 * row + 32, as: UInt8.self) == 68)
    }
}
