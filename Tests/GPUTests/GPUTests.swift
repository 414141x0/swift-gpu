import GPU
import Testing
#if canImport(Metal)
import GPUMetal
#endif

@Suite("Arguments")
struct ArgumentTests {
    @Test("Members are laid out like those of a struct")
    func layout() {
        var a = GPUArguments()
        a.append(UInt32(0x0403_0201)); a.append(GPUAddress(rawValue: 5)); a.append(Float(1)); a.append(SIMD2<Float>(2, 3)); a.append(SIMD4<Float>(4, 5, 6, 7))
        #expect(a.bytes.count == 48)
        #expect(Array(a.bytes[0..<9]) == [1, 2, 3, 4, 0, 0, 0, 0, 5])
        #expect(Array(a.bytes[16..<32]) == [0, 0, 128, 63, 0, 0, 0, 0, 0, 0, 0, 64, 0, 0, 64, 64])
    }
}

/// Keeps books on what is made and released.
private struct Ledger: GPUDevice {
    var alive: Set<UInt32> = [], made: UInt32 = 0, written: [Int] = []
    var lastDuration: Double { 0 }
    mutating func makeBuffer(byteCount: Int) -> GPUBuffer { made += 1; alive.insert(made); return GPUBuffer(id: made, address: GPUAddress(rawValue: UInt64(made) << 32), byteCount: byteCount) }
    mutating func write(_ bytes: RawSpan, to buffer: GPUBuffer, at offset: Int) throws(GPUError) {
        guard alive.contains(buffer.id), offset + bytes.byteCount <= buffer.byteCount else { throw .badHandle }
        written.append(offset)
    }
    mutating func release(_ buffer: GPUBuffer) { alive.remove(buffer.id) }
    func makeTexture(width: Int, height: Int, format: GPUPixelFormat) throws(GPUError) -> GPUTexture { throw .unavailable }
    func read(_ buffer: GPUBuffer, at offset: Int, into bytes: inout MutableRawSpan) throws(GPUError) { throw .unavailable }
    func write(_ pixels: RawSpan, bytesPerRow: Int, to texture: GPUTexture, x: Int, y: Int, width: Int, height: Int) throws(GPUError) { throw .unavailable }
    func pixels(of texture: GPUTexture) throws(GPUError) -> [UInt8] { throw .unavailable }
    func address(of texture: GPUTexture) throws(GPUError) -> GPUAddress { throw .unavailable }
    func release(_ texture: GPUTexture) {}
    func makePipeline(_ descriptor: GPUPipelineDescriptor) throws(GPUError) -> GPUPipeline { throw .unavailable }
    func makeKernel(source: String, function: String) throws(GPUError) -> GPUKernel { throw .unavailable }
    func submit(_ passes: [GPUPass]) throws(GPUError) -> GPUTicket { throw .unavailable }
    func submit(_ jobs: [GPUJob]) throws(GPUError) -> GPUTicket { throw .unavailable }
    func wait(for ticket: GPUTicket) throws(GPUError) { throw .unavailable }
}

@Suite("Memory")
struct MemoryTests {
    @Test("An arena goes on in the same buffer while there is room")
    func arena() throws {
        var device = Ledger(), arena = GPUArena(chunk: 64)
        let small = [UInt8](repeating: 1, count: 20), large = [UInt8](repeating: 1, count: 100)
        let a = try arena.append(small.span.bytes, with: &device), b = try arena.append(small.span.bytes, with: &device), c = try arena.append(large.span.bytes, with: &device)
        #expect(b == a + 32)
        #expect(c.rawValue == 2 << 32)
        #expect(arena.byteCount == 176 && device.alive.count == 2)
        #expect(arena.takeAll().count == 2 && arena.byteCount == 0)
    }

    @Test("Buffers are released only when no frame can be reading them")
    func frames() throws {
        var device = Ledger(), frames = GPUFrameBuffer(framesInFlight: 3)
        let bytes = [UInt8](repeating: 1, count: 100), old = device.makeBuffer(byteCount: 16)
        let first = try frames.next(bytes.span.bytes, with: &device)
        frames.retire(old)
        for _ in 0..<2 { #expect(try frames.next(bytes.span.bytes, with: &device) != first) }
        #expect(device.alive.contains(old.id))
        #expect(try frames.next(bytes.span.bytes, with: &device) == first)
        _ = try frames.next(bytes.span.bytes, with: &device)
        #expect(!device.alive.contains(old.id) && device.alive.count == 3)
    }
}

#if canImport(Metal)
@Suite("Metal")
struct MetalTests {
    static let source = """
    #include <metal_stdlib>
    using namespace metal;
    struct Arguments { const device float4* corners; float4 color; texture2d<float> picture; };
    struct Corner { float4 position [[position]]; };
    vertex Corner corner(uint v [[vertex_id]], constant Arguments& a [[buffer(0)]]) { return { a.corners[v] }; }
    fragment float4 color(Corner c [[stage_in]], constant Arguments& a [[buffer(0)]]) { return a.color * a.picture.read(uint2(c.position.xy)).r; }
    """

    @Test("Draws what buffers and textures say")
    func draw() throws {
        guard var gpu = try? MetalDevice() else { return }
        let pipeline = try gpu.makePipeline(GPUPipelineDescriptor(source: Self.source, vertex: "corner", fragment: "color", target: .rgba8))
        let picture = try gpu.makeTexture(width: 4, height: 2, format: .r8), target = try gpu.makeTexture(width: 4, height: 2, format: .rgba8)
        let light: [UInt8] = [255, 0, 255, 0, 0, 255, 0, 255]
        try gpu.write(light.span, bytesPerRow: 4, to: picture, x: 0, y: 0, width: 4, height: 2)
        let corners: [SIMD4<Float>] = [[-1, -1, 0, 1], [1, -1, 0, 1], [-1, 1, 0, 1], [1, 1, 0, 1]]
        let buffer = try gpu.makeBuffer(byteCount: 64)
        try gpu.write(corners.span.bytes, to: buffer)
        var a = GPUArguments()
        a.append(buffer.address); a.append(SIMD4<Float>(1, 0, 0, 1)); a.append(try gpu.address(of: picture)); a.align(to: 16)
        let pixels = try gpu.render([GPUDraw(pipeline, instanceCount: 1, arguments: a, buffers: [buffer], textures: [picture])], to: target, clearColor: [0, 0, 1, 1])
        for i in 0..<8 { #expect(Array(pixels[i * 4..<i * 4 + 4]) == [light[i], 0, 255 - (light[i] == 255 ? 255 : 0), 255]) }
        #expect(gpu.lastDuration > 0)
    }

    @Test("Computes one after the other")
    func compute() throws {
        guard var gpu = try? MetalDevice() else { return }
        let kernel = try gpu.makeKernel(source: """
            #include <metal_stdlib>
            using namespace metal;
            struct Arguments { const device float* from; device float* to; float factor; };
            kernel void scale(uint3 at [[thread_position_in_grid]], constant Arguments& a [[buffer(0)]]) { a.to[at.x] = a.from[at.x] * a.factor + 1; }
            """, function: "scale")
        let count = 100_003, from = try gpu.makeBuffer(byteCount: count * 4), to = try gpu.makeBuffer(byteCount: count * 4)
        let numbers = (0..<count).map(Float.init)
        try gpu.write(numbers.span.bytes, to: from)
        func job(_ a: GPUBuffer, _ b: GPUBuffer, _ factor: Float) -> GPUJob {
            var x = GPUArguments()
            x.append(a.address); x.append(b.address); x.append(factor); x.align(to: 8)
            return GPUJob(kernel, count: count, arguments: x, buffers: [a, b])
        }
        try gpu.wait(for: gpu.submit([job(from, to, 2), job(to, from, 0.5)]))
        #expect(try gpu.values(of: from, count: count, repeating: Float(0)) == numbers.map { ($0 * 2 + 1) * 0.5 + 1 })
        #expect(throws: GPUError.badHandle) { try gpu.values(of: from, count: count + 1, repeating: Float(0)) }
    }

    @Test("Refuses what is wrong")
    func mistakes() throws {
        guard var gpu = try? MetalDevice() else { return }
        let buffer = try gpu.makeBuffer(byteCount: 16), bytes = [UInt8](repeating: 0, count: 17), texture = try gpu.makeTexture(width: 2, height: 2, format: .r8)
        #expect(throws: GPUError.badHandle) { try gpu.write(bytes.span.bytes, to: buffer) }
        #expect(throws: GPUError.badHandle) { try gpu.write(bytes.span, bytesPerRow: 2, to: texture, x: 1, y: 0, width: 2, height: 2) }
        #expect(throws: GPUError.badShader) { try gpu.makePipeline(GPUPipelineDescriptor(source: Self.source, vertex: "corner", fragment: "nothing")) }
        gpu.release(texture)
        #expect(throws: GPUError.badHandle) { try gpu.address(of: texture) }
        #expect(try gpu.makeTexture(width: 1, height: 1, format: .r8) == texture)
    }
}
#endif
