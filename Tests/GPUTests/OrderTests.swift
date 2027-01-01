@testable import GPU
import Testing

/// Takes down who waits for whom.
struct Recorder: GPUCommands {
    struct Drawing: GPUDrawing {
        func draw(_ draw: borrowing GPUDraw) {}
        func clip(x: Int, y: Int, width: Int, height: Int) {}
        func viewport(x: Float, y: Float, width: Float, height: Float) {}
    }
    var all = ""
    mutating func run(_ kernel: GPUKernel, count: GPUCount, _ arguments: borrowing GPUArguments) { all += "\(kernel.id)" }
    mutating func barrier() { all += "|" }
    mutating func concurrently(_ body: (inout Recorder) throws(GPUError) -> Void) throws(GPUError) { try body(&self) }
    mutating func draw(into targets: GPUTargets, _ body: (inout Drawing) throws(GPUError) -> Void) throws(GPUError) { all += "d"; var d = Drawing(); try body(&d) }
    mutating func copy(_ from: GPUArray<UInt8>, to: GPUArray<UInt8>) {}
    mutating func copy(_ from: GPUArray<UInt8>, bytesPerRow: Int, to texture: GPUTexture, level: Int, layer: Int) {}
    mutating func copy(_ texture: GPUTexture, level: Int, layer: Int, to: GPUArray<UInt8>, bytesPerRow: Int) {}
    mutating func makeLevels(of texture: GPUTexture) {}
}

@Suite("Order")
struct OrderTests {
    static func array(_ id: UInt32) -> GPUArray<Float> { GPUArray(id: id, pointer: GPUPointer(rawValue: UInt64(id) << 20), count: 100) }
    let a = array(1), b = array(2), c = array(3), picture = GPUTexture(id: 1, address: 5)

    func order(_ record: (inout GPUWork<Recorder>) throws(GPUError) -> Void) throws -> String {
        var work = GPUWork(Recorder())
        try record(&work)
        return work.commands.all
    }
    func job(_ id: UInt32) -> GPUKernel { GPUKernel(id: id) }

    @Test("Only those wait that have to")
    func waits() throws {
        #expect(try order { w throws(GPUError) in
            try w.run(job(1), count: 1) { $0.reads(a); $0.writes(b) }
            try w.run(job(2), count: 1) { $0.reads(a); $0.writes(c) }
            try w.run(job(3), count: 1) { $0.reads(b); $0.reads(c); $0.writes(picture) }
            try w.run(job(4), count: 1) { $0.reads(a); $0.reads(b) }
            try w.run(job(5), count: 1) { $0.reads(picture); $0.writes(a) }
        } == "12|34|5")
    }
    @Test("Parts that don't touch don't wait, and those that do wait once")
    func parts() throws {
        #expect(try order { w throws(GPUError) in
            for i in 0..<4 { try w.run(job(UInt32(i)), count: 1) { $0.writes(a[i * 25..<(i + 1) * 25]) } }
            try w.run(job(4), count: 1) { $0.reads(a[24..<26]) }
            try w.run(job(5), count: 1) { $0.writes(a[30...]) }
        } == "0123|45")
    }
    @Test("An array and a texture with the same number are different things")
    func numbers() throws {
        #expect(try order { w throws(GPUError) in
            try w.run(job(1), count: 1) { $0.writes(a) }
            try w.run(job(2), count: 1) { $0.reads(picture) }
        } == "12")
    }
    @Test("With more than it can keep in mind, everybody waits")
    func many() throws {
        let all = (1...30).map { Self.array(UInt32($0)) }
        #expect(try order { w throws(GPUError) in
            try w.run(job(1), count: 1) { for x in all { $0.reads(x) } }
            try w.run(job(2), count: 1) { $0.reads(a) }
            try w.run(job(3), count: 1) { $0.reads(a) }
        } == "1|23")
        // One after the other: they fill it, and are all let go of at once.
        let one = try order { w throws(GPUError) in for x in all { try w.run(job(0), count: 1) { $0.writes(x) } } }
        #expect(one == String(repeating: "0", count: 24) + "|" + String(repeating: "0", count: 6))
    }
    @Test("What is drawn waits by itself, and so does what comes after it")
    func passes() throws {
        #expect(try order { w throws(GPUError) in
            try w.run(job(1), count: 1) { $0.writes(a) }
            try w.draw(into: GPUTargets(picture)) { d throws(GPUError) in try d.draw(GPUPipeline(id: 1)) { $0.reads(a) } }
            try w.run(job(2), count: 1) { $0.reads(a) }
        } == "1d2")
    }
}
