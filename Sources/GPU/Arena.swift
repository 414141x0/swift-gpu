// GPU/Arena.swift
// Many small things that stay on the GPU.

/// Memory for what stays: one thing after another in big arrays.
public struct GPUArena: ~Copyable {
    private var chunks: [GPUArray<UInt8>] = [], used = 0
    /// How many bytes were written.
    public private(set) var byteCount = 0
    private let chunk: Int

    /// - Parameter chunk: The least size of an array, in bytes.
    public init(chunk: Int) { precondition(chunk > 0); self.chunk = chunk }

    /// Copies bytes to the GPU, to a place that is a multiple of 16.
    public mutating func append(_ bytes: RawSpan, with device: some GPUDevice) throws(GPUError) -> GPUArray<UInt8> {
        let n = (bytes.byteCount &+ 15) & ~15
        if chunks.isEmpty || used &+ n > chunks[chunks.count &- 1].count {
            chunks.append(try device.makeArray(of: UInt8.self, count: max(chunk, n)))
            used = 0
        }
        let place = chunks[chunks.count &- 1][used..<used &+ bytes.byteCount]
        try device.write(bytes, to: place)
        used &+= n; byteCount &+= n
        return place
    }
    /// Forgets everything. What is drawn already is drawn with it.
    public mutating func removeAll(with device: some GPUDevice) {
        for c in chunks { device.release(c) }
        chunks = []; used = 0; byteCount = 0
    }
}
