// GPUMetal/MetalCommands.swift
// Takes down work for the GPU of an Apple device.

#if canImport(Metal)
import CMetalBytes
public import GPU
public import Shaders
public import GPULists
public import Metal

/// Work that is taken down for a `MetalDevice`. Use it only where `submit` hands it to you.
public struct MetalCommands: GPUCommands {
    let device: MetalDevice, sheet: any Sheet
    private var pen = Pen(), last: (id: UInt32, kernel: Kernel)?

    init(device: MetalDevice, sheet: any Sheet) { self.device = device; self.sheet = sheet }

    public mutating func run(_ id: GPUKernel, count: GPUCount, _ arguments: borrowing GPUArguments) throws(GPUError) {
        if last?.id != id.id { last = (id.id, try device.kernels.find(id.id)) }
        guard let kernel = last?.kernel else { throw .badHandle }
        try kernel.program.signature.check(arguments)
        // As wide as the GPU works at once, and in squares where there are rows.
        let wide = kernel.wide, most = kernel.most, group = kernel.group
        switch count {
        case .exactly(let n):
            if n.min() <= 0 { return }
            let groups = group > 0 ? (n.x + group - 1) / group : 0
            try kernel.program.signature.check(arguments, threads: (groups > 0 ? groups * group : n.x) * n.y * n.z)
            let e = try begin(kernel, arguments)
            if groups > 0 { e.dispatchThreadgroups(MTLSize(width: groups, height: n.y, depth: n.z), threadsPerThreadgroup: MTLSize(width: group, height: 1, depth: 1)) }
            else { e.dispatchThreads(MTLSize(width: n.x, height: n.y, depth: n.z), threadsPerThreadgroup: n.y > 1 ? MTLSize(width: wide, height: max(most / wide, 1), depth: 1) : MTLSize(width: most, height: 1, depth: 1)) }
        case .found(let a):
            guard a.count >= 3 else { throw .badHandle }
            let place = try device.place(a), e = try begin(kernel, arguments)
            sheet.dispatch(e, as: place, group: MTLSize(width: group > 0 ? group : wide, height: 1, depth: 1))
        }
    }
    @inline(always) private mutating func begin(_ kernel: Kernel, _ arguments: borrowing GPUArguments) throws(GPUError) -> any MetalJobs {
        let offset = try pen.write(arguments, for: kernel.program.signature, device)
        guard let page = pen.page else { throw .failed }
        let e = try sheet.job(kernel, offset, in: page)
        if !device.hasAddresses { sheet.bind(try device.bound(arguments)) }
        return e
    }

    public func kernel(of shader: Shader) throws(GPUError) -> GPUKernel { try device.kernel(of: shader) }
    public func following(_ kernel: GPUKernel, _ isFollowed: (GPUFollowed.Place) -> Bool) throws(GPUError) -> GPUFollowed? { try device.following(kernel, isFollowed) }
    public func room(byteCount: Int, stays: Bool) throws(GPUError) -> GPUArray<UInt8> { stays ? try device.makeArray(of: UInt8.self, count: byteCount) : try device.room(byteCount: byteCount) }
    public var giveBack: (GPUArray<UInt8>) -> Void { { [device] in device.release($0) } }
    public var tellsMistakes: Bool { device.reportsMistakes }
    public var abilities: GPUAbilities { device.abilities }

    public mutating func concurrently(_ body: (inout MetalCommands) throws(GPUError) -> Void) throws(GPUError) {
        if sheet.isConcurrent { return try body(&self) }
        sheet.isConcurrent = true
        defer { sheet.isConcurrent = false }
        try body(&self)
    }
    public mutating func barrier() throws(GPUError) { sheet.barrier() }

    public mutating func copy(_ from: GPUArray<UInt8>, to: GPUArray<UInt8>) throws(GPUError) {
        guard from.count <= to.count else { throw .badHandle }
        if from.count == 0 { return }
        let a = try device.buffers.find(from.id).buffer, b = try device.buffers.find(to.id).buffer
        try sheet.copy { $0.copy(from: a, sourceOffset: from.byteOffset, to: b, destinationOffset: to.byteOffset, size: from.count) }
    }
    public mutating func copy(_ from: GPUArray<UInt8>, bytesPerRow: Int, to texture: GPUTexture, level: Int, layer: Int) throws(GPUError) {
        let a = try device.buffers.find(from.id).buffer, part = try Part(device.textures.find(texture.id), level, layer, from.count, bytesPerRow)
        try sheet.copy { $0.copy(from: a, sourceOffset: from.byteOffset, sourceBytesPerRow: bytesPerRow, sourceBytesPerImage: bytesPerRow * part.size.height, sourceSize: part.size, to: part.texture, destinationSlice: part.slice, destinationLevel: level, destinationOrigin: part.origin) }
    }
    public mutating func copy(_ texture: GPUTexture, level: Int, layer: Int, to: GPUArray<UInt8>, bytesPerRow: Int) throws(GPUError) {
        let b = try device.buffers.find(to.id).buffer, part = try Part(device.textures.find(texture.id), level, layer, to.count, bytesPerRow)
        try sheet.copy { $0.copy(from: part.texture, sourceSlice: part.slice, sourceLevel: level, sourceOrigin: part.origin, sourceSize: part.size, to: b, destinationOffset: to.byteOffset, destinationBytesPerRow: bytesPerRow, destinationBytesPerImage: bytesPerRow * part.size.height) }
    }
    /// One level and layer of a texture, if there is one and all of its rows are among so many bytes.
    private struct Part {
        let texture: any MTLTexture, size: MTLSize, slice: Int, origin: MTLOrigin
        init(_ t: (texture: any MTLTexture, format: GPUPixelFormat), _ level: Int, _ layer: Int, _ byteCount: Int, _ step: Int) throws(GPUError) {
            texture = t.texture
            let isVolume = texture.textureType == .type3D, layers = isVolume ? max(texture.depth >> max(level, 0), 1) : texture.textureType == .typeCube ? 6 : texture.arrayLength
            guard level >= 0, level < texture.mipmapLevelCount, layer >= 0, layer < layers, texture.sampleCount == 1 else { throw .badHandle }
            size = MTLSize(width: max(texture.width >> level, 1), height: max(texture.height >> level, 1), depth: 1)
            let row = size.width * t.format.bytesPerPixel
            guard step >= row, byteCount >= row, size.height - 1 <= (byteCount - row) / step else { throw .badHandle }
            slice = isVolume ? 0 : layer; origin = MTLOrigin(x: 0, y: 0, z: isVolume ? layer : 0)
        }
    }
    public mutating func makeLevels(of texture: GPUTexture) throws(GPUError) {
        let t = try device.textures.find(texture.id).texture
        if t.mipmapLevelCount > 1 { try sheet.copy { $0.generateMipmaps(for: t) } }
    }

    public mutating func draw(into targets: GPUTargets, _ body: (inout MetalDrawing) throws(GPUError) -> Void) throws(GPUError) {
        var colors: [(any MTLTexture, (any MTLTexture)?, SIMD4<Float>?)] = []
        for c in targets.colors { colors.append((try device.textures.find(c.texture.id).texture, try c.resolve.map { r throws(GPUError) in try device.textures.find(r.id).texture }, c.clear)) }
        let depth = try targets.depth.map { d throws(GPUError) in try device.textures.find(d.id) }
        guard let first = colors.first?.0 ?? depth?.texture else { throw .failed }
        let rates = try targets.rates.map { r throws(GPUError) in try device.rateMaps.find(r.id) }, width = targets.rates?.width ?? first.width, height = targets.rates?.height ?? first.height
        if let r = targets.rates, r.drawn.contains(where: { $0.x > first.width || $0.y > first.height }) { throw .badArguments("The texture has \(first.width) × \(first.height) pixels, and the rates want \(r.drawn[0].x) × \(r.drawn[0].y).") }
        let e = try sheet.draws(Targets(colors: colors, depth: depth.map { ($0.texture, $0.format == .depth32FloatStencil8) }, clearDepth: targets.clearDepth, clearStencil: targets.clearStencil, tile: targets.tile, rates: rates))
        defer { sheet.end() }
        var drawing = MetalDrawing(device: device, sheet: sheet, encoder: e, pen: pen, width: width, height: height, hasDepth: depth != nil, tile: targets.tile)
        defer { pen = drawing.pen }
        try body(&drawing)
    }

    /// Shows a picture in a window as soon as it is painted. It is the drawable whose texture was adopted and drawn into.
    public func present(_ drawable: any MTLDrawable) { sheet.present(drawable) }
    /// The same, but somebody else says when, after this was submitted.
    public func hold(_ drawable: any MTLDrawable) -> MetalFrame { sheet.hold(drawable) }
}

/// What is painted into one texture.
public struct MetalDrawing: GPUDrawing {
    let device: MetalDevice, sheet: any Sheet, encoder: any MetalDraws
    let width: Int, height: Int, hasDepth: Bool, tile: GPUTile?
    private(set) var pen: Pen
    private var last: (id: UInt32, pipeline: Pipeline)?, depth = GPUDepth.ignored, stencil: GPUStencil?, culling = GPUDraw.Culling.none

    init(device: MetalDevice, sheet: any Sheet, encoder: any MetalDraws, pen: Pen, width: Int, height: Int, hasDepth: Bool, tile: GPUTile?) {
        self.device = device; self.pen = pen; self.sheet = sheet; self.encoder = encoder; self.width = width; self.height = height; self.hasDepth = hasDepth; self.tile = tile
    }

    public mutating func draw(_ draw: borrowing GPUDraw) throws(GPUError) {
        let isNew = last?.id != draw.pipeline.id
        if isNew { last = (draw.pipeline.id, try device.pipelines.find(draw.pipeline.id)) }
        guard let pipeline = last?.pipeline else { throw .badHandle }
        if isNew { encoder.setRenderPipelineState(pipeline.state) }
        try pipeline.program.signature.check(draw.arguments)
        if case .exactly(let n) = draw.count, min(n.x, n.y) <= 0 { return }
        if !device.hasAddresses { sheet.bind(try device.bound(draw.arguments)) }
        try look(draw.depth, draw.stencil)
        if draw.culling != culling { culling = draw.culling; encoder.setCullMode(culling == .none ? .none : culling == .front ? .front : .back) }
        let offset = try pen.write(draw.arguments, for: pipeline.program.signature, device)
        if let page = pen.page { sheet.give(pipeline, offset, in: page) }

        if let mesh = pipeline.mesh {
            switch draw.count {
            case .exactly(let n): encoder.drawMeshThreadgroups(MTLSize(width: n.x, height: n.y, depth: n.z), threadsPerObjectThreadgroup: mesh.object, threadsPerMeshThreadgroup: mesh.threads)
            case .found(let a):
                guard device.abilities.contains(.foundMeshes) else { throw .unavailable }
                sheet.drawMesh(as: try found(a, 3), object: mesh.object, mesh: mesh.threads)
            }
            return
        }
        let shape: MTLPrimitiveType = switch draw.shape { case .triangles: .triangle; case .triangleStrip: .triangleStrip; case .lines: .line; case .points: .point }
        if let indices = draw.indices {
            let (array, type): (GPUArray<UInt8>, MTLIndexType) = switch indices { case .small(let a): (a.bound(to: UInt8.self), .uint16); case .large(let a): (a.bound(to: UInt8.self), .uint32) }
            let place = try device.place(array)
            switch draw.count {
            case .exactly(let n):
                guard n.x <= array.count / (type == .uint16 ? 2 : 4) else { throw .badHandle }
                sheet.draw(shape, place, type, count: n.x, instances: n.y)
            case .found(let a): sheet.draw(shape, place, type, length: array.count, as: try found(a, 5))
            }
            return
        }
        switch draw.count {
        case .exactly(let n): encoder.drawPrimitives(type: shape, vertexStart: 0, vertexCount: n.x, instanceCount: n.y)
        case .found(let a): sheet.draw(shape, as: try found(a, 4))
        }
    }
    /// How what comes next looks at depth.
    private mutating func look(_ d: GPUDepth, _ s: GPUStencil?) throws(GPUError) {
        if d == depth, s == stencil { return }
        guard hasDepth else { throw .badArguments("The pass has no texture for depth.") }
        encoder.setDepthStencilState(try device.depthState(d, s))
        if let s { encoder.setStencilReferenceValue(UInt32(s.reference)) }
        depth = d; stencil = s
    }
    private func found(_ a: GPUArray<UInt32>, _ count: Int) throws(GPUError) -> Place { if a.count >= count { try device.place(a) } else { throw .badHandle } }

    public mutating func viewport(x: Float, y: Float, width: Float, height: Float) {
        encoder.setViewport(MTLViewport(originX: Double(x), originY: Double(y), width: Double(width), height: Double(height), znear: 0, zfar: 1))
    }
    public mutating func clip(x: Int, y: Int, width w: Int, height h: Int) {
        let l = min(max(x, 0), width), t = min(max(y, 0), height), r = min(max(x + w, l), width), b = min(max(y + h, t), height)
        encoder.setScissorRect(MTLScissorRect(x: l, y: t, width: r - l, height: b - t))
    }
}

extension MetalCommands: GPUListCommands {
    public mutating func run(_ list: GPUJobList, _ part: Range<Int>) throws(GPUError) {
        guard part.lowerBound >= 0, part.upperBound <= list.count else { throw .badHandle }
        try sheet.run(device.lists.find(list.id), part)
        last = nil
    }
}
extension MetalDrawing: GPUListDrawing {
    public mutating func draw(_ list: GPUDrawList, _ part: Range<Int>, depth: GPUDepth) throws(GPUError) {
        guard part.lowerBound >= 0, part.upperBound <= list.count else { throw .badHandle }
        try look(depth, nil)
        encoder.executeCommands(in: try device.lists.find(list.id), NSRange(part))
        last = nil
    }
}
extension MetalDrawing: GPUTileDrawing {
    public mutating func run(_ kernel: GPUTileKernel, _ arguments: borrowing GPUArguments) throws(GPUError) {
        guard let tile else { throw .badArguments("The pass has no tiles: see GPUTargets.tile.") }
        let k = try device.tileKernels.find(kernel.id)
        try k.program.signature.check(arguments)
        encoder.setRenderPipelineState(k.state)
        last = nil
        let offset = try pen.write(arguments, for: k.program.signature, device)
        if let page = pen.page { sheet.give(k, offset, in: page) }
        encoder.dispatchThreadsPerTile(MTLSize(width: tile.width, height: tile.height, depth: 1))
    }
}
#endif
