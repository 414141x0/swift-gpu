// GPUMetal/MetalRays.swift
// What rays can hit, with Metal 4.

#if canImport(Metal)
import CMetalBytes
public import GPU
public import GPURays
import Metal
public import ShaderRays

/// A shape or a scene in memory, and what it was built of, for when it is built again.
struct RayTargetInMemory {
    let structure: any MTLAccelerationStructure
    #if !targetEnvironment(simulator)
    var description: MTL4AccelerationStructureDescriptor?
    /// Where its description says where everything is that moves.
    var lists: [GPUArray<UInt64>] = []
    #endif
    let use: GPURayUse
}

#if targetEnvironment(simulator)
extension MetalDevice: GPURayDevice {
    public func makeRayShape(_ geometry: [GPURayGeometry], _ use: GPURayUse) throws(GPUError) -> GPURayShape { throw .unavailable }
    public func makeRayScene<Level: SceneLevel>(_ level: Level.Type, of instances: GPURayInstances, _ use: GPURayUse) throws(GPUError) -> GPURayTarget<Level> { throw .unavailable }
    public func makeRayTarget<Level: RayLevel>(_ level: Level.Type, byteCount: Int) throws(GPUError) -> GPURayTarget<Level> { throw .unavailable }
    public func byteCount<Level: RayLevel>(of target: GPURayTarget<Level>) throws(GPUError) -> Int { throw .unavailable }
    public func release<Level: RayLevel>(_ target: GPURayTarget<Level>) {}
}
extension MetalCommands: GPURayCommands {
    public mutating func build(_ shape: GPURayShape, of geometry: [GPURayGeometry]?, refits: Bool) throws(GPUError) { throw .unavailable }
    public mutating func build<Level: SceneLevel>(_ scene: GPURayTarget<Level>, of instances: GPURayInstances?, count: GPUArray<UInt32>?, refits: Bool) throws(GPUError) { throw .unavailable }
    public mutating func measure<Level: RayLevel>(_ target: GPURayTarget<Level>, into bytes: GPUArray<UInt64>) throws(GPUError) { throw .unavailable }
    public mutating func pack<Level: RayLevel>(_ target: GPURayTarget<Level>, into small: GPURayTarget<Level>) throws(GPUError) { throw .unavailable }
}
#else
extension MetalDevice: GPURayDevice {
    public func makeRayShape(_ geometry: [GPURayGeometry], _ use: GPURayUse) throws(GPUError) -> GPURayShape {
        let (d, lists) = try describe(geometry, use)
        return try add(d, lists, use)
    }
    public func makeRayScene<Level: SceneLevel>(_ level: Level.Type, of instances: GPURayInstances, _ use: GPURayUse) throws(GPUError) -> GPURayTarget<Level> {
        try add(describe(instances, nil, use), [], use)
    }
    private func add<Level: RayLevel>(_ d: MTL4AccelerationStructureDescriptor, _ lists: [GPUArray<UInt64>], _ use: GPURayUse) throws(GPUError) -> GPURayTarget<Level> {
        guard isMetal4, device.supportsRaytracing else { throw .unavailable }
        return try add(device.accelerationStructureSizes(descriptor: d).accelerationStructureSize, d, lists, use)
    }
    private func add<Level: RayLevel>(_ size: Int, _ d: MTL4AccelerationStructureDescriptor?, _ lists: [GPUArray<UInt64>], _ use: GPURayUse) throws(GPUError) -> GPURayTarget<Level> {
        guard size > 0, let made = device.makeAccelerationStructure(size: size) else { throw .outOfMemory }
        keep(made)
        return GPURayTarget(id: rayTargets.insert(RayTargetInMemory(structure: made, description: d, lists: lists, use: use)), address: metal_number(made.gpuResourceID))
    }
    public func makeRayTarget<Level: RayLevel>(_ level: Level.Type, byteCount: Int) throws(GPUError) -> GPURayTarget<Level> { try add(byteCount, nil, [], []) }
    public func byteCount<Level: RayLevel>(of target: GPURayTarget<Level>) throws(GPUError) -> Int { try rayTargets.find(target.id).structure.size }
    public func release<Level: RayLevel>(_ target: GPURayTarget<Level>) { if let t = rayTargets.remove(target.id) { drop(t.structure); for l in t.lists { release(l) } } }

    // MARK: Descriptions

    private func describe(_ use: GPURayUse) -> MTLAccelerationStructureUsage {
        var all: MTLAccelerationStructureUsage = []
        for (ours, metal) in [(GPURayUse.changes, MTLAccelerationStructureUsage.refit), (.isBuiltOften, .preferFastBuild), (.isSeenOften, .preferFastIntersection), (.isSmall, .minimizeMemory), (.isHuge, .extendedLimits)] where use.contains(ours) { all.insert(metal) }
        return all
    }
    fileprivate func describe(_ all: [GPURayGeometry], _ use: GPURayUse) throws(GPUError) -> (MTL4AccelerationStructureDescriptor, [GPUArray<UInt64>]) {
        let d = MTL4PrimitiveAccelerationStructureDescriptor(), moments = all.map { $0.moments }.max() ?? 1
        guard !all.isEmpty, all.allSatisfy({ $0.moments == moments }) else { throw .badArguments("All parts of a shape move at the same time, or none does.") }
        var parts: [MTL4AccelerationStructureGeometryDescriptor] = [], writer = MomentWriter(device: self)
        for g in all {
            let part = try writer.describe(g.kind)
            // Which function is asked about it while it moves: see `Meeting.place`.
            part.intersectionFunctionTableOffset = switch g.kind { case .triangles: 0; case .boxes: 1; case .curves: 2 }
            part.opaque = g.isOpaque; part.allowDuplicateIntersectionFunctionInvocation = !g.asksOnce
            if let data = g.data { part.primitiveDataBuffer = data.range; part.primitiveDataStride = g.dataStride; part.primitiveDataElementSize = g.dataStride }
            parts.append(part)
        }
        d.geometryDescriptors = parts; d.motionKeyframeCount = moments; d.usage = describe(use)
        return (d, writer.lists)
    }
    fileprivate func describe(_ all: GPURayInstances, _ count: GPUArray<UInt32>?, _ use: GPURayUse) -> MTL4AccelerationStructureDescriptor {
        let (range, stride, type, places): (MTL4BufferRange, Int, MTLAccelerationStructureInstanceDescriptorType, GPUArray<RayPlace>?) = switch all {
        case .still(let a): (a.range, MemoryLayout<RayInstance>.stride, .indirect, nil)
        case .moving(let a, let places): (a.range, MemoryLayout<RayMovingInstance>.stride, .indirectMotion, places)
        }
        if let count {
            let d = MTL4IndirectInstanceAccelerationStructureDescriptor()
            d.instanceDescriptorBuffer = range; d.instanceDescriptorStride = stride; d.instanceDescriptorType = type; d.maxInstanceCount = all.count; d.instanceCountBuffer = count.range
            d.instanceTransformationMatrixLayout = .rowMajor; d.usage = describe(use)
            if let places { d.motionTransformBuffer = places.range; d.maxMotionTransformCount = places.count; d.motionTransformStride = MemoryLayout<RayPlace>.stride }
            return d
        }
        let d = MTL4InstanceAccelerationStructureDescriptor()
        d.instanceDescriptorBuffer = range; d.instanceDescriptorStride = stride; d.instanceDescriptorType = type; d.instanceCount = all.count
        d.instanceTransformationMatrixLayout = .rowMajor; d.usage = describe(use)
        if let places { d.motionTransformBuffer = places.range; d.motionTransformCount = places.count; d.motionTransformStride = MemoryLayout<RayPlace>.stride }
        return d
    }
    /// Says what it is built of from now on.
    fileprivate func change(_ id: UInt32, _ d: MTL4AccelerationStructureDescriptor, _ lists: [GPUArray<UInt64>]) {
        rayTargets.update(id) { t in for l in t.lists { release(l) }; t.description = d; t.lists = lists }
    }
}

extension MetalCommands: GPURayCommands {
    public mutating func build(_ shape: GPURayShape, of geometry: [GPURayGeometry]?, refits: Bool) throws(GPUError) {
        if let geometry {
            let use = try device.rayTargets.find(shape.id).use, new = try device.describe(geometry, use)
            device.change(shape.id, new.0, new.1)
        }
        try build(shape.id, refits)
    }
    public mutating func build<Level: SceneLevel>(_ scene: GPURayTarget<Level>, of instances: GPURayInstances?, count: GPUArray<UInt32>?, refits: Bool) throws(GPUError) {
        if let instances {
            let use = try device.rayTargets.find(scene.id).use
            device.change(scene.id, device.describe(instances, count, use), [])
        }
        try build(scene.id, refits)
    }
    private func build(_ id: UInt32, _ refits: Bool) throws(GPUError) {
        let t = try device.rayTargets.find(id)
        guard let sheet = sheet as? NewSheet else { throw .unavailable }
        guard let d = t.description else { throw .badArguments("Nobody has said what it is built of.") }
        let sizes = device.device.accelerationStructureSizes(descriptor: d)
        guard sizes.accelerationStructureSize <= t.structure.size else { throw .badArguments("It needs \(sizes.accelerationStructureSize) bytes and has room for \(t.structure.size).") }
        if refits, !t.use.contains(.changes) { throw .badArguments("It wasn't made to change: say so with `.changes`.") }
        // Room that is only needed while it is built.
        let size = max(refits ? sizes.refitScratchBufferSize : sizes.buildScratchBufferSize, 1), room = try device.allocate(size), range = MTL4BufferRange(bufferAddress: room.gpuAddress, length: UInt64(size))
        device.drop(room)
        // Without saying what has changed, nothing is fitted.
        let hasData = (d as? MTL4PrimitiveAccelerationStructureDescriptor)?.geometryDescriptors?.contains { $0.primitiveDataElementSize > 0 } ?? false
        try sheet.rays { e in
            if refits { e.refit(sourceAccelerationStructure: t.structure, descriptor: d, destinationAccelerationStructure: t.structure, scratchBuffer: range, options: hasData ? [.vertexData, .perPrimitiveData] : .vertexData) } else { e.build(destinationAccelerationStructure: t.structure, descriptor: d, scratchBuffer: range) }
        }
    }
    public mutating func measure<Level: RayLevel>(_ target: GPURayTarget<Level>, into bytes: GPUArray<UInt64>) throws(GPUError) {
        let t = try device.rayTargets.find(target.id)
        guard let sheet = sheet as? NewSheet, bytes.count > 0 else { throw .unavailable }
        try sheet.rays { $0.writeCompactedSize(sourceAccelerationStructure: t.structure, destinationBuffer: bytes.range) }
    }
    public mutating func pack<Level: RayLevel>(_ target: GPURayTarget<Level>, into small: GPURayTarget<Level>) throws(GPUError) {
        let from = try device.rayTargets.find(target.id), to = try device.rayTargets.find(small.id)
        guard let sheet = sheet as? NewSheet else { throw .unavailable }
        try sheet.rays { $0.copyAndCompact(sourceAccelerationStructure: from.structure, destinationAccelerationStructure: to.structure) }
    }
}

/// Describes the parts of a shape to Metal, which has types of its own for what moves. Those want to find in memory where the arrays for each moment are.
private struct MomentWriter {
    let device: MetalDevice
    private(set) var lists: [GPUArray<UInt64>] = []

    private mutating func list(_ ranges: [MTL4BufferRange]) throws(GPUError) -> MTL4BufferRange {
        let all = ranges.flatMap { [$0.bufferAddress, $0.length] }, words = try device.makeArray(all.span)
        lists.append(words)
        return words.range
    }
    mutating func describe(_ kind: GPURayGeometry.Kind) throws(GPUError) -> MTL4AccelerationStructureGeometryDescriptor {
        switch kind {
        case .triangles(let corners, let indices): try triangles(corners, indices)
        case .boxes(let all): try boxes(all)
        case .curves(let points, let radii, let starts, let curve, let isFlat, let ends): try curves(points, radii, starts, curve, isFlat, ends)
        }
    }
    private func check(_ all: [GPUPlaces]) throws(GPUError) {
        guard all.allSatisfy({ $0.count == all[0].count && $0.stride == all[0].stride && $0.format == all[0].format }) else { throw .badArguments("There have to be as many places at each time, and of the same kind.") }
    }
    private mutating func triangles(_ corners: [GPUPlaces], _ indices: GPUDraw.Indices?) throws(GPUError) -> MTL4AccelerationStructureGeometryDescriptor {
        try check(corners)
        let first = corners[0], (numbers, type, count): (MTL4BufferRange, MTLIndexType, Int) = switch indices {
        case .small(let a): (a.range, .uint16, a.count)
        case .large(let a): (a.range, .uint32, a.count)
        case nil: (MTL4BufferRange(), .uint32, first.count)
        }
        if corners.count == 1 {
            let t = MTL4AccelerationStructureTriangleGeometryDescriptor()
            t.vertexBuffer = first.array.range; t.vertexStride = first.stride; t.vertexFormat = first.format; t.triangleCount = count / 3; t.indexType = type; t.indexBuffer = numbers
            return t
        }
        let t = MTL4AccelerationStructureMotionTriangleGeometryDescriptor()
        t.vertexBuffers = try list(corners.map { $0.array.range }); t.vertexStride = first.stride; t.vertexFormat = first.format; t.triangleCount = count / 3; t.indexType = type; t.indexBuffer = numbers
        return t
    }
    private mutating func boxes(_ all: [GPUArray<RayBox>]) throws(GPUError) -> MTL4AccelerationStructureGeometryDescriptor {
        guard all.allSatisfy({ $0.count == all[0].count }) else { throw .badArguments("There have to be as many boxes at each time.") }
        if all.count == 1 {
            let b = MTL4AccelerationStructureBoundingBoxGeometryDescriptor()
            b.boundingBoxBuffer = all[0].range; b.boundingBoxStride = MemoryLayout<RayBox>.stride; b.boundingBoxCount = all[0].count
            return b
        }
        let b = MTL4AccelerationStructureMotionBoundingBoxGeometryDescriptor()
        b.boundingBoxBuffers = try list(all.map { $0.range }); b.boundingBoxStride = MemoryLayout<RayBox>.stride; b.boundingBoxCount = all[0].count
        return b
    }
    private mutating func curves(_ points: [GPUPlaces], _ radii: [GPUArray<Float>], _ starts: GPUArray<UInt32>, _ curve: GPUCurve, _ isFlat: Bool, _ ends: GPUCurveEnd) throws(GPUError) -> MTL4AccelerationStructureGeometryDescriptor {
        try check(points)
        let first = points[0]
        guard radii.count == points.count, radii.allSatisfy({ $0.count >= first.count }) else { throw .badArguments("Each point of a curve has a radius.") }
        let basis: MTLCurveBasis = switch curve { case .lines: .linear; case .quadraticBezier, .cubicBezier: .bezier; case .quadraticSpline, .cubicSpline: .bSpline; case .through: .catmullRom }
        let caps: MTLCurveEndCaps = switch ends { case .open: .none; case .flat: .disk; case .round: .sphere }
        if points.count == 1 {
            let c = MTL4AccelerationStructureCurveGeometryDescriptor()
            c.controlPointBuffer = first.array.range; c.controlPointCount = first.count; c.controlPointStride = first.stride; c.controlPointFormat = first.format
            c.radiusBuffer = radii[0].range; c.radiusFormat = .float; c.radiusStride = 4; c.indexBuffer = starts.range; c.indexType = .uint32; c.segmentCount = starts.count
            c.segmentControlPointCount = curve.pointsInPart; c.curveType = isFlat ? .flat : .round; c.curveBasis = basis; c.curveEndCaps = caps
            return c
        }
        let c = MTL4AccelerationStructureMotionCurveGeometryDescriptor()
        c.controlPointBuffers = try list(points.map { $0.array.range }); c.controlPointCount = first.count; c.controlPointStride = first.stride; c.controlPointFormat = first.format
        c.radiusBuffers = try list(radii.map { $0.range }); c.radiusFormat = .float; c.radiusStride = 4; c.indexBuffer = starts.range; c.indexType = .uint32; c.segmentCount = starts.count
        c.segmentControlPointCount = curve.pointsInPart; c.curveType = isFlat ? .flat : .round; c.curveBasis = basis; c.curveEndCaps = caps
        return c
    }
}
extension GPUArray { fileprivate var range: MTL4BufferRange { MTL4BufferRange(bufferAddress: pointer.rawValue, length: UInt64(byteCount)) } }
extension GPUPlaces { fileprivate var format: MTLAttributeFormat { number == .float ? .float3 : .half3 } }
extension GPURayGeometry { fileprivate var moments: Int { switch kind { case .triangles(let a, _): a.count; case .boxes(let a): a.count; case .curves(let a, _, _, _, _, _): a.count } } }
#endif
#endif
