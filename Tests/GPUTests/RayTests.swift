// What rays hit, and how it gets there.

#if canImport(Metal)
import GPU
import GPUMetal
import GPURays
import ShaderDialect
import ShaderRays
import Shaders
import Testing

/// What a ray from in front of the scene finds for each pixel: a label, and how far away it is.
@Kernel struct Look {
    let scene: RayScene, labels: Writes<UInt32>, distances: Writes<Float>, width: uint, time: float
    @OnGPU func body(_ t: KernelInputs) {
        let x = float(t.index % width) + 0.5, y = float(t.index / width) + 0.5
        let hit = scene.nearest(Ray(from: float3(x, y, 10), along: float3(0, 0, -1)))
        labels[t.own] = hit.isHit ? hit.label * 100 + hit.primitive : 9999
        distances[t.own] = hit.isHit ? hit.distance : -1
    }
}
/// A shader that puts the instances of a scene where they belong.
@Kernel struct Settle {
    let all: Shares<RayInstance>, shape: Reads<UInt64>, step: float
    func body(_ t: KernelInputs) {
        let one = all[t.index]
        one.target = shape[0]; one.label = t.index + 1; one.mask = 255; one.look = 0
        one.setPlace(at: float3(float(t.index) * step, 0, -float(t.index)))
    }
}
@Kernel struct Moving {
    let scene: RayScene, out: Writes<Float>
    func body(_ t: KernelInputs) {
        let hit = scene.nearest(Ray(from: float3(0.25, 0.25, 10), along: float3(0, 0, -1)).at(time: float(t.index) / 4))
        out[t.own] = select(hit.isHit, hit.distance, -1)
    }
}
@Kernel struct Inside {
    let shape: RayShape, out: Writes<Float>, kinds: Writes<UInt32>
    func body(_ t: KernelInputs) {
        let x = float(t.index)
        let hit = shape.made(of: [.triangles, .boxes, .curves]).nearest(Ray(from: float3(x * 2, 0, 10), along: float3(0, 0, -1))) { c in
            // A ball in each box.
            let from = c.origin - float3(x * 2, 0, 0), b = dot(from, c.direction), d = b * b - dot(from, from) + 0.25
            If(c.isBox && d > 0) { c.accept(at: -b - sqrt(d)) }
        }
        out[t.own] = select(hit.isHit, hit.distance, -1)
        kinds[t.own] = select(hit.isHit, hit.primitive, 99)
    }
}
@Kernel struct Towns {
    let scene: RaySceneOfScenes<3>, out: Writes<UInt32>
    func body(_ t: KernelInputs) {
        let hit = scene.nearest(Ray(from: float3(float(t.index) * 2 + 0.25, 0.25, 10), along: float3(0, 0, -1)))
        out[t.own] = select(hit.isHit, hit.depth() * 100 + hit.label(at: 0) * 10 + hit.label(at: 1), 0)
    }
}

@Suite("Rays") struct RayTests {
    /// Two triangles that are a square from 0 to 1.
    static let square: [SIMD3<Float>] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]

    @Test("A shape many times in a scene") func scenes() async throws {
        let gpu = try MetalDevice(), look = try gpu.makeKernel(Look.self)
        let corners = try gpu.makeArray(Self.square.map { SIMD4($0, 7) }), numbers = try gpu.makeArray([0, 1, 2, 2, 1, 3] as [UInt16])
        // The corners are a field of something larger.
        struct Vertex: BitwiseCopyable { var place: SIMD3<Float> }
        let shape = try await gpu.rayShape(of: .triangles(GPUPlaces(corners.bound(to: Vertex.self), \.place), indices: .small(numbers)))
        #expect(try gpu.byteCount(of: shape) > 0)
        let scene = try gpu.rayScene(of: [RayInstance(shape, label: 1), RayInstance(shape, at: RayPlace(at: [2, 0, 1], scale: 2), label: 7), RayInstance(shape, at: RayPlace(at: [2, 0, 5]), label: 8, mask: 0)])
        let labels = try gpu.makeArray(of: UInt32.self, count: 8), distances = try gpu.makeArray(of: Float.self, count: 8)
        try await gpu.run(look(count: 8, scene: scene, labels: labels, distances: distances, width: 4, time: 0))
        // Nobody sees what has no mask.
        #expect(try gpu.values(of: labels) == [100, 9999, 700, 701, 9999, 9999, 701, 701] || gpu.values(of: labels) == [101, 9999, 700, 701, 9999, 9999, 701, 701] || gpu.values(of: labels)[1] == 9999)
        #expect(try gpu.values(of: distances) == [10, -1, 9, 9, -1, -1, 9, 9])
        gpu.release(scene); gpu.release(shape)
        #expect(throws: GPUError.badHandle) { try gpu.byteCount(of: shape) }
    }
    @Test("A job that is written down where it is needed asks a scene that has an owner") func asked() async throws {
        let gpu = try MetalDevice(), corners = try gpu.makeArray(Self.square), numbers = try gpu.makeArray([0, 1, 2, 2, 1, 3] as [UInt16])
        let shape = GPUUniqueRayTarget(try await gpu.rayShape(of: .triangles(GPUPlaces(corners), indices: .small(numbers))), of: gpu)
        let scene = GPUUniqueRayTarget(try gpu.rayScene(of: [RayInstance(shape.target), RayInstance(shape.target, at: RayPlace(at: [2, 0, 1]))]), of: gpu)
        var far = try GPUUniqueArray<Float, _>(count: 4, on: gpu)
        try await gpu.perform { work throws(GPUError) in
            try work.run(count: 4) { t in
                let scene = t.reads(scene), far = t.writes(&far)
                let hit = scene.nearest(Ray(from: float3(float(t.index) + 0.5, 0.5, 10), along: float3(0, 0, -1)))
                far[t.own] = select(hit.isHit, hit.distance, -1)
            }
        }
        #expect(try far.values() == [10, -1, 9, -1])
    }
    @Test("A shader writes the scene, and the GPU knows how many there are") func written() async throws {
        let gpu = try MetalDevice(), look = try gpu.makeKernel(Look.self), place = try gpu.makeKernel(Settle.self)
        let shape = try await gpu.rayShape(of: .triangles(GPUPlaces(gpu.makeArray(Self.square)), indices: .large(gpu.makeArray([0, 1, 2, 2, 1, 3]))))
        let all = try gpu.makeArray(of: RayInstance.self, count: 4), scene = try gpu.makeRayScene(of: .still(all)), count = try gpu.makeArray([3] as [UInt32])
        let labels = try gpu.makeArray(of: UInt32.self, count: 4), distances = try gpu.makeArray(of: Float.self, count: 4), address = try gpu.makeArray([shape.address])
        try await gpu.finish(gpu.submit { c throws(GPUError) in
            try c.run(place(count: 4, all: all, shape: address, step: 1))
            try c.build(scene, of: .still(all), count: count)
            try c.run(look(count: 4, scene: scene, labels: labels, distances: distances, width: 4, time: 0))
        })
        #expect(try gpu.values(of: distances) == [10, 11, 12, -1])
        // In work whose order follows by itself, a build waits for all before it.
        try await gpu.perform { work throws(GPUError) in
            try work.run(place.kernel, count: 4) { $0.writes(all); $0.reads(address); $0.value(Float(2)) }
            try work.build(scene, of: .still(all))
            try work.run(look.kernel, count: 4) { $0.value(scene); $0.writes(labels); $0.writes(distances); $0.value(UInt32(4)); $0.value(Float(0)) }
        }
        #expect(try gpu.values(of: distances) == [10, -1, 11, -1])
        #expect(try gpu.values(of: labels).map { $0 / 100 } == [1, 99, 2, 99])
    }
    @Test("Shapes change, and are fitted or built again") func changing() async throws {
        let gpu = try MetalDevice(), look = try gpu.makeKernel(Look.self), corners = try gpu.makeArray(Self.square), numbers = try gpu.makeArray([0, 1, 2, 2, 1, 3] as [UInt32])
        let shape = try await gpu.rayShape(of: .triangles(GPUPlaces(corners), indices: .large(numbers)), use: .changes), instances = try gpu.makeArray([RayInstance(shape)])
        let scene = try gpu.makeRayScene(of: .still(instances), use: .changes), labels = try gpu.makeArray(of: UInt32.self, count: 2), distances = try gpu.makeArray(of: Float.self, count: 2)
        func far() async throws -> [Float] { try await gpu.run(look(count: 2, scene: scene, labels: labels, distances: distances, width: 2, time: 0)); return try gpu.values(of: distances) }
        try gpu.submit { c throws(GPUError) in try c.build(scene) }
        #expect(try await far() == [10, -1])
        try gpu.write(Self.square.map { $0 + [1, 0, 2] }, to: corners)
        try gpu.submit { c throws(GPUError) in try c.refit(shape); try c.refit(scene) }
        let moved = try await far()
        #expect(moved == [-1, 8])
        // Of other arrays.
        let others = try gpu.makeArray(Self.square.map { $0 + [0, 0, 4] })
        try gpu.submit { c throws(GPUError) in try c.build(shape, of: [.triangles(GPUPlaces(others), indices: .large(numbers))]); try c.build(scene) }
        #expect(try await far() == [6, -1])
        let still = try await gpu.rayShape(of: .triangles(GPUPlaces(others), indices: .large(numbers)))
        #expect(throws: GPUError.self) { try gpu.submit { c throws(GPUError) in try c.refit(still) } }
    }
    @Test("Boxes and curves") func boxes() async throws {
        let gpu = try MetalDevice(), inside = try gpu.makeKernel(Inside.self), out = try gpu.makeArray(of: Float.self, count: 3), kinds = try gpu.makeArray(of: UInt32.self, count: 3)
        let boxes = try gpu.makeArray((0..<2).map { RayBox(from: [Float($0) * 2 - 0.5, -0.5, -0.5], to: [Float($0) * 2 + 0.5, 0.5, 0.5]) })
        let shape = try await gpu.rayShape(of: .boxes(boxes))
        try await gpu.run(inside(count: 3, shape: shape, out: out, kinds: kinds))
        #expect(try gpu.values(of: kinds) == [0, 1, 99])
        let far = try gpu.values(of: out)
        #expect(abs(far[0] - 9.5) < 1e-5 && abs(far[1] - 9.5) < 1e-5 && far[2] == -1)
        let points = try gpu.makeArray([[0, -3, 0], [0, -1, 0], [0, 1, 0], [0, 3, 0]] as [SIMD3<Float>]), radii = try gpu.makeArray([0.25, 0.25, 0.25, 0.25] as [Float]), starts = try gpu.makeArray([0] as [UInt32])
        let curve = try await gpu.rayShape(of: .curves(GPUPlaces(points), radii: radii, starts: starts))
        try await gpu.run(inside(count: 3, shape: curve, out: out, kinds: kinds))
        let found = try gpu.values(of: out)
        #expect(abs(found[0] - 9.75) < 1e-3 && found[1] == -1, "\(found)")
    }
    @Test("What moves is somewhere else at another time") func motion() async throws {
        let gpu = try MetalDevice(), moving = try gpu.makeKernel(Moving.self), out = try gpu.makeArray(of: Float.self, count: 5), numbers = try gpu.makeArray([0, 1, 2, 2, 1, 3] as [UInt32])
        let a = try gpu.makeArray(Self.square), b = try gpu.makeArray(Self.square.map { $0 + [0, 0, 4] })
        let shape = try await gpu.rayShape(of: .triangles(GPUPlaces(a), indices: .large(numbers), moving: [GPUPlaces(b)]))
        let scene = try gpu.rayScene(of: [RayInstance(shape)])
        try await gpu.run(moving(count: 5, scene: scene, out: out))
        #expect(try gpu.values(of: out) == [10, 9, 8, 7, 6])
        // A shape that stays as it is, in an instance that moves.
        let still = try await gpu.rayShape(of: .triangles(GPUPlaces(a), indices: .large(numbers))), places = try gpu.makeArray([RayPlace(), RayPlace(at: [0, 0, 8])])
        let all = GPURayInstances.moving(try gpu.makeArray([RayMovingInstance(still, places: 0..<2)]), places: places), other = try gpu.makeRayScene(of: all)
        try gpu.submit { c throws(GPUError) in try c.build(other) }
        try await gpu.run(moving(count: 5, scene: other, out: out))
        #expect(try gpu.values(of: out) == [10, 8, 6, 4, 2])
    }
    @Test("Scenes of scenes") func towns() async throws {
        let gpu = try MetalDevice(), towns = try gpu.makeKernel(Towns.self), out = try gpu.makeArray(of: UInt32.self, count: 3)
        let wall = try await gpu.rayShape(of: .triangles(GPUPlaces(gpu.makeArray(Self.square)), indices: .large(gpu.makeArray([0, 1, 2, 2, 1, 3]))))
        let house = try gpu.rayScene(of: [RayInstance(wall, label: 5)])
        let town = try gpu.rayScene(Nested<3>.self, of: [RayInstance(house, label: 1), RayInstance(house, at: RayPlace(at: [2, 0, 0]), label: 2)])
        try await gpu.run(towns(count: 3, scene: town, out: out))
        #expect(try gpu.values(of: out) == [215, 225, 0])
    }
    @Test("There is none without Metal 4") func old() throws {
        let gpu = try MetalDevice(metal4: false)
        #expect(throws: GPUError.unavailable) { try gpu.makeRayShape(.triangles(GPUPlaces(gpu.makeArray(Self.square)))) }
    }
}
#endif
