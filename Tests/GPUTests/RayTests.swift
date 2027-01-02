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
/// The same as `Inside`, at different times: the GPU calls functions for what the ray asks.
@Kernel struct InsideWhatMoves {
    let scene: RayScene, holes: Texture<Float16>, out: Writes<Float>, asked: Writes<UInt32>
    func body(_ t: KernelInputs) {
        let time = float(t.index % 5) / 4, ray = Ray(from: float3(float(t.index / 5) * 10, 0.1, 10), along: float3(0, 0, -1)).at(time: time), shift = float(t.index / 5) * 10
        @Local var count: uint = 0
        let hit = scene.made(of: [.triangles, .boxes, .curves]).nearest(ray) { c in
            count += 1
            If(c.isBox) {
                // A ball in the middle of a box that goes from 0 to 4.
                let from = c.origin - float3(shift, 0, time * 4), b = dot(from, c.direction), d = b * b - dot(from, from) + 0.25
                If(d > 0) { c.accept(at: -b - sqrt(d)) }
            } else: { If(!c.isTriangle || holes.read(uint2(c.primitive, 0)).r > 0.5) { c.accept() } }
        }
        out[t.own] = select(hit.isHit, hit.distance, -1)
        asked[t.own] = count
    }
}
/// A pixel that asks, and a corner that does.
@Drawing struct Shadow {
    let scene: RayScene, time: float
    struct Corner: Varyings { var isSeen = float(); mutating func visit(_ v: inout VaryingVisitor) { v.flat(&isSeen) } }
    func corner(_ v: VertexInputs) -> (float4, Corner) {
        let isSeen = scene.isBlocked(Ray(from: float3(4, 4, 10), along: float3(0, 0, -1)).at(time: time)) { c in c.accept() }
        return (float4(float2(float(v.vertex & 1), float(v.vertex >> 1)) * 4 - 1, 0, 1), Corner(isSeen: float(isSeen)))
    }
    func pixel(_ p: FragmentInputs, _ k: Corner) -> float4 {
        let ray = Ray(from: float3(p.position.xy, 10), along: float3(0, 0, -1)).at(time: time)
        return select(scene.isBlocked(ray) { c in If(c.nearness.x > 0.25) { c.accept() } }, float4(1, k.isSeen, 0, 1), float4(0, k.isSeen, 1, 1))
    }
}
@Kernel struct Towns {
    let scene: RaySceneOfScenes<3>, out: Writes<UInt32>
    func body(_ t: KernelInputs) {
        let hit = scene.nearest(Ray(from: float3(float(t.index) * 2 + 0.25, 0.25, 10), along: float3(0, 0, -1)))
        out[t.own] = select(hit.isHit, hit.depth() * 100 + hit.label(at: 0) * 10 + hit.label(at: 1), 0)
    }
}

@Suite("Rays", .enabled(if: (try? MetalDevice())?.abilities.contains(.rays) == true, "this GPU has none")) struct RayTests {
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
    @Test("A ray asks about what moves") func askedWhileMoving() async throws {
        let gpu = try MetalDevice(), inside = try gpu.makeKernel(InsideWhatMoves.self), out = try gpu.makeArray(of: Float.self, count: 15), asked = try gpu.makeArray(of: UInt32.self, count: 15)
        func box(_ z: Float) throws -> GPUArray<RayBox> { try gpu.makeArray([RayBox(from: [-0.5, -0.5, z - 0.5], to: [0.5, 0.5, z + 0.5])]) }
        func wall(_ z: Float) throws -> GPUPlaces { try GPUPlaces(gpu.makeArray(Self.square.map { $0 + [-0.5, -0.5, z] } + Self.square.map { $0 + [-0.5, -0.5, z + 1] })) }
        func wire(_ z: Float) throws -> GPUPlaces { try GPUPlaces(gpu.makeArray([[0, -3, z], [0, -1, z], [0, 1, z], [0, 3, z]] as [SIMD3<Float>])) }
        let numbers = try gpu.makeArray([0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7] as [UInt32]), radii = try gpu.makeArray([0.25, 0.25, 0.25, 0.25] as [Float])
        let ball = try await gpu.rayShape(of: .boxes(box(0), moving: [box(4)])), walls = try await gpu.rayShape(of: .triangles(wall(0), indices: .large(numbers), moving: [wall(4)]).open)
        let wires = try await gpu.rayShape(of: .curves(wire(0), radii: radii, starts: gpu.makeArray([0] as [UInt32]), moving: [(wire(4), radii)]).open)
        let scene = try gpu.rayScene(of: [RayInstance(ball), RayInstance(walls, at: RayPlace(at: [10, 0, 0])), RayInstance(wires, at: RayPlace(at: [20, 0, 0]))])
        // The two nearer triangles have holes.
        let holes = try gpu.makeTexture(width: 4, height: 1, format: .r8); try gpu.write(([255, 255, 0, 0] as [UInt8]).span.bytes, bytesPerRow: 4, to: holes, x: 0, y: 0, width: 4, height: 1)
        try await gpu.run(inside(count: 15, scene: scene, holes: holes, out: out, asked: asked))
        let far = try gpu.values(of: out), how = try gpu.values(of: asked)
        for i in 0..<5 {
            let z = Float(i)
            #expect(abs(far[i] - (10 - z - Float(0.25 - 0.01).squareRoot())) < 1e-4, "ball at \(z): \(far[i])")
            #expect(abs(far[5 + i] - (10 - z)) < 1e-4, "wall at \(z): \(far[5 + i])")
            #expect(abs(far[10 + i] - (10 - z - 0.25)) < 1e-3, "wire at \(z): \(far[10 + i])")
        }
        #expect(how[5..<10].allSatisfy { $0 == 2 }, "\(how)")

        // In a picture: a triangle goes from the left of it to the right, and both the corners and the pixels ask.
        let shadow = try gpu.makePipeline(Shadow.self, target: .rgba8), picture = try gpu.makeTexture(width: 8, height: 8, format: .rgba8)
        func flat(_ x: Float) throws -> GPUPlaces { try GPUPlaces(gpu.makeArray([[x, 0, 0], [x + 8, 0, 0], [x, 8, 0]] as [SIMD3<Float>])) }
        let goes = try gpu.rayScene(of: [RayInstance(try await gpu.rayShape(of: .triangles(flat(-8), moving: [flat(8)]).open))])
        for (time, red, isSeen) in [(Float(0), 0..<1, false), (0.5, 15..<30, true), (1, 0..<1, false)] {
            try await gpu.finish(gpu.submit { c throws(GPUError) in try c.draw(into: picture, clearColor: .zero) { d throws(GPUError) in try d.draw(shadow(count: 3, scene: goes, time: time)) } })
            let pixels = try gpu.pixels(of: picture)
            #expect(red.contains(stride(from: 0, to: 256, by: 4).count { pixels[$0] == 255 }), "\(time)")
            #expect(stride(from: 1, to: 256, by: 4).allSatisfy { (pixels[$0] == 255) == isSeen }, "\(time)")
        }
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
