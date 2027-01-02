// GPURays/Rays.swift
// What rays can hit: shapes, and scenes made of them. The GPU puts them in an order in which a ray finds its way quickly, and shaders ask with `ShaderRays`.

public import GPU
public import ShaderRays
import Shaders

/// A shape or a scene, as the device knows it. It is a handle, and the device keeps it until it is released.
public struct GPURayTarget<Level: RayLevel>: BitwiseCopyable, Sendable {
    public let id: UInt32, address: UInt64
    /// Devices make them.
    @inlinable public init(id: UInt32, address: UInt64) { self.id = id; self.address = address }
}
public typealias GPURayShape = GPURayTarget<OneShape>
public typealias GPURayScene = GPURayTarget<ManyShapes>

extension GPURayTarget: GPUValue { @inlinable public func append(to a: inout GPUArguments) { a.append(handle: address, of: RayTarget<Level>.handleType) } }
extension RayTarget: GPUArgument { public typealias Given = GPURayTarget<Level> }
extension RayInstance {
    /// A shape, or a scene inside of another, at a place.
    public init<Level: RayLevel>(_ target: GPURayTarget<Level>, at place: RayPlace = RayPlace(), label: UInt32 = 0, mask: UInt32 = 0xFF, look: RayLook = []) {
        self.init(Stored<RayTarget<Level>>(id: target.address), at: place, label: label, mask: mask, look: look)
    }
}
extension RayMovingInstance {
    /// A shape that moves. `places` says which of the scene's places are its own.
    public init<Level: RayLevel>(_ target: GPURayTarget<Level>, places: Range<Int>, from start: Float = 0, to end: Float = 1, label: UInt32 = 0, mask: UInt32 = 0xFF, look: RayLook = []) {
        self.init(Stored<RayTarget<Level>>(id: target.address), places: places, from: start, to: end, label: label, mask: mask, look: look)
    }
}

// MARK: What shapes are made of

/// Places in space: an array of them, or a field of each struct in an array.
public struct GPUPlaces: Sendable {
    public enum Number: Sendable { case float, half }
    public let array: GPUArray<UInt8>, stride: Int, count: Int, number: Number

    public init(_ a: GPUArray<SIMD3<Float>>) { self.init(a, stride: 16, .float) }
    public init(_ a: GPUArray<SIMD3<Float16>>) { self.init(a, stride: 8, .half) }
    /// Three numbers for each, without gaps.
    public init(packed a: GPUArray<Float>) { self.init(a, stride: 12, .float) }
    /// `GPUPlaces(vertices, \.position)`.
    @_transparent public init<T>(_ a: GPUArray<T>, _ field: KeyPath<T, SIMD3<Float>>) { self.init(a, at: MemoryLayout<T>.offset(of: field) ?? 0) }
    @usableFromInline init<T>(_ a: GPUArray<T>, at offset: Int) { self.init(a.bound(to: UInt8.self)[min(offset, a.byteCount)...], stride: MemoryLayout<T>.stride, count: a.count, .float) }
    private init<T>(_ a: GPUArray<T>, stride: Int, _ n: Number) { let b = a.bound(to: UInt8.self); self.init(b, stride: stride, count: b.count / stride, n) }
    private init(_ a: GPUArray<UInt8>, stride: Int, count: Int, _ n: Number) { array = a; self.stride = stride; self.count = count; number = n }
}

/// How curves go through or along their points.
public enum GPUCurve: UInt8, Sendable {
    /// Straight, with two points for each part.
    case lines
    /// With three or four points for each part, of which the last is the first of the next.
    case quadraticBezier, cubicBezier
    /// Smooth all along. Each part shares all but one of its points with the next.
    case quadraticSpline, cubicSpline
    /// The same, and through all points but the first and the last.
    case through

    public var pointsInPart: Int { switch self { case .lines: 2; case .quadraticBezier, .quadraticSpline: 3; case .cubicBezier, .cubicSpline, .through: 4 } }
}
public enum GPUCurveEnd: UInt8, Sendable { case open, flat, round }

/// Triangles, boxes or curves for a shape.
///
///     GPURayGeometry.triangles(GPUPlaces(corners), indices: .large(numbers)).with(colours)
public struct GPURayGeometry: Sendable {
    public enum Kind: Sendable {
        case triangles([GPUPlaces], indices: GPUDraw.Indices?)
        case boxes([GPUArray<RayBox>])
        /// The thickness of each point, and the numbers of the points with which parts begin.
        case curves([GPUPlaces], radii: [GPUArray<Float>], starts: GPUArray<UInt32>, GPUCurve, isFlat: Bool, ends: GPUCurveEnd)
    }
    public var kind: Kind
    /// Whether it stops every ray. What is open is asked about in the shader, which takes longer.
    public var isOpaque = true
    /// Whether the shader is asked about each triangle only once. Without that, it may be asked again for the same one.
    public var asksOnce = false
    /// A value for each triangle, box or part of a curve, which the shader gets with a hit: see `RayHit.data`.
    public private(set) var data: GPUArray<UInt8>?, dataStride = 0
    public init(_ kind: Kind) { self.kind = kind }

    /// - Parameter moving: Where the corners are later on. They go there evenly, and rays say at which time they look.
    public static func triangles(_ corners: GPUPlaces, indices: GPUDraw.Indices? = nil, moving: [GPUPlaces] = []) -> Self { Self(.triangles([corners] + moving, indices: indices)) }
    public static func boxes(_ boxes: GPUArray<RayBox>, moving: [GPUArray<RayBox>] = []) -> Self { Self(.boxes([boxes] + moving)) }
    /// - Parameters:
    ///   - starts: With which point each part begins.
    ///   - isFlat: Whether they are ribbons that always face the ray, which is quicker, and not tubes.
    ///   - moving: Where the points are later on, and how thick.
    public static func curves(_ points: GPUPlaces, radii: GPUArray<Float>, starts: GPUArray<UInt32>, _ curve: GPUCurve = .through, isFlat: Bool = false, ends: GPUCurveEnd = .open, moving: [(points: GPUPlaces, radii: GPUArray<Float>)] = []) -> Self {
        Self(.curves([points] + moving.map { $0.points }, radii: [radii] + moving.map { $0.radii }, starts: starts, curve, isFlat: isFlat, ends: ends))
    }
    public var open: Self { var g = self; g.isOpaque = false; return g }
    public func with<T>(_ values: GPUArray<T>) -> Self { var g = self; g.data = values.bound(to: UInt8.self); g.dataStride = MemoryLayout<T>.stride; return g }
}

/// What a scene is made of.
public enum GPURayInstances: Sendable {
    case still(GPUArray<RayInstance>)
    /// Each has some of the places, one after the other.
    case moving(GPUArray<RayMovingInstance>, places: GPUArray<RayPlace>)
    public var count: Int { switch self { case .still(let a): a.count; case .moving(let a, _): a.count } }
}

/// What matters most about a shape or a scene.
public struct GPURayUse: OptionSet, Sendable {
    public let rawValue: UInt8
    public init(rawValue: UInt8) { self.rawValue = rawValue }
    /// It changes a little and often, and is then refit instead of built.
    public static let changes = GPURayUse(rawValue: 1)
    /// It is built often, and isn't looked at much.
    public static let isBuiltOften = GPURayUse(rawValue: 2)
    /// Rays have to be quick, whatever that costs in memory and time.
    public static let isSeenOften = GPURayUse(rawValue: 4)
    /// It has to be small.
    public static let isSmall = GPURayUse(rawValue: 8)
    /// More than 2²⁸ triangles, 2²⁴ geometries or instances. Masks have 32 bits then. Shaders have to say so as well.
    public static let isHuge = GPURayUse(rawValue: 16)
}

// MARK: Building

/// A GPU that can follow rays.
///
///     let tree = try await gpu.rayShape(of: .triangles(GPUPlaces(corners), indices: .large(numbers)))
///     let forest = try await gpu.rayScene(of: seeds.map { RayInstance(tree, at: RayPlace(at: $0)) })
///     try await gpu.run(paint(count: SIMD2(width, height), forest: forest, picture: picture))
public protocol GPURayDevice: GPUDevice where Commands: GPURayCommands {
    /// Room for a shape that is built of these. Nothing is in it until it is built.
    func makeRayShape(_ geometry: [GPURayGeometry], _ use: GPURayUse) throws(GPUError) -> GPURayShape
    /// Room for a scene of so many shapes at most.
    func makeRayScene<Level: SceneLevel>(_ level: Level.Type, of instances: GPURayInstances, _ use: GPURayUse) throws(GPUError) -> GPURayTarget<Level>
    /// Room for what fits into so many bytes.
    func makeRayTarget<Level: RayLevel>(_ level: Level.Type, byteCount: Int) throws(GPUError) -> GPURayTarget<Level>
    func byteCount<Level: RayLevel>(of target: GPURayTarget<Level>) throws(GPUError) -> Int
    /// Gives it back, as soon as the GPU doesn't work with it any more. Scenes don't keep their shapes.
    func release<Level: RayLevel>(_ target: GPURayTarget<Level>)
}
/// Commands that build. They see what was written before, and what comes after them sees what they have built.
public protocol GPURayCommands: GPUCommands {
    /// Builds a shape of what is in its arrays now, or of others that aren't larger.
    /// - Parameter refits: Whether what is there is only fitted to what has moved.
    mutating func build(_ shape: GPURayShape, of geometry: [GPURayGeometry]?, refits: Bool) throws(GPUError)
    /// - Parameter count: How many of the instances there are, if the GPU has to look that up.
    mutating func build<Level: SceneLevel>(_ scene: GPURayTarget<Level>, of instances: GPURayInstances?, count: GPUArray<UInt32>?, refits: Bool) throws(GPUError)
    /// Writes down how many bytes would be enough.
    mutating func measure<Level: RayLevel>(_ target: GPURayTarget<Level>, into bytes: GPUArray<UInt64>) throws(GPUError)
    /// Puts it into one that has just enough room.
    mutating func pack<Level: RayLevel>(_ target: GPURayTarget<Level>, into small: GPURayTarget<Level>) throws(GPUError)
}
extension GPURayCommands {
    @inlinable public mutating func build(_ shape: GPURayShape, of geometry: [GPURayGeometry]? = nil) throws(GPUError) { try build(shape, of: geometry, refits: false) }
    @inlinable public mutating func build<Level: SceneLevel>(_ scene: GPURayTarget<Level>, of instances: GPURayInstances? = nil, count: GPUArray<UInt32>? = nil) throws(GPUError) { try build(scene, of: instances, count: count, refits: false) }
    /// Fits it to what has moved. That is quicker than to build it, but rays take longer the more has changed. It has to have been made for that, with `.changes`.
    @inlinable public mutating func refit(_ shape: GPURayShape, of geometry: [GPURayGeometry]? = nil) throws(GPUError) { try build(shape, of: geometry, refits: true) }
    @inlinable public mutating func refit<Level: SceneLevel>(_ scene: GPURayTarget<Level>, of instances: GPURayInstances? = nil) throws(GPUError) { try build(scene, of: instances, count: nil, refits: true) }
}
extension GPUWork where Commands: GPURayCommands {
    @inlinable public mutating func build(_ shape: GPURayShape, of geometry: [GPURayGeometry]? = nil) throws(GPUError) { try alone { c throws(GPUError) in try c.build(shape, of: geometry) } }
    @inlinable public mutating func build<Level: SceneLevel>(_ scene: GPURayTarget<Level>, of instances: GPURayInstances? = nil) throws(GPUError) { try alone { c throws(GPUError) in try c.build(scene, of: instances) } }
    @inlinable public mutating func refit(_ shape: GPURayShape, of geometry: [GPURayGeometry]? = nil) throws(GPUError) { try alone { c throws(GPUError) in try c.refit(shape, of: geometry) } }
    @inlinable public mutating func refit<Level: SceneLevel>(_ scene: GPURayTarget<Level>, of instances: GPURayInstances? = nil) throws(GPUError) { try alone { c throws(GPUError) in try c.refit(scene, of: instances) } }
}
extension GPURayDevice {
    @inlinable public func makeRayShape(_ geometry: GPURayGeometry..., use: GPURayUse = []) throws(GPUError) -> GPURayShape { try makeRayShape(geometry, use) }
    @inlinable public func makeRayScene(of instances: GPURayInstances, use: GPURayUse = []) throws(GPUError) -> GPURayScene { try makeRayScene(ManyShapes.self, of: instances, use) }

    /// A shape, built and made as small as it can be.
    public func rayShape(of geometry: GPURayGeometry..., use: GPURayUse = []) async throws(GPUError) -> GPURayShape {
        let large = try makeRayShape(geometry, use), size = try makeArray(of: UInt64.self, count: 1)
        defer { release(size) }
        try await finish(submit { c throws(GPUError) in try c.build(large); try c.measure(large, into: size) })
        // One that will be refit keeps its room.
        if use.contains(.changes) { return large }
        let small = try makeRayTarget(OneShape.self, byteCount: Int(values(of: size)[0]))
        try submit { c throws(GPUError) in try c.pack(large, into: small) }
        release(large)
        return small
    }
    /// A scene, built. What comes after this sees it. To change it, build it again with other instances.
    public func rayScene(of instances: [RayInstance], use: GPURayUse = []) throws(GPUError) -> GPURayScene { try rayScene(ManyShapes.self, of: instances, use: use) }
    /// A scene of scenes: `gpu.rayScene(Nested<3>.self, of: houses)`.
    public func rayScene<Level: SceneLevel>(_ level: Level.Type, of instances: [RayInstance], use: GPURayUse = []) throws(GPUError) -> GPURayTarget<Level> {
        let all = try temporary(instances.span), scene = try makeRayScene(level, of: .still(all), use)
        try submit { c throws(GPUError) in try c.build(scene) }
        return scene
    }
}

/// A shape or a scene that is given back when nobody has it any more. See ``GPUUniqueArray``.
public struct GPUUniqueRayTarget<Level: RayLevel, Device: GPURayDevice>: ~Copyable {
    private let device: Device
    public let target: GPURayTarget<Level>
    public init(_ target: GPURayTarget<Level>, of device: Device) { self.target = target; self.device = device }
    deinit { device.release(target) }
}
extension GPUThread {
    /// What rays are asked about: `t.reads(scene).nearest(ray)`. It has to be built before, in an earlier submission.
    public mutating func reads<Level: RayLevel, D: GPURayDevice>(_ target: borrowing GPUUniqueRayTarget<Level, D>) -> RayTarget<Level> { reads(target.target) }
    public mutating func reads<Level: RayLevel>(_ target: GPURayTarget<Level>) -> RayTarget<Level> { value(target) }
}
