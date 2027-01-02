// GPUMetal/MetalRates.swift
// Pictures that are drawn with fewer pixels where nobody looks so closely.

#if canImport(Metal)
public import GPU
import Metal

extension MetalDevice: GPURateDevice {
    public func makeRateMap(width: Int, height: Int, _ layers: [GPURates]) throws(GPUError) -> GPURateMap {
        guard !layers.isEmpty, device.supportsRasterizationRateMap(layerCount: layers.count) else { throw .unavailable }
        let d = MTLRasterizationRateMapDescriptor(screenSize: MTLSize(width: width, height: height, depth: 0))
        for (i, l) in layers.enumerated() {
            guard !l.across.isEmpty, !l.down.isEmpty else { throw .badArguments("There have to be rates in both directions.") }
            let layer = MTLRasterizationRateLayerDescriptor(sampleCount: MTLSize(width: l.across.count, height: l.down.count, depth: 0))
            for (k, x) in l.across.enumerated() { layer.horizontal[k] = Float(x) }
            for (k, x) in l.down.enumerated() { layer.vertical[k] = Float(x) }
            d.setLayer(layer, at: i)
        }
        guard let map = device.makeRasterizationRateMap(descriptor: d) else { throw .badArguments("The GPU can't draw with these rates.") }
        let data = try makeArray(of: UInt8.self, count: map.parameterDataSizeAndAlign.size), p = try place(data)
        map.copyParameterData(buffer: p.buffer, offset: p.offset)
        let drawn = layers.indices.map { let s = map.physicalSize(layer: $0); return SIMD2(s.width, s.height) }
        return GPURateMap(id: rateMaps.insert(map), width: width, height: height, drawn: drawn, data: data)
    }
    public func release(_ map: GPURateMap) { if rateMaps.remove(map.id) != nil { release(map.data) } }
}
#endif
