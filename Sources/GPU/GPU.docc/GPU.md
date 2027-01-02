# ``GPU``

Typed memory, textures, shaders, and work for a GPU.

## Overview

A shader is a struct, and its arguments are what is in it. ``Kernel(group:precise:)`` and ``Drawing()`` write down both sides: what the shader asks for, and how the program calls it. So there is nothing to bind, and what doesn't fit doesn't compile.

```swift
@Kernel struct Scale {
    let from: Reads<Float>, to: Writes<Float>, factor: float
    func body(_ thread: KernelInputs) { to[thread.own] = from[thread.index] * factor }
}
let scale = try gpu.makeKernel(Scale.self)
let ticket = try gpu.submit { c throws(GPUError) in try c.run(scale(count: n, from: numbers, to: results, factor: 2)) }
try await gpu.finish(ticket)
```

Shaders that are only closures work as well. They get ``GPUArguments`` in the order in which they ask for them.

``GPUDevice/submit(_:)-(GPUDevice.Commands)`` returns at once with a ``GPUTicket``. Wait for it before you read what was computed, or change memory that the GPU reads. For data that is new in each frame, ``GPUDevice/temporary(_:)-(RawSpan)`` spares you that.

This module knows no particular GPU. Write functions for `some GPUDevice`, and pass a `MetalDevice` from the module `GPUMetal`.

### Work that orders itself

With ``GPUUniqueArray``, memory has one owner, and the types of a shader say what it reads and writes. ``GPUDevice/perform(_:meanwhile:)`` runs jobs in the order that follows, and as many as possible at the same time.

```swift
try await gpu.perform { work throws(GPUError) in
    try work.run(blur(count: n, from: picture, to: &smooth))
    try work.run(sharpen(count: n, from: picture, smooth: smooth, to: &result))
}
```

### Three ways to a job

Written where it is needed, with ``GPUWork/run(count:group:precise:named:_:)``. As a struct with ``Kernel(group:precise:)``, if it is used in several places. Or as a part of a ``GPUPlan``, which does many jobs again and again without thinking of them anew.

### Other modules

`GPURays` has shapes and scenes for rays, `GPUTensors` has memory with several indices, and `GPULists` has draws and jobs that shaders write. `GPUOnCPU` has a device that runs kernels on the cores of the processor. A device says what it can do by the protocols that it conforms to: ``GPUTileDevice``, and those of these modules.

## Topics

### Devices

- ``GPUDevice``
- ``GPUAbilities``
- ``GPUQueue``
- ``GPUError``

### Memory

- ``GPUArray``
- ``GPUPointer``
- ``GPUArena``

### Memory with an owner

- ``GPUUniqueArray``
- ``GPUUniqueTexture``
- ``GPUWork``
- ``GPUAccess``
- ``GPUOwnedJob``
- ``GPUThread``
- ``GPUPlan``
- ``GPUReplacements``
- ``GPUDirections``

### Pictures

- ``GPUTexture``
- ``GPUTextureDescriptor``
- ``GPUPixelFormat``
- ``GPUSamplerDescriptor``
- ``GPUSampler``
- ``GPUTargets``
- ``GPURates``
- ``GPURateMap``
- ``GPURateDevice``

### On the chip

- ``GPUTile``
- ``GPUTileKernel``
- ``GPUTileDevice``
- ``GPUTileDrawing``

### Shaders

- ``Kernel(group:precise:)``
- ``Drawing()``
- ``GPUPipelineDescriptor``
- ``GPUPipeline``
- ``GPUKernel``
- ``GPUKernelDescriptor``
- ``GPUFunctions``
- ``GPUBlending``

### Arguments

- ``GPUArguments``
- ``GPUValue``
- ``GPUShape``

### Work

- ``GPUCommands``
- ``GPUDrawing``
- ``GPUJob``
- ``GPUDraw``
- ``GPUDepth``
- ``GPUStencil``
- ``GPUCompare``
- ``GPUPass``
- ``GPUCount``
- ``GPUTicket``

### What others are made of

- ``GPUMatrices``
- ``GPUScanPipeline``
- ``GPUMonoid``
- ``GPUCompactPipeline``
