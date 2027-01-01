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

## Topics

### Devices

- ``GPUDevice``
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

### Pictures

- ``GPUTexture``
- ``GPUTextureDescriptor``
- ``GPUPixelFormat``
- ``GPUSamplerDescriptor``
- ``GPUSampler``
- ``GPUTargets``

### Shaders

- ``Kernel(group:precise:)``
- ``Drawing()``
- ``GPUPipelineDescriptor``
- ``GPUPipeline``
- ``GPUKernel``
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

- ``GPUScanPipeline``
- ``GPUMonoid``
- ``GPUCompactPipeline``
- ``GPUMatrixMultiplier``
