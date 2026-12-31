# ``GPU``

Typed memory, textures, shaders, and work for a GPU.

## Overview

A shader gets one struct, and that struct can have pointers and textures in it. So there is nothing to bind: make a ``GPUArray``, name it among the ``GPUArguments``, and submit a ``GPUJob`` or a ``GPUDraw``.

```swift
let corners = try gpu.temporary(points.span)
let draw = GPUDraw(pipeline, instanceCount: 1, GPUArguments(corners, SIMD4<Float>(1, 0, 0, 1)))
let ticket = try gpu.submit([GPUPass(target: target, clearColor: [0, 0, 0, 1], draws: [draw])])
try await gpu.finish(ticket)
```

``GPUDevice/submit(_:)-(GPUDevice.Commands)`` returns at once with a ``GPUTicket``. Wait for it before you read what was computed, or change memory that the GPU reads. For data that is new in each frame, ``GPUDevice/temporary(_:)-(RawSpan)`` spares you that.

This module knows no particular GPU. Write functions for `some GPUDevice`, and pass a `MetalDevice` from the module `GPUMetal`.

### Work that orders itself

With ``GPUUniqueArray``, memory has one owner, and jobs say what they read and write. ``GPUDevice/perform(_:meanwhile:)`` runs them in the order that follows, and as many as possible at the same time.

```swift
try await gpu.perform { work throws(GPUError) in
    try work.run(blur, count: n) { $0.reads(picture); $0.writes(&smooth) }
    try work.run(sharpen, count: n) { $0.reads(picture); $0.reads(smooth); $0.writes(&result) }
}
```

## Topics

### Devices

- ``GPUDevice``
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

### Pictures

- ``GPUTexture``
- ``GPUTextureDescriptor``
- ``GPUPixelFormat``
- ``GPUSamplerDescriptor``
- ``GPUSampler``
- ``GPUTargets``

### Shaders

- ``GPUPipelineDescriptor``
- ``GPUPipeline``
- ``GPUKernel``
- ``GPUConstant``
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
