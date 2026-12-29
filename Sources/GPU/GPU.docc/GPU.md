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

## Topics

### Devices

- ``GPUDevice``
- ``GPUError``

### Memory

- ``GPUArray``
- ``GPUPointer``
- ``GPUArena``

### Pictures

- ``GPUTexture``
- ``GPUPixelFormat``

### Shaders

- ``GPUPipelineDescriptor``
- ``GPUPipeline``
- ``GPUKernel``

### Arguments

- ``GPUArguments``
- ``GPUValue``
- ``GPUShape``

### Work

- ``GPUCommands``
- ``GPUDrawing``
- ``GPUJob``
- ``GPUDraw``
- ``GPUPass``
- ``GPUCount``
- ``GPUTicket``

### Data-Parallel Primitives

- ``GPUMonoid``
- ``GPUScanPipeline``
- ``GPUCompactPipeline``
- ``GPUCompactedIndices``
