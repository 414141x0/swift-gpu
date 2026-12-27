# ``GPU``

Memory with addresses, pictures, shaders, and draws that say what they read.

## Overview

A shader gets one struct, and that struct can have pointers and pictures in it. So there is nothing to bind: write data into a ``GPUBuffer``, put its address into ``GPUArguments``, and hand over a ``GPUDraw``.

```swift
var arguments = GPUArguments()                    // struct Arguments {
arguments.append(buffer.address)                  //     const device float4* corners;
arguments.append(SIMD4<Float>(1, 0, 0, 1))        //     float4 color;
                                                  // };
let draw = GPUDraw(pipeline, instanceCount: 1, arguments: arguments, buffers: [buffer])
let ticket = try gpu.submit([GPUPass(target: target, clearColor: [0, 0, 0, 1], draws: [draw])])
```

``GPUDevice/submit(_:)`` returns at once with a ``GPUTicket``. Wait for it before reading pixels or changing memory that the GPU reads; ``GPUFrameBuffer`` does that bookkeeping for data that is new in each frame.

This module knows no particular GPU. Write functions for `some GPUDevice`, and pass a `MetalDevice` from the module `GPUMetal`.

## Topics

### Devices

- ``GPUDevice``
- ``GPUError``

### Memory

- ``GPUBuffer``
- ``GPUAddress``
- ``GPUArena``
- ``GPUFrameBuffer``

### Pictures

- ``GPUTexture``
- ``GPUPixelFormat``

### Shaders

- ``GPUPipelineDescriptor``
- ``GPUPipeline``
- ``GPUKernel``
- ``GPUArguments``

### Drawing

- ``GPUDraw``
- ``GPUPass``
- ``GPUJob``
- ``GPUTicket``
