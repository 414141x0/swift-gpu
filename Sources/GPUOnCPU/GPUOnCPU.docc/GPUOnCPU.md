# ``GPUOnCPU``

Runs shaders on the cores of the processor.

## Overview

Whatever is written for `some GPUDevice` and needs only arrays and kernels works with a ``CPUDevice`` too:

```swift
let device = CPUDevice()
let numbers = try device.makeArray([1, 2, 3, 4] as [Float]), results = try device.makeArray(of: Float.self, count: 4)
try device.submit { c throws(GPUError) in try c.run(scale(count: 4, from: numbers, to: results, factor: 2)) }
```

Work is done when `submit` returns, so there is nothing to wait for.

### How it works

A shader is a program in `ShaderIR`. This module turns it into a list of steps, in which values have places in a room of registers. Each step is done for 32 threads at a time, which are a SIMD group, and threads that went another way keep what they had. The cores share the groups among themselves, and whoever is done takes more.

A job that multiplies matrices isn't done step by step. ``GPU/GPUWork/multiply(_:_:into:rows:inner:columns:matrices:)`` is one plain shader, and this device knows it when it sees it: then the matrix unit of the processor does the work, or its vectors if there is none.

### What it can't do

Textures, pictures, rays and lists of commands throw ``GPU/GPUError/unavailable``. Numbers with 64 bits behind the point don't exist, as on the GPU.

## Topics

- ``CPUDevice``
- ``CPUCommands``
