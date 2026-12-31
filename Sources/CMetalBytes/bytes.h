// CMetalBytes/bytes.h
// The calls of Metal that take or give plain memory.
//
// Every pointer says how much it points to and that it isn't kept, so that Swift hands over spans and has nothing to check by itself.

#pragma once

#include <TargetConditionals.h>
#if __has_include(<Metal/Metal.h>)
#import <Metal/Metal.h>
#include <lifetimebound.h>
#include <ptrcheck.h>
#include <stdbool.h>
#include <string.h>

/// Copies bytes into a buffer. Returns false, and does nothing, if they don't fit.
static inline bool metal_write(id<MTLBuffer> _Nonnull to, long offset, const void *_Nonnull __sized_by(n) bytes __noescape, long n) {
    long size = (long)to.length;
    if (offset < 0 || n < 0 || n > size || offset > size - n) return false;
    memcpy((char *)to.contents + offset, bytes, (size_t)n);
    return true;
}

/// Copies bytes out of a buffer. Returns false, and does nothing, if there aren't as many.
static inline bool metal_get(id<MTLBuffer> _Nonnull from, long offset, void *_Nonnull __sized_by(n) bytes __noescape, long n) {
    long size = (long)from.length;
    if (offset < 0 || n < 0 || n > size || offset > size - n) return false;
    memcpy(bytes, (const char *)from.contents + offset, (size_t)n);
    return true;
}

/// Whether so many rows are all there.
static inline bool metal_has(long n, long rowBytes, long step, long rows) {
    return n >= 0 && rowBytes > 0 && step >= rowBytes && rows > 0 && rows - 1 <= (n - rowBytes) / step && n >= rowBytes;
}
/// Copies rows of pixels of `size` bytes into a texture.
static inline bool metal_replace(id<MTLTexture> _Nonnull to, long x, long y, long width, long height, long size, long step, const void *_Nonnull __sized_by(n) bytes __noescape, long n) {
    if (x < 0 || y < 0 || width <= 0 || height <= 0 || x > (long)to.width - width || y > (long)to.height - height || !metal_has(n, width * size, step, height)) return false;
    [to replaceRegion:MTLRegionMake2D((NSUInteger)x, (NSUInteger)y, (NSUInteger)width, (NSUInteger)height) mipmapLevel:0 withBytes:bytes bytesPerRow:(NSUInteger)step];
    return true;
}
/// Copies all pixels of a texture, whose rows follow each other without gaps.
static inline bool metal_read(id<MTLTexture> _Nonnull from, long size, void *_Nonnull __sized_by(n) bytes __noescape, long n) {
    long row = (long)from.width * size;
    if (!metal_has(n, row, row, (long)from.height)) return false;
    [from getBytes:bytes bytesPerRow:(NSUInteger)row fromRegion:MTLRegionMake2D(0, 0, from.width, from.height) mipmapLevel:0];
    return true;
}
/// Gives both functions of a draw the same few bytes. Metal copies them, and takes 4096 at most.
static inline bool metal_set_arguments(id<MTLRenderCommandEncoder> _Nonnull to, const void *_Nonnull __sized_by(n) bytes __noescape, long n) {
    if (n <= 0 || n > 4096) return false;
    [to setVertexBytes:bytes length:(NSUInteger)n atIndex:0];
    [to setFragmentBytes:bytes length:(NSUInteger)n atIndex:0];
    return true;
}
static inline bool metal_set_job_arguments(id<MTLComputeCommandEncoder> _Nonnull to, const void *_Nonnull __sized_by(n) bytes __noescape, long n) {
    if (n <= 0 || n > 4096) return false;
    [to setBytes:bytes length:(NSUInteger)n atIndex:0];
    return true;
}
/// The same for functions that make meshes. Those that a pipeline doesn't have don't mind.
static inline bool metal_set_mesh_arguments(id<MTLRenderCommandEncoder> _Nonnull to, const void *_Nonnull __sized_by(n) bytes __noescape, long n) {
    if (n <= 0 || n > 4096) return false;
    [to setObjectBytes:bytes length:(NSUInteger)n atIndex:0];
    [to setMeshBytes:bytes length:(NSUInteger)n atIndex:0];
    [to setFragmentBytes:bytes length:(NSUInteger)n atIndex:0];
    return true;
}
/// Says what number `index` of a shader's constants is. All types it can be have four bytes or fewer.
static inline void metal_set_constant(MTLFunctionConstantValues *_Nonnull to, uint32_t bits, MTLDataType type, long index) {
    [to setConstantValue:&bits type:type atIndex:(NSUInteger)index];
}
/// Bytes of a buffer, from a place on. They are only there as long as `owner`, which has nothing else to do with them: the buffer must stay as long.
static inline void *_Nonnull __sized_by(n) metal_contents(const void *_Nonnull __sized_by(one) owner __lifetimebound, long one, id<MTLBuffer> _Nonnull of, long offset, long n) {
    (void)owner; (void)one;
    long size = (long)of.length;
    if (offset < 0 || n < 0 || n > size || offset > size - n) __builtin_trap();
    return (char *)of.contents + offset;
}
/// The number by which shaders know a texture.
static inline uint64_t metal_address(id<MTLTexture> _Nonnull t) { return t.gpuResourceID._impl; }
static inline uint64_t metal_sampler_address(id<MTLSamplerState> _Nonnull s) { return s.gpuResourceID._impl; }
#endif
