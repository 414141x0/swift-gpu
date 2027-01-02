// CMetalBytes/bytes.h
// The calls of Metal that take or give plain memory, and what its two generations have in common.
//
// Every pointer says how much it points to and that it isn't kept, so that Swift hands over spans and has nothing to check by itself.

#pragma once

#include <TargetConditionals.h>
#if __has_include(<Metal/Metal.h>)
#import <Metal/Metal.h>
#if __has_include(<IOSurface/IOSurfaceObjC.h>)
#import <IOSurface/IOSurfaceObjC.h>
#endif
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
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

/// Some bytes of a buffer that is only written to, so that Metal needn't be asked each time where they are. Whoever has one keeps the buffer.
typedef struct { uintptr_t start; long size; } metal_room;
static inline metal_room metal_open(id<MTLBuffer> _Nonnull of, long offset, long n) {
    long size = (long)of.length;
    if (offset < 0 || n < 0 || n > size || offset > size - n) __builtin_trap();
    return (metal_room){ (uintptr_t)of.contents + (uintptr_t)offset, n };
}
/// Copies bytes there, and stops the program if they don't fit.
static inline void metal_put(metal_room to, long offset, const void *_Nonnull __sized_by(n) bytes __noescape, long n) {
    if (offset < 0 || n < 0 || n > to.size || offset > to.size - n) __builtin_trap();
    memcpy(__unsafe_forge_bidi_indexable(char *, to.start + (uintptr_t)offset, n), bytes, (size_t)n);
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
/// Bytes of a buffer, from a place on. They are only there as long as `owner`, which has nothing else to do with them: the buffer must stay as long.
static inline void *_Nonnull __sized_by(n) metal_contents(const void *_Nonnull __sized_by(one) owner __lifetimebound, long one, id<MTLBuffer> _Nonnull of, long offset, long n) {
    (void)owner; (void)one;
    long size = (long)of.length;
    if (offset < 0 || n < 0 || n > size || offset > size - n) __builtin_trap();
    return (char *)of.contents + offset;
}
/// Memory of somebody else as a buffer. It has to begin at a page, and `done` is called when nobody needs it any more.
static inline id<MTLBuffer> _Nullable metal_adopt(id<MTLDevice> _Nonnull device, void *_Nonnull __sized_by(n) start, long n, bool tracks, void (^_Nonnull done)(void)) {
    if (n <= 0 || (uintptr_t)start % (uintptr_t)getpagesize() != 0) return nil;
    return [device newBufferWithBytesNoCopy:start length:(NSUInteger)n options:MTLResourceStorageModeShared | (tracks ? MTLResourceHazardTrackingModeTracked : MTLResourceHazardTrackingModeUntracked)
                                deallocator:^(void *_Nonnull p, NSUInteger size) { (void)p; (void)size; done(); }];
}
/// A file as a buffer that can only be read. Pages of it come into memory when somebody looks at them, and the system can let go of them again. `found` gets the buffer and how many bytes the file has.
static inline bool metal_map(id<MTLDevice> _Nonnull device, const void *_Nonnull __sized_by(n) path __noescape, long n, bool tracks, void (^_Nonnull __attribute__((noescape)) found)(id<MTLBuffer> _Nonnull, long)) {
    char name[4096];
    if (n <= 0 || n >= (long)sizeof name) return false;
    memcpy(name, path, (size_t)n);
    name[n] = 0;
    int file = open(__unsafe_forge_null_terminated(const char *, name), O_RDONLY | O_CLOEXEC);
    if (file < 0) return false;
    struct stat s;
    long page = getpagesize(), size = fstat(file, &s) == 0 && S_ISREG(s.st_mode) ? (long)s.st_size : 0, whole = (size + page - 1) / page * page;
    void *start = size > 0 ? mmap(NULL, (size_t)whole, PROT_READ, MAP_PRIVATE, file, 0) : MAP_FAILED;
    close(file);
    if (start == MAP_FAILED) return false;
    void *all = __unsafe_forge_bidi_indexable(void *, start, whole);
    id<MTLBuffer> made = metal_adopt(device, all, whole, tracks, ^{ munmap(all, (size_t)whole); });
    if (!made) { munmap(all, (size_t)whole); return false; }
    found(made, size);
    return true;
}
#if __has_include(<IOSurface/IOSurfaceObjC.h>) && !TARGET_OS_SIMULATOR
/// The memory of a surface as a buffer. `found` gets it, where the plane begins in it, and how many bytes a row and the plane have.
static inline bool metal_share(id<MTLDevice> _Nonnull device, IOSurface *_Nonnull surface, long plane, bool tracks, void (^_Nonnull __attribute__((noescape)) found)(id<MTLBuffer> _Nonnull, long, long, long)) {
    bool isPlanar = surface.planeCount > 0;
    if (plane < 0 || plane >= (isPlanar ? (long)surface.planeCount : 1)) return false;
    long page = getpagesize(), whole = ((long)surface.allocationSize + page - 1) / page * page;
    void *start = __unsafe_forge_bidi_indexable(void *, surface.baseAddress, whole);
    long offset = isPlanar ? (long)((uintptr_t)[surface baseAddressOfPlaneAtIndex:(NSUInteger)plane] - (uintptr_t)surface.baseAddress) : 0;
    long row = isPlanar ? (long)[surface bytesPerRowOfPlaneAtIndex:(NSUInteger)plane] : (long)surface.bytesPerRow, rows = isPlanar ? (long)[surface heightOfPlaneAtIndex:(NSUInteger)plane] : (long)surface.height;
    if (offset < 0 || row <= 0 || rows <= 0 || rows > (whole - offset) / row) return false;
    [surface incrementUseCount];
    id<MTLBuffer> made = metal_adopt(device, start, whole, tracks, ^{ [surface decrementUseCount]; });
    if (!made) { [surface decrementUseCount]; return false; }
    found(made, offset, row, rows * row);
    return true;
}
#endif
/// The number by which shaders know a texture, a sampler or whatever else there is.
static inline uint64_t metal_number(MTLResourceID n) { return n._impl; }

/// Shaders that were compiled already. If Metal doesn't take them, `failed` is told why.
static inline id<MTLLibrary> _Nullable metal_library(id<MTLDevice> _Nonnull device, const void *_Nonnull __sized_by(n) bytes __noescape, long n, void (^_Nonnull __attribute__((noescape)) failed)(NSString *_Nonnull)) {
    NSError *error = nil;
    id<MTLLibrary> made = [device newLibraryWithData:dispatch_data_create(bytes, (size_t)n, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT) error:&error];
    if (!made) failed(error.localizedDescription ?: @"Metal doesn't take it");
    return made;
}

NS_ASSUME_NONNULL_BEGIN
// The encoders of Metal 4 and those from before have nothing in common for the compiler, but many of their methods are the same. So they can be used as one of these.
// (Sizes are signed here, as Swift sees them in Metal itself.)
@protocol MetalJobs <NSObject>
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state;
- (void)dispatchThreads:(MTLSize)count threadsPerThreadgroup:(MTLSize)group NS_SWIFT_NAME(dispatchThreads(_:threadsPerThreadgroup:));
- (void)dispatchThreadgroups:(MTLSize)count threadsPerThreadgroup:(MTLSize)group NS_SWIFT_NAME(dispatchThreadgroups(_:threadsPerThreadgroup:));
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)list withRange:(NSRange)range NS_SWIFT_NAME(executeCommands(in:_:));
@end
@protocol MetalCopies <NSObject>
- (void)copyFromBuffer:(id<MTLBuffer>)from sourceOffset:(NSInteger)start toBuffer:(id<MTLBuffer>)to destinationOffset:(NSInteger)place size:(NSInteger)size
    NS_SWIFT_NAME(copy(from:sourceOffset:to:destinationOffset:size:));
- (void)copyFromBuffer:(id<MTLBuffer>)from sourceOffset:(NSInteger)start sourceBytesPerRow:(NSInteger)row sourceBytesPerImage:(NSInteger)image sourceSize:(MTLSize)size
             toTexture:(id<MTLTexture>)to destinationSlice:(NSInteger)slice destinationLevel:(NSInteger)level destinationOrigin:(MTLOrigin)origin
    NS_SWIFT_NAME(copy(from:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:to:destinationSlice:destinationLevel:destinationOrigin:));
- (void)copyFromTexture:(id<MTLTexture>)from sourceSlice:(NSInteger)slice sourceLevel:(NSInteger)level sourceOrigin:(MTLOrigin)origin sourceSize:(MTLSize)size
               toBuffer:(id<MTLBuffer>)to destinationOffset:(NSInteger)place destinationBytesPerRow:(NSInteger)row destinationBytesPerImage:(NSInteger)image
    NS_SWIFT_NAME(copy(from:sourceSlice:sourceLevel:sourceOrigin:sourceSize:to:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:));
- (void)generateMipmapsForTexture:(id<MTLTexture>)texture NS_SWIFT_NAME(generateMipmaps(for:));
@end
@protocol MetalDraws <NSObject>
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)state;
- (void)setDepthStencilState:(nullable id<MTLDepthStencilState>)state;
- (void)setStencilReferenceValue:(uint32_t)value;
- (void)setCullMode:(MTLCullMode)mode;
- (void)setViewport:(MTLViewport)viewport;
- (void)setScissorRect:(MTLScissorRect)rect;
- (void)drawPrimitives:(MTLPrimitiveType)shape vertexStart:(NSInteger)start vertexCount:(NSInteger)count instanceCount:(NSInteger)instances
    NS_SWIFT_NAME(drawPrimitives(type:vertexStart:vertexCount:instanceCount:));
- (void)drawMeshThreadgroups:(MTLSize)count threadsPerObjectThreadgroup:(MTLSize)object threadsPerMeshThreadgroup:(MTLSize)mesh
    NS_SWIFT_NAME(drawMeshThreadgroups(_:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:));
- (void)dispatchThreadsPerTile:(MTLSize)count NS_SWIFT_NAME(dispatchThreadsPerTile(_:));
- (void)setThreadgroupMemoryLength:(NSInteger)length offset:(NSInteger)offset atIndex:(NSInteger)index NS_SWIFT_NAME(setThreadgroupMemoryLength(_:offset:index:));
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)list withRange:(NSRange)range NS_SWIFT_NAME(executeCommands(in:_:));
- (void)endEncoding;
@end
static inline id<MetalJobs> metal_jobs(id<MTLComputeCommandEncoder> e) { return (id<MetalJobs>)e; }
static inline id<MetalCopies> metal_copies(id<MTLBlitCommandEncoder> e) { return (id<MetalCopies>)e; }
static inline id<MetalDraws> metal_draws(id<MTLRenderCommandEncoder> e) { return (id<MetalDraws>)e; }
#if !TARGET_OS_SIMULATOR
static inline id<MetalJobs> metal4_jobs(id<MTL4ComputeCommandEncoder> e) { return (id<MetalJobs>)e; }
static inline id<MetalCopies> metal4_copies(id<MTL4ComputeCommandEncoder> e) { return (id<MetalCopies>)e; }
static inline id<MetalDraws> metal4_draws(id<MTL4RenderCommandEncoder> e) { return (id<MetalDraws>)e; }
/// Hands work over, and has `done` told when the GPU is through with it: how long it took, and whether all went well.
static inline void metal4_commit(id<MTL4CommandQueue> queue, id<MTL4CommandBuffer> buffer, void (^NS_SWIFT_SENDABLE done)(bool isFine, double seconds)) {
    MTL4CommitOptions *options = [MTL4CommitOptions new];
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> f) { done(f.error == nil, f.GPUEndTime - f.GPUStartTime); }];
    [queue commit:&buffer count:1 options:options];
}
#endif
NS_ASSUME_NONNULL_END
#endif
