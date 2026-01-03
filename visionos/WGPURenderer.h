//
//  WGPURenderer.h
//  test4
//
//  WebGPU-based renderer using wgpu-native with Metal interop
//

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <simd/simd.h>

NS_ASSUME_NONNULL_BEGIN

static const NSInteger kWGPUMaxBuffersInFlight = 3;

#pragma mark - WGPUDrawableTarget

@interface WGPUDrawableTarget : NSObject

@property (nonatomic, assign) uint64_t lastUsedFrameIndex;

- (instancetype)initWithDevice:(id<MTLDevice>)device;
- (void)updateBufferStateWithUniformBufferIndex:(NSInteger)uniformBufferIndex frameIndex:(uint64_t)frameIndex;
- (void)updateViewProjectionArrayWithViewProjectionMatrix0:(matrix_float4x4)vp0
                                     viewProjectionMatrix1:(matrix_float4x4)vp1
                                                 viewCount:(NSInteger)viewCount;
- (const float *)viewProjectionData;

@end

#pragma mark - WGPURenderer

@interface WGPURenderer : NSObject

@property (nonatomic, strong, readonly) id<MTLDevice> device;
@property (nonatomic, strong, readonly) id<MTLSharedEvent> endFrameEvent;

@property (nonatomic, assign) uint64_t committedFrameIndex;
@property (nonatomic, assign) NSInteger uniformBufferIndex;
@property (nonatomic, assign) float rotation;

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                            colorFormat:(MTLPixelFormat)colorFormat
                            depthFormat:(MTLPixelFormat)depthFormat
                              viewCount:(NSInteger)viewCount
                                  error:(NSError **)error;

- (void)updateDynamicBufferStateWithFrameIndex:(uint64_t)frameIndex;
- (void)updateGameState;

- (void)renderWithColorTexture:(id<MTLTexture>)colorTexture
                  depthTexture:(id<MTLTexture>)depthTexture
         renderTargetArrayLength:(NSInteger)renderTargetArrayLength
                  drawableTarget:(WGPUDrawableTarget *)drawableTarget
                       viewports:(NSArray<NSValue *> *)viewports
                       viewCount:(NSInteger)viewCount
               completionHandler:(void (^)(id<MTLCommandBuffer>))completionHandler;

@end

NS_ASSUME_NONNULL_END
