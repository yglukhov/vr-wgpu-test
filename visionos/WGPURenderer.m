//
//  WGPURenderer.m
//  test4
//
//  WebGPU-based renderer using wgpu-native with Metal interop
//  Uses SharedRenderer for cross-platform quad rendering
//

#import "WGPURenderer.h"
// wgpu-native C API (from wgpu-native/ffi)
#import "wgpu.h"
#import "wgpu_metal_interop.h"
// Shared renderer
#import "shared_renderer.h"
#import <TargetConditionals.h>

// Callback context for async operations
typedef struct {
    WGPUAdapter *adapter;
    BOOL *ready;
} AdapterCallbackContext;

typedef struct {
    WGPUDevice *device;
    BOOL *ready;
} DeviceCallbackContext;

static void adapterCallback(WGPURequestAdapterStatus status, WGPUAdapter result, WGPUStringView message, void *userdata1, void *userdata2) {
    AdapterCallbackContext *ctx = (AdapterCallbackContext *)userdata1;
    if (status == WGPURequestAdapterStatus_Success) {
        *(ctx->adapter) = result;
    } else {
        NSLog(@"Failed to get adapter: %.*s", (int)message.length, message.data);
    }
    *(ctx->ready) = YES;
}

static void deviceCallback(WGPURequestDeviceStatus status, WGPUDevice result, WGPUStringView message, void *userdata1, void *userdata2) {
    DeviceCallbackContext *ctx = (DeviceCallbackContext *)userdata1;
    if (status == WGPURequestDeviceStatus_Success) {
        *(ctx->device) = result;
    } else {
        NSLog(@"Failed to get device: %.*s", (int)message.length, message.data);
    }
    *(ctx->ready) = YES;
}

#pragma mark - WGPUDrawableTarget

@implementation WGPUDrawableTarget {
    float _viewProjectionData[32]; // 2 * 16 floats for two 4x4 matrices
}

- (instancetype)initWithDevice:(id<MTLDevice>)device {
    self = [super init];
    if (self) {
        _lastUsedFrameIndex = 0;
        memset(_viewProjectionData, 0, sizeof(_viewProjectionData));
    }
    return self;
}

- (void)updateBufferStateWithUniformBufferIndex:(NSInteger)uniformBufferIndex frameIndex:(uint64_t)frameIndex {
    _lastUsedFrameIndex = frameIndex;
}

- (void)updateViewProjectionArrayWithViewProjectionMatrix0:(matrix_float4x4)vp0
                                     viewProjectionMatrix1:(matrix_float4x4)vp1
                                                 viewCount:(NSInteger)viewCount {
    memcpy(_viewProjectionData, &vp0, sizeof(matrix_float4x4));
    if (viewCount > 1) {
        memcpy(_viewProjectionData + 16, &vp1, sizeof(matrix_float4x4));
    }
}

- (const float *)viewProjectionData {
    return _viewProjectionData;
}

@end

#pragma mark - WGPURenderer

@interface WGPURenderer ()
@property (nonatomic, strong, readwrite) id<MTLDevice> device;
@property (nonatomic, strong, readwrite) id<MTLCommandQueue> commandQueue;
@property (nonatomic, strong, readwrite) id<MTLSharedEvent> endFrameEvent;
@end

@implementation WGPURenderer {
    WGPUInstance _instance;
    WGPUAdapter _adapter;
    WGPUDevice _wgpuDevice;
    WGPUQueue _queue;

    // Shared renderer handles shader, pipeline, buffers, etc.
    SharedRenderer _sharedRenderer;

    MTLPixelFormat _colorFormat;
    MTLPixelFormat _depthFormat;
    NSInteger _viewCount;
}

- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                            colorFormat:(MTLPixelFormat)colorFormat
                            depthFormat:(MTLPixelFormat)depthFormat
                              viewCount:(NSInteger)viewCount
                                  error:(NSError **)error {
    self = [super init];
    if (self) {
        _device = device;
        _colorFormat = colorFormat;
        _depthFormat = depthFormat;
        _viewCount = viewCount;
        _rotation = 0.0f;
        _uniformBufferIndex = 0;

        // Create Metal command queue for synchronization
        _commandQueue = [device newCommandQueue];
        _endFrameEvent = [device newSharedEvent];
        _endFrameEvent.signaledValue = kWGPUMaxBuffersInFlight;
        _committedFrameIndex = kWGPUMaxBuffersInFlight;

        // Initialize wgpu
        if (![self initializeWGPUWithError:error]) {
            return nil;
        }
    }
    return self;
}

- (BOOL)initializeWGPUWithError:(NSError **)error {
    // Create wgpu instance with Metal backend
    WGPUInstanceExtras instanceExtras = {
        .chain = {
            .sType = WGPUSType_InstanceExtras,
        },
        .backends = WGPUInstanceBackend_Metal,
    };

    WGPUInstanceDescriptor instanceDesc = {
        .nextInChain = (WGPUChainedStruct *)&instanceExtras,
    };

    _instance = wgpuCreateInstance(&instanceDesc);
    if (!_instance) {
        if (error) {
            *error = [NSError errorWithDomain:@"WGPURenderer" code:1
                                     userInfo:@{NSLocalizedDescriptionKey: @"Failed to create wgpu instance"}];
        }
        return NO;
    }

    // Request adapter
    WGPUAdapter adapter = NULL;
    BOOL adapterReady = NO;
    AdapterCallbackContext adapterCtx = { &adapter, &adapterReady };

    WGPURequestAdapterOptions adapterOptions = {
        .powerPreference = WGPUPowerPreference_HighPerformance,
    };

    WGPURequestAdapterCallbackInfo adapterCallbackInfo = {
        .mode = WGPUCallbackMode_AllowSpontaneous,
        .callback = adapterCallback,
        .userdata1 = &adapterCtx,
    };

    wgpuInstanceRequestAdapter(_instance, &adapterOptions, adapterCallbackInfo);

    // Wait for callback
    while (!adapterReady) {
        wgpuInstanceProcessEvents(_instance);
    }

    _adapter = adapter;
    if (!_adapter) {
        if (error) {
            *error = [NSError errorWithDomain:@"WGPURenderer" code:2
                                     userInfo:@{NSLocalizedDescriptionKey: @"Failed to get wgpu adapter"}];
        }
        return NO;
    }

    // Request device
    WGPUDevice wgpuDevice = NULL;
    BOOL deviceReady = NO;
    DeviceCallbackContext deviceCtx = { &wgpuDevice, &deviceReady };

    WGPUDeviceDescriptor deviceDesc = {
        .label = {.data = "WGPURenderer Device", .length = WGPU_STRLEN},
    };

    WGPURequestDeviceCallbackInfo deviceCallbackInfo = {
        .mode = WGPUCallbackMode_AllowSpontaneous,
        .callback = deviceCallback,
        .userdata1 = &deviceCtx,
    };

    wgpuAdapterRequestDevice(_adapter, &deviceDesc, deviceCallbackInfo);

    // Wait for callback
    while (!deviceReady) {
        wgpuInstanceProcessEvents(_instance);
    }

    _wgpuDevice = wgpuDevice;
    if (!_wgpuDevice) {
        if (error) {
            *error = [NSError errorWithDomain:@"WGPURenderer" code:3
                                     userInfo:@{NSLocalizedDescriptionKey: @"Failed to get wgpu device"}];
        }
        return NO;
    }

    _queue = wgpuDeviceGetQueue(_wgpuDevice);

    // Initialize shared renderer
    WGPUTextureFormat wgpuColorFormat = [self wgpuFormatFromMTLPixelFormat:_colorFormat];
    WGPUTextureFormat wgpuDepthFormat = [self wgpuFormatFromMTLPixelFormat:_depthFormat];

    if (!sharedRendererInit(&_sharedRenderer, _wgpuDevice, _queue, wgpuColorFormat, wgpuDepthFormat)) {
        if (error) {
            *error = [NSError errorWithDomain:@"WGPURenderer" code:4
                                     userInfo:@{NSLocalizedDescriptionKey: @"Failed to initialize shared renderer"}];
        }
        return NO;
    }

    return YES;
}

- (WGPUTextureFormat)wgpuFormatFromMTLPixelFormat:(MTLPixelFormat)format {
    switch (format) {
        case MTLPixelFormatBGRA8Unorm: return WGPUTextureFormat_BGRA8Unorm;
        case MTLPixelFormatBGRA8Unorm_sRGB: return WGPUTextureFormat_BGRA8UnormSrgb;
        case MTLPixelFormatRGBA8Unorm: return WGPUTextureFormat_RGBA8Unorm;
        case MTLPixelFormatRGBA8Unorm_sRGB: return WGPUTextureFormat_RGBA8UnormSrgb;
        case MTLPixelFormatRGBA16Float: return WGPUTextureFormat_RGBA16Float;
        case MTLPixelFormatDepth32Float: return WGPUTextureFormat_Depth32Float;
        case MTLPixelFormatDepth32Float_Stencil8: return WGPUTextureFormat_Depth32FloatStencil8;
#if TARGET_OS_OSX
        case MTLPixelFormatDepth24Unorm_Stencil8: return WGPUTextureFormat_Depth24PlusStencil8;
#endif
        default:
            NSLog(@"Unknown MTLPixelFormat: %lu", (unsigned long)format);
            return WGPUTextureFormat_BGRA8Unorm;
    }
}

- (void)updateDynamicBufferStateWithFrameIndex:(uint64_t)frameIndex {
    _uniformBufferIndex = (_uniformBufferIndex + 1) % kWGPUMaxBuffersInFlight;
}

- (void)updateGameState {
    // Quads are static in position, no animation needed for now
}

- (void)renderWithColorTexture:(id<MTLTexture>)colorTexture
                  depthTexture:(id<MTLTexture>)depthTexture
         renderTargetArrayLength:(NSInteger)renderTargetArrayLength
                  drawableTarget:(WGPUDrawableTarget *)drawableTarget
                       viewports:(NSArray<NSValue *> *)viewports
                       viewCount:(NSInteger)viewCount
               completionHandler:(void (^)(id<MTLCommandBuffer>))completionHandler {

    const float *vpData = [drawableTarget viewProjectionData];

    // Create wgpu textures from Metal textures using our interop function
    WGPUTextureDescriptor colorTexDesc = {
        .usage = WGPUTextureUsage_RenderAttachment,
        .dimension = WGPUTextureDimension_2D,
        .size = {
            .width = (uint32_t)colorTexture.width,
            .height = (uint32_t)colorTexture.height,
            .depthOrArrayLayers = (uint32_t)colorTexture.arrayLength,
        },
        .format = [self wgpuFormatFromMTLPixelFormat:colorTexture.pixelFormat],
        .mipLevelCount = (uint32_t)colorTexture.mipmapLevelCount,
        .sampleCount = (uint32_t)colorTexture.sampleCount,
    };

    WGPUTexture wgpuColorTexture = wgpuDeviceCreateTextureFromMTLTexture(
        _wgpuDevice, (__bridge void *)colorTexture, &colorTexDesc);

    WGPUTextureDescriptor depthTexDesc = {
        .usage = WGPUTextureUsage_RenderAttachment,
        .dimension = WGPUTextureDimension_2D,
        .size = {
            .width = (uint32_t)depthTexture.width,
            .height = (uint32_t)depthTexture.height,
            .depthOrArrayLayers = (uint32_t)depthTexture.arrayLength,
        },
        .format = [self wgpuFormatFromMTLPixelFormat:depthTexture.pixelFormat],
        .mipLevelCount = (uint32_t)depthTexture.mipmapLevelCount,
        .sampleCount = (uint32_t)depthTexture.sampleCount,
    };

    WGPUTexture wgpuDepthTexture = wgpuDeviceCreateTextureFromMTLTexture(
        _wgpuDevice, (__bridge void *)depthTexture, &depthTexDesc);

    if (!wgpuColorTexture || !wgpuDepthTexture) {
        NSLog(@"Failed to create wgpu textures from Metal textures");
        if (wgpuColorTexture) wgpuTextureRelease(wgpuColorTexture);
        if (wgpuDepthTexture) wgpuTextureRelease(wgpuDepthTexture);
        return;
    }

    // Create command encoder
    WGPUCommandEncoderDescriptor encoderDesc = {
        .label = {.data = "Render Command Encoder", .length = WGPU_STRLEN},
    };
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(_wgpuDevice, &encoderDesc);

    // Determine if textures are array textures
    BOOL isArrayTexture = colorTexture.arrayLength > 1;

    // Render each view separately (no multiview support in simulator)
    for (NSInteger viewIndex = 0; viewIndex < viewCount; viewIndex++) {
        // Update uniform buffers for all quads BEFORE starting the render pass
        for (int quadIndex = 0; quadIndex < SHARED_RENDERER_QUAD_COUNT; quadIndex++) {
            sharedRendererUpdateUniforms(&_sharedRenderer, quadIndex, vpData + (viewIndex * 16));
        }

        // Create texture view - only use array slicing if the texture is actually an array
        WGPUTextureViewDescriptor colorViewDesc = {
            .format = [self wgpuFormatFromMTLPixelFormat:colorTexture.pixelFormat],
            .dimension = WGPUTextureViewDimension_2D,
            .baseMipLevel = 0,
            .mipLevelCount = 1,
            .baseArrayLayer = isArrayTexture ? (uint32_t)viewIndex : 0,
            .arrayLayerCount = 1,
        };
        WGPUTextureView colorView = wgpuTextureCreateView(wgpuColorTexture, &colorViewDesc);

        WGPUTextureViewDescriptor depthViewDesc = {
            .format = [self wgpuFormatFromMTLPixelFormat:depthTexture.pixelFormat],
            .dimension = WGPUTextureViewDimension_2D,
            .baseMipLevel = 0,
            .mipLevelCount = 1,
            .baseArrayLayer = isArrayTexture ? (uint32_t)viewIndex : 0,
            .arrayLayerCount = 1,
        };
        WGPUTextureView depthView = wgpuTextureCreateView(wgpuDepthTexture, &depthViewDesc);

        // Begin render pass using shared renderer
        WGPURenderPassEncoder pass = sharedRendererBeginRenderPass(&_sharedRenderer, encoder, colorView, depthView, true, true);

        // Set viewport
        if (viewIndex < (NSInteger)viewports.count) {
            MTLViewport viewport;
            [viewports[viewIndex] getValue:&viewport];
            wgpuRenderPassEncoderSetViewport(pass,
                (float)viewport.originX, (float)viewport.originY,
                (float)viewport.width, (float)viewport.height,
                (float)viewport.znear, (float)viewport.zfar);
        }

        // Draw all quads using shared renderer
        for (int quadIndex = 0; quadIndex < SHARED_RENDERER_QUAD_COUNT; quadIndex++) {
            sharedRendererDrawQuad(&_sharedRenderer, pass, quadIndex);
        }

        wgpuRenderPassEncoderEnd(pass);
        wgpuRenderPassEncoderRelease(pass);
        wgpuTextureViewRelease(colorView);
        wgpuTextureViewRelease(depthView);
    }

    // Finish and submit
    WGPUCommandBufferDescriptor cmdBufferDesc = {
        .label = {.data = "Render Command Buffer", .length = WGPU_STRLEN},
    };
    WGPUCommandBuffer cmdBuffer = wgpuCommandEncoderFinish(encoder, &cmdBufferDesc);
    wgpuQueueSubmit(_queue, 1, &cmdBuffer);

    // Clean up wgpu resources
    wgpuCommandBufferRelease(cmdBuffer);
    wgpuCommandEncoderRelease(encoder);
    wgpuTextureRelease(wgpuColorTexture);
    wgpuTextureRelease(wgpuDepthTexture);

    // Call completion handler with a Metal command buffer for presentation
    id<MTLCommandBuffer> mtlCommandBuffer = [_commandQueue commandBuffer];
    if (completionHandler) {
        completionHandler(mtlCommandBuffer);
    }
}

- (void)dealloc {
    sharedRendererDestroy(&_sharedRenderer);
    if (_queue) wgpuQueueRelease(_queue);
    if (_wgpuDevice) wgpuDeviceRelease(_wgpuDevice);
    if (_adapter) wgpuAdapterRelease(_adapter);
    if (_instance) wgpuInstanceRelease(_instance);
}

@end
