/*
 * shared_renderer.h
 *
 * Cross-platform wgpu renderer for colored 3D quads
 * Used by both visionOS and Quest 3 (Android) platforms
 */

#ifndef SHARED_RENDERER_H
#define SHARED_RENDERER_H

#include "wgpu.h"
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// Quad configuration
#define SHARED_RENDERER_QUAD_COUNT 2

// Quad colors (RGBA)
typedef struct {
    float r, g, b, a;
} SharedRendererColor;

// 4x4 matrix (column-major, as expected by WGSL)
typedef struct {
    float m[16];
} SharedRendererMatrix4;

// Shared renderer context
typedef struct {
    WGPUDevice device;
    WGPUQueue queue;
    WGPUShaderModule shader;
    WGPURenderPipeline pipeline;
    WGPURenderPipeline pipelineWithDepth;  // Pipeline with depth testing
    WGPUBuffer vertexBuffer;
    WGPUBuffer indexBuffer;
    WGPUBuffer uniformBuffers[SHARED_RENDERER_QUAD_COUNT];
    WGPUBindGroup bindGroups[SHARED_RENDERER_QUAD_COUNT];
    WGPUBindGroupLayout bindGroupLayout;
    WGPUTextureFormat colorFormat;
    WGPUTextureFormat depthFormat;

    // Per-quad state
    int quadColorIndices[SHARED_RENDERER_QUAD_COUNT];
    SharedRendererMatrix4 modelMatrices[SHARED_RENDERER_QUAD_COUNT];
} SharedRenderer;

// Available colors for cycling
extern const SharedRendererColor SHARED_RENDERER_COLORS[];
extern const int SHARED_RENDERER_COLOR_COUNT;

// Quad geometry data (for platforms that need direct access)
extern const float SHARED_RENDERER_QUAD_VERTICES[];
extern const uint16_t SHARED_RENDERER_QUAD_INDICES[];
extern const int SHARED_RENDERER_QUAD_VERTEX_COUNT;
extern const int SHARED_RENDERER_QUAD_INDEX_COUNT;

// Initialize the shared renderer with an existing wgpu device
// Returns true on success, false on failure
// depthFormat can be WGPUTextureFormat_Undefined if no depth testing needed
bool sharedRendererInit(SharedRenderer* renderer,
                        WGPUDevice device,
                        WGPUQueue queue,
                        WGPUTextureFormat colorFormat,
                        WGPUTextureFormat depthFormat);

// Clean up resources
void sharedRendererDestroy(SharedRenderer* renderer);

// Set the model matrix for a quad
void sharedRendererSetModelMatrix(SharedRenderer* renderer, int quadIndex, const float* matrix);

// Set the color index for a quad (0 to SHARED_RENDERER_COLOR_COUNT-1)
void sharedRendererSetQuadColor(SharedRenderer* renderer, int quadIndex, int colorIndex);

// Cycle to the next color for a quad
void sharedRendererCycleQuadColor(SharedRenderer* renderer, int quadIndex);

// Get the current color for a quad
SharedRendererColor sharedRendererGetQuadColor(SharedRenderer* renderer, int quadIndex);

// Update uniform buffer for a quad (call before render pass)
// viewProjectionMatrix: 4x4 matrix (16 floats)
void sharedRendererUpdateUniforms(SharedRenderer* renderer,
                                  int quadIndex,
                                  const float* viewProjectionMatrix);

// Begin a render pass and return the encoder
// Caller is responsible for ending the pass and submitting
WGPURenderPassEncoder sharedRendererBeginRenderPass(SharedRenderer* renderer,
                                                     WGPUCommandEncoder encoder,
                                                     WGPUTextureView colorView,
                                                     WGPUTextureView depthView,
                                                     bool clearColor,
                                                     bool clearDepth);

// Draw a quad (call after beginRenderPass, before ending the pass)
void sharedRendererDrawQuad(SharedRenderer* renderer,
                            WGPURenderPassEncoder pass,
                            int quadIndex);

// Convenience: Render all quads to a texture view (creates its own command buffer)
// viewProjectionMatrix: 4x4 matrix (16 floats)
void sharedRendererRenderAllQuads(SharedRenderer* renderer,
                                  WGPUTextureView colorView,
                                  WGPUTextureView depthView,
                                  const float* viewProjectionMatrix,
                                  uint32_t width,
                                  uint32_t height);

// Get the WGSL shader source (for debugging/logging)
const char* sharedRendererGetShaderSource(void);

// Helper: Create identity matrix
void sharedRendererIdentityMatrix(float* matrix);

// Helper: Create translation matrix
void sharedRendererTranslationMatrix(float* matrix, float x, float y, float z);

// Simple fill: Render a quad's color to fill the entire target view
// For platforms that position quads via the compositor (like OpenXR quad layers)
void sharedRendererFillWithQuadColor(SharedRenderer* renderer,
                                      int quadIndex,
                                      WGPUTextureView targetView,
                                      uint32_t width,
                                      uint32_t height);

#ifdef __cplusplus
}
#endif

#endif /* SHARED_RENDERER_H */
