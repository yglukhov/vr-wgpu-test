/*
 * shared_renderer.c
 *
 * Cross-platform wgpu renderer for colored 3D quads
 * Used by both visionOS and Quest 3 (Android) platforms
 */

#include "shared_renderer.h"
#include <string.h>
#include <stdio.h>

// WGSL shader for rendering colored quads in 3D space
static const char* QUAD_3D_WGSL_SHADER =
    "struct Uniforms {\n"
    "    modelMatrix: mat4x4<f32>,\n"
    "    viewProjectionMatrix: mat4x4<f32>,\n"
    "    quadColor: vec4<f32>,\n"
    "};\n"
    "\n"
    "@group(0) @binding(0) var<uniform> uniforms: Uniforms;\n"
    "\n"
    "struct VertexInput {\n"
    "    @location(0) position: vec3<f32>,\n"
    "};\n"
    "\n"
    "struct VertexOutput {\n"
    "    @builtin(position) position: vec4<f32>,\n"
    "};\n"
    "\n"
    "@vertex\n"
    "fn vertexMain(in: VertexInput) -> VertexOutput {\n"
    "    var out: VertexOutput;\n"
    "    let worldPos = uniforms.modelMatrix * vec4<f32>(in.position, 1.0);\n"
    "    out.position = uniforms.viewProjectionMatrix * worldPos;\n"
    "    return out;\n"
    "}\n"
    "\n"
    "@fragment\n"
    "fn fragmentMain(in: VertexOutput) -> @location(0) vec4<f32> {\n"
    "    return uniforms.quadColor;\n"
    "}\n";

// Available colors for quads
const SharedRendererColor SHARED_RENDERER_COLORS[] = {
    { 0.8f, 0.2f, 0.2f, 1.0f },  // Red
    { 0.2f, 0.8f, 0.2f, 1.0f },  // Green
    { 0.2f, 0.2f, 0.8f, 1.0f },  // Blue
    { 0.8f, 0.8f, 0.2f, 1.0f },  // Yellow
    { 0.8f, 0.2f, 0.8f, 1.0f },  // Magenta
    { 0.2f, 0.8f, 0.8f, 1.0f },  // Cyan
};
const int SHARED_RENDERER_COLOR_COUNT = sizeof(SHARED_RENDERER_COLORS) / sizeof(SHARED_RENDERER_COLORS[0]);

// Quad vertex data: position (3 floats) - a single quad in the XY plane
const float SHARED_RENDERER_QUAD_VERTICES[] = {
    -1.0f, -1.0f, 0.0f,
     1.0f, -1.0f, 0.0f,
     1.0f,  1.0f, 0.0f,
    -1.0f,  1.0f, 0.0f,
};
const int SHARED_RENDERER_QUAD_VERTEX_COUNT = 4;

const uint16_t SHARED_RENDERER_QUAD_INDICES[] = {
    0, 1, 2,
    0, 2, 3,
};
const int SHARED_RENDERER_QUAD_INDEX_COUNT = 6;

// Uniform buffer size: 16 (model) + 16 (viewProj) + 4 (color) = 36 floats
#define UNIFORM_BUFFER_SIZE (sizeof(float) * 36)

void sharedRendererIdentityMatrix(float* matrix) {
    memset(matrix, 0, sizeof(float) * 16);
    matrix[0] = 1.0f;
    matrix[5] = 1.0f;
    matrix[10] = 1.0f;
    matrix[15] = 1.0f;
}

void sharedRendererTranslationMatrix(float* matrix, float x, float y, float z) {
    sharedRendererIdentityMatrix(matrix);
    matrix[12] = x;
    matrix[13] = y;
    matrix[14] = z;
}

bool sharedRendererInit(SharedRenderer* renderer,
                        WGPUDevice device,
                        WGPUQueue queue,
                        WGPUTextureFormat colorFormat,
                        WGPUTextureFormat depthFormat) {
    if (!renderer || !device || !queue) {
        return false;
    }

    memset(renderer, 0, sizeof(SharedRenderer));
    renderer->device = device;
    renderer->queue = queue;
    renderer->colorFormat = colorFormat;
    renderer->depthFormat = depthFormat;

    // Initialize quad colors and positions
    renderer->quadColorIndices[0] = 0;  // Red
    renderer->quadColorIndices[1] = 1;  // Green

    // Default positions: left quad at (-3, 0, -8), right quad at (3, 0, -8)
    sharedRendererTranslationMatrix(renderer->modelMatrices[0].m, -3.0f, 0.0f, -8.0f);
    sharedRendererTranslationMatrix(renderer->modelMatrices[1].m, 3.0f, 0.0f, -8.0f);

    // Create shader module
    WGPUShaderSourceWGSL wgslSource = {
        .chain = { .sType = WGPUSType_ShaderSourceWGSL },
        .code = { .data = QUAD_3D_WGSL_SHADER, .length = strlen(QUAD_3D_WGSL_SHADER) },
    };
    WGPUShaderModuleDescriptor shaderDesc = {
        .nextInChain = (WGPUChainedStruct*)&wgslSource,
        .label = { .data = "shared_quad_shader", .length = 18 },
    };
    renderer->shader = wgpuDeviceCreateShaderModule(device, &shaderDesc);
    if (!renderer->shader) {
        fprintf(stderr, "Failed to create shader module\n");
        return false;
    }

    // Create vertex buffer
    WGPUBufferDescriptor vertexBufferDesc = {
        .label = { .data = "quad_vertex_buffer", .length = 18 },
        .usage = WGPUBufferUsage_Vertex | WGPUBufferUsage_CopyDst,
        .size = sizeof(SHARED_RENDERER_QUAD_VERTICES),
    };
    renderer->vertexBuffer = wgpuDeviceCreateBuffer(device, &vertexBufferDesc);
    wgpuQueueWriteBuffer(queue, renderer->vertexBuffer, 0,
                         SHARED_RENDERER_QUAD_VERTICES, sizeof(SHARED_RENDERER_QUAD_VERTICES));

    // Create index buffer
    WGPUBufferDescriptor indexBufferDesc = {
        .label = { .data = "quad_index_buffer", .length = 17 },
        .usage = WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst,
        .size = sizeof(SHARED_RENDERER_QUAD_INDICES),
    };
    renderer->indexBuffer = wgpuDeviceCreateBuffer(device, &indexBufferDesc);
    wgpuQueueWriteBuffer(queue, renderer->indexBuffer, 0,
                         SHARED_RENDERER_QUAD_INDICES, sizeof(SHARED_RENDERER_QUAD_INDICES));

    // Create bind group layout
    WGPUBindGroupLayoutEntry layoutEntry = {
        .binding = 0,
        .visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment,
        .buffer = {
            .type = WGPUBufferBindingType_Uniform,
            .minBindingSize = UNIFORM_BUFFER_SIZE,
        },
    };
    WGPUBindGroupLayoutDescriptor bindGroupLayoutDesc = {
        .label = { .data = "quad_bind_group_layout", .length = 22 },
        .entryCount = 1,
        .entries = &layoutEntry,
    };
    renderer->bindGroupLayout = wgpuDeviceCreateBindGroupLayout(device, &bindGroupLayoutDesc);
    if (!renderer->bindGroupLayout) {
        fprintf(stderr, "Failed to create bind group layout\n");
        return false;
    }

    // Create uniform buffers and bind groups for each quad
    for (int q = 0; q < SHARED_RENDERER_QUAD_COUNT; q++) {
        WGPUBufferDescriptor uniformBufferDesc = {
            .label = { .data = "quad_uniform_buffer", .length = 19 },
            .usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst,
            .size = UNIFORM_BUFFER_SIZE,
        };
        renderer->uniformBuffers[q] = wgpuDeviceCreateBuffer(device, &uniformBufferDesc);

        WGPUBindGroupEntry bindGroupEntry = {
            .binding = 0,
            .buffer = renderer->uniformBuffers[q],
            .offset = 0,
            .size = UNIFORM_BUFFER_SIZE,
        };
        WGPUBindGroupDescriptor bindGroupDesc = {
            .label = { .data = "quad_bind_group", .length = 15 },
            .layout = renderer->bindGroupLayout,
            .entryCount = 1,
            .entries = &bindGroupEntry,
        };
        renderer->bindGroups[q] = wgpuDeviceCreateBindGroup(device, &bindGroupDesc);
    }

    // Create pipeline layout
    WGPUPipelineLayoutDescriptor pipelineLayoutDesc = {
        .label = { .data = "quad_pipeline_layout", .length = 20 },
        .bindGroupLayoutCount = 1,
        .bindGroupLayouts = &renderer->bindGroupLayout,
    };
    WGPUPipelineLayout pipelineLayout = wgpuDeviceCreatePipelineLayout(device, &pipelineLayoutDesc);
    if (!pipelineLayout) {
        fprintf(stderr, "Failed to create pipeline layout\n");
        return false;
    }

    // Vertex buffer layout
    WGPUVertexAttribute vertexAttribute = {
        .format = WGPUVertexFormat_Float32x3,
        .offset = 0,
        .shaderLocation = 0,
    };
    WGPUVertexBufferLayout vertexBufferLayout = {
        .arrayStride = sizeof(float) * 3,
        .stepMode = WGPUVertexStepMode_Vertex,
        .attributeCount = 1,
        .attributes = &vertexAttribute,
    };

    // Color target
    WGPUColorTargetState colorTarget = {
        .format = colorFormat,
        .blend = NULL,
        .writeMask = WGPUColorWriteMask_All,
    };

    WGPUFragmentState fragmentState = {
        .module = renderer->shader,
        .entryPoint = { .data = "fragmentMain", .length = 12 },
        .targetCount = 1,
        .targets = &colorTarget,
    };

    // Create pipeline without depth (for platforms that don't use depth)
    WGPURenderPipelineDescriptor pipelineDesc = {
        .label = { .data = "quad_pipeline", .length = 13 },
        .layout = pipelineLayout,
        .vertex = {
            .module = renderer->shader,
            .entryPoint = { .data = "vertexMain", .length = 10 },
            .bufferCount = 1,
            .buffers = &vertexBufferLayout,
        },
        .primitive = {
            .topology = WGPUPrimitiveTopology_TriangleList,
            .frontFace = WGPUFrontFace_CCW,
            .cullMode = WGPUCullMode_Back,
        },
        .depthStencil = NULL,
        .multisample = {
            .count = 1,
            .mask = ~0u,
        },
        .fragment = &fragmentState,
    };

    renderer->pipeline = wgpuDeviceCreateRenderPipeline(device, &pipelineDesc);

    // Create pipeline with depth testing if depth format is specified
    if (depthFormat != WGPUTextureFormat_Undefined) {
        WGPUDepthStencilState depthStencilState = {
            .format = depthFormat,
            .depthWriteEnabled = WGPUOptionalBool_True,
            .depthCompare = WGPUCompareFunction_Greater,  // Reverse-Z
        };
        pipelineDesc.depthStencil = &depthStencilState;
        pipelineDesc.label = (WGPUStringView){ .data = "quad_pipeline_depth", .length = 19 };

        renderer->pipelineWithDepth = wgpuDeviceCreateRenderPipeline(device, &pipelineDesc);
    }

    wgpuPipelineLayoutRelease(pipelineLayout);

    if (!renderer->pipeline) {
        fprintf(stderr, "Failed to create render pipeline\n");
        return false;
    }

    return true;
}

void sharedRendererDestroy(SharedRenderer* renderer) {
    if (!renderer) {
        return;
    }

    for (int q = 0; q < SHARED_RENDERER_QUAD_COUNT; q++) {
        if (renderer->bindGroups[q]) {
            wgpuBindGroupRelease(renderer->bindGroups[q]);
            renderer->bindGroups[q] = NULL;
        }
        if (renderer->uniformBuffers[q]) {
            wgpuBufferRelease(renderer->uniformBuffers[q]);
            renderer->uniformBuffers[q] = NULL;
        }
    }
    if (renderer->bindGroupLayout) {
        wgpuBindGroupLayoutRelease(renderer->bindGroupLayout);
        renderer->bindGroupLayout = NULL;
    }
    if (renderer->pipelineWithDepth) {
        wgpuRenderPipelineRelease(renderer->pipelineWithDepth);
        renderer->pipelineWithDepth = NULL;
    }
    if (renderer->pipeline) {
        wgpuRenderPipelineRelease(renderer->pipeline);
        renderer->pipeline = NULL;
    }
    if (renderer->indexBuffer) {
        wgpuBufferRelease(renderer->indexBuffer);
        renderer->indexBuffer = NULL;
    }
    if (renderer->vertexBuffer) {
        wgpuBufferRelease(renderer->vertexBuffer);
        renderer->vertexBuffer = NULL;
    }
    if (renderer->shader) {
        wgpuShaderModuleRelease(renderer->shader);
        renderer->shader = NULL;
    }
}

void sharedRendererSetModelMatrix(SharedRenderer* renderer, int quadIndex, const float* matrix) {
    if (!renderer || quadIndex < 0 || quadIndex >= SHARED_RENDERER_QUAD_COUNT || !matrix) {
        return;
    }
    memcpy(renderer->modelMatrices[quadIndex].m, matrix, sizeof(float) * 16);
}

void sharedRendererSetQuadColor(SharedRenderer* renderer, int quadIndex, int colorIndex) {
    if (!renderer || quadIndex < 0 || quadIndex >= SHARED_RENDERER_QUAD_COUNT) {
        return;
    }
    renderer->quadColorIndices[quadIndex] = colorIndex % SHARED_RENDERER_COLOR_COUNT;
}

void sharedRendererCycleQuadColor(SharedRenderer* renderer, int quadIndex) {
    if (!renderer || quadIndex < 0 || quadIndex >= SHARED_RENDERER_QUAD_COUNT) {
        return;
    }
    renderer->quadColorIndices[quadIndex] = (renderer->quadColorIndices[quadIndex] + 1) % SHARED_RENDERER_COLOR_COUNT;
}

SharedRendererColor sharedRendererGetQuadColor(SharedRenderer* renderer, int quadIndex) {
    SharedRendererColor black = { 0.0f, 0.0f, 0.0f, 1.0f };
    if (!renderer || quadIndex < 0 || quadIndex >= SHARED_RENDERER_QUAD_COUNT) {
        return black;
    }
    return SHARED_RENDERER_COLORS[renderer->quadColorIndices[quadIndex]];
}

void sharedRendererUpdateUniforms(SharedRenderer* renderer,
                                  int quadIndex,
                                  const float* viewProjectionMatrix) {
    if (!renderer || quadIndex < 0 || quadIndex >= SHARED_RENDERER_QUAD_COUNT || !viewProjectionMatrix) {
        return;
    }

    SharedRendererColor color = sharedRendererGetQuadColor(renderer, quadIndex);

    // Uniform layout: model (16 floats) + viewProjection (16 floats) + color (4 floats)
    float uniformData[36];
    memcpy(uniformData, renderer->modelMatrices[quadIndex].m, sizeof(float) * 16);
    memcpy(uniformData + 16, viewProjectionMatrix, sizeof(float) * 16);
    uniformData[32] = color.r;
    uniformData[33] = color.g;
    uniformData[34] = color.b;
    uniformData[35] = color.a;

    wgpuQueueWriteBuffer(renderer->queue, renderer->uniformBuffers[quadIndex], 0,
                         uniformData, sizeof(uniformData));
}

WGPURenderPassEncoder sharedRendererBeginRenderPass(SharedRenderer* renderer,
                                                     WGPUCommandEncoder encoder,
                                                     WGPUTextureView colorView,
                                                     WGPUTextureView depthView,
                                                     bool clearColor,
                                                     bool clearDepth) {
    if (!renderer || !encoder || !colorView) {
        return NULL;
    }

    WGPURenderPassColorAttachment colorAttachment = {
        .view = colorView,
        .depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
        .loadOp = clearColor ? WGPULoadOp_Clear : WGPULoadOp_Load,
        .storeOp = WGPUStoreOp_Store,
        .clearValue = { 0.0, 0.0, 0.0, 0.0 },  // Transparent
    };

    WGPURenderPassDepthStencilAttachment depthAttachment = {
        .view = depthView,
        .depthLoadOp = clearDepth ? WGPULoadOp_Clear : WGPULoadOp_Load,
        .depthStoreOp = WGPUStoreOp_Store,
        .depthClearValue = 0.0f,  // Reverse-Z
    };

    WGPURenderPassDescriptor passDesc = {
        .label = { .data = "quad_render_pass", .length = 16 },
        .colorAttachmentCount = 1,
        .colorAttachments = &colorAttachment,
        .depthStencilAttachment = depthView ? &depthAttachment : NULL,
    };

    return wgpuCommandEncoderBeginRenderPass(encoder, &passDesc);
}

void sharedRendererDrawQuad(SharedRenderer* renderer,
                            WGPURenderPassEncoder pass,
                            int quadIndex) {
    if (!renderer || !pass || quadIndex < 0 || quadIndex >= SHARED_RENDERER_QUAD_COUNT) {
        return;
    }

    // Use depth pipeline if available, otherwise regular pipeline
    WGPURenderPipeline pipeline = renderer->pipelineWithDepth ? renderer->pipelineWithDepth : renderer->pipeline;

    wgpuRenderPassEncoderSetPipeline(pass, pipeline);
    wgpuRenderPassEncoderSetVertexBuffer(pass, 0, renderer->vertexBuffer, 0,
                                          sizeof(SHARED_RENDERER_QUAD_VERTICES));
    wgpuRenderPassEncoderSetIndexBuffer(pass, renderer->indexBuffer, WGPUIndexFormat_Uint16, 0,
                                         sizeof(SHARED_RENDERER_QUAD_INDICES));
    wgpuRenderPassEncoderSetBindGroup(pass, 0, renderer->bindGroups[quadIndex], 0, NULL);
    wgpuRenderPassEncoderDrawIndexed(pass, SHARED_RENDERER_QUAD_INDEX_COUNT, 1, 0, 0, 0);
}

void sharedRendererRenderAllQuads(SharedRenderer* renderer,
                                  WGPUTextureView colorView,
                                  WGPUTextureView depthView,
                                  const float* viewProjectionMatrix,
                                  uint32_t width,
                                  uint32_t height) {
    if (!renderer || !colorView || !viewProjectionMatrix) {
        return;
    }

    // Update uniforms for all quads before render pass
    for (int q = 0; q < SHARED_RENDERER_QUAD_COUNT; q++) {
        sharedRendererUpdateUniforms(renderer, q, viewProjectionMatrix);
    }

    // Create command encoder
    WGPUCommandEncoderDescriptor encoderDesc = {
        .label = { .data = "quad_encoder", .length = 12 },
    };
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(renderer->device, &encoderDesc);

    // Begin render pass
    WGPURenderPassEncoder pass = sharedRendererBeginRenderPass(renderer, encoder, colorView, depthView, true, true);
    if (!pass) {
        wgpuCommandEncoderRelease(encoder);
        return;
    }

    // Draw all quads
    for (int q = 0; q < SHARED_RENDERER_QUAD_COUNT; q++) {
        sharedRendererDrawQuad(renderer, pass, q);
    }

    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    // Submit
    WGPUCommandBufferDescriptor cmdBufDesc = {
        .label = { .data = "quad_cmd", .length = 8 },
    };
    WGPUCommandBuffer cmdBuffer = wgpuCommandEncoderFinish(encoder, &cmdBufDesc);
    wgpuQueueSubmit(renderer->queue, 1, &cmdBuffer);
    wgpuCommandBufferRelease(cmdBuffer);
    wgpuCommandEncoderRelease(encoder);
}

const char* sharedRendererGetShaderSource(void) {
    return QUAD_3D_WGSL_SHADER;
}

void sharedRendererFillWithQuadColor(SharedRenderer* renderer,
                                      int quadIndex,
                                      WGPUTextureView targetView,
                                      uint32_t width,
                                      uint32_t height) {
    if (!renderer || !targetView || quadIndex < 0 || quadIndex >= SHARED_RENDERER_QUAD_COUNT) {
        return;
    }

    SharedRendererColor color = sharedRendererGetQuadColor(renderer, quadIndex);

    // Create command encoder
    WGPUCommandEncoderDescriptor encoderDesc = {
        .label = { .data = "fill_encoder", .length = 12 },
    };
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(renderer->device, &encoderDesc);

    // Begin render pass with clear color set to quad color
    WGPURenderPassColorAttachment colorAttachment = {
        .view = targetView,
        .depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
        .loadOp = WGPULoadOp_Clear,
        .storeOp = WGPUStoreOp_Store,
        .clearValue = { color.r, color.g, color.b, color.a },
    };

    WGPURenderPassDescriptor passDesc = {
        .label = { .data = "fill_pass", .length = 9 },
        .colorAttachmentCount = 1,
        .colorAttachments = &colorAttachment,
        .depthStencilAttachment = NULL,
    };

    WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(encoder, &passDesc);
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);

    // Submit
    WGPUCommandBufferDescriptor cmdBufDesc = {
        .label = { .data = "fill_cmd", .length = 8 },
    };
    WGPUCommandBuffer cmdBuffer = wgpuCommandEncoderFinish(encoder, &cmdBufDesc);
    wgpuQueueSubmit(renderer->queue, 1, &cmdBuffer);
    wgpuCommandBufferRelease(cmdBuffer);
    wgpuCommandEncoderRelease(encoder);
}
