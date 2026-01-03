/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * Licensed under the Oculus SDK License Agreement (the "License");
 * you may not use the Oculus SDK except in compliance with the License,
 * which is provided at the time of installation or download, or which
 * otherwise accompanies this software in either electronic or hard copy form.
 *
 * You may obtain a copy of the License at
 * https://developer.oculus.com/licenses/oculussdk/
 */

/*
 * XrCompositor_WebGPU.c
 *
 * Minimal OpenXR sample using WebGPU (via wgpu-native) for rendering.
 * Renders DIRECTLY to OpenXR swapchain images using wgpu's Vulkan HAL interop.
 *
 * Architecture:
 * - OpenXR session with Vulkan graphics binding
 * - wgpu-native initialized with SAME Vulkan device as OpenXR
 * - OpenXR swapchain VkImages imported as wgpu textures
 * - Direct rendering - no copy needed!
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <unistd.h>

#include <android/log.h>
#include <android_native_app_glue.h>

#include <vulkan/vulkan.h>
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

// wgpu-native C API (from wgpu-native/ffi)
#include "webgpu.h"
#include "wgpu.h"
#include "wgpu_vk_interop.h"
// Shared renderer
#include "shared_renderer.h"

#define LOG_TAG "XrCompositor_WebGPU"
#define ALOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
#define ALOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define ALOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

#define MATH_PI 3.14159265358979323846f

static const uint32_t SWAPCHAIN_WIDTH = 1024;
static const uint32_t SWAPCHAIN_HEIGHT = 1024;

#define XR_CHECK(call) do { \
    XrResult result = (call); \
    if (XR_FAILED(result)) { \
        char buf[XR_MAX_RESULT_STRING_SIZE]; \
        xrResultToString(appState.xrInstance, result, buf); \
        ALOGE("OpenXR error: %s at %s:%d", buf, __FILE__, __LINE__); \
    } \
} while(0)

#define VK_CHECK(call) do { \
    VkResult result = (call); \
    if (result != VK_SUCCESS) { \
        ALOGE("Vulkan error: %d at %s:%d", result, __FILE__, __LINE__); \
    } \
} while(0)

/*
================================================================================
Math Helpers
================================================================================
*/

typedef struct { float x, y, z; } Vec3;

static Vec3 vec3_sub(Vec3 a, Vec3 b) {
    return (Vec3){ a.x - b.x, a.y - b.y, a.z - b.z };
}

static float vec3_dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

// Rotate vector by quaternion
static Vec3 quat_rotate(XrQuaternionf q, Vec3 v) {
    // q * v * q^-1
    float qx = q.x, qy = q.y, qz = q.z, qw = q.w;
    float vx = v.x, vy = v.y, vz = v.z;

    // t = 2 * cross(q.xyz, v)
    float tx = 2.0f * (qy * vz - qz * vy);
    float ty = 2.0f * (qz * vx - qx * vz);
    float tz = 2.0f * (qx * vy - qy * vx);

    // v + q.w * t + cross(q.xyz, t)
    return (Vec3){
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx)
    };
}

// Get forward direction from quaternion (negative Z)
static Vec3 quat_forward(XrQuaternionf q) {
    return quat_rotate(q, (Vec3){0, 0, -1});
}

// Ray-plane intersection: returns distance t, or -1 if no hit
// Quad is at position p, facing +Z, with given width/height
static float ray_quad_intersect(Vec3 ray_origin, Vec3 ray_dir, Vec3 quad_pos, float quad_width, float quad_height) {
    // Quad faces +Z direction (normal is (0,0,1))
    Vec3 normal = {0, 0, 1};

    float denom = vec3_dot(normal, ray_dir);
    if (fabsf(denom) < 0.0001f) return -1.0f;  // Ray parallel to plane

    Vec3 to_quad = vec3_sub(quad_pos, ray_origin);
    float t = vec3_dot(to_quad, normal) / denom;

    if (t < 0) return -1.0f;  // Behind ray origin

    // Hit point
    Vec3 hit = {
        ray_origin.x + ray_dir.x * t,
        ray_origin.y + ray_dir.y * t,
        ray_origin.z + ray_dir.z * t
    };

    // Check if within quad bounds
    float half_w = quad_width / 2.0f;
    float half_h = quad_height / 2.0f;
    if (hit.x < quad_pos.x - half_w || hit.x > quad_pos.x + half_w) return -1.0f;
    if (hit.y < quad_pos.y - half_h || hit.y > quad_pos.y + half_h) return -1.0f;

    return t;
}

/*
================================================================================
Application State
================================================================================
*/

typedef struct {
    // Android
    struct android_app* app;
    bool resumed;

    // Vulkan (shared with wgpu)
    VkInstance vkInstance;
    VkPhysicalDevice vkPhysicalDevice;
    VkDevice vkDevice;
    VkQueue vkQueue;
    uint32_t vkQueueFamilyIndex;

    // OpenXR
    XrInstance xrInstance;
    XrSystemId xrSystemId;
    XrSession xrSession;
    XrSpace xrLocalSpace;
    XrSwapchain xrSwapchains[2];  // Two swapchains for two quads
    XrSwapchainImageVulkanKHR* xrSwapchainImages[2];
    uint32_t xrSwapchainImageCount[2];
    // Cursor swapchains for laser pointers
    XrSwapchain xrCursorSwapchains[2];  // One per controller
    XrSwapchainImageVulkanKHR* xrCursorImages[2];
    uint32_t xrCursorImageCount[2];
    XrSessionState xrSessionState;
    bool xrSessionRunning;

    // OpenXR Input
    XrActionSet xrActionSet;
    XrAction xrGripPoseAction;
    XrAction xrTriggerAction;
    XrSpace xrControllerSpaces[2];  // Left=0, Right=1
    XrPath xrHandPaths[2];
    bool controllerActive[2];
    XrPosef controllerPoses[2];
    float triggerValues[2];
    bool triggerClicked[2];
    bool triggerWasClicked[2];  // For edge detection

    // Projection layer for controllers (renders to both eyes)
    XrSwapchain xrProjectionSwapchain;
    XrSwapchainImageVulkanKHR* xrProjectionImages;
    uint32_t xrProjectionImageCount;
    XrView xrViews[2];

    // WebGPU (wgpu-native)
    WGPUDevice wgpuDevice;
    WGPUQueue wgpuQueue;
    WGPUTexture* swapchainTextures[2];  // wgpu textures wrapping OpenXR images
    WGPUTexture* cursorTextures[2];     // Cursor swapchain textures

    // Shared renderer
    SharedRenderer sharedRenderer;

    // Cursor state (laser hit points)
    bool cursorActive[2];
    Vec3 cursorPos[2];

    // Passthrough
    XrPassthroughFB xrPassthrough;
    XrPassthroughLayerFB xrPassthroughLayer;
    bool passthroughEnabled;

    // Frame state
    float time;
} AppState;

static AppState appState = {0};


/*
================================================================================
Vulkan Initialization
================================================================================
*/

static bool initVulkan(void) {
    ALOGI("Initializing Vulkan...");

    // Get required extensions from OpenXR
    PFN_xrGetVulkanInstanceExtensionsKHR xrGetVulkanInstanceExtensionsKHR = NULL;
    xrGetInstanceProcAddr(appState.xrInstance, "xrGetVulkanInstanceExtensionsKHR",
        (PFN_xrVoidFunction*)&xrGetVulkanInstanceExtensionsKHR);

    uint32_t extLen = 0;
    xrGetVulkanInstanceExtensionsKHR(appState.xrInstance, appState.xrSystemId, 0, &extLen, NULL);
    char* extStr = (char*)malloc(extLen);
    xrGetVulkanInstanceExtensionsKHR(appState.xrInstance, appState.xrSystemId, extLen, &extLen, extStr);
    ALOGI("OpenXR requires Vulkan extensions: %s", extStr);

    // Parse extension string
    const char* extensions[32];
    uint32_t extCount = 0;
    char* token = strtok(extStr, " ");
    while (token && extCount < 32) {
        extensions[extCount++] = token;
        token = strtok(NULL, " ");
    }

    // Create Vulkan instance
    VkApplicationInfo appInfo = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "XrCompositor_WebGPU",
        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .pEngineName = "wgpu",
        .engineVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = VK_API_VERSION_1_1,
    };

    VkInstanceCreateInfo instanceInfo = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &appInfo,
        .enabledExtensionCount = extCount,
        .ppEnabledExtensionNames = extensions,
    };

    VK_CHECK(vkCreateInstance(&instanceInfo, NULL, &appState.vkInstance));
    free(extStr);

    // Get physical device from OpenXR
    PFN_xrGetVulkanGraphicsDeviceKHR xrGetVulkanGraphicsDeviceKHR = NULL;
    xrGetInstanceProcAddr(appState.xrInstance, "xrGetVulkanGraphicsDeviceKHR",
        (PFN_xrVoidFunction*)&xrGetVulkanGraphicsDeviceKHR);

    XR_CHECK(xrGetVulkanGraphicsDeviceKHR(appState.xrInstance, appState.xrSystemId,
        appState.vkInstance, &appState.vkPhysicalDevice));

    // Get device extensions from OpenXR
    PFN_xrGetVulkanDeviceExtensionsKHR xrGetVulkanDeviceExtensionsKHR = NULL;
    xrGetInstanceProcAddr(appState.xrInstance, "xrGetVulkanDeviceExtensionsKHR",
        (PFN_xrVoidFunction*)&xrGetVulkanDeviceExtensionsKHR);

    uint32_t devExtLen = 0;
    xrGetVulkanDeviceExtensionsKHR(appState.xrInstance, appState.xrSystemId, 0, &devExtLen, NULL);
    char* devExtStr = (char*)malloc(devExtLen);
    xrGetVulkanDeviceExtensionsKHR(appState.xrInstance, appState.xrSystemId, devExtLen, &devExtLen, devExtStr);

    const char* devExtensions[32];
    uint32_t devExtCount = 0;
    token = strtok(devExtStr, " ");
    while (token && devExtCount < 32) {
        devExtensions[devExtCount++] = token;
        token = strtok(NULL, " ");
    }

    // Find graphics queue family
    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(appState.vkPhysicalDevice, &queueFamilyCount, NULL);
    VkQueueFamilyProperties* queueFamilies = malloc(queueFamilyCount * sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(appState.vkPhysicalDevice, &queueFamilyCount, queueFamilies);

    appState.vkQueueFamilyIndex = UINT32_MAX;
    for (uint32_t i = 0; i < queueFamilyCount; i++) {
        if (queueFamilies[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            appState.vkQueueFamilyIndex = i;
            break;
        }
    }
    free(queueFamilies);

    if (appState.vkQueueFamilyIndex == UINT32_MAX) {
        ALOGE("No graphics queue family found");
        return false;
    }

    // Create logical device
    float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = appState.vkQueueFamilyIndex,
        .queueCount = 1,
        .pQueuePriorities = &queuePriority,
    };

    VkDeviceCreateInfo deviceInfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queueInfo,
        .enabledExtensionCount = devExtCount,
        .ppEnabledExtensionNames = devExtensions,
    };

    VK_CHECK(vkCreateDevice(appState.vkPhysicalDevice, &deviceInfo, NULL, &appState.vkDevice));
    free(devExtStr);

    vkGetDeviceQueue(appState.vkDevice, appState.vkQueueFamilyIndex, 0, &appState.vkQueue);

    ALOGI("Vulkan initialized successfully");
    return true;
}

/*
================================================================================
OpenXR Initialization
================================================================================
*/

static bool initOpenXR(void) {
    ALOGI("Initializing OpenXR...");

    // Initialize loader for Android
    PFN_xrInitializeLoaderKHR xrInitializeLoaderKHR = NULL;
    xrGetInstanceProcAddr(XR_NULL_HANDLE, "xrInitializeLoaderKHR",
        (PFN_xrVoidFunction*)&xrInitializeLoaderKHR);
    if (xrInitializeLoaderKHR != NULL) {
        XrLoaderInitInfoAndroidKHR loaderInitInfo = {
            .type = XR_TYPE_LOADER_INIT_INFO_ANDROID_KHR,
            .applicationVM = appState.app->activity->vm,
            .applicationContext = appState.app->activity->clazz,
        };
        XrResult result = xrInitializeLoaderKHR((XrLoaderInitInfoBaseHeaderKHR*)&loaderInitInfo);
        if (XR_FAILED(result)) {
            ALOGE("Failed to initialize OpenXR loader");
            return false;
        }
    }

    // Create OpenXR instance
    XrInstanceCreateInfoAndroidKHR androidInfo = {
        .type = XR_TYPE_INSTANCE_CREATE_INFO_ANDROID_KHR,
        .applicationVM = appState.app->activity->vm,
        .applicationActivity = appState.app->activity->clazz,
    };

    const char* extensions[] = {
        XR_KHR_VULKAN_ENABLE_EXTENSION_NAME,
        XR_KHR_ANDROID_CREATE_INSTANCE_EXTENSION_NAME,
        XR_FB_PASSTHROUGH_EXTENSION_NAME,
    };

    XrInstanceCreateInfo instanceInfo = {
        .type = XR_TYPE_INSTANCE_CREATE_INFO,
        .next = &androidInfo,
        .applicationInfo = {
            .applicationName = "XrCompositor_WebGPU",
            .applicationVersion = 1,
            .engineName = "wgpu",
            .engineVersion = 1,
            .apiVersion = XR_CURRENT_API_VERSION,
        },
        .enabledExtensionCount = 3,
        .enabledExtensionNames = extensions,
    };

    XR_CHECK(xrCreateInstance(&instanceInfo, &appState.xrInstance));

    // Get system ID
    XrSystemGetInfo systemInfo = {
        .type = XR_TYPE_SYSTEM_GET_INFO,
        .formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY,
    };
    XR_CHECK(xrGetSystem(appState.xrInstance, &systemInfo, &appState.xrSystemId));

    // Check Vulkan requirements
    PFN_xrGetVulkanGraphicsRequirementsKHR xrGetVulkanGraphicsRequirementsKHR = NULL;
    xrGetInstanceProcAddr(appState.xrInstance, "xrGetVulkanGraphicsRequirementsKHR",
        (PFN_xrVoidFunction*)&xrGetVulkanGraphicsRequirementsKHR);

    XrGraphicsRequirementsVulkanKHR requirements = {
        .type = XR_TYPE_GRAPHICS_REQUIREMENTS_VULKAN_KHR,
    };
    XR_CHECK(xrGetVulkanGraphicsRequirementsKHR(appState.xrInstance, appState.xrSystemId, &requirements));

    ALOGI("OpenXR initialized successfully");
    return true;
}

static bool createXrSession(void) {
    ALOGI("Creating OpenXR session...");

    XrGraphicsBindingVulkanKHR graphicsBinding = {
        .type = XR_TYPE_GRAPHICS_BINDING_VULKAN_KHR,
        .instance = appState.vkInstance,
        .physicalDevice = appState.vkPhysicalDevice,
        .device = appState.vkDevice,
        .queueFamilyIndex = appState.vkQueueFamilyIndex,
        .queueIndex = 0,
    };

    XrSessionCreateInfo sessionInfo = {
        .type = XR_TYPE_SESSION_CREATE_INFO,
        .next = &graphicsBinding,
        .systemId = appState.xrSystemId,
    };

    XR_CHECK(xrCreateSession(appState.xrInstance, &sessionInfo, &appState.xrSession));

    // Create reference space
    XrReferenceSpaceCreateInfo spaceInfo = {
        .type = XR_TYPE_REFERENCE_SPACE_CREATE_INFO,
        .referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL,
        .poseInReferenceSpace = {
            .orientation = {0, 0, 0, 1},
            .position = {0, 0, 0},
        },
    };
    XR_CHECK(xrCreateReferenceSpace(appState.xrSession, &spaceInfo, &appState.xrLocalSpace));

    // Create swapchain
    uint32_t formatCount = 0;
    xrEnumerateSwapchainFormats(appState.xrSession, 0, &formatCount, NULL);
    int64_t* formats = malloc(formatCount * sizeof(int64_t));
    xrEnumerateSwapchainFormats(appState.xrSession, formatCount, &formatCount, formats);

    int64_t selectedFormat = formats[0];
    for (uint32_t i = 0; i < formatCount; i++) {
        if (formats[i] == VK_FORMAT_R8G8B8A8_SRGB) {
            selectedFormat = formats[i];
            break;
        }
    }
    free(formats);

    XrSwapchainCreateInfo swapchainInfo = {
        .type = XR_TYPE_SWAPCHAIN_CREATE_INFO,
        .usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT,
        .format = selectedFormat,
        .sampleCount = 1,
        .width = SWAPCHAIN_WIDTH,
        .height = SWAPCHAIN_HEIGHT,
        .faceCount = 1,
        .arraySize = 1,
        .mipCount = 1,
    };

    // Create 2 swapchains for 2 quads
    for (int q = 0; q < 2; q++) {
        XR_CHECK(xrCreateSwapchain(appState.xrSession, &swapchainInfo, &appState.xrSwapchains[q]));

        // Get swapchain images
        xrEnumerateSwapchainImages(appState.xrSwapchains[q], 0, &appState.xrSwapchainImageCount[q], NULL);
        appState.xrSwapchainImages[q] = malloc(appState.xrSwapchainImageCount[q] * sizeof(XrSwapchainImageVulkanKHR));

        for (uint32_t i = 0; i < appState.xrSwapchainImageCount[q]; i++) {
            appState.xrSwapchainImages[q][i].type = XR_TYPE_SWAPCHAIN_IMAGE_VULKAN_KHR;
            appState.xrSwapchainImages[q][i].next = NULL;
        }

        XR_CHECK(xrEnumerateSwapchainImages(appState.xrSwapchains[q], appState.xrSwapchainImageCount[q],
            &appState.xrSwapchainImageCount[q], (XrSwapchainImageBaseHeader*)appState.xrSwapchainImages[q]));

        ALOGI("Created swapchain %d with %d images", q, appState.xrSwapchainImageCount[q]);
    }

    // Create cursor swapchains (small, for laser pointer dots)
    XrSwapchainCreateInfo cursorSwapchainInfo = {
        .type = XR_TYPE_SWAPCHAIN_CREATE_INFO,
        .usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT,
        .format = selectedFormat,
        .sampleCount = 1,
        .width = 64,
        .height = 64,
        .faceCount = 1,
        .arraySize = 1,
        .mipCount = 1,
    };

    for (int c = 0; c < 2; c++) {
        XR_CHECK(xrCreateSwapchain(appState.xrSession, &cursorSwapchainInfo, &appState.xrCursorSwapchains[c]));

        xrEnumerateSwapchainImages(appState.xrCursorSwapchains[c], 0, &appState.xrCursorImageCount[c], NULL);
        appState.xrCursorImages[c] = malloc(appState.xrCursorImageCount[c] * sizeof(XrSwapchainImageVulkanKHR));

        for (uint32_t i = 0; i < appState.xrCursorImageCount[c]; i++) {
            appState.xrCursorImages[c][i].type = XR_TYPE_SWAPCHAIN_IMAGE_VULKAN_KHR;
            appState.xrCursorImages[c][i].next = NULL;
        }

        XR_CHECK(xrEnumerateSwapchainImages(appState.xrCursorSwapchains[c], appState.xrCursorImageCount[c],
            &appState.xrCursorImageCount[c], (XrSwapchainImageBaseHeader*)appState.xrCursorImages[c]));

        ALOGI("Created cursor swapchain %d with %d images", c, appState.xrCursorImageCount[c]);
    }

    return true;
}

/*
================================================================================
Passthrough Initialization
================================================================================
*/

static bool initPassthrough(void) {
    ALOGI("Initializing passthrough...");

    // Get function pointers
    PFN_xrCreatePassthroughFB xrCreatePassthroughFB = NULL;
    PFN_xrCreatePassthroughLayerFB xrCreatePassthroughLayerFB = NULL;
    PFN_xrPassthroughStartFB xrPassthroughStartFB = NULL;
    PFN_xrPassthroughLayerResumeFB xrPassthroughLayerResumeFB = NULL;

    xrGetInstanceProcAddr(appState.xrInstance, "xrCreatePassthroughFB",
        (PFN_xrVoidFunction*)&xrCreatePassthroughFB);
    xrGetInstanceProcAddr(appState.xrInstance, "xrCreatePassthroughLayerFB",
        (PFN_xrVoidFunction*)&xrCreatePassthroughLayerFB);
    xrGetInstanceProcAddr(appState.xrInstance, "xrPassthroughStartFB",
        (PFN_xrVoidFunction*)&xrPassthroughStartFB);
    xrGetInstanceProcAddr(appState.xrInstance, "xrPassthroughLayerResumeFB",
        (PFN_xrVoidFunction*)&xrPassthroughLayerResumeFB);

    if (!xrCreatePassthroughFB || !xrCreatePassthroughLayerFB) {
        ALOGE("Passthrough functions not available");
        return false;
    }

    // Create passthrough feature
    XrPassthroughCreateInfoFB passthroughInfo = {
        .type = XR_TYPE_PASSTHROUGH_CREATE_INFO_FB,
        .flags = 0,
    };
    XrResult result = xrCreatePassthroughFB(appState.xrSession, &passthroughInfo, &appState.xrPassthrough);
    if (XR_FAILED(result)) {
        ALOGE("Failed to create passthrough: %d", result);
        return false;
    }

    // Create passthrough layer
    XrPassthroughLayerCreateInfoFB layerInfo = {
        .type = XR_TYPE_PASSTHROUGH_LAYER_CREATE_INFO_FB,
        .passthrough = appState.xrPassthrough,
        .purpose = XR_PASSTHROUGH_LAYER_PURPOSE_RECONSTRUCTION_FB,
        .flags = XR_PASSTHROUGH_IS_RUNNING_AT_CREATION_BIT_FB,
    };
    result = xrCreatePassthroughLayerFB(appState.xrSession, &layerInfo, &appState.xrPassthroughLayer);
    if (XR_FAILED(result)) {
        ALOGE("Failed to create passthrough layer: %d", result);
        return false;
    }

    // Start passthrough (but don't enable the layer yet)
    xrPassthroughStartFB(appState.xrPassthrough);

    appState.passthroughEnabled = false;
    ALOGI("Passthrough initialized (disabled by default)");
    return true;
}

/*
================================================================================
OpenXR Input Actions
================================================================================
*/

static bool initXrActions(void) {
    ALOGI("Creating OpenXR actions...");

    // Get hand paths
    xrStringToPath(appState.xrInstance, "/user/hand/left", &appState.xrHandPaths[0]);
    xrStringToPath(appState.xrInstance, "/user/hand/right", &appState.xrHandPaths[1]);

    // Create action set
    XrActionSetCreateInfo actionSetInfo = {
        .type = XR_TYPE_ACTION_SET_CREATE_INFO,
        .priority = 0,
    };
    strcpy(actionSetInfo.actionSetName, "gameplay");
    strcpy(actionSetInfo.localizedActionSetName, "Gameplay");
    XR_CHECK(xrCreateActionSet(appState.xrInstance, &actionSetInfo, &appState.xrActionSet));

    // Create grip pose action
    XrActionCreateInfo poseActionInfo = {
        .type = XR_TYPE_ACTION_CREATE_INFO,
        .actionType = XR_ACTION_TYPE_POSE_INPUT,
        .countSubactionPaths = 2,
        .subactionPaths = appState.xrHandPaths,
    };
    strcpy(poseActionInfo.actionName, "aim_pose");
    strcpy(poseActionInfo.localizedActionName, "Aim Pose");
    XR_CHECK(xrCreateAction(appState.xrActionSet, &poseActionInfo, &appState.xrGripPoseAction));

    // Create trigger action
    XrActionCreateInfo triggerActionInfo = {
        .type = XR_TYPE_ACTION_CREATE_INFO,
        .actionType = XR_ACTION_TYPE_FLOAT_INPUT,
        .countSubactionPaths = 2,
        .subactionPaths = appState.xrHandPaths,
    };
    strcpy(triggerActionInfo.actionName, "trigger");
    strcpy(triggerActionInfo.localizedActionName, "Trigger");
    XR_CHECK(xrCreateAction(appState.xrActionSet, &triggerActionInfo, &appState.xrTriggerAction));

    // Suggest bindings for Oculus Touch controllers
    XrPath interactionProfile;
    xrStringToPath(appState.xrInstance, "/interaction_profiles/oculus/touch_controller", &interactionProfile);

    XrPath gripPosePaths[2], triggerPaths[2];
    // Use aim pose for pointing (grip pose is for holding objects)
    xrStringToPath(appState.xrInstance, "/user/hand/left/input/aim/pose", &gripPosePaths[0]);
    xrStringToPath(appState.xrInstance, "/user/hand/right/input/aim/pose", &gripPosePaths[1]);
    xrStringToPath(appState.xrInstance, "/user/hand/left/input/trigger/value", &triggerPaths[0]);
    xrStringToPath(appState.xrInstance, "/user/hand/right/input/trigger/value", &triggerPaths[1]);

    XrActionSuggestedBinding bindings[] = {
        { appState.xrGripPoseAction, gripPosePaths[0] },
        { appState.xrGripPoseAction, gripPosePaths[1] },
        { appState.xrTriggerAction, triggerPaths[0] },
        { appState.xrTriggerAction, triggerPaths[1] },
    };

    XrInteractionProfileSuggestedBinding suggestedBindings = {
        .type = XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING,
        .interactionProfile = interactionProfile,
        .countSuggestedBindings = 4,
        .suggestedBindings = bindings,
    };
    XR_CHECK(xrSuggestInteractionProfileBindings(appState.xrInstance, &suggestedBindings));

    // Attach action set to session
    XrSessionActionSetsAttachInfo attachInfo = {
        .type = XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO,
        .countActionSets = 1,
        .actionSets = &appState.xrActionSet,
    };
    XR_CHECK(xrAttachSessionActionSets(appState.xrSession, &attachInfo));

    // Create action spaces for controller poses
    for (int hand = 0; hand < 2; hand++) {
        XrActionSpaceCreateInfo spaceInfo = {
            .type = XR_TYPE_ACTION_SPACE_CREATE_INFO,
            .action = appState.xrGripPoseAction,
            .subactionPath = appState.xrHandPaths[hand],
            .poseInActionSpace = {
                .orientation = {0, 0, 0, 1},
                .position = {0, 0, 0},
            },
        };
        XR_CHECK(xrCreateActionSpace(appState.xrSession, &spaceInfo, &appState.xrControllerSpaces[hand]));
    }

    ALOGI("OpenXR actions created");
    return true;
}

static int debugLogCounter = 0;

static void syncXrActions(XrTime predictedTime) {
    // Sync actions
    XrActiveActionSet activeActionSet = {
        .actionSet = appState.xrActionSet,
        .subactionPath = XR_NULL_PATH,
    };
    XrActionsSyncInfo syncInfo = {
        .type = XR_TYPE_ACTIONS_SYNC_INFO,
        .countActiveActionSets = 1,
        .activeActionSets = &activeActionSet,
    };
    XrResult syncResult = xrSyncActions(appState.xrSession, &syncInfo);

    // Get controller poses and trigger values
    for (int hand = 0; hand < 2; hand++) {
        // Get pose
        XrSpaceLocation spaceLocation = { .type = XR_TYPE_SPACE_LOCATION };
        xrLocateSpace(appState.xrControllerSpaces[hand], appState.xrLocalSpace, predictedTime, &spaceLocation);

        appState.controllerActive[hand] = (spaceLocation.locationFlags & XR_SPACE_LOCATION_POSITION_VALID_BIT) &&
                                          (spaceLocation.locationFlags & XR_SPACE_LOCATION_ORIENTATION_VALID_BIT);
        if (appState.controllerActive[hand]) {
            appState.controllerPoses[hand] = spaceLocation.pose;
        }

        // Get trigger value
        XrActionStateFloat triggerState = { .type = XR_TYPE_ACTION_STATE_FLOAT };
        XrActionStateGetInfo getInfo = {
            .type = XR_TYPE_ACTION_STATE_GET_INFO,
            .action = appState.xrTriggerAction,
            .subactionPath = appState.xrHandPaths[hand],
        };
        xrGetActionStateFloat(appState.xrSession, &getInfo, &triggerState);
        appState.triggerValues[hand] = triggerState.currentState;

        // Debug logging every 60 frames
        if (debugLogCounter % 60 == 0) {
            ALOGI("Hand %d: active=%d pos=(%.2f,%.2f,%.2f) trigger=%.2f",
                  hand, appState.controllerActive[hand],
                  appState.controllerPoses[hand].position.x,
                  appState.controllerPoses[hand].position.y,
                  appState.controllerPoses[hand].position.z,
                  appState.triggerValues[hand]);
        }

        // Detect click (trigger > 0.5)
        appState.triggerWasClicked[hand] = appState.triggerClicked[hand];
        appState.triggerClicked[hand] = triggerState.currentState > 0.5f;
    }
    debugLogCounter++;
}

/*
================================================================================
WebGPU Initialization (using wgpu-native C API)
================================================================================
*/

static bool initWebGPU(void) {
    ALOGI("Initializing WebGPU via wgpu-native...");

    // Create wgpu device from existing Vulkan handles
    appState.wgpuDevice = wgpuCreateDeviceFromVulkan(
        (uint64_t)appState.vkInstance,
        (uint64_t)appState.vkPhysicalDevice,
        (uint64_t)appState.vkDevice,
        appState.vkQueueFamilyIndex,
        0  // queue_index
    );

    if (!appState.wgpuDevice) {
        ALOGE("Failed to create wgpu device from Vulkan");
        return false;
    }
    ALOGI("wgpu device created successfully");

    // Get queue from device
    appState.wgpuQueue = wgpuDeviceGetQueue(appState.wgpuDevice);
    if (!appState.wgpuQueue) {
        ALOGE("Failed to get wgpu queue");
        return false;
    }

    // Initialize the shared renderer (no depth buffer needed for XR quad layers)
    if (!sharedRendererInit(&appState.sharedRenderer,
                            appState.wgpuDevice,
                            appState.wgpuQueue,
                            WGPUTextureFormat_RGBA8UnormSrgb,
                            WGPUTextureFormat_Undefined)) {
        ALOGE("Failed to initialize shared renderer");
        return false;
    }
    ALOGI("Shared renderer initialized");

    // Import OpenXR swapchain images as wgpu textures (for both swapchains)
    for (int q = 0; q < 2; q++) {
        appState.swapchainTextures[q] = malloc(appState.xrSwapchainImageCount[q] * sizeof(WGPUTexture));

        for (uint32_t i = 0; i < appState.xrSwapchainImageCount[q]; i++) {
            appState.swapchainTextures[q][i] = wgpuImportVulkanImage(
                appState.wgpuDevice,
                (uint64_t)appState.xrSwapchainImages[q][i].image,
                VK_FORMAT_R8G8B8A8_SRGB,
                SWAPCHAIN_WIDTH,
                SWAPCHAIN_HEIGHT,
                1,  // array layers
                1,  // mip levels
                1   // sample count
            );

            if (!appState.swapchainTextures[q][i]) {
                ALOGE("Failed to import swapchain %d image %d", q, i);
                return false;
            }
        }
        ALOGI("Imported %d images for swapchain %d", appState.xrSwapchainImageCount[q], q);
    }

    // Import cursor swapchain images
    for (int c = 0; c < 2; c++) {
        appState.cursorTextures[c] = malloc(appState.xrCursorImageCount[c] * sizeof(WGPUTexture));

        for (uint32_t i = 0; i < appState.xrCursorImageCount[c]; i++) {
            appState.cursorTextures[c][i] = wgpuImportVulkanImage(
                appState.wgpuDevice,
                (uint64_t)appState.xrCursorImages[c][i].image,
                VK_FORMAT_R8G8B8A8_SRGB,
                64, 64,  // cursor size
                1, 1, 1
            );

            if (!appState.cursorTextures[c][i]) {
                ALOGE("Failed to import cursor %d image %d", c, i);
                return false;
            }
        }
        ALOGI("Imported %d images for cursor %d", appState.xrCursorImageCount[c], c);
    }

    ALOGI("WebGPU initialized");
    return true;
}

/*
================================================================================
Rendering
================================================================================
*/


static void renderFrame(void) {
    XrFrameWaitInfo waitInfo = {.type = XR_TYPE_FRAME_WAIT_INFO};
    XrFrameState frameState = {.type = XR_TYPE_FRAME_STATE};
    XR_CHECK(xrWaitFrame(appState.xrSession, &waitInfo, &frameState));

    XrFrameBeginInfo beginInfo = {.type = XR_TYPE_FRAME_BEGIN_INFO};
    XR_CHECK(xrBeginFrame(appState.xrSession, &beginInfo));

    // Sync input actions
    syncXrActions(frameState.predictedDisplayTime);

    XrCompositionLayerPassthroughFB passthroughCompLayer = {0};
    XrCompositionLayerQuad quadLayers[2] = {0};
    XrCompositionLayerQuad cursorLayers[2] = {0};
    const XrCompositionLayerBaseHeader* layers[8] = {NULL};
    uint32_t layerCount = 0;

    // Add passthrough layer first (behind everything) if enabled
    if (appState.passthroughEnabled && appState.xrPassthroughLayer) {
        passthroughCompLayer.type = XR_TYPE_COMPOSITION_LAYER_PASSTHROUGH_FB;
        passthroughCompLayer.flags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
        passthroughCompLayer.space = XR_NULL_HANDLE;
        passthroughCompLayer.layerHandle = appState.xrPassthroughLayer;
        layers[layerCount++] = (XrCompositionLayerBaseHeader*)&passthroughCompLayer;
    }

    // Quad positions (side by side)
    float quadX[2] = { -0.6f, 0.6f };
    float quadZ = -2.0f;
    float quadSize = 1.0f;

    if (frameState.shouldRender) {
        // Check for ray-quad intersection and handle clicks
        int hoveredQuad[2] = { -1, -1 };  // Which quad each controller is pointing at

        for (int hand = 0; hand < 2; hand++) {
            if (!appState.controllerActive[hand]) continue;

            Vec3 rayOrigin = {
                appState.controllerPoses[hand].position.x,
                appState.controllerPoses[hand].position.y,
                appState.controllerPoses[hand].position.z
            };
            Vec3 rayDir = quat_forward(appState.controllerPoses[hand].orientation);

            // Check intersection with each quad
            float closestT = 999999.0f;
            appState.cursorActive[hand] = false;
            for (int q = 0; q < 2; q++) {
                Vec3 quadPos = { quadX[q], 0.0f, quadZ };
                float t = ray_quad_intersect(rayOrigin, rayDir, quadPos, quadSize, quadSize);
                if (t > 0 && t < closestT) {
                    closestT = t;
                    hoveredQuad[hand] = q;
                    // Calculate hit point for cursor
                    appState.cursorActive[hand] = true;
                    appState.cursorPos[hand] = (Vec3){
                        rayOrigin.x + rayDir.x * t,
                        rayOrigin.y + rayDir.y * t,
                        rayOrigin.z + rayDir.z * t + 0.01f  // Slightly in front of quad
                    };
                }
            }

            // Handle trigger click (rising edge)
            if (appState.triggerClicked[hand] && !appState.triggerWasClicked[hand]) {
                if (hoveredQuad[hand] == 0) {
                    // Left quad toggles passthrough
                    appState.passthroughEnabled = !appState.passthroughEnabled;
                    ALOGI("Passthrough toggled: %s", appState.passthroughEnabled ? "ON" : "OFF");
                } else if (hoveredQuad[hand] == 1) {
                    // Right quad cycles colors
                    sharedRendererCycleQuadColor(&appState.sharedRenderer, 1);
                    ALOGI("Quad 1 color changed");
                }
            }
        }

        // Render to both swapchains using shared renderer
        for (int q = 0; q < 2; q++) {
            // Acquire swapchain image
            XrSwapchainImageAcquireInfo acquireInfo = {.type = XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
            uint32_t imageIndex;
            XR_CHECK(xrAcquireSwapchainImage(appState.xrSwapchains[q], &acquireInfo, &imageIndex));

            XrSwapchainImageWaitInfo swapchainWaitInfo = {
                .type = XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO,
                .timeout = XR_INFINITE_DURATION,
            };
            XR_CHECK(xrWaitSwapchainImage(appState.xrSwapchains[q], &swapchainWaitInfo));

            // Create texture view
            WGPUTextureViewDescriptor viewDesc = {
                .format = WGPUTextureFormat_RGBA8UnormSrgb,
                .dimension = WGPUTextureViewDimension_2D,
                .baseMipLevel = 0,
                .mipLevelCount = 1,
                .baseArrayLayer = 0,
                .arrayLayerCount = 1,
                .aspect = WGPUTextureAspect_All,
            };
            WGPUTextureView targetView = wgpuTextureCreateView(appState.swapchainTextures[q][imageIndex], &viewDesc);

            // Render using shared renderer (fill with quad color)
            sharedRendererFillWithQuadColor(&appState.sharedRenderer, q, targetView, SWAPCHAIN_WIDTH, SWAPCHAIN_HEIGHT);

            wgpuTextureViewRelease(targetView);

            // Release swapchain image
            XrSwapchainImageReleaseInfo releaseInfo = {.type = XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
            XR_CHECK(xrReleaseSwapchainImage(appState.xrSwapchains[q], &releaseInfo));

            // Set up quad layer
            quadLayers[q].type = XR_TYPE_COMPOSITION_LAYER_QUAD;
            quadLayers[q].layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
            quadLayers[q].space = appState.xrLocalSpace;
            quadLayers[q].eyeVisibility = XR_EYE_VISIBILITY_BOTH;
            quadLayers[q].subImage.swapchain = appState.xrSwapchains[q];
            quadLayers[q].subImage.imageRect.extent.width = SWAPCHAIN_WIDTH;
            quadLayers[q].subImage.imageRect.extent.height = SWAPCHAIN_HEIGHT;
            quadLayers[q].pose.orientation.w = 1.0f;
            quadLayers[q].pose.position.x = quadX[q];
            quadLayers[q].pose.position.z = quadZ;
            quadLayers[q].size.width = quadSize;
            quadLayers[q].size.height = quadSize;

            layers[layerCount++] = (XrCompositionLayerBaseHeader*)&quadLayers[q];
        }

        // Render and add cursor layers
        for (int c = 0; c < 2; c++) {
            if (!appState.cursorActive[c]) continue;

            // Acquire cursor swapchain image
            XrSwapchainImageAcquireInfo acquireInfo = {.type = XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
            uint32_t imageIndex;
            XR_CHECK(xrAcquireSwapchainImage(appState.xrCursorSwapchains[c], &acquireInfo, &imageIndex));

            XrSwapchainImageWaitInfo swapchainWaitInfo = {
                .type = XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO,
                .timeout = XR_INFINITE_DURATION,
            };
            XR_CHECK(xrWaitSwapchainImage(appState.xrCursorSwapchains[c], &swapchainWaitInfo));

            // Render cursor (solid color circle)
            WGPUTextureViewDescriptor viewDesc = {
                .format = WGPUTextureFormat_RGBA8UnormSrgb,
                .dimension = WGPUTextureViewDimension_2D,
                .baseMipLevel = 0, .mipLevelCount = 1,
                .baseArrayLayer = 0, .arrayLayerCount = 1,
                .aspect = WGPUTextureAspect_All,
            };
            WGPUTextureView cursorView = wgpuTextureCreateView(appState.cursorTextures[c][imageIndex], &viewDesc);

            WGPUCommandEncoderDescriptor encoderDesc = { .label = { .data = "cursor", .length = 6 } };
            WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(appState.wgpuDevice, &encoderDesc);

            // Clear cursor to bright color (left=cyan, right=magenta)
            float cursorColor[2][4] = {
                { 0.0f, 1.0f, 1.0f, 1.0f },  // Cyan for left
                { 1.0f, 0.0f, 1.0f, 1.0f },  // Magenta for right
            };
            WGPURenderPassColorAttachment colorAttachment = {
                .view = cursorView,
                .depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
                .loadOp = WGPULoadOp_Clear,
                .storeOp = WGPUStoreOp_Store,
                .clearValue = { cursorColor[c][0], cursorColor[c][1], cursorColor[c][2], cursorColor[c][3] },
            };
            WGPURenderPassDescriptor renderPassDesc = {
                .colorAttachmentCount = 1,
                .colorAttachments = &colorAttachment,
            };
            WGPURenderPassEncoder renderPass = wgpuCommandEncoderBeginRenderPass(encoder, &renderPassDesc);
            wgpuRenderPassEncoderEnd(renderPass);
            wgpuRenderPassEncoderRelease(renderPass);

            WGPUCommandBuffer cmdBuffer = wgpuCommandEncoderFinish(encoder, NULL);
            wgpuQueueSubmit(appState.wgpuQueue, 1, &cmdBuffer);
            wgpuCommandBufferRelease(cmdBuffer);
            wgpuCommandEncoderRelease(encoder);
            wgpuTextureViewRelease(cursorView);

            XrSwapchainImageReleaseInfo releaseInfo = {.type = XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
            XR_CHECK(xrReleaseSwapchainImage(appState.xrCursorSwapchains[c], &releaseInfo));

            // Set up cursor layer
            cursorLayers[c].type = XR_TYPE_COMPOSITION_LAYER_QUAD;
            cursorLayers[c].layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
            cursorLayers[c].space = appState.xrLocalSpace;
            cursorLayers[c].eyeVisibility = XR_EYE_VISIBILITY_BOTH;
            cursorLayers[c].subImage.swapchain = appState.xrCursorSwapchains[c];
            cursorLayers[c].subImage.imageRect.extent.width = 64;
            cursorLayers[c].subImage.imageRect.extent.height = 64;
            cursorLayers[c].pose.orientation.w = 1.0f;
            cursorLayers[c].pose.position.x = appState.cursorPos[c].x;
            cursorLayers[c].pose.position.y = appState.cursorPos[c].y;
            cursorLayers[c].pose.position.z = appState.cursorPos[c].z;
            cursorLayers[c].size.width = 0.05f;   // 5cm cursor
            cursorLayers[c].size.height = 0.05f;

            layers[layerCount++] = (XrCompositionLayerBaseHeader*)&cursorLayers[c];
        }

        // Wait for GPU after all rendering
        wgpuDevicePoll(appState.wgpuDevice, true, NULL);
    }

    XrFrameEndInfo endInfo = {
        .type = XR_TYPE_FRAME_END_INFO,
        .displayTime = frameState.predictedDisplayTime,
        .environmentBlendMode = appState.passthroughEnabled ?
            XR_ENVIRONMENT_BLEND_MODE_ALPHA_BLEND : XR_ENVIRONMENT_BLEND_MODE_OPAQUE,
        .layerCount = layerCount,
        .layers = layers,
    };
    XR_CHECK(xrEndFrame(appState.xrSession, &endInfo));

    appState.time += 0.016f;
}

/*
================================================================================
Session Management
================================================================================
*/

static void handleSessionStateChange(XrSessionState newState) {
    ALOGI("Session state: %d -> %d", appState.xrSessionState, newState);
    appState.xrSessionState = newState;

    switch (newState) {
        case XR_SESSION_STATE_READY: {
            XrSessionBeginInfo beginInfo = {
                .type = XR_TYPE_SESSION_BEGIN_INFO,
                .primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,
            };
            XR_CHECK(xrBeginSession(appState.xrSession, &beginInfo));
            appState.xrSessionRunning = true;
            break;
        }
        case XR_SESSION_STATE_STOPPING:
            XR_CHECK(xrEndSession(appState.xrSession));
            appState.xrSessionRunning = false;
            break;
        case XR_SESSION_STATE_EXITING:
        case XR_SESSION_STATE_LOSS_PENDING:
            appState.xrSessionRunning = false;
            break;
        default:
            break;
    }
}

static void pollEvents(void) {
    XrEventDataBuffer eventBuffer;
    for (;;) {
        eventBuffer.type = XR_TYPE_EVENT_DATA_BUFFER;
        eventBuffer.next = NULL;
        if (xrPollEvent(appState.xrInstance, &eventBuffer) != XR_SUCCESS) break;

        if (eventBuffer.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
            XrEventDataSessionStateChanged* event = (XrEventDataSessionStateChanged*)&eventBuffer;
            handleSessionStateChange(event->state);
        }
    }
}

/*
================================================================================
Android App Glue
================================================================================
*/

static void handleCmd(struct android_app* app, int32_t cmd) {
    switch (cmd) {
        case APP_CMD_RESUME:
            appState.resumed = true;
            break;
        case APP_CMD_PAUSE:
            appState.resumed = false;
            break;
        default:
            break;
    }
}

void android_main(struct android_app* app) {
    ALOGI("XrCompositor_WebGPU starting (wgpu-native version)...");

    memset(&appState, 0, sizeof(appState));
    appState.app = app;
    app->onAppCmd = handleCmd;

    if (!initOpenXR()) {
        ALOGE("Failed to initialize OpenXR");
        return;
    }

    if (!initVulkan()) {
        ALOGE("Failed to initialize Vulkan");
        return;
    }

    if (!createXrSession()) {
        ALOGE("Failed to create OpenXR session");
        return;
    }

    if (!initPassthrough()) {
        ALOGW("Failed to initialize passthrough (continuing without it)");
    }

    if (!initXrActions()) {
        ALOGE("Failed to initialize OpenXR actions");
        return;
    }

    if (!initWebGPU()) {
        ALOGE("Failed to initialize WebGPU");
        return;
    }

    ALOGI("Initialization complete, entering main loop");

    while (!app->destroyRequested) {
        int events;
        struct android_poll_source* source;
        while (ALooper_pollAll(0, NULL, &events, (void**)&source) >= 0) {
            if (source) source->process(app, source);
        }

        pollEvents();

        if (appState.xrSessionRunning) {
            renderFrame();
        } else {
            usleep(10000);
        }
    }

    ALOGI("Shutting down...");

    // Wait for GPU work to complete before cleanup
    if (appState.wgpuDevice) {
        wgpuDevicePoll(appState.wgpuDevice, true, NULL);
    }

    // Cleanup wgpu resources using standard wgpu-native API
    for (int q = 0; q < 2; q++) {
        if (appState.swapchainTextures[q]) {
            for (uint32_t i = 0; i < appState.xrSwapchainImageCount[q]; i++) {
                if (appState.swapchainTextures[q][i]) {
                    wgpuTextureRelease(appState.swapchainTextures[q][i]);
                }
            }
            free(appState.swapchainTextures[q]);
        }
    }
    sharedRendererDestroy(&appState.sharedRenderer);
    if (appState.wgpuQueue) wgpuQueueRelease(appState.wgpuQueue);
    if (appState.wgpuDevice) wgpuDeviceRelease(appState.wgpuDevice);

    // Cleanup passthrough
    if (appState.xrPassthroughLayer) {
        PFN_xrDestroyPassthroughLayerFB xrDestroyPassthroughLayerFB = NULL;
        xrGetInstanceProcAddr(appState.xrInstance, "xrDestroyPassthroughLayerFB",
            (PFN_xrVoidFunction*)&xrDestroyPassthroughLayerFB);
        if (xrDestroyPassthroughLayerFB) xrDestroyPassthroughLayerFB(appState.xrPassthroughLayer);
    }
    if (appState.xrPassthrough) {
        PFN_xrDestroyPassthroughFB xrDestroyPassthroughFB = NULL;
        xrGetInstanceProcAddr(appState.xrInstance, "xrDestroyPassthroughFB",
            (PFN_xrVoidFunction*)&xrDestroyPassthroughFB);
        if (xrDestroyPassthroughFB) xrDestroyPassthroughFB(appState.xrPassthrough);
    }

    // Cleanup OpenXR
    for (int q = 0; q < 2; q++) {
        if (appState.xrSwapchains[q]) xrDestroySwapchain(appState.xrSwapchains[q]);
        free(appState.xrSwapchainImages[q]);
    }
    if (appState.xrLocalSpace) xrDestroySpace(appState.xrLocalSpace);
    if (appState.xrSession) xrDestroySession(appState.xrSession);
    if (appState.xrInstance) xrDestroyInstance(appState.xrInstance);

    // Cleanup Vulkan
    if (appState.vkDevice) vkDestroyDevice(appState.vkDevice, NULL);
    if (appState.vkInstance) vkDestroyInstance(appState.vkInstance, NULL);

    ALOGI("Shutdown complete");
}
