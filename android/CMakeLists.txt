# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# Licensed under the Oculus SDK License Agreement (the "License");
# you may not use the Oculus SDK except in compliance with the License,
# which is provided at the time of installation or download, or which
# otherwise accompanies this software in either electronic or hard copy form.
#
# You may obtain a copy of the License at
# https://developer.oculus.com/licenses/oculussdk/
#
# Unless required by applicable law or agreed to in writing, the Oculus SDK
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.18)
project(xrcompositor_webgpu C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Release build optimizations
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -O3 -flto -ffast-math -fno-exceptions")
    set(CMAKE_EXE_LINKER_FLAGS_RELEASE "${CMAKE_EXE_LINKER_FLAGS_RELEASE} -O3 -flto -s")
    set(CMAKE_SHARED_LINKER_FLAGS_RELEASE "${CMAKE_SHARED_LINKER_FLAGS_RELEASE} -O3 -flto -s")
endif()

# Find OpenXR loader (provided by prefab)
if(NOT TARGET OpenXR::openxr_loader)
    find_package(OpenXR REQUIRED)
endif()

# wgpu-native library (Rust static library with Vulkan interop extensions)
add_library(wgpu_native STATIC IMPORTED)
set_target_properties(wgpu_native PROPERTIES
    IMPORTED_LOCATION ${CMAKE_CURRENT_SOURCE_DIR}/libs/${ANDROID_ABI}/libwgpu_native.a
)

# Native app glue
add_library(native_app_glue STATIC
    ${ANDROID_NDK}/sources/android/native_app_glue/android_native_app_glue.c
)
target_include_directories(native_app_glue PUBLIC
    ${ANDROID_NDK}/sources/android/native_app_glue
)

# wgpu-native headers location
set(WGPU_NATIVE_FFI ${CMAKE_CURRENT_SOURCE_DIR}/../wgpu-native/ffi)

# Shared renderer library
add_library(shared_renderer STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../shared/src/shared_renderer.c
)
target_include_directories(shared_renderer PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/../shared/include
    ${WGPU_NATIVE_FFI}
    ${WGPU_NATIVE_FFI}/webgpu-headers
)

# Main library
add_library(${PROJECT_NAME} SHARED
    Src/XrCompositor_WebGPU.c
)

target_include_directories(${PROJECT_NAME} PRIVATE
    ${WGPU_NATIVE_FFI}
    ${WGPU_NATIVE_FFI}/webgpu-headers
    ${CMAKE_CURRENT_SOURCE_DIR}/../shared/include
    ${ANDROID_NDK}/sources/android/native_app_glue
)

target_link_libraries(${PROJECT_NAME}
    shared_renderer
    wgpu_native
    OpenXR::openxr_loader
    native_app_glue
    android
    log
    vulkan
    # Additional libs required for static Rust library
    dl
    m
    c++_static
)

target_compile_definitions(${PROJECT_NAME} PRIVATE
    XR_USE_GRAPHICS_API_VULKAN=1
    XR_USE_PLATFORM_ANDROID=1
    VK_USE_PLATFORM_ANDROID_KHR=1
)

set_target_properties(${PROJECT_NAME} PROPERTIES LINK_FLAGS "-u ANativeActivity_onCreate")
