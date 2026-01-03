//
//  Renderer.swift
//  test4
//
//  Swift wrapper for CompositorServices integration with WebGPU Renderer
//

import CompositorServices
import Metal
import ARKit

extension LayerRenderer.Clock.Instant {
    var timeInterval: TimeInterval {
        let components = LayerRenderer.Clock.Instant.epoch.duration(to: self).components
        let nanoseconds = TimeInterval(components.attoseconds / 1_000_000_000)
        return TimeInterval(components.seconds) + (nanoseconds / TimeInterval(NSEC_PER_SEC))
    }
}

final class RendererTaskExecutor: TaskExecutor {
    private let queue = DispatchQueue(label: "RenderThreadQueue", qos: .userInteractive)

    func enqueue(_ job: UnownedJob) {
        queue.async {
            job.runSynchronously(on: self.asUnownedSerialExecutor())
        }
    }

    func asUnownedSerialExecutor() -> UnownedTaskExecutor {
        return UnownedTaskExecutor(ordinary: self)
    }

    static var shared = RendererTaskExecutor()
}

actor Renderer {
    let wgpuRenderer: WGPURenderer
    let layerRenderer: LayerRenderer
    let worldTracking: WorldTrackingProvider
    var perDrawableTarget = [LayerRenderer.Drawable.Target: WGPUDrawableTarget]()

    init(_ layerRenderer: LayerRenderer) {
        self.layerRenderer = layerRenderer

        do {
            self.wgpuRenderer = try WGPURenderer(
                device: layerRenderer.device,
                colorFormat: layerRenderer.configuration.colorFormat,
                depthFormat: layerRenderer.configuration.depthFormat,
                viewCount: layerRenderer.properties.viewCount
            )
        } catch {
            fatalError("Failed to create WGPURenderer: \(error.localizedDescription)")
        }
        self.worldTracking = WorldTrackingProvider()
    }

    private func startARSession(_ arSession: ARKitSession) async {
        do {
            try await arSession.run([worldTracking])
        } catch {
            fatalError("Failed to initialize ARSession")
        }
    }

    @MainActor
    static func startRenderLoop(_ layerRenderer: LayerRenderer, arSession: ARKitSession) {
        Task(executorPreference: RendererTaskExecutor.shared) {
            let renderer = Renderer(layerRenderer)
            await renderer.startARSession(arSession)
            await renderer.renderLoop()
        }
    }

    func renderFrame() {
        guard let frame = layerRenderer.queryNextFrame() else { return }

        let maxBuffers = Int(kWGPUMaxBuffersInFlight)
        guard wgpuRenderer.endFrameEvent.wait(
            untilSignaledValue: wgpuRenderer.committedFrameIndex - UInt64(maxBuffers),
            timeoutMS: 10000
        ) else {
            return
        }

        frame.startUpdate()
        wgpuRenderer.updateDynamicBufferState(withFrameIndex: frame.frameIndex)
        wgpuRenderer.updateGameState()
        frame.endUpdate()

        guard let timing = frame.predictTiming() else { return }
        LayerRenderer.Clock().wait(until: timing.optimalInputTime)

        let drawables = frame.queryDrawables()
        guard !drawables.isEmpty else { return }

        frame.startSubmission()

        for drawable in drawables {
            render(drawable: drawable, frameIndex: frame.frameIndex)
        }

        wgpuRenderer.committedFrameIndex += 1
        frame.endSubmission()
    }

    func render(drawable: LayerRenderer.Drawable, frameIndex: UInt64) {
        let time = drawable.frameTiming.presentationTime.timeInterval
        let deviceAnchor = worldTracking.queryDeviceAnchor(atTimestamp: time)
        drawable.deviceAnchor = deviceAnchor

        // Get or create drawable target
        if perDrawableTarget[drawable.target] == nil {
            perDrawableTarget[drawable.target] = WGPUDrawableTarget(device: wgpuRenderer.device)
        }
        let drawableTarget = perDrawableTarget[drawable.target]!

        drawableTarget.updateBufferState(
            withUniformBufferIndex: wgpuRenderer.uniformBufferIndex,
            frameIndex: frameIndex
        )

        // Compute view projection matrices
        let simdDeviceAnchor = deviceAnchor?.originFromAnchorTransform ?? matrix_identity_float4x4

        func viewProjection(forViewIndex viewIndex: Int) -> float4x4 {
            let view = drawable.views[viewIndex]
            let viewMatrix = (simdDeviceAnchor * view.transform).inverse
            let projectionMatrix = drawable.computeProjection(viewIndex: viewIndex)
            return projectionMatrix * viewMatrix
        }

        let vp0 = viewProjection(forViewIndex: 0)
        let vp1 = drawable.views.count > 1 ? viewProjection(forViewIndex: 1) : matrix_identity_float4x4
        drawableTarget.updateViewProjectionArray(
            withViewProjectionMatrix0: vp0,
            viewProjectionMatrix1: vp1,
            viewCount: drawable.views.count
        )

        // Convert viewports to NSValue array
        let viewports: [NSValue] = drawable.views.map { view in
            var viewport = view.textureMap.viewport
            return NSValue(bytes: &viewport, objCType: "{MTLViewport=dddddd}")
        }

        // Render target array length for layered rendering
        let renderTargetArrayLength = layerRenderer.configuration.layout == .layered ? drawable.views.count : 0

        // Render and handle command buffer
        wgpuRenderer.render(
            withColorTexture: drawable.colorTextures[0],
            depthTexture: drawable.depthTextures[0],
            renderTargetArrayLength: renderTargetArrayLength,
            drawableTarget: drawableTarget,
            viewports: viewports,
            viewCount: drawable.views.count
        ) { [weak self] commandBuffer in
            drawable.encodePresent(commandBuffer: commandBuffer)
            commandBuffer.addCompletedHandler { _ in
                self?.wgpuRenderer.endFrameEvent.signaledValue += 1
            }
            commandBuffer.commit()
        }
    }

    func renderLoop() {
        while true {
            if layerRenderer.state == .invalidated {
                print("Layer is invalidated")
                return
            } else if layerRenderer.state == .paused {
                layerRenderer.waitUntilRunning()
                continue
            } else {
                autoreleasepool {
                    self.renderFrame()
                }
            }
        }
    }
}
