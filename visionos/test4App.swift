//
//  test4App.swift
//  test4
//
//  Created by Olga Glukhova on 01/01/2026.
//

import ARKit
import CompositorServices
import SwiftUI

struct ImmersiveSpaceContent: CompositorContent {
    var body: some CompositorContent {
        CompositorLayer(configuration: self) { @MainActor layerRenderer in
            Renderer.startRenderLoop(layerRenderer, arSession: ARKitSession())
        }
    }
}

extension ImmersiveSpaceContent: CompositorLayerConfiguration {
    func makeConfiguration(capabilities: LayerRenderer.Capabilities, configuration: inout LayerRenderer.Configuration) {
        let foveationEnabled = capabilities.supportsFoveation
        configuration.isFoveationEnabled = foveationEnabled

        let options: LayerRenderer.Capabilities.SupportedLayoutsOptions = foveationEnabled ? [.foveationEnabled] : []
        let supportedLayouts = capabilities.supportedLayouts(options: options)

        configuration.layout = supportedLayouts.contains(.layered) ? .layered : .dedicated

        #if !targetEnvironment(simulator)
        configuration.supportsMTL4 = true
        #endif
    }
}

struct AutoOpenImmersiveView: View {
    @Environment(\.openImmersiveSpace) private var openImmersiveSpace
    @Environment(\.dismissWindow) private var dismissWindow

    var body: some View {
        Color.clear
            .task {
                await openImmersiveSpace(id: "ImmersiveSpace")
                dismissWindow()
            }
    }
}

@main
struct test4App: App {
    var body: some Scene {
        WindowGroup {
            AutoOpenImmersiveView()
        }
        .windowStyle(.volumetric)
        .defaultSize(width: 0.1, height: 0.1, depth: 0.1, in: .meters)

        ImmersiveSpace(id: "ImmersiveSpace") {
            ImmersiveSpaceContent()
        }
        .immersionStyle(selection: .constant(.full), in: .full)
    }
}
