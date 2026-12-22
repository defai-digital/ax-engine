import SwiftUI
import AppKit
import AXEngineAppCore

/// Launch flags for screenshot and end-to-end QA of source builds. They do
/// nothing in a distribution build (no development runtime in Info.plist).
///   -AXStartServer YES            start the preselected model once the scan allows it
///   -AXCompareModelB <substring>  with -AXComparePrompt <text>: run A/B compare
///                                 against the first servable model whose path matches
///   -AXSettingsPane <general|server|models|playground|advanced>  first Settings tab (with -AXOpenSettings YES)
///   -AXFinishThenStop YES         with -AXStartServer: once a request streams, choose
///                                 "Finish Reply, Then Stop" (the Stop dialog's button)
///   -AXSimulatePressure <Warning|Critical>  show a memory pressure event (needs live activity on)
///   -AXModelsSection <library|catalog|transfers>  first Models segment; -AXCatalogSearch <text> prefills its search
///   -AXShowMenuPanel YES          also show the menu bar panel in a window for screenshots
///   -AXWindowSize <width>x<height>  resize the main window
///   -AXSendPrompt <text>          with -AXStartServer: send one Playground message once ready
@MainActor
enum QALaunch {
    nonisolated static var enabled: Bool { Bundle.main.object(forInfoDictionaryKey: "AXEngineDevelopmentRuntime") != nil }

    static func run(_ model: ApplicationModel) async {
        guard enabled else { return }
        let defaults = UserDefaults.standard
        if defaults.bool(forKey: "AXShowMenuPanel") { showMenuPanel(model) }
        if let size = defaults.string(forKey: "AXWindowSize")?.split(separator: "x").compactMap({ Double($0) }), size.count == 2 {
            NSApp.windows.first { $0.identifier?.rawValue.hasPrefix("main") == true }?.setContentSize(NSSize(width: size[0], height: size[1]))
        }
        if let level = defaults.string(forKey: "AXSimulatePressure") {
            try? await Task.sleep(for: .seconds(3))
            model.hostMonitor.simulatePressure(level)
        }
        if defaults.bool(forKey: "AXStartServer") {
            guard await wait(seconds: 180, { model.canStartServer }) else { return }
            model.startServer()
            if defaults.bool(forKey: "AXFinishThenStop") {
                guard await wait(seconds: 900, { model.runtime.ready }),
                      await wait(seconds: 600, { model.inferenceActive }) else { return }
                model.stopWhenIdle()
            }
        }
        if let prompt = defaults.string(forKey: "AXSendPrompt") {
            guard await wait(seconds: 900, { model.runtime.ready && model.runtime.models.first != nil }),
                  let connection = model.runtime.connection, let id = model.runtime.models.first?.id else { return }
            model.chat.send(prompt, model: id, connection: connection, settings: model.settings)
        }
        if let match = defaults.string(forKey: "AXCompareModelB"), let prompt = defaults.string(forKey: "AXComparePrompt") {
            // The library scan can finish after the server is ready; B may be in its tail.
            guard await wait(seconds: 900, { model.runtime.ready && model.runtime.owned && !model.models.scanning }) else { return }
            let find = { model.servableModels.first(where: { $0.path.contains(match) && $0.path != model.runtime.selectedModel })?.path }
            // A large or cold Hugging Face cache can outlast one scan; retry once, like Retry scan.
            if find() == nil { await model.models.scan(settings: model.settings) }
            guard let path = find() else { return }
            model.compare.prompt = prompt
            model.runCompare(bPath: path, confirmed: true)
        }
    }

    private static var menuPanel: NSPanel?
    private static func showMenuPanel(_ model: ApplicationModel) {
        let host = NSHostingView(rootView: MenuBarContent(model: model, runtime: model.runtime).tint(Brand.accent))
        let panel = NSPanel(contentRect: NSRect(origin: .zero, size: host.fittingSize),
                            styleMask: [.titled, .utilityWindow], backing: .buffered, defer: false)
        panel.title = "Menu Bar Panel (QA)"
        panel.contentView = host
        panel.setFrameOrigin(NSPoint(x: 40, y: 200))
        panel.orderFrontRegardless()
        menuPanel = panel
    }

    private static func wait(seconds: Double, _ condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline && !Task.isCancelled {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(500))
        }
        return !Task.isCancelled && condition()
    }
}
