import Foundation
import Testing
import Combine
import AXEngineAppCore
@testable import AXEngineApp

private func tempSettings() throws -> (URL, URL) {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let file = root.appendingPathComponent("settings.json")
    var original = AppSettings()
    original.modelsDirectory = root.appendingPathComponent("models").path
    try original.save(to: file)
    return (root, file)
}

@Test @MainActor func serverOptionsSaveAtOnceAndKeepPendingSettingsEdits() throws {
    let (root, file) = try tempSettings(); defer { try? FileManager.default.removeItem(at: root) }
    let app = ApplicationModel(settingsURL: file)
    app.settingsDraft.port = 32003
    app.settingsDraft.maxTokens = 5000
    app.selectServingMode(.coding)
    app.selectConcurrentRequests(6)
    app.selectRequireAPIKey(true)
    // No page bounce, and the server options are saved without the pending edits.
    #expect(app.page == .home)
    let saved = try AppSettings.load(from: file)
    #expect(saved.servingMode == .coding && saved.concurrentRequests == 6 && saved.requireAPIKey)
    #expect(saved.port == AppSettings().port && saved.maxTokens == AppSettings().maxTokens)
    // The draft keeps its edits and mirrors the saved options, so Revert cannot undo them.
    #expect(app.settingsDraft.port == 32003 && app.settingsDraft.maxTokens == 5000)
    #expect(app.settingsDraft.servingMode == .coding && app.settingsDraft.concurrentRequests == 6 && app.settingsDraft.requireAPIKey)
    app.revertSettings()
    #expect(app.settingsDraft == saved && app.settings == saved)
    app.selectConcurrentRequests(99)
    #expect(app.settings.concurrentRequests == 6)
}

@Test @MainActor func serveIgnoresModelsThatAreNotServable() throws {
    let (root, file) = try tempSettings(); defer { try? FileManager.default.removeItem(at: root) }
    let app = ApplicationModel(settingsURL: file)
    app.page = .models
    app.serve("/not/in/the/library")
    #expect(app.page == .models && app.selectedPath.isEmpty && !app.runtime.owned)
    #expect(!app.canStartServer)
    #expect(app.startBlockReason != nil)
}

@Test @MainActor func menuBarInsertionDoesNotRepublishUnchangedValues() throws {
    let (root, file) = try tempSettings(); defer { try? FileManager.default.removeItem(at: root) }
    let app = ApplicationModel(settingsURL: file)
    let original = app.showsMenuBarItem
    defer { app.showsMenuBarItem = original }
    var changes = 0
    let sink = app.objectWillChange.sink { _ in changes += 1 }
    defer { sink.cancel() }
    // SwiftUI writes the current value back on every scene update.
    for _ in 0..<5 { app.menuBarInsertion.wrappedValue = app.showsMenuBarItem }
    #expect(changes == 0)
    app.menuBarInsertion.wrappedValue = !original
    #expect(changes == 1 && app.showsMenuBarItem == !original)
}

@Test @MainActor func playgroundGenerationSavesAtOnceAndKeepsPendingEdits() throws {
    let (root, file) = try tempSettings(); defer { try? FileManager.default.removeItem(at: root) }
    let app = ApplicationModel(settingsURL: file)
    app.settingsDraft.port = 32004
    app.updateGeneration(maxTokens: 9000, useRuntimeSampling: false, temperature: 0.3)
    let saved = try AppSettings.load(from: file)
    #expect(saved.maxTokens == 9000 && !saved.useRuntimeSampling && saved.temperature == 0.3)
    #expect(saved.port == AppSettings().port && app.settingsDraft.port == 32004)
    // History sits beside this settings file, never in the user's own folder.
    #expect(app.chat.storage.path.hasPrefix(root.path))
}

@Test @MainActor func latencyUsesSecondsWhenLong() {
    #expect(Format.latency(0.312)?.value == "312" && Format.latency(0.312)?.unit == "ms")
    #expect(Format.latency(14.24)?.value == "14.2" && Format.latency(14.24)?.unit == "s")
    #expect(Format.latency(nil) == nil)
}
