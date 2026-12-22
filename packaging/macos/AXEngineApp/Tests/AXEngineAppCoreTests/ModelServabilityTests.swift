import Foundation
import Testing
@testable import AXEngineAppCore

@Test func servabilityNamesOnlyDefiniteCases() {
    func reason(_ name: String, _ config: [String: Any]?, manifest: Bool = false) -> String? {
        ModelServability.reason(repository: name, config: config, hasManifest: manifest)
    }
    let language: [String: Any] = ["model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]]
    #expect(reason("models--AutomatosX--AX-Model-CUDA-W4A16", language)?.contains("NVIDIA") == true)
    #expect(reason("Barracuda-7B", language) == nil)
    #expect(reason("Draft", ["model_type": "qwen3", "architectures": ["DFlash2DraftModel"]])?.contains("draft") == true)
    #expect(reason("AXDocLayout", ["architecture": "rtdetrv2_r50vd_m"])?.contains("Not a language model") == true)
    // NVFP4 is a mode the runtime reads, and unknown shapes are left to it.
    #expect(reason("Model-NVFP4", language) == nil)
    #expect(reason("Unusual", ["other": 1], manifest: true) == nil)
    #expect(reason("Empty", [:]) == nil)
    #expect(reason("Unreadable", nil) == nil)
}

@Test func contentSizeFollowsLinksThatAllocatedSizeDoesNot() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: root) }
    let fm = FileManager.default, store = root.appendingPathComponent("elsewhere"), model = root.appendingPathComponent("model")
    try fm.createDirectory(at: store, withIntermediateDirectories: true)
    try fm.createDirectory(at: model, withIntermediateDirectories: true)
    try Data(count: 3_000_000).write(to: store.appendingPathComponent("weights"))
    try Data(count: 1_000).write(to: model.appendingPathComponent("config.json"))
    try fm.createSymbolicLink(at: model.appendingPathComponent("model.safetensors"), withDestinationURL: store.appendingPathComponent("weights"))
    // A linked folder is not walked: it could point back up.
    try fm.createSymbolicLink(at: model.appendingPathComponent("loop"), withDestinationURL: root)
    #expect(ModelFiles.contentSize(of: model) == 3_001_000)
    #expect(try #require(ModelFiles.allocatedSize(of: model)) < 1_000_000)
}

@Test func librarySortPutsServableModelsFirstAndLargestFirst() {
    var small = LocalModel(path: "/a/small", ready: true, managed: true); small.sizeBytes = 10
    var linked = LocalModel(path: "/a/linked", ready: true, managed: false); linked.sizeBytes = 1; linked.contentBytes = 500
    var draft = LocalModel(path: "/a/draft", ready: true, managed: false); draft.unservableReason = "draft"; draft.sizeBytes = 50
    let partial = LocalModel(path: "/a/aaa", ready: false, managed: false)
    let all = [partial, draft, small, linked], checked = Set(all.map(\.path))
    #expect(LibrarySort.status.sorted(all, checked: checked).map(\.path) == ["/a/linked", "/a/small", "/a/draft", "/a/aaa"])
    #expect(LibrarySort.size.sorted(all, checked: checked).map(\.path) == ["/a/linked", "/a/draft", "/a/small", "/a/aaa"])
    #expect(LibrarySort.name.sorted(all, checked: checked, reversed: true).first?.path == "/a/small")
}
