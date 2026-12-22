import Foundation
import Testing
@testable import AXEngineAppCore

private func temporaryFolder() throws -> URL {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    return root
}

private func write(_ prompt: String, to url: URL, age: TimeInterval) throws {
    let archive = ConversationArchive(schemaVersion: 1, model: "m", messages: [
        ChatMessage(role: "user", content: prompt), ChatMessage(role: "assistant", content: "ok")])
    try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    try JSONEncoder().encode(archive).write(to: url)
    try FileManager.default.setAttributes([.modificationDate: Date().addingTimeInterval(-age)], ofItemAtPath: url.path)
}

@Test @MainActor func legacyConversationMovesIntoTheHistoryOnce() async throws {
    let root = try temporaryFolder(); defer { try? FileManager.default.removeItem(at: root) }
    let legacy = root.appendingPathComponent("conversation.json"), folder = root.appendingPathComponent("Conversations")
    try write("Earlier question\nsecond line", to: legacy, age: 60)
    let original = try Data(contentsOf: legacy)
    let chat = ChatStore(folder: folder, legacy: legacy)
    #expect(chat.messages.first?.content == "Earlier question\nsecond line")
    #expect(!FileManager.default.fileExists(atPath: legacy.path))
    #expect(try Data(contentsOf: chat.storage) == original)
    let again = ChatStore(folder: folder, legacy: legacy)
    await again.refreshConversations()
    #expect(again.conversations.map(\.title) == ["Earlier question"])
}

@Test @MainActor func unreadableLegacyConversationIsKeptAndNewOneStarts() async throws {
    let root = try temporaryFolder(); defer { try? FileManager.default.removeItem(at: root) }
    let legacy = root.appendingPathComponent("conversation.json"), folder = root.appendingPathComponent("Conversations")
    let damaged = Data("{not json".utf8)
    try damaged.write(to: legacy)
    let chat = ChatStore(folder: folder, legacy: legacy)
    #expect(chat.recoveryRequired)
    let kept = chat.storage
    chat.newConversation()
    #expect(!chat.recoveryRequired && chat.error == nil && chat.storage != kept)
    #expect(try Data(contentsOf: kept) == damaged)
    await chat.refreshConversations()
    #expect(chat.conversations.map(\.readable) == [false])
    // Delete All only covers conversations the app could read.
    await chat.deleteAllConversations()
    #expect(try Data(contentsOf: kept) == damaged)
}

@Test @MainActor func newConversationKeepsThePreviousOneAndOpensRenamesDeletes() async throws {
    let root = try temporaryFolder(); defer { try? FileManager.default.removeItem(at: root) }
    try write("older", to: root.appendingPathComponent("a.json"), age: 200)
    try write("newer", to: root.appendingPathComponent("b.json"), age: 100)
    let chat = ChatStore(folder: root)
    #expect(chat.currentID == "b.json")
    chat.newConversation()
    #expect(chat.messages.isEmpty && chat.currentID != "b.json")
    // An empty conversation is not written until it has content.
    await chat.refreshConversations()
    #expect(chat.conversations.map(\.title) == ["newer", "older"])
    let older = try #require(chat.conversations.last)
    chat.rename(older, to: "  Project notes ")
    await chat.refreshConversations()
    // Renaming keeps the position; an empty name restores the prompt.
    #expect(chat.conversations.map(\.title) == ["newer", "Project notes"])
    #expect(chat.conversations.filter { $0.matches("project") }.count == 1)
    chat.open(try #require(chat.conversations.last))
    #expect(chat.messages.first?.content == "older" && chat.title == "Project notes")
    chat.rename(try #require(chat.conversations.last), to: " ")
    #expect(chat.title == nil)
    chat.delete(try #require(chat.conversations.first { $0.id == "a.json" }))
    #expect(chat.messages.isEmpty && !FileManager.default.fileExists(atPath: root.appendingPathComponent("a.json").path))
    #expect(FileManager.default.fileExists(atPath: root.appendingPathComponent("b.json").path))
}

@Test func conversationTitlesUseTheFirstPromptLine() {
    #expect(ConversationLibrary.defaultTitle([]) == "New conversation")
    #expect(ConversationLibrary.defaultTitle([ChatMessage(role: "user", content: "\n  Hello there  \nmore")]) == "Hello there")
    #expect(ConversationLibrary.defaultTitle([ChatMessage(role: "user", content: String(repeating: "x", count: 90))]).count == 61)
}

@Test func outputLimitIsReportedOnlyForCompleteReplies() {
    var reply = ChatMessage(role: "assistant", content: "cut")
    reply.finishReason = "length"
    #expect(reply.reachedOutputLimit)
    reply.state = "Stopped"
    #expect(!reply.reachedOutputLimit)
    reply.state = "Complete"; reply.finishReason = "stop"
    #expect(!reply.reachedOutputLimit)
}
