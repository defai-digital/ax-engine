import Foundation
import Combine
import AxEngine

public struct ChatMessage: Codable, Equatable, Identifiable, Sendable {
    public let id: UUID
    public let role: String
    public var content: String
    public var reasoning: String
    public var state: String
    public var performance: ChatPerformance?
    /// The model that wrote this reply; a conversation can span several.
    public var model: String?
    /// The runtime's finish reason, such as "stop" or "length".
    public var finishReason: String?
    /// The reply ended at the output-token limit, not at its own end.
    public var reachedOutputLimit: Bool { state == "Complete" && finishReason == "length" }
    public init(role: String, content: String, reasoning: String = "", state: String = "Complete") {
        id = UUID(); self.role = role; self.content = content; self.reasoning = reasoning; self.state = state
    }
}

enum ConversationLimits {
    static let messages = 200
    static let textBytes = 4 * 1024 * 1024
    static let archiveBytes = 8 * 1024 * 1024
    static let promptBytes = 256 * 1024
    static let titleCharacters = 120
    static let replyBytes = 2 * 1024 * 1024
    // Space for terminal state and the small, fixed-shape timing record.
    static let terminalMetadataBytes = 16 * 1024
}

private struct BoundedMessages: Decodable {
    let values: [ChatMessage]
    init(from decoder: Decoder) throws {
        var container = try decoder.unkeyedContainer()
        guard (container.count ?? 0) <= ConversationLimits.messages else {
            throw AppFailure.message("Saved conversation exceeds 200 messages. The file has been kept.")
        }
        var values: [ChatMessage] = []
        var textBytes = 0
        while !container.isAtEnd {
            guard values.count < ConversationLimits.messages else {
                throw AppFailure.message("Saved conversation exceeds 200 messages. The file has been kept.")
            }
            let message = try container.decode(ChatMessage.self)
            textBytes += message.content.utf8.count + message.reasoning.utf8.count
            guard textBytes <= ConversationLimits.textBytes else {
                throw AppFailure.message("Saved conversation exceeds 4 MiB of text. The file has been kept.")
            }
            values.append(message)
        }
        self.values = values
    }
}

struct ConversationArchive: Codable {
    let schemaVersion: Int
    let model: String?
    let messages: [ChatMessage]
    /// A name the user chose; otherwise the list shows the first prompt.
    let title: String?
    let systemPrompt: String?
    var displayTitle: String { title ?? ConversationLibrary.defaultTitle(messages) }
    init(schemaVersion: Int, model: String?, messages: [ChatMessage], title: String? = nil, systemPrompt: String? = nil) {
        self.schemaVersion = schemaVersion; self.model = model; self.messages = messages
        self.title = title; self.systemPrompt = systemPrompt
    }
    private enum CodingKeys: String, CodingKey { case schemaVersion, model, messages, title, systemPrompt }
    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        schemaVersion = try container.decode(Int.self, forKey: .schemaVersion)
        guard schemaVersion == 1 else { throw AppFailure.message("Unsupported saved conversation version. The file has been kept.") }
        model = try container.decodeIfPresent(String.self, forKey: .model)
        messages = try container.decode(BoundedMessages.self, forKey: .messages).values
        title = try container.decodeIfPresent(String.self, forKey: .title)
        systemPrompt = try container.decodeIfPresent(String.self, forKey: .systemPrompt)
    }

    /// Reads one bounded file. Replies that were streaming when the app ended
    /// come back as Interrupted.
    static func read(_ url: URL) throws -> ConversationArchive {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        let data = try file.read(upToCount: ConversationLimits.archiveBytes + 1) ?? Data()
        guard data.count <= ConversationLimits.archiveBytes else {
            throw AppFailure.message("Saved conversation exceeds 8 MiB. The file has been kept.")
        }
        let decoder = JSONDecoder()
        let archive: ConversationArchive
        // The first releases saved a bare message array.
        if data.first(where: { ![9, 10, 13, 32].contains($0) }) == 91 {
            let messages = try decoder.decode(BoundedMessages.self, from: data).values
            archive = .init(schemaVersion: 1, model: nil, messages: messages)
        } else {
            archive = try decoder.decode(ConversationArchive.self, from: data)
        }
        var messages = archive.messages
        for index in messages.indices {
            if messages[index].state == "Streaming" { messages[index].state = "Interrupted" }
            if messages[index].state != "Complete" { messages[index].performance = nil }
        }
        return .init(schemaVersion: 1, model: archive.model, messages: messages, title: archive.title, systemPrompt: archive.systemPrompt)
    }
}

/// Counts escaped JSON text as well as UTF-8 bytes before retaining a stream delta.
/// This prevents a control-character-heavy reply from overflowing the archive
/// even when its unescaped display text still fits.
struct ConversationReplyBudget {
    var remainingTextBytes: Int
    var remainingArchiveBytes: Int
    private(set) var replyBytes = 0

    mutating func admit(_ text: String) throws -> Bool {
        let bytes = text.utf8.count
        guard bytes <= remainingTextBytes,
              bytes <= ConversationLimits.replyBytes - replyBytes else { return false }
        let encodedBytes = Self.encodedJSONBytes(text)
        guard encodedBytes <= remainingArchiveBytes else { return false }
        remainingTextBytes -= bytes; remainingArchiveBytes -= encodedBytes; replyBytes += bytes
        return true
    }

    /// Bytes of `text` inside a Foundation `JSONEncoder` string literal,
    /// without its quotes. This runs once per streamed delta, so it counts
    /// instead of allocating an encoder per token. Foundation writes `"`,
    /// `\`, `/`, `\b \t \n \f \r` as two bytes and other C0
    /// controls as six (`\u00XX`); everything else is plain UTF-8.
    static func encodedJSONBytes(_ text: String) -> Int {
        var total = 0
        for byte in text.utf8 {
            switch byte {
            case 0x22, 0x2F, 0x5C, 0x08, 0x09, 0x0A, 0x0C, 0x0D: total += 2
            case 0x00..<0x20: total += 6
            default: total += 1
            }
        }
        return total
    }
}

@MainActor
public final class ChatStore: ObservableObject {
    @Published public private(set) var messages: [ChatMessage] = []
    @Published public private(set) var generating = false
    @Published public private(set) var error: String?
    @Published public private(set) var firstTokenSeconds: Double?
    @Published public private(set) var elapsedSeconds: Double?
    @Published public var systemPrompt = ""
    @Published public var draft = ""
    @Published public var selectedModel = ""
    @Published public var followOutput = true
    private var task: Task<Void, Never>?
    private var requestID: Int?
    private var activeConnection: EngineConnection?
    /// The file of the open conversation.
    public private(set) var storage: URL
    /// Folder of saved conversations, or nil for a single-file store.
    private let folder: URL?
    /// Saved conversations, newest first. Loaded by `refreshConversations`.
    @Published public private(set) var conversations: [ConversationSummary] = []
    @Published public private(set) var title: String?
    private var listing: Task<Void, Never>?
    public var hasHistory: Bool { folder != nil }
    public var currentID: String { storage.lastPathComponent }
    @Published public private(set) var recoveryRequired = false
    private var content = "", reasoning = ""
    /// Set when a delta arrives; the 50 ms flush publishes only then.
    private var pendingFlush = false
    private var conversationModel: String?
    private var flushTask: Task<Void, Never>?

    /// A store for one file.
    public init(storage: URL) {
        self.storage = storage; folder = nil
        if FileManager.default.fileExists(atPath: storage.path) { load(storage) }
    }

    /// A store over a folder of conversations. `legacy` is the single file
    /// earlier versions kept; it is moved into the folder once. The most
    /// recent conversation opens.
    public init(folder: URL, legacy: URL? = nil) {
        self.folder = folder; storage = ConversationLibrary.newFile(in: folder)
        let fm = FileManager.default
        if let legacy, fm.fileExists(atPath: legacy.path) {
            let empty = (try? ConversationArchive.read(legacy))?.messages.isEmpty == true
            // Moving keeps an unreadable file intact, and keeps its date.
            if !empty {
                do {
                    try fm.createDirectory(at: folder, withIntermediateDirectories: true)
                    try fm.moveItem(at: legacy, to: ConversationLibrary.newFile(in: folder))
                } catch { self.error = "Could not move the saved conversation: " + error.localizedDescription }
            }
        }
        if let latest = ConversationLibrary.files(in: folder).max(by: { ConversationLibrary.modified($0) < ConversationLibrary.modified($1) }) {
            storage = latest; load(latest)
        }
    }

    private func load(_ url: URL) {
        do {
            let archive = try ConversationArchive.read(url)
            messages = archive.messages; title = archive.title; systemPrompt = archive.systemPrompt ?? ""
            conversationModel = archive.model
            recoveryRequired = false
        } catch {
            messages = []; title = nil; conversationModel = nil; recoveryRequired = true
            self.error = "Conversation recovery: " + error.localizedDescription
                + (folder == nil ? " Reveal the saved file or clear it to start a new conversation."
                                 : " Reveal the saved file, or start a new conversation; the file is kept.")
        }
    }

    // MARK: - History

    /// Re-reads the list off the main actor. Calls run in order, so the list a
    /// caller waited for is never older than its own changes.
    public func refreshConversations() async {
        guard let folder else { return }
        let previous = listing
        let task = Task { [weak self] in
            await previous?.value
            let list = await Task.detached(priority: .userInitiated) { ConversationLibrary.summaries(in: folder) }.value
            guard let self, list != self.conversations else { return }
            self.conversations = list
        }
        listing = task
        await task.value
    }

    private func reset(to file: URL) {
        storage = file; messages = []; title = nil; conversationModel = nil; error = nil; recoveryRequired = false
        content = ""; reasoning = ""; firstTokenSeconds = nil; elapsedSeconds = nil
    }

    /// Starts an empty conversation; the current one stays in the history.
    /// The system prompt and any unsent text carry over.
    public func newConversation() {
        guard !generating else { return }
        guard let folder else { clear(); return }
        guard !messages.isEmpty || recoveryRequired else { return }
        reset(to: ConversationLibrary.newFile(in: folder))
    }

    public func open(_ summary: ConversationSummary) {
        guard !generating, folder != nil, summary.id != currentID else { return }
        reset(to: summary.url)
        load(summary.url)
    }

    public func rename(_ summary: ConversationSummary, to name: String) {
        guard summary.readable, !generating else { return }
        let trimmed = String(name.trimmingCharacters(in: .whitespacesAndNewlines).prefix(ConversationLimits.titleCharacters))
        // An empty name returns to the first prompt.
        let chosen = trimmed.isEmpty ? nil : trimmed
        if summary.id == currentID {
            title = chosen; persist()
        } else {
            do {
                let archive = try ConversationArchive.read(summary.url)
                let date = ConversationLibrary.modified(summary.url)
                try Self.write(.init(schemaVersion: 1, model: archive.model, messages: archive.messages, title: chosen,
                                     systemPrompt: archive.systemPrompt), to: summary.url)
                // Renaming is not activity; keep the row where it was.
                try? FileManager.default.setAttributes([.modificationDate: date], ofItemAtPath: summary.url.path)
            } catch { self.error = "Could not rename the conversation: " + error.localizedDescription }
        }
        Task { await refreshConversations() }
    }

    public func delete(_ summary: ConversationSummary) {
        guard let folder, !generating else { return }
        do { try FileManager.default.removeItem(at: summary.url) }
        catch { self.error = "Could not delete the conversation: " + error.localizedDescription; return }
        conversations.removeAll { $0.id == summary.id }
        if summary.id == currentID { reset(to: ConversationLibrary.newFile(in: folder)) }
    }

    /// Deletes every readable conversation in the folder. Unreadable files are
    /// kept; they can be deleted one at a time.
    public func deleteAllConversations() async {
        guard folder != nil, !generating else { return }
        await refreshConversations()
        for summary in conversations where summary.readable { delete(summary) }
    }

    /// Sends a prompt. With `replacing`, it takes the place of that earlier
    /// user message and everything after it, once the request is accepted.
    public func send(_ prompt: String, model: String, connection: EngineConnection, settings: AppSettings,
                     supportsTemperature: Bool = true, replacing: UUID? = nil) {
        let kept = replacing.flatMap { id in messages.firstIndex { $0.id == id && $0.role == "user" } }
            .map { Array(messages[..<$0]) } ?? messages
        beginSend(prompt, model: model, connection: connection, settings: settings,
                  supportsTemperature: supportsTemperature, previousMessages: kept)
    }

    private func beginSend(_ prompt: String, model: String, connection: EngineConnection, settings: AppSettings,
                           supportsTemperature: Bool, previousMessages: [ChatMessage]) {
        let prompt = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !generating, !prompt.isEmpty else { return }
        guard prompt.utf8.count <= ConversationLimits.promptBytes else { error = "The message exceeds 256 KiB."; return }
        guard !model.isEmpty else { error = "Select a running model."; return }
        do { try settings.validate() } catch { self.error = error.localizedDescription; return }
        guard !recoveryRequired else { error = "Start a new conversation before sending. The unreadable file has been kept."; return }
        guard systemPrompt.utf8.count <= ConversationLimits.promptBytes else { error = "The system prompt exceeds 256 KiB."; return }
        var reply = ChatMessage(role: "assistant", content: "", state: "Streaming")
        reply.model = model
        let nextMessages = previousMessages + [.init(role: "user", content: prompt), reply]
        let textBytes = nextMessages.reduce(0) { $0 + $1.content.utf8.count + $1.reasoning.utf8.count }
        guard nextMessages.count <= ConversationLimits.messages, textBytes < ConversationLimits.textBytes else {
            error = "This conversation has reached its limit (200 messages or 4 MiB of text). Export it, then start a new conversation to continue."
            return
        }
        let archiveBytes: Int
        do { archiveBytes = try encodedArchive(messages: nextMessages, model: model).count }
        catch { self.error = error.localizedDescription; return }
        guard archiveBytes < ConversationLimits.archiveBytes - ConversationLimits.terminalMetadataBytes else {
            error = "This conversation has reached its saved history limit. Export it, then start a new conversation to continue."
            return
        }
        var replyBudget = ConversationReplyBudget(remainingTextBytes: ConversationLimits.textBytes - textBytes,
            remainingArchiveBytes: ConversationLimits.archiveBytes - ConversationLimits.terminalMetadataBytes - archiveBytes)
        conversationModel = model
        let client = connection.sdk
        activeConnection = connection; requestID = nil; error = nil
        firstTokenSeconds = nil; elapsedSeconds = nil; content = ""; reasoning = ""; pendingFlush = false
        // Failed/stopped turns are visible locally but must not leave orphaned
        // user prompts in the next request's history.
        var history: [OpenAiChatMessage] = []
        var pendingUser: ChatMessage?
        for message in previousMessages {
            if message.role == "user" { pendingUser = message }
            else if message.role == "assistant", message.state == "Complete", let user = pendingUser {
                history.append(.init(role: "user", content: user.content))
                history.append(.init(role: "assistant", content: message.content))
                pendingUser = nil
            }
        }
        if !systemPrompt.isEmpty { history.insert(.init(role: "system", content: systemPrompt), at: 0) }
        history.append(.init(role: "user", content: prompt))
        messages = nextMessages
        generating = true
        let started = Date()
        flushTask = Task {
            while !Task.isCancelled {
                flush()
                try? await Task.sleep(for: .milliseconds(50))
            }
        }
        task = Task {
            defer {
                flushTask?.cancel(); flushTask = nil; flush()
                if let last = messages.indices.last, messages[last].state != "Complete" {
                    messages[last].performance = nil
                }
                generating = false; elapsedSeconds = Date().timeIntervalSince(started)
                requestID = nil; activeConnection = nil; persist()
                content = ""; reasoning = ""; task = nil
            }
            do {
                var request = settings.chatRequest(model: model, messages: history,
                    supportsTemperature: supportsTemperature)
                request.streamOptions = .init(includeUsage: true)
                for try await chunk in client.streamChatCompletion(request) {
                    try Task.checkCancellation()
                    if requestID == nil { requestID = EngineConnection.requestID(chunk.id) }
                    if let measurement = chunk.usage?.axEngine, let last = messages.indices.last {
                        messages[last].performance = ChatPerformance(measurement)
                    }
                    for choice in chunk.choices {
                        if let delta = choice.delta.content, !delta.isEmpty {
                            if firstTokenSeconds == nil { firstTokenSeconds = Date().timeIntervalSince(started) }
                            guard try replyBudget.admit(delta) else { throw AppFailure.message("Conversation memory limit reached. Export it, then start a new conversation to continue.") }
                            content += delta; pendingFlush = true
                        }
                        if let delta = choice.delta.reasoningContent {
                            guard try replyBudget.admit(delta) else { throw AppFailure.message("Conversation memory limit reached. Export it, then start a new conversation to continue.") }
                            reasoning += delta; pendingFlush = true
                        }
                        if let reason = choice.finishReason, let last = messages.indices.last { messages[last].finishReason = reason }
                        if choice.finishReason == "error" { throw AppFailure.message("The runtime reported a generation error.") }
                        if choice.finishReason == "tool_calls" { throw AppFailure.message("This conversation requested tools. Tool execution is not enabled in AX Engine GUI.") }
                    }
                }
                try Task.checkCancellation()
                if !messages.isEmpty { messages[messages.count - 1].state = "Complete" }
            } catch {
                if let requestID { try? await connection.cancel(requestID: requestID) }
                if !messages.isEmpty { messages[messages.count - 1].state = Task.isCancelled || error is CancellationError ? "Stopped" : "Failed" }
                if !Task.isCancelled && !(error is CancellationError) { self.error = error.localizedDescription }
            }
        }
    }
    private func flush() {
        guard pendingFlush else { return }
        pendingFlush = false
        guard let last = messages.indices.last, messages[last].role == "assistant" else { return }
        // One array write is one publish, not one per field.
        var message = messages[last]
        message.content = content; message.reasoning = reasoning
        messages[last] = message
    }
    public func stop() async {
        let id = requestID, connection = activeConnection
        task?.cancel()
        // Cancel the transport immediately; the server also cancels on disconnect.
        // Do not hold UI cancellation hostage to the SDK's longer inference timeout.
        if let id, let connection { try? await connection.cancel(requestID: id) }
        await task?.value
    }
    public func clear() {
        guard !generating else { return }
        messages = []; title = nil; conversationModel = nil; error = nil; recoveryRequired = false
        content = ""; reasoning = ""; draft = ""
        firstTokenSeconds = nil; elapsedSeconds = nil; persist()
    }
    public func retry(model: String, connection: EngineConnection, settings: AppSettings, supportsTemperature: Bool) {
        guard !generating, let index = messages.lastIndex(where: { $0.role == "user" }) else { return }
        let prompt = messages[index].content
        // Validate before removing anything: a rejected retry must preserve the
        // original turn just as a rejected Send does.
        guard !model.isEmpty else { error = "Select a running model."; return }
        do { try settings.validate() } catch { self.error = error.localizedDescription; return }
        guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              prompt.utf8.count <= 256 * 1024 else { error = "The saved message cannot be retried."; return }
        beginSend(prompt, model: model, connection: connection, settings: settings,
                  supportsTemperature: supportsTemperature, previousMessages: Array(messages[..<index]))
    }
    private func encodedArchive(messages: [ChatMessage], model: String?) throws -> Data {
        try JSONEncoder().encode(archive(messages: messages, model: model))
    }
    private func archive(messages: [ChatMessage], model: String?) -> ConversationArchive {
        ConversationArchive(schemaVersion: 1, model: model, messages: messages, title: title,
                            systemPrompt: systemPrompt.isEmpty ? nil : systemPrompt)
    }
    public func dismissError() { if !recoveryRequired { error = nil } }

    private static func write(_ archive: ConversationArchive, to url: URL) throws {
        let data = try JSONEncoder().encode(archive)
        guard data.count <= ConversationLimits.archiveBytes else {
            throw AppFailure.message("Conversation exceeds the 8 MiB local history limit. Export it, then start a new one.")
        }
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
    }

    public func export(to destination: URL) {
        guard !generating, !recoveryRequired else { return }
        do {
            let data = try encodedArchive(messages: messages, model: conversationModel)
            guard data.count <= ConversationLimits.archiveBytes else { throw AppFailure.message("Conversation exceeds the export limit.") }
            try data.write(to: destination, options: .atomic)
            try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: destination.path)
        } catch { self.error = "Could not export conversation: " + error.localizedDescription }
    }

    private func persist() {
        guard !recoveryRequired else { return }
        do {
            try Self.write(archive(messages: messages, model: conversationModel), to: storage)
            if folder != nil { Task { await refreshConversations() } }
        } catch { self.error = "Could not save conversation: " + error.localizedDescription }
    }
}
