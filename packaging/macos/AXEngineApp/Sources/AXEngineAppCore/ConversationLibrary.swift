import Foundation

/// One saved conversation as the history list shows it.
public struct ConversationSummary: Identifiable, Equatable, Sendable {
    public let url: URL
    public let title: String
    public let updated: Date
    public let messageCount: Int
    /// False when the file is damaged, too large or from a newer version. It
    /// is listed so the user can find it, and never changed.
    public let readable: Bool
    public var id: String { url.lastPathComponent }

    public func matches(_ query: String) -> Bool {
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines)
        return needle.isEmpty || title.localizedCaseInsensitiveContains(needle)
    }
}

/// Files of the conversation folder: one JSON archive per conversation.
enum ConversationLibrary {
    static func newFile(in folder: URL) -> URL { folder.appendingPathComponent(UUID().uuidString + ".json") }

    static func files(in folder: URL) -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.contentModificationDateKey])) ?? [])
            .filter { $0.pathExtension == "json" && !$0.lastPathComponent.hasPrefix(".") }
    }

    static func modified(_ url: URL) -> Date {
        // Resource values are cached per URL value; ask the file itself.
        ((try? FileManager.default.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date) ?? .distantPast
    }

    /// Newest first. Reads each bounded file, so call it off the main actor.
    static func summaries(in folder: URL) -> [ConversationSummary] {
        files(in: folder).map { url in
            guard let archive = try? ConversationArchive.read(url) else {
                return ConversationSummary(url: url, title: "Unreadable conversation", updated: modified(url), messageCount: 0, readable: false)
            }
            return ConversationSummary(url: url, title: archive.displayTitle, updated: modified(url),
                                       messageCount: archive.messages.count, readable: true)
        }.sorted { $0.updated == $1.updated ? $0.id < $1.id : $0.updated > $1.updated }
    }

    /// The first line of the first prompt, shortened for a list row.
    static func defaultTitle(_ messages: [ChatMessage]) -> String {
        let prompt = messages.first { $0.role == "user" }?.content ?? ""
        let line = prompt.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }.first { !$0.isEmpty } ?? ""
        return line.isEmpty ? "New conversation" : line.count > 60 ? line.prefix(60).trimmingCharacters(in: .whitespaces) + "…" : line
    }
}
