import Foundation

/// View-only filtering of the bounded runtime output: newest lines, an
/// optional text match and an optional warnings-and-errors view. The
/// underlying output and Copy are unaffected.
public enum LogFilter {
    public static let problemMarkers = ["error", "warn", "panic", "fatal", "failed", "traceback", "exception"]

    public enum Level: Sendable, Equatable { case error, warning, info }

    /// Severity for colouring a line: errors and panics, then warnings.
    public static func level(_ line: Substring) -> Level {
        if let explicit = explicitLevel(line) { return explicit }
        let lower = line.lowercased()
        if ["error", "panic", "fatal", "failed", "traceback", "exception"].contains(where: { lower.contains($0) }) { return .error }
        if lower.contains("warn") { return .warning }
        return .info
    }

    /// The runtime's own level word ("2026-… INFO target: message"). It wins
    /// over keywords, so "INFO … failed_requests=0" is not shown as a problem.
    private static func explicitLevel(_ line: Substring) -> Level? {
        for word in line.split(whereSeparator: \.isWhitespace).prefix(3) {
            switch word {
            case "ERROR": return .error
            case "WARN": return .warning
            case "INFO", "DEBUG", "TRACE": return .info
            default: continue
            }
        }
        return nil
    }

    public static func isProblem(_ line: Substring) -> Bool {
        if let explicit = explicitLevel(line) { return explicit != .info }
        let lower = line.lowercased()
        return problemMarkers.contains { lower.contains($0) }
    }

    /// Returns the matching lines (at most `lastLines`, newest kept) and how
    /// many lines matched before that limit.
    public static func apply(_ text: String, query: String = "", problemsOnly: Bool = false,
                             lastLines: Int? = nil) -> (text: String, matched: Int, total: Int) {
        let lines = text.split(whereSeparator: \.isNewline)
        let needle = query.trimmingCharacters(in: .whitespaces)
        let matched = lines.filter { line in
            (needle.isEmpty || line.localizedCaseInsensitiveContains(needle)) && (!problemsOnly || isProblem(line))
        }
        let shown = lastLines.map { matched.suffix(max(0, $0)) } ?? matched[...]
        return (shown.joined(separator: "\n"), matched.count, lines.count)
    }
}
