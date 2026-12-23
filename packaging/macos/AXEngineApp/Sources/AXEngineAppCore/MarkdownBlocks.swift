import Foundation

/// Splits a reply into ATX headings, fenced code, lists, quotes, tables,
/// rules and runs of inline Markdown.
public enum MarkdownBlocks: Equatable, Sendable {
    case heading(Int, String)
    case text(String)
    case code(language: String?, body: String)
    case list([ListItem])
    case quote(String)
    case table(header: [String], rows: [[String]])
    case rule

    public struct ListItem: Equatable, Sendable {
        /// "•", "3." or a checkbox, ready to draw.
        public let marker: String
        public let level: Int
        public var text: String
        public init(marker: String, level: Int, text: String) { self.marker = marker; self.level = level; self.text = text }
    }

    public static func split(_ prose: String) -> [MarkdownBlocks] {
        var blocks: [MarkdownBlocks] = [], run: [Substring] = []
        var fence: (marker: Character, width: Int, indent: Int, language: String?)?
        func flushText() {
            blocks += blocksOfProse(run)
            run.removeAll()
        }
        let lines = prose.split(omittingEmptySubsequences: false) { $0 == "\n" || $0 == "\r\n" || $0 == "\r" }
        for line in lines {
            let indent = line.prefix { $0 == " " }.count
            let trimmed = line.dropFirst(indent)
            if let open = fence {
                let width = trimmed.prefix { $0 == open.marker }.count
                if indent <= 3, width >= open.width, trimmed.dropFirst(width).allSatisfy({ $0 == " " || $0 == "\t" }) {
                    let body = run.isEmpty ? "" : run.joined(separator: "\n") + "\n"
                    blocks.append(.code(language: open.language, body: body))
                    run.removeAll()
                    fence = nil
                } else {
                    run.append(line.dropFirst(min(open.indent, indent)))
                }
                continue
            }
            if indent <= 3, let marker = trimmed.first, marker == "`" || marker == "~" {
                let width = trimmed.prefix { $0 == marker }.count
                let info = trimmed.dropFirst(width)
                if width >= 3, marker != "`" || !info.contains("`") {
                    flushText()
                    let language = info.split(whereSeparator: \.isWhitespace).first.map(String.init)
                    fence = (marker, width, indent, language)
                    continue
                }
            }
            let hashes = line.prefix { $0 == "#" }.count
            if (1...6).contains(hashes), line.dropFirst(hashes).first == " " {
                flushText()
                blocks.append(.heading(hashes, String(line.dropFirst(hashes + 1)).trimmingCharacters(in: .whitespaces)))
            } else {
                run.append(line)
            }
        }
        if let fence {
            blocks.append(.code(language: fence.language, body: run.joined(separator: "\n")))
        } else {
            flushText()
        }
        return blocks
    }

    /// Lists, quotes, tables and rules inside one run of non-code lines.
    private static func blocksOfProse(_ lines: [Substring]) -> [MarkdownBlocks] {
        var blocks: [MarkdownBlocks] = [], text: [Substring] = []
        func flush() {
            let joined = text.joined(separator: "\n").trimmingCharacters(in: .newlines)
            if !joined.isEmpty { blocks.append(.text(joined)) }
            text.removeAll()
        }
        var index = 0
        while index < lines.count {
            let line = lines[index]
            if index + 1 < lines.count, let columns = tableColumns(header: line, delimiter: lines[index + 1]) {
                flush()
                index += 2
                var rows: [[String]] = []
                while index < lines.count, lines[index].contains("|") {
                    let cells = tableCells(lines[index])
                    // Short rows are padded and long ones cut, as in GitHub tables.
                    rows.append((0..<columns.count).map { $0 < cells.count ? cells[$0] : "" })
                    index += 1
                }
                blocks.append(.table(header: columns, rows: rows))
            } else if isRule(line) {
                flush(); blocks.append(.rule); index += 1
            } else if quoted(line) != nil {
                flush()
                var body: [String] = []
                while index < lines.count, let content = quoted(lines[index]) { body.append(content); index += 1 }
                blocks.append(.quote(body.joined(separator: "\n").trimmingCharacters(in: .newlines)))
            } else if let first = listItem(line) {
                flush()
                var items = [first]
                index += 1
                while index < lines.count {
                    if let next = listItem(lines[index]) {
                        items.append(next)
                    } else if lines[index].allSatisfy(\.isWhitespace) {
                        // A blank line ends the list unless another item or an
                        // indented continuation follows.
                        guard let next = lines[(index + 1)...].first(where: { !$0.allSatisfy(\.isWhitespace) }),
                              listItem(next) != nil || next.first?.isWhitespace == true else { break }
                    } else if lines[index].first?.isWhitespace == true {
                        items[items.count - 1].text += "\n" + lines[index].trimmingCharacters(in: .whitespaces)
                    } else { break }
                    index += 1
                }
                blocks.append(.list(items))
            } else {
                text.append(line); index += 1
            }
        }
        flush()
        return blocks
    }

    private static func isRule(_ line: Substring) -> Bool {
        let marks = line.filter { !$0.isWhitespace }
        guard marks.count >= 3, let mark = marks.first, "-*_".contains(mark) else { return false }
        return marks.allSatisfy { $0 == mark }
    }

    private static func quoted(_ line: Substring) -> String? {
        let trimmed = line.drop { $0 == " " }
        guard trimmed.first == ">" else { return nil }
        let content = trimmed.dropFirst()
        return String(content.first == " " ? content.dropFirst() : content)
    }

    private static func listItem(_ line: Substring) -> ListItem? {
        let indent = line.prefix { $0 == " " || $0 == "\t" }.reduce(0) { $0 + ($1 == "\t" ? 4 : 1) }
        let body = line.drop { $0 == " " || $0 == "\t" }
        let level = min(indent / 2, 6)
        if let bullet = body.first, "-*+".contains(bullet), body.dropFirst().first == " " {
            let text = body.dropFirst(2).trimmingCharacters(in: .whitespaces)
            for (box, mark) in [("[ ] ", "☐"), ("[x] ", "☑"), ("[X] ", "☑")] where text.hasPrefix(box) {
                return ListItem(marker: mark, level: level, text: String(text.dropFirst(box.count)))
            }
            return ListItem(marker: "•", level: level, text: text)
        }
        let digits = body.prefix { $0.isASCII && $0.isNumber }
        let rest = body.dropFirst(digits.count)
        guard (1...9).contains(digits.count), let mark = rest.first, mark == "." || mark == ")", rest.dropFirst().first == " " else { return nil }
        return ListItem(marker: String(digits) + String(mark), level: level, text: rest.dropFirst(2).trimmingCharacters(in: .whitespaces))
    }

    /// Header cells when `delimiter` is a table rule ("| --- | :-: |") with
    /// the same number of columns.
    private static func tableColumns(header: Substring, delimiter: Substring) -> [String]? {
        guard header.contains("|"), delimiter.contains("|"), delimiter.contains("-") else { return nil }
        let rule = tableCells(delimiter), columns = tableCells(header)
        guard rule.count == columns.count, rule.allSatisfy({ cell in
            cell.contains("-") && cell.allSatisfy { $0 == "-" || $0 == ":" }
        }) else { return nil }
        return columns
    }

    private static func tableCells(_ line: Substring) -> [String] {
        var cells: [String] = [], cell = "", escaped = false
        for character in line.trimmingCharacters(in: .whitespaces) {
            if escaped { cell += character == "|" ? "|" : "\\" + String(character); escaped = false }
            else if character == "\\" { escaped = true }
            else if character == "|" { cells.append(cell); cell = "" }
            else { cell.append(character) }
        }
        if escaped { cell += "\\" }
        cells.append(cell)
        // Leading and trailing pipes are optional and delimit nothing.
        if cells.first?.allSatisfy(\.isWhitespace) == true { cells.removeFirst() }
        if cells.last?.allSatisfy(\.isWhitespace) == true { cells.removeLast() }
        return cells.map { $0.trimmingCharacters(in: .whitespaces) }
    }
}
