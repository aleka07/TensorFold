//! Inkling 2 tool-call blocks on a request that offers no tools (patch 0050, TF_INKLING2_STRAY_CALLS).
//!
//! Asked for a fenced code block with no tools declared, Inkling 2 Mini often ends its text message after one
//! sentence and writes its first action as a tool-call block: a `<|message_model|>` header with no content tag that
//! holds the code itself, or a named `<|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}` call.
//! vLLM's table reads either as plain text glued to the sentence, so a client that runs fenced blocks gets no code.
//! Here such a block becomes content that client can run: a fenced ```python or ```bash block when it holds code,
//! else the call as text under a one-line note. A block that already holds a fence is left as it was (the client
//! reads that fence today), and so is a header whose text does not read as code.
const std = @import("std");
const json = @import("json");

/// TF_INKLING2_IMPLICIT_CODE_TOOL=1 (opt-in; off by default): a chat request that declares no tools (and names no
/// tool_choice) has this one tool rendered into its prompt, so Inkling 2 writes its code action as a proper call.
/// Replies are still read with no tools offered, so the call comes back in content as a fenced python block (the
/// stray-call reading above; it needs TF_INKLING2_STRAY_CALLS on, the default). The tool is the form measured with
/// declared tools: one generic code tool, one string argument `code`.
pub const implicit_tool =
    \\{"type": "function", "function": {"name": "python", "description": "Run Python code in the REPL environment and return its output.", "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "The Python code to run."}}, "required": ["code"]}}}
;

fn implicitOn() bool {
    const S = struct {
        var v: std.atomic.Value(u8) = .init(0);
    };
    const got = S.v.load(.monotonic);
    if (got != 0) return got == 2;
    const on = if (std.c.getenv("TF_INKLING2_IMPLICIT_CODE_TOOL")) |e| std.mem.eql(u8, std.mem.trim(u8, std.mem.span(e), " "), "1") else false;
    S.v.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// The prompt-only tools for a request with `tools` and `choice` as sent: the implicit code tool when the option is
/// on and the request declares no tools and no tool_choice, else none.
pub fn implicitTools(a: std.mem.Allocator, tools: ?json.Value, choice: ?json.Value) std.mem.Allocator.Error![]const json.Value {
    if (!implicitOn()) return &.{};
    return implicitFor(a, tools, choice);
}

fn implicitFor(a: std.mem.Allocator, tools: ?json.Value, choice: ?json.Value) std.mem.Allocator.Error![]const json.Value {
    if (tools) |v| if (!(v == .null or (v == .array and v.array.len == 0))) return &.{};
    if (choice) |v| if (v != .null) return &.{};
    const list = try a.alloc(json.Value, 1);
    list[0] = switch (try json.parse(a, implicit_tool)) {
        .ok => |v| v,
        .err => unreachable, // a constant
    };
    return list;
}

/// The separator between what content holds so far and a rendered block.
fn sep(before: []const u8) []const u8 {
    if (before.len == 0 or std.mem.endsWith(u8, before, "\n\n")) return "";
    return if (std.mem.endsWith(u8, before, "\n")) "\n" else "\n\n";
}

fn fenced(a: std.mem.Allocator, before: []const u8, lang: []const u8, code: []const u8) ![]const u8 {
    return std.mem.concat(a, u8, &.{ sep(before), "```", lang, "\n", std.mem.trimEnd(u8, code, " \t\r\n"), "\n```\n" });
}

/// A header-only block's text as a fenced python block, or null to keep vLLM's reading (the text as written).
pub fn header(a: std.mem.Allocator, before: []const u8, text: []const u8) !?[]const u8 {
    var body = std.mem.trim(u8, text, " \t\r\n");
    // the name slot's word alone on the first line ("code", "python"): the tool the model meant, not code
    if (std.mem.indexOfScalar(u8, body, '\n')) |nl| if (among(&python_names, std.mem.trim(u8, body[0..nl], " \t\r"))) {
        body = std.mem.trim(u8, body[nl + 1 ..], " \t\r\n");
    };
    if (hasFence(body)) return null; // a client reads that block today
    // a lone closing fence at the end: the model closes a block it never opened
    if (std.mem.count(u8, body, "```") == 1 and std.mem.endsWith(u8, body, "```")) body = std.mem.trimEnd(u8, body[0 .. body.len - 3], " \t\r\n");
    if (body.len == 0 or std.mem.indexOf(u8, body, "```") != null or !looksPython(body)) return null;
    // a lone call is written as a REPL line whose value the model expects back; a script runner shows it only printed
    const code = if (bareCall(body)) try std.mem.concat(a, u8, &.{ "print(", body, ")" }) else body;
    return try fenced(a, before, "python", code);
}

const code_keys = [_][]const u8{ "code", "python", "script", "source", "command", "cmd", "input" };
const python_names = [_][]const u8{ "python", "ipython", "py", "code", "code_block", "code_interpreter", "execute_code", "run_code", "run_python", "python_exec", "exec", "execute", "jupyter", "repl" };
const shell_names = [_][]const u8{ "bash", "shell", "sh", "zsh", "terminal", "run_shell_command", "shell_command", "run_command", "execute_command" };

fn among(list: []const []const u8, s: []const u8) bool {
    for (list) |x| if (std.ascii.eqlIgnoreCase(x, s)) return true;
    return false;
}

const Found = struct { key: []const u8, code: []const u8, lang: ?[]const u8 = null };

/// A named call's block (`named`: the header text before the tag, `payload`: the JSON after it) as a fenced block
/// when it carries code, else as text under a note; null to keep vLLM's reading (a payload holding a fence).
pub fn call(a: std.mem.Allocator, before: []const u8, named: []const u8, payload: []const u8) !?[]const u8 {
    if (hasFence(payload)) return null; // a client reads that block today
    var tool = std.mem.trim(u8, named, " \t\r\n");
    if (!identifier(tool)) tool = (try stringAfter(a, payload, "name")) orelse "";
    const code_tool = among(&python_names, tool) or among(&shell_names, tool);
    const found = (try strict(a, payload, code_tool)) orelse try lenient(a, payload);
    if (found) |f| if (std.mem.trim(u8, f.code, " \t\r\n").len > 0) {
        const known_key = !std.mem.eql(u8, f.key, "input") and !std.mem.eql(u8, f.key, "");
        if (code_tool or known_key) return try fenced(a, before, language(tool, f), f.code);
    };
    const note = if (tool.len > 0)
        try std.fmt.allocPrint(a, "(tool call `{s}` not run: this request declares no tools)\n", .{tool})
    else
        "(tool call not run: this request declares no tools)\n";
    return try std.mem.concat(a, u8, &.{ sep(before), note, payload, "\n" });
}

fn language(tool: []const u8, f: Found) []const u8 {
    if (f.lang) |l| {
        if (among(&.{ "python", "py", "python3" }, l)) return "python";
        if (among(&.{ "bash", "sh", "shell", "zsh" }, l)) return "bash";
    }
    if (among(&python_names, tool)) return "python";
    const shell = among(&shell_names, tool) or std.mem.eql(u8, f.key, "command") or std.mem.eql(u8, f.key, "cmd");
    // a shell call often carries python (the model's own channel choice): it runs only as python
    return if (shell and !looksPython(std.mem.trim(u8, f.code, " \t\r\n"))) "bash" else "python";
}

/// `{"name": .., "args": {..}}` read as JSON: the first code-named string argument, or, for a code tool, the only one.
fn strict(a: std.mem.Allocator, payload: []const u8, code_tool: bool) !?Found {
    var doc = std.json.parseFromSlice(std.json.Value, a, payload, .{}) catch return null;
    defer doc.deinit();
    if (doc.value != .object) return null;
    const args = doc.value.object.get("args") orelse return null;
    if (args != .object) return null;
    const lang: ?[]const u8 = if (args.object.get("language")) |l| (if (l == .string) try a.dupe(u8, l.string) else null) else null;
    for (code_keys) |k| if (args.object.get(k)) |v| if (v == .string) return .{ .key = k, .code = try a.dupe(u8, v.string), .lang = lang };
    if (code_tool and args.object.count() == 1) {
        const v = args.object.values()[0];
        if (v == .string) return .{ .key = "", .code = try a.dupe(u8, v.string), .lang = lang };
    }
    return null;
}

/// A payload that is not JSON (a cut or mis-sampled envelope): the first code-named string member found by a scan.
fn lenient(a: std.mem.Allocator, payload: []const u8) !?Found {
    const lang = try stringAfter(a, payload, "language");
    for (code_keys) |k| if (try stringAfter(a, payload, k)) |v| return .{ .key = k, .code = v, .lang = lang };
    return null;
}

/// The JSON string value after the first `"key"` + `:` in `s`, decoded; null when there is none.
fn stringAfter(a: std.mem.Allocator, s: []const u8, key: []const u8) !?[]const u8 {
    const quoted = try std.mem.concat(a, u8, &.{ "\"", key, "\"" });
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, s, from, quoted)) |at| {
        from = at + quoted.len;
        var i = from;
        while (i < s.len and std.ascii.isWhitespace(s[i])) i += 1;
        if (i >= s.len or s[i] != ':') continue;
        i += 1;
        while (i < s.len and std.ascii.isWhitespace(s[i])) i += 1;
        if (i >= s.len or s[i] != '"') continue;
        var j = i + 1;
        while (j < s.len and s[j] != '"') j += if (s[j] == '\\') 2 else 1;
        if (j >= s.len) return null;
        var lit = std.json.parseFromSlice([]const u8, a, s[i .. j + 1], .{}) catch return null;
        defer lit.deinit();
        return try a.dupe(u8, lit.value);
    }
    return null;
}

/// Whether `s` holds a whole fenced block a code-block client reads: "```", a language word, a line break, then a
/// closing "```".
fn hasFence(s: []const u8) bool {
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, s, from, "```")) |at| {
        var i = at + 3;
        while (i < s.len and (std.ascii.isAlphanumeric(s[i]) or s[i] == '_' or s[i] == '-' or s[i] == '+')) i += 1;
        if (i < s.len and s[i] == '\n' and std.mem.indexOfPos(u8, s, i, "```") != null) return true;
        from = at + 3;
    }
    return false;
}

fn identifier(s: []const u8) bool {
    if (s.len == 0 or !(std.ascii.isAlphabetic(s[0]) or s[0] == '_')) return false;
    for (s) |c| if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.')) return false;
    return true;
}

/// The end of a dotted name `a.b_c.d` at the start of `s` (0 when there is none).
fn dotted(s: []const u8) usize {
    var i: usize = 0;
    while (true) {
        if (i >= s.len or !(std.ascii.isAlphabetic(s[i]) or s[i] == '_')) return if (i > 0 and s[i - 1] == '.') i - 1 else i;
        while (i < s.len and (std.ascii.isAlphanumeric(s[i]) or s[i] == '_')) i += 1;
        if (i < s.len and s[i] == '.') i += 1 else return i;
    }
}

/// Whether text's first line reads as a Python statement: a keyword start, a call, an index or an assignment.
pub fn looksPython(text: []const u8) bool {
    const first = std.mem.trim(u8, text[0 .. std.mem.indexOfScalar(u8, text, '\n') orelse text.len], " \t\r");
    const starts = [_][]const u8{ "print(", "import ", "from ", "def ", "class ", "for ", "while ", "if ", "with ", "try:", "return ", "async ", "await ", "#", "@" };
    for (starts) |p| if (std.mem.startsWith(u8, first, p)) return true;
    const n = dotted(first);
    if (n == 0 or n >= first.len) return false;
    if (first[n] == '(' or first[n] == '[') return true;
    var i = n;
    while (i < first.len and first[i] == ' ') i += 1;
    if (i + 1 < first.len and std.mem.indexOfScalar(u8, "+-*/%|&", first[i]) != null and first[i + 1] == '=') return true;
    return i < first.len and first[i] == '=' and (i + 1 >= first.len or first[i + 1] != '=');
}

/// One line that is a single call `a.b(...)`: its first parenthesis closes at its last character (strings skipped).
fn bareCall(body: []const u8) bool {
    if (std.mem.indexOfScalar(u8, body, '\n') != null or std.mem.startsWith(u8, body, "print(")) return false;
    const n = dotted(body);
    if (n == 0 or n >= body.len or body[n] != '(' or body[body.len - 1] != ')') return false;
    var depth: usize = 0;
    var i = n;
    while (i < body.len) : (i += 1) {
        const c = body[i];
        if (c == '\'' or c == '"') {
            i += 1;
            while (i < body.len and body[i] != c) i += if (body[i] == '\\') 2 else 1;
            if (i >= body.len) return false;
            continue;
        }
        if (c == '(' or c == '[' or c == '{') depth += 1;
        if (c == ')' or c == ']' or c == '}') {
            if (depth == 0) return false;
            depth -= 1;
            if (depth == 0) return i == body.len - 1;
        }
    }
    return false;
}

const t = std.testing;

test "inkling2 stray: a header's code becomes a python block; a lone call is printed" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try t.expectEqualStrings("\n\n```python\nprint(apis.api_docs.show_api_descriptions(app_name='amazon'))\n```\n", (try header(a, "I'll look first.", "apis.api_docs.show_api_descriptions(app_name='amazon')")).?);
    try t.expectEqualStrings("```python\nx = f(1)\nprint(x)\n```\n", (try header(a, "", "x = f(1)\nprint(x)\n")).?);
    try t.expectEqualStrings("\n```python\nprint(1)\n```\n", (try header(a, "ok\n", "print(1)")).?);
    // a lone closing fence, and the name slot's word on the first line
    try t.expectEqualStrings("\n\n```python\nprint(apis.x.y(a=1))\n```\n", (try header(a, "Now.", "apis.x.y(a=1)\n```")).?);
    try t.expectEqualStrings("\n\n```python\nprint(apis.x())\n```\n", (try header(a, "Now.", "code\nprint(apis.x())")).?);
    // not code, already fenced, empty: vLLM's reading stays
    for ([_][]const u8{ "Sure, here it is", "code\n```python\nprint(1)\n```", "  ", "Let me look." }) |text| try t.expect((try header(a, "x", text)) == null);
}

test "inkling2 stray: a named call's code argument becomes a fenced block in the language it runs in" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_][3][]const u8{
        .{ "python", "{\"name\":\"python\",\"args\":{\"code\":\"print(2)\"}}", "\n\n```python\nprint(2)\n```\n" },
        .{ "bash", "{\"name\":\"bash\",\"args\":{\"command\":\"ls /tmp\"}}", "\n\n```bash\nls /tmp\n```\n" },
        // a shell call that carries python runs only as python
        .{ "shell", "{\"name\":\"shell\",\"args\":{\"command\":\"print(apis.x())\"}}", "\n\n```python\nprint(apis.x())\n```\n" },
        .{ "code", "{\"name\":\"code\",\"args\":{\"language\":\"python\",\"code\":\"a = 1\\nprint(a)\"}}", "\n\n```python\na = 1\nprint(a)\n```\n" },
        .{ "ipython", "{\"name\":\"ipython\",\"args\":{\"snippet\":\"print(3)\"}}", "\n\n```python\nprint(3)\n```\n" },
        // not JSON (a mis-sampled envelope): the code member is still found
        .{ "bash", "{\"name\"\"\"bash\",\"args\":{\"command\":\"print(apis.y(app_name='a'))\"}}", "\n\n```python\nprint(apis.y(app_name='a'))\n```\n" },
    };
    for (cases) |c| try t.expectEqualStrings(c[2], (try call(a, "I'll check.", c[0], c[1])).?);
}

test "inkling2 stray: a call without code is text under a note; a payload with a fence stays as written" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = "{\"name\":\"write\",\"args\":{\"file_path\":\"/tmp/a\",\"content\":\"x\"}}";
    try t.expectEqualStrings("\n\n(tool call `write` not run: this request declares no tools)\n" ++ w ++ "\n", (try call(a, "Done.", "write", w)).?);
    const q = "{\"name\":\"search\",\"args\":{\"input\":\"cats\"}}";
    try t.expectEqualStrings("(tool call `search` not run: this request declares no tools)\n" ++ q ++ "\n", (try call(a, "", "search", q)).?);
    // a payload a fence reader reads today (a real line break after the fence) stays as written
    try t.expect((try call(a, "x", "write", "{\"name\":\"write\",\"args\":{\"content\":\"```python\nprint(1)\n```\"}}")) == null);
    // an escaped fence in JSON is not one a client reads: the call is noted
    const e = "{\"name\":\"write\",\"args\":{\"content\":\"```python\\nprint(1)\\n```\"}}";
    try t.expectEqualStrings("\n\n(tool call `write` not run: this request declares no tools)\n" ++ e ++ "\n", (try call(a, "x", "write", e)).?);
}

test "inkling2 stray: python reading of a first line" {
    for ([_][]const u8{ "print(1)", "apis.a.b(c=1)", "x = 1", "x[0] = 2", "import os", "total += 3", "for i in range(3):" }) |s| try t.expect(looksPython(s));
    for ([_][]const u8{ "Hello there", "a == b", "ls -la /tmp", "cd /tmp && ls", "code", "Sure (yes)" }) |s| try t.expect(!looksPython(s));
    try t.expect(bareCall("apis.x.y(a='(', b=[1, 2])"));
    for ([_][]const u8{ "f(1) + g(2)", "print(f(1))", "x = f(1)", "f(1)\ng(2)", "f(')'" }) |s| try t.expect(!bareCall(s));
}

test "inkling2 stray: the implicit code tool joins only a request with no tools and no tool_choice" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const one = try implicitFor(a, null, null);
    try t.expectEqual(@as(usize, 1), one.len);
    try t.expectEqualStrings("python", one[0].get("function").?.get("name").?.string);
    try t.expectEqual(@as(usize, 1), (try implicitFor(a, .{ .array = &.{} }, null)).len);
    try t.expectEqual(@as(usize, 1), (try implicitFor(a, .null, .null)).len);
    var tool = [_]json.Value{one[0]};
    try t.expectEqual(@as(usize, 0), (try implicitFor(a, .{ .array = &tool }, null)).len);
    try t.expectEqual(@as(usize, 0), (try implicitFor(a, null, .{ .string = "none" })).len);
    // off by default: the server adds nothing unless TF_INKLING2_IMPLICIT_CODE_TOOL=1
    if (std.c.getenv("TF_INKLING2_IMPLICIT_CODE_TOOL") == null) try t.expectEqual(@as(usize, 0), (try implicitTools(a, null, null)).len);
}
