//! Inkling 2's release reply grammar through HfText and the actual OpenAI route.
const std = @import("std");
const json = @import("json");
const api = @import("engine_api");
const HfText = @import("hf_text.zig").HfText;
const Server = @import("server.zig").Server;
const openai = @import("openai.zig");
const t = std.testing;

const sample = "<|message_model|><|content_thinking|>The user asks: ... 340 + 51 = 391. ... <|end_message|><|message_model|><|content_text|>391<|end_message|>";
const thought = "The user asks: ... 340 + 51 = 391. ... ";

/// The committed release tokenizer and template, with only the served model type changed by a case.
pub const Fixture = struct {
    tmp: std.testing.TmpDir,
    path: [:0]u8,

    /// `kind` "release": the Mini checkpoint's own config.json, tokenizer_config.json and chat template.
    pub fn init(a: std.mem.Allocator, kind: []const u8) !Fixture {
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        const release = std.mem.eql(u8, kind, "release");
        const at = "zig/src/families/inkling2/fixtures/";
        const files = [_][2][]const u8{
            .{ at ++ "mini_tokenizer.json", "tokenizer.json" },
            .{ if (release) at ++ "release_chat_template.jinja" else at ++ "chat_template.jinja", "chat_template.jinja" },
            .{ at ++ "release_tokenizer_config.json", "tokenizer_config.json" },
            .{ at ++ "mini_config.json", "config.json" },
        };
        for (files[0..if (release) 3 else 2]) |file| {
            const bytes = try std.Io.Dir.cwd().readFileAlloc(t.io, file[0], a, .limited(1 << 20));
            try tmp.dir.writeFile(t.io, .{ .sub_path = file[1], .data = bytes });
        }
        // the release config's model_type and architectures; its EOS 200006 is past the cut tokenizer's base vocabulary
        const config = if (release) blk: {
            const v = (try json.parseText(a, try std.Io.Dir.cwd().readFileAlloc(t.io, files[3][0], a, .limited(1 << 20)))).ok;
            const arch = try json.stringify(a, v.get("architectures").?, .{ .ascii = false });
            break :blk try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\",\"architectures\":{s}}}", .{ v.get("model_type").?.string, arch });
        } else try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\"}}", .{kind});
        try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = config });
        // The cut tokenizer's base vocabulary ends below the release EOS id; id 2 only drives the fake engine's finish.
        try tmp.dir.writeFile(t.io, .{ .sub_path = "generation_config.json", .data = "{\"eos_token_id\":2}" });
        return .{ .tmp = tmp, .path = try tmp.dir.realPathFileAlloc(t.io, ".", a) };
    }

    pub fn deinit(f: *Fixture) void {
        f.tmp.cleanup();
    }
};

/// Answers `reply` in chunks of `stride` tokens.
pub const Script = struct {
    a: std.mem.Allocator,
    reply: []const u32,
    stride: usize,
    lane: bool = false,
    eos_len: usize = 0, // the request's end ids, as the engine got them

    pub fn engine(s: *@This()) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096 };
    }
    fn submit(ctx: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        s.eos_len = request.eos.len;
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        if (s.lane) return @import("inkling2_lane_script.zig").submit(s.a, id, request, sink, s.reply, s.stride) catch return error.InvalidRequest;
        var limit = s.reply.len;
        for (s.reply, 0..) |token, i| if (std.mem.indexOfScalar(u32, request.eos, token) != null) {
            limit = i + 1;
            break;
        };
        var start: usize = 0;
        while (start < limit) {
            const end = @min(start + s.stride, limit);
            sink.event(sink.ctx, id, &.{ .tokens = s.reply[start..end] });
            start = end;
        }
        const ended = limit > 0 and std.mem.indexOfScalar(u32, request.eos, s.reply[limit - 1]) != null;
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = if (ended) .stop else .length } });
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

/// The route's whole reply or its stream's events, as JSON text.
const Got = struct {
    a: std.mem.Allocator,
    status: u16 = 0,
    body: []const u8 = "",
    events: std.ArrayList([]const u8) = .empty,

    fn out(g: *Got) openai.Out {
        return .{ .ctx = g, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }
    fn open(_: *anyopaque, _: usize) error{Closed}!void {}
    fn event(ctx: *anyopaque, payload: ?json.Value) error{Closed}!void {
        const g: *Got = @ptrCast(@alignCast(ctx));
        const text = json.stringify(g.a, payload orelse return, .{ .ascii = false }) catch return error.Closed;
        g.events.append(g.a, text) catch return error.Closed;
    }
    fn reply(ctx: *anyopaque, status_code: u16, payload: json.Value) void {
        const g: *Got = @ptrCast(@alignCast(ctx));
        g.status = status_code;
        g.body = json.stringify(g.a, payload, .{ .ascii = false }) catch "";
    }
};

/// What a client receives, joined across whole replies or stream deltas.
pub const Seen = struct {
    reasoning: []const u8,
    content: []const u8,
    ids: []const u8,
    names: []const u8,
    arguments: []const u8,
    rejected: i64 = 0, // the tensorfold block's rejected_tool_calls
    usage: Usage = .{},
    kept: []const u8 = "", // the tensorfold block's kept_tool_calls, as JSON
    finish: []const u8 = "",
    eos_len: usize = 0, // the engine's request's end ids
    grammars: usize = 0, // grammars the shared compiler compiled (ends: the eos ids)
    tool_grammars: usize = 0, // grammars the required-call compiler compiled (ends: eos and the end of message)
    token_ids: []const u8 = "", // the tensorfold block's token_ids, as JSON, when the request asked for them
    grammar: []const u8 = "", // the shared compiler's last grammar text
};

/// Grammars accepted as compiled, with no grammar library: the route attaches them, the script ignores them.
const Grammars = struct {
    compiled: usize = 0,
    text: [16384]u8 = undefined, // the last grammar's text, cut at the buffer
    len: usize = 0,
    fn compiler(g: *Grammars) api.grammar.Compiler {
        var out: api.grammar.Compiler = undefined;
        out.h = g;
        out.words = 4;
        out.f.compile = compile;
        out.f.free = free;
        out.f.close = free;
        return out;
    }
    fn compile(ptr: *anyopaque, _: c_int, text: [*]const u8, len: usize, _: [*]u8, _: usize) callconv(.c) ?*anyopaque {
        const g: *Grammars = @ptrCast(@alignCast(ptr));
        g.compiled += 1;
        g.len = @min(len, g.text.len);
        @memcpy(g.text[0..g.len], text[0..g.len]);
        return ptr;
    }
    fn free(_: *anyopaque) callconv(.c) void {}
};

const Usage = struct { completion: i64 = -1, reasoning: i64 = -1 };

fn intOf(v: ?json.Value) i64 {
    const n = v orelse return -1;
    return if (n == .int) std.fmt.parseInt(i64, n.int, 10) catch -1 else -1;
}

/// The reply's usage, when this body or event carries it.
fn usageOf(v: json.Value, into: *Usage) void {
    const u = v.get("usage") orelse return;
    if (u != .object) return;
    into.completion = intOf(u.get("completion_tokens"));
    if (u.get("completion_tokens_details")) |d| if (d == .object) {
        into.reasoning = intOf(d.get("reasoning_tokens"));
    };
}

fn idsOf(a: std.mem.Allocator, v: json.Value, into: *[]const u8) !void {
    const tf = v.get("tensorfold") orelse return;
    const ids = tf.get("token_ids") orelse return;
    into.* = try json.stringify(a, ids, .{ .ascii = false, .compact = true });
}

fn keptOf(a: std.mem.Allocator, v: json.Value, into: *[]const u8) !void {
    const tf = v.get("tensorfold") orelse return;
    const kept = tf.get("kept_tool_calls") orelse return;
    into.* = try json.stringify(a, kept, .{ .ascii = false, .compact = true });
}

fn rejectedOf(v: json.Value) i64 {
    const tf = v.get("tensorfold") orelse return 0;
    const n = tf.get("rejected_tool_calls") orelse return 0;
    return if (n == .int) std.fmt.parseInt(i64, n.int, 10) catch 0 else 0;
}

fn appendCall(a: std.mem.Allocator, call: json.Value, ids: *std.ArrayList(u8), names: *std.ArrayList(u8), arguments: *std.ArrayList(u8)) !void {
    if (call.get("id")) |v| if (v == .string) try ids.appendSlice(a, v.string);
    const f = call.get("function") orelse return;
    if (f.get("name")) |v| if (v == .string) try names.appendSlice(a, v.string);
    if (f.get("arguments")) |v| if (v == .string) try arguments.appendSlice(a, v.string);
}

pub fn run(a: std.mem.Allocator, kind: []const u8, reply: []const u32, extra: []const u8, stream: bool, stride: usize, request: []const u8, chat_route: bool) !Seen {
    return runMode(a, kind, reply, extra, stream, stride, request, chat_route, false);
}

fn runMode(a: std.mem.Allocator, kind: []const u8, reply: []const u32, extra: []const u8, stream: bool, stride: usize, request: []const u8, chat_route: bool, lane: bool) !Seen {
    var fx = try Fixture.init(a, kind);
    defer fx.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, fx.path, null, a, &problem);
    defer hf.deinit();
    var script: Script = .{ .a = a, .reply = reply, .stride = stride, .lane = lane };
    var tool_key = @import("ids.zig").Key.of(@import("ids.zig").test_key_text);
    const srv = try Server.init(a, t.io, script.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .tool_id_key = &tool_key }, null);
    defer srv.deinit();
    var grammars: Grammars = .{};
    var tool_grammars: Grammars = .{};
    var compiler = grammars.compiler();
    var tool_compiler = tool_grammars.compiler();
    srv.info.structures = true;
    srv.grammars = &compiler;
    if (comptime @hasField(Server, "tool_grammars")) srv.tool_grammars = &tool_compiler;
    defer srv.grammars = null;
    defer if (comptime @hasField(Server, "tool_grammars")) {
        srv.tool_grammars = null;
    };
    const body = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"max_tokens\":256,{s},\"stream\":{s}{s}}}", .{ request, if (stream) "true" else "false", extra });
    var got: Got = .{ .a = a };
    var conn = try @import("http_conn.zig").Conn.init(a, -1, "fixture");
    defer conn.deinit();
    openai.run(srv, a, got.out(), .{ .conn = &conn }, chat_route, (try json.parseText(a, body)).ok);
    var reasoning: std.ArrayList(u8) = .empty;
    var content: std.ArrayList(u8) = .empty;
    var ids: std.ArrayList(u8) = .empty;
    var names: std.ArrayList(u8) = .empty;
    var arguments: std.ArrayList(u8) = .empty;
    var rejected: i64 = 0;
    var usage: Usage = .{};
    var kept: []const u8 = "";
    var token_ids: []const u8 = "";
    var finish: []const u8 = "";
    if (!stream) {
        try t.expectEqual(@as(u16, 200), got.status);
        const v = (try json.parseText(a, got.body)).ok;
        rejected = rejectedOf(v);
        usageOf(v, &usage);
        try keptOf(a, v, &kept);
        try idsOf(a, v, &token_ids);
        const first = v.get("choices").?.array[0];
        if (first.get("finish_reason")) |f| if (f == .string) {
            finish = f.string;
        };
        const m = if (first.get("message")) |message| message else first;
        if (m.get("reasoning_content")) |r| if (r == .string) try reasoning.appendSlice(a, r.string);
        if (m.get("content")) |c| if (c == .string) try content.appendSlice(a, c.string);
        if (m.get("text")) |c| if (c == .string) try content.appendSlice(a, c.string);
        if (m.get("tool_calls")) |calls| if (calls == .array) for (calls.array) |call| try appendCall(a, call, &ids, &names, &arguments);
    } else for (got.events.items) |e| {
        const v = (try json.parseText(a, e)).ok;
        rejected += rejectedOf(v);
        usageOf(v, &usage);
        try keptOf(a, v, &kept);
        try idsOf(a, v, &token_ids);
        const choices = v.get("choices") orelse continue;
        if (choices != .array or choices.array.len == 0) continue;
        const first = choices.array[0];
        const d = if (first.get("delta")) |delta| delta else first;
        if (first.get("finish_reason")) |f| if (f == .string) {
            finish = f.string;
        };
        if (d.get("reasoning_content")) |r| if (r == .string) try reasoning.appendSlice(a, r.string);
        if (d.get("content")) |c| if (c == .string) try content.appendSlice(a, c.string);
        if (d.get("text")) |c| if (c == .string) try content.appendSlice(a, c.string);
        if (d.get("tool_calls")) |calls| if (calls == .array) for (calls.array) |call| try appendCall(a, call, &ids, &names, &arguments);
    }
    return .{ .reasoning = reasoning.items, .content = content.items, .ids = ids.items, .names = names.items, .arguments = arguments.items, .rejected = rejected, .finish = finish, .usage = usage, .kept = kept, .eos_len = script.eos_len, .grammars = grammars.compiled, .tool_grammars = tool_grammars.compiled, .token_ids = token_ids, .grammar = try a.dupe(u8, grammars.text[0..grammars.len]) };
}

pub fn ask(a: std.mem.Allocator, kind: []const u8, reply: []const u32, extra: []const u8, stream: bool, stride: usize) !Seen {
    return run(a, kind, reply, extra, stream, stride, "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]", true);
}

/// The same route, whose scripted backend commits through the production lane Stream.
pub fn askLane(a: std.mem.Allocator, kind: []const u8, reply: []const u32, extra: []const u8, stream: bool, stride: usize) !Seen {
    return runMode(a, kind, reply, extra, stream, stride, "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]", true, true);
}

fn askRaw(a: std.mem.Allocator, reply: []const u32, stream: bool, stride: usize) !Seen {
    return run(a, "inkling2", reply, "", stream, stride, "\"prompt\":\"Hi\"", false);
}

pub fn encodeReply(a: std.mem.Allocator, raw: []const u8) ![]const u32 {
    var fx = try Fixture.init(a, "inkling2");
    defer fx.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, fx.path, null, a, &problem);
    defer hf.deinit();
    return hf.text().encode(a, raw, false);
}

/// Compare the whole body with streams at several engine chunk widths.
fn probe(a: std.mem.Allocator, raw: []const u8, extra: []const u8) !Seen {
    return probeIds(a, "inkling2", try encodeReply(a, raw), extra);
}

pub fn probeIds(a: std.mem.Allocator, kind: []const u8, reply: []const u32, extra: []const u8) !Seen {
    const whole = try ask(a, kind, reply, extra, false, 1);
    for ([_]usize{ 1, 2, 3, 256 }) |stride| {
        const s = try ask(a, kind, reply, extra, true, stride);
        try t.expectEqualStrings(whole.content, s.content);
        try t.expectEqualStrings(whole.reasoning, s.reasoning);
        try t.expectEqualStrings(whole.ids, s.ids);
        try t.expectEqualStrings(whole.names, s.names);
        try t.expectEqualStrings(whole.arguments, s.arguments);
        try t.expectEqualStrings(whole.finish, s.finish);
    }
    return whole;
}

test "Inkling 2 reply: the supplied raw reply splits without exposing controls or requiring EOS" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const got = try probe(arena.allocator(), sample, "");
    try t.expectEqualStrings(thought, got.reasoning);
    try t.expectEqualStrings("391", got.content);
    try t.expectEqualStrings("", got.ids);
    try t.expectEqualStrings("", got.names);
    try t.expectEqualStrings("", got.arguments);
}

test "Inkling 2 reply: repeated blocks and a native JSON tool call agree whole and streamed" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const raw = "<|message_model|><|content_thinking|>Check <|end_message|>" ++
        "<|message_model|><|content_text|>Before<|end_message|>" ++
        "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"q\":\"x\",\"nested\":{\"ok\":true}}}<|end_message|>" ++
        "<|content_text|> After<|end_message|><|content_model_end_sampling|>";
    const tools = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\"}}}]";
    const got = try probe(arena.allocator(), raw, tools);
    try t.expectEqualStrings("Check ", got.reasoning);
    try t.expectEqualStrings("Before After", got.content);
    try t.expect(std.mem.startsWith(u8, got.ids, "call_"));
    try t.expectEqual(@as(usize, 5 + 24), got.ids.len);
    for (got.ids[5..]) |ch| try t.expect((ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f'));
    try t.expectEqualStrings("lookup", got.names);
    try t.expectEqualStrings("{\"q\":\"x\",\"nested\":{\"ok\":true}}", got.arguments);
}

test "Inkling 2 reply: another model keeps the same token bytes on the previous generic path" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const reply = try encodeReply(a, sample);
    const whole = try ask(a, "not_inkling2", reply, "", false, 1);
    try t.expectEqualStrings(sample, whole.content);
    try t.expectEqualStrings("", whole.reasoning);
    for ([_]usize{ 1, 2, 256 }) |stride| {
        const streamed = try ask(a, "not_inkling2", reply, "", true, stride);
        try t.expectEqualStrings(sample, streamed.content);
        try t.expectEqualStrings("", streamed.reasoning);
    }
}

test "Inkling 2 reply: raw completions keep control spellings literal whole and streamed" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const reply = try encodeReply(a, sample);
    const whole = try askRaw(a, reply, false, 1);
    try t.expectEqualStrings(sample, whole.content);
    try t.expectEqualStrings("", whole.reasoning);
    for ([_]usize{ 1, 2, 256 }) |stride| {
        const streamed = try askRaw(a, reply, true, stride);
        try t.expectEqualStrings(sample, streamed.content);
        try t.expectEqualStrings("", streamed.reasoning);
    }
}

test "Inkling 2 reply: the tokenizer's other special tokens inside blocks never reach the client" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const raw = "<|message_model|><|content_thinking|>a<|endoftext|>b<|end_message|>" ++
        "<|message_model|><|content_text|>A<|begin_of_text|>B<|endoftext|>C<|content_xml|>D<|end_message|>";
    const got = try probe(arena.allocator(), raw, "");
    try t.expectEqualStrings("ab", got.reasoning);
    try t.expectEqualStrings("ABCD", got.content);
}

test "Inkling 2 reply: a refused call is counted for the client, whole and streamed" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = "<|message_model|>other<|content_invoke_tool_json|>{\"name\":\"other\",\"args\":{}}<|end_message|>";
    const tools = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\"}}}]";
    const reply = try encodeReply(a, raw);
    const whole = try ask(a, "inkling2", reply, tools, false, 1);
    try t.expectEqual(@as(i64, 1), whole.rejected);
    try t.expectEqualStrings("", whole.content);
    const streamed = try ask(a, "inkling2", reply, tools, true, 2);
    try t.expectEqual(@as(i64, 1), streamed.rejected);
}

pub const lookup = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\"}}}]";

test "Inkling 2 reply: the Mini checkpoint's own files (model_type inkling2_loop) route chat through the split" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const got = try probeIds(a, "release", try encodeReply(a, sample), "");
    try t.expectEqualStrings(thought, got.reasoning);
    try t.expectEqualStrings("391", got.content);
    // cut inside thinking, and cut on the next header: the parts shown, never a marker
    const cut = try probeIds(a, "release", try encodeReply(a, "<|message_model|><|content_thinking|>The user asks"), "");
    try t.expectEqualStrings("The user asks", cut.reasoning);
    try t.expectEqualStrings("", cut.content);
    try t.expectEqualStrings("length", cut.finish);
    const header = try probeIds(a, "release", try encodeReply(a, "<|message_model|><|content_thinking|>Ensure.<|end_message|><|message_model|>"), "");
    try t.expectEqualStrings("Ensure.", header.reasoning);
    try t.expectEqualStrings("", header.content);
}

test "Inkling 2 reply: a grammar's bare JSON is the content, and its bare call envelope a call" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const json_reply = try probeIds(a, "release", try encodeReply(a, "{\"city\":\"Paris\"}"), "");
    try t.expectEqualStrings("{\"city\":\"Paris\"}", json_reply.content);
    try t.expectEqualStrings("", json_reply.reasoning);
    const raw = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"x\"}}</tool_call>";
    // ended on the fixture's EOS (2), as a grammar's reply ends: a script that runs out reports the token cap
    const call = try probeIds(a, "release", try std.mem.concat(a, u32, &.{ try encodeReply(a, raw), &.{2} }), lookup);
    try t.expectEqualStrings("lookup", call.names);
    try t.expectEqualStrings("{\"q\":\"x\"}", call.arguments);
    try t.expectEqualStrings("", call.content);
    try t.expectEqualStrings("tool_calls", call.finish);
}

test "Inkling 2 reply: a stop string matches the raw reply, not text joined across removed controls" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const raw = "<|message_model|><|content_text|>left<|end_message|><|message_model|><|content_text|>RIGHT<|end_message|>";
    const got = try probe(arena.allocator(), raw, ",\"stop\":\"tR\"");
    try t.expectEqualStrings("leftRIGHT", got.content);
}

test "Inkling 2 reply: a raw stop after a finished call keeps the call and cuts only what follows" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const raw = "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"q\":1}}<|end_message|>" ++
        "<|message_model|><|content_text|>done STOP more<|end_message|>";
    const got = try probe(arena.allocator(), raw, lookup ++ ",\"stop\":\"STOP\"");
    try t.expectEqualStrings("lookup", got.names);
    try t.expectEqualStrings("{\"q\":1}", got.arguments);
    try t.expectEqualStrings("done ", got.content);
    try t.expectEqualStrings("tool_calls", got.finish);
}

test "Inkling 2 reply: a special token between a character's byte tokens leaves the character whole" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // 138 and 110 are the byte tokens of CE B2, beta; the fixture's own ids for the controls and a special between them
    const special = try encodeReply(a, "<|endoftext|>");
    try t.expectEqual(@as(usize, 1), special.len);
    for ([_][]const u8{ "<|content_text|>", "<|content_thinking|>" }, 0..) |opener, i| {
        const head = try encodeReply(a, try std.mem.concat(a, u8, &.{ "<|message_model|>", opener }));
        const reply = try std.mem.concat(a, u32, &.{ head, &.{138}, special, &.{110}, try encodeReply(a, "<|end_message|>") });
        const got = try probeIds(a, "release", reply, "");
        try t.expectEqualStrings("\u{3b2}", if (i == 0) got.content else got.reasoning);
    }
}

/// The release fixture tokenizer's id for a control spelling: KS50's fixtures name the full tokenizer's 2000xx ids.
pub fn control(a: std.mem.Allocator, spelling: []const u8) !u32 {
    const ids = try encodeReply(a, spelling);
    try t.expectEqual(@as(usize, 1), ids.len);
    return ids[0];
}

/// A KS50 fixture: its control spellings as the fixture tokenizer's ids, its byte and word ids exactly.
pub fn fixture(a: std.mem.Allocator, opener: []const u8, ids: []const u32) ![]const u32 {
    return std.mem.concat(a, u32, &.{ &.{ try control(a, "<|message_model|>"), try control(a, opener) }, ids });
}

test "Inkling 2 reply: KS50 1, a bare grammar reply cut by the token cap returns its call cut, no markup" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const got = try probeIds(a, "release", try encodeReply(a, "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"x"), lookup);
    try t.expectEqualStrings("lookup", got.names);
    try t.expectEqualStrings("{\"q\":\"x", got.arguments);
    try t.expectEqualStrings("", got.content);
    try t.expectEqualStrings("length", got.finish);
}

test "Inkling 2 reply: KS50 2, a stop spelled across a removed special shows nothing of it, streamed one token a time" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const reply = try fixture(a, "<|content_text|>", &.{ 64, try control(a, "<|unused_200030|>"), 65, 66 });
    const got = try probeIds(a, "release", reply, ",\"stop\":\"a<|unused_200030|>bc\"");
    try t.expectEqualStrings("", got.content);
    try t.expectEqualStrings("stop", got.finish);
}

test "Inkling 2 reply: KS50 3, a stop after an invalid byte is placed in the exact bytes, not the lossy text" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const got = try probeIds(a, "release", try fixture(a, "<|content_text|>", &.{ 138, 50, 51, 46, 47 }), ",\"stop\":\"STOP\"");
    try t.expectEqualStrings("\u{fffd}", got.content);
}

test "Inkling 2 reply: KS50 4, an unfinished character at the cap reads as one replacement" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const got = try probeIds(a, "release", try fixture(a, "<|content_text|>", &.{ 156, 254 }), "");
    try t.expectEqualStrings("\u{fffd}", got.content);
    try t.expectEqualStrings("length", got.finish);
}

test "Inkling 2 reply: KS50 5, a stop inside thinking cuts what is shown, never the usage" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const got = try probeIds(a, "release", try fixture(a, "<|content_thinking|>", &.{268}), ",\"stop\":\"he\"");
    try t.expectEqualStrings("t", got.reasoning);
    try t.expectEqual(@as(i64, 3), got.usage.completion);
    try t.expectEqual(@as(i64, 3), got.usage.reasoning);
}

test "Inkling 2 reply: KS50 6, a bare reply's unoffered envelope is reported as the shared route reports it" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const envelope = "<tool_call>{\"name\":\"other\",\"arguments\":{}}</tool_call>";
    const reply = try encodeReply(a, envelope ++ "<|content_model_end_sampling|>");
    for ([_]bool{ false, true }) |stream| {
        const got = try ask(a, "release", reply, lookup, stream, 1);
        try t.expectEqualStrings(envelope, got.content);
        try t.expectEqualStrings("{\"unoffered\":1,\"malformed\":0,\"unoffered_names\":[\"other\"]}", got.kept);
    }
}

test "Inkling 2 reply: KS50 7, a stop of ten two-byte characters ends the reply at its last byte token" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var body: [21]u32 = undefined;
    body[0] = 32;
    for (0..10) |i| {
        body[1 + 2 * i] = 127;
        body[2 + 2 * i] = 102;
    }
    const reply = try std.mem.concat(a, u32, &.{ try fixture(a, "<|content_text|>", &body), &.{89} });
    const got = try probeIds(a, "release", reply, ",\"stop\":\"\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\u{e9}\",\"ignore_eos\":true");
    try t.expectEqualStrings("A", got.content);
    try t.expectEqualStrings("stop", got.finish);
    try t.expectEqual(@as(i64, 23), got.usage.completion);
}

fn expectCallIdHex(id: []const u8) !void {
    try t.expect(std.mem.startsWith(u8, id, "call_"));
    try t.expectEqual(@as(usize, 5 + 24), id.len);
    for (id[5..]) |ch| try t.expect((ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f'));
}

test "Inkling 2 reply: PR #5 multi-turn tool calls emit unique deterministic HMAC ids across whole, stream, and replay" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools_extra = ",\"tools\":[" ++
        "{\"type\":\"function\",\"function\":{\"name\":\"shell\",\"parameters\":{\"type\":\"object\"}}}," ++
        "{\"type\":\"function\",\"function\":{\"name\":\"read\",\"parameters\":{\"type\":\"object\"}}}]";
    const turn1_raw = "<|message_model|>shell<|content_invoke_tool_json|>{\"name\":\"shell\",\"args\":{\"cmd\":\"ls\"}}<|end_message|><|content_model_end_sampling|>";
    const turn1_tokens = try encodeReply(a, turn1_raw);
    const turn1_req = "\"messages\":[{\"role\":\"user\",\"content\":\"list files\"}]";
    const t1_whole = try run(a, "release", turn1_tokens, tools_extra, false, 1, turn1_req, true);
    const t1_replay = try run(a, "release", turn1_tokens, tools_extra, false, 1, turn1_req, true);
    try expectCallIdHex(t1_whole.ids);
    try t.expectEqualStrings(t1_whole.ids, t1_replay.ids);
    for ([_]usize{ 1, 2, 256 }) |stride| {
        const s = try run(a, "release", turn1_tokens, tools_extra, true, stride, turn1_req, true);
        try t.expectEqualStrings(t1_whole.ids, s.ids);
    }
    // Verify HMAC matches ids.Calls(choice=0, index=0).
    const key = @import("ids.zig").Key.of(@import("ids.zig").test_key_text);
    const t1_body = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"max_tokens\":256,{s},\"stream\":false{s}}}", .{ turn1_req, tools_extra });
    var t1_calls: @import("ids.zig").Calls = .{ .key = &key, .body = (try json.parseText(a, t1_body)).ok };
    try t.expectEqualStrings(try t1_calls.id(a, 0, 0), t1_whole.ids);

    // Turn 2 with Turn 1 history + parallel 2-call response: both ids distinct from each other and from Turn 1.
    const turn2_raw = "<|message_model|>shell<|content_invoke_tool_json|>{\"name\":\"shell\",\"args\":{\"cmd\":\"pwd\"}}<|end_message|>" ++
        "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"path\":\"a.zig\"}}<|end_message|><|content_model_end_sampling|>";
    const turn2_tokens = try encodeReply(a, turn2_raw);
    const turn2_req = try std.fmt.allocPrint(a,
        \\"messages":[{{"role":"user","content":"list files"}},
        \\{{"role":"assistant","content":"","tool_calls":[{{"id":"{s}","type":"function","function":{{"name":"shell","arguments":"{{\"cmd\":\"ls\"}}"}}}}]}},
        \\{{"role":"tool","tool_call_id":"{s}","content":"a.zig"}}]
    , .{ t1_whole.ids, t1_whole.ids });
    const t2_whole = try run(a, "release", turn2_tokens, tools_extra, false, 1, turn2_req, true);
    try t.expectEqual(@as(usize, (5 + 24) * 2), t2_whole.ids.len);
    const id0 = t2_whole.ids[0..29];
    const id1 = t2_whole.ids[29..58];
    try expectCallIdHex(id0);
    try expectCallIdHex(id1);
    try t.expect(!std.mem.eql(u8, id0, id1));
    try t.expect(!std.mem.eql(u8, id0, t1_whole.ids));
    try t.expect(!std.mem.eql(u8, id1, t1_whole.ids));
    for ([_]usize{ 1, 2, 256 }) |stride| {
        const s = try run(a, "release", turn2_tokens, tools_extra, true, stride, turn2_req, true);
        try t.expectEqualStrings(t2_whole.ids, s.ids);
    }
    const t2_body = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"max_tokens\":256,{s},\"stream\":false{s}}}", .{ turn2_req, tools_extra });
    var t2_calls: @import("ids.zig").Calls = .{ .key = &key, .body = (try json.parseText(a, t2_body)).ok };
    try t.expectEqualStrings(try t2_calls.id(a, 0, 0), id0);
    try t.expectEqualStrings(try t2_calls.id(a, 0, 1), id1);
}

test "Inkling 2 reply: PR #5 golden-token parity and 4-turn prefix stability without tool name on stock and fixed templates" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt_mod = @import("prompt.zig");
    const errors = @import("errors.zig");

    // Build two fixtures: (0) updated release_chat_template.jinja, (1) unmodified stock HF full-scan concat template.
    const fixed_block =
        \\        {%- elif message.tool_call_id is defined and message.tool_call_id -%}
        \\            {%- set match = namespace(name="") -%}
        \\            {%- for prev in messages[:loop.index0] -%}
        \\                {%- if prev.role == "assistant" and prev.tool_calls -%}
        \\                    {%- for tc in prev.tool_calls -%}
        \\                        {%- if tc.id is defined and tc.id == message.tool_call_id and tc.function.name is defined -%}
        \\                            {%- set match.name = tc.function.name -%}
        \\                        {%- endif -%}
        \\                    {%- endfor -%}
        \\                {%- endif -%}
        \\            {%- endfor -%}
        \\            {%- if match.name -%}
        \\                {%- set header.text = header.text ~ match.name -%}
        \\            {%- endif -%}
        \\        {%- endif -%}
    ;
    const stock_block =
        \\        {%- elif message.tool_call_id is defined and message.tool_call_id -%}
        \\            {%- for prev in messages -%}
        \\                {%- if prev.role == "assistant" and prev.tool_calls -%}
        \\                    {%- for tc in prev.tool_calls -%}
        \\                        {%- if tc.id is defined and tc.id == message.tool_call_id and tc.function.name is defined -%}
        \\                            {%- set header.text = header.text ~ tc.function.name -%}
        \\                        {%- endif -%}
        \\                    {%- endfor -%}
        \\                {%- endif -%}
        \\            {%- endfor -%}
        \\        {%- endif -%}
    ;

    const tools_json =
        \\[{"type":"function","function":{"name":"shell","parameters":{"type":"object"}}},
        \\ {"type":"function","function":{"name":"read","parameters":{"type":"object"}}},
        \\ {"type":"function","function":{"name":"edit","parameters":{"type":"object"}}},
        \\ {"type":"function","function":{"name":"grep","parameters":{"type":"object"}}}]
    ;
    const tools = (try json.parseText(a, tools_json)).ok.array;

    const explicit_4 = (try json.parseText(a,
        \\[{"role":"user","content":"fix bug"},
        \\ {"role":"assistant","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"shell","arguments":"{\"cmd\":\"ls\"}"}}]},
        \\ {"role":"tool","tool_call_id":"call_0","name":"shell","content":"out1"},
        \\ {"role":"assistant","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"read","arguments":"{\"p\":\"a\"}"}}]},
        \\ {"role":"tool","tool_call_id":"call_0","name":"read","content":"out2"},
        \\ {"role":"assistant","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"edit","arguments":"{\"p\":\"a\"}"}}]},
        \\ {"role":"tool","tool_call_id":"call_0","name":"edit","content":"out3"},
        \\ {"role":"assistant","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"grep","arguments":"{\"q\":\"x\"}"}}]},
        \\ {"role":"tool","tool_call_id":"call_0","name":"grep","content":"out4"}]
    )).ok;
    const no_name_4 = (try json.parseText(a,
        \\[{"role":"user","content":"fix bug"},
        \\ {"role":"assistant","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"shell","arguments":"{\"cmd\":\"ls\"}"}}]},
        \\ {"role":"tool","tool_call_id":"call_0","content":"out1"},
        \\ {"role":"assistant","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"read","arguments":"{\"p\":\"a\"}"}}]},
        \\ {"role":"tool","tool_call_id":"call_0","content":"out2"},
        \\ {"role":"assistant","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"edit","arguments":"{\"p\":\"a\"}"}}]},
        \\ {"role":"tool","tool_call_id":"call_0","content":"out3"},
        \\ {"role":"assistant","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"grep","arguments":"{\"q\":\"x\"}"}}]},
        \\ {"role":"tool","tool_call_id":"call_0","content":"out4"}]
    )).ok;

    var golden_explicit_bytes: [2][]const u8 = undefined;
    var golden_explicit_ids: [2][]const u32 = undefined;

    for ([_]bool{ false, true }, 0..) |use_stock_template, mode_idx| {
        var fx = try Fixture.init(a, "release");
        defer fx.deinit();
        if (use_stock_template) {
            const cur = try fx.tmp.dir.readFileAlloc(t.io, "chat_template.jinja", a, .limited(1 << 20));
            const at = std.mem.indexOf(u8, cur, fixed_block) orelse return error.TestUnexpectedResult;
            const stock = try std.mem.concat(a, u8, &.{ cur[0..at], stock_block, cur[at + fixed_block.len ..] });
            try fx.tmp.dir.writeFile(t.io, .{ .sub_path = "chat_template.jinja", .data = stock });
        }
        var problem: []const u8 = "";
        const hf = try HfText.load(a, t.io, fx.path, null, a, &problem);
        defer hf.deinit();
        try t.expect(hf.native_inkling2);
        var script: Script = .{ .a = a, .reply = &.{}, .stride = 1 };
        const srv = try Server.init(a, t.io, script.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
        defer srv.deinit();

        var cx: errors.Cx = .{ .a = a };
        golden_explicit_ids[mode_idx] = try prompt_mod.renderStarts(srv, &cx, explicit_4, tools, false, null, false, false, null);
        golden_explicit_bytes[mode_idx] = try srv.text.decode(a, golden_explicit_ids[mode_idx]);

        // Render Turns 1..4 without `name` (legacy duplicate call_0) and assert strict token & byte prefix invariance.
        var turn_ids: [4][]const u32 = undefined;
        var turn_bytes: [4][]const u8 = undefined;
        const turn_lens = [_]usize{ 3, 5, 7, 9 };
        for (turn_lens, 0..) |n_msgs, turn| {
            const slice_val: json.Value = .{ .array = no_name_4.array[0..n_msgs] };
            var tcx: errors.Cx = .{ .a = a };
            turn_ids[turn] = try prompt_mod.renderStarts(srv, &tcx, slice_val, tools, false, null, false, false, null);
            turn_bytes[turn] = try srv.text.decode(a, turn_ids[turn]);
            if (turn > 0) {
                try t.expect(turn_ids[turn].len > turn_ids[turn - 1].len);
                try t.expectEqualSlices(u32, turn_ids[turn - 1], turn_ids[turn][0..turn_ids[turn - 1].len]);
                try t.expect(std.mem.startsWith(u8, turn_bytes[turn], turn_bytes[turn - 1]));
            }
        }
        // Turn 4 without `name` must be byte-identical & token-identical to explicit-`name` golden!
        try t.expectEqualSlices(u32, golden_explicit_ids[mode_idx], turn_ids[3]);
        try t.expectEqualStrings(golden_explicit_bytes[mode_idx], turn_bytes[3]);
        try t.expect(std.mem.indexOf(u8, turn_bytes[3], "<|message_tool|>shell<|content_text|>out1") != null);
        try t.expect(std.mem.indexOf(u8, turn_bytes[3], "<|message_tool|>shellread") == null);
    }
    // Explicit-`name` prompt on updated template is byte-identical & token-identical to stock template.
    try t.expectEqualSlices(u32, golden_explicit_ids[0], golden_explicit_ids[1]);
    try t.expectEqualStrings(golden_explicit_bytes[0], golden_explicit_bytes[1]);
}
