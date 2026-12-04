//! TF_THINK_OFF_SPLIT on the chat route: a thinking-off reply that writes `</think>` within the hold has its text before
//! it as reasoning_content, whole and streamed alike; an ordinary reply, a late close and the setting off are unchanged.
const std = @import("std");
const api = @import("engine_api");
const server = @import("root.zig");
const json = server.json;
const model_text = @import("model_text.zig");
const openai = @import("openai.zig");
const think_off_split = @import("think_off_split.zig");
const Conn = @import("http_conn.zig").Conn;
const t = std.testing;

const think_end: u32 = 300;

/// Bytes as tokens and `</think>` as token 300; every prompt renders as "prompt".
const Text = struct {
    fn text(x: *@This()) model_text.Text {
        return .{ .ctx = x, .vtable = &.{ .encode = encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .vocab_size = vocabSize, .eos_ids = eosIds, .render = render, .template_source = templateSource } };
    }
    fn encode(_: *anyopaque, a: std.mem.Allocator, input: []const u8, _: bool) model_text.Error![]u32 {
        const ids = try a.alloc(u32, input.len);
        for (input, ids) |byte, *id| id.* = byte;
        return ids;
    }
    fn decode(_: *anyopaque, a: std.mem.Allocator, ids: []const u32) std.mem.Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        for (ids) |id| if (id == think_end) try out.appendSlice(a, "</think>") else try out.append(a, @intCast(id));
        return out.items;
    }
    fn tokenId(_: *anyopaque, p: []const u8) ?u32 {
        return if (std.mem.eql(u8, p, "</think>")) think_end else null;
    }
    fn tokenString(_: *anyopaque, a: std.mem.Allocator, id: u32) std.mem.Allocator.Error![]u8 {
        return std.fmt.allocPrint(a, "{d}", .{id});
    }
    fn vocabSize(_: *anyopaque) u32 {
        return 301;
    }
    fn eosIds(_: *anyopaque) []const u32 {
        return &.{};
    }
    fn render(_: *anyopaque, a: std.mem.Allocator, _: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        return .{ .text = try (a.dupe(u8, "prompt")) };
    }
    fn templateSource(_: *anyopaque) []const u8 {
        return "";
    }
};

/// Writes `reply` (bytes, with "|" as the `</think>` token), one token an event or all at once.
const Writer = struct {
    reply: []const u8,
    batched: bool = false,

    fn engine(e: *@This()) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return api.Info.ofLanes(.{ .context_window = 4096 });
    }
    fn submit(ctx: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e: *@This() = @ptrCast(@alignCast(ctx));
        var ids: [256]u32 = undefined;
        for (e.reply, 0..) |b, i| ids[i] = if (b == '|') think_end else b;
        const all = ids[0..e.reply.len];
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        if (e.batched) sink.event(sink.ctx, id, &.{ .tokens = all }) else for (all) |*tok| sink.event(sink.ctx, id, &.{ .tokens = tok[0..1] });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop, .stats = .{} } });
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

const Wire = struct {
    a: std.mem.Allocator,
    status: ?u16 = null,
    whole: json.Value = .null,
    events: std.ArrayList(json.Value) = .empty,
    done: bool = false,

    fn out(w: *Wire) openai.Out {
        return .{ .ctx = w, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }
    fn copy(w: *Wire, v: json.Value) !json.Value {
        return (try json.parse(w.a, try json.stringify(w.a, v, .{}))).ok;
    }
    fn open(_: *anyopaque, _: usize) error{Closed}!void {}
    fn event(ctx: *anyopaque, payload: ?json.Value) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        const p = payload orelse {
            w.done = true;
            return;
        };
        w.events.append(w.a, w.copy(p) catch return error.Closed) catch return error.Closed;
    }
    fn reply(ctx: *anyopaque, code: u16, payload: json.Value) void {
        const w: *Wire = @ptrCast(@alignCast(ctx));
        w.status = code;
        w.whole = w.copy(payload) catch .null;
    }
};

const View = struct { reasoning: []const u8 = "", content: []const u8 = "", reasoning_tokens: ?i64 = null };

fn view(a: std.mem.Allocator, w: *const Wire) !View {
    var v: View = .{};
    if (w.status) |code| {
        try t.expectEqual(@as(u16, 200), code);
        const message = w.whole.get("choices").?.array[0].get("message").?;
        v.reasoning = message.strField("reasoning_content") orelse "";
        v.content = message.strField("content") orelse "";
        if (w.whole.get("usage")) |u| if (u.get("completion_tokens_details")) |d| if (d.get("reasoning_tokens")) |r| {
            v.reasoning_tokens = r.int64();
        };
        return v;
    }
    try t.expect(w.done);
    var thought: std.ArrayList(u8) = .empty;
    var text: std.ArrayList(u8) = .empty;
    for (w.events.items) |e| {
        const choices = (e.get("choices") orelse continue).array;
        if (choices.len == 0) continue;
        const d = choices[0].get("delta") orelse continue;
        try thought.appendSlice(a, d.strField("reasoning_content") orelse "");
        try text.appendSlice(a, d.strField("content") orelse "");
    }
    v.reasoning = thought.items;
    v.content = text.items;
    return v;
}

/// One chat completion on a server that serves thinking off by default (or on), with this hold.
fn chat(a: std.mem.Allocator, e: *Writer, hold: u32, thinking: bool, stream: bool) !View {
    think_off_split.test_hold = hold;
    defer think_off_split.test_hold = null;
    var text: Text = .{};
    const cfg: server.Config = .{ .served_name = "m", .model_ids = &.{"m"}, .use_drafts = false, .enable_thinking = thinking };
    var srv = try server.Server.init(t.allocator, t.io, e.engine(), text.text(), cfg, null);
    defer srv.deinit();
    const body = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"max_tokens\":200,\"stream\":{},\"messages\":[{{\"role\":\"user\",\"content\":\"x\"}}]}}", .{stream});
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    var wire: Wire = .{ .a = a };
    openai.run(srv, a, wire.out(), .{ .conn = &conn }, true, (try json.parse(a, body)).ok);
    return view(a, &wire);
}

/// Every way a client reads the reply: whole and streamed, one token an event and all at once.
fn each(a: std.mem.Allocator, reply: []const u8, hold: u32, thinking: bool) ![4]View {
    var out: [4]View = undefined;
    var i: usize = 0;
    for ([_]bool{ false, true }) |batched| for ([_]bool{ false, true }) |stream| {
        var e: Writer = .{ .reply = reply, .batched = batched };
        out[i] = try chat(a, &e, hold, thinking, stream);
        i += 1;
    };
    return out;
}

test "think off split: a thinking-off draft closed within the hold is reasoning, its answer the content, every way" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (try each(a, "We need the codes. Draft.|badger: 41318", 64, false)) |v| {
        try t.expectEqualStrings("We need the codes. Draft.", std.mem.trimEnd(u8, v.reasoning, "\n"));
        try t.expectEqualStrings("badger: 41318", v.content);
    }
}

test "think off split: an ordinary thinking-off reply is all content, every way, with the hold on" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (try each(a, "badger: 41318", 64, false)) |v| {
        try t.expectEqualStrings("", v.reasoning);
        try t.expectEqualStrings("badger: 41318", v.content);
    }
    // longer than the hold: the stream lets it go when the hold passes, and it is the same reply
    for (try each(a, "a reply longer than eight tokens", 8, false)) |v| {
        try t.expectEqualStrings("", v.reasoning);
        try t.expectEqualStrings("a reply longer than eight tokens", v.content);
    }
}

test "think off split: a close after the hold, or the hold off, leaves the reply as it was" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (try each(a, "a draft past the hold|answer", 8, false)) |v| {
        try t.expectEqualStrings("", v.reasoning);
        try t.expectEqualStrings("a draft past the hold</think>answer", v.content);
    }
    for (try each(a, "draft|answer", 0, false)) |v| {
        try t.expectEqualStrings("", v.reasoning);
        try t.expectEqualStrings("draft</think>answer", v.content);
    }
}

test "think off split: a thinking reply splits as before, with the hold on or off" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]u32{ 0, 64 }) |hold| for (try each(a, "thinking|answer", hold, true)) |v| {
        try t.expectEqualStrings("thinking", std.mem.trimEnd(u8, v.reasoning, "\n"));
        try t.expectEqualStrings("answer", v.content);
    };
}
