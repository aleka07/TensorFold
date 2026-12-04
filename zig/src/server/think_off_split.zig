//! TF_THINK_OFF_SPLIT=<tokens>: a chat reply served with thinking off that writes the think block's close token anyway,
//! within its first <tokens> tokens, has the text before that token as its reasoning and the text after it as its
//! answer, as a thinking reply does. GLM-5.3 does this on some list-heavy prompts: it drafts in its hidden-reasoning
//! voice, writes `</think>`, then answers. Without the split, the draft and the stray marker are the reply's content.
//! While a reply streams, its content is held until the close token arrives, the hold's tokens pass or the reply ends,
//! so a streamed reply and the same reply unstreamed split alike. A close token after the hold stays text. Unset or 0:
//! off. Raw completions, the JSON channel and replies that ask for logprobs are never split.
const std = @import("std");

var cached: std.atomic.Value(u64) = .init(std.math.maxInt(u64)); // maxInt: unread

/// Tests set the hold here instead of the environment, which is read once per process.
pub var test_hold: ?u32 = null;

/// The hold in tokens TF_THINK_OFF_SPLIT asks for (read once); 0 when unset, empty, 0 or not a number.
pub fn hold() u32 {
    if (test_hold) |h| return h;
    const v = cached.load(.monotonic);
    if (v != std.math.maxInt(u64)) return @intCast(v);
    const n = parse(if (std.c.getenv("TF_THINK_OFF_SPLIT")) |s| std.mem.span(s) else "");
    cached.store(n, .monotonic);
    return n;
}

pub fn parse(s: []const u8) u32 {
    return std.fmt.parseInt(u32, std.mem.trim(u8, s, " \t"), 10) catch 0;
}

pub const Decision = enum {
    /// Not split: the hold is off or the tokenizer has no close token.
    off,
    /// The reply has not written the close token and may still: its content waits.
    hold,
    /// The close token is among the reply's first `limit` tokens: the text before it is reasoning.
    split,
    /// The hold passed (or the reply ended) without the close token: the reply is all content, as without the hold.
    release,
};

/// What a thinking-off reply does with its text so far: its tokens, the close token's id, the hold, and whether it ended.
pub fn decide(tokens: []const u32, close_id: ?u32, limit: u32, finished: bool) Decision {
    if (limit == 0) return .off;
    const id = close_id orelse return .off;
    if (std.mem.indexOfScalar(u32, tokens[0..@min(tokens.len, limit)], id) != null) return .split;
    if (finished or tokens.len >= limit) return .release;
    return .hold;
}

const close: u32 = 154842; // GLM-5.3's </think>

test "think off split: the close token within the hold splits, held until then, released after the hold or at the end" {
    try std.testing.expectEqual(Decision.off, decide(&.{ 1, close, 2 }, close, 0, true));
    try std.testing.expectEqual(Decision.off, decide(&.{ 1, close, 2 }, null, 1024, true));
    // streaming: held while the reply may still close, split the moment it does
    try std.testing.expectEqual(Decision.hold, decide(&.{ 1, 2, 3 }, close, 8, false));
    try std.testing.expectEqual(Decision.split, decide(&.{ 1, 2, 3, close }, close, 8, false));
    try std.testing.expectEqual(Decision.split, decide(&.{ 1, 2, 3, close, 4, 5, 6, 7, 8, 9 }, close, 8, false));
    // an ordinary reply: released at its end, or when the hold passes while it is still writing
    try std.testing.expectEqual(Decision.release, decide(&.{ 1, 2, 3 }, close, 8, true));
    try std.testing.expectEqual(Decision.release, decide(&.{ 1, 2, 3, 4, 5, 6, 7, 8 }, close, 8, false));
    // a close token after the hold stays text, before and after the reply ends: the decision never flips back
    const late = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, close, 9 };
    try std.testing.expectEqual(Decision.release, decide(&late, close, 8, false));
    try std.testing.expectEqual(Decision.release, decide(&late, close, 8, true));
    // streamed and unstreamed agree: every prefix's decision ends where the whole reply's does
    const draft = [_]u32{ 5, 6, 7, close, 9, 10 };
    var last: Decision = .hold;
    for (1..draft.len + 1) |k| last = decide(draft[0..k], close, 8, k == draft.len);
    try std.testing.expectEqual(decide(&draft, close, 8, true), last);
}

test "think off split: the hold parses as a token count, anything else is off" {
    try std.testing.expectEqual(@as(u32, 1024), parse("1024"));
    try std.testing.expectEqual(@as(u32, 1024), parse(" 1024 "));
    try std.testing.expectEqual(@as(u32, 0), parse(""));
    try std.testing.expectEqual(@as(u32, 0), parse("0"));
    try std.testing.expectEqual(@as(u32, 0), parse("on"));
    try std.testing.expectEqual(@as(u32, 0), parse("-5"));
}
