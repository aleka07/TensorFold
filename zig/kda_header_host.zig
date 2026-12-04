//! Shared KDA's widths in Zig against kda.cuh's, so a kernel change cannot leave kda.geometry's refusal behind.
const std = @import("std");
const kda = @import("cuda").kda;

test "shared KDA: kda.zig's dk, dv and taps are kda.cuh's DK, DV and TAPS" {
    const line = std.fmt.comptimePrint("constexpr int DK = {d}, DV = {d}, TAPS = {d};", .{ kda.dk, kda.dv, kda.taps });
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("kernels/cuda/common/kda.cuh"), line) != null);
    const wy_src = @embedFile("kernels/cuda/common/kda_wy.cuh");
    const wy_smem = std.fmt.comptimePrint("static_assert(sizeof(WySmemC32) == {d},", .{kda.wy_smem});
    try std.testing.expect(std.mem.indexOf(u8, wy_src, wy_smem) != null);
    try std.testing.expect(std.mem.indexOf(u8, wy_src, std.fmt.comptimePrint("constexpr int DK = {d};", .{kda.dk})) != null);
    try std.testing.expect(std.mem.indexOf(u8, wy_src, std.fmt.comptimePrint("constexpr int DV = {d};", .{kda.dv})) != null);
    try std.testing.expect(std.mem.indexOf(u8, wy_src, std.fmt.comptimePrint("constexpr int TAPS = {d};", .{kda.taps})) != null);
    const batch_src = @embedFile("kernels/cuda/common/kda_batch.cuh");
    try std.testing.expect(std.mem.indexOf(u8, batch_src, std.fmt.comptimePrint("static_assert(sizeof(tf_glm_kda_seg) == {d},", .{@sizeOf(kda.BatchSeg)})) != null);
    try std.testing.expect(std.mem.indexOf(u8, batch_src, std.fmt.comptimePrint("static_assert(sizeof(tf_glm_kda_batch_segs) == {d},", .{@sizeOf(kda.BatchSegs)})) != null);
    try std.testing.expect(std.mem.indexOf(u8, batch_src, std.fmt.comptimePrint("constexpr int TF_GLM_KDA_MAX_BATCH_SEGS = {d};", .{kda.max_batch_segs})) != null);
}
