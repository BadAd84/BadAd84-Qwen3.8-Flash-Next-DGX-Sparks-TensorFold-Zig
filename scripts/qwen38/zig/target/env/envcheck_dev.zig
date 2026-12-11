//! envcheck_dev - runs the engine's OWN environment validator (platform/environment.zig `check`) over every
//! `export NAME=value` row of a dev.env. No GPU, no model. It is built inside the composed tree by
//! check-dev-env-values.sh, so the rule table is the one the served engine reads, never a copy of it.
//! usage: envcheck_dev DEV_ENV     exit 0: nothing refused; exit 1: at least one row refused (one `REFUSED` line each).
//! A name with no row in the engine's table is counted `unregistered` (launcher/recipe variables), not refused.
const std = @import("std");
const environment = @import("environment.zig");

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
    defer args.deinit();
    _ = args.next();
    const path = args.next() orelse {
        std.debug.print("usage: envcheck_dev DEV_ENV\n", .{});
        std.process.exit(2);
    };
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24));
    defer gpa.free(text);
    var checked: usize = 0;
    var refused: usize = 0;
    var unregistered: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (!std.mem.startsWith(u8, line, "export ")) continue;
        const rest = std.mem.trim(u8, line["export ".len..], " \t");
        const eq = std.mem.indexOfScalar(u8, rest, '=') orelse continue;
        const name = rest[0..eq];
        var value = rest[eq + 1 ..];
        if (value.len >= 2 and (value[0] == '"' or value[0] == '\'') and value[value.len - 1] == value[0]) value = value[1 .. value.len - 1];
        var known = false;
        for (environment.rules) |r| {
            if (std.mem.eql(u8, r.name, name)) {
                known = true;
                break;
            }
        }
        if (!known) {
            unregistered += 1;
            std.debug.print("UNREGISTERED {s}\n", .{name});
            continue;
        }
        const namez = try gpa.allocSentinel(u8, name.len, 0);
        defer gpa.free(namez);
        @memcpy(namez, name);
        checked += 1;
        environment.check(namez, value) catch {
            refused += 1;
            std.debug.print("REFUSED {s}=\"{s}\"\n", .{ name, value });
        };
    }
    std.debug.print("envcheck_dev: {d} rows checked by the engine's validator, {d} refused, {d} not in the engine's table\n", .{ checked, refused, unregistered });
    if (refused != 0) std.process.exit(1);
}
