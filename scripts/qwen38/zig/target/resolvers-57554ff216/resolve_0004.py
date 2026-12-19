import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from lib import resolve
t = sys.argv[1]; fp = "zig/src/families/flashnext/"
resolve(t, fp+"cuda_lanes.zig", lambda i,o,th: o)
def draft(i,o,th):
    if i == 0: return o
    add = ("                if (ahead) |b| {\n                    b.lane(i, l.seq.history[0..]);\n"
           "                    if (l.seq.history.len == self.engine.ngram.hash.n - 1) b.push(i, nexts[i][nexts[i].len - 1]);\n                }\n")
    anchor = "                positions[i] = r.position;\n"
    assert anchor in o
    o = o.replace(anchor, add + anchor, 1)
    old = "outs[0..n]);\n"
    assert o.rstrip().endswith(old.rstrip())
    return o[:o.rindex("outs[0..n]);")] + "outs[0..n], ahead);\n"
resolve(t, fp+"cuda_lanes_draft.zig", draft)
p = os.path.join(t, fp+"cuda_lanes_draft.zig"); s = open(p).read()
for a, b in [("try self.ops().draft(d, r.follow[0..path.len], d.streams.ptr,", "try one(self, &l.seq, d, r.follow[0..path.len], d.streams.ptr,"),
             ("try self.ops().draft(d, &.{first}, d.prompt_last,", "try one(self, &l.seq, d, &.{first}, d.prompt_last,")]:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(p, "w").write(s)
def ops(i,o,th):
    return o.splitlines(True)[0] + th.splitlines(True)[-1]
resolve(t, fp+"cuda_mtp_ops.zig", ops)
resolve(t, "zig/src/platform/environment.zig", lambda i,o,th: "".join(l for l in th.splitlines(True) if "// Qwen 3.5 CUDA" not in l))
resolve(t, "zig/src/platform/environment_test.zig", lambda i,o,th: o + '        .{ "TF_FLASHNEXT_GATHER_THREADS", "129" },\n')
print("0004 resolved")
