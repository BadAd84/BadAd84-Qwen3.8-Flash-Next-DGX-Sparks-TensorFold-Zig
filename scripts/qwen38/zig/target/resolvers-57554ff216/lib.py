import re, sys, os
def resolve(tree, path, fn, optional=False):
    """fn(i, ours, theirs) -> text for each conflict block (lines incl newline); asserts markers gone."""
    p = os.path.join(tree, path); s = open(p, encoding="utf-8").read()
    pat = re.compile(r"<<<<<<< ours\n(.*?)=======\n(.*?)>>>>>>> theirs\n", re.S)
    k = [0]
    def rep(m):
        r = fn(k[0], m.group(1), m.group(2)); k[0] += 1; return r
    s2 = pat.sub(rep, s)
    if k[0] == 0 and optional: return
    assert k[0] > 0, path + ": no conflicts"
    assert "<<<<<<<" not in s2 and ">>>>>>>" not in s2, path
    open(p, "w", encoding="utf-8").write(s2)
    print(f"{path}: {k[0]} block(s)")

def env_rules(t):
    import re as _re
    path = "zig/src/platform/environment.zig"
    text = open(os.path.join(t, path), encoding="utf-8").read()
    outside = _re.sub(r"<<<<<<< ours\n.*?>>>>>>> theirs\n", "", text, flags=_re.S)
    def f(i, o, th):
        keep = []
        for l in th.splitlines(True):
            if "// Qwen 3.5 CUDA" in l or l.startswith("pub const Scope"): continue
            if l.startswith("pub const Kind"):
                o = "".join(x for x in o.splitlines(True) if not x.startswith("pub const Kind")); keep.append(l); continue
            m = _re.search(r'\.name = "([A-Z0-9_]+)"', l)
            if m and (('"%s"' % m.group(1)) in o or ('"%s"' % m.group(1)) in outside): continue
            keep.append(l)
        return o + "".join(keep)
    resolve(t, path, f, optional=True)
def env_valid(t):
    def f(i,o,th):
        ol, tl = o.splitlines(True), th.splitlines(True)
        assert len(ol) == 1 and ol[0].startswith("} ++") and tl[-1].startswith("} ++"), "unexpected valid_cases shape"
        return "".join(tl[:-1]) + ol[0]
    resolve(t, "zig/src/platform/environment_valid_cases.zig", f, optional=True)
