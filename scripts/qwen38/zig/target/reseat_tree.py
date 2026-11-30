#!/usr/bin/env python3
"""reseat_tree.py TREE OUT RESOLVERS - reseat.py's job by TREE-LEVEL three-way merges.

reseat.py applies each package patch with `git apply --3way`, which needs the pre-image blobs named on the patch's
`index` lines. This package's later patches name blobs that its own earlier patches do not produce (the series was
rebuilt from several cuts), so those applies fall back to a plain apply and reject. Here the old chain is built by
applying the patches in order to the old base in a scratch index (what the package's apply.sh proves), and patch N is
carried over as a merge of three trees: base = old chain after N-1, theirs = old chain after N, ours = the new tree.
Conflicts are left in the work tree with markers; resolve_NNNN.py (as in reseat.py) fixes them. The CHANGELOG
handling and the output (the exact difference of the staged trees) are reseat.py's.
"""
import glob, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reseat as R

def main():
    tree, out, resolvers = sys.argv[1:4]
    series = R.series_dir(os.environ.get("SERIES", R.DEFAULT_SERIES)); old = os.environ.get("OLD_BASE", R.DEFAULT_OLD_BASE)
    patches = sorted(glob.glob(os.path.join(series, "[0-9]*.patch")))
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(os.path.join(out, "[0-9]*.patch")): os.remove(f)
    if R.git(tree, "status", "--porcelain").strip(): raise SystemExit("tree not clean")
    head = R.git(tree, "rev-parse", "HEAD").strip()
    new_cl = R.git(tree, "show", "HEAD:CHANGELOG.md")
    old_cl = R.old_changelog(tree, old, patches, 0)
    gd = R.git(tree, "rev-parse", "--absolute-git-dir").strip()
    idx = os.path.join(gd, "reseat-chain.index"); env = {"GIT_INDEX_FILE": idx}
    if os.path.exists(idx): os.remove(idx)
    R.git(tree, "read-tree", old, env=env)
    chain = [R.git(tree, "write-tree", env=env).strip()]
    cl_blob = R.git(tree, "rev-parse", f"{old}:CHANGELOG.md").strip()
    for p in patches:
        R.git(tree, "apply", "--cached", "--whitespace=nowarn", p, env=env)
        import shutil
        shutil.copyfile(idx, idx + ".2"); env2 = {"GIT_INDEX_FILE": idx + ".2"}
        R.git(tree, "update-index", "--cacheinfo", f"100644,{cl_blob},CHANGELOG.md", env=env2)  # the changelog is reseat.py's, not a merge
        chain.append(R.git(tree, "write-tree", env=env2).strip())
    prev = R.git(tree, "rev-parse", "HEAD^{tree}").strip()
    skips = {}  # skip.txt in the resolvers dir: "NNNN reason" a patch upstream absorbed whole (or a hold); it is not carried
    sk = os.path.join(resolvers, "skip.txt")
    if os.path.exists(sk):
        for line in open(sk):
            if line.strip() and not line.startswith("#"): skips[line.split()[0]] = line.strip()
    skipped_bullets = set()
    for n, p in enumerate(patches, 1):
        name = os.path.basename(p)
        if name[:4] in skips:
            skipped_bullets |= set(R.our_bullets(R.old_changelog(tree, old, patches, n - 1), R.old_changelog(tree, old, patches, n)))
            print(f"{name}: SKIPPED ({skips[name[:4]][5:90]})"); continue
        mt = subprocess.run(["git", "merge-tree", "--write-tree", "--no-messages", "-z", f"--merge-base={chain[n-1]}", prev, chain[n]],
                            cwd=tree, capture_output=True)
        parts = mt.stdout.split(b"\0")
        merged = parts[0].decode().strip()
        conflicted = sorted({x.decode().split("\t")[-1] for x in parts[1:] if b"\t" in x and not x.startswith(b"Auto")} - {""})
        if mt.returncode not in (0, 1): raise SystemExit(f"{name}: merge-tree failed: {mt.stderr.decode()[:800]}")
        # materialise: index = merged tree (conflict markers are inside the blobs), worktree to match
        R.git(tree, "read-tree", "--reset", "-u", merged)
        res = os.path.join(resolvers, f"resolve_{name[:4]}.py"); resolved = ""
        if os.path.exists(res):
            rr = subprocess.run([sys.executable, res, tree], capture_output=True, text=True)
            if rr.returncode: raise SystemExit(f"{name}: resolver failed: {rr.stdout[-800:]}{rr.stderr[-1500:]}")
            resolved = "; " + rr.stdout.strip().split("\n")[-1]
        post = os.path.join(resolvers, f"post_{name[:4]}.py")  # edits that are not conflict resolutions (a fix this seat needs)
        if os.path.exists(post):
            pr = subprocess.run([sys.executable, post, tree], capture_output=True, text=True)
            if pr.returncode: raise SystemExit(f"{name}: post hook failed: {pr.stdout[-800:]}{pr.stderr[-1500:]}")
            resolved += "; " + pr.stdout.strip().split("\n")[-1]
        left = []
        for f in conflicted:
            fp = os.path.join(tree, f)
            if os.path.exists(fp) and "<<<<<<< " in open(fp, encoding="utf-8", errors="replace").read(): left.append(f)
        if left:
            print(f"{name}: STOPS on {head[:9]}: conflicts left in {' '.join(left)}"); return 3
        R.write_changelog(tree, new_cl, [b for b in R.our_bullets(old_cl, R.old_changelog(tree, old, patches, n)) if b not in skipped_bullets])
        others = [f for f in R.git(tree, "ls-files", "--others", "--exclude-standard", "-z").split("\0") if f]
        if others: R.git(tree, "add", "--", *others)
        R.git(tree, "add", "-A")
        now = R.git(tree, "write-tree").strip()
        diff = subprocess.run(["git", "diff", "--binary", "--full-index", prev, now], cwd=tree, capture_output=True).stdout
        open(os.path.join(out, name), "wb").write(diff)
        print(f"{name}: seated ({len(conflicted)} conflicted{resolved})"); prev = now
    print(f"reseat_tree: {len(patches)} patches seated from {old[:9]} on {head[:9]}, tree {prev}")
    return 0
sys.exit(main())
