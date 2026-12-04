"""The knob harness's override-delivery guard (OTS-597 deliverable 0b).

A switch an arm names in `overrides` but that never reached the container must fail the boot and
the analysis, never yield a "level" verdict: the 2026-11-20 KnobTest's EVICT and PRICE arms
carried `differs_by: []` - `TF_CACHE_EVICT` and `TF_SHARED_PRICE_LOG` sit outside the recipe
launcher's `^(TENSORFOLD|TF_FLASHNEXT)_` env-forward filter - so both windows measured the
control twice (OTS-589 re-check). The launcher's allowlist was widened to `^(TENSORFOLD|TF)_`
(upstream/recipe-launcher-tf-env, deployed and proved boot-identical); this guard is the second
line: any future drop is loud instead of silent.

CLI:
  knob_env_guard.py --env-file ENV.txt --overrides "K=V K2=K2V K3="   exit 0 delivered, 1 dropped
  knob_env_guard.py --old-filter-drops "K=V ..."                      prints names the pristine
                                                                      recipe filter would drop
  knob_env_guard.py --check-summary summary.json                      re-checks a window's boots
                                                                      against its base env
Library: dropped(), uncovered(), old_filter_drops().
"""
import json
import re
import sys

RECIPE_FILTER = "^(TENSORFOLD|TF_FLASHNEXT)_[A-Z0-9_]+="  # the pristine recipe's line (start.sh:173)
WIDENED_FILTER = "^(TENSORFOLD|TF_)[A-Z0-9_]+="  # the deployed widened line (0001-launcher-forward-tf-env.patch)


def env_map(lines):
    """`docker inspect` env lines (or a base-env file's) as name -> value; the last line wins."""
    out = {}
    for line in lines:
        if "=" in line:
            name, _, value = line.partition("=")
            out[name.strip()] = value.rstrip("\n")
    return out


def dropped(overrides, container_env):
    """Overrides the container's env does not carry: a list of "K=V (why)" strings, empty when delivered."""
    env = container_env if isinstance(container_env, dict) else env_map(container_env)
    bad = []
    for kv in _pairs(overrides):
        name, _, value = kv.partition("=")
        if value == "":
            if name in env:
                bad.append(f"{name} (unset override still present)")
        elif env.get(name) != value:
            if name in env:
                bad.append(f"{kv} (container carries {name}={env[name]})")
            else:
                bad.append(f"{kv} (absent: outside the launcher's forward filter?)")
    return bad


def uncovered(overrides, differs_by, base_env):
    """Overrides a window's env diff does not prove delivered, from the summary's own fields.

    `differs_by` is the symmetric difference of full K=V lines against a base boot, so a delivered
    override shows as its own line, and one replacing a stated base value shows both lines. An
    override whose value equals the base's own is delivered by definition and never flagged.
    """
    base = env_map(base_env)
    bad = []
    for kv in _pairs(overrides):
        name, _, value = kv.partition("=")
        if any(line.startswith(name + "=") for line in differs_by):
            continue
        if name in base and base[name] == value:
            continue
        bad.append(kv)
    return bad


def old_filter_drops(overrides):
    """Overrides the pristine recipe launcher's allowlist would silently drop (OTS-589's defect)."""
    old = re.compile(RECIPE_FILTER)
    return [kv for kv in _pairs(overrides) if not old.match(kv.partition("=")[0] + "=")]


def _pairs(overrides):
    ovs = (overrides or "").strip()
    if not ovs or ovs == "none":
        return []
    return ovs.split()


def main(argv):
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env-file", help="a boot's env.txt (the container inspect): fail when an override is missing")
    p.add_argument("--overrides", default="")
    p.add_argument("--old-filter-drops", dest="old_filter_drops", metavar="OVERRIDES",
                   help="print the overrides the pristine recipe filter would drop, one a line")
    p.add_argument("--check-summary", dest="check_summary", metavar="SUMMARY.json",
                   help="re-check a window's boots: fail when an arm's override is not in its differs_by")
    a = p.parse_args(argv)
    if a.old_filter_drops is not None:
        for kv in old_filter_drops(a.old_filter_drops):
            print(kv)
        return 0
    if a.check_summary:
        with open(a.check_summary, encoding="utf-8") as f:
            summary = json.load(f)
        boots = summary["boots"]
        base_env = next(b["env"] for b in boots if b["arm"] == summary["base_arms"][0])
        rc = 0
        for b in boots:
            bad = uncovered(b.get("overrides"), b["differs_by"], base_env)
            if bad:
                rc = 1
                print(f"NOT-DELIVERED {b['arm']}: {', '.join(bad)} (differs_by {b['differs_by']})")
        if rc:
            print("knob-env-guard: a named switch never reached the container; the window measured "
                  "the control twice. Fix delivery and re-run; do not score it.")
        return rc
    if a.env_file:
        with open(a.env_file, encoding="utf-8") as f:
            bad = dropped(a.overrides, f.read().splitlines())
        if bad:
            print("ENV-DROPPED: " + "; ".join(bad), file=sys.stderr)
            return 1
        return 0
    p.error("one of --env-file, --old-filter-drops, --check-summary")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
