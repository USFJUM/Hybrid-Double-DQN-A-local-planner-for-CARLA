import csv


def print_report(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print("No results in", path)
        return
    print(f"\nResults: {path}")
    print(f"{'episode':>7} {'time_s':>7} {'success%':>9} {'collide':>8} {'offroad':>8} "
          f"{'ADE_m':>6} {'plan_ms':>8} {'reward':>8}")
    episodes = sorted({r["episode"] for r in rows}, key=int)
    for name in episodes + ["all"]:
        g = [r for r in rows if name in ("all", r["episode"])]

        def total(key):
            return sum(float(r[key]) for r in g)

        ade = [float(r["ADE_m"]) for r in g if r["ADE_m"] not in ("", "nan")]
        seconds = max(float(r["sim_time_s"]) for r in g)
        print(f"{name:>7} {seconds:7.1f} {100 * total('local_plan_success') / len(g):9.1f} "
              f"{int(total('collision_event')):8d} {int(total('offroad_event')):8d} "
              f"{sum(ade) / len(ade) if ade else float('nan'):6.2f} "
              f"{total('planning_time_ms') / len(g):8.2f} {total('reward'):8.1f}")
    blockers = {}
    for r in rows:
        if r.get("blocker"):
            kind = r["blocker"].split()[0]
            blockers[kind] = blockers.get(kind, 0) + 1
    if blockers:
        print("Nearest obstacle ahead when planning failed:")
        for kind, n in sorted(blockers.items(), key=lambda i: -i[1])[:5]:
            print(f"  {kind}: {n}")
