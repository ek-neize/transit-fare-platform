from src.scenario import baseline, load_elasticity, simulate

today, reactions = baseline(), load_elasticity()


def show(name, fare, cut, agency=None):
    base = today if agency is None else today[today.agency_id == agency]
    r = simulate(base, reactions, fare, cut)
    now = r.revenue.sum()
    low, mid, high = (r[f"revenue_{x}"].sum() / now - 1 for x in ("low", "expected", "high"))
    taps = r.taps_expected.sum() / r.taps.sum() - 1
    print(f"{name:32} revenue {mid:+.1%}  (range {low:+.1%} to {high:+.1%})   taps {taps:+.1%}")


show("Fares +5%", .05, 0)
show("Service cut 10%", 0, .10)
show("Fares +5% and service cut 10%", .05, .10)

print("\nHow big a service cut cancels out a 5% fare rise?")
for cut in range(0, 11):
    show(f"Fares +5%, service cut {cut}%", .05, cut / 100)