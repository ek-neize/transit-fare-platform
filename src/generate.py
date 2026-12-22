"""STAGE 1 - Generate two years of realistic, fully synthetic fare taps.

Idea: simulate PEOPLE, not totals. Each day every card decides whether to ride.
Peaks, weekend dips, fare sensitivity and churn then emerge from behaviour.
Run:  python -m src.generate
"""
import numpy as np
import pandas as pd
from src import config as c

rng = np.random.default_rng(c.SEED)
DAYS = pd.date_range(c.START, c.END)

# chance of riding, Monday..Sunday
DOW = {"commuter": [.80, .86, .86, .84, .68, .18, .13], "student": [.66, .68, .68, .67, .58, .28, .22],
       "senior": [.33, .35, .36, .35, .33, .24, .18], "occasional": [.10, .10, .11, .12, .17, .22, .16]}
HOURS = {  # weight for each hour 0..23
    "commuter": [0,0,0,0,0,1,5,12,13,6,2,2,2,2,3,6,13,14,7,3,2,1,1,0],
    "student": [0,0,0,0,0,0,2,9,10,4,3,3,4,4,8,10,7,5,4,3,2,2,1,0],
    "senior": [0,0,0,0,0,0,1,2,5,9,11,11,10,9,8,6,5,3,2,1,1,0,0,0],
    "occasional": [1,0,0,0,0,0,1,2,3,4,5,7,8,7,7,7,8,8,8,7,6,5,4,2]}


def make_cards():
    seg_names = list(c.SEGMENTS)
    n = c.N_CARDS
    agency = rng.choice(list(c.AGENCIES), n, p=[a["share"] for a in c.AGENCIES.values()])
    home = np.empty(n, dtype=object)
    for a in c.AGENCIES:
        r = [k for k, v in c.ROUTES.items() if v[0] == a]
        m = agency == a
        home[m] = rng.choice(r, m.sum(), p=[c.ROUTES[k][2] for k in r])
    start = np.where(rng.random(n) < .72, -rng.integers(1, 900, n), rng.integers(0, len(DAYS), n))
    return pd.DataFrame({
        "card_number": [f"6006{i:012d}" for i in rng.choice(10**9, n, replace=False)],
        "segment": rng.choice(seg_names, n, p=[s["share"] for s in c.SEGMENTS.values()]),
        "home_agency": agency, "home_route": home, "start_day": start,
        "habit": rng.normal(1, .12, n).clip(.6, 1.3)})


def make_service_changes():
    rows = []
    kinds = [("planned_closure", True, (2, 10), (.45, .85)), ("reduced_schedule", True, (21, 60), (.15, .35)),
             ("unplanned_outage", False, (1, 3), (.35, .8)), ("major_delays", False, (3, 10), (.15, .4))]
    for route in c.ROUTES:
        day = int(rng.integers(20, 70))
        while day < len(DAYS) - 12:
            kind, planned, dur, sev = kinds[rng.choice(4, p=[.35, .15, .28, .22])]
            length = int(rng.integers(dur[0], dur[1] + 1))
            end = min(day + length - 1, len(DAYS) - 1)
            rows.append((route, kind, planned, DAYS[day].date(), DAYS[end].date(), round(rng.uniform(*sev), 2)))
            day = end + int(rng.integers(45, 120))
    df = pd.DataFrame(rows, columns=["route_id", "change_type", "is_planned", "start_date", "end_date", "service_reduction"])
    df = df.sort_values(["start_date", "route_id"]).reset_index(drop=True)
    df.insert(0, "change_id", np.arange(1, len(df) + 1))
    return df


def make_weather():
    doy = DAYS.dayofyear.to_numpy()
    temp = 8.5 - 14 * np.cos(2 * np.pi * (doy - 20) / 365) + rng.normal(0, 4, len(DAYS))
    wet = rng.random(len(DAYS)) < .3
    return pd.DataFrame({"date": DAYS.date, "temp_c": temp.round(1), "rain": wet & (temp > 1),
                         "snow": wet & (temp <= 1)})


def simulate(cards, changes, weather):
    n, D = len(cards), len(DAYS)
    routes = list(c.ROUTES)
    ridx = {r: i for i, r in enumerate(routes)}
    seg, home = cards.segment.to_numpy(), cards.home_route.map(ridx).to_numpy()
    ag = cards.home_agency.to_numpy()
    fare_el = cards.segment.map(lambda s: c.SEGMENTS[s]["fare_el"]).to_numpy()
    serv_el = cards.segment.map(lambda s: c.SEGMENTS[s]["service_el"]).to_numpy()
    price_mult = cards.segment.map(lambda s: c.SEGMENTS[s]["price_mult"]).to_numpy()
    dow = np.array([DOW[s] for s in seg])
    start, habit = cards.start_day.to_numpy(), cards.habit.to_numpy()

    reduction = np.zeros((D, len(routes)))
    for e in changes.itertuples():
        a, b = (pd.Timestamp(e.start_date) - DAYS[0]).days, (pd.Timestamp(e.end_date) - DAYS[0]).days
        reduction[a:b + 1, ridx[e.route_id]] = e.service_reduction
    ends = {}
    for e in changes.itertuples():
        ends.setdefault((pd.Timestamp(e.end_date) - DAYS[0]).days, []).append(e)

    # things we never tell the model: slow route drift and shared daily shocks
    drift = np.exp(np.cumsum(rng.normal(0, .0025, (D, len(routes))), axis=0))
    shock = np.zeros(D)
    for d in range(1, D):
        shock[d] = .5 * shock[d - 1] + rng.normal(0, .022)

    holidays = set(pd.to_datetime(c.HOLIDAYS))
    churned, hits = np.zeros(n, bool), np.zeros(n)
    metro_routes = [ridx[r] for r in routes if c.ROUTES[r][0] == "METRO"]
    suburb_routes = [ridx[r] for r in routes if c.ROUTES[r][0] == "SUBURB"]
    fare_mult = np.array([c.ROUTES[r][3] for r in routes])
    route_ag = np.array([c.ROUTES[r][0] for r in routes])
    base = np.array([c.AGENCIES[a]["base_fare"] for a in route_ag])
    hour_p = {s: np.array(h) / sum(h) for s, h in HOURS.items()}
    out = []
    for d, day in enumerate(DAYS):
        raised = np.array([day >= pd.Timestamp(c.FARE_CHANGES[a][0]) for a in route_ag])
        ratio = np.where(raised, 1 + np.array([c.FARE_CHANGES[a][1] for a in route_ag]), 1.0)
        p = dow[:, day.dayofweek] * habit * drift[d, home] * np.exp(shock[d])
        p *= ratio[home] ** fare_el                         # price effect
        p *= 1 - serv_el * reduction[d, home]               # service effect
        summer = day.month in (7, 8)
        if summer: p *= np.select([seg == "student", seg == "commuter"], [.45, .90], 1.08)
        if (day.month == 12 and day.day >= 20) or (day.month == 1 and day.day <= 3):
            p *= np.select([seg == "student", seg == "commuter"], [.40, .65], 1.0)
        if day in holidays: p *= np.where(np.isin(seg, ["commuter", "student"]), .28, .8)
        w = weather.iloc[d]
        if w.snow: p *= .91
        elif w.rain: p *= .96
        active = (start <= d) & ~churned
        who = np.flatnonzero(active & (rng.random(n) < p.clip(0, .97)))

        trips = rng.choice([1, 2, 3], len(who), p=[.14, .78, .08])
        who = np.repeat(who, trips)
        r = home[who].copy()
        other = rng.random(len(who)) < .12                  # sometimes use another route
        for a in c.AGENCIES:
            m = other & (ag[who] == a)
            r[m] = rng.choice([i for i in range(len(routes)) if route_ag[i] == a], m.sum())
        hr = np.zeros(len(who), int)
        for s in c.SEGMENTS:
            m = seg[who] == s
            hr[m] = rng.choice(24, m.sum(), p=hour_p[s])
        sec = hr * 3600 + rng.integers(0, 3600, len(who))
        # connections to a second agency: the rider's second leg is free
        t = rng.random(len(who)) < np.where(ag[who] == "METRO", .04, .33)
        tw = who[t]
        tr = np.where(ag[tw] == "METRO", rng.choice(suburb_routes, len(tw)), rng.choice(metro_routes, len(tw)))
        card = np.r_[who, tw]; rr = np.r_[r, tr]
        secs = np.r_[sec, np.minimum(sec[t] + rng.integers(900, 4500, len(tw)), 86399)]
        gross = (base * fare_mult * ratio)[rr] * price_mult[card]
        out.append(pd.DataFrame({"card": card, "route": rr, "tap_ts": day + pd.to_timedelta(secs, unit="s"),
                                 "is_transfer": np.r_[np.zeros(len(who), bool), np.ones(len(tw), bool)],
                                 "gross_fare": gross.round(2)}))
        # churn: a small background rate, plus a jump when a disruption ends
        churned |= active & (rng.random(n) < .0003)
        for e in ends.get(d, []):
            m = active & ~churned & (home == ridx[e.route_id])
            days = (pd.Timestamp(e.end_date) - pd.Timestamp(e.start_date)).days + 1
            z = (-5.0 + 3.0 * e.service_reduction + .03 * min(days, 30) + 1.1 * (d - start < 120) + .15 * hits.clip(0, 4)
                 + np.select([seg == "occasional", seg == "commuter"], [.9, -.5], 0))
            churned |= m & (rng.random(n) < 1 / (1 + np.exp(-z)))
            hits[m] += 1
    taps = pd.concat(out, ignore_index=True)
    taps["card_number"] = cards.card_number.to_numpy()[taps.card]
    taps["route_id"] = np.array(routes)[taps.route]
    taps["agency_id"] = route_ag[taps.route]
    taps["fare_product"] = cards.segment.map(lambda s: c.SEGMENTS[s]["product"]).to_numpy()[taps.card]
    taps = taps.sort_values("tap_ts", ignore_index=True)

    # fare rules: transfers are free; METRO rides after the 47th paid ride of the month are free
    metro_paid = (taps.agency_id == "METRO") & ~taps.is_transfer
    month = taps.tap_ts.dt.year * 12 + taps.tap_ts.dt.month
    nth = taps[metro_paid].groupby([taps.card[metro_paid], month[metro_paid]]).cumcount() + 1
    capped = pd.Series(False, index=taps.index)
    capped.loc[nth.index] = nth > c.AGENCIES["METRO"]["monthly_cap"]
    taps["discount_type"] = np.select([taps.is_transfer, capped], ["transfer", "fare_cap"], "none")
    taps["fare_paid"] = np.where(taps.discount_type == "none", taps.gross_fare, 0.0)
    taps.insert(0, "tap_id", np.arange(1, len(taps) + 1))
    return taps[["tap_id", "tap_ts", "card_number", "agency_id", "route_id", "fare_product",
                 "discount_type", "gross_fare", "fare_paid"]]


def make_messy(taps):
    """Real feeds are never clean. Break about 0.5% of rows on purpose so Stage 2 has a job."""
    k = len(taps) // 1000
    pick = lambda: rng.choice(taps.index, k, replace=False)
    taps.loc[pick(), "card_number"] = None
    taps.loc[pick(), "route_id"] = "??"
    taps.loc[pick(), "fare_paid"] = -1.0
    taps.loc[pick(), "fare_paid"] = 999.0
    return pd.concat([taps, taps.loc[pick()]]).sort_values("tap_ts", ignore_index=True)


def main():
    c.RAW.mkdir(parents=True, exist_ok=True)
    for old in c.RAW.glob("*"): old.unlink()
    cards, changes, weather = make_cards(), make_service_changes(), make_weather()
    taps = make_messy(simulate(cards, changes, weather))
    for month, part in taps.groupby(taps.tap_ts.dt.strftime("%Y-%m")):
        part.to_parquet(c.RAW / f"taps_{month}.parquet", index=False)
    cards.drop(columns=["habit", "start_day"]).to_parquet(c.RAW / "cards.parquet", index=False)
    changes.to_csv(c.RAW / "service_changes.csv", index=False)
    weather.to_csv(c.RAW / "weather.csv", index=False)
    print(f"generated {len(taps):,} raw taps, {len(cards):,} cards, {len(changes)} service changes")


if __name__ == "__main__":
    main()
