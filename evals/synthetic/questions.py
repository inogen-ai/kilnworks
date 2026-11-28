"""Question sets for the synthetic datasets. Every answer is computed from the `World`."""

from collections import Counter

from evals.synthetic.world import CAUSE_RULES, CAUSES, TIER_FEE, TIER_WHEEL_HOURS, TIERS, World
from evals.synthetic.writers import ingredient_stock
from evals.synthetic.writers_visual import featured_glazes, most_fired_cone

_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def _q(question: str, answer: str, sources: list[str], kind: str) -> dict:
    return {
        "question": question,
        "expected_answer": answer,
        "expected_sources": sources,
        "question_type": kind,
    }


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _names(values) -> str:
    return ", ".join(values)


def _kilns_reaching(world: World, cone: int) -> list[str]:
    return sorted(k.name for k in world.kilns if k.max_cone >= cone)


def _markdown(world: World) -> list[dict]:
    qs: list[dict] = []
    handbook, kilns, guide, safety = (
        ["glaze-handbook"], ["kiln-manual"], ["membership-guide"], ["safety-policy"],
    )
    for g in world.glazes[:4]:
        qs.append(_q(f"What colour is the {g.name} glaze?", g.colour, handbook, "lookup"))
    for g in world.glazes[4:8]:
        qs.append(
            _q(f"Which cone does the {g.name} glaze fire to?", f"cone {g.cone}", handbook, "lookup")
        )
    for g in world.glazes[8:12]:
        ingredient, percent = g.ingredients[0]
        qs.append(
            _q(
                f"What percentage of the {g.name} glaze recipe is {ingredient}?",
                f"{percent}%", handbook, "lookup",
            )
        )
    for k in world.kilns[:2]:
        qs.append(
            _q(f"What is the maximum temperature of the {k.name} kiln?",
               f"{k.max_temp_c} °C", kilns, "lookup")
        )
    for k in world.kilns[2:]:
        qs.append(
            _q(f"What is the capacity of the {k.name} kiln?",
               f"{k.capacity_litres} litres", kilns, "lookup")
        )
    for k in world.kilns[:2]:
        qs.append(_q(f"Which room houses the {k.name} kiln?", k.room, kilns, "lookup"))
    for k in world.kilns[2:]:
        qs.append(
            _q(f"What is the highest cone the {k.name} kiln reaches?",
               f"cone {k.max_cone}", kilns, "lookup")
        )
    for tier in TIERS:
        qs.append(
            _q(f"How many hours of wheel time per week does the {tier} tier include?",
               f"{TIER_WHEEL_HOURS[tier]} hours", guide, "lookup")
        )
    qs.append(
        _q(f"What is the monthly fee for the {TIERS[2]} tier?",
           f"${TIER_FEE[TIERS[2]]} per month", guide, "lookup")
    )
    for m in world.members[1:12:4]:
        qs.append(_q(f"Which membership tier does {m.name} hold?", m.tier, guide, "lookup"))
    mentored = [m for m in world.members if m.mentor]
    for m in mentored[:3]:
        qs.append(_q(f"Who is the mentor of {m.name}?", m.mentor, guide, "lookup"))
    for cause in CAUSES[:3]:
        qs.append(
            _q(f"What is the prevention rule for failures caused by {cause}?",
               CAUSE_RULES[cause], safety, "lookup")
        )

    by_name = {m.name: m for m in world.members}
    for m in mentored[3:6]:
        qs.append(
            _q(f"What membership tier does the mentor of {m.name} hold?",
               by_name[m.mentor].tier, guide, "multi_hop")
        )
    picked = [
        g for g in world.glazes if 0 < len(_kilns_reaching(world, g.cone)) < len(world.kilns)
    ][:3]
    for g in picked:
        qs.append(
            _q(f"Which kilns are able to reach the firing cone of the {g.name} glaze?",
               _names(_kilns_reaching(world, g.cone)), ["glaze-handbook", "kiln-manual"],
               "multi_hop")
        )

    for g in picked:
        rooms = sorted(k.room for k in world.kilns if k.max_cone >= g.cone)
        qs.append(
            _q(f"Which rooms house the kilns able to reach the firing cone of the {g.name} glaze?",
               _names(rooms), ["glaze-handbook", "kiln-manual"], "multi_hop")
        )

    qs.append(
        _q("What are the recorded causes of failed firings?", _names(CAUSES), safety, "summary")
    )
    qs.append(_q("What are the studio's membership tiers?", _names(TIERS), guide, "summary"))
    qs.append(
        _q("Which kilns does the studio operate?",
           _names(sorted(k.name for k in world.kilns)), kilns, "summary")
    )
    cones = Counter(g.cone for g in world.glazes)
    common = sorted(cones, key=lambda c: (-cones[c], c))[0]
    qs.append(
        _q(f"Which glazes fire to cone {common}?",
           _names(sorted(g.name for g in world.glazes if g.cone == common)), handbook, "summary")
    )
    return qs


def _text(world: World) -> list[dict]:
    qs: list[dict] = []
    log, notes, incidents = ["firing-log-2025"], ["studio-notes"], ["incident-reports"]
    for i, f in enumerate(world.firings[2::5]):
        match i % 4:
            case 0:
                qs.append(_q(f"Which kiln was used for firing {f.id}?", f.kiln, log, "lookup"))
            case 1:
                qs.append(
                    _q(f"What peak temperature did firing {f.id} reach?",
                       f"{f.peak_temp_c} °C", log, "lookup")
                )
            case 2:
                qs.append(_q(f"Who operated firing {f.id}?", f.operator, log, "lookup"))
            case _:
                qs.append(
                    _q(f"On what date did firing {f.id} take place?",
                       f.day.isoformat(), log, "lookup")
                )
    for f in world.firings[4::17][:3]:
        qs.append(_q(f"How long did firing {f.id} last?", f"{f.hours} hours", log, "lookup"))
    failures = [f for f in world.firings if f.failure_cause]
    for f in failures[:4]:
        qs.append(
            _q(f"What was the cause of the failure of firing {f.id}?",
               f.failure_cause, incidents, "lookup")
        )
    mentored = [m for m in world.members if m.mentor]
    for m in world.members[::7][:3]:
        qs.append(
            _q(f"On what date did {m.name} join the studio?", m.joined.isoformat(), notes, "lookup")
        )
    for m in mentored[::4][:3]:
        qs.append(_q(f"Who mentors {m.name}?", m.mentor, notes, "lookup"))

    by_name = {m.name: m for m in world.members}
    days = Counter(f.day for f in world.firings)
    for f in [f for f in failures if days[f.day] == 1][:2]:
        qs.append(
            _q(f"What caused the firing that failed on {f.day.isoformat()}?",
               f.failure_cause, ["firing-log-2025", "incident-reports"], "multi_hop")
        )
    with_mentor = [f for f in world.firings if by_name[f.operator].mentor]
    for f in with_mentor[:2]:
        qs.append(
            _q(f"Who mentors the member who operated firing {f.id}?",
               by_name[f.operator].mentor, ["firing-log-2025", "studio-notes"], "multi_hop")
        )
    for f in world.firings[1::13][:2]:
        qs.append(
            _q(f"On what date did the operator of firing {f.id} join the studio?",
               by_name[f.operator].joined.isoformat(), ["firing-log-2025", "studio-notes"],
               "multi_hop")
        )

    qs.append(
        _q("What are the recorded causes of failed firings?", _names(CAUSES), incidents, "summary")
    )
    years = Counter(m.joined.year for m in world.members)
    year = sorted(years, key=lambda y: (-years[y], y))[0]
    qs.append(
        _q(f"Which members joined the studio in {year}?",
           _names(sorted(m.name for m in world.members if m.joined.year == year)),
           notes, "summary")
    )
    qs.append(
        _q("Which members act as mentors?", _names(sorted({m.mentor for m in mentored})),
           notes, "summary")
    )
    qs.append(
        _q("Which kilns were used for firings in 2025?",
           _names(sorted({f.kiln for f in world.firings})), log, "summary")
    )
    return qs


def _tables(world: World) -> list[dict]:
    qs: list[dict] = []
    orders, inv, records = ["orders"], ["inventory"], ["studio-records"]
    by_name = {m.name: m for m in world.members}

    for i, o in enumerate(world.orders[1::12]):
        match i % 4:
            case 0:
                qs.append(_q(f"Which item was ordered in order {o.id}?", o.item, orders, "lookup"))
            case 1:
                qs.append(
                    _q(f"How many units were ordered in order {o.id}?",
                       _count(o.quantity, "unit"), orders, "lookup")
                )
            case 2:
                qs.append(_q(f"Who placed order {o.id}?", o.member, orders, "lookup"))
            case _:
                qs.append(
                    _q(f"What was the unit price in order {o.id}?",
                       f"${o.unit_price}", orders, "lookup")
                )
    stock = ingredient_stock(world)
    for name in list(stock)[:4]:
        qs.append(
            _q(f"How many kilograms of {name} are in stock?", f"{stock[name][1]} kg", inv, "lookup")
        )
    failures = [f for f in world.firings if f.failure_cause]
    for f in world.firings[3::20][:3]:
        qs.append(_q(f"Which kiln was used for firing {f.id}?", f.kiln, records, "lookup"))
    for f in failures[:2]:
        qs.append(
            _q(f"What was the failure cause of firing {f.id}?", f.failure_cause, records, "lookup")
        )
    mentored = [m for m in world.members if m.mentor]
    for m in world.members[2::9][:2]:
        qs.append(_q(f"Which membership tier does {m.name} hold?", m.tier, records, "lookup"))
    for m in mentored[:2]:
        qs.append(_q(f"Who is the mentor of {m.name}?", m.mentor, records, "lookup"))

    # Aggregates.
    items = sorted({o.item for o in world.orders})
    picks = []
    for month in (3, 6, 9, 12, 2, 5):
        for step in range(len(items)):
            item = items[(month + step) % len(items)]
            qty = sum(o.quantity for o in world.orders if o.day.month == month and o.item == item)
            if qty:
                picks.append((month, item, qty))
                break
    for month, item, qty in picks[:4]:
        qs.append(
            _q(f"What was the total quantity of {item} ordered in {_MONTHS[month - 1]} 2025?",
               _count(qty, "unit"), orders, "aggregate")
        )
    revenue = world.monthly_revenue()
    for month in (3, 8):
        qs.append(
            _q(f"What was the total revenue from orders in {_MONTHS[month - 1]} 2025?",
               f"${revenue[month]}", orders, "aggregate")
        )
    per_member = Counter(o.member for o in world.orders)
    top = sorted(per_member, key=lambda n: (-per_member[n], n))[0]
    qs.append(
        _q(f"How many orders did {top} place?",
           _count(per_member[top], "order"), orders, "aggregate")
    )
    failed_per_kiln = Counter(f.kiln for f in failures)
    for kiln in sorted(failed_per_kiln, key=lambda n: (-failed_per_kiln[n], n))[:2]:
        qs.append(
            _q(f"How many failed firings were there in the {kiln} kiln?",
               _count(failed_per_kiln[kiln], "firing"), records, "aggregate")
        )
    by_cone: dict[int, list[int]] = {}
    for f in world.firings:
        by_cone.setdefault(f.cone, []).append(f.peak_temp_c)
    for cone in [c for c in sorted(by_cone) if len(by_cone[c]) >= 2][:2]:
        avg = sum(by_cone[cone]) / len(by_cone[cone])
        qs.append(
            _q(f"What was the average peak temperature of firings at cone {cone}?",
               f"{avg:.1f} °C", records, "aggregate")
        )
    tier_counts = Counter(m.tier for m in world.members)
    qs.append(
        _q(f"How many members hold the {TIERS[2]} tier?",
           _count(tier_counts[TIERS[2]], "member"), records, "aggregate")
    )
    first, second = list(stock)[4:6]
    qs.append(
        _q(f"What is the combined stock of {first} and {second} in kilograms?",
           f"{stock[first][1] + stock[second][1]} kg", inv, "aggregate")
    )
    qs.append(
        _q("How many firings failed in total?",
           _count(len(failures), "firing"), records, "aggregate")
    )

    # Multi-hop across files.
    placed = [o for o in world.orders if by_name[o.member].mentor]
    for o in world.orders[5::37][:2]:
        qs.append(
            _q(f"What membership tier does the member who placed order {o.id} hold?",
               by_name[o.member].tier, ["orders", "studio-records"], "multi_hop")
        )
    for o in placed[::40][:2]:
        qs.append(
            _q(f"Who is the mentor of the member who placed order {o.id}?",
               by_name[o.member].mentor, ["orders", "studio-records"], "multi_hop")
        )
    for o in world.orders[9::50][:1]:
        qs.append(
            _q(f"On what date did the member who placed order {o.id} join the studio?",
               by_name[o.member].joined.isoformat(), ["orders", "studio-records"], "multi_hop")
        )
    for f in world.firings[7::25][:2]:
        qs.append(
            _q(f"What membership tier does the operator of firing {f.id} hold?",
               by_name[f.operator].tier, records, "multi_hop")
        )

    qs.append(
        _q("Which items have been ordered?", _names(items), orders, "summary")
    )
    qs.append(
        _q("Which glaze ingredients does the studio stock?", _names(sorted(stock)), inv, "summary")
    )
    qs.append(_q("What are the studio's membership tiers?", _names(TIERS), records, "summary"))
    qs.append(
        _q("Which kilns appear in the firing records?",
           _names(sorted({f.kiln for f in world.firings})), records, "summary")
    )
    return qs


def _chart_questions(world: World, months: tuple[int, ...], sources: list[str]) -> list[dict]:
    """Visual questions answered by reading the monthly revenue chart."""
    revenue = world.monthly_revenue()
    ranked = sorted(revenue, key=lambda m: revenue[m])
    qs = [
        _q(f"According to the revenue chart, what was the revenue in {_MONTHS[m - 1]} 2025?",
           f"${revenue[m]}", sources, "visual")
        for m in months
    ]
    qs.append(
        _q("Which month had the highest revenue in the revenue chart?",
           _MONTHS[ranked[-1] - 1], sources, "visual")
    )
    qs.append(
        _q("Which month had the lowest revenue in the revenue chart?",
           _MONTHS[ranked[0] - 1], sources, "visual")
    )
    for a, b in ((months[0], months[1]), (months[2], months[3])):
        higher = a if revenue[a] > revenue[b] else b
        qs.append(
            _q(f"In the revenue chart, which month earned more, {_MONTHS[a - 1]} or "
               f"{_MONTHS[b - 1]}?", _MONTHS[higher - 1], sources, "visual")
        )
    return qs


def _pdf(world: World) -> list[dict]:
    qs: list[dict] = []
    catalogue, report = ["glaze-catalogue"], ["annual-report"]
    for g in world.glazes[:4]:
        qs.append(_q(f"What colour is the {g.name} glaze?", g.colour, catalogue, "lookup"))
    for g in world.glazes[4:8]:
        qs.append(
            _q(f"Which cone does the {g.name} glaze fire to?", f"cone {g.cone}", catalogue,
               "lookup")
        )
    for g in world.glazes[8:12]:
        ingredient, percent = g.ingredients[0]
        qs.append(
            _q(f"What percentage of the {g.name} glaze recipe is {ingredient}?",
               f"{percent}%", catalogue, "lookup")
        )
    failures = [f for f in world.firings if f.failure_cause]
    qs.append(
        _q("How many firings did the studio run in 2025?", _count(len(world.firings), "firing"),
           report, "lookup")
    )
    qs.append(
        _q("How many of the studio's firings failed in 2025?", _count(len(failures), "firing"),
           report, "lookup")
    )
    for k in world.kilns[:3]:
        runs = sum(1 for f in world.firings if f.kiln == k.name)
        qs.append(
            _q(f"How many firings did the {k.name} kiln run in 2025?", _count(runs, "firing"),
               report, "lookup")
        )
    tier_counts = Counter(m.tier for m in world.members)
    qs.append(
        _q(f"How many members are on the {TIERS[2]} tier?",
           _count(tier_counts[TIERS[2]], "member"), report, "lookup")
    )

    qs += _chart_questions(world, (3, 7, 10, 12), report)

    by_name = {g.name: g for g in world.glazes}
    featured = featured_glazes(world)
    for title, name in featured.items():
        glaze = by_name[name]
        qs.append(
            _q(f"What colour is the {title} named in the annual report?", glaze.colour,
               ["annual-report", "glaze-catalogue"], "multi_hop")
        )
    for title in list(featured)[:2]:
        glaze = by_name[featured[title]]
        qs.append(
            _q(f"Which cone does the {title} named in the annual report fire to?",
               f"cone {glaze.cone}", ["annual-report", "glaze-catalogue"], "multi_hop")
        )
    ingredient, percent = by_name[featured["members' choice"]].ingredients[0]
    qs.append(
        _q(f"What percentage of the members' choice glaze named in the annual report is "
           f"{ingredient}?", f"{percent}%", ["annual-report", "glaze-catalogue"], "multi_hop")
    )
    cone, _ = most_fired_cone(world)
    qs.append(
        _q("Which glazes fire to the cone that was fired most often in 2025?",
           _names(sorted(g.name for g in world.glazes if g.cone == cone)),
           ["annual-report", "glaze-catalogue"], "multi_hop")
    )

    qs.append(
        _q("What are the recorded causes of failed firings?", _names(CAUSES), report, "summary")
    )
    qs.append(_q("What are the studio's membership tiers?", _names(TIERS), report, "summary"))
    qs.append(
        _q("Which kilns does the studio operate?",
           _names(sorted(k.name for k in world.kilns)), report, "summary")
    )
    cones = Counter(g.cone for g in world.glazes)
    common = sorted(cones, key=lambda c: (-cones[c], c))[0]
    qs.append(
        _q(f"Which glazes fire to cone {common}?",
           _names(sorted(g.name for g in world.glazes if g.cone == common)), catalogue, "summary")
    )
    return qs


def _images(world: World) -> list[dict]:
    chart, plan, scan, tiles = (
        ["revenue-by-month"], ["kiln-floorplan"], ["firing-schedule-scan"], ["glaze-test-tiles"],
    )
    qs = _chart_questions(world, (2, 5, 8, 11), chart)
    qs.append(_q("Which year does the chart title refer to?", "2025", chart, "lookup"))

    kilns = world.kilns
    for k in kilns:
        qs.append(_q(f"Which kiln is in the {k.room} room?", k.name, plan, "lookup"))
    qs.append(_q(f"What kind of kiln is the {kilns[1].name} kiln?", kilns[1].kind, plan, "lookup"))
    qs.append(
        _q(f"What is the highest cone of the {kilns[2].name} kiln?",
           f"cone {kilns[2].max_cone}", plan, "lookup")
    )
    qs.append(_q(f"Which room is directly to the right of the {kilns[0].room} room?",
                 kilns[1].room, plan, "visual"))
    qs.append(_q(f"Which room is directly below the {kilns[1].room} room?", kilns[3].room, plan,
                 "visual"))
    qs.append(_q(f"Which room is directly to the left of the {kilns[3].room} room?",
                 kilns[2].room, plan, "visual"))
    qs.append(_q("Which room is in the top-left corner of the floor plan?", kilns[0].room, plan,
                 "visual"))
    qs.append(_q("Which room is next to the entrance?", kilns[2].room, plan, "visual"))

    rows = world.firings[:12]
    for f in rows[1:3]:
        qs.append(_q(f"Which kiln was used for firing {f.id} in the schedule?", f.kiln, scan,
                     "lookup"))
    for f in rows[4:6]:
        qs.append(_q(f"Who operated firing {f.id} in the schedule?", f.operator, scan, "lookup"))
    qs.append(_q(f"On what date was firing {rows[7].id} scheduled?", rows[7].day.isoformat(),
                 scan, "lookup"))
    qs.append(_q(f"Which cone was firing {rows[9].id} scheduled for?", f"cone {rows[9].cone}",
                 scan, "lookup"))
    qs.append(_q("Which firing is listed in the last row of the schedule?", rows[-1].id, scan,
                 "visual"))
    qs.append(_q("Who operated the firing listed in the first row of the schedule?",
                 rows[0].operator, scan, "visual"))

    glazes = world.glazes
    for g in glazes[3:7]:
        qs.append(_q(f"Which cone is printed on the test tile for the {g.name} glaze?",
                     f"cone {g.cone}", tiles, "lookup"))
    for g in glazes[1::5][:2]:
        qs.append(_q(f"What colour is the test tile labelled {g.name}?", g.colour, tiles,
                     "visual"))
    qs.append(_q("Which glaze is labelled on the first test tile in the top-left corner?",
                 glazes[0].name, tiles, "visual"))
    qs.append(_q("Which glaze is labelled on the last tile in the bottom-right corner?",
                 glazes[-1].name, tiles, "visual"))
    return qs


def _mixed(world: World) -> list[dict]:
    qs: list[dict] = []
    orders, records, guide, log, report, plan = (
        ["orders"], ["studio-records"], ["membership-guide"], ["firing-log-2025"],
        ["annual-report"], ["kiln-floorplan"],
    )
    by_name = {m.name: m for m in world.members}
    kiln_room = {k.name: k.room for k in world.kilns}
    failures = [f for f in world.firings if f.failure_cause]

    for i, f in enumerate(world.firings[2::9][:4]):
        match i % 3:
            case 0:
                qs.append(_q(f"Which kiln was used for firing {f.id}?", f.kiln, log, "lookup"))
            case 1:
                qs.append(_q(f"What peak temperature did firing {f.id} reach?",
                             f"{f.peak_temp_c} °C", log, "lookup"))
            case _:
                qs.append(_q(f"Who operated firing {f.id}?", f.operator, log, "lookup"))
    for m in world.members[1:12:4]:
        qs.append(_q(f"Which membership tier does {m.name} hold?", m.tier, guide, "lookup"))
    for tier in TIERS[:2]:
        qs.append(
            _q(f"How many hours of wheel time per week does the {tier} tier include?",
               f"{TIER_WHEEL_HOURS[tier]} hours", guide, "lookup")
        )
    for o in world.orders[1::40][:2]:
        qs.append(_q(f"Which item was ordered in order {o.id}?", o.item, orders, "lookup"))
    for f in failures[:2]:
        qs.append(
            _q(f"What was the failure cause of firing {f.id}?", f.failure_cause, records,
               "lookup")
        )
    for k in world.kilns[:2]:
        qs.append(_q(f"Which room houses the {k.name} kiln?", k.room, plan, "lookup"))

    # Multi-hop: two files each.
    hottest = max(world.firings, key=lambda f: f.peak_temp_c)
    if sum(f.peak_temp_c == hottest.peak_temp_c for f in world.firings) == 1:
        qs.append(
            _q("What membership tier does the member who operated the hottest firing hold?",
               by_name[hottest.operator].tier, ["firing-log-2025", "membership-guide"],
               "multi_hop")
        )
    failed_per_kiln = Counter(f.kiln for f in failures)
    ranked = sorted(failed_per_kiln, key=lambda n: (-failed_per_kiln[n], n))
    if len(ranked) == 1 or failed_per_kiln[ranked[0]] > failed_per_kiln[ranked[1]]:
        qs.append(
            _q("In which room is the kiln with the most failed firings?", kiln_room[ranked[0]],
               ["studio-records", "kiln-floorplan"], "multi_hop")
        )
    with_mentor = [f for f in world.firings if by_name[f.operator].mentor]
    for f in with_mentor[:2]:
        qs.append(
            _q(f"Who mentors the member who operated firing {f.id}?",
               by_name[f.operator].mentor, ["firing-log-2025", "membership-guide"], "multi_hop")
        )
    for f in world.firings[3::17][:3]:
        qs.append(
            _q(f"In which room is the kiln that was used for firing {f.id}?", kiln_room[f.kiln],
               ["firing-log-2025", "kiln-floorplan"], "multi_hop")
        )
    for o in world.orders[5::37][:2]:
        qs.append(
            _q(f"What membership tier does the member who placed order {o.id} hold?",
               by_name[o.member].tier, ["orders", "membership-guide"], "multi_hop")
        )

    # Aggregates.
    revenue = world.monthly_revenue()
    for month in (4, 9):
        qs.append(
            _q(f"What was the total revenue from orders in {_MONTHS[month - 1]} 2025?",
               f"${revenue[month]}", orders, "aggregate")
        )
    for month, item in ((3, "Mug"), (6, "Bowl")):
        qty = sum(o.quantity for o in world.orders if o.day.month == month and o.item == item)
        qs.append(
            _q(f"What was the total quantity of {item} ordered in {_MONTHS[month - 1]} 2025?",
               _count(qty, "unit"), orders, "aggregate")
        )
    for kiln in ranked[:2]:
        qs.append(
            _q(f"How many failed firings were there in the {kiln} kiln?",
               _count(failed_per_kiln[kiln], "firing"), records, "aggregate")
        )
    qs.append(
        _q(f"How many members hold the {TIERS[2]} tier?",
           _count(Counter(m.tier for m in world.members)[TIERS[2]], "member"), guide, "aggregate")
    )

    # The monthly revenue the chart shows can also be summed from orders.csv here.
    qs += _chart_questions(world, (1, 6, 8, 11), [*report, *orders])[:5]

    qs.append(
        _q("What are the recorded causes of failed firings?", _names(CAUSES), report, "summary")
    )
    qs.append(_q("What are the studio's membership tiers?", _names(TIERS), guide, "summary"))
    qs.append(
        _q("Which kilns are shown on the kiln floor plan?",
           _names(sorted(k.name for k in world.kilns)), plan, "summary")
    )
    return qs


def questions_for(world: World, dataset: str) -> list[dict]:
    builders = {
        "markdown": _markdown, "text": _text, "tables": _tables,
        "pdf": _pdf, "images": _images, "mixed": _mixed,
    }
    if dataset not in builders:
        raise ValueError(f"unknown dataset {dataset!r}")
    return builders[dataset](world)
