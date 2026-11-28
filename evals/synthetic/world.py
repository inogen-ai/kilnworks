"""An invented, seeded body of facts about a pottery studio.

Every value comes from `random.Random(seed)`; nothing reads the clock, so the same
seed always yields the same `World`.
"""

import random
from dataclasses import dataclass
from datetime import date, timedelta

# Approximate peak temperature (deg C) of each pyrometric cone used by the studio.
CONE_TEMP: dict[int, int] = {3: 1145, 5: 1186, 6: 1222, 8: 1263, 9: 1280, 10: 1305}
CAUSES: tuple[str, ...] = (
    "thermal shock",
    "glaze running",
    "steam burst",
    "sitter fault",
    "overloaded shelves",
)
CAUSE_RULES: dict[str, str] = {
    "thermal shock": "Never open a kiln above 200 degrees until the cooling log is signed.",
    "glaze running": "Keep every glaze at least 3 mm clear of the foot of a pot.",
    "steam burst": "Dry every piece for at least 7 days before it enters a bisque firing.",
    "sitter fault": "Test the kiln sitter with a witness cone before each firing.",
    "overloaded shelves": "Leave 25 mm of air around every piece on a shelf.",
}
TIERS: tuple[str, ...] = ("Casual", "Regular", "Resident")
TIER_WHEEL_HOURS: dict[str, int] = {"Casual": 4, "Regular": 8, "Resident": 12}
TIER_FEE: dict[str, int] = {"Casual": 45, "Regular": 80, "Resident": 120}
TIER_SHELF: dict[str, str] = {
    "Casual": "a shared shelf",
    "Regular": "a personal shelf",
    "Resident": "a lockable shelf and a studio key",
}
ITEMS: dict[str, int] = {
    "Mug": 18,
    "Bowl": 24,
    "Plate": 28,
    "Vase": 45,
    "Teapot": 52,
    "Planter": 32,
    "Jug": 36,
    "Tile set": 40,
}

_ADJECTIVES = (
    "Ember", "Hollow", "Frost", "Amber", "Velvet", "Slate",
    "Copper", "Tidal", "Drift", "Ochre", "Willow", "Gilded",
)
_NOUNS = (
    "Lichen", "Harbour", "Meadow", "Cinder", "Orchard", "Basalt",
    "Fennel", "Lagoon", "Thistle", "Quarry", "Marsh", "Heron",
)
_COLOURS = (
    "moss green", "oxblood red", "pale blue", "honey yellow", "charcoal grey", "cream white",
    "teal", "rust orange", "lavender", "midnight blue", "sage", "plum",
    "ivory", "burnt sienna",
)
_INGREDIENTS = (
    "Feldspar", "Silica", "Whiting", "Kaolin", "Dolomite",
    "Talc", "Zinc Oxide", "Bentonite", "Iron Oxide", "Ball Clay",
)
_KILN_NAMES = ("Hearth", "Marrow", "Cinder", "Tallow", "Bellows", "Ashpit", "Furrow", "Larder")
_KILN_KINDS = ("electric", "gas", "raku", "wood")
_ROOMS = ("Annex", "Back Barn", "Cellar Room", "North Shed", "Glass Porch", "Loft", "Yard", "Foyer")
_KILN_TEMP_RANGES = ((1150, 1190), (1190, 1240), (1240, 1290), (1320, 1360))
_FIRST_NAMES = (
    "Maren", "Tobias", "Ilsa", "Corwin", "Petra", "Joss", "Linnea", "Dov", "Odile", "Rasmus",
    "Wren", "Anselm", "Thessaly", "Bram", "Calla", "Edda", "Fenn", "Gideon", "Hana", "Idris",
    "Juno", "Kestrel", "Lorcan", "Mirabel",
)
_LAST_NAMES = (
    "Ashgrove", "Pennick", "Vandeleur", "Thornby", "Quillfeather", "Marrow", "Lindqvist",
    "Okonkwo", "Brightwater", "Halloran", "Sundqvist", "Tremaine", "Wetherby", "Yarrow",
    "Zeller", "Castellan", "Dunmore", "Eastwick", "Fairbairn", "Gallowglass", "Harcourt",
    "Ingleby", "Jessamy", "Kettering",
)


@dataclass(frozen=True)
class Glaze:
    name: str
    cone: int
    colour: str
    ingredients: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Kiln:
    name: str
    kind: str
    max_temp_c: int
    capacity_litres: int
    room: str

    @property
    def max_cone(self) -> int:
        """The highest cone this kiln's maximum temperature reaches."""
        return max(cone for cone, temp in CONE_TEMP.items() if temp <= self.max_temp_c)


@dataclass(frozen=True)
class Member:
    name: str
    joined: date
    tier: str
    mentor: str | None


@dataclass(frozen=True)
class Firing:
    id: str
    day: date
    kiln: str
    cone: int
    peak_temp_c: int
    hours: int
    operator: str
    outcome: str
    failure_cause: str | None


@dataclass(frozen=True)
class Order:
    id: str
    day: date
    member: str
    item: str
    quantity: int
    unit_price: int


@dataclass(frozen=True)
class World:
    glazes: tuple[Glaze, ...]
    kilns: tuple[Kiln, ...]
    members: tuple[Member, ...]
    firings: tuple[Firing, ...]
    orders: tuple[Order, ...]

    def monthly_revenue(self) -> dict[int, int]:
        totals = dict.fromkeys(range(1, 13), 0)
        for order in self.orders:
            totals[order.day.month] += order.quantity * order.unit_price
        return totals


def _build_glazes(rng: random.Random) -> tuple[Glaze, ...]:
    adjectives = rng.sample(_ADJECTIVES, 12)
    nouns = rng.sample(_NOUNS, 12)
    colours = rng.sample(_COLOURS, 12)
    glazes = []
    for adjective, noun, colour in zip(adjectives, nouns, colours, strict=True):
        ingredients = rng.sample(_INGREDIENTS, 4)
        # Four multiples of 5 that sum to 100, each at least 10.
        cuts = sorted(rng.sample(range(2, 20), 3))
        parts = [cuts[0], cuts[1] - cuts[0], cuts[2] - cuts[1], 20 - cuts[2]]
        percentages = [part * 5 for part in parts]
        glazes.append(
            Glaze(
                name=f"{adjective} {noun}",
                cone=rng.choice(sorted(CONE_TEMP)),
                colour=colour,
                ingredients=tuple(zip(ingredients, percentages, strict=True)),
            )
        )
    return tuple(glazes)


def _build_kilns(rng: random.Random) -> tuple[Kiln, ...]:
    names = rng.sample(_KILN_NAMES, 4)
    kinds = rng.sample(_KILN_KINDS, 4)
    rooms = rng.sample(_ROOMS, 4)
    capacities = rng.sample(range(10, 61), 4)
    kilns = []
    for i in range(4):
        low, high = _KILN_TEMP_RANGES[i]
        kilns.append(
            Kiln(
                name=names[i],
                kind=kinds[i],
                max_temp_c=rng.randrange(low, high, 5),
                capacity_litres=capacities[i] * 10,
                room=rooms[i],
            )
        )
    return tuple(kilns)


def _build_members(rng: random.Random) -> tuple[Member, ...]:
    firsts = rng.sample(_FIRST_NAMES, 20)
    lasts = rng.sample(_LAST_NAMES, 20)
    tiers = [TIERS[i % 3] for i in range(20)]
    rng.shuffle(tiers)
    start = date(2019, 1, 1)
    joined = [start + timedelta(days=rng.randint(0, 2350)) for _ in range(20)]
    names = [f"{first} {last}" for first, last in zip(firsts, lasts, strict=True)]
    people = sorted(
        zip(names, joined, tiers, strict=True),
        key=lambda p: (p[1], p[0]),
    )
    members: list[Member] = []
    for i, (name, day, tier) in enumerate(people):
        mentor = None
        if i >= 3 and rng.random() < 0.8:
            mentor = members[rng.randrange(i)].name
        members.append(Member(name=name, joined=day, tier=tier, mentor=mentor))
    return tuple(members)


def _build_firings(
    rng: random.Random, kilns: tuple[Kiln, ...], members: tuple[Member, ...]
) -> tuple[Firing, ...]:
    raw = []
    for index in range(60):
        day = date(2025, 1, 1) + timedelta(days=rng.randint(0, 364))
        cone = rng.choice(sorted(CONE_TEMP))
        eligible = [k for k in kilns if k.max_cone >= cone]
        kiln = rng.choice(eligible)
        peak = min(CONE_TEMP[cone] + rng.randint(-8, 8), kiln.max_temp_c)
        operator = rng.choice([m for m in members if m.joined <= day])
        raw.append((day, index, kiln.name, cone, peak, rng.randint(6, 16), operator.name))
    raw.sort()
    failed = sorted(rng.sample(range(60), 12))
    causes = list(CAUSES) + [rng.choice(CAUSES) for _ in range(7)]
    rng.shuffle(causes)
    cause_at = dict(zip(failed, causes, strict=True))
    firings = []
    for position, (day, _, kiln_name, cone, peak, hours, operator) in enumerate(raw):
        cause = cause_at.get(position)
        firings.append(
            Firing(
                id=f"F-{position + 1:03d}",
                day=day,
                kiln=kiln_name,
                cone=cone,
                peak_temp_c=peak,
                hours=hours,
                operator=operator,
                outcome="failed" if cause else "success",
                failure_cause=cause,
            )
        )
    return tuple(firings)


def _build_orders(rng: random.Random, members: tuple[Member, ...]) -> tuple[Order, ...]:
    item_names = sorted(ITEMS)
    raw = []
    for index in range(120):
        month = index % 12 + 1
        day = date(2025, month, rng.randint(1, 28))
        member = rng.choice([m for m in members if m.joined <= day])
        item = rng.choice(item_names)
        price = ITEMS[item] + rng.randint(-3, 3)
        raw.append([day, index, member.name, item, rng.randint(1, 8), price])
    # Nudge quantities until the twelve monthly totals are distinct four-digit numbers.
    seen: set[int] = set()
    for month in range(1, 13):
        in_month = [r for r in raw if r[0].month == month]

        def total(rows: list[list]) -> int:
            return sum(r[4] * r[5] for r in rows)

        step = 0
        while total(in_month) < 1000 or total(in_month) in seen:
            in_month[step % len(in_month)][4] += 1
            step += 1
        seen.add(total(in_month))
    raw.sort(key=lambda r: (r[0], r[1]))
    return tuple(
        Order(
            id=f"O-{position + 1:03d}", day=r[0], member=r[2], item=r[3],
            quantity=r[4], unit_price=r[5],
        )
        for position, r in enumerate(raw)
    )


def build_world(seed: int = 7) -> World:
    rng = random.Random(seed)
    glazes = _build_glazes(rng)
    kilns = _build_kilns(rng)
    members = _build_members(rng)
    firings = _build_firings(rng, kilns, members)
    orders = _build_orders(rng, members)
    return World(glazes=glazes, kilns=kilns, members=members, firings=firings, orders=orders)
