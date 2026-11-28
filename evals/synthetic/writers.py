"""Render a `World` into markdown, plain-text and table files."""

import csv
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook

from evals.synthetic.world import (
    CAUSE_RULES,
    CAUSES,
    TIER_FEE,
    TIER_SHELF,
    TIER_WHEEL_HOURS,
    TIERS,
    World,
)


def ingredient_stock(world: World) -> dict[str, tuple[int, int]]:
    """Per ingredient: (glazes using it, stock in kg). Stock is 2 kg per recipe percent point."""
    usage: dict[str, list[int]] = {}
    for glaze in world.glazes:
        for ingredient, percent in glaze.ingredients:
            usage.setdefault(ingredient, []).append(percent)
    return {name: (len(p), 2 * sum(p)) for name, p in sorted(usage.items())}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def write_glaze_handbook(world: World, out: Path) -> None:
    glaze_lines = ["# Glaze Handbook", ""]
    for glaze in world.glazes:
        recipe = ", ".join(f"{percent}% {name}" for name, percent in glaze.ingredients)
        glaze_lines += [
            f"## {glaze.name}",
            "",
            f"{glaze.name} fires to cone {glaze.cone}.",
            f"Its colour is {glaze.colour}.",
            f"Recipe: {recipe}.",
            "",
        ]
    _write(out / "glaze-handbook.md", "\n".join(glaze_lines))


def write_kiln_manual(world: World, out: Path) -> None:
    kiln_lines = ["# Kiln Manual", ""]
    for kiln in world.kilns:
        kiln_lines += [
            f"## {kiln.name}",
            "",
            f"- Kind: {kiln.kind}",
            f"- Maximum temperature: {kiln.max_temp_c} °C",
            f"- Highest cone: cone {kiln.max_cone}",
            f"- Capacity: {kiln.capacity_litres} litres",
            f"- Room: {kiln.room}",
            "",
        ]
    _write(out / "kiln-manual.md", "\n".join(kiln_lines))


def write_membership_guide(world: World, out: Path) -> None:
    member_lines = ["# Membership Guide", "", "## Tiers", ""]
    for tier in TIERS:
        member_lines += [
            f"### {tier}",
            "",
            f"The {tier} tier includes {TIER_WHEEL_HOURS[tier]} hours of wheel time per week "
            f"and {TIER_SHELF[tier]}.",
            f"Fee: ${TIER_FEE[tier]} per month.",
            "",
        ]
    member_lines += ["## Members", ""]
    for member in world.members:
        mentor = f"mentor {member.mentor}" if member.mentor else "no mentor"
        member_lines.append(f"- {member.name}: tier {member.tier}, {mentor}")
    member_lines.append("")
    _write(out / "membership-guide.md", "\n".join(member_lines))


def write_safety_policy(world: World, out: Path) -> None:
    safety = ["# Safety Policy", "", "Failed firings have five recorded causes.", ""]
    for cause in CAUSES:
        safety += [f"## {cause.capitalize()}", "", f"Prevention rule: {CAUSE_RULES[cause]}", ""]
    _write(out / "safety-policy.md", "\n".join(safety))


def write_markdown(world: World, out: Path) -> None:
    write_glaze_handbook(world, out)
    write_kiln_manual(world, out)
    write_membership_guide(world, out)
    write_safety_policy(world, out)


def write_firing_log(world: World, out: Path) -> None:
    log = []
    for f in world.firings:
        log.append(
            f"Firing {f.id} took place on {f.day.isoformat()}. {f.operator} loaded the "
            f"{f.kiln} kiln and fired it to cone {f.cone}, reaching a peak temperature of "
            f"{f.peak_temp_c} °C over {f.hours} hours."
        )
    _write(out / "firing-log-2025.txt", "\n\n".join(log) + "\n")


def write_studio_notes(world: World, out: Path) -> None:
    notes = []
    for m in world.members:
        mentoring = (
            f"{m.name} is mentored by {m.mentor}." if m.mentor else f"{m.name} has no mentor."
        )
        notes.append(
            f"At the committee meeting we welcomed {m.name}, who joined the studio on "
            f"{m.joined.isoformat()}. {mentoring}"
        )
    _write(out / "studio-notes.txt", "\n\n".join(notes) + "\n")


def write_incident_reports(world: World, out: Path) -> None:
    reports = []
    for f in world.firings:
        if f.failure_cause:
            reports.append(
                f"Incident report for firing {f.id}. The load was written off. The "
                f"investigation found that the cause of the failure was {f.failure_cause}."
            )
    _write(out / "incident-reports.txt", "\n\n".join(reports) + "\n")


def write_text(world: World, out: Path) -> None:
    write_firing_log(world, out)
    write_studio_notes(world, out)
    write_incident_reports(world, out)


def _write_delimited(path: Path, header: list[str], rows: list[list], delimiter: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter=delimiter, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_orders_csv(world: World, out: Path) -> None:
    _write_delimited(
        out / "orders.csv",
        ["id", "date", "member", "item", "quantity", "unit_price"],
        [
            [o.id, o.day.isoformat(), o.member, o.item, o.quantity, o.unit_price]
            for o in world.orders
        ],
        ",",
    )


def write_inventory_tsv(world: World, out: Path) -> None:
    _write_delimited(
        out / "inventory.tsv",
        ["ingredient", "glazes_using", "stock_kg"],
        [[name, glazes, kg] for name, (glazes, kg) in ingredient_stock(world).items()],
        "\t",
    )


def write_studio_records(world: World, out: Path) -> None:
    workbook = Workbook()
    fixed = datetime(2025, 1, 1)
    workbook.properties.created = fixed
    workbook.properties.modified = fixed
    firings = workbook.active
    firings.title = "Firings"
    firings.append(
        ["id", "date", "kiln", "cone", "peak_temp_c", "hours", "operator", "outcome",
         "failure_cause"]
    )
    for f in world.firings:
        firings.append(
            [f.id, f.day.isoformat(), f.kiln, f.cone, f.peak_temp_c, f.hours, f.operator,
             f.outcome, f.failure_cause]
        )
    members = workbook.create_sheet("Members")
    members.append(["name", "joined", "tier", "mentor"])
    for m in world.members:
        members.append([m.name, m.joined.isoformat(), m.tier, m.mentor])
    out.mkdir(parents=True, exist_ok=True)
    workbook.save(out / "studio-records.xlsx")


def write_tables(world: World, out: Path) -> None:
    write_orders_csv(world, out)
    write_inventory_tsv(world, out)
    write_studio_records(world, out)
