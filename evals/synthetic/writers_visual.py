"""Render a `World` into PDF, image and mixed datasets.

Everything here is reproducible: reportlab runs with `invariant=1`, images are drawn
with Pillow's bundled font, and the scan's noise comes from `random.Random(seed)`.
"""

import io
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.platypus import Image as PdfImage

from evals.synthetic.world import CAUSES, TIER_FEE, TIERS, World
from evals.synthetic.writers import (
    write_firing_log,
    write_membership_guide,
    write_orders_csv,
    write_studio_records,
)

MONTH_ABBREVIATIONS = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)
GLAZE_RGB: dict[str, tuple[int, int, int]] = {
    "moss green": (107, 127, 58),
    "oxblood red": (94, 26, 31),
    "pale blue": (169, 204, 227),
    "honey yellow": (224, 165, 38),
    "charcoal grey": (54, 69, 79),
    "cream white": (245, 235, 208),
    "teal": (20, 134, 127),
    "rust orange": (200, 90, 20),
    "lavender": (180, 151, 214),
    "midnight blue": (25, 25, 112),
    "sage": (156, 175, 136),
    "plum": (109, 47, 93),
    "ivory": (255, 255, 240),
    "burnt sienna": (120, 60, 40),
}
SCAN_ROWS = 12
SCAN_ANGLE = 1.5
PAPER = (246, 245, 240)
INK = (24, 24, 28)


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def _centred(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, font, fill=INK) -> None:
    width = draw.textlength(text, font=font)
    draw.text((x - width / 2, y), text, font=font, fill=fill)


def _save_png(image: Image.Image, buffer: io.BytesIO) -> None:
    image.convert("RGB").save(buffer, format="PNG", compress_level=9)


def _write_png(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    _save_png(image, buffer)
    path.write_bytes(buffer.getvalue())


def revenue_chart(world: World) -> Image.Image:
    """A bar chart of monthly revenue, one bar per month, each labelled with its value."""
    width, height = 1400, 820
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Studio revenue by month, 2025", font=_font(40), fill=INK)
    draw.text(
        (60, 94), "Total order revenue per month, in US dollars", font=_font(26), fill=(70, 70, 80)
    )
    revenue = world.monthly_revenue()
    left, right, baseline, tallest = 90, 50, 710, 470
    slot = (width - left - right) / 12
    peak = max(revenue.values())
    value_font, month_font = _font(26), _font(26)
    for month in range(1, 13):
        centre = left + slot * (month - 0.5)
        top = baseline - tallest * revenue[month] / peak
        draw.rectangle(
            (centre - 36, top, centre + 36, baseline), fill=(42, 111, 151), outline=INK, width=2
        )
        _centred(draw, centre, top - 38, f"${revenue[month]}", value_font)
        _centred(draw, centre, baseline + 18, MONTH_ABBREVIATIONS[month - 1], month_font)
    draw.line((left - 10, baseline, width - right + 10, baseline), fill=INK, width=3)
    return image


def kiln_floorplan(world: World) -> Image.Image:
    """Four rooms in a 2x2 grid, each labelled with the kiln it holds."""
    image = Image.new("RGB", (1400, 900), "white")
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Kiln floor plan", font=_font(40), fill=INK)
    room_w, room_h, left, top = 620, 300, 80, 130
    for index, kiln in enumerate(world.kilns):
        x = left + (index % 2) * room_w
        y = top + (index // 2) * room_h
        draw.rectangle((x, y, x + room_w, y + room_h), fill=(250, 248, 240), outline=INK, width=5)
        draw.text((x + 24, y + 18), kiln.room, font=_font(36), fill=INK)
        box = (x + 110, y + 105, x + room_w - 110, y + room_h - 40)
        draw.rectangle(box, fill=(226, 200, 170), outline=INK, width=3)
        centre = (box[0] + box[2]) / 2
        _centred(draw, centre, box[1] + 22, f"{kiln.name} kiln", _font(32))
        _centred(draw, centre, box[1] + 70, f"{kiln.kind}, max cone {kiln.max_cone}", _font(26))
    bottom = top + 2 * room_h
    draw.rectangle((left + 60, bottom - 3, left + 260, bottom + 3), fill="white")
    draw.text((left + 60, bottom + 24), "Entrance", font=_font(30), fill=INK)
    return image


def _schedule_rows(world: World) -> list[tuple[str, ...]]:
    return [
        (f.id, f.day.isoformat(), f.kiln, f"Cone {f.cone}", f.operator)
        for f in world.firings[:SCAN_ROWS]
    ]


def firing_schedule_scan(world: World, seed: int = 7) -> Image.Image:
    """A firing schedule table drawn flat, then rotated, noised and blurred like a scan."""
    width, row_h = 1400, 50
    height = 130 + (SCAN_ROWS + 1) * row_h + 40
    flat = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(flat)
    draw.text((60, 36), "Firing schedule", font=_font(40), fill=INK)
    columns = (60, 220, 470, 680, 880)
    header = ("Firing", "Date", "Kiln", "Cone", "Operator")
    font = _font(28)
    y = 120
    for row in (header, *_schedule_rows(world)):
        for x, cell in zip(columns, row, strict=True):
            draw.text((x, y + 8), cell, font=font, fill=INK)
        y += row_h
        draw.line((50, y, width - 50, y), fill=(90, 90, 90), width=2 if row is header else 1)
    rotated = flat.rotate(
        SCAN_ANGLE, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(205, 205, 200)
    )
    rng = random.Random(seed)
    levels = bytes(205 + value * 50 // 255 for value in range(256))
    noise = Image.frombytes("L", rotated.size, rng.randbytes(rotated.width * rotated.height))
    noise = noise.point(levels).convert("RGB")
    return ImageChops.multiply(rotated, noise).filter(ImageFilter.GaussianBlur(0.7))


def glaze_test_tiles(world: World) -> Image.Image:
    """Twelve colour swatches, each labelled with the glaze name and cone."""
    image = Image.new("RGB", (1400, 1000), "white")
    draw = ImageDraw.Draw(image)
    draw.text((60, 36), "Glaze test tiles", font=_font(40), fill=INK)
    cell_w, cell_h, left, top = 320, 280, 60, 120
    for index, glaze in enumerate(world.glazes):
        x = left + (index % 4) * cell_w
        y = top + (index // 4) * cell_h
        draw.rounded_rectangle(
            (x, y, x + 260, y + 160), radius=14, fill=GLAZE_RGB[glaze.colour], outline=INK, width=3
        )
        draw.text((x, y + 176), glaze.name, font=_font(28), fill=INK)
        draw.text((x, y + 214), f"Cone {glaze.cone}", font=_font(24), fill=(70, 70, 80))
    return image


def write_images(world: World, out: Path) -> None:
    _write_png(revenue_chart(world), out / "revenue-by-month.png")
    write_kiln_floorplan(world, out)
    _write_png(firing_schedule_scan(world), out / "firing-schedule-scan.png")
    _write_png(glaze_test_tiles(world), out / "glaze-test-tiles.png")


def write_kiln_floorplan(world: World, out: Path) -> None:
    _write_png(kiln_floorplan(world), out / "kiln-floorplan.png")


# --- PDFs -----------------------------------------------------------------------------

_STYLES = getSampleStyleSheet()
_BODY = ParagraphStyle("Body", parent=_STYLES["BodyText"], fontSize=12, leading=18, spaceAfter=10)
_CELL = ParagraphStyle("Cell", parent=_BODY, fontSize=11, leading=15, spaceAfter=0)
_HEADING = _STYLES["Heading1"]


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def featured_glazes(world: World) -> dict[str, str]:
    """The three glazes the annual report names, keyed by the title the report gives them."""
    return {
        "glaze of the year": world.glazes[0].name,
        "members' choice": world.glazes[1].name,
        "newcomers' pick": world.glazes[2].name,
    }


def most_fired_cone(world: World) -> tuple[int, int]:
    """The cone fired most often in 2025 (lowest on a tie) and how many firings used it."""
    counts = Counter(f.cone for f in world.firings)
    cone = sorted(counts, key=lambda c: (-counts[c], c))[0]
    return cone, counts[cone]


def _document(path: Path, title: str) -> SimpleDocTemplate:
    path.parent.mkdir(parents=True, exist_ok=True)
    return SimpleDocTemplate(
        str(path), pagesize=A4, invariant=1, title=title, author="Kilnworks synthetic world",
        leftMargin=22 * mm, rightMargin=22 * mm, topMargin=22 * mm, bottomMargin=22 * mm,
    )


def _page(heading: str, *paragraphs: str) -> list:
    flow: list = [Paragraph(heading, _HEADING), Spacer(1, 6 * mm)]
    flow += [Paragraph(text, _BODY) for text in paragraphs]
    return flow


def _report_story(world: World) -> list:
    failed = [f for f in world.firings if f.outcome == "failed"]
    cone, cone_count = most_fired_cone(world)
    story: list = []

    def section(*page: list) -> None:
        if story:
            story.append(PageBreak())
        for part in page:
            story.extend(part)

    section(
        _page(
            "Annual Report 2025",
            "This report reviews the year at the studio: its kilns, its firings, its "
            "members and the glazes the committee singled out. It is written for members "
            "and for the volunteers who keep the kilns running.",
            "Every kiln is described on its own page. Later pages cover failed firings, "
            "membership, mentoring, the featured glazes and the studio's revenue.",
        )
    )
    section(
        _page(
            "The year in firings",
            f"The studio ran {len(world.firings)} firings in 2025. In all, "
            f"{_plural(len(failed), 'firing')} failed, and the other "
            f"{len(world.firings) - len(failed)} came out of the kiln as planned.",
            f"The most frequently fired cone was cone {cone}, used for "
            f"{_plural(cone_count, 'firing')}.",
            "Firings are logged by the operator on duty, with the kiln, the cone and the "
            "peak temperature recorded for each load.",
        )
    )
    for kiln in world.kilns:
        runs = [f for f in world.firings if f.kiln == kiln.name]
        lost = [f for f in runs if f.outcome == "failed"]
        cones = sorted({f.cone for f in runs})
        section(
            _page(
                f"The {kiln.name} kiln",
                f"The {kiln.name} kiln is {_article(kiln.kind)} {kiln.kind} kiln in the "
                f"{kiln.room} room. It "
                f"holds {kiln.capacity_litres} litres and reaches cone {kiln.max_cone}.",
                f"The {kiln.name} kiln ran {_plural(len(runs), 'firing')} in 2025, and "
                f"{len(lost)} of them failed.",
                "Cones fired in it this year: "
                + (", ".join(str(c) for c in cones) if cones else "none")
                + ".",
            )
        )
    section(
        _page(
            "Failed firings",
            f"Failed firings had {len(CAUSES)} recorded causes this year: "
            + ", ".join(CAUSES)
            + ".",
            "Each failure is written up in an incident report, and the safety policy "
            "gives a prevention rule for every cause.",
        )
    )
    counts = Counter(m.tier for m in world.members)
    section(
        _page(
            "Membership",
            f"The studio has {len(world.members)} members across {len(TIERS)} tiers: "
            + ", ".join(TIERS)
            + ".",
            *[
                f"There are {_plural(counts[tier], 'member')} on the {tier} tier, which costs "
                f"${TIER_FEE[tier]} per month."
                for tier in TIERS
            ],
        )
    )
    mentors = sorted({m.mentor for m in world.members if m.mentor})
    section(
        _page(
            "Mentoring",
            f"{_plural(sum(1 for m in world.members if m.mentor), 'member')} are mentored "
            "by an established member of the studio.",
            f"{_plural(len(mentors), 'member')} act as mentors. Mentors are thanked in "
            "the committee notes each spring.",
        )
    )
    section(
        _page(
            "Glazes of the year",
            *[
                f"The committee named {name} the {title}. Its full recipe is in "
                "the glaze catalogue."
                for title, name in featured_glazes(world).items()
            ],
        )
    )
    section(
        _page("Revenue", "The chart below shows the studio's revenue for each month of 2025."),
        [PdfImage(io.BytesIO(_chart_png(world)), width=160 * mm, height=160 * mm * 820 / 1400)],
    )
    section(
        _page(
            "Looking ahead",
            "Next year the committee plans to keep every kiln in service and to repeat "
            "the glaze tests that produced this year's featured glazes.",
            "Thank you to every operator, mentor and volunteer who made 2025 possible.",
        )
    )
    return story


def _chart_png(world: World) -> bytes:
    buffer = io.BytesIO()
    _save_png(revenue_chart(world), buffer)
    return buffer.getvalue()


def _write_annual_report(world: World, out: Path) -> None:
    _document(out / "annual-report.pdf", "Annual Report 2025").build(_report_story(world))


def _write_glaze_catalogue(world: World, out: Path) -> None:
    story: list = []
    for start in range(0, len(world.glazes), 2):
        if story:
            story.append(PageBreak())
        story += [Paragraph("Glaze Catalogue", _HEADING), Spacer(1, 6 * mm)]
        rows = [[Paragraph(f"<b>{h}</b>", _CELL) for h in ("Glaze", "Cone", "Colour", "Recipe")]]
        for glaze in world.glazes[start : start + 2]:
            recipe = "<br/>".join(f"{percent}% {name}" for name, percent in glaze.ingredients)
            rows.append(
                [
                    Paragraph(glaze.name, _CELL),
                    Paragraph(f"Cone {glaze.cone}", _CELL),
                    Paragraph(glaze.colour, _CELL),
                    Paragraph(recipe, _CELL),
                ]
            )
        table = Table(rows, colWidths=[40 * mm, 24 * mm, 34 * mm, 72 * mm], repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.8, colors.black),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e0d0")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 10),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ]
            )
        )
        story.append(table)
    _document(out / "glaze-catalogue.pdf", "Glaze Catalogue").build(story)


def write_pdf(world: World, out: Path) -> None:
    _write_annual_report(world, out)
    _write_glaze_catalogue(world, out)


def write_mixed(world: World, out: Path) -> None:
    write_orders_csv(world, out)
    write_studio_records(world, out)
    write_membership_guide(world, out)
    write_firing_log(world, out)
    _write_annual_report(world, out)
    write_kiln_floorplan(world, out)
