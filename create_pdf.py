"""Generate hostel_handbook_scanned.pdf as a 3-page image-only (scanned) PDF."""

import io
from pathlib import Path
import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont


PAGES = [
    {
        "header": "GREENFIELD COLLEGE | Hostel Handbook 2026-27",
        "footer": "Greenfield College Hostel Administration",
        "page_num": "Page 1 of 3",
        "body": [
            ("heading", "Section 1: Rooms and Timings"),
            (
                "para",
                "Hostel gates close at 10:30 pm on weekdays and at 11:30 pm on Saturdays and Sundays. "
                "Students returning after closing time must sign the late-entry register at the security desk.",
            ),
            (
                "para",
                "Each room is shared by two students. Room changes are allowed only once per semester, "
                "through a request to the hostel warden. Guests may visit only in the common lounge, "
                "between 4 pm and 8 pm. Guests are not allowed inside student rooms at any time.",
            ),
        ],
    },
    {
        "header": "GREENFIELD COLLEGE | Hostel Handbook 2026-27",
        "footer": "Greenfield College Hostel Administration",
        "page_num": "Page 2 of 3",
        "body": [
            ("heading", "Section 2: Mess and Meals"),
            (
                "para",
                "Breakfast is served from 7:30 am to 9:30 am, lunch from 12:30 pm to 2:30 pm, "
                "and dinner from 7:30 pm to 9:30 pm. Students must carry their hostel ID card "
                "to enter the dining hall.",
            ),
            (
                "para",
                "Students going home or on leave for 5 or more consecutive days may apply for a "
                "mess rebate at the mess office at least 48 hours in advance. Approved rebates "
                "refund the daily meal charge for each full day of absence.",
            ),
            (
                "para",
                "Packed meals for early morning field trips or exams can be requested at the "
                "mess counter before 6:00 pm the previous evening.",
            ),
        ],
    },
    {
        "header": "GREENFIELD COLLEGE | Hostel Handbook 2026-27",
        "footer": "Greenfield College Hostel Administration",
        "page_num": "Page 3 of 3",
        "body": [
            ("heading", "Section 3: Rules and Safety"),
            (
                "para",
                "Electric kettles, heaters and induction cooktops are not allowed in rooms. "
                "They will be confiscated and a fine of Rs 1,000 will be charged.",
            ),
            (
                "para",
                "Quiet hours are observed from 11:00 pm to 6:00 am daily. Playing loud music or "
                "causing disturbance during quiet hours will result in a warning and repeated "
                "violations may lead to disciplinary action.",
            ),
            (
                "para",
                "For medical emergencies, contact the campus health center at extension 400 or "
                "the resident warden on duty. First-aid kits are available at the security desk "
                "on the ground floor.",
            ),
        ],
    },
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def build_scanned_pdf(output_path: Path) -> None:
    # A4 at 200 DPI -> crisp OCR at 300 DPI extraction
    width, height = 1654, 2339
    margin_x = 140
    max_text_width = width - 2 * margin_x

    font_header = _load_font(30, bold=True)
    font_heading = _load_font(42, bold=True)
    font_body = _load_font(34, bold=False)
    font_footer = _load_font(28, bold=False)

    doc = fitz.open()

    for page_data in PAGES:
        img = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(img)

        # Header
        draw.text((margin_x, 100), page_data["header"], fill=(40, 40, 40), font=font_header)
        draw.line((margin_x, 155, width - margin_x, 155), fill=(180, 180, 180), width=2)

        y = 220
        for kind, text in page_data["body"]:
            if kind == "heading":
                draw.text((margin_x, y), text, fill=(15, 15, 15), font=font_heading)
                y += 85
            else:
                lines = _wrap_text(draw, text, font_body, max_text_width)
                for line in lines:
                    draw.text((margin_x, y), line, fill=(20, 20, 20), font=font_body)
                    y += 52
                y += 45

        # Footer & page number
        draw.line((margin_x, height - 170, width - margin_x, height - 170), fill=(180, 180, 180), width=2)
        draw.text((margin_x, height - 140), page_data["footer"], fill=(90, 90, 90), font=font_footer)
        pn_bbox = draw.textbbox((0, 0), page_data["page_num"], font=font_footer)
        pn_w = pn_bbox[2] - pn_bbox[0]
        draw.text((width - margin_x - pn_w, height - 140), page_data["page_num"], fill=(90, 90, 90), font=font_footer)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        pdf_page = doc.new_page(width=595, height=842)
        pdf_page.insert_image(pdf_page.rect, stream=img_bytes)

    doc.save(output_path)
    doc.close()
    print(f"Created scanned PDF: {output_path}")


if __name__ == "__main__":
    build_scanned_pdf(Path(__file__).parent / "hostel_handbook_scanned.pdf")
