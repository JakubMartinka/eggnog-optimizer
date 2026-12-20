"""Generate printable rating cards (A4 = 2 × A5 cards) in Czech and English.

Usage:  .venv/bin/python cards/make_cards.py
Needs Google Chrome (headless) for the PDF; the HTML can also be printed from a browser.

Box positions map directly onto data/ratings.csv:
    overall      boxes 1..9  -> 1..9
    *_jar        5 boxes     -> -2, -1, 0, +1, +2 (left to right) = desired change:
                                 -2 much less, 0 keep as is, +2 much more
"""

import base64
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
LOGO = HERE.parent / "logo" / "logo.svg"
N_SAMPLES = 4

TEXT = {
    "cs": {
        "title": "Ochutnávka vaječňáku",
        "name": "Jméno", "round": "Kolo", "date": "Datum",
        "instructions": (
            "Vzorky jsou označené písmeny A–D: každý hodnoťte v řádku se stejným písmenem. "
            "Ochutnávejte v pořadí, v jakém vzorky dostanete.<br>"
            "V každé stupnici zakřížkujte <b>jedno</b> políčko."
        ),
        "overall_legend": (
            "<b>Jak hodnotit:</b> 1 = vůbec mi nechutná <span class='emo'>😖</span> · 5 = ujde, nic moc <span class='emo'>😐</span> · 9 = výborný <span class='emo'>😍</span><br>"
            "• Nebojte se nízkých ani vysokých čísel, nedávejte všem 8–9 ze slušnosti. "
            "Vzorek, který vám chutná víc, dostane <b>vyšší číslo</b>.<br>"
            "• Sladkost, alkohol, hustota, vanilka: <b>jak byste tento vzorek upravili podle své chuti?</b> "
            "Neporovnávejte s ostatními vzorky. Tučné políčko = nic neměnit."
        ),
        "sample": "Vzorek",
        "overall": "<span class='emo'>⭐</span> Jak vám chutná?",
        "jar": [("<span class='emo'>🍬</span> Sladkost", "méně", "víc"), ("<span class='emo'>🥃</span> Alkohol", "slabší", "silnější"), ("<span class='emo'>🥛</span> Hustota", "řidší", "hustší"),
                ("<span class='emo'>🌼</span> Vanilka", "méně", "víc")],
        "just_right": "neměnit",
        "comment": "Poznámka",
    },
    "en": {
        "title": "Eggnog tasting",
        "name": "Name", "round": "Round", "date": "Date",
        "instructions": (
            "Samples are labelled A–D: rate each one in the row with the same letter. "
            "Taste them in the order you receive them.<br>"
            "Tick <b>one</b> box on every scale."
        ),
        "overall_legend": (
            "<b>How to rate:</b> 1 = I really dislike it <span class='emo'>😖</span> · 5 = OK, so-so <span class='emo'>😐</span> · 9 = excellent <span class='emo'>😍</span><br>"
            "• Don't be afraid of low or high numbers; don't give everything 8–9 to be polite. "
            "The sample you like more gets the <b>higher number</b>.<br>"
            "• Sweetness, alcohol, thickness, vanilla: <b>how would you change this sample to your taste?</b> "
            "Don't compare with the other samples. Bold box = keep as is."
        ),
        "sample": "Sample",
        "overall": "<span class='emo'>⭐</span> How much do you like it?",
        "jar": [("<span class='emo'>🍬</span> Sweetness", "less", "more"), ("<span class='emo'>🥃</span> Alcohol", "weaker", "stronger"), ("<span class='emo'>🥛</span> Thickness", "thinner", "thicker"),
                ("<span class='emo'>🌼</span> Vanilla", "less", "more")],
        "just_right": "keep",
        "comment": "Comment",
    },
}

CSS = """
@page { size: A4 portrait; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif, "Noto Color Emoji"; color: #3D3929;
       -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.sheet { width: 210mm; height: 297mm; page-break-after: always; }
.sheet:last-child { page-break-after: auto; }
.card { width: 210mm; height: 148.5mm; padding: 8mm 10mm 5mm; display: flex; flex-direction: column; }
.card + .card { border-top: 0.3mm dashed #999; position: relative; }
.card + .card::before { content: "✂"; position: absolute; top: -2.6mm; left: 4mm; font-size: 4mm; color: #999; background: #fff; }
header { display: flex; align-items: center; justify-content: space-between; gap: 3mm; border-bottom: 0.7mm solid #F2B33D; padding-bottom: 2.5mm; }
h1 { font-size: 4.1mm; margin: 0; white-space: nowrap; display: flex; align-items: center; gap: 2mm; }
h1 img { height: 9mm; }
h1 .t span { font-weight: normal; color: #666; font-size: 3.4mm; }
.fields { display: flex; gap: 2mm; font-size: 3mm; white-space: nowrap; }
.field { display: inline-block; border-bottom: 0.3mm solid #3D3929; min-width: 14mm; height: 4.5mm; vertical-align: bottom; }
.field.wide { min-width: 40mm; }
.field.date { min-width: 22mm; }
.instr { font-size: 2.75mm; color: #333; margin: 3.5mm 0 3mm; line-height: 1.6; }
.legend { font-size: 2.75mm; color: #3D3929; margin-bottom: 5mm; line-height: 1.6; background: #FFF6E0; border-left: 0.8mm solid #D97757; border-radius: 0 1.5mm 1.5mm 0; padding: 2mm 3mm; }
table { border-collapse: collapse; width: 100%; }
th { font-size: 2.7mm; font-weight: bold; text-align: center; padding: 0 0 2mm; vertical-align: bottom; }
th .ends { display: grid; grid-template-columns: repeat(5, 4.6mm); column-gap: 1mm; width: calc(5 * 4.6mm + 4 * 1mm);
           margin: 0.4mm auto 0; font-weight: normal; color: #666; font-size: 1.9mm; white-space: nowrap; }
th .ends > * { justify-self: center; }
th .ends span:first-child { grid-column: 1; }
th .ends i { grid-column: 3; }
th .ends span:last-child { grid-column: 5; }
th .ends i { font-style: normal; color: #3D3929; }
th.overall-nums { font-weight: normal; }
.nums { display: flex; justify-content: center; gap: 1mm; font-size: 2.6mm; color: #666; }
.nums span { width: 4.6mm; text-align: center; }
td { padding: 2.2mm 0 0.6mm; text-align: center; vertical-align: middle; }
tr.sample td { border-top: 0.4mm solid #E8DCC4; }
.boxes { display: inline-flex; gap: 1mm; }
.box { width: 4.6mm; height: 4.6mm; border: 0.3mm solid #3D3929; border-radius: 0.8mm; background: #fff; }
.box.mid { border-width: 0.6mm; border-color: #D97757; }
.num { text-align: center; }
.badge { display: inline-flex; align-items: center; justify-content: center; width: 5.8mm; height: 5.8mm; border-radius: 50%;
         background: #F2B33D; color: #3D3929; font-weight: bold; font-size: 3.4mm; }
tbody.shade td { background: #FDF5E6; }
.emo { font-family: "Noto Color Emoji"; font-weight: normal; }
.sep { width: 2.5mm; }
td.comment { text-align: left; font-size: 2.5mm; color: #666; padding: 0.8mm 0 2.2mm; }
td.comment .line { display: inline-block; width: 150mm; border-bottom: 0.25mm dotted #999; height: 6mm; vertical-align: bottom; margin-left: 1.5mm; }
"""


def boxes(n, mid=None):
    return '<div class="boxes">' + "".join(
        f'<div class="box{" mid" if i == mid else ""}"></div>' for i in range(n)) + "</div>"


def logo_img():
    if not LOGO.exists():
        return ""
    data = base64.b64encode(LOGO.read_bytes()).decode()
    return f'<img src="data:image/svg+xml;base64,{data}" alt="">'


def card(t):
    jar_heads = "".join(
        f'<th class="sep"></th><th>{name}<div class="ends"><span>{lo}</span><i>{t["just_right"]}</i>'
        f"<span>{hi}</span></div></th>"
        for name, lo, hi in t["jar"])
    nums = '<div class="nums">' + "".join(f"<span>{i}</span>" for i in range(1, 10)) + "</div>"
    rows = ""
    for i, k in enumerate("ABCD"[:N_SAMPLES]):
        jar_cells = "".join(f'<td class="sep"></td><td>{boxes(5, mid=2)}</td>' for _ in t["jar"])
        rows += (f'<tbody class="{"shade" if i % 2 else ""}"><tr class="sample"><td class="num"><span class="badge">{k}</span></td>'
                 f'<td class="sep"></td><td>{boxes(9)}</td>{jar_cells}</tr>'
                 f'<tr><td></td><td colspan="{2 * len(t["jar"]) + 2}" class="comment"><span class="emo">✏️</span> {t["comment"]}:<span class="line"></span></td></tr></tbody>')
    return f"""
<div class="card">
  <header>
    <h1>{logo_img()}<span class="t">{t["title"]}</span></h1>
    <div class="fields">{t["name"]}: <span class="field wide"></span>
      {t["round"]}: <span class="field"></span> {t["date"]}: <span class="field date"></span></div>
  </header>
  <div class="instr">{t["instructions"]}</div>
  <div class="legend">{t["overall_legend"]}</div>
  <table>
    <thead><tr><th>{t["sample"]}</th><th class="sep"></th>
        <th class="overall-nums">{t["overall"]}{nums}</th>{jar_heads}</tr></thead>
    {rows}
  </table>
</div>"""


def html(lang):
    t = TEXT[lang]
    sheet = f'<div class="sheet">{card(t)}{card(t)}</div>'
    return (f'<!DOCTYPE html><html lang="{lang}"><head><meta charset="utf-8">'
            f"<title>{t['title']}</title><style>{CSS}</style></head><body>{sheet}</body></html>")


def main():
    """PDFs only. Without Chrome, writes the HTML instead (print it from a browser)."""
    chrome = next((c for c in ["google-chrome", "chromium", "chromium-browser"] if shutil.which(c)), None)
    with tempfile.TemporaryDirectory() as tmp:
        for lang in TEXT:
            src = (Path(tmp) if chrome else HERE) / f"rating_card_{lang}.html"
            src.write_text(html(lang), encoding="utf-8")
            if chrome:
                pdf = HERE / f"rating_card_{lang}.pdf"
                subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                                f"--print-to-pdf={pdf}", src.as_uri()], check=True, capture_output=True)
                print("wrote", pdf)
            else:
                print("wrote", src, "(no Chrome found: print the HTML from a browser)")


if __name__ == "__main__":
    main()
