#!/usr/bin/env python3
"""
count_drawings.py -- per .docx: real pictures versus drawn shapes (counts XML tags, nothing is read out).

  python count_drawings.py [--folder .]
Columns: pictures = embedded image files referenced (a:blip, v:imagedata); shapes = drawn shapes without a
picture (wps:wsp); groups = wpg:wgp; drawings = w:drawing; picts = w:pict; fallbacks = mc:Fallback copies.
"""
import csv, sys, zipfile
from pathlib import Path
folder = Path(sys.argv[sys.argv.index("--folder") + 1]) if "--folder" in sys.argv else Path(".")
rows = []
for p in sorted(folder.glob("*.docx")):
    x = zipfile.ZipFile(p).read("word/document.xml").decode("utf-8", "ignore")
    rows.append([p.stem[:60], x.count("<a:blip "), x.count("<v:imagedata"), x.count("<wps:wsp"), x.count("<wpg:wgp"),
                 x.count("<w:drawing"), x.count("<w:pict"), x.count("<mc:Fallback")])
hdr = ["file", "a_blip", "v_imagedata", "shapes_wsp", "groups", "drawings", "picts", "fallbacks"]
with open("drawings_count.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
print("%-62s %s" % ("file", "blip imgdata shapes groups drawing pict fallback"))
for r in rows:
    if any(r[1:]): print("%-62s %4d %7d %6d %6d %7d %4d %8d" % tuple(r))
print("TOTAL", *[sum(r[i] for r in rows) for i in range(1, 8)])
