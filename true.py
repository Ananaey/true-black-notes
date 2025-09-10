# true_black_notes_nebo_fixed_size.py
# ---------------------------------------------------------
# Image-based / handwritten PDF → true black background, Nebo-tuned color keep.
# KEY FIX: Output pages keep the *original PDF page size*, so the PDF is not "huge".
#
# Deps: pip install pymupdf pillow numpy
# Run : python true_black_notes_nebo_fixed_size.py   (opens a file picker)
# CLI  : python true_black_notes_nebo_fixed_size.py [dpi]
# ---------------------------------------------------------

import io
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import fitz  # PyMuPDF
from PIL import Image

# -------- Defaults --------
DPI = 180                # crisp but reasonable size/time; override via CLI
WHITE_BG_THRESH = 245     # >= this => background (turn black)
BLACK_STROKE_THRESH = 60  # <= this => black ink (turn white)
MID_TARGET_LUMA = 160     # colored pixels brightened toward this luma
MAX_GAIN = 1.6            # cap for colored brighten

# Nebo highlight fixes (HSV; H in deg 0..360, S,V in 0..255)
RED_HUE_RANGES = [(0, 15), (345, 360)]
ORANGE_RANGE   = (15, 35)
YELLOW_RANGE   = (35, 60)

RED_SAT_BOOST = 1.35
RED_VAL_MULT  = 0.92
RED_TARGET_LUMA = 140
RED_MAX_GAIN    = 1.25

ORANGE_SAT_BOOST = 1.20
YELLOW_SAT_BOOST = 1.15

PROGRESS_EVERY = 1

# -------- Utilities --------
def rgb_to_luma(arr):
    # arr: float32 0..255, shape (H,W,3)
    return (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).astype(np.float32)

def rgb_to_hsv(arr):
    """arr float32 0..255 → hsv float32 with H in degrees 0..360, S,V in 0..255"""
    a = arr / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    cmax = np.max(a, axis=-1)
    cmin = np.min(a, axis=-1)
    delta = cmax - cmin + 1e-8

    h = np.zeros_like(cmax)
    mask = delta > 1e-7
    rmax = (cmax == r) & mask
    gmax = (cmax == g) & mask
    bmax = (cmax == b) & mask
    h[rmax] = (60.0 * ((g[rmax] - b[rmax]) / delta[rmax]) + 360.0) % 360.0
    h[gmax] = (60.0 * ((b[gmax] - r[gmax]) / delta[gmax]) + 120.0) % 360.0
    h[bmax] = (60.0 * ((r[bmax] - g[bmax]) / delta[bmax]) + 240.0) % 360.0

    s = np.zeros_like(cmax)
    s[mask] = (delta[mask] / cmax[mask])
    v = cmax

    return h, (s * 255.0).astype(np.float32), (v * 255.0).astype(np.float32)

def hsv_to_rgb(h, s, v):
    """H in 0..360, S,V in 0..255 → RGB float32 0..255"""
    H = (h % 360.0) / 60.0
    S = np.clip(s / 255.0, 0.0, 1.0)
    V = np.clip(v / 255.0, 0.0, 1.0)

    C = V * S
    X = C * (1 - np.abs((H % 2) - 1))
    m = V - C

    z = np.zeros_like(H)
    r1 = np.where((0 <= H) & (H < 1), C, np.where((1 <= H) & (H < 2), X, np.where((2 <= H) & (H < 3), z, np.where((3 <= H) & (H < 4), z, np.where((4 <= H) & (H < 5), X, C)))))
    g1 = np.where((0 <= H) & (H < 1), X, np.where((1 <= H) & (H < 2), C, np.where((2 <= H) & (H < 3), C, np.where((3 <= H) & (H < 4), X, np.where((4 <= H) & (H < 5), z, z)))))
    b1 = np.where((0 <= H) & (H < 1), z, np.where((1 <= H) & (H < 2), z, np.where((2 <= H) & (H < 3), X, np.where((3 <= H) & (H < 4), C, np.where((4 <= H) & (H < 5), C, X)))))

    r = (r1 + m) * 255.0
    g = (g1 + m) * 255.0
    b = (b1 + m) * 255.0
    return np.stack([r, g, b], axis=-1).astype(np.float32)

# -------- Core transform --------
def transform_page_pixels(pix) -> Image.Image:
    """
    Convert PyMuPDF pixmap (RGB) into:
      - background → black
      - black strokes → white
      - colored strokes → preserved & corrected (red/orange/yellow tuned)
    """
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    arr = np.array(img, dtype=np.float32)
    luma = rgb_to_luma(arr)

    bg_mask  = luma >= WHITE_BG_THRESH
    blk_mask = luma <= BLACK_STROKE_THRESH
    mid_mask = ~(bg_mask | blk_mask)

    out = np.zeros_like(arr, dtype=np.float32)  # start black

    # 1) near-black ink → white
    out[blk_mask] = 255.0

    # 2) colored/mid → HSV tweaks + controlled brighten
    if np.any(mid_mask):
        h, s, v = rgb_to_hsv(arr)

        # Strong-red mask (wrap around 0°)
        red_mask = np.zeros_like(luma, dtype=bool)
        for lo, hi in RED_HUE_RANGES:
            if lo <= hi:
                red_mask |= (h >= lo) & (h <= hi)
            else:
                red_mask |= (h >= lo) | (h <= hi)
        red_mask &= mid_mask

        orange_mask = (h >= ORANGE_RANGE[0]) & (h < ORANGE_RANGE[1]) & mid_mask
        yellow_mask = (h >= YELLOW_RANGE[0]) & (h < YELLOW_RANGE[1]) & mid_mask

        # Boost/correct in HSV
        s = np.where(red_mask,    np.clip(s * RED_SAT_BOOST, 0, 255), s)
        v = np.where(red_mask,    np.clip(v * RED_VAL_MULT, 0, 255),  v)
        s = np.where(orange_mask, np.clip(s * ORANGE_SAT_BOOST, 0, 255), s)
        s = np.where(yellow_mask, np.clip(s * YELLOW_SAT_BOOST, 0, 255), s)

        tweaked = hsv_to_rgb(h, s, v)

        # Full-frame gain map (gentle brighten on black)
        safe_luma = np.clip(rgb_to_luma(tweaked), 1.0, 255.0)
        base_gain = np.minimum(MID_TARGET_LUMA / safe_luma, MAX_GAIN)
        red_gain  = np.minimum(RED_TARGET_LUMA / safe_luma, RED_MAX_GAIN)
        gain = np.where(red_mask, red_gain, base_gain)[..., None]

        boosted = np.clip(tweaked * gain, 0.0, 255.0)
        out[mid_mask] = boosted[mid_mask]

    return Image.fromarray(out.astype(np.uint8))

# -------- PDF I/O (keeps original page size!) --------
def save_image_to_page(new_page, pil_img: Image.Image, page_rect: fitz.Rect):
    """
    Insert PIL image scaled to the ORIGINAL page rectangle,
    so the output PDF keeps normal physical size & default zoom.
    """
    buf = io.BytesIO()
    used_format = "PNG"
    try:
        pil_img.save(buf, format="PNG")
    except Exception:
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=95)
        used_format = "JPEG"

    new_page.insert_image(page_rect, stream=buf.getvalue())  # scales to rect
    return used_format

def process_handwritten_pdf(src: Path, dst: Path, dpi: int = DPI):
    doc = fitz.open(str(src))
    out = fitz.open()
    n_pages = doc.page_count
    used_formats = []

    print(f"Processing {n_pages} page(s) @ {dpi} DPI ...", flush=True)
    for i, page in enumerate(doc, start=1):
        original_rect = page.rect  # <-- physical size in points of the source page

        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, alpha=False)  # RGB render at chosen DPI

        processed = transform_page_pixels(pix)

        # Make a new page with the SAME physical size as the original
        new_page = out.new_page(width=original_rect.width, height=original_rect.height)

        # Insert the processed bitmap scaled to fill the original page rectangle
        fmt = save_image_to_page(new_page, processed, original_rect)
        used_formats.append(fmt)

        if i % PROGRESS_EVERY == 0 or i == n_pages:
            print(f"  Page {i}/{n_pages} done ({fmt})", flush=True)

    out.save(str(dst), deflate=True)
    out.close()
    doc.close()
    return used_formats

# -------- GUI / CLI --------
def pick_pdf() -> Path:
    root = tk.Tk(); root.withdraw()
    fname = filedialog.askopenfilename(
        title="Select your Nebo (image-based) PDF",
        filetypes=[("PDF files", "*.pdf")],
    )
    root.destroy()
    return Path(fname) if fname else None

def unique_path(p: Path) -> Path:
    if not p.exists(): return p
    n = 1
    while True:
        cand = p.with_name(f"{p.stem}({n}){p.suffix}")
        if not cand.exists(): return cand
        n += 1

def main():
    global DPI
    if len(sys.argv) >= 2:
        try: DPI = int(sys.argv[1])
        except: pass

    src = pick_pdf()
    if not src:
        print("No file selected."); return
    if src.suffix.lower() != ".pdf" or not src.exists():
        print("Please select an existing .pdf file."); return

    dst = unique_path(src.with_name(f"{src.stem}_blackbg.pdf"))
    try:
        used = process_handwritten_pdf(src, dst, dpi=DPI)
        msg = (
            f"\nSaved: {dst}\n"
            f"Formats used (first few pages): {used[:5]}{' ...' if len(used) > 5 else ''}\n"
            f"DPI={DPI} (output page size matches original)"
        )
        try:
            root = tk.Tk(); root.withdraw(); messagebox.showinfo("Done", msg); root.destroy()
        except Exception: pass
        print(msg)
    except Exception as e:
        try:
            root = tk.Tk(); root.withdraw(); messagebox.showerror("Error", str(e)); root.destroy()
        except Exception: pass
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
