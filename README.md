# True Black Notes (Nebo-tuned) — Fixed PDF Page Size

A small utility that converts image-based/handwritten PDFs to a **true black background** while keeping ink readable:
- White/near-white page background → black
- Black strokes → white
- Colored strokes preserved (with tuned boosts for red/orange/yellow highlights)
- **Output keeps the original PDF page size** (no huge pages)

> Built with PyMuPDF (fitz), Pillow, NumPy, and a simple Tk file picker.

## Install
```bash
python -m venv venv
# macOS/Linux:
source venv/bin/activate
# Windows:
# venv\Scripts\activate
pip install -r requirements.txt
