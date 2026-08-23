"""Generate a synthetic 'phone-photographed book page' to test the digitizer:
clean text rendered, then degraded with skew/noise/uneven lighting to simulate
a realistic bad scan."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pymupdf as fitz

W, H = 1600, 2200
img = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(img)

font_path = "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"
title_font = ImageFont.truetype(font_path, 48)
body_font = ImageFont.truetype(font_path, 36)

lines = [
    ("अध्याय १ : स्वर और व्यंजन", title_font),
    ("", body_font),
    ("हिंदी वर्णमाला में ग्यारह स्वर होते हैं। पहला स्वर अ है, जो सबसे सरल ध्वनि मानी जाती है।", body_font),
    ("दूसरा स्वर आ है, और यह अ से दीर्घ रूप में उच्चारित होता है।", body_font),
    ("व्यंजन वर्णों की संख्या तैंतीस है। इनका उच्चारण स्थान के अनुसार वर्गीकरण किया जाता है।", body_font),
    ("क वर्ग: क, ख, ग, घ, ङ — यह कण्ठ्य ध्वनियाँ हैं।", body_font),
    ("च वर्ग: च, छ, ज, झ, ञ — यह तालव्य ध्वनियाँ हैं।", body_font),
    ("शब्द उदाहरण: घर, नमक, आम, किताब।", body_font),
]

y = 120
for text, font in lines:
    draw.text((100, y), text, font=font, fill="black")
    y += 100

img.save("/home/claude/book-digitizer/clean_reference.png")

# --- Degrade to simulate a phone photo: rotate slightly, add noise, uneven lighting ---
arr = np.array(img).astype(np.float32)

# Uneven lighting: a lighting gradient across the page
yy, xx = np.mgrid[0:H, 0:W]
gradient = 1.0 - 0.25 * (xx / W) - 0.15 * (yy / H)
arr *= gradient[..., None]

# Gaussian noise
noise = np.random.normal(0, 8, arr.shape)
arr = np.clip(arr + noise, 0, 255).astype(np.uint8)

degraded = Image.fromarray(arr)
degraded = degraded.rotate(2.3, expand=True, fillcolor="white")  # slight skew, like a hand-held photo
degraded.save("/home/claude/book-digitizer/degraded_scan.png")

# Wrap into a PDF (what the real pipeline will actually receive)
doc = fitz.open()
page = doc.new_page(width=degraded.width, height=degraded.height)
degraded.save("/tmp/_deg.png")
page.insert_image(page.rect, filename="/tmp/_deg.png")
doc.save("/home/claude/book-digitizer/sample_book.pdf")
doc.close()

print("Generated: clean_reference.png, degraded_scan.png, sample_book.pdf")
