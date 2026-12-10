"""Regenerate the sample images used in the labs (Lab 1, Section 4 and Lab 3, Section 7).

The images are drawn with Pillow, so the workshop doesn't depend on external URLs or on
pictures with unclear licenses. Each one has a simple, checkable answer:

    shapes.png  640x480    a red circle (left) and a blue square (right)
    sign.png    640x480    the text "GATE 42" on a pale yellow background
    chart.png   640x480    a bar chart: green (short), orange (tallest), purple (medium)
    large.png   1600x1200  a green circle and the text "OK"; used to show that a bigger
                           image does not cost more tokens

Usage (needs Pillow; the Dynamo runtime image has it, and so does `pip install pillow`):
    python3 resources/images/make-images.py [output-dir]
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
os.makedirs(out, exist_ok=True)


def font(size):
    for path in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


# shapes.png: two shapes in two colors
image = Image.new("RGB", (640, 480), "white")
draw = ImageDraw.Draw(image)
draw.ellipse((60, 140, 260, 340), fill=(220, 30, 30))
draw.rectangle((380, 140, 580, 340), fill=(30, 60, 220))
image.save(os.path.join(out, "shapes.png"))

# sign.png: text to read
image = Image.new("RGB", (640, 480), (250, 240, 200))
draw = ImageDraw.Draw(image)
draw.text((60, 180), "GATE 42", fill=(0, 0, 0), font=font(110))
image.save(os.path.join(out, "sign.png"))

# chart.png: a bar chart with three bars
image = Image.new("RGB", (640, 480), "white")
draw = ImageDraw.Draw(image)
for i, (height, color) in enumerate([(120, (30, 150, 30)), (300, (230, 140, 20)), (200, (120, 40, 180))]):
    x = 100 + i * 170
    draw.rectangle((x, 420 - height, x + 110, 420), fill=color)
draw.line((60, 420, 600, 420), fill="black", width=4)
image.save(os.path.join(out, "chart.png"))

# large.png: a larger image, to compare its token count with the small ones
image = Image.new("RGB", (1600, 1200), "white")
draw = ImageDraw.Draw(image)
draw.ellipse((200, 300, 800, 900), fill=(20, 160, 60))
draw.text((900, 500), "OK", fill="black", font=font(300))
image.save(os.path.join(out, "large.png"))

print("Wrote", ", ".join(sorted(f for f in os.listdir(out) if f.endswith(".png"))), "to", out)
