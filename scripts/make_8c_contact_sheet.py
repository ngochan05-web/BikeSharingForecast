from pathlib import Path

from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[1]
files = sorted((root / "outputs/error_analysis/grouped/figures").glob("*.png"))
cards = []
for path in files:
    image = Image.open(path).convert("RGB")
    image.thumbnail((460, 300))
    card = Image.new("RGB", (480, 340), "white")
    card.paste(image, ((480 - image.width) // 2, 8))
    ImageDraw.Draw(card).text((10, 316), path.name, fill="black")
    cards.append(card)
columns = 3
rows = (len(cards) + columns - 1) // columns
sheet = Image.new("RGB", (columns * 480, rows * 340), (235, 235, 235))
for index, card in enumerate(cards):
    sheet.paste(card, ((index % columns) * 480, (index // columns) * 340))
target = root / "outputs/error_analysis/grouped/visual_qa_contact_sheet.png"
sheet.save(target)
print(f"figures={len(files)} contact_sheet={target.relative_to(root).as_posix()} size={sheet.size}")
