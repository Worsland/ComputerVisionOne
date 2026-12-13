import sys
import cv2
import matplotlib.pyplot as plt


def clahe_lab(img, clip=2.0, grid=8):
    l_channel, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    l_channel = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(
        l_channel
    )
    return cv2.cvtColor(cv2.merge((l_channel, a, b)), cv2.COLOR_LAB2BGR)


paths = sys.argv[1:]
fig, axes = plt.subplots(len(paths), 2, figsize=(10, 4 * len(paths)), squeeze=False)
for row, path in enumerate(paths):
    img = cv2.imread(path)
    for col, (title, im) in enumerate(
        [("Avant", img), ("Après CLAHE", clahe_lab(img))]
    ):
        axes[row][col].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        axes[row][col].set_title(title)
        axes[row][col].axis("off")
plt.tight_layout()
plt.savefig("reports/figures/clahe_avant_apres.png", dpi=150)
