import cv2
import matplotlib.pyplot as plt

# === Read image ===
filename = input("Enter image filename (e.g., test.jpg): ")
img = cv2.imread(filename)

if img is None:
    print("❌ Error: Could not load image. Check filename/path!")
    exit()

# Interactive update function
def update(brightness=50, contrast=50):
    # Apply brightness & contrast
    alpha = contrast / 50   # Contrast control (1.0 = normal)
    beta = brightness - 50  # Brightness control (-50 to +50)
    img_adj = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    # Convert for display
    img_rgb = cv2.cvtColor(img_adj, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img_adj, cv2.COLOR_BGR2GRAY)

    # Clear plot
    plt.clf()
    plt.figure(1, figsize=(12,6))

    # --- 1. Show RGB Image ---
    plt.subplot(2,2,1)
    plt.imshow(img_rgb)
    plt.title("Color Image (RGB)")
    plt.axis("off")

    # --- 2. RGB Histogram ---
    plt.subplot(2,2,2)
    colors = ('r','g','b')
    for i, col in enumerate(colors):
        hist = cv2.calcHist([img_adj], [i], None, [256], [0,256])
        plt.plot(hist, color=col)
    plt.xlim([0,256])
    plt.title("RGB Histogram")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")

    # --- 3. Show Grayscale Image ---
    plt.subplot(2,2,3)
    plt.imshow(img_gray, cmap='gray')
    plt.title("Grayscale Image")
    plt.axis("off")

    # --- 4. Grayscale Histogram ---
    plt.subplot(2,2,4)
    hist_gray = cv2.calcHist([img_gray], [0], None, [256], [0,256])
    plt.plot(hist_gray, color='black')
    plt.title("Grayscale Histogram")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.pause(0.01)


# --- Create OpenCV window with sliders ---
cv2.namedWindow("Controls")
cv2.createTrackbar("Brightness", "Controls", 50, 100, lambda v: None)
cv2.createTrackbar("Contrast", "Controls", 50, 100, lambda v: None)

plt.ion()
plt.figure(1)

while True:
    b = cv2.getTrackbarPos("Brightness", "Controls")
    c = cv2.getTrackbarPos("Contrast", "Controls")
    update(b, c)

    if cv2.waitKey(50) & 0xFF == 27:  # ESC to quit
        break

cv2.destroyAllWindows()
