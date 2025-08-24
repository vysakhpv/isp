import cv2
import numpy as np
import matplotlib.pyplot as plt

# === Read image ===
filename = input("Enter image filename (e.g., test_chart.jpg): ")
img = cv2.imread(filename)

if img is None:
    print("❌ Error: Could not load image. Check filename/path!")
    exit()

# Convert to grayscale for MTF
gray_orig = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Function to compute MTF curve from a region (simplified slanted edge method)
def compute_mtf(gray):
    # Pick central crop for edge analysis (you can modify to select ROI)
    h, w = gray.shape
    roi = gray[h//4:h//4*3, w//4:w//4*3]  # central region
    
    # Detect edges (Sobel)
    sobel = cv2.Sobel(roi, cv2.CV_64F, 1, 0, ksize=3)
    edge = np.mean(sobel, axis=0)

    # Normalize
    esf = (edge - np.min(edge)) / (np.max(edge) - np.min(edge))

    # Differentiate ESF → LSF
    lsf = np.diff(esf)

    # Fourier Transform of LSF → MTF
    mtf = np.abs(np.fft.fft(lsf))
    mtf = mtf / np.max(mtf)  # normalize

    freqs = np.linspace(0, 1, len(mtf))  # normalized frequency (Nyquist=1)

    return freqs[:len(freqs)//2], mtf[:len(mtf)//2]


# Interactive update function
def update(brightness=50, contrast=50):
    # Adjust image
    alpha = contrast / 50
    beta = brightness - 50
    adj = cv2.convertScaleAbs(gray_orig, alpha=alpha, beta=beta)

    # Compute MTF
    freqs, mtf = compute_mtf(adj)

    # Plot
    plt.clf()
    plt.figure(1, figsize=(8,5))
    plt.plot(freqs, mtf, 'r-')
    plt.title("MTF Curve (Slanted Edge Method)")
    plt.xlabel("Normalized Spatial Frequency (cycles/pixel)")
    plt.ylabel("MTF")
    plt.ylim([0,1.05])
    plt.grid(True)
    plt.pause(0.01)


# --- Controls ---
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
