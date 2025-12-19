from PIL import Image
import numpy as np
import os

# ==============================
# INPUT CITRA
# ==============================

images = {
    "landscape": "D:/pengcit/ALAMM.jpeg",
    "portrait":  "D:/pengcit/gunung.jpg"
}

for name, path in images.items():
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ File {path} tidak ditemukan!")

# ==============================
# Konversi RGB → GRAYSCALE
# ==============================

def rgb_to_grayscale(img):
    arr = np.array(img).astype(np.float32)
    R, G, B = arr[:,:,0], arr[:,:,1], arr[:,:,2]
    gray = 0.299*R + 0.587*G + 0.114*B
    return gray.astype(np.uint8)

# ==============================
# Noise Functions (RGB dan Gray)
# ==============================

def add_salt_pepper_gray(img, density):
    noisy = img.copy()
    row, col = noisy.shape
    num = int(density * row * col)

    coords = np.random.randint(0, row, num), np.random.randint(0, col, num)
    noisy[coords] = 255

    coords = np.random.randint(0, row, num), np.random.randint(0, col, num)
    noisy[coords] = 0

    return noisy

def add_salt_pepper_rgb(img, density):
    noisy = img.copy()
    row, col, _ = noisy.shape
    num = int(density * row * col)

    coords = np.random.randint(0, row, num), np.random.randint(0, col, num)
    noisy[coords] = [255,255,255]

    coords = np.random.randint(0, row, num), np.random.randint(0, col, num)
    noisy[coords] = [0,0,0]

    return noisy

def add_gaussian_gray(img, sigma):
    noise = np.random.normal(0, sigma, img.shape)
    noisy = np.clip(img + noise, 0, 255)
    return noisy.astype(np.uint8)

def add_gaussian_rgb(img, sigma):
    noise = np.random.normal(0, sigma, img.shape)
    noisy = np.clip(img + noise, 0, 255)
    return noisy.astype(np.uint8)

# ==============================
# Filter Manual (Gray & RGB)
# ==============================

def apply_filter_gray(img, filter_type, w=3):
    pad = w // 2
    padded = np.pad(img, ((pad,pad),(pad,pad)), 'reflect')
    out = np.zeros_like(img)

    for y in range(img.shape[0]):
        for x in range(img.shape[1]):
            window = padded[y:y+w, x:x+w]

            if filter_type == "min": out[y,x] = np.min(window)
            elif filter_type == "max": out[y,x] = np.max(window)
            elif filter_type == "mean": out[y,x] = np.mean(window)
            elif filter_type == "median": out[y,x] = np.median(window)

    return out

def apply_filter_rgb(img, filter_type, w=3):
    out = np.zeros_like(img)
    for c in range(3):  # proses per-channel
        out[:,:,c] = apply_filter_gray(img[:,:,c], filter_type, w)
    return out

# ==============================
# MSE
# ==============================

def mse(a, b):
    return np.mean((a.astype('float32') - b.astype('float32'))**2)

# ==============================
# MAIN
# ==============================

output = "output_pengcit/"
os.makedirs(output, exist_ok=True)

noise_levels = [
    ("SP_0.02",  "sp", 0.02),
    ("SP_0.05",  "sp", 0.05),
    ("Gauss_15", "gauss", 15),
    ("Gauss_30", "gauss", 30)
]

filters = ["min", "max", "mean", "median"]
mse_log = []

for name, path in images.items():

    img_color = np.array(Image.open(path).convert("RGB"))
    img_gray  = rgb_to_grayscale(Image.open(path).convert("RGB"))

    Image.fromarray(img_color).save(f"{output}/{name}_color.png")
    Image.fromarray(img_gray).save(f"{output}/{name}_gray.png")

    for noise_name, noise_type, param in noise_levels:

        # GRAYSCALE NOISE
        if noise_type == "sp":
            noisy_gray = add_salt_pepper_gray(img_gray, param)
        else:
            noisy_gray = add_gaussian_gray(img_gray, param)

        Image.fromarray(noisy_gray).save(f"{output}/{name}_gray_{noise_name}.png")

        # RGB NOISE
        if noise_type == "sp":
            noisy_rgb = add_salt_pepper_rgb(img_color, param)
        else:
            noisy_rgb = add_gaussian_rgb(img_color, param)

        Image.fromarray(noisy_rgb).save(f"{output}/{name}_rgb_{noise_name}.png")

        # FILTER
        for f in filters:

            # grayscale filter
            fg = apply_filter_gray(noisy_gray, f)
            Image.fromarray(fg).save(f"{output}/{name}_gray_{noise_name}_{f}.png")
            mse_gray = mse(img_gray, fg)
            mse_log.append(f"{name},gray,{noise_name},{f},{mse_gray}")

            # RGB filter
            frgb = apply_filter_rgb(noisy_rgb, f)
            Image.fromarray(frgb).save(f"{output}/{name}_rgb_{noise_name}_{f}.png")
            mse_rgb = mse(img_color, frgb)
            mse_log.append(f"{name},rgb,{noise_name},{f},{mse_rgb}")

# simpan MSE
with open(f"{output}/MSE_Result.txt", "w") as f:
    f.write("image,type,noise,filter,mse\n")
    for line in mse_log:
        f.write(line + "\n")

print("🔥 SELESAI! Semua noise RGB+Gray, filter, dan MSE sudah dibuat!")
