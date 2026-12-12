import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces


def nmf(X, k, max_iter=400):
    """Sıfırdan Negatif Olmayan Matris Ayrıştırması (X ≈ W @ H)."""
    np.random.seed(42)
    m, n = X.shape
    W = np.random.rand(m, k)
    H = np.random.rand(k, n)
    eps = 1e-10
    hatalar = []

    for i in range(max_iter):
        # Çarpımsal güncelleme kuralları
        W = W * (X @ H.T) / (W @ (H @ H.T) + eps)
        H = H * (W.T @ X) / ((W.T @ W) @ H + eps)

        if (i + 1) % 10 == 0 or i == max_iter - 1:
            hatalar.append(np.linalg.norm(X - W @ H))

    return W, H, hatalar


# 1. Veri seçimi ve [0, 1] aralığına normalizasyon
veri = fetch_olivetti_faces()
X = veri.data.astype(float)
X = (X - X.min()) / (X.max() - X.min())
print(f"Veri boyutu: {X.shape} | Aralık: [{X.min():.2f}, {X.max():.2f}]")

os.makedirs("outputs", exist_ok=True)
k_listesi = [5, 10, 20]
max_iter = 400
sonuclar = {}

# 2. Farklı bileşen sayıları için NMF çalıştırma
for k in k_listesi:
    W, H, hatalar = nmf(X, k, max_iter=max_iter)
    goreli_hata = 100 * hatalar[-1] / np.linalg.norm(X)
    sonuclar[k] = (W, H, hatalar)
    print(f"k = {k:2d} | Frobenius Hata: {hatalar[-1]:.2f} | Göreli Hata: %{goreli_hata:.2f}")

    # 3. H matrisindeki temel desenleri (basis image) görselleştirme
    sutun = min(k, 10)
    satir = int(np.ceil(k / sutun))
    fig, axes = plt.subplots(satir, sutun, figsize=(sutun * 1.4, satir * 1.7))
    for i, ax in enumerate(np.array(axes).flat):
        if i < k:
            ax.imshow(H[i].reshape(64, 64), cmap="gray_r")
            ax.set_title(f"B{i + 1}", fontsize=9)
        ax.axis("off")
    plt.suptitle(f"NMF Temel Desenleri (k = {k})", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"outputs/bilesenler_k{k}.png", dpi=180)
    plt.close()

# 4. Yakınsama eğrileri karşılaştırması
plt.figure(figsize=(7, 4))
iterasyonlar = [i + 1 for i in range(max_iter) if (i + 1) % 10 == 0 or i == max_iter - 1]
for k in k_listesi:
    plt.plot(iterasyonlar, sonuclar[k][2], label=f"k = {k}")
plt.title("NMF Yakınsama Eğrisi")
plt.xlabel("İterasyon")
plt.ylabel("Frobenius Hatası ||X - WH||")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/yakinsama.png", dpi=180)
plt.close()

# 5. Örnek yüzler için orijinal vs yeniden yapılandırma (W @ H)
ornekler = [0, 30, 120]
basliklar = ["Orijinal"] + [f"k = {k}" for k in k_listesi]
fig, axes = plt.subplots(len(ornekler), len(basliklar), figsize=(2 * len(basliklar), 6), squeeze=False)
for r, idx in enumerate(ornekler):
    goruntuler = [X[idx]] + [sonuclar[k][0][idx] @ sonuclar[k][1] for k in k_listesi]
    for c, img in enumerate(goruntuler):
        axes[r, c].imshow(np.clip(img, 0, 1).reshape(64, 64), cmap="gray")
        axes[r, c].axis("off")
        if r == 0:
            axes[r, c].set_title(basliklar[c], fontsize=10)
plt.suptitle("Orijinal ve Yeniden Yapılandırılmış Yüzler", fontsize=12)
plt.tight_layout()
plt.savefig("outputs/yeniden_yapilandirma.png", dpi=180)
plt.close()
