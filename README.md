# Negatif Olmayan Matris Ayrıştırması (NMF) — Sıfırdan Gerçekleme

**İstanbul Rumeli Üniversitesi · Makine Öğrenmesi Dersi Final Projesi**  
**Öğretim Üyesi:** Dr. Yosef Masoudi-Sobhanzadeh  
**Öğrenci:** Bilal Kocakaplan (`231201007`) · `231201007@stu.rumeli.edu.tr`

---

## Projenin Amacı

Negatif Olmayan Matris Ayrıştırması (Non-negative Matrix Factorization, NMF) yöntemini hazır NMF kütüphaneleri kullanmadan yalnızca temel NumPy matris işlemleriyle sıfırdan kodlamak ve farklı bileşen sayıları ($k \in \{5, 10, 20\}$) için elde edilen temel desenleri incelemektir.

---

## Yöntem

Veri matrisi $X \in [0, 1]^{400 \times 4096}$ (**Olivetti Faces**, 400 adet 64×64 yüz görüntüsü), Min-Max normalizasyonunun ardından $X \approx W \times H$ biçiminde ayrıştırılır:

$$W \leftarrow W \odot \frac{X H^T}{W H H^T + \varepsilon}, \qquad H \leftarrow H \odot \frac{W^T X}{W^T W H + \varepsilon}$$

---

## Sonuçlar (400 İterasyon, `seed = 42`)

| Bileşen Sayısı ($k$) | Frobenius Hatası $\|X - WH\|_F$ | Göreli Hata (%) |
| :---: | :---: | :---: |
| **5** | 121.76 | %16.58 |
| **10** | 106.80 | %14.55 |
| **20** | 91.66 | %12.48 |

* **Bileşenlerin Temsili:** $H$ matrisinin her satırı bir temel yüz desenini (basis image) gösterir. $k$ arttıkça hata düşer ve temel desenler genel yüz hatlarından göz, gözlük çerçevesi, burun ve ağız/çene gibi yerel parçalara ayrışır.
* **PCA / SVD'den Farkı:** PCA ve SVD pozitif ve negatif katsayılar kullanarak birbirini iptal eden bütünsel öz-yüzler (eigenfaces) üretir. NMF yalnızca negatif olmayan değerlerle çalıştığı için toplamsal **parçalara ayırma (parts-based)** temsili sunar.

---

## Dosya Yapısı

```text
nmf-face-decomposition/
├── nmf_from_scratch.py                 # Sıfırdan NMF kaynak kodu
├── Rapor_Bilal_Kocakaplan_NMF.pdf      # Proje raporu ve kaynak kod eki (PDF)
├── requirements.txt                    # Gerekli Python paketleri
├── README.md                           # Proje açıklaması
└── outputs/
    ├── bilesenler_k5.png               # k = 5 temel desenler
    ├── bilesenler_k10.png              # k = 10 temel desenler
    ├── bilesenler_k20.png              # k = 20 temel desenler
    ├── yakinsama.png                   # Hata yakınsama eğrisi
    └── yeniden_yapilandirma.png        # Orijinal vs yeniden yapılandırılmış yüzler
```

---

## Çalıştırma

```bash
pip install -r requirements.txt
python nmf_from_scratch.py
```
