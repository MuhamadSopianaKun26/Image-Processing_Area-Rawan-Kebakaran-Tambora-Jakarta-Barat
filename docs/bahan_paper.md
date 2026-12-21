# Metodologi dan Hasil Analisis Risiko Kebakaran Spasial (Tahap 08)

Dokumen ini disusun sebagai bahan penulisan bagian **Metodologi (*Methodology*)** dan **Hasil & Pembahasan (*Results & Discussion*)** pada paper penelitian mengenai analisis kerawanan, aksesibilitas penanganan, dan simulasi potensi penjalaran kebakaran di kawasan permukiman padat **Kecamatan Tambora, Jakarta Barat** (studi kasus awal: **Kelurahan Duri Selatan**).

---

## 1. Gambaran Umum Arsitektur & Data Masukan

Tahap 08 (`08_spatial_risk_and_spread_analysis.ipynb`) mengintegrasikan tiga keluaran utama dari tahapan sebelumnya:
1. **Kalibrasi Spasial (Tahap 03):** `spatial_calibration.csv` yang menyimpan resolusi spasial riil (*Ground Sample Distance*, $\text{GSD}_{\text{asli}}$) dalam satuan meter/piksel. Pada skala pemrosesan citra `SCALE = 0.5`, ukuran piksel efektif ($\text{GSD}_s$) dan luas per piksel ($A_{\text{px}}$) dihitung sebagai:
   $$\text{GSD}_s = \frac{\text{GSD}_{\text{asli}}}{\text{SCALE}}, \qquad A_{\text{px}} = (\text{GSD}_s)^2$$
   *(Pada studi kasus Kelurahan Duri Selatan: $\text{GSD}_{\text{asli}} = 0{,}1345\text{ m/px}$, sehingga $\text{GSD}_s = 0{,}269\text{ m/px}$ dan $A_{\text{px}} = 0{,}07236\text{ m}^2/\text{px}$).*
2. **Partisi Grid Mikro (Tahap 04):** `grid_index.csv` berisi petak grid berukuran seragam **$50\text{ m} \times 50\text{ m}$** ($0{,}25\text{ ha}$ per petak; terdapat **$225$ petak grid** di dalam *Region of Interest* Kelurahan Duri Selatan seluas **$53{,}00\text{ ha}$**).
3. **Peta Klasifikasi Tutupan Lahan & Material Atap (Tahap 07):** `{kel}_pred_map.png` hasil segmentasi *Object-Based Image Analysis* (OBIA–SLIC) dan *Random Forest* ke dalam **9 kelas**:
   - **Kelas Atap (1–5):** `Atap_Genteng` (1), `Atap_Seng_Cerah` (2), `Atap_Seng_Karat` (3), `Atap_Asbes` (4), `Atap_Beton_Gudang` (5).
   - **Kelas Non-Atap (6–9):** `Jalan` (6), `Pohon_Vegetasi` (7), `Air` (8), `Bayangan_Gang` (9).

### Pra-pemrosesan Spasial Bersama (Anti-Kebocoran Jalan & Bobot Material)
1. **Penyaringan Jalan Bersih (`clean_road`):** Karena prediksi kelas `Jalan` ($c=6$) pada citra padat masih mengandung ribuan serpihan piksel pada atap abu-abu ($12.383$ komponen pada Duri Selatan), dilakukan penyaringan geometri komponen terhubung (*connected-component filtering* via `regionprops`). Sebuah komponen dipertahankan sebagai jaringan jalan valid (`clean_road`) hanya jika memenuhi:
   $$\text{Panjang Sumbu Utama} \ge 18{,}0\text{ m} \;\land\; \frac{\text{Sumbu Utama}}{\text{Sumbu Minor}} \ge 2{,}0 \;\land\; \text{Luas Komponen} \ge 25{,}0\text{ m}^2$$
   *(Menyaring $12.383$ komponen mentah menjadi $125$ segmen jaringan jalan kontinu pada Duri Selatan).*
2. **Jalan Layak Armada Pemadam (`drivable_road`):** Lebar lokal pada `clean_road` dihitung via *Euclidean Distance Transform* ($W(p) = 2 \cdot \text{EDT}(\text{clean\_road})(p) \cdot \text{GSD}_s$). Piksel inti berlebar $W(p) \ge 3{,}5\text{ m}$ didilasi ke badan jalan di dalam `clean_road` sebagai akses armada truk pemadam.
3. **Bobot Kerentanan Material Atap ($w_c$):**

| ID | Kelas Material Atap | Bobot ($w_c$) | Justifikasi Fisik |
| :-: | :--- | :-: | :--- |
| 3 | `Atap_Seng_Karat` | **1,00** | Paling rapuh, korosif, dan mudah runtuh/tertembus panas |
| 4 | `Atap_Asbes` | **0,85** | Rapuh dan mudah pecah akibat *thermal shock* saat terbakar |
| 2 | `Atap_Seng_Cerah` | **0,70** | Konduktivitas termal tinggi, cepat menghantarkan panas ke rangka |
| 1 | `Atap_Genteng` | **0,40** | Relatif lebih tahan terhadap percikan api ringan |
| 5 | `Atap_Beton_Gudang` | **0,25** | Struktur dak beton masif yang paling tahan api |

---

## 2. Output 1 — Metrik Fisik Area & Jaringan Jalan (`01_physical_metrics/`)

### Tujuan
Menghitung luas fisik aktual masing-masing kelas tutupan lahan ($\text{m}^2$ dan $\text{hektar}$) serta mengkuantifikasi panjang total dan profil distribusi lebar jalan menggunakan kalibrasi GSD riil.

### Variabel & Rumus Matematis
- **Luas Fisik per Kelas ($c \in \{1..9\}$):**
  $$A_c = N_c \times (\text{GSD}_s)^2, \qquad A_c^{\text{ha}} = \frac{A_c}{10.000}, \qquad P_c = \frac{A_c}{A_{\text{ROI}}} \times 100\%$$
  di mana $N_c$ adalah jumlah piksel kelas $c$ di dalam mask ROI.
- **Panjang Total Jaringan Jalan ($L_{\text{jalan}}$):** Garis tengah jalan (*centerline*) $S$ diekstrak melalui *Morphological Skeletonization* (`S = skeletonize(Jalan)`):
  $$L_{\text{jalan}} = |S| \times \text{GSD}_s$$
- **Lebar Lokal Jalan ($W(p)$):** Dihitung pada setiap piksel skeleton $p \in S$ menggunakan *Euclidean Distance Transform* ($\text{EDT}$):
  $$W(p) = 2 \times \text{EDT}(\text{Jalan})(p) \times \text{GSD}_s, \quad p \in S$$
  Lebar fungsional dikelompokkan menjadi **Jalan Utama** ($W \ge 4{,}0\text{ m}$), **Jalan Lingkungan** ($2{,}0 \le W < 4{,}0\text{ m}$), dan **Sempit/Terjepit** ($W < 2{,}0\text{ m}$).

### Hasil Kuantitatif & Grafik (Duri Selatan, Total ROI = `53,00 ha`)
- **Komposisi Luas 9 Kelas:** `Atap_Asbes` `16,280 ha` (`30,71%`), `Atap_Seng_Cerah` `7,532 ha` (`14,21%`), `Atap_Beton_Gudang` `6,609 ha` (`12,47%`), `Bayangan_Gang` `5,577 ha` (`10,52%`), `Jalan` `5,502 ha` (`10,38%`), `Atap_Genteng` `5,198 ha` (`9,81%`), `Pohon_Vegetasi` `3,735 ha` (`7,05%`), `Atap_Seng_Karat` `2,386 ha` (`4,50%`), dan `Air` `0,186 ha` (`0,35%`).
- **Profil Jalan:** Panjang total jaringan terdeteksi `47,05 km`, lebar rata-rata `1,54 m`, median `0,76 m`, lebar maksimum `17,79 m` (Jalan Utama $\ge 4\text{ m}$: `8,4%`; Jalan Lingkungan $2\text{–}4\text{ m}$: `14,0%`; Sempit $<2\text{ m}$: `77,6%`).
- **Grafik Output:** `results/08_risk_and_spread_analysis/01_physical_metrics/Duri-Selatan_road_width_profile.png` (grafik batang luas tutupan lahan & histogram distribusi lebar jalan).

---

## 3. Output 2 — Kerentanan Material Kebakaran (`02_ignition_susceptibility/`)

### Tujuan
Memetakan tingkat **kerentanan material bangunan** per petak grid $50\text{ m} \times 50\text{ m}$ berdasarkan jenis atap dominan dan kepadatan bangunan. *(Catatan metodologis: citra satelit tidak mengamati pemicu api internal seperti korsleting listrik atau kompor, sehingga indikator ini merepresentasikan kerentanan fisik material terhadap penyalaan/panas).*

### Variabel & Rumus Matematis
Untuk setiap petak grid $g$:
- `roof_total` ($R_g$): Proporsi luas seluruh kelas atap (1–5) terhadap luas ROI di dalam grid $g$.
- `mat_weight_mean` ($\bar{w}_g$): Rata-rata bobot kerentanan material $w_c$ dari seluruh piksel atap di dalam grid $g$.
- `vuln_roof_ratio` ($V_g$): Proporsi gabungan 3 kelas atap rentan (`Atap_Seng_Karat + Atap_Asbes + Atap_Seng_Cerah`).

$$\text{ignition\_score}_g = 0{,}60 \cdot \bar{w}_g + 0{,}40 \cdot R_g$$

### Aturan Klasifikasi & Hasil (Duri Selatan, 225 Grid)
| Kategori | Aturan Ambang Batas | Warna Peta | Jumlah Grid | Persentase |
| :--- | :--- | :---: | :-: | :-: |
| **Tinggi (Material Rentan)** | $\text{ignition\_score} \ge 0{,}65$ | Merah | **156** | **69,3%** |
| **Sedang** | $0{,}50 \le \text{ignition\_score} < 0{,}65$ | Oranye | **59** | **26,2%** |
| **Rendah** | $\text{ignition\_score} < 0{,}50$ | Hijau | **10** | **4,4%** |

- **Statistik Skor:** Rata-rata `0,6769`, median `0,6888`, rentang `0,3328 – 0,8416`.
- **Grafik Output:** `results/08_risk_and_spread_analysis/02_ignition_susceptibility/Duri-Selatan_ignition_map.png`.

---

## 4. Output 3 — Risiko Kemudahan Penyebaran Kebakaran (`03_fire_spread_risk/`)

### Tujuan
Mengidentifikasi blok permukiman padat yang paling mudah mengalami **penjalaran api antar-bangunan** (*roof-to-roof spread*), dengan memisahkan koridor jalan raya sebagai sekat pemutus (*firebreak*) dan mengabaikan kebocoran piksel jalan di atas atap.

### Variabel & Rumus Matematis
- `clean_road_ratio` ($J_g^{\text{bersih}}$): Proporsi piksel `clean_road` di dalam grid $g$.
- `firebreak` ($F_g$): Total proporsi sekat alami, $F_g = J_g^{\text{bersih}} + \text{Air}_g + \text{Pohon\_Vegetasi}_g$.

$$\text{spread\_score}_g = 0{,}45 \cdot R_g + 0{,}35 \cdot V_g + 0{,}20 \cdot \text{clip}\!\big(1 - 2{,}5 \cdot F_g,\; 0,\; 1\big)$$

### Aturan Prioritas Jalan & Klaster 8-Tetangga
1. **Validasi Jalan di Dalam Grid** (mensyaratkan minimal piksel sepanjang $\approx 4\text{ m}$ *dan* proporsi nyata agar kebocoran $2\text{–}5\%$ tidak menutupi blok padat):
   - **`has_major_road`:** Terdapat `clean_road` berlebar $\ge 4{,}0\text{ m}$ dengan $J_g^{\text{bersih}} \ge 0{,}08$ $\rightarrow$ dipastikan **Rendah (Hijau)**.
   - **`has_minor_road`:** Terdapat `clean_road` berlebar $2{,}0\text{–}4{,}0\text{ m}$ dengan $J_g^{\text{bersih}} \ge 0{,}06$ dan $R_g < 0{,}82$ $\rightarrow$ dipastikan **Sedang (Kuning)**.
2. **Analisis Klaster Spasial (`connectedComponentsWithStats`, konektivitas 8 arah):** Untuk grid tanpa `has_major_road` maupun `has_minor_road` yang memiliki $\text{spread\_score} \ge 0{,}62$:
   - Ukuran klaster bertetangga $\ge 3$ petak ($\ge 0{,}75\text{ ha}$) $\rightarrow$ **Ekstrem (Klaster Padat)** (Merah).
   - Terisolasi ($< 3$ petak) $\rightarrow$ **Tinggi** (Oranye).
   - $0{,}48 \le \text{spread\_score} < 0{,}62$ $\rightarrow$ **Sedang** (Kuning); $< 0{,}48$ $\rightarrow$ **Rendah** (Hijau).

### Hasil (Duri Selatan, 225 Grid)
| Kategori (`spread_level`) | Warna Peta | Jumlah Grid | Persentase |
| :--- | :---: | :-: | :-: |
| **Ekstrem (Klaster Padat)** | Merah Tua | **99** | **44,0%** |
| **Tinggi** | Oranye | **5** | **2,2%** |
| **Sedang** | Kuning | **36** | **16,0%** |
| **Rendah** | Hijau | **85** | **37,8%** |

- **Grafik Output:** `results/08_risk_and_spread_analysis/03_fire_spread_risk/Duri-Selatan_spread_map.png` dan `Duri-Selatan_clean_road_comparison.png`.

---

## 5. Output 4 — Kesulitan Evakuasi & Penanganan (`04_evacuation_difficulty/`)

### Tujuan
Mengukur tingkat kesulitan akses armada pemadam kebakaran berdasarkan keberadaan dan jarak ke **jalan bersih layak armada (`clean_road` lebar $\ge 3{,}5\text{ m}$)**, jarak ke **sumber air (`Air`)**, dan hambatan **gang sempit (`Bayangan_Gang`)**.

### Variabel & Rumus Matematis
Untuk setiap grid $g$:
- `dist_drivable_m` ($d_{\text{jalan}}$): Nilai median jarak Euclidean (meter) ke `drivable_road` (`clean_road` lebar $\ge 3{,}5\text{ m}$).
- `dist_water_m` ($d_{\text{air}}$): Nilai median jarak Euclidean (meter) ke kelas `Air`.
- `Bayangan_Gang` ($G_g$): Proporsi area gang sempit/bayangan di dalam grid $g$.
- `has_wide_road`: Boolean *true* jika grid mengandung langsung `clean_road` berlebar $\ge 3{,}5\text{ m}$ (minimal panjang $\approx 4\text{ m}$).

$$\text{evac\_score}_g = 0{,}55 \cdot \text{clip}\!\left(\frac{d_{\text{jalan}}}{60},\; 0,\; 1\right) + 0{,}25 \cdot \text{clip}\!\left(\frac{d_{\text{air}}}{150},\; 0,\; 1\right) + 0{,}20 \cdot \text{clip}\!\left(\frac{G_g}{0{,}30},\; 0,\; 1\right)$$

### Aturan Klasifikasi & Hasil (Duri Selatan, 225 Grid)
| Kategori (`evac_level`) | Aturan Logika | Warna | Jumlah Grid | Persentase |
| :--- | :--- | :---: | :-: | :-: |
| **Mudah (Akses Jalan Lebar / <=15m)** | `has_wide_road == True` **atau** ($d_{\text{jalan}} \le 15\text{ m} \land \text{evac\_score} < 0{,}40$) | Hijau | **123** | **54,7%** |
| **Sedang (15-40m / Skor >=0.40)** | Tanpa `has_wide_road`, tidak Sangat Sulit, dan ($d_{\text{jalan}} > 15\text{ m} \lor \text{evac\_score} \ge 0{,}40$) | Oranye | **39** | **17,3%** |
| **Sangat Sulit (>40m / Skor >=0.60)** | Tanpa `has_wide_road`, dan ($d_{\text{jalan}} > 40\text{ m} \lor \text{evac\_score} \ge 0{,}60$) | Merah | **63** | **28,0%** |

- **Grafik Output:** `results/08_risk_and_spread_analysis/04_evacuation_difficulty/Duri-Selatan_evacuation_map.png`.

---

## 6. Output 5 — Simulasi Potensi Area Tersebar Jika Tidak Ditangani (`05_unhandled_spread_simulation/`)

### Tujuan
Memodelkan proyeksi perluasan area terdampak kebakaran secara spasial (*Cost-Distance Fire Spread Envelope*) apabila api dari klaster paling rawan terlambat ditangani, dengan memperhitungkan resistansi material atap dan daya hambat sekat alami.

### Variabel, Peta Biaya ($C(p)$), & Algoritma (`MCP_Geometric`)
1. **Titik Sumber Awal (*Ignition Seeds*):** Seluruh piksel bangunan dan gang (`class_id` $\in \{1,2,3,4,5,9\}$) di dalam grid berstatus **Ekstrem (Klaster Padat)** atau **Tinggi** dengan `spread_score >= 0.80`.
2. **Peta Biaya Hambatan Penjalaran per Meter ($C(p)$):**
   - **Hambatan Rendah (mudah menjalar):** `Atap_Seng_Karat` (`0,6`), `Atap_Asbes` (`0,8`), `Atap_Seng_Cerah` (`1,0`), `Bayangan_Gang` (`1,2`), piksel `Jalan` non-`clean_road` (`1,2`).
   - **Hambatan Sedang:** `Atap_Genteng` (`2,5`), `Atap_Beton_Gudang` (`3,5`).
   - **Sekat Api Kuat (*Firebreak*):** `Pohon_Vegetasi` (`8,0`), `clean_road` (`12,0`), `drivable_road` $\ge 3{,}5\text{ m}$ (`25,0`), `Air` (`50,0`).
   - Biaya tiap piksel: $C_{\text{px}}(p) = C(p) \times \text{GSD}_s$.
3. **Akumulasi Biaya Minimum (`skimage.graph.MCP_Geometric`, *8-connected*):** Menghitung $C_{\text{cum}}(p)$ dari seluruh *ignition seeds*:
   - **Zona Inti Sumber:** $p \in \text{Seed}$ ($C_{\text{cum}} = 0$)
   - **Zona Sebaran Cepat (Fase 1):** $0 < C_{\text{cum}}(p) \le 25{,}0$
   - **Zona Sebaran Lanjut (Fase 2):** $25{,}0 < C_{\text{cum}}(p) \le 55{,}0$

### Hasil Kuantitatif & Grafik (Duri Selatan, Luas ROI = `53,00 ha`)
| Zona Simulasi | Luas (hektar) | Persentase terhadap ROI |
| :--- | :-: | :-: |
| **Zona Inti Klaster (Merah)** | **22,71 ha** | **42,8%** |
| **Sebaran Cepat Fase 1 (Oranye)** | **+13,02 ha** | **24,6%** |
| **Sebaran Lanjut Fase 2 (Kuning)** | **+6,55 ha** | **12,4%** |
| **Total Potensi Terdampak** | **42,27 ha** | **79,8%** |

- **Grafik Output:** `results/08_risk_and_spread_analysis/05_unhandled_spread_simulation/Duri-Selatan_unhandled_spread_map.png`.

---

## 7. Catatan Batasan Ilmiah (Untuk Bagian *Limitations* Paper)
1. **Ketergantungan pada Akurasi Tahap 07:** Kualitas zonasi risiko bergantung langsung pada akurasi klasifikasi material atap dan jalan dari model OBIA–Random Forest; kesalahan tukar antara `Atap_Beton_Gudang` ($w=0{,}25$) dan `Atap_Asbes` ($w=0{,}85$) dapat menggeser skor kerentanan material.
2. **Observabilitas Citra Satelit:** Sensor optik nadir hanya mengamati penutup atap dan koridor terbuka, sehingga tidak mendeteksi sumber pemicu *indoor* (instalasi listrik/gas) maupun kondisi hidran/tekanan air bawah tanah.
3. **Asumsi Simulasi 2D:** Model *cost-distance* (`MCP_Geometric`) merupakan amplop hambatan spasial statis 2D dan belum memasukkan dinamika arah/kecepatan angin maupun perpindahan panas radiasi 3D.
