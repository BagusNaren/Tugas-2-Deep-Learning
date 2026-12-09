# Klasifikasi Penyakit Tanaman Durian dengan DurianLSNet

Proyek ini mengklasifikasikan gambar penyakit tanaman durian ke dalam 6 kelas
menggunakan arsitektur CNN ringan **DurianLSNet** (dilatih dari awal), lalu
menyediakan model tersebut sebagai API menggunakan **FastAPI**.

## Anggota Kelompok

| No | Nama | NIM |
|---|---|---|
| 1 | I Gusti Bagus Narendratanaya Wiweka | 2405551007 |
| 2 | I Gde Made Fajar Harry Putra Utama | 2405551025 |
| 3 | Anak Agung Ngurah Figo Laksmana Saputra | 2405551056 |

## Struktur Repository

```text
.
├── api.py                  # Source code REST API (FastAPI) & definisi model untuk inference
├── REGULIZE_LSNET.ipynb    # Notebook eksperimen, training, regularisasi, dan evaluasi (Google Colab)
├── requirements.txt        # Daftar dependency Python untuk menjalankan API
├── best.pth                # Bobot model terbaik (unduh terpisah, letakkan sejajar dengan api.py)
└── README.md               # Dokumentasi proyek
```

## Dataset

Dataset: *Durian Leaf Disease Dataset (DurianLDD)* https://www.kaggle.com/datasets/cthng123/durian-leaf-disease-dataset
Dari 10 kelas asli, proyek ini memakai 6 kelas. Untuk kelas `stem_blight`
dilakukan re-split (pembuangan duplikat dan pembagian ulang train/val/test)
agar distribusi antar split lebih seimbang. Seluruh gambar diubah ukurannya
menjadi `224x224` piksel.

Total data yang digunakan berjumlah **3.286 gambar**, dengan rincian pembagian:
- **Train**: 2.513 gambar
- **Validation**: 386 gambar
- **Test**: 387 gambar

Kelas, urutan indeks (urut abjad, sesuai `ImageFolder`), serta distribusi jumlah gambar per split:

| Indeks | Kelas | Train | Validation | Test |
|---|---|---|---|---|
| 0 | `anthracnose_disease` | 424 | 62 | 63 |
| 1 | `canker_disease` | 427 | 65 | 65 |
| 2 | `mealybug_infestation` | 406 | 65 | 65 |
| 3 | `pink_disease` | 416 | 65 | 68 |
| 4 | `stem_blight` | 427 | 64 | 64 |
| 5 | `yellow_leaf` | 413 | 65 | 62 |

### Preprocessing & Augmentasi

- **Training (`train_tf`)**: `RandomResizedCrop(224, scale=(0.7, 1.0))`, `RandomHorizontalFlip(0.5)`, `RandomRotation(20)`, `ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2)`, konversi ke tensor, dan normalisasi ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Validation / Test / Inference (`eval_tf`)**: `Resize((224, 224))`, konversi ke tensor, dan normalisasi ImageNet.

## Model

- **Arsitektur**: `DurianLSNet` (dilatih dari awal tanpa bobot *pre-trained* di Google Colab)
  1. `stem`: `Conv2d(3 -> 32, k=3, s=2)` + `BatchNorm2d` + `ReLU`, `Conv2d(32 -> 64, k=3, s=1)` + `BatchNorm2d` + `ReLU`, dan `MaxPool2d(2, 2)`.
  2. `stage1`: `FeatureRefinementBlock` (`64 -> 128`, `expansion_ratio=2`, `dropout_rate=0.2`) yang terdiri dari *1x1 pointwise expand*, *3x3 depthwise convolution* + `Dropout2d`, `SEBlock` (*Squeeze-and-Excitation*, `reduction_ratio=4`), *1x1 projection*, dan `channel_shuffle(groups=2)`.
  3. `transition`: `Conv2d(128 -> 256, k=3, s=2)` + `BatchNorm2d` + `ReLU`.
  4. `stage2`: `FeatureRefinementBlock` (`256 -> 256`, `expansion_ratio=2`, `dropout_rate=0.2`, dengan *residual connection*).
  5. `last_conv`: `Conv2d(256 -> 512, k=1, s=1)` + `BatchNorm2d` + `ReLU`.
  6. **Classifier Head**: `AdaptiveAvgPool2d(1)` -> `Dropout(p=0.4)` -> `Linear(512, 6)`.
- **Input**: Gambar RGB `224x224`, dinormalisasi dengan mean dan std ImageNet.
- **Konfigurasi Training Final** (`adamw_mixup_cutmix_s42`):
  - **Optimizer**: `AdamW` (`max_lr = 0.01`, `weight_decay = 1e-2` pada bobot dan `0.0` pada bias/parameter 1D)
  - **Scheduler**: `OneCycleLR` (`max_lr=0.01`, `pct_start=0.3`, `div_factor=25.0`, `final_div_factor=1e4`)
  - **Epoch**: 50 (checkpoint terbaik berdasarkan *validation loss* terendah pada epoch ke-46)
  - **Batch Size**: 32
  - **Sampling & Regularisasi**: `WeightedRandomSampler` + augmentasi **MixUp / CutMix** (`RandomChoice([CutMix, MixUp])`)

### Hasil Evaluasi (Test Set)

Evaluasi pada test set (387 gambar) untuk model final (`adamw_mixup_cutmix_s42`):

| Metrik | Nilai |
|---|---|
| Akurasi | 0.8398 (83,98%) |
| Precision (Macro) | 0.8448 |
| Recall (Macro) | 0.8423 |
| Macro-F1 | 0.8390 |
| Weighted-F1 | 0.8372 |

Performa per kelas pada test set:

| Kelas | Precision | Recall | F1-Score | Jumlah Sampel (`n`) |
|---|---|---|---|---|
| `anthracnose_disease` | 0.9273 | 0.8095 | 0.8644 | 63 |
| `canker_disease` | 0.8312 | 0.9846 | 0.9014 | 65 |
| `mealybug_infestation` | 0.7778 | 0.7538 | 0.7656 | 65 |
| `pink_disease` | 0.8491 | 0.6618 | 0.7438 | 68 |
| `stem_blight` | 0.7297 | 0.8438 | 0.7826 | 64 |
| `yellow_leaf` | 0.9538 | 1.0000 | 0.9764 | 62 |

Perbandingan dengan eksperimen lain yang dievaluasi pada notebook (`REGULIZE_LSNET.ipynb`):

| Eksperimen | Optimizer & Strategi | Akurasi | Macro-F1 |
|---|---|---|---|
| `hybrid_plateau_combined_mixup_cutmix_s42` | Hybrid AdamW + SGD, MixUp/CutMix | 0.7933 | 0.7956 |
| `adamw_mixup_cutmix_s42` (Final) | AdamW + OneCycleLR, MixUp/CutMix | **0.8398** | **0.8390** |

## Bobot Model

Unduh `best.pth`: https://drive.google.com/file/d/1DsNIVmPCj6Aaql6kxhkylR_fmkmAqVUt/view?usp=sharing

Letakkan file tersebut di folder yang sama dengan `api.py`.

## Menjalankan Notebook (Training dan Evaluasi)

Notebook `REGULIZE_LSNET.ipynb` dikembangkan untuk **Google Colab** sehingga memakai path Google Drive
(`/content/drive/MyDrive/...`).

1. Buka file `REGULIZE_LSNET.ipynb` melalui Google Colab.
2. Ubah path dataset dan folder output (variabel seperti `BASE_DIR`, `SRC_ROOT`, `PROJ`, `ROOT`)
   sesuai lokasi dataset di Google Drive akun yang sama.
3. Jalankan cell secara berurutan: import dan persiapan data (termasuk *re-split* `stem_blight`),
   definisi arsitektur `DurianLSNet`, eksperimen training, lalu evaluasi pada test set.
4. Hasil training (`best.pth` dan grafik `training_curves.png`) tersimpan di folder output eksperimen.

## Menjalankan API

Prasyarat: Python 3.9 atau lebih baru.

Daftar dependency utama (`requirements.txt`):
- `torch>=2.0`
- `torchvision>=0.15`
- `fastapi>=0.110`
- `uvicorn>=0.29`
- `python-multipart>=0.0.9`
- `pillow>=10.0`

1. Buat dan aktifkan virtual environment:

   ```bash
   python -m venv venv
   venv\Scripts\activate          # Windows
   # source venv/bin/activate     # Mac/Linux
   ```

2. Install dependency:

   ```bash
   pip install -r requirements.txt
   ```

3. Pastikan `best.pth` berada satu folder dengan `api.py`.

4. Jalankan server:

   ```bash
   python -m uvicorn api:app --reload
   ```

5. API berjalan di `http://127.0.0.1:8000` (otomatis menggunakan GPU `cuda` jika tersedia, atau `cpu` jika tidak, serta telah mengaktifkan CORS untuk semua origin). Dokumentasi interaktif (Swagger UI) tersedia di `http://127.0.0.1:8000/docs`.

## Endpoint

| Method | Endpoint | Fungsi |
|---|---|---|
| `GET` | `/` | Cek status API dan device yang digunakan (`cuda` / `cpu`) |
| `GET` | `/classes` | Daftar dan jumlah kelas yang dikenali model |
| `POST` | `/predict` | Prediksi penyakit dari gambar |

### `GET /`

Contoh respons:

```json
{
  "status": "API jalan!",
  "device": "cpu"
}
```

### `GET /classes`

Contoh respons:

```json
{
  "num_classes": 6,
  "classes": [
    "anthracnose_disease",
    "canker_disease",
    "mealybug_infestation",
    "pink_disease",
    "stem_blight",
    "yellow_leaf"
  ]
}
```

### `POST /predict`

- **Body**: `form-data`, key `file` (tipe `File`, berisi gambar).
- **Query opsional**: `top_k` (integer >= 1, jumlah prediksi teratas yang dikembalikan, default `3`, maksimal sejumlah kelas yang tersedia).

Alur: gambar diterima dan dikonversi ke RGB, dipreprocessing (`resize` ke `224x224` dan normalisasi ImageNet),
diproses oleh model dalam mode `eval()`, lalu probabilitas dihitung dengan fungsi `softmax`.

Contoh respons:

```json
{
  "prediction": "yellow_leaf",
  "confidence": 0.9731,
  "top_k": [
    {"label": "yellow_leaf", "confidence": 0.9731},
    {"label": "canker_disease", "confidence": 0.0142},
    {"label": "pink_disease", "confidence": 0.0068}
  ],
  "probabilities": {
    "anthracnose_disease": 0.0021,
    "canker_disease": 0.0142,
    "mealybug_infestation": 0.0012,
    "pink_disease": 0.0068,
    "stem_blight": 0.0026,
    "yellow_leaf": 0.9731
  }
}
```

File yang bukan gambar yang valid akan ditolak dengan status `400` (`"File bukan gambar yang valid"`).

## Menguji API

**Postman**: method `POST`, URL `http://127.0.0.1:8000/predict`, tab Body, pilih
`form-data`, key `file` bertipe `File`, pilih gambar, lalu klik **Send**.

**Swagger**: buka `http://127.0.0.1:8000/docs`, pilih `POST /predict`, klik **Try it out**, pilih
gambar pada field `file`, lalu klik **Execute**.

**curl**:

```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@path/ke/gambar.jpg"
```

## Catatan

- Pengembangan ini dibantu AI generatif sebagai alat bantu (penjelasan konsep,
  debugging, dan dokumentasi). Seluruh isi dipahami dan dipertanggungjawabkan
  oleh kelompok.
