# Klasifikasi Penyakit Daun Durian dengan DurianLSNet

Proyek ini mengklasifikasikan gambar penyakit daun durian ke dalam 5 kelas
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
├── OPTIMIZE_LSNNET.ipynb   # Notebook eksperimen, training, optimasi, dan evaluasi (Google Colab)
├── requirements.txt        # Daftar dependency Python untuk menjalankan API
├── best.pth                # Bobot model terbaik (unduh terpisah, letakkan sejajar dengan api.py)
└── README.md               # Dokumentasi proyek
```

## Dataset

Dataset: *Durian Leaf Disease Dataset* https://www.kaggle.com/datasets/cthng123/durian-leaf-disease-dataset

Dataset berisi 5 kelas citra daun durian. Seluruh gambar berukuran `224x224` piksel.

Total data yang digunakan berjumlah **4.437 gambar**, dengan rincian pembagian:
- **Train**: 3.104 gambar
- **Validation**: 443 gambar
- **Test**: 890 gambar

Kelas, urutan indeks (urut abjad, sesuai `ImageFolder`), serta distribusi jumlah gambar per split:

| Indeks | Kelas | Train | Validation | Test | Total |
|---|---|---|---|---|---|
| 0 | `ALGAL_LEAF_SPOT` | 513 | 73 | 147 | 733 |
| 1 | `ALLOCARIDARA_ATTACK` | 639 | 91 | 183 | 913 |
| 2 | `HEALTHY_LEAF` | 683 | 97 | 196 | 976 |
| 3 | `LEAF_BLIGHT` | 655 | 94 | 188 | 937 |
| 4 | `PHOMOPSIS_LEAF_SPOT` | 614 | 88 | 176 | 878 |
| | **Total** | **3.104** | **443** | **890** | **4.437** |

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
  6. **Classifier Head**: `AdaptiveAvgPool2d(1)` -> `Dropout(p=0.4)` -> `Linear(512, 5)`.
- **Input**: Gambar RGB `224x224`, dinormalisasi dengan mean dan std ImageNet.
- **Konfigurasi Training Final** (`adamw_onecycle_s42`):
  - **Optimizer**: `AdamW` (`max_lr = 0.003`, `weight_decay = 1e-2`)
  - **Scheduler**: `OneCycleLR` (`max_lr=0.003`, `pct_start=0.3`, `div_factor=25.0`, `final_div_factor=1e4`)
  - **Loss**: `CrossEntropyLoss` dengan `label_smoothing=0.1`
  - **Epoch**: 200 (checkpoint terbaik berdasarkan *validation loss* terendah pada epoch ke-171)
  - **Batch Size**: 32
  - **Seed**: 42

### Hasil Evaluasi (Test Set)

Evaluasi pada test set (890 gambar) untuk model final (`adamw_onecycle_s42`):

| Metrik | Nilai |
|---|---|
| Akurasi | 0.9584 (95,84%) |
| Precision (Macro) | 0.9580 |
| Recall (Macro) | 0.9568 |
| Macro-F1 | 0.9573 |
| Weighted-F1 | 0.9584 |

Performa per kelas pada test set:

| Kelas | Precision | Recall | F1-Score | Jumlah Sampel (`n`) |
|---|---|---|---|---|
| `ALGAL_LEAF_SPOT` | 0.9448 | 0.9320 | 0.9384 | 147 |
| `ALLOCARIDARA_ATTACK` | 0.9465 | 0.9672 | 0.9568 | 183 |
| `HEALTHY_LEAF` | 0.9557 | 0.9898 | 0.9724 | 196 |
| `LEAF_BLIGHT` | 0.9783 | 0.9574 | 0.9677 | 188 |
| `PHOMOPSIS_LEAF_SPOT` | 0.9649 | 0.9375 | 0.9510 | 176 |

Perbandingan dengan eksperimen lain yang dievaluasi pada notebook (`OPTIMIZE_LSNNET.ipynb`):

| Eksperimen | Optimizer & Strategi | Akurasi | Macro-F1 |
|---|---|---|---|
| `baseline_adam_s42` | Adam, learning rate tetap, CrossEntropy | 0.9427 | 0.9415 |
| `adamw_onecycle_s42` (Final) | AdamW + OneCycleLR + label smoothing | **0.9584** | **0.9573** |
| `sam_combined_cutmix_200_s42` | SAM (AdamW) + OneCycleLR, Combined Loss, MixUp/CutMix | 0.9292 | 0.9277 |
| `baseline_mobilenet_v2_s42` | MobileNetV2 (pre-trained ImageNet), AdamW | 0.9449 | 0.9425 |

## Bobot Model

Unduh `best.pth` (bobot dari eksperimen `adamw_onecycle_s42`): https://drive.google.com/file/d/1DsNIVmPCj6Aaql6kxhkylR_fmkmAqVUt/view?usp=sharing

Letakkan file tersebut di folder yang sama dengan `api.py`.

## Menjalankan Notebook (Training dan Evaluasi)

Notebook `OPTIMIZE_LSNNET.ipynb` dikembangkan untuk **Google Colab** sehingga memakai path Google Drive
(`/content/drive/MyDrive/...`).

1. Buka file `OPTIMIZE_LSNNET.ipynb` melalui Google Colab.
2. Ubah path dataset dan folder output (variabel seperti `BASE_DIR`, `SRC_ROOT`, `PROJ`, `ROOT`)
   sesuai lokasi dataset di Google Drive akun yang sama.
3. Jalankan cell secara berurutan: import dan persiapan data, definisi arsitektur `DurianLSNet`,
   eksperimen training, lalu evaluasi pada test set. Sel pembuatan ulang split (*re-split*) hanya
   diperlukan jika memakai data mentah, karena dataset akhir sudah terbagi menjadi train, validation, dan test.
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
  "num_classes": 5,
  "classes": [
    "ALGAL_LEAF_SPOT",
    "ALLOCARIDARA_ATTACK",
    "HEALTHY_LEAF",
    "LEAF_BLIGHT",
    "PHOMOPSIS_LEAF_SPOT"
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
  "prediction": "HEALTHY_LEAF",
  "confidence": 0.9731,
  "top_k": [
    {"label": "HEALTHY_LEAF", "confidence": 0.9731},
    {"label": "LEAF_BLIGHT", "confidence": 0.0142},
    {"label": "ALGAL_LEAF_SPOT", "confidence": 0.0068}
  ],
  "probabilities": {
    "ALGAL_LEAF_SPOT": 0.0068,
    "ALLOCARIDARA_ATTACK": 0.0036,
    "HEALTHY_LEAF": 0.9731,
    "LEAF_BLIGHT": 0.0142,
    "PHOMOPSIS_LEAF_SPOT": 0.0023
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
