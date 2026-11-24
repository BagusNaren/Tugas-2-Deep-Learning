# Klasifikasi Penyakit Tanaman Durian dengan DurianLSNet

Proyek ini mengklasifikasikan gambar penyakit tanaman durian ke dalam 6 kelas
menggunakan arsitektur CNN ringan **DurianLSNet** (dilatih dari awal), lalu
menyediakan model tersebut sebagai API menggunakan **FastAPI**.

## Anggota Kelompok

- [I Gusti Bagus Narendratanaya Wiweka]      - [2405551007]
- [I Gde Made Fajar Harry Putra Utama]      - [2405551025]
- [Anak Agung Ngurah Figo Laksmana Saputra] - [2405551056]


## Dataset

Dataset: *Image Dataset of Ten Durian Diseases Captured* [ISI SUMBER/LINK].
Dari 10 kelas asli, proyek ini memakai 6 kelas. Untuk kelas `stem_blight`
dilakukan re-split (pembuangan duplikat dan pembagian ulang train/val/test)
agar distribusi antar split lebih seimbang. Seluruh gambar diubah ukurannya
menjadi 224x224.

Kelas dan urutan indeks (urut abjad, sesuai `ImageFolder`):

| Indeks | Kelas |
|---|---|
| 0 | anthracnose_disease |
| 1 | canker_disease |
| 2 | mealybug_infestation |
| 3 | pink_disease |
| 4 | stem_blight |
| 5 | yellow_leaf |

## Struktur Repository

```
.
├── api.py               # Source code API (FastAPI)
├── best.pth             # Bobot model terbaik (atau lihat link unduhan di bawah)
├── requirements.txt     # Dependency API
├── notebook/            # Notebook pengembangan model (Google Colab)
└── README.md
```

## Model

- Arsitektur: DurianLSNet (stem conv, Feature Refinement Block dengan
  depthwise convolution, SE block, dan channel shuffle, serta classifier linear).
- Input: gambar RGB 224x224, dinormalisasi dengan mean dan std ImageNet.
- Dilatih dari awal (tanpa pre-trained) di Google Colab.
- Konfigurasi training final: [ISI: optimizer, learning rate, epoch, batch size].

### Hasil Evaluasi (test set)

| Metrik | Nilai |
|---|---|
| Akurasi | [ISI] |
| Macro-F1 | [ISI] |

Perbandingan dengan baseline: [ISI hasil perbandingan].

## Bobot Model

Unduh `best.pth`: [ISI LINK GOOGLE DRIVE]

Letakkan file tersebut di folder yang sama dengan `api.py`.

## Menjalankan Notebook (Training dan Evaluasi)

Notebook dikembangkan untuk **Google Colab** sehingga memakai path Google Drive
(`/content/drive/MyDrive/...`).

1. Buka notebook di folder `notebook/` melalui Google Colab.
2. Ubah path dataset dan folder output (variabel seperti `DATA_ROOT`, `OUT_ROOT`)
   sesuai lokasi dataset di Drive akun yang sama.
3. Jalankan cell secara berurutan: import dan data, definisi arsitektur,
   training, lalu evaluasi.
4. Hasil training (`best.pth`) tersimpan di folder output.


## Menjalankan API

Prasyarat: Python 3.9 atau lebih baru.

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

5. API berjalan di `http://127.0.0.1:8000`. Dokumentasi interaktif (Swagger)
   tersedia di `http://127.0.0.1:8000/docs`.

## Endpoint

| Method | Endpoint | Fungsi |
|---|---|---|
| GET | `/` | Cek status API |
| GET | `/classes` | Daftar kelas yang dikenali model |
| POST | `/predict` | Prediksi penyakit dari gambar |

### POST `/predict`

- Body: `form-data`, key `file` (tipe File, berisi gambar).
- Query opsional: `top_k` (jumlah prediksi teratas, default 3).

Alur: gambar diterima, dipreprocessing (resize 224x224 dan normalisasi),
diproses model, lalu probabilitas dihitung dengan softmax.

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

File yang bukan gambar akan ditolak dengan status `400`.

## Menguji API

**Postman**: method POST, URL `http://127.0.0.1:8000/predict`, tab Body, pilih
form-data, key `file` bertipe File, pilih gambar, lalu Send.

**Swagger**: buka `/docs`, pilih `POST /predict`, klik Try it out, pilih
gambar, lalu Execute.

**curl**:

```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@path/ke/gambar.jpg"
```

## Catatan

- Pengembangan ini dibantu AI generatif sebagai alat bantu (penjelasan konsep,
  debugging, dan dokumentasi). Seluruh isi dipahami dan dipertanggungjawabkan
  oleh kelompok.
