# Dokumentasi Implementasi AI — HAWANE

Paket ini berisi source code, model terlatih, dataset, dan dokumentasi implementasi
sistem klasifikasi kondisi ruangan berbasis AI.

## 1. Ringkasan Proyek

Sistem ini mengklasifikasikan kondisi ruangan menjadi tiga kelas:

- `Nyaman`
- `Kurang Nyaman`
- `Buruk`

Klasifikasi menggunakan tiga parameter sensor:

| Fitur | Tipe | Satuan |
|---|---|---|
| `temperature` | float | °C |
| `humidity` | float | % |
| `air_quality_ppm` | int | ppm |

Hasil prediksi digunakan untuk mengendalikan indikator LED, buzzer, dan memberikan
rekomendasi tindakan. Model disajikan melalui FastAPI dan dipantau melalui dashboard
web real-time yang dapat diintegrasikan dengan simulasi IoT Wokwi.

## 2. Struktur Paket

```text
SmartEnvironment_AI_Package/
├── train_model.py                 # Pelatihan & evaluasi model
├── app.py                         # Backend FastAPI
├── dashboard.html                 # Dashboard web real-time
├── test_api.py                    # Smoke test endpoint API
├── requirements.txt               # Dependensi Python
├── dataset_smart_environment.csv  # Dataset 1.500 baris
├── model_environment.joblib       # Model terbaik + metadata
├── evaluation_report.txt          # Laporan evaluasi lengkap
├── model_evaluation.png           # Confusion matrix & feature importance
└── README.md                      # Dokumen ini
```

Semua file sengaja ditempatkan dalam satu folder agar path yang digunakan `app.py`
dan `train_model.py` tetap valid tanpa perubahan kode.

## 3. Dataset dan Praproses

- Jumlah data: **1.500 baris**
- Missing values: **0**
- Distribusi kelas: **500 data per kelas** (seimbang)
- Data duplikat: **1 baris** (tetap dipertahankan; tidak material)
- Fitur: `temperature`, `humidity`, `air_quality_ppm`
- Target: `condition`

Pembagian data:

- `train_test_split` dengan rasio **80:20**
- `random_state=42`
- `stratify=y`
- Data train: **1.200 baris** (400 per kelas)
- Data test: **300 baris** (100 per kelas)

## 4. Model dan Hasil Evaluasi

Tiga model klasifikasi dibandingkan:

1. **Decision Tree Classifier**
2. **Random Forest Classifier** (`n_estimators=200`, `random_state=42`)
3. **K-Nearest Neighbors (KNN)** dengan `StandardScaler` di dalam `Pipeline`
   (`n_neighbors=5`)

| Model | Accuracy | Macro F1-Score |
|---|---:|---:|
| Decision Tree | 96,00% | 0,9602 |
| **Random Forest** | **97,00%** | **0,9700** |
| KNN | 93,00% | 0,9300 |

**Model terbaik: Random Forest**, dipilih berdasarkan Macro F1-Score tertinggi
(0,9700) dengan accuracy 97,00%.

Classification report dan confusion matrix lengkap untuk ketiga model tersedia di
`evaluation_report.txt`.

## 5. Feature Importance

Feature importance model Random Forest:

| Fitur | Importance |
|---|---:|
| `air_quality_ppm` | 0,3843 |
| `temperature` | 0,3513 |
| `humidity` | 0,2644 |

`air_quality_ppm` merupakan fitur paling berpengaruh dalam menentukan kondisi
ruangan pada model terbaik.

## 6. Backend API (FastAPI)

Model dimuat saat startup melalui lifespan. CORS diaktifkan untuk semua origin agar
dapat diakses dashboard maupun simulasi eksternal.

| Method | Endpoint | Fungsi |
|---|---|---|
| GET | `/health` | Status server, model, dan ukuran riwayat |
| POST | `/predict` | Prediksi kondisi ruangan |
| GET | `/latest` | Data terbaru + riwayat 20 pembacaan |
| GET | `/` | Dashboard monitoring real-time |
| GET | `/dashboard` | Alias dashboard |
| GET | `/docs` | Dokumentasi interaktif Swagger UI |

Contoh request `POST /predict`:

```json
{
  "temperature": 28.5,
  "humidity": 68.0,
  "air_quality_ppm": 450
}
```

Contoh response:

```json
{
  "condition": "Kurang Nyaman",
  "confidence": 96.5,
  "led_status": "YELLOW",
  "buzzer": false,
  "recommendation": "Ruangan mulai pengap/hangat. Disarankan membuka jendela atau menyalakan kipas/ventilasi."
}
```

Pemetaan aktuator dan rekomendasi:

| Kondisi | LED | Buzzer | Rekomendasi |
|---|---|---|---|
| `Nyaman` | `GREEN` | `false` | Kondisi ruangan optimal. Pertahankan sirkulasi udara saat ini. |
| `Kurang Nyaman` | `YELLOW` | `false` | Ruangan mulai pengap/hangat. Disarankan membuka jendela atau menyalakan kipas/ventilasi. |
| `Buruk` | `RED` | `true` | PERINGATAN: Kualitas udara buruk! Segera nyalakan exhaust fan dan keluar ruangan sementara. |

### Endpoint `/latest`

- Sebelum ada data: `status` bernilai `"waiting"`, `data` bernilai `null`, dan
  `history` berupa array kosong.
- Setelah ada data: `status` bernilai `"ok"`, berisi `data` terbaru dan `history`
  berisi maksimal 20 pembacaan terakhir (urut dari paling lama ke paling baru).
- Setiap entri riwayat memiliki `timestamp` waktu lokal berformat `HH:MM:SS`.

Riwayat disimpan di memori dan akan kosong kembali saat server di-restart.

## 7. Dashboard Real-Time

`dashboard.html` merupakan dashboard single-file yang memakai Tailwind CSS dan
Chart.js melalui CDN, tanpa build tools.

Fitur dashboard:

- Polling otomatis `/latest` setiap **2 detik**
- Tiga kartu metrik: suhu, kelembapan, kualitas udara
- Panel status AI: kondisi, confidence, indikator warna, LED, buzzer, rekomendasi
- Grafik tren 20 pembacaan sensor (Chart.js, dual-axis)
- Tabel 10 pembacaan terbaru
- State `MENUNGGU DATA` dan `OFFLINE`
- Tampilan responsif untuk desktop dan mobile

## 8. Cara Menjalankan

Jalankan dari dalam folder paket:

```bash
pip install -r requirements.txt
python train_model.py
uvicorn app:app --host 0.0.0.0 --port 8000
```

Akses:

- Dashboard: `https://rapen.pythonanywhere.com/`
- Dokumentasi API: `https://rapen.pythonanywhere.com/docs`
- Health check: `https://rapen.pythonanywhere.com/health`

Untuk Wokwi, arahkan HTTP request simulasi ke:

```text
hhttps://rapen.pythonanywhere.com/predict
```

Pastikan payload menggunakan format JSON dengan tiga field sensor di atas.

## 9. Pengujian

Jalankan smoke test:

```bash
python test_api.py
```

Pengujian mencakup:

- `GET /` dan `GET /dashboard` menyajikan dashboard HTML
- Status `waiting` pada `/latest` sebelum ada data
- Tiga skenario prediksi (`Nyaman`, `Kurang Nyaman`, `Buruk`)
- Format response dan pemetaan LED/buzzer
- Pembatasan riwayat maksimal 20 data

## 10. Artefak Model

`model_environment.joblib` menyimpan dictionary artifact berisi:

- `model`: estimator Random Forest terlatih
- `model_name`: `Random Forest`
- `features`: daftar fitur
- `classes`: kelas model
- `accuracy` dan `macro_f1`
- `trained_at`, `dataset`, `n_train`, `n_test`

Model dimuat oleh `app.py` saat startup dan digunakan untuk prediksi serta
perhitungan confidence melalui `predict_proba`.
