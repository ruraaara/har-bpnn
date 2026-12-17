# Klasifikasi Aktivitas Manusia dengan Backpropagation Neural Network (BPNN)

Proyek akhir mata kuliah Jaringan Syaraf Tiruan (JST), Universitas Negeri Yogyakarta, 2026.

**Tim:** Andara Salbriya Utami dan Meiliani Wisudawaty Dorce Ayu Sahoe

Model Backpropagation Neural Network (BPNN), yaitu Multilayer Perceptron (MLP) yang dilatih dengan *backpropagation*, untuk mengenali enam aktivitas harian dari sensor smartphone: WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, dan LAYING.

## Hasil utama

Diuji pada 9 subjek yang tidak pernah dilihat model saat training:

| Metrik | Nilai |
|---|---|
| Akurasi | 0,9474 |
| Macro F1-score | 0,9474 |

| Kelas | Precision | Recall | F1-score |
|---|---|---|---|
| WALKING | 0,9386 | 0,9859 | 0,9617 |
| WALKING_UPSTAIRS | 0,9588 | 0,9384 | 0,9485 |
| WALKING_DOWNSTAIRS | 0,9679 | 0,9333 | 0,9503 |
| SITTING | 0,9258 | 0,9145 | 0,9201 |
| STANDING | 0,9002 | 0,9323 | 0,9160 |
| LAYING | 1,0000 | 0,9758 | 0,9877 |

![Confusion matrix pada data testing](figures/confusion_matrix_test.png)

Temuan utama:

- Hanya 2 dari 155 kesalahan yang menyeberang antara aktivitas statis (SITTING, STANDING, LAYING) dan aktivitas berjalan. Kesalahan lainnya terjadi di dalam kelompok yang sama.
- Pasangan yang paling sering tertukar adalah SITTING dan STANDING (41 dan 36 kesalahan).
- Kinerja tidak merata antar subjek. Subjek 10 hanya mencapai akurasi 0,8061 dan menyumbang 57 dari 155 kesalahan, termasuk seluruh 13 kesalahan LAYING yang diprediksi STANDING.

![Akurasi per subjek pada data testing](figures/akurasi_per_subjek.png)

## Dataset

[Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) dari UCI (University of California, Irvine) Machine Learning Repository (Anguita dkk., 2013).

- 10.299 observasi, 561 fitur numerik hasil ekstraksi sinyal accelerometer dan gyroscope, 6 kelas aktivitas.
- Pembagian bawaan dataset: 7.352 data training (21 subjek) dan 2.947 data testing (9 subjek).
- Dataset tidak disertakan di repositori ini. Unduh file zip-nya dari tautan di atas.

![Sebaran data training pada dua komponen utama](figures/pca_sebaran_kelas.png)

## Metode

1. **Pembagian data per subjek.** Data training dibagi menjadi 17 subjek training dan 4 subjek validation (subjek 1, 3, 25, 27), bukan acak per baris, karena jendela sinyal dari satu subjek saling tumpang tindih. Data testing memakai 9 subjek bawaan dataset. Notebook memeriksa bahwa tidak ada subjek yang sama antara training/validation dan testing.
2. **Preprocessing.** Label diubah menjadi one-hot encoding. Fitur distandardisasi dengan StandardScaler yang parameternya dihitung dari data training saja.
3. **Model awal.** Arsitektur 561 - 256 - 128 - 6, aktivasi ReLU (Rectified Linear Unit) dan Softmax, Dropout 0,3, optimizer Adam (learning rate 0,001), batch size 64, early stopping pada validation loss (patience 10).
4. **Tuning.** Random search 12 kombinasi (jumlah layer dan neuron, Dropout, learning rate, batch size), dipilih berdasarkan Macro F1-score validation. Konfigurasi terpilih: satu hidden layer 128 neuron, Dropout 0,5, learning rate 0,001, batch size 64.
5. **Evaluasi.** Accuracy, Macro F1-score, precision dan recall per kelas, confusion matrix, dan akurasi per subjek pada data testing.

![Kurva loss model awal dan model terbaik](figures/kurva_loss_awal_vs_terbaik.png)

## Cara menjalankan

1. Buka `HAR_BPNN.ipynb` di [Google Colab](https://colab.research.google.com/).
2. Simpan zip dataset di Google Drive pada `MyDrive/JST_proyek/human+activity+recognition+using+smartphones.zip`. Kalau file tidak ditemukan di lokasi itu, sel pertama akan meminta kamu mengunggahnya.
3. Jalankan semua sel secara berurutan.

Library yang dipakai tercantum di `requirements.txt` (Google Colab sudah menyediakan semuanya).

**Catatan reproduksi:** walaupun seed sudah ditetapkan (42), hasil antar sesi Colab dapat sedikit berbeda karena sebagian operasi TensorFlow tidak sepenuhnya deterministik. Pada percobaan sebelumnya akurasi testing 0,9389, sedangkan keluaran yang tersimpan di notebook ini 0,9474.

## Struktur repositori

```
├── HAR_BPNN.ipynb       notebook lengkap beserta keluarannya
├── requirements.txt     daftar library dan versinya
├── figures/             gambar hasil untuk README
└── README.md
```

## Referensi

- Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A public domain dataset for human activity recognition using smartphones. *Proceedings of ESANN 2013*, 437-442.
- Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research*, 13, 281-305.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR 2015*.
- Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533-536.
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research*, 15, 1929-1958.
