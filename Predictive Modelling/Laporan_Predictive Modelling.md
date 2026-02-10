# Laporan Proyek Machine Learning - Afifa Nur Mila

## Domain Proyek

Proyek ini bergerak dalam domain industri pangan, khususnya analisis kualitas susu. Kualitas susu sangat penting dalam rantai pasok industri makanan dan minuman karena berdampak langsung terhadap kesehatan konsumen, keamanan pangan, serta standar mutu industri. Dengan semakin berkembangnya teknologi, pengukuran kualitas susu kini dapat dilakukan secara otomatis menggunakan teknik machine learning, yang lebih cepat dan efisien dibandingkan metode manual.

Dataset yang digunakan mencakup berbagai parameter penting seperti pH, suhu, rasa, bau, lemak, kekeruhan, dan warna, yang semuanya merupakan indikator standar dalam penilaian mutu susu.

Memprediksi kualitas susu secara akurat memiliki nilai strategis dalam proses kontrol kualitas di industri. Menurut studi oleh Sah et al. (2020), machine learning dapat meningkatkan efektivitas deteksi mutu susu secara signifikan dibandingkan metode tradisional [1]. Selain itu, penelitian oleh Kandasamy et al. (2019) menunjukkan bahwa parameter seperti pH, bau, dan kandungan lemak memiliki pengaruh signifikan dalam menentukan kualitas susu [2].

Dengan demikian, penerapan model prediktif berbasis machine learning tidak hanya mempercepat proses, tetapi juga meningkatkan konsistensi dalam pengendalian kualitas produk susu.

**Referensi**

1. A. Sah, R. Tiwari, S. Mehta, “Milk Quality Prediction Using Supervised Learning Algorithms,” International Journal of Innovative Technology and Exploring Engineering, vol. 9, no. 1, pp. 1202–1207, 2020.
2. K. Kandasamy, R. S. Devi, “Analysis and Prediction of Milk Quality Using Machine Learning Techniques,” International Journal of Scientific & Technology Research, vol. 8, no. 10, pp. 3845–3849, 2019.

## Business Understanding

Proses klarifikasi masalah dimulai dari identifikasi pentingnya kualitas susu dalam industri pangan. Penilaian kualitas susu yang akurat sangat berperan dalam menjamin keamanan konsumsi dan efisiensi distribusi produk. Penilaian manual terhadap susu membutuhkan waktu dan bergantung pada observasi subjektif, sehingga dibutuhkan solusi otomatis yang cepat dan akurat.

Melalui pendekatan machine learning, kita dapat membangun model klasifikasi untuk memprediksi kualitas susu berdasarkan data sensorik dan kimiawi. Dalam konteks ini, business understanding mencakup perumusan masalah dan tujuan proyek yang ingin dicapai.

### Problem Statements

- Pernyataan Masalah 1: Bagaimana membangun model klasifikasi yang dapat memprediksi kualitas susu berdasarkan parameter seperti pH, suhu, rasa, bau, lemak, kekeruhan, dan warna?
- Pernyataan Masalah 2: Model machine learning mana yang memberikan performa terbaik dalam memprediksi kualitas susu?
- Pernyataan Masalah 3: Bagaimana evaluasi model dilakukan agar hasil prediksi dapat diandalkan dalam pengambilan keputusan industri?

### Goals

1. Mengembangkan Model Prediksi Kualitas Susu
   Membangun model machine learning yang mampu mengklasifikasikan kualitas susu ke dalam kategori low, medium, dan high secara otomatis dan efisien berdasarkan fitur-fitur seperti pH, suhu, rasa, bau, lemak, kekeruhan, dan warna.

2. Mencapai Akurasi dan Generalisasi yang Tinggi
   Mengoptimalkan model agar tidak hanya memberikan akurasi yang tinggi pada data pelatihan, tetapi juga memiliki kemampuan generalisasi yang baik pada data baru melalui proses evaluasi dan validasi yang tepat.

3. Mengevaluasi dan Membandingkan Berbagai Algoritma
   Menerapkan dan membandingkan beberapa algoritma klasifikasi seperti Decision Tree, Naive Bayes, dan SVM untuk menentukan model terbaik berdasarkan metrik evaluasi (accuracy, precision, recall, f1-score).

4. Mengidentifikasi Fitur Paling Berpengaruh
   Menentukan faktor-faktor utama yang paling mempengaruhi kualitas susu menggunakan analisis seperti feature importance agar hasil prediksi tidak hanya akurat, tetapi juga interpretable dan bermanfaat bagi pengambil keputusan.

### Solution statements

Dalam mencapai tujuan yang telah ditetapkan, perlu adanya pendekatan solusi yang harus dibuat, diantaranya:

1. Melakukan **Eksplorasi Data Analisis** untuk mengetahui karakteristik dari data, baik dengan statistik deskriptif atau visualisasi data dari setiap variabel yang terdapat dalam dataset.

2. Melakukan praproses data berdasarkan hasil validasi data, yang meliputi:

- Penangangan data _missing value_ jika ada
- Penanganan data outlier jika ada
- Normalisasi atau standarisasi data untuk variabel numerik
- Encoding variabel target atau variabel Y
- Encoding variabel kategorik menggunakan One hot Encoding
- Melakukan pembagian data training dan data testing

3. Mengimplementasikan algoritma machine learning seperti Decision Tree, Naive Bayes, dan Support Vector Machine (SVM) untuk membangun model klasifikasi yang mampu memprediksi kualitas susu ke dalam tiga kelas: low, medium, dan high, berdasarkan fitur-fitur numerik seperti pH, suhu, rasa, bau, lemak, kekeruhan, dan warna.

- Mengevaluasi performa model menggunakan metrik: accuracy, precision, recall, dan F1 score, serta confussion matrix.
- Memilih model terbaik berdasarkan hasil evaluasi untuk digunakan sebagai solusi akhir prediksi kualitas susu. Kriteria kesuksesan harus mencerminkan kualitas model dan kemudahan penerapan hasilnya. Beberapa metrik evaluasi meliputi:

  1.  **Akurasi Model**: Model harus mencapai akurasi prediksi minimal 80% untuk dianggap berhasil, hal ini ditujukan untuk memastikan bahwa model dapat mengidentifikasi kualitas susu dengan tepat.
  2.  **Precision dan Recall**: Precision mengukur proporsi susu yang diprediksi berada di kualitas tertentu, sedangkan recall mengukur seberapa baik model. Kedua metrik ini penting untuk memastikan model yang dibentuk.
  3.  **F1-Score**: Menggunakan F1-score untuk menyeimbangkan antara precision dan recall, memberikan metrik yang lebih holistik ketika model menghadapi data yang tidak seimbang.
  4.  **Waktu Pemrosesan**: Model harus dapat memberikan hasil prediksi dalam waktu yang efisien serta memungkinkan aplikasi model dalam skala besar untuk analisis data secara cepat.
  5.  **Kemudahan Implementasi**: Model yang dihasilkan harus mudah diintegrasikan dalam sistem yang ada, memungkinkan penggunaan hasilnya dalam penelitian lebih lanjut atau dalam aplikasi berbasis data.

## Data Understanding

Data yang digunakan merupakan Dataset Milk Quality yang bersumber dari Kaggle, dapat diakses pada link berikut:
https://www.kaggle.com/datasets/cpluzshrijayan/milkquality/code?datasetId=2380569&sortBy=voteCount

Dataset Milk Quality dirancang untuk memprediksi kualitas susu berdasarkan sejumlah parameter penting yang memengaruhi standar kualitas. Mengetahui kualitas susu sangat penting karena berkaitan dengan kesehatan konsumen, keamanan pangan, dan kepercayaan terhadap produk. Oleh karena itu, pengembangan model machine learning yang mampu memprediksi kualitas susu sangat berguna dalam industri susu untuk mempercepat penilaian kualitas.

![Info Dataset](image-3.png)

Berdasarkan hasil eksplorasi awal, dataset Milk Quality memiliki sejumlah 1059 baris dan 8 kolom atau variabel. Setiap baris dalam dataset menggambarkan kualitas susu dengan ciri-ciri yang direpresentasikan oleh variabel lainnya. Dapat diketahui juga bahwa dalam dataset tersebut tidak terdapat _missing value_.

### Variabel-variabel yang terdapat dalam dataset Milk Quality adalah sebagai berikut:

1. Numerik (float64 atau int64):

- pH : Variabel ini mengukur tingkat keasaman atau kebasaan susu. pH yang tidak normal dapat mengindikasikan adanya masalah dalam kualitas susu, seperti fermentasi atau kontaminasi.
- _Temprature_(Suhu) :Variabel ini mengukur suhu susu yang sangat penting untuk memastikan kesegaran dan kualitas susu. Suhu yang terlalu tinggi atau rendah dapat mempengaruhi rasa dan kualitas keseluruhan susu.

2. Nominal :

- _Colour_(Warna): Variabel ini mengukur warna susu. Warna susu yang baik biasanya berwarna putih atau krem, sementara susu yang mengandung kontaminasi atau telah terkontaminasi dapat memiliki warna yang tidak wajar.

3. Kategorikal (object):

- _Taste_ (Rasa) :Variabel ini menunjukkan kualitas rasa susu dalam bentuk kategorikal. Rasa merupakan salah satu indikator penting dalam menentukan kualitas susu yang layak dikonsumsi.
- _Odor_ (Bau) :Variabel ini mengukur kualitas bau susu. Bau susu yang tidak segar atau terkontaminasi dapat mengindikasikan bahwa susu tersebut sudah tidak layak konsumsi.
- _Fat_ (Lemak) :Variabel ini menunjukkan kandungan lemak dalam susu, yang berfungsi untuk menentukan kadar kelezatan dan kepadatan susu.Kandungan lemak yang tepat adalah faktor penting dalam menilai kualitas susu, terutama untuk produk susu olahan.
- _Turbidity_ (Kekeruhan) : Variabel ini mengukur tingkat kekeruhan susu. Kekeruhan yang tinggi dapat menunjukkan adanya partikel padat atau kontaminasi dalam susu.
- _Grade_ (variabel y)(Kualitas):Variabel target ini mengklasifikasikan kualitas susu berdasarkan kombinasi dari semua parameter di atas. Grade ini sangat penting untuk pengklasifikasian susu yang akan diproduksi dan dipasarkan.

**Ekplorasi Data Analisis**

Pada tahap ini, dilakukan analisis eksploratif untuk memahami struktur data, mengidentifikasi pola-pola penting, serta mengetahui hubungan antar fitur guna mendukung prediksi kualitas susu.

**Distribusi Variabel Numerik**
Mengetahui distribusi dari variabel numerik untuk dapat melakukan penanganan data apabila asumsi-asumsi untuk analisis data tidak terpenuhi.
![Distribusi variabel numerik](image-4.png)

Berdasarkan plot histogram dapat dilihat bahwa semua variabel numerik memiliki distribusi tidak normal karena data tidak menyebar secara merata (distribusi data tidak simetris).

**Cek Outlier**

Cek Outlier dengan visualisasi boxplot.

![Cek Outlier](image-5.png)

Ada tidaknya outlier dapat dilihat melalui box plot. Ditampilkan box plot dengan tipe data numerik. Terlihat bahwa terdapat beberapa variabel yang memiliki outlier, diantaranya yaitu variabel pH dan Temperature (suhu).

**Cek Multikolinieritas**

Cek Multikolinieritas dilakukan untuk mengetahui apakah antar variabel independen yang bertipe numerik memiliki hubungan linier atau tidak.

![Nilai VIF](image-6.png)

Untuk tipe data numerik seperti pH dan Temprature dicek ada tidaknya multikolinieritas antar kedua variabel dengan menggunakan nilai VIF. Pada output menampilkan nilai VIF dari kedua variabel numerik. Kedua variabel numerik memiliki nilai VIF > 10 yang menandakan bahwa terjadi multikolinieritas sehingga kedua variabel dihapus dari analisis. Namun, setelah dilakukan pemodelan dengan menghilangkan kedua variabel tersebut diperoleh akurasi yang rendah. Maka dari itu dilakukan pemodelan kembali dengan mengikutsertakan kedua variabel yang sudah distandarisasi dan diperoleh kesimpulan bahwa tidak adanya multikolinieritas antar kedua variabel.

**Distribusi Variabel Dependen**

Mengetahui distribusi dari variabel target untuk dapat melakukan penanganan data apabila asumsi-asumsi untuk analisis data tidak terpenuhi.

![Gambar 2](image.png)

Berdasarkan gambar 2 tersebut dapat diketahui bahwa variabel target (grade) memiliki 3 kelas dengan proporsi data yang tidak seimbang.

### Key Insight dari Analisis Eksplorasi Data

Berdasarkan analisis eksplorasi data yang telah dilkaukan, terdapat beberapa insight penting yang diperoleh, yaitu:

1. **Ketidakseimbangan Kelas**: Terdapat ketidakseimbangan kelas pada variabel target, namun tidak dilakukan penanganan lebih lanjut terkait ketidakseimbangan kelas ini.
2. **Multikolinieritas**: Terdapat multikolinieritas antar variabel numerik
3. **No Missing Value**: Tidak terdapat nilai kosong dalam dataset
4. **Outlier** : Terdapat outlier dalam dataset.

## Data Preparation

Pada tahap ini, kita akan memeriksa kelengkapan data dan kualitas data secara keseluruhan. Validasi ini penting untuk memastikan bahwa data siap digunakan untuk analisis lebih lanjut dan pengembangan model prediktif. Langkah-langkah yang akan diambil adalah:
Berdasarkan hasil analisis yang dilakukan, dapat diketahui bahwa:

1. Kelengkapan Data
   Missing Values: Berdasarkan grafik yang menampilkan missing values, dapat dilihat bahwa tidak terdapat missing value di semua variabel.

   ![Missing Value](image-1.png)

2. Inconsistencies
   Negative Values: Tidak ada nilai negatif atau nilai tidak wajar pada. Sehingga tidak diperlukan tindakan tambahan.

   ![Inconsistence](image-7.png)

Berdasarkan hasil validasi, data yang akan dianalisis tidak terdapat missing values dan data sudah konsisten untuk digunakan dalam pengembangan model prediktif. Sehingga tidak diperlukan penanganan lebih lanjut.

**Handling Outlier**

Dilakukan identifikasi baris mana saja yang memiliki outlier dengan IQR, diperoleh bahwa terdapat 379 outlier pada variabel pH dan 103 outlier pada variabel Temperature. Namun, tidak dilakukan penanganan outlier untuk tetap mempertahankan keutuhan data supaya hasil prediksi tetap dapat mempresentasikan dengan baik.

### Transformasi Data

Proses transformasi data yang telah dilakukan melibatkan beberapa langkah penting untuk mempersiapkan data yang siap digunakan dalam model prediktif. Berikut adalah rincian dokumentasi dari setiap langkah transformasi yang dilakukan:

1. One-Hot Encoding untuk Variabel Kategorikal
   Encode variabel kategorik dilakukan pada variabel Colour, karena pada variabel Colour memiliki lebih dari 2 kategori data, sedangkan untuk variabel kategorik lain memiliki 2 kategori data sehingga tidak perlu dilakukan encoding.

- Colour: Diubah menjadi kolom Colour_245,Colour_246,Colour_247,Colour_248,Colour_250,Colour_253,Colour_254,Colour_255

2. Standarisasi untuk Variabel Numerik

- Fitur yang Dinormalisasi yaitu pH dan Temperature telah dinormalisasi menggunakan StandardScaler.
- Tujuan Normalisasi: Mengubah skala data agar memiliki mean 0 dan sd 1, diharapkan dapat meningkatkan performa dari model.
- Metode: Fitur tersebut dinormalisasi agar memiliki nilai rata-rata 0 dan standar deviasi 1.

3. Transformasi Variabel Dependen
   Variabel dependen (class) perlu dilakukan transformasi dari string ke numerik dan sebaliknya untuk variabel 'Grade', dilakukan menggunakan teknik yang disebut mapping atau encoding.

- Dependent Variable: class
- Kelas yang diubah :

```
map_class = {'low': 0, 'medium': 1, 'high':2}
inverse_class = {0:'low', 1:'medium', 2:'high'}
```

4. Hasil Akhir

- Dataset Tertransformasi: Dataset yang sudah diubah siap digunakan untuk pengembangan model prediktif dengan semua variabel yang relevan dan telah melalui proses transformasi yang sesuai.

**Multikolinieritas**

Berdasarkan proses transformasi data yang telah dilakukan, yaitu standarisasi untuk variabel numerik, diperoleh bahwa tidak terdapat multikolinieritas antar variable numerik, dengan nilai VIF variabel pH sebesar 1.063 dan nilai VIF variabel Temperature sebesar 1.063. Kedua variabel numerik memiliki nilai VIF < 10 yang menandakan bahwa tidak terjadi multikolinieritas.

**Train Test Split Data**

Sebelum melakukan pemodelan data, perlu dilakukan pembagian data atau train test split dengan proporsi 80% data training dan 20% data testing.

## Modeling

Tahapan ini membahas proses pemodelan yang digunakan untuk memprediksi Kualitas Susu berdasarkan fitur-fitur yang tersedia dalam dataset. Beberapa algoritma machine learning dipilih dan dibandingkan berdasarkan akurasi serta performa prediksi secara keseluruhan.

Berdasarkan karakteristik data dan tujuan prediksi Kualitas Susu, berikut adalah beberapa algoritma yang dapat dipertimbangkan:

- **Naive-bayes**: algoritma klasifikasi berbasis probabilitas yang menggunakan Teorema Bayes dan mengasumsikan bahwa semua fitur saling independen (meskipun sering kali tidak demikian). Algoritma ini menghitung probabilitas suatu kelas berdasarkan fitur yang diberikan dan memilih kelas dengan probabilitas tertinggi. Karena sifatnya yang sederhana dan cepat, Naive Bayes banyak digunakan dalam klasifikasi teks seperti analisis sentimen atau filter spam. Namun, asumsi independensi fitur dapat menjadi kelemahan jika terdapat hubungan kuat antar-fitur dalam data.

Parameter yang digunakan adalah default, karena tidak diinisialisasi dnegan parameter khusus.

```
gnb = GaussianNB()
gnb.fit(X_train, y_train)
```

- **Decision Tree**: Decision Tree adalah algoritma klasifikasi yang menggunakan struktur pohon untuk membuat keputusan berdasarkan fitur dalam dataset. Algoritma ini membagi dataset ke dalam subset yang lebih kecil dengan memaksimalkan informasi yang diperoleh (information gain) atau meminimalkan impurity, menggunakan metode seperti Gini Index atau Entropy. Hasilnya divisualisasikan dalam bentuk pohon dengan simpul internal sebagai fitur, cabang sebagai keputusan, dan daun sebagai hasil. Meski mudah dipahami dan cocok untuk data kategorikal maupun kontinu, Decision Tree rentan terhadap overfitting, terutama jika pohonnya terlalu dalam atau kompleks.

Parameter yang digunakan adalah `random_staet=42`

```
dtc = DecisionTreeClassifier(random_state=42)
dtc.fit(X_train, y_train)
```

- **SVM**: Algoritma klasifikasi yang bertujuan menemukan hyperplane terbaik untuk memisahkan kelas dalam dataset. Hyperplane adalah garis atau permukaan yang memaksimalkan margin, yaitu jarak antara hyperplane dan titik data terdekat dari setiap kelas (support vectors). Untuk data yang tidak dapat dipisahkan secara linear, SVM menggunakan kernel trick untuk memetakan data ke ruang berdimensi lebih tinggi. Algoritma ini sangat efektif untuk dataset berdimensi tinggi dan data dengan margin pemisahan yang jelas, namun memerlukan waktu komputasi tinggi untuk dataset besar dan memerlukan tuning parameter yang kompleks.

Parameter yang digunakan adalah `random_staet=42`

```
svm = SVC(random_state=42)
svm.fit(X_train, y_train)
```

**Model Terbaik**
Model terbaik yaitu model Decision Tree menunjukkan kinerja yang sangat baik dalam mengklasifikasikan data ini. Nilai precision, recall, dan F1-score yang tinggi di setiap kelas mengindikasikan bahwa model mampu membedakan kelas High, Low, dan Medium secara akurat. Tingkat akurasi sebesar 99% menunjukkan bahwa model ini hampir tidak melakukan kesalahan prediksi.

## Evaluation

Metrik evaluasi yang dapat digunakan untuk mengukur performa model meliputi:

- Accuracy yang digunakan untuk mengukur seberapa sering model memberikan prediksi yang benar mengenai kualitas susu.
- Precision (macro) adalah kemampuan model untuk mengidentifikasi semua kategori kualitas susu dari beberapa variabel.
- Recall (macro) adalah kemampuan model untuk menangkap kesalahan negatif dari keseluruhan kategori kualitas susu berdasarkan variabelnya.
- F1-Score (macro) digunakan untuk mengukur keseimbangan antara precision dan Recall.

**1. Interpretasi Metrik untuk Setiap Kelas dengan Model Naive Bayes**

High (Kualitas Tinggi):

- Precision: 0.64 menunjukkan bahwa dari semua prediksi kelas High, hanya 64% yang benar-benar High. Ini menunjukkan bahwa model sering salah memprediksi kelas lain sebagai High.
- Recall: 1.00 berarti semua data sebenarnya High berhasil diprediksi dengan benar oleh model.
- F1-Score: 0.78 menunjukkan keseimbangan antara precision dan recall untuk kelas ini, mencerminkan performa yang cukup baik.

Low (Kualitas Rendah):

- Precision: 0.87 menunjukkan bahwa 87% dari prediksi Low benar-benar akurat.
- Recall: 0.95 berarti 95% dari data sebenarnya Low berhasil diprediksi oleh model.
- F1-Score: 0.91 mengindikasikan performa yang sangat baik untuk kelas ini, karena precision dan recall hampir seimbang.

Medium (Kulitas Sedang)

- Precision: 1.00 menunjukkan bahwa semua prediksi kelas Medium benar-benar akurat.
- Recall: 0.60 berarti hanya 60% dari data sebenarnya Medium yang berhasil diprediksi dengan benar.
- F1-Score: 0.75 menunjukkan performa cukup baik, meskipun recall lebih rendah dibanding precision.

**2. Analisis Keseluruhan**

- Model memiliki akurasi keseluruhan sebesar 82%, yang berarti 82% dari semua prediksi model benar.

Macro Average:

- Precision: 0.84 menunjukkan rata-rata kemampuan model dalam memberikan prediksi yang benar untuk semua kelas.
- Recall: 0.85 menunjukkan rata-rata kemampuan model dalam menangkap semua data sebenarnya dari setiap kelas.
- F1-Score: 0.81 mencerminkan keseimbangan rata-rata antara precision dan recall untuk semua kelas.

Weighted Average

Memperhitungkan jumlah data (support) di setiap kelas, menunjukkan performa model secara keseluruhan dengan nilai precision, recall, dan F1-score masing-masing 0.87, 0.82, dan 0.82.

**3. Rekomendasi**:

- Dapat menggunakan metode seperti Grid Search untuk mengoptimalkan parameter model Naive Bayes.
- Menggabungkan Naive Bayes dengan algoritma lain, seperti Decision Tree atau SVM, untuk menangani keterbatasan pada kelas tertentu.

**1. Interpretasi Metrik untuk Setiap Kelas dengan Model Decision Tree**

High (Kualitas Tinggi):

- Precision: 1.00 menunjukkan bahwa semua prediksi model untuk kelas High benar-benar akurat.
- Recall: 0.98 berarti 98% dari data sebenarnya High berhasil diprediksi dengan benar oleh model.
- F1-Score: 0.99 mencerminkan keseimbangan sempurna antara precision dan recall, menunjukkan performa yang sangat baik.

Low (Kualitas Rendah):

- Precision: 1.00 menunjukkan semua prediksi model untuk kelas Low benar.
- Recall: 0.99 berarti hampir semua data sebenarnya Low berhasil diprediksi oleh model.
- F1-Score: 0.99 menunjukkan performa yang konsisten dan sangat baik untuk kelas ini.

Medium (Kulitas Sedang)

- Precision: 0.98 menunjukkan bahwa 98% dari prediksi kelas Medium benar.
- Recall: 1.00 berarti semua data sebenarnya Medium berhasil diprediksi oleh model.
- F1-Score: 0.99 menunjukkan performa yang sangat baik, dengan recall sedikit lebih unggul daripada precision.

**2. Analisis Keseluruhan**

- Model memiliki akurasi keseluruhan sebesar 99%, menunjukkan bahwa hampir semua prediksi model benar.

Macro Average:

- Precision: 0.99 menunjukkan kemampuan model yang sangat tinggi dalam memprediksi dengan benar untuk semua kelas tanpa memperhatikan ukuran kelas.
- Recall: 0.99 menunjukkan model mampu menangkap hampir semua data sebenarnya di setiap kelas.
- F1-Score: 0.99 mencerminkan keseimbangan rata-rata antara precision dan recall untuk semua kelas.

Weighted Average

Memperhitungkan jumlah data (support) di setiap kelas, nilai precision, recall, dan F1-score yang masing-masing 0.99 menunjukkan performa yang sangat baik secara keseluruhan.

**3. Rekomendasi**:

- Bandingkan performa Decision Tree dengan algoritma lain seperti Random Forest atau SVM untuk memastikan hasil terbaik.

**4. Kesimpulan**

Model Decision Tree memberikan performa yang hampir sempurna untuk klasifikasi data ini. Precision, recall, dan F1-score tinggi pada semua kelas menunjukkan bahwa model dapat membedakan kelas High, Low, dan Medium dengan sangat baik. Akurasi 99% menunjukkan bahwa model ini hampir tidak melakukan kesalahan.

**1. Interpretasi Metrik untuk Setiap Kelas dengan Model Support Vector Machine**

High (Kualitas Tinggi):

- Precision: 0.79 menunjukkan bahwa 79% dari prediksi model untuk kelas High benar. Hal ini mengindikasikan model masih sering salah memprediksi kelas lain sebagai High.
- Recall: 1.00 berarti model berhasil mengidentifikasi semua data sebenarnya High. Tidak ada data High yang terlewatkan oleh model.
- F1-Score: 0.88 menunjukkan keseimbangan antara precision dan recall, dengan performa yang cukup baik meski precision lebih rendah.

Low (Kualitas Rendah):

- Precision: 1.00 menunjukkan bahwa semua prediksi untuk kelas Low benar-benar akurat.
- Recall: 0.97 berarti 97% dari data sebenarnya Low berhasil diprediksi dengan benar, dengan sedikit data Low yang salah diklasifikasikan sebagai kelas lain.
- F1-Score: 0.99 mencerminkan performa yang sangat baik dan hampir sempurna untuk kelas ini.

Medium (Kulitas Sedang)

- Precision: 1.00 menunjukkan bahwa semua prediksi kelas Medium benar.
- Recall: 0.87 berarti hanya 87% dari data sebenarnya Medium yang berhasil dikenali dengan benar oleh model. Model cenderung salah mengklasifikasikan beberapa data Medium ke kelas lain.
- F1-Score: 0.93 mencerminkan performa yang baik meskipun recall lebih rendah dibanding precision.

**2. Analisis Keseluruhan**

- Model memiliki akurasi keseluruhan sebesar 94%, menunjukkan bahwa 94% dari semua prediksi model benar.

Macro Average:

- Precision: 0.93 menunjukkan kemampuan rata-rata model dalam memberikan prediksi yang benar untuk semua kelas.
- Recall: 0.95 menunjukkan bahwa model berhasil menangkap sebagian besar data sebenarnya di semua kelas.
- F1-Score: 0.93 mencerminkan keseimbangan rata-rata antara precision dan recall untuk semua kelas.

Weighted Average

Nilai precision, recall, dan F1-score masing-masing sebesar 0.95, 0.94, dan 0.94 menunjukkan performa model secara keseluruhan sangat baik, dengan mempertimbangkan distribusi data pada setiap kelas.

**3. Rekomendasi**:

- Bandingkan performa SVM dengan algoritma lain seperti Random Forest atau Decision Tree untuk memastikan hasil terbaik.

**4. Kesimpulan**

Model SVM memiliki performa yang sangat baik secara keseluruhan, dengan akurasi 94%. Kinerja untuk kelas Low sangat baik (F1-score 0.99), diikuti oleh Medium dan High. Meski begitu, precision yang lebih rendah pada kelas High (0.80) menunjukkan bahwa model masih cenderung salah mengklasifikasikan data kelas lain sebagai High. Kinerja pada kelas Medium juga menunjukkan recall yang relatif lebih rendah (0.87), yang berarti beberapa data sebenarnya Medium salah diprediksi.

**Akurasi**

1. **Naive-Bayes (Accuracy: 82.08%)**

Model ini memiliki akurasi 82.08%, yang cukup baik untuk klasifikasi dasar. Gaussian Naive Bayes bekerja dengan asumsi independensi antar fitur dan distribusi data berbentuk Gaussian (Normal). Akurasi ini menunjukkan bahwa model dapat menangani dataset dengan baik, meskipun tidak seoptimal model lainnya seperti Decision Tree atau SVM. 2. **Decision Tree (Accuracy: 99.06%)**

Model Decision Tree menunjukkan performa sangat tinggi dengan akurasi 99.06%. Hasil ini menunjukkan bahwa Decision Tree sangat mampu menangkap pola dalam dataset dan memisahkan kelas dengan sangat baik. 3. **SVM (Accuracy: 93.87)**

Model SVM menunjukkan akurasi 93.87%, yang lebih tinggi dibandingkan Gaussian Naive Bayes tetapi sedikit lebih rendah dari Decision Tree. SVM dikenal bekerja sangat baik pada dataset dengan margin yang jelas antara kelas, sehingga performa ini menunjukkan bahwa model cukup optimal dalam memisahkan kelas berdasarkan fitur.

## Kesimpulan

Berdasarkan hasil evaluasi akurasi tiga model klasifikasi (Naive-Bayes, Decision Tree Classifier, dan Support Vector Machine), berikut adalah kesimpulan yang dapat diambil:

1. Naive-Bayes (Akurasi: 82.08%)

- Model ini menunjukkan performa yang cukup baik dengan akurasi 82.08%, namun memiliki akurasi terendah dibandingkan dua model lainnya.
- Naive-Bayes cocok untuk pendekatan sederhana, tetapi performanya lebih rendah dibandingkan kedua model lainnya.
- Model Naive Bayes sederhana dan cepat dalam proses komputasi, tetapi asumsi independensi antar fitur mungkin tidak sepenuhnya sesuai dengan dataset ini, yang dapat memengaruhi akurasi.

Hasil **confusion matrix** dari model Naive Bayes menunjukkan bahwa model ini memiliki performa yang sangat baik dalam mengklasifikasikan data dengan label low dan medium, di mana masing-masing 48 dan 74 data berhasil diklasifikasikan dengan benar tanpa banyak kesalahan. Namun, untuk data dengan label high, model mengalami kesulitan yang cukup signifikan, dengan 23 data salah diklasifikasikan sebagai low dan 11 data salah diklasifikasikan sebagai medium. Hal ini menunjukkan bahwa model kesulitan membedakan kelas high dari kelas lainnya.

2. Decision Tree (Akurasi: 99.06%)

- Decision Tree adalah model dengan performa tertinggi, mencapai akurasi 99.06%.
- Hasil ini menunjukkan bahwa model ini sangat efektif dalam memisahkan kelas berdasarkan pola dalam data. Namun, performa yang terlalu tinggi bisa mengindikasikan overfitting, sehingga penting untuk menguji model dengan data baru atau menggunakan validasi silang untuk memastikan generalisasi.
- Decision Tree adalah model yang paling akurat, tetapi evaluasi lebih lanjut diperlukan untuk mengidentifikasi potensi overfitting.

Berdasarkan **confusion matrix** hasil model Decision Tree Classifier, model ini menunjukkan performa yang sangat baik dalam mengklasifikasikan data ke dalam tiga kelas: low, medium, dan high. Sebanyak 47 data low berhasil diklasifikasikan dengan benar, hanya 1 data yang salah diklasifikasikan sebagai high. Untuk kelas medium, model berhasil memprediksi 77 data dengan benar, dan hanya 1 data yang salah diklasifikasikan sebagai high. Sementara itu, semua data kelas high (sebanyak 86 data) berhasil diklasifikasikan dengan sempurna tanpa ada kesalahan. Secara keseluruhan, model Decision Tree Classifier ini memiliki akurasi yang sangat tinggi, dengan kesalahan klasifikasi yang sangat minim.

3. SVM (Akurasi: 93.87%)

- SVM memiliki akurasi 93.87%, yang lebih baik dari Naive Bayes tetapi sedikit lebih rendah dari Decision Tree.
- Model ini bekerja baik dalam menangani dataset dengan margin antar kelas yang jelas, sehingga memberikan hasil yang stabil dan cenderung lebih generalizable dibandingkan Decision Tree.
- SVM memberikan keseimbangan yang baik antara akurasi dan stabilitas, menjadikannya alternatif yang lebih aman untuk generalisasi pada data baru.

Berdasarkan **confusion matrix** hasil model SVM, model ini menunjukkan performa yang baik dalam mengklasifikasikan data ke dalam tiga kelas: low, medium, dan high. Semua data kelas low (48 data) berhasil diklasifikasikan dengan benar tanpa kesalahan. Untuk kelas medium, model juga memiliki akurasi tinggi dengan 76 data diklasifikasikan dengan benar, hanya 2 data yang salah diklasifikasikan sebagai low. Namun, untuk kelas high, terdapat 11 data yang salah diklasifikasikan sebagai low, meskipun 75 data berhasil diklasifikasikan dengan benar. Secara keseluruhan, model memiliki performa yang baik, terutama pada kelas low dan medium.

4. Kesimpulan Akhir

- Naive Bayes kurang ideal untuk dataset ini, karena performanya lebih rendah dibandingkan kedua metode lainnya.
- Decision Tree adalah metode terbaik jika prioritas utama adalah performa pada dataset saat ini.
- SVM disarankan untuk implementasi di dunia nyata atau pada dataset baru karena kemampuannya yang lebih baik dalam generalisasi.
