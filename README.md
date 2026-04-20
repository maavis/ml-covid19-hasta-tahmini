# 🦠 COVID-19 Yoğun Bakım (ICU) İhtiyacı Tahmin Modeli

Bu proje, Kaggle üzerinden sağlanan kapsamlı bir COVID-19 veri setini kullanarak, hastaların klinik bulgularına ve demografik özelliklerine göre **Yoğun Bakım Ünitesine (ICU)** alınıp alınmayacağını tahmin eden uçtan uca bir makine öğrenmesi boru hattıdır (pipeline).

## 📊 Proje Özeti
Proje kapsamında veri ön işleme, keşifsel veri analizi (EDA), özellik ölçeklendirme (Feature Scaling) ve modelleme adımları uygulanmıştır. Büyük veri seti optimize edilerek model eğitim süreleri iyileştirilmiş; Random Forest, Logistic Regression ve ileri seviye bir topluluk (ensemble) modeli olan **Gradient Boosting** algoritmalarının performansları karşılaştırılmıştır.

## 🛠️ Kullanılan Teknolojiler
* **Programlama Dili:** Python 3
* **Veri Manipülasyonu & Analizi:** Pandas, NumPy
* **Makine Öğrenmesi Kütüphanesi:** Scikit-Learn
* **Veri Görselleştirme:** Matplotlib, Seaborn

## 🧹 Veri Ön İşleme (Data Preprocessing) Adımları
Veri seti üzerinde modellerin sağlıklı çalışabilmesi için aşağıdaki adımlar izlenmiştir:
1. **Hedef Değişken Filtrelemesi:** `ICU` (Yoğun Bakım) sütununda bulunan ve "eksik veri" anlamına gelen 97, 98, 99 gibi değerler temizlenmiş; yalnızca `1` (Evet) ve `2` (Hayır) etiketleri bırakılmıştır.
2. **Tip Dönüşümü & Temizlik:** Algoritmaların matematiksel hesaplamaları yapabilmesi için tarih ve metin formatındaki (`object` tipli) sütunlar modelden izole edilmiştir.
3. **Eksik Veri Doldurma:** Kalan nümerik eksik veriler, ilgili sütunun ortalama değeri (`mean`) ile doldurulmuştur.
4. **Örneklem Alma (Sampling):** İşlemci maliyetini düşürmek ve model eğitimini optimize etmek adına veri setinden rastgele 50.000 satırlık bir örneklem alınmıştır.
5. **Özellik Ölçeklendirme:** Gradient tabanlı algoritmaların daha verimli çalışabilmesi için veriler `StandardScaler` ile standartlaştırılmıştır.

## 🤖 Makine Öğrenmesi Modelleri ve Performans Değerlendirmesi
Veri %80 Eğitim (Train) ve %20 Test olarak ayrılmış ve modeller eğitilmiştir. 10.000 test verisi üzerinden elde edilen kesin sonuçlar şu şekildedir:

### 1. Gradient Boosting Classifier - 🏆 En Yüksek Genel Doğruluk
* **Doğruluk Oranı (Accuracy):** `%91.66`
* **Karmaşıklık Matrisi (Test Verisi: 10.000):**
  * Doğru Tespit Edilen Yoğun Bakım Hastaları (TP): 201
  * Yoğun Bakıma Girmeyecek Olarak Yanlış Tahmin Edilenler (FN): 756
  * Yoğun Bakıma Girecek Olarak Yanlış Tahmin Edilenler (FP): 78
  * Doğru Tespit Edilen Normal Hastalar (TN): 8965
* *Yorum:* Genel doğruluk oranında ipi göğüsleyen model olmuştur. Sınıf 1 (Yoğun Bakım Evet) tahminlerindeki yüksek **Precision (%72)** değeri ile dikkat çeker; yani model "bu hasta yoğun bakıma girecek" dediğinde çok yüksek oranda haklı çıkmaktadır. Yanlış alarm (False Positive) oranı en düşük modeldir.

### 2. Logistic Regression
* **Doğruluk Oranı (Accuracy):** `%90.71`
* **Karmaşıklık Matrisi:**
  * Yoğun Bakım (TP): 123 | Kaçırılan (FN): 834
  * Yanlış Alarm (FP): 95 | Normal (TN): 8948
* *Yorum:* Çoğunluk sınıfı olan "Yoğun Bakım Hayır" (%99 Recall) durumunu mükemmele yakın tahmin etse de, kritik olan Yoğun Bakım hastalarını (%13 Recall) bulmada zayıf kalmıştır.

### 3. Random Forest Classifier
* **Doğruluk Oranı (Accuracy):** `%90.26`
* **Karmaşıklık Matrisi:**
  * Yoğun Bakım (TP): 277 | Kaçırılan (FN): 680
  * Yanlış Alarm (FP): 294 | Normal (TN): 8749
* *Yorum:* Genel doğruluğu diğer modellere göre bir miktar düşük olsa da, gerçek Yoğun Bakım hastalarını (Sınıf 1) yakalama konusunda **En Yüksek Recall (%29)** değerine sahip modeldir. Sağlık sektöründe hastayı kaçırmamak (düşük False Negative) önemli olduğu için klinik açıdan en dengeli sonuçlardan birini sunmuştur.

## 📌 Sonuç ve Gelecek Çalışmalar
Projeye dahil edilen tüm modeller **%90'ın üzerinde genel doğruluk** oranına ulaşarak başarılı bir öngörü kapasitesi sergilemiştir. Gradient Boosting %91.66 ile en güvenilir ve tutarlı tahminleri yaparken, Random Forest gerçek vakaları yakalamada daha agresif davranmıştır.

**Gelecekteki Geliştirmeler:**
Kullanılan veri setinde "Yoğun Bakıma Giren" (957) ve "Girmeyen" (9043) hasta sayıları arasında ciddi bir sınıf dengesizliği (Imbalanced Data) bulunmaktadır. Gelecek aşamalarda **SMOTE (Synthetic Minority Over-sampling Technique)** kullanılarak azınlık sınıfının sentetik olarak artırılması ve böylece Yoğun Bakım vakalarının çok daha erken ve yüksek oranda (Recall) tespit edilmesi hedeflenmektedir.

## 🚀 Kurulum ve Çalıştırma
Projeyi kendi ortamınızda çalıştırmak için:
1. Repoyu klonlayın.
2. Kaggle veri setini indirip `covid_veri_setin.csv` ismiyle ana dizine ekleyin.
3. Gerekli kütüphaneleri yükleyin: `pip install pandas numpy scikit-learn matplotlib seaborn`
4. Projeyi çalıştırın: `python main.py`

---