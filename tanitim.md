# Makine Öğrenmesinde Sayısal Optimizasyon Algoritmalarının Karşılaştırılması

**Gradient Descent, Adam ve Newton-Raphson Üzerine Teorik ve Deneysel Bir İnceleme**

## 1. Proje Özeti ve Amaç

Makine öğrenmesi modellerinin eğitimi, özünde bir kayıp fonksiyonunun (loss function) parametre uzayında minimize edilmesi problemidir. Bu projenin amacı; birinci ve ikinci dereceden sayısal optimizasyon algoritmalarını **sıfırdan kodlayarak** yakınsama hızı, kararlılık ve hesaplama maliyeti açısından hem teorik hem de deneysel olarak karşılaştırmaktır.

Proje, hazır optimizasyon kütüphanelerine (PyTorch, TensorFlow vb.) bağımlı kalmadan, yalnızca **Python** ve **NumPy** ile geliştirilmektedir. Böylece arka plandaki kalkülüs ve lineer cebir süreçleri (gradyan, Hessian, matris tersi) şeffaf biçimde gözlemlenebilir kalır. Aynı katmanlı mimari ve sayısal kurallar, ek toolbox gerektirmeyen **saf MATLAB** portuyla `matlab/` klasörüne de taşınmıştır.

Bu kapsamda yanıt aranan temel sorular şunlardır:

* İterasyon başına maliyet ile toplam maliyet arasındaki denge, problem boyutu büyüdükçe nasıl değişmektedir?
* Kayıp yüzeyinin koşul sayısı (ill-conditioning) arttıkça her yöntemin yakınsama hızı nasıl etkilenmektedir?
* Hessian bilgisine dayalı adım, doğrusal olmayan yüzeylerde ne kadar kırılgandır ve bu kırılganlık ne pahasına elde edilen bir kazançtır?

## 2. Matematiksel Altyapı

Proje kapsamında kullanılan temel kavramlar ve analiz başlıkları şunlardır:

* **Taylor Serisi Yaklaşımı:** Kayıp fonksiyonunun bir nokta etrafında birinci ve ikinci dereceden polinomlarla modellenmesi; her algoritmanın aslında hangi dereceden yaklaşımı kullandığının gösterilmesi.
* **Gradyan Vektörü ($\nabla f$):** Çok değişkenli fonksiyonlarda en hızlı artış yönünün ve buna dik olan azalış yönünün hesaplanması.
* **Hessian Matrisi ($H$):** İkinci dereceden kısmi türevlerden oluşan matris ile kayıp yüzeyinin eğriliğinin (curvature) modellenmesi.
* **Koşul Sayısı ($\kappa = \lambda_{\max}/\lambda_{\min}$):** Eğriliğin yönlere göre ne kadar farklılaştığını ölçen büyüklük. Kuadratik bir yüzeyde gradyan inişinin yakınsama oranı yaklaşık $\left(\frac{\kappa-1}{\kappa+1}\right)^{k}$ ile sınırlıdır; $\kappa$ büyüdükçe yöntem belirgin biçimde yavaşlar.
* **Zaman Karmaşıklığı Analizi:** Hessian matrisinin tersini alma işleminin yarattığı $O(n^3)$ maliyetinin, büyük ölçekli modellerde neden darboğaz oluşturduğunun analizi.
* **Eyer Noktası (Saddle Point) Analizi:** Gradyanın sıfır olduğu ancak yerel minimum olmayan noktaların, Hessian matrisinin özdeğerlerinin (eigenvalues) işaretleri üzerinden incelenmesi.

## 3. Karşılaştırılacak Algoritmalar

| Algoritma | Derece | Güncelleme Kuralı | Avantaj / Dezavantaj |
| :--- | :--- | :--- | :--- |
| **Gradient Descent (GD)** | 1. Derece | $x_{k+1} = x_k - \eta \nabla f(x_k)$ | Düşük işlem maliyeti; yavaş yakınsama, dar vadilerde zikzak ve eyer noktalarında takılma riski. |
| **Adam** | 1. Derece (Adaptif) | $m_k, v_k$ momentleri ve yanlılık düzeltmesi ile ölçeklenmiş adım | Yüksek boyutlu ve gürültülü yüzeylerde hızlı ve kararlı; Hessian bilgisi kullanmaz, kesinlikte son adımı yavaştır. |
| **Newton-Raphson** | 2. Derece | $x_{k+1} = x_k - \eta H(x_k)^{-1} \nabla f(x_k)$ | Çok az iterasyonda yüksek kesinlik (kuadratik yakınsama); matris tersi nedeniyle yüksek maliyet, Hessian tekilliğinde kırılgan. |

Üç algoritma da ortak bir `BaseOptimizer` soyut sınıfından türetilmekte; yalnızca güncelleme kuralını (template method) uygulamaktadır. Böylece durma ölçütü, zaman ölçümü ve kayıt tutma tüm algoritmalar için birebir aynıdır ve karşılaştırma adil kalır.

## 4. Test Ortamları (Kayıp Fonksiyonları)

Algoritmaların farklı yüzey topografyalarındaki davranışlarını ölçmek için iki test ortamı kullanılmaktadır:

1. **Dışbükey (Convex) Yüzey — Kuadratik Kayıp:**

   $$f(x) = \tfrac{1}{2}(x - c)^{\top} A (x - c), \qquad A = \begin{bmatrix} 3 & 1 \\ 1 & 2 \end{bmatrix},\ c = (1, 1)$$

   Hessian sabit ve pozitif tanımlıdır ($\lambda \approx 3.618$ ve $1.382$, $\kappa \approx 2.618$). Bu ortam, teorik yakınsama oranlarının doğrulanabildiği kontrollü bir referanstır.

2. **Doğrusal Olmayan (Non-Convex) Yüzey — Rosenbrock Fonksiyonu:**

   $$f(x, y) = (1 - x)^2 + 100\,(y - x^2)^2$$

   Tek durağan noktası global minimum olan $(1, 1)$ olmasına karşın, Hessian her yerde pozitif tanımlı değildir. Dar ve kıvrımlı vadi, birinci dereceden yöntemler için standart bir stres testidir.

Her iki ortam da aynı minimuma ($c = (1,1)$) sahiptir; bu sayede yörüngeler doğrudan karşılaştırılabilir.

## 5. Deneysel Kurulum

Tüm deneyler aynı başlangıç noktasından, aynı durma ölçütüyle ve satır araması (line search) kullanılmadan yürütülmektedir. Kasıtlı olarak ek koruma mekanizması eklenmemiştir; böylece her yöntemin kendi kırılganlığı ölçümün parçası olur.

| Parametre | Değer |
| :--- | :--- |
| Başlangıç noktası | $(-1.5,\ 1.5)$ |
| Durma ölçütü | $\lVert \nabla f \rVert_2 \le 10^{-8}$ |
| GD öğrenme oranı | $0.1$ (kuadratik), $2 \times 10^{-3}$ (Rosenbrock) |
| Adam öğrenme oranı | $0.05$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-8}$ |
| Newton adım çarpanı | $\eta = 1.0$ (saf yöntem) |
| Maksimum iterasyon | GD ve Adam: 1000 (kuadratik) / 5000 (Rosenbrock) · Newton: 100 |

Deneyler tamamen deterministiktir; aynı girdi her zaman aynı yörüngeyi üretir. Zaman ölçümleri hem duvar saati (wall-clock) hem de süreç CPU süresi olarak kaydedilir.

## 6. Yazılım Mimarisi

Proje, sürdürülebilirlik ve test edilebilirlik amacıyla **Clean Architecture** prensiplerine uygun, bağımlılık yönü içe doğru olan katmanlı bir yapıda geliştirilmektedir:

| Katman | Dizin | Sorumluluk |
| :--- | :--- | :--- |
| Domain | `domain/` | `LossFunction` soyut portu; kuadratik ve Rosenbrock kayıpları, gradyan/Hessian hesapları. |
| Use Cases | `use_cases/` | `BaseOptimizer` şablonu, GD/Adam/Newton-Raphson, `BenchmarkController` ve değişmez (frozen) sonuç nesneleri. |
| Interface Adapters | `interface_adapters/` | Türkçe konsol raporlayıcısı, Türkçe etiketler ve Matplotlib görselleştiricisi. |
| Composition Root | `main.py`, `scaling_analysis.py` | Nesnelerin bir araya getirilmesi, benchmark ve ölçekleme senaryolarının çalıştırılması, çıktıların üretilmesi. |

Domain katmanı hiçbir optimizasyon veya sunum kodunu bilmez; görselleştirme ve raporlama yalnızca sonuç nesnelerini tüketir. Proje, `unittest` ile yazılmış **39 Python birim testi** ile doğrulanmaktadır (gradyan/Hessian doğruluğu, yakınsama, ıraksama, tekil Hessian, sunum grafikleri ve ölçekleme yardımcıları dahil). Aynı sözleşmeleri saf MATLAB paketleriyle uygulayan `matlab/` portu da 4 test sınıfında **39 test** içerir; bu ortamda MATLAB/Octave kurulu olmadığı için MATLAB testleri çalıştırılamamış, statik doğrulayıcılarla denetlenmiştir.

## 7. Değerlendirme Metrikleri

* **İterasyon sayısı:** Hedefe ulaşmak için gereken güncelleme sayısı (yakınsama hızı).
* **Son hata ve en iyi hata:** Ulaşılan kayıp değeri (kesinlik).
* **Duvar saati ve CPU süresi:** Toplam hesaplama maliyeti.
* **Durum bilgisi:** Yakınsadı / maksimum iterasyon / ıraksadı / başarısız.
* **Yakınsama eğrisi:** Hatanın iterasyona göre değişimi (log ölçekte).

## 8. Deneysel Sonuçlar

Python uygulaması ile elde edilen ölçümler aşağıdadır. Sonuçlar, yöntemlerin karakteristik davranışlarını beklenen biçimde yansıtmaktadır; süreler temsili tek koşuya aittir ve donanıma/sistem yüküne göre değişebilir.

**Kuadratik Kayıp Fonksiyonu**

| Algoritma | İterasyon | Süre (sn) | Son Hata | Durum |
| :--- | ---: | ---: | ---: | :--- |
| Gradient Descent (GD) | 130 | 0.0047 | 3.361e-17 | Yakınsadı |
| Adam | 371 | 0.0174 | 1.094e-17 | Yakınsadı |
| Newton-Raphson | 1 | 0.0002 | 0.000e+00 | Yakınsadı |

**Rosenbrock Kayıp Fonksiyonu**

| Algoritma | İterasyon | Süre (sn) | Son Hata | Durum |
| :--- | ---: | ---: | ---: | :--- |
| Gradient Descent (GD) | 5000 | 0.1753 | 5.555e-05 | Maks. iterasyon |
| Adam | 3775 | 0.1368 | 9.826e-17 | Yakınsadı |
| Newton-Raphson | 6 | 0.0004 | 5.192e-25 | Yakınsadı |

Öne çıkan gözlemler:

* Kuadratik yüzeyde Newton-Raphson, Hessian sabit olduğu için minimuma **tek adımda** ulaşmıştır; teorik sonuç deneysel olarak doğrulanmaktadır.
* Rosenbrock yüzeyinde GD, 5000 iterasyon sonunda $10^{-5}$ mertebesinde kalmış; eğrilik bilgisi kullanmadığı için vadide ilerleyememiştir.
* Adam, Hessian kullanmadan Newton'a yakın bir kesinliğe ulaşmış ancak bunun için binlerce iterasyon harcamıştır: **iterasyon başına ucuzluk, toplam maliyette her zaman avantaja dönüşmemektedir.**

| Kuadratik — yörüngeler | Rosenbrock — yörüngeler |
| :---: | :---: |
| ![Kuadratik yörüngeler](docs/figures/kuadratik_yorunge.png) | ![Rosenbrock yörüngeler](docs/figures/rosenbrock_yorunge.png) |

**Yakınsama Eğrileri (yarı-logaritmik ölçek)**

| Kuadratik — yakınsama | Rosenbrock — yakınsama |
| :---: | :---: |
| ![Kuadratik yakınsama](docs/figures/kuadratik_yakinsama.png) | ![Rosenbrock yakınsama](docs/figures/rosenbrock_yakinsama.png) |

Kuadratik yüzeyde Newton-Raphson tek adımda sıfır kayba ulaştığı için eğrisi logaritmik eksende $10^{-30}$ görsel tabanından çizilir. Rosenbrock'ta GD eğrisi 5000 iterasyon boyunca $10^{-5}$ mertebesinde kalırken Adam ve Newton-Raphson çok daha düşük kayıplara iner.

**Boyut Ölçekleme Analizi**

Köşegen Hessian'lı dışbükey kuadratik kayıplar üzerinde GD ve Adam'ın 1000 iterasyonu Newton-Raphson'un tek adımıyla karşılaştırılmıştır. Süreler 5 tekrarın medyanıdır, tek BLAS iş parçacığı kullanılmıştır ve yerel makineye göre değişebilir:

| Boyut $n$ | GD 1000 iterasyon (sn) | Adam 1000 iterasyon (sn) | Newton 1 adım (sn) |
| ---: | ---: | ---: | ---: |
| 50 | 0.0409 | 0.0546 | 0.00032 |
| 100 | 0.0297 | 0.0384 | 0.00036 |
| 200 | 0.0294 | 0.0629 | 0.00217 |
| 400 | 0.0474 | 0.0649 | 0.00664 |
| 800 | 0.0380 | 0.0549 | 0.04203 |
| 1200 | 0.0436 | 0.0619 | 0.13024 |
| 1600 | 0.0478 | 0.0692 | 0.29469 |

![Ölçekleme analizi](docs/figures/olcekleme.png)

$n=1600$ için Newton'un tek adımı, GD ve Adam'ın 1000 iterasyonundan daha uzun sürmektedir; bu, $O(n^3)$ ters matris maliyetinin yüksek boyutta baskın hale geldiğini deneysel olarak doğrular.

## 9. İş Planı

| Aşama | Kapsam | Durum |
| :--- | :--- | :--- |
| 1 | Literatür taraması ve matematiksel altyapının derlenmesi | Tamamlandı |
| 2 | Domain katmanı: kayıp fonksiyonları, gradyan ve Hessian | Tamamlandı |
| 3 | Use case katmanı: GD, Adam, Newton-Raphson ve benchmark kontrolcüsü | Tamamlandı |
| 4 | Görselleştirme ve Türkçe raporlama adaptörleri | Tamamlandı |
| 5 | Boyut artırma ve ölçekleme analizi ($n = 50 \ldots 1600$), maliyet karşılaştırması | Tamamlandı |
| 6 | Raporlama, sonuçların tartışılması, sunum ve saf MATLAB portu | Tamamlandı |

## 10. Üretilen Çıktılar

* **3 Boyutlu Kayıp Yüzeyi Grafikleri:** Test fonksiyonlarının topografyasını gösteren 3B görseller.
* **Yörünge (Trajectory) Grafikleri:** 2D kontur haritası üzerinde tüm algoritmaların başlangıç noktasından minimuma iniş yollarının karşılaştırmalı çizimi.
* **Yakınsama Eğrileri:** Hata değerinin iterasyona göre değişimini gösteren yarı-logaritmik grafikler.
* **Performans Karşılaştırma Tablosu:** İterasyon sayısı, ulaşılan son hata ve harcanan süreyi özetleyen Türkçe konsol çıktısı ve rapor tabloları.
* **Ölçekleme Analizi:** Parametre boyutu arttıkça Newton-Raphson'un $O(n^3)$ maliyetinin ölçülen sürelerle karşılaştırılması (`outputs/olcekleme.png`, `outputs/olcekleme.csv`).
* **Analitik Rapor ve Tanıtım:** Deneysel sonuçların matematiksel ispatlar ve karmaşıklık analizleriyle desteklendiği `PROJE_RAPORU.md`, bu tanıtım belgesi ve `tanitim.pdf`.
* **Saf MATLAB Portu:** Aynı üç algoritma, iki kayıp fonksiyonu ve altı grafiği ek toolbox olmadan üreten `matlab/` klasörü.

## 11. Kaynaklar

1. Rosenbrock, H. H. (1960). *An automatic method for finding the greatest or least value of a function.* The Computer Journal, 3(3), 175–184.
2. Kingma, D. P., & Ba, J. (2015). *Adam: A Method for Stochastic Optimization.* ICLR.
3. Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2. baskı). Springer.
4. Ruder, S. (2016). *An Overview of Gradient Descent Optimization Algorithms.* arXiv:1609.04747.
5. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Bölüm 8. MIT Press.
