# MATLAB Portu — Gradyan İnişi, Adam ve Newton-Raphson

Bu klasör, Python ile yazılmış Temiz Mimari (Clean Architecture) projesinin
**saf MATLAB** portudur. Amaç, aynı üç optimizasyon algoritmasını aynı iki
manzarada (kuadratik ve Rosenbrock) çalıştırıp Python sürümüyle birebir
karşılaştırılabilir sayısal sonuçlar üretmektir.

Port, Python tarafındaki katman sınırlarını korur:

| Katman | Python | MATLAB |
|---|---|---|
| Domain | `domain/` | `+domain/` |
| Use case | `use_cases/` | `+use_cases/` |
| Interface adapter | `interface_adapters/` | `+interface_adapters/` |
| Composition root | `main.py` | `main.m` |
| Testler | `tests/` | `tests/` |

## Gereksinimler

- **MATLAB R2020a veya üzeri** önerilir (Türkçe karakterler için UTF-8 kaynak
  dosya desteği bu sürümle varsayılan hale geldi).
- **Ek toolbox gerekmez.** `matlab.unittest`, `parula`, `print` ve grafik
  nesneleri temel MATLAB kurulumunda bulunur.
- Python tarafıyla karşılaştırma yapmak isteyenler için proje kökünde
  `.venv/` sanal ortamı ve NumPy/Matplotlib bağımlılıkları hazır olmalıdır.

## Klasör yapısı

```
matlab/
├── +domain/
│   ├── LossFunction.m        # Soyut kayıp fonksiyonu portu
│   ├── QuadraticLoss.m       # f(x) = 0.5 (x-c)' A (x-c) + k
│   └── RosenbrockLoss.m      # f(x,y) = (1-x)^2 + 100 (y-x^2)^2
├── +use_cases/
│   ├── BaseOptimizer.m       # Şablon yöntem: döngü, süre, durum
│   ├── GradientDescent.m
│   ├── Adam.m
│   ├── NewtonRaphson.m
│   ├── OptimizationResult.m
│   ├── BenchmarkResult.m
│   ├── BenchmarkController.m
│   └── OptimizationError.m
├── +interface_adapters/
│   ├── Labels.m              # Türkçe etiketler
│   ├── ConsoleReporter.m     # Konsol tablosu
│   └── PlotVisualizer.m      # 3B yüzey, yörünge ve yakınsama grafikleri
├── tests/
│   ├── DomainLossTest.m
│   ├── OptimizerTest.m
│   ├── BenchmarkTest.m
│   ├── PresentationTest.m
│   └── SingularHessianLoss.m # Test yardımcısı (tekil Hessian senaryosu)
├── outputs/                  # Çalıştırınca oluşur (git'e eklenmez)
└── main.m
```

## Çalıştırma

MATLAB'i açıp proje kökünden ya da `matlab` klasöründen çalıştırabilirsiniz; `main.m` kendi klasörünü yola ekler:

```matlab
run('matlab/main.m')
```

Betik iki senaryoyu sırayla çalıştırır, konsola Türkçe özet tablolarını yazar
ve `matlab/outputs/` altına altı PNG dosyası üretir:

| Dosya | İçerik |
|---|---|
| `kuadratik_3d.png` | Kuadratik kayıp yüzeyi (3B) |
| `kuadratik_yorunge.png` | Kuadratik kontur + algoritma yörüngeleri |
| `kuadratik_yakinsama.png` | Kuadratik yarı-logaritmik yakınsama eğrileri |
| `rosenbrock_3d.png` | Rosenbrock yüzeyi, `z` ekseni 200'de kırpılmış |
| `rosenbrock_yorunge.png` | Rosenbrock kontur + algoritma yörüngeleri |
| `rosenbrock_yakinsama.png` | Rosenbrock yarı-logaritmik yakınsama eğrileri |

Yakınsama grafiğinde sıfır kayıplar (örneğin kuadratikte tek adımlı Newton çözümü) logaritmik eksende görünebilmesi için `1e-30` görsel tabanına kaldırılır; pozitif ve daha küçük kayıplar korunur.

Grafikler `Visible off` ile üretildiği için ekransız (headless) makinelerde de
çalışır. Renkler Python sürümüyle aynıdır: **GD kırmızı**, **Adam mavi**,
**Newton-Raphson yeşil**, bilinen minimum **sarı çarpı**.

## Testler

`matlab` klasöründen:

```matlab
runtests('tests')
```

`runtests('tests')` test klasörünü geçici olarak yola ekler; bu sayede aynı
klasördeki `SingularHessianLoss` yardımcı sınıfı da bulunur. Paketler
(`+domain`, `+use_cases`) `matlab` klasörüne göre çözüldüğü için komutların bu
klasörden çalıştırılması gerekir.

Dört test sınıfı, toplam **39 test** çalışır:

| Sınıf | Kapsam |
|---|---|
| `DomainLossTest` | Analitik gradyan/Hessian'ın merkezi sonlu farklarla karşılaştırılması, bilinen minimum, parametre ve yapılandırma doğrulaması |
| `OptimizerTest` | Üç algoritmanın yakınsaması, `OptimizationResult` sözleşmesi, maksimum iterasyon/ıraksama durumları, tekil Hessian hatası, hiperparametre doğrulaması |
| `BenchmarkTest` | Aynı kayıp ve aynı başlangıç noktası adaleti, fabrikaların her koşuda yeniden üretilmesi, en iyi sonuç seçimi, hatalı fabrika/başlangıç durumları |
| `PresentationTest` | Türkçe etiketler, konsol tablosu, geçersiz yapılandırma hataları ve yüzey/yörünge/yakınsama PNG üretimi |

Yalnızca belirli bir sınıfı çalıştırmak için:

```matlab
runtests('tests/DomainLossTest.m')
```

## Python ile sayısal eşlik

Aşağıdaki hiperparametreler ve başlangıç noktası Python `main.py` ile aynıdır:

| Ayar | Değer |
|---|---|
| Başlangıç noktası | `x0 = [-1.5; 1.5]` |
| Yakınsama toleransı | `norm(grad, 2) <= 1e-8` |
| Kuadratik GD | `eta = 0.1`, 1000 iterasyon |
| Kuadratik Adam | `eta = 0.05`, 1000 iterasyon |
| Kuadratik Newton | `eta = 1.0`, 100 iterasyon |
| Rosenbrock GD | `eta = 0.002`, 5000 iterasyon |
| Rosenbrock Adam | `eta = 0.05`, 5000 iterasyon |
| Rosenbrock Newton | `eta = 1.0`, 100 iterasyon |
| Adam sabitleri | `beta1 = 0.9`, `beta2 = 0.999`, `epsilon = 1e-8` |
| Kuadratik manzara | `A = [3 1; 1 2]`, `c = [1; 1]`, `k = 0` |

Beklenen sonuçlar (Python sürümüyle doğrulanmıştır):

| Manzara | Algoritma | İterasyon | Son kayıp | Durum |
|---|---:|---:|---:|---|
| Kuadratik | Gradient Descent | 130 | 3.361e-17 | Yakınsadı |
| Kuadratik | Adam | 371 | 1.094e-17 | Yakınsadı |
| Kuadratik | Newton-Raphson | 1 | 0.0 | Yakınsadı |
| Rosenbrock | Gradient Descent | 5000 | 5.555e-05 | Maks. İterasyon |
| Rosenbrock | Adam | 3775 | 9.826e-17 | Yakınsadı |
| Rosenbrock | Newton-Raphson | 6 | 5.192e-25 | Yakınsadı |

> **Not:** MATLAB ve NumPy farklı BLAS/LAPACK uygulamaları kullandığı için son
> basamaklarda küçük kayan nokta farkları oluşabilir. Bu durum özellikle
> yakınsama sınırına çok yakın koşularda iterasyon sayısını ±1 değiştirebilir;
> durum kodları ve büyüklük mertebeleri aynı kalır.

Python tarafını çalıştırmak için proje kökünde:

```powershell
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe scaling_analysis.py
.\.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

> **Doğrulama notu:** Bu geliştirme ortamında MATLAB/Octave kurulu değildir;
> MATLAB dosyaları çalıştırılamamış, sözdizimi/parentez dengesi, paket
> çözümlemesi ve test keşfi statik doğrulayıcılarla denetlenmiştir. MATLAB
> kurulu bir ortamda proje kökünden `run('matlab/main.m')`, ardından
> `addpath('matlab'); runtests('matlab/tests');` komutlarıyla çalıştırılabilir.

## Tasarım notları

- **Kayıp fonksiyonları `handle` sınıflarıdır.** Optimizörler aynı nesneyi
  paylaşır; `QuadraticLoss` ve `RosenbrockLoss` birbirinin yerine geçebilir
  (bağımlılığın tersine çevrilmesi ilkesi).
- **Yörünge yönü:** Python satır başına bir nokta tutarken MATLAB portu
  `Dimension × (Iterations + 1)` boyutunda, sütun başına bir nokta tutar.
  `LossHistory` bu sütunlarla hizalıdır.
- **Durum kodları:** `CONVERGED`, `MAX_ITERATIONS`, `DIVERGED`, `FAILED`
  değerleri büyük harfli metinlerdir; `Labels` bunları Türkçeye çevirir
  (Yakınsadı, Maks. İterasyon, Iraksadı, Başarısız).
- **Newton-Raphson sağlamlığı:** Hessian tekil veya sayısal olarak bozuksa
  (`rcond <= eps`) optimizasyon çökmez; `FAILED` durumuyla raporlanır.
- **Adalet değişmezleri:** `BenchmarkResult` yapıcısı tüm koşuların aynı kayıp
  fonksiyonunu ve aynı başlangıç vektörünü kullandığını doğrular.
- **Yakınsama grafiği:** `PlotVisualizer.plotConvergenceCurves` kayıtları
  yarı-logaritmik eksende çizer; renkler Python sürümüyle aynıdır ve sıfır
  kayıplar `1e-30` görsel tabanına kaldırılır.
