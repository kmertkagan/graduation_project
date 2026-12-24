# Sayısal Optimizasyon Algoritmaları — Karşılaştırmalı Bitirme Projesi

Gradient Descent, Adam ve Newton-Raphson algoritmalarının dışbükey ve non-convex kayıp yüzeyleri üzerinde karşılaştırılması.

Bu projede optimizasyon algoritmaları PyTorch, TensorFlow veya benzeri hazır optimizasyon modülleri kullanılmadan, yalnızca **NumPy** ile sıfırdan uygulanmıştır. Kod tabanı Clean Architecture ilkelerine göre `domain`, `use_cases` ve `interface_adapters` katmanlarına ayrılmıştır. Aynı mimari ve sayısal kurallar, ek toolbox gerektirmeyen **saf MATLAB** portuyla `matlab/` klasörüne de taşınmıştır.

## Öne Çıkan Özellikler

- Analitik gradyan ve Hessian hesaplayan iki kayıp fonksiyonu:
  - **Kuadratik kayıp:** dışbükey, sabit Hessian'lı referans yüzeyi.
  - **Rosenbrock kaybı:** non-convex, dar ve kıvrımlı vadiye sahip zorlayıcı test yüzeyi.
- Üç optimizasyon algoritması:
  - Gradient Descent (birinci dereceden),
  - Adam (momentum + RMSProp benzeri ölçekleme),
  - Newton-Raphson (Hessian tersi ile ikinci dereceden).
- Tüm algoritmalar için ortak metrik kaydı: iterasyon, son/en iyi hata, gradyan normu, duvar saati ve CPU süresi, durum ve tam yörünge.
- Aynı başlangıç noktasından çalıştırmayı zorunlu kılan `BenchmarkController`.
- Türkçe konsol özet tablosu.
- Matplotlib ile üretilen:
  - 3B kayıp yüzeyi,
  - kontur haritası üzerinde algoritma yörüngeleri,
  - yarı-logaritmik yakınsama eğrileri.
- `scaling_analysis.py` ile parametre boyutuna göre ölçülen süre analizi ve log-log grafiği.
- Aynı katman yapısını koruyan, ek toolbox gerektirmeyen saf MATLAB portu (`matlab/`).
- 39 Python birim testi, 39 MATLAB testi ve ayrıntılı Türkçe proje raporu.

## Hızlı Başlangıç

### Gereksinimler

- Python 3.11 veya üzeri (geliştirme ortamı: Python 3.14.10)
- NumPy 2.x
- Matplotlib 3.9 veya üzeri
- MATLAB portu için MATLAB R2020a veya üzeri (opsiyonel; ek toolbox gerekmez)

### Kurulum

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Çalıştırma

```powershell
.\.venv\Scripts\python.exe main.py
```

Program iki benchmark senaryosunu çalıştırır, Türkçe özet tabloları konsola yazdırır ve altı grafikle ölçekleme çıktısını `outputs/` dizinine kaydeder. Ölçekleme deneyi ayrı bir komutla çalıştırılır:

```powershell
.\.venv\Scripts\python.exe scaling_analysis.py
```

MATLAB portunu çalıştırmak için proje kökünden veya `matlab` klasöründen:

```matlab
run('matlab/main.m')
```

### Testler

```powershell
.\.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

MATLAB testleri için:

```matlab
addpath('matlab');
runtests('matlab/tests');
```

## Üretilen Çıktılar

```text
outputs/
├── kuadratik_3d.png
├── kuadratik_yorunge.png
├── kuadratik_yakinsama.png
├── rosenbrock_3d.png
├── rosenbrock_yorunge.png
├── rosenbrock_yakinsama.png
├── olcekleme.csv
└── olcekleme.png
```

`outputs/` üretilen dosyalar olduğu için Git tarafından izlenmez. Rapor içinde kullanılan kopyalar `docs/figures/` altında tutulur.

### Rosenbrock Yörünge Grafiği

![Rosenbrock kayıp yüzeyinde algoritma yörüngeleri](docs/figures/rosenbrock_yorunge.png)

Kırmızı: Gradient Descent, mavi: Adam, yeşil: Newton-Raphson. Siyah yıldız başlangıç noktasını, sarı çarpı bilinen minimumu gösterir.

### Yakınsama Eğrileri

Yatay eksen iterasyonu, dikey eksen kayıp değerini logaritmik ölçekte gösterir. Sıfır kayıplar (örneğin tek adımlı Newton çözümü) logaritmik eksende çizilebilmesi için $10^{-30}$ görsel tabanına kaldırılır.

| Kuadratik — yakınsama | Rosenbrock — yakınsama |
| :---: | :---: |
| ![Kuadratik yakınsama eğrileri](docs/figures/kuadratik_yakinsama.png) | ![Rosenbrock yakınsama eğrileri](docs/figures/rosenbrock_yakinsama.png) |

### Ölçekleme Analizi

`scaling_analysis.py`, köşegen Hessian'lı dışbükey kuadratik kayıplar üzerinde GD ve Adam'ın 1000 iterasyonunu Newton-Raphson'un tek adımıyla karşılaştırır. Ölçümler beş tekrarın medyanıdır, tek BLAS iş parçacığı kullanılmıştır ve yerel makineye/sistem yüküne göre değişebilir.

| Boyut $n$ | GD 1000 iterasyon (sn) | Adam 1000 iterasyon (sn) | Newton 1 adım (sn) |
|---:|---:|---:|---:|
| 50 | 0.0409 | 0.0546 | 0.00032 |
| 100 | 0.0297 | 0.0384 | 0.00036 |
| 200 | 0.0294 | 0.0629 | 0.00217 |
| 400 | 0.0474 | 0.0649 | 0.00664 |
| 800 | 0.0380 | 0.0549 | 0.04203 |
| 1200 | 0.0436 | 0.0619 | 0.13024 |
| 1600 | 0.0478 | 0.0692 | 0.29469 |

![Boyut ölçekleme analizi](docs/figures/olcekleme.png)

$n=1600$ için Newton'un tek adımı, GD ve Adam'ın 1000 iterasyonundan daha uzun sürer; bu, $O(n^3)$ ters matris maliyetinin pratik etkisini gösterir.

## Deneysel Sonuçlar

Temsili tek koşu; süreler donanıma ve sistem yüküne göre değişebilir.

**Kuadratik kayıp** — başlangıç noktası $(-1.5, 1.5)$, başlangıç hatası $8.375$:

| Algoritma | İterasyon | Süre (sn) | Son Hata | Durum |
|---|---:|---:|---:|---|
| Gradient Descent | 130 | 0.0047 | $3.361\times10^{-17}$ | Yakınsadı |
| Adam | 371 | 0.0174 | $1.094\times10^{-17}$ | Yakınsadı |
| Newton-Raphson | 1 | 0.0002 | $0.000$ | Yakınsadı |

**Rosenbrock kaybı** — başlangıç noktası $(-1.5, 1.5)$, başlangıç hatası $62.5$:

| Algoritma | İterasyon | Süre (sn) | Son Hata | Durum |
|---|---:|---:|---:|---|
| Gradient Descent | 5000 | 0.1753 | $5.555\times10^{-5}$ | Maks. İterasyon |
| Adam | 3775 | 0.1368 | $9.826\times10^{-17}$ | Yakınsadı |
| Newton-Raphson | 6 | 0.0004 | $5.192\times10^{-25}$ | Yakınsadı |

### Kısa Yorum

- **Newton-Raphson** az iterasyonda yakınsar; ancak Hessian tersi $O(n^3)$ maliyetlidir ve yüksek boyutlu derin öğrenmede doğrudan kullanılamaz.
- **Adam**, Hessian hesaplamadan parametre başına ölçekleme yaparak $O(n)$ maliyetle Rosenbrock vadisi gibi kötü koşullu yüzeylerde etkili olur.
- **Gradient Descent** basit ve ucuzdur; fakat eğrilik bilgisini kullanmadığı için dar vadilerde çok yavaşlar.

## Mimari

Bağımlılık yönü her zaman içeriye doğrudur:

```mermaid
flowchart LR
    Main[main.py] --> IA[interface_adapters]
    Main --> UC[use_cases]
    Scaling[scaling_analysis.py] --> UC
    Scaling --> D[domain]
    IA --> UC
    IA --> D
    UC --> D
```

| Katman | Sorumluluk |
|---|---|
| `domain/` | Kayıp fonksiyonları, gradyan/Hessian matematiği, doğrulama |
| `use_cases/` | Optimizasyon algoritmaları, sonuç nesneleri, benchmark orkestrasyonu |
| `interface_adapters/` | Türkçe konsol tablosu ve matplotlib grafikleri |
| `main.py` | Composition root: somut sınıfları ve hiperparametreleri birleştirir |
| `scaling_analysis.py` | Ölçekleme deneyinin kompozisyon kökü ve grafik üretimi |
| `matlab/` | Aynı katman sınırlarını koruyan saf MATLAB portu |

### Proje Yapısı

```text
.
├── domain/
│   ├── loss_function.py
│   ├── quadratic_loss.py
│   └── rosenbrock_loss.py
├── use_cases/
│   ├── base_optimizer.py
│   ├── gradient_descent.py
│   ├── adam.py
│   ├── newton_raphson.py
│   ├── optimization_result.py
│   ├── benchmark_controller.py
│   └── benchmark_result.py
├── interface_adapters/
│   ├── labels.py
│   ├── console_reporter.py
│   └── matplotlib_visualizer.py
├── tests/
│   ├── test_domain_loss_functions.py
│   ├── test_optimizers.py
│   ├── test_benchmark_controller.py
│   ├── test_presentation.py
│   └── test_scaling_analysis.py
├── matlab/
│   ├── +domain/
│   ├── +use_cases/
│   ├── +interface_adapters/
│   ├── tests/
│   └── main.m
├── docs/figures/
├── main.py
├── scaling_analysis.py
├── PROJE_RAPORU.md
├── requirements.txt
└── README.md
```

## MATLAB Portu

`matlab/` klasörü aynı üç algoritmayı ve iki kayıp fonksiyonunu saf MATLAB ile uygular; `+domain`, `+use_cases` ve `+interface_adapters` paketleri Python katman sınırlarını korur. Ek toolbox gerekmez; `matlab/main.m` aynı hiperparametrelerle çalışır ve `matlab/outputs/` altına altı PNG üretir. Ayrıntılar için [`matlab/README.md`](matlab/README.md) dosyasına bakın. Bu ortamda MATLAB/Octave kurulu olmadığı için MATLAB kodu çalıştırılamamış, statik doğrulayıcılarla denetlenmiştir.

## Algoritmalar

Amaç, iki kez türevlenebilir bir $f(\mathbf{x})$ fonksiyonunu minimize etmektir.

**Gradient Descent**

$$ \mathbf{x}_{k+1}=\mathbf{x}_k-\eta\nabla f(\mathbf{x}_k) $$

**Adam**

$$ m_k=\beta_1m_{k-1}+(1-\beta_1)g_k,\qquad v_k=\beta_2v_{k-1}+(1-\beta_2)g_k^2 $$

$$ \mathbf{x}_{k+1}=\mathbf{x}_k-\eta \frac{m_k/(1-\beta_1^k)} {\sqrt{v_k/(1-\beta_2^k)}+\epsilon} $$

**Newton-Raphson**

$$ \mathbf{x}_{k+1}=\mathbf{x}_k- \eta\left[\nabla^2 f(\mathbf{x}_k)\right]^{-1} \nabla f(\mathbf{x}_k) $$

Ortak durma ölçütü:

$$ \|\nabla f(\mathbf{x}_k)\|_2\le 10^{-8} $$

## Kayıp Fonksiyonları

**Kuadratik kayıp**

$$ f(\mathbf{x})=\frac{1}{2}(\mathbf{x}-\mathbf{c})^{\top}A(\mathbf{x}-\mathbf{c})+k $$

Varsayılan değerler:

$$ A=\begin{bmatrix}3 & 1\\1 & 2\end{bmatrix},\qquad \mathbf{c}=\begin{bmatrix}1\\1\end{bmatrix},\qquad k=0 $$

**Rosenbrock kaybı**

$$ f(x,y)=(1-x)^2+100(y-x^2)^2 $$

Global minimum $(1,1)$ noktasındadır. Hessian'ın bazı bölgelerde negatif özdeğere sahip olması, yüzeyin non-convex olduğunu gösterir.

## Rapor

Matematiksel türetmeler, Taylor açılımı, karmaşıklık analizi, eyer noktaları tartışması ve ayrıntılı sonuç yorumları için:

- [`PROJE_RAPORU.md`](PROJE_RAPORU.md)

## Notlar

- Tüm kod tanımlayıcıları ve docstring'ler İngilizcedir; kullanıcıya dönük konsol ve grafik metinleri Türkçedir.
- Konsolda Türkçe karakterlerin doğru görünmesi için `main.py` çıktı akışını UTF-8'e ayarlar.
- Grafikler `Agg` backend'i ile üretilir; ekran gerektirmez. MATLAB grafikleri de `Visible off` ile üretilir.
- `outputs/` dizini komutun çalıştırıldığı klasörden bağımsız olarak betik dosyasının yanında çözümlenir.
- Newton uygulaması saf Newton'dur; line search veya Hessian düzenlileştirmesi içermez.
- Standart iki boyutlu Rosenbrock fonksiyonu gerçek bir eyer noktası içermez; bu ayrım raporda ayrıntılı olarak ele alınmıştır.
