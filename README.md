# Sayısal Optimizasyon Algoritmaları — Karşılaştırmalı Bitirme Projesi

Gradient Descent, Adam ve Newton-Raphson algoritmalarının dışbükey ve non-convex kayıp yüzeyleri üzerinde karşılaştırılması.

Bu projede optimizasyon algoritmaları PyTorch, TensorFlow veya benzeri hazır optimizasyon modülleri kullanılmadan, yalnızca **NumPy** ile sıfırdan uygulanmıştır. Kod tabanı Clean Architecture ilkelerine göre `domain`, `use_cases` ve `interface_adapters` katmanlarına ayrılmıştır.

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
  - kontur haritası üzerinde algoritma yörüngeleri.
- 36 birim testi ve ayrıntılı Türkçe proje raporu.

## Hızlı Başlangıç

### Gereksinimler

- Python 3.11 veya üzeri (geliştirme ortamı: Python 3.14.10)
- NumPy 2.x
- Matplotlib 3.9 veya üzeri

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

Program iki benchmark senaryosunu çalıştırır, Türkçe özet tabloları konsola yazdırır ve grafikleri `outputs/` dizinine kaydeder.

### Testler

```powershell
.\.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

## Üretilen Çıktılar

```text
outputs/
├── kuadratik_3d.png
├── kuadratik_yorunge.png
├── rosenbrock_3d.png
└── rosenbrock_yorunge.png
```

`outputs/` üretilen dosyalar olduğu için Git tarafından izlenmez. Rapor içinde kullanılan kopyalar `docs/figures/` altında tutulur.

### Rosenbrock Yörünge Grafiği

![Rosenbrock kayıp yüzeyinde algoritma yörüngeleri](docs/figures/rosenbrock_yorunge.png)

Kırmızı: Gradient Descent, mavi: Adam, yeşil: Newton-Raphson. Siyah yıldız başlangıç noktasını, sarı çarpı bilinen minimumu gösterir.

## Deneysel Sonuçlar

Temsili tek koşu; süreler donanıma ve sistem yüküne göre değişebilir.

**Kuadratik kayıp** — başlangıç noktası $(-1.5, 1.5)$, başlangıç hatası $8.375$:

| Algoritma | İterasyon | Süre (sn) | Son Hata | Durum |
|---|---:|---:|---:|---|
| Gradient Descent | 130 | 0.0043 | $3.361\times10^{-17}$ | Yakınsadı |
| Adam | 371 | 0.0169 | $1.094\times10^{-17}$ | Yakınsadı |
| Newton-Raphson | 1 | 0.0003 | $0.000$ | Yakınsadı |

**Rosenbrock kaybı** — başlangıç noktası $(-1.5, 1.5)$, başlangıç hatası $62.5$:

| Algoritma | İterasyon | Süre (sn) | Son Hata | Durum |
|---|---:|---:|---:|---|
| Gradient Descent | 5000 | 0.1459 | $5.555\times10^{-5}$ | Maks. İterasyon |
| Adam | 3775 | 0.1529 | $9.826\times10^{-17}$ | Yakınsadı |
| Newton-Raphson | 6 | 0.0008 | $5.192\times10^{-25}$ | Yakınsadı |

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
    IA --> UC
    IA --> D[domain]
    UC --> D
```

| Katman | Sorumluluk |
|---|---|
| `domain/` | Kayıp fonksiyonları, gradyan/Hessian matematiği, doğrulama |
| `use_cases/` | Optimizasyon algoritmaları, sonuç nesneleri, benchmark orkestrasyonu |
| `interface_adapters/` | Türkçe konsol tablosu ve matplotlib grafikleri |
| `main.py` | Composition root: somut sınıfları ve hiperparametreleri birleştirir |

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
├── docs/figures/
├── main.py
├── PROJE_RAPORU.md
├── requirements.txt
└── README.md
```

## Algoritmalar

Amaç, iki kez türevlenebilir bir $f(\mathbf{x})$ fonksiyonunu minimize etmektir.

**Gradient Descent**

$$
\mathbf{x}_{k+1}=\mathbf{x}_k-\eta\nabla f(\mathbf{x}_k)
$$

**Adam**

$$
m_k=\beta_1m_{k-1}+(1-\beta_1)g_k,\qquad
v_k=\beta_2v_{k-1}+(1-\beta_2)g_k^2
$$

$$
\mathbf{x}_{k+1}=\mathbf{x}_k-\eta
\frac{m_k/(1-\beta_1^k)}
{\sqrt{v_k/(1-\beta_2^k)}+\epsilon}
$$

**Newton-Raphson**

$$
\mathbf{x}_{k+1}=\mathbf{x}_k-
\eta\left[\nabla^2 f(\mathbf{x}_k)\right]^{-1}
\nabla f(\mathbf{x}_k)
$$

Ortak durma ölçütü:

$$
\|\nabla f(\mathbf{x}_k)\|_2\le 10^{-8}
$$

## Kayıp Fonksiyonları

**Kuadratik kayıp**

$$
f(\mathbf{x})=\frac{1}{2}(\mathbf{x}-\mathbf{c})^{\top}A(\mathbf{x}-\mathbf{c})+k
$$

Varsayılan değerler:

$$
A=\begin{bmatrix}3 & 1\\1 & 2\end{bmatrix},\qquad
\mathbf{c}=\begin{bmatrix}1\\1\end{bmatrix},\qquad
k=0
$$

**Rosenbrock kaybı**

$$
f(x,y)=(1-x)^2+100(y-x^2)^2
$$

Global minimum $(1,1)$ noktasındadır. Hessian'ın bazı bölgelerde negatif özdeğere sahip olması, yüzeyin non-convex olduğunu gösterir.

## Rapor

Matematiksel türetmeler, Taylor açılımı, karmaşıklık analizi, eyer noktaları tartışması ve ayrıntılı sonuç yorumları için:

- [`PROJE_RAPORU.md`](PROJE_RAPORU.md)

## Notlar

- Tüm kod tanımlayıcıları ve docstring'ler İngilizcedir; kullanıcıya dönük konsol ve grafik metinleri Türkçedir.
- Konsolda Türkçe karakterlerin doğru görünmesi için `main.py` çıktı akışını UTF-8'e ayarlar.
- Grafikler `Agg` backend'i ile üretilir; ekran gerektirmez.
- Newton uygulaması saf Newton'dur; line search veya Hessian düzenlileştirmesi içermez.
- Standart iki boyutlu Rosenbrock fonksiyonu gerçek bir eyer noktası içermez; bu ayrım raporda ayrıntılı olarak ele alınmıştır.
