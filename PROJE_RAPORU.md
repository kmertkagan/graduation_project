# Makine Öğrenmesinde Sayısal Optimizasyon Algoritmalarının Karşılaştırmalı Analizi

**Gradient Descent, Adam ve Newton-Raphson**

---

## Özet

Bu projede, makine öğrenmesinde yaygın olarak kullanılan üç sayısal optimizasyon algoritması — Gradient Descent (GD), Adam ve Newton-Raphson — aynı kayıp yüzeyleri üzerinde karşılaştırılmıştır. Çalışma kapsamında dış optimizasyon kütüphaneleri (PyTorch, TensorFlow vb.) kullanılmamış; tüm türevler, Hessian matrisleri ve güncelleme kuralları yalnızca `numpy` ile açık biçimde uygulanmıştır.

Deneyler iki farklı karakterde kayıp fonksiyonu üzerinde yürütülmüştür:

1. **Kuadratik kayıp:** Dışbükey, sabit Hessian'lı ve analitik minimumu bilinen bir fonksiyon.
2. **Rosenbrock kaybı:** Non-convex, dar ve kıvrımlı bir vadiye sahip, birinci dereceden yöntemleri zorlayan klasik test fonksiyonu.

Proje, Clean Architecture ilkelerine uygun olarak `domain`, `use_cases` ve `interface_adapters` katmanlarına ayrılmış; `main.py` yalnızca bağımlılıkları bir araya getiren composition root olarak tasarlanmıştır. Sonuçlar, Newton-Raphson'ın çok az iterasyonda yakınsadığını; ancak Hessian tersinin $O(n^3)$ maliyeti nedeniyle yüksek boyutlu derin öğrenme problemlerinde doğrudan kullanılamayacağını göstermektedir. Adam, Hessian hesaplamadan parametre başına ölçekleme yaparak bu maliyet sorununa pratik bir çözüm sunmaktadır. Aynı katmanlı mimari ve sayısal kurallar saf MATLAB'e de port edilmiş; yakınsama eğrileri, boyut ölçekleme deneyi ve iki dildeki testlerle bulgular desteklenmiştir.

---

## 1. Giriş ve Amaç

Makine öğrenmesinde eğitim süreci, büyük ölçüde bir kayıp fonksiyonunun parametrelere göre minimize edilmesi problemidir. Kullanılan optimizasyon algoritması;

- modelin ne kadar hızlı yakınsadığını,
- hesaplama ve bellek maliyetini,
- yerel minimum ve eyer noktalarına karşı davranışını,
- hiperparametre duyarlılığını

doğrudan belirler.

Bu projenin amaçları şunlardır:

1. Gradient Descent, Adam ve Newton-Raphson algoritmalarını sıfırdan, yalnızca `numpy` kullanarak uygulamak.
2. Dışbükey ve non-convex iki kayıp yüzeyi üzerinde algoritmaları **aynı başlangıç noktasından** başlatarak karşılaştırmak.
3. İterasyon sayısı, süre, son hata ve yörünge bilgilerini standart bir sonuç nesnesinde kaydetmek.
4. 3 boyutlu kayıp yüzeyi, 2 boyutlu kontur-yörünge ve yarı-logaritmik yakınsama eğrileri üretmek.
5. Elde edilen sonuçları Taylor açılımı, gradyan, Hessian, koşul sayısı ve eyer noktası kavramları üzerinden yorumlamak.
6. Aynı mimariyi saf MATLAB'e port ederek sayısal eşliği ikinci bir uygulamada doğrulamak; boyut ölçekleme deneyiyle maliyet davranışını ölçmek.

---

## 2. Projenin Amacı ve Mimarisi

### 2.1 Katmanlı yapı

Proje, bağımlılık yönünün her zaman içeriye doğru olduğu dört katmandan oluşur:

```text
bitirme/
├── domain/                  # Saf matematiksel varlıklar
│   ├── loss_function.py
│   ├── quadratic_loss.py
│   └── rosenbrock_loss.py
├── use_cases/               # Optimizasyon ve benchmark iş kuralları
│   ├── base_optimizer.py
│   ├── gradient_descent.py
│   ├── adam.py
│   ├── newton_raphson.py
│   ├── optimization_result.py
│   ├── benchmark_controller.py
│   └── benchmark_result.py
├── interface_adapters/      # Türkçe konsol ve matplotlib adaptörleri
│   ├── labels.py
│   ├── console_reporter.py
│   └── matplotlib_visualizer.py
├── matlab/                  # Saf MATLAB portu (aynı katman sınırları)
├── tests/                   # 39 Python birim testi
├── docs/figures/            # Rapor ve README görselleri
├── scaling_analysis.py      # Boyut ölçekleme deneyi
├── main.py                  # Composition root
├── requirements.txt
├── PROJE_RAPORU.md
└── README.md
```

Bağımlılık grafiği:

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

Bu yön, Clean Architecture'ın **Dependency Rule** ilkesinin doğrudan uygulamasıdır: iç katmanlar dış katmanlardan haberdar değildir. `domain` yalnızca `numpy`'ye bağımlıdır; `use_cases` yalnızca `domain`'e; `interface_adapters` ise `domain` ve `use_cases`'e bağımlıdır.

`matlab/` klasörü aynı sınırları `+domain`, `+use_cases` ve `+interface_adapters` paketleriyle korur; `matlab/main.m` yalnızca composition root görevi görür ve ek toolbox gerektirmez. MATLAB portu, iki uygulamanın aynı hiperparametreler ve aynı başlangıç noktasıyla karşılaştırılabilmesi için aynı kayıp fonksiyonlarını, optimizasyon algoritmalarını ve benchmark adalet denetimlerini uygular.

### 2.2 Domain katmanı

Domain katmanı, optimizasyon algoritmalarından tamamen bağımsız matematiksel varlıkları içerir.

**`LossFunction`** soyut sınıfı bir port görevi görür ve şu sözleşmeyi tanımlar:

- `evaluate(parameters)`: $f(\mathbf{x})$
- `gradient(parameters)`: $\nabla f(\mathbf{x})$
- `hessian(parameters)`: $\nabla^2 f(\mathbf{x})$
- `validate_parameters(parameters)`: boyut ve sonluluk doğrulaması
- `dimension`, `is_convex`, `known_minimizer`, `known_minimum_value` metadata'sı

Bu port sayesinde optimizer'lar somut kayıp fonksiyonlarına değil, soyut matematiğe bağımlıdır.

**`QuadraticLoss`**, dışbükey referans yüzeyidir:

$$ f(\mathbf{x})=\frac{1}{2}(\mathbf{x}-\mathbf{c})^{\top}A(\mathbf{x}-\mathbf{c})+k $$

Varsayılan değerler:

$$ A=\begin{bmatrix}3 & 1\\1 & 2\end{bmatrix},\qquad \mathbf{c}=\begin{bmatrix}1\\1\end{bmatrix},\qquad k=0 $$

**`RosenbrockLoss`**, non-convex referans yüzeyidir:

$$ f(x,y)=(1-x)^2+100(y-x^2)^2 $$

Her iki sınıf da gradyan ve Hessian'ı analitik olarak hesaplar; sonlu farklarla yapılan doğrulamalar `tests/test_domain_loss_functions.py` içinde yer alır.

### 2.3 Use-case katmanı

**`BaseOptimizer`**, Template Method deseniyle ortak işleri tek yerde toplar:

1. Başlangıç noktasını doğrular.
2. Duvar saati ve CPU süresini ölçer.
3. Her adımda parametre vektörünü ve kayıp değerini kaydeder.
4. Yakınsama, ıraksama ve sayısal hata durumlarını tespit eder.
5. Değişmez bir `OptimizationResult` döndürür.

Alt sınıflar yalnızca `_compute_update()` metodunu uygular. Böylece üç algoritma aynı metrikleri birebir aynı biçimde raporlar.

**`OptimizationResult`** şu alanları içerir:

- `algorithm`, `loss_function`
- `initial_parameters`, `final_parameters`
- `initial_loss`, `final_loss`, `best_loss`, `best_parameters`
- `iterations`, `gradient_norm`
- `elapsed_seconds`, `cpu_seconds`
- `status`: `CONVERGED`, `MAX_ITERATIONS`, `DIVERGED`, `FAILED`
- `stop_reason`
- `trajectory`: her adımdaki parametreler
- `loss_history`: her adımdaki kayıp değerleri

`trajectory` ve `loss_history` dizileri salt-okunur hale getirilmiştir. Bu, benchmark verisinin sunum katmanı tarafından yanlışlıkla değiştirilmesini engeller.

**`BenchmarkController`**, optimizer'ları **factory** biçiminde alır. Her çalıştırmada yeni optimizer nesnesi üretildiği için Adam'ın momentum durumu önceki koşudan taşınmaz. Controller ayrıca şu adalet koşullarını zorunlu kılar:

- Tüm sonuçlar aynı kayıp fonksiyonuna aittir.
- Tüm sonuçlar aynı başlangıç vektöründen başlamıştır.
- Aynı benchmark içinde algoritma adları benzersizdir.

Bu koşullar `BenchmarkResult` oluşturulurken yeniden denetlenir; yani yalnızca controller'ın doğru davranmasına güvenilmez.

### 2.4 Interface/Adapter katmanı

- **`ConsoleReporter`**: Türkçe başlıklı özet tabloyu üretir.
- **`MatplotlibVisualizer`**: 3B kayıp yüzeyi, 2B kontur-yörünge ve yarı-logaritmik yakınsama eğrilerini PNG olarak kaydeder.
- **`labels.py`**: Kayıp fonksiyonu, algoritma ve durum adlarının Türkçe karşılıklarını merkezîleştirir.

Matplotlib adaptörü `Agg` backend'i kullanır; bu sayede grafikler ekran gerektirmeden, sunucu veya CI ortamında da üretilebilir. Sunum metinleri Türkçe, kod içindeki tüm tanımlayıcılar ve docstring'ler İngilizcedir. MATLAB portunda aynı rolü `matlab/+interface_adapters/` altındaki `Labels`, `ConsoleReporter` ve `PlotVisualizer` sınıfları üstlenir; grafikler `Visible off` ile üretildiği için ekransız makinelerde de çalışır.

### 2.5 Composition root ve testler

`main.py`, somut sınıfları bir araya getirir ve hiperparametreleri belirler; `scaling_analysis.py` de ölçekleme deneyinin kompozisyon köküdür. Bu dosyalar dışında hiçbir yerde somut bağımlılık birleştirilmez. Projede 39 Python birim testi bulunmaktadır:

```powershell
.\.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

Python testleri; türevlerin sonlu farklarla uyumunu, optimizer davranışlarını, yakınsama/ıraksama durumlarını, benchmark adalet koşullarını, Türkçe konsol çıktısını, üç grafik türünün PNG üretimini ve ölçekleme yardımcılarını kapsar.

MATLAB portu aynı sorumlulukları `matlab/` altında taşır ve 39 test içerir: `DomainLossTest`, `OptimizerTest`, `BenchmarkTest` ve `PresentationTest`. MATLAB tarafında çalıştırma komutları `cd matlab`, `run('main.m')` ve `runtests('tests')` şeklindedir. Bu ortamda MATLAB/Octave kurulu olmadığı için MATLAB testleri burada çalıştırılamamış, dosya/parantez dengesi, paket yükleme ve test keşfi statik olarak doğrulanmıştır; MATLAB kurulu bir ortamda aynı komutlarla çalıştırılabilir.

### 2.6 Clean Architecture açısından değerlendirme

| İlke | Projedeki karşılığı |
|---|---|
| Bağımlılık yönü | Domain hiçbir dış katmanı import etmez |
| Framework bağımsızlığı | Domain ve use-case katmanlarında matplotlib yoktur |
| Test edilebilirlik | Tüm matematik ve algoritmalar saf NumPy ile test edilir |
| Değiştirilebilirlik | Yeni bir optimizer `BaseOptimizer`'dan türetilir |
| Arayüz ayrımı | `LossFunction` portu; konsol ve matplotlib adaptörleri |
| Tek sorumluluk | Matematik, orkestrasyon ve sunum ayrı katmanlarda |
| Bağımlılık enjeksiyonu | `BenchmarkController` factory listesi alır; `main.py` enjekte eder |
| Taşınabilirlik | Aynı katman ve sözleşmeler saf MATLAB paketlerinde de korunur |

---

## 3. Matematiksel Arka Plan

### 3.1 Optimizasyon problemi

Parametre vektörü $\mathbf{x}\in\mathbb{R}^n$ olmak üzere amaç:

$$ \min_{\mathbf{x}} f(\mathbf{x}) $$

şeklinde yazılır. Kayıp fonksiyonu iki kez türevlenebilir kabul edilir. Gradient vektörü

$$ \nabla f(\mathbf{x})= \begin{bmatrix} \dfrac{\partial f}{\partial x_1}\\ \vdots\\ \dfrac{\partial f}{\partial x_n} \end{bmatrix} $$

ve Hessian matrisi

$$ \nabla^2 f(\mathbf{x})=H(\mathbf{x})= \begin{bmatrix} \dfrac{\partial^2 f}{\partial x_1^2} & \cdots & \dfrac{\partial^2 f}{\partial x_1\partial x_n}\\ \vdots & \ddots & \vdots\\ \dfrac{\partial^2 f}{\partial x_n\partial x_1} & \cdots & \dfrac{\partial^2 f}{\partial x_n^2} \end{bmatrix} $$

olarak tanımlanır. Fonksiyon iki kez sürekli türevlenebilirse Hessian simetriktir.

### 3.2 Taylor serisi ve optimizasyonun bağlantısı

Bir $\mathbf{x}$ noktası civarında küçük $\Delta$ adımı için ikinci dereceden Taylor açılımı:

$$ f(\mathbf{x}+\Delta) = f(\mathbf{x}) + \nabla f(\mathbf{x})^{\top}\Delta + \frac{1}{2}\Delta^{\top}H(\mathbf{x})\Delta + O(\|\Delta\|^3) $$

Bu açılım, optimizasyon yöntemlerinin temelini oluşturur:

**Birinci dereceden yaklaşım.** Yüksek mertebeli terimler ihmal edilirse:

$$ f(\mathbf{x}+\Delta)\approx f(\mathbf{x})+\nabla f(\mathbf{x})^{\top}\Delta $$

Bu doğrusal model, $\Delta$ sınırsızken aşağıdan sınırsızdır. Bu nedenle adımın büyüklüğü $\eta$ ile sınırlandırılır ve en dik iniş yönü seçilir:

$$ \Delta=-\eta\nabla f(\mathbf{x}) $$

Bu, Gradient Descent güncellemesidir. Yöntem yalnızca birinci türevi kullanır; eğrilik bilgisini görmez.

**İkinci dereceden yaklaşım.** Kuadratik modelin $\Delta$'ya göre türevi sıfıra eşitlenirse:

$$ \nabla f(\mathbf{x})+H(\mathbf{x})\Delta=0 $$

$$ \Delta=-H(\mathbf{x})^{-1}\nabla f(\mathbf{x}) $$

Bu, Newton-Raphson adımıdır. Model, eğriliği de hesaba kattığı için yerel kuadratik davranışa çok daha hızlı uyum sağlar.

Taylor açılımındaki üçüncü ve daha yüksek mertebeli terimler, modelin yerel geçerliliğini sınırlar. Hessian'ın pozitif tanımlı olmadığı bölgelerde ikinci dereceden model aşağıdan sınırsız olabilir; bu da saf Newton yönteminin non-convex yüzeylerde ıraksamasına yol açabilir.

### 3.3 Kuadratik kayıp

Kuadratik kayıp için:

$$ f(\mathbf{x})=\frac{1}{2}(\mathbf{x}-\mathbf{c})^{\top}A(\mathbf{x}-\mathbf{c})+k $$

$$ \nabla f(\mathbf{x})=A(\mathbf{x}-\mathbf{c}) $$

$$ H(\mathbf{x})=A $$

Varsayılan $A$ matrisinin özdeğerleri:

$$ \lambda_1\approx 1.382,\qquad \lambda_2\approx 3.618 $$

olduğundan $A$ simetrik ve pozitif tanımlıdır; fonksiyon kesin dışbükeydir ve tek global minimum $\mathbf{c}=(1,1)$ noktasındadır. Minimum değer $k=0$'dır.

Koşul sayısı:

$$ \kappa(A)=\frac{\lambda_{\max}}{\lambda_{\min}}\approx\frac{3.618}{1.382}\approx 2.618 $$

Bu, iyi koşullu bir problemdir. Buna rağmen GD'nin Newton'a göre çok daha fazla adım atması, eğrilik bilgisinin önemini gösterir.

### 3.4 Rosenbrock kaybı

$$ f(x,y)=(1-x)^2+100(y-x^2)^2 $$

Gradyan:

$$ \nabla f(x,y)= \begin{bmatrix} -2(1-x)-400x(y-x^2)\\ 200(y-x^2) \end{bmatrix} $$

Hessian:

$$ H(x,y)= \begin{bmatrix} 2-400y+1200x^2 & -400x\\ -400x & 200 \end{bmatrix} $$

Global minimum $(1,1)$ noktasındadır ve $f(1,1)=0$'dır. Minimumdaki Hessian'ın özdeğerleri yaklaşık

$$ \lambda_1\approx 0.399,\qquad \lambda_2\approx 1001.6 $$

olduğundan koşul sayısı yaklaşık $2509$'dur. Bu yüksek koşul sayısı, vadinin tabanı boyunca gradyanın çok küçük, vadiye dik yönde ise çok büyük olması anlamına gelir. GD bu nedenle vadi boyunca çok yavaş ilerler.

Hessian her noktada pozitif tanımlı değildir. Örneğin $(0,2)$ noktasında:

$$ H(0,2)= \begin{bmatrix} -798 & 0\\ 0 & 200 \end{bmatrix} $$

olup özdeğerleri $-798$ ve $200$'dir. Negatif özdeğer, fonksiyonun bu bölgede non-convex olduğunu kanıtlar. Bu durum `tests/test_domain_loss_functions.py` içinde ayrıca test edilmiştir.

### 3.5 Optimallik koşulları ve eyer noktaları

Bir $\mathbf{x}^{\ast}$ noktası için:

- **Birinci mertebe gerekli koşul:** $\nabla f(\mathbf{x}^{\ast})=0$
- **İkinci mertebe yeterli koşul (yerel minimum):** $H(\mathbf{x}^{\ast})$ pozitif tanımlıdır.
- **Eyer noktası:** $\nabla f(\mathbf{x}^{\ast})=0$ ve $H(\mathbf{x}^{\ast})$ belirsizdir; yani Hessian'ın hem pozitif hem negatif özdeğeri vardır.

Eyer noktaları, bazı yönlerde minimum, bazı yönlerde maksimum gibi davranan kritik noktalardır. Yüksek boyutlu non-convex problemlerde rastgele kritik noktaların önemli bir kısmının yerel minimum değil eyer noktası olması beklenir. Bu nedenle modern optimizer'ların eyer noktalarından kaçabilmesi kritik önemdedir.

---

## 4. Optimizasyon Algoritmaları

### 4.1 Gradient Descent

Güncelleme:

$$ \mathbf{x}_{k+1}=\mathbf{x}_k-\eta\nabla f(\mathbf{x}_k) $$

- **Maliyet:** Her iterasyonda $O(n)$; yalnızca gradyan saklanır.
- **Avantaj:** Basit, ucuz, büyük boyutlu problemlere uygundur.
- **Dezavantaj:** Öğrenme oranına duyarlıdır; kötü koşullu yüzeylerde zikzak çizer ve yavaş yakınsar.
- **Kuadratik durumda kararlılık:** En büyük özdeğer $L$ olmak üzere $\eta<2/L$ seçilmelidir. Bu projede kuadratik için $\eta=0.1$, Rosenbrock için $\eta=0.002$ kullanılmıştır.

### 4.2 Adam

Adam, gradyanın birinci momentini (momentum) ve ikinci momentini (RMSProp benzeri ölçekleme) birlikte tutar:

$$ m_k=\beta_1m_{k-1}+(1-\beta_1)g_k $$

$$ v_k=\beta_2v_{k-1}+(1-\beta_2)g_k^2 $$

$$ \hat{m}_k=\frac{m_k}{1-\beta_1^k},\qquad \hat{v}_k=\frac{v_k}{1-\beta_2^k} $$

$$ \mathbf{x}_{k+1}=\mathbf{x}_k-\eta\frac{\hat{m}_k}{\sqrt{\hat{v}_k}+\epsilon} $$

Burada $g_k=\nabla f(\mathbf{x}_k)$'dir. Bias düzeltme terimleri, ilk iterasyonlarda momentlerin sıfıra doğru yanlı olmasını engeller.

- **Maliyet:** Her iterasyonda $O(n)$; $m$ ve $v$ için $O(n)$ ek bellek.
- **Avantaj:** Parametre başına ölçekleme sayesinde farklı eğriliklere sahip yönlerde dengeli adım atar; momentum yerel düzlüklerde ilerlemeyi sürdürür.
- **Dezavantaj:** Gerçek Hessian bilgisini kullanmaz; bazı dışbükey problemlerde yakınsama garantisi zayıftır ve hiperparametrelere duyarlıdır.

### 4.3 Newton-Raphson

$$ \mathbf{x}_{k+1}=\mathbf{x}_k-\eta H(\mathbf{x}_k)^{-1}\nabla f(\mathbf{x}_k) $$

Bu projede $\eta=1.0$ (saf Newton) kullanılmış ve Hessian tersi açıkça `np.linalg.inv` ile hesaplanmıştır.

- **Kuadratik fonksiyonda:** $H=A$ sabit olduğundan tek adımda tam minimuma ulaşılır.
- **Maliyet:** Hessian'ın hesaplanması $O(n^2)$, tersinin alınması $O(n^3)$, Hessian'ın saklanması $O(n^2)$'dir.
- **Avantaj:** Yerel kuadratik yakınsama; az iterasyon.
- **Dezavantaj:** Yüksek boyutta ters matris maliyeti; Hessian'ın pozitif tanımlı olmadığı bölgelerde kararsızlık; tekil Hessian'da başarısızlık; gürültülü mini-batch gradyanlarıyla doğrudan uyumsuzluk.

Uygulamada `np.linalg.inv` yerine `np.linalg.solve` kullanmak sayısal olarak daha kararlıdır; ancak bu projede öğretici amaçla ve istenen biçimde açık ters matris kullanılmıştır.

### 4.4 Uygulamadaki ortak durma ölçütleri

- **Yakınsama:** $\|\nabla f(\mathbf{x}_k)\|_2\le 10^{-8}$
- **Maksimum iterasyon:** Fonksiyona ve algoritmaya göre 100–5000 arası.
- **Iraksama:** Parametre, kayıp veya gradyan sonlu değilse çalıştırma `DIVERGED` olarak durdurulur.
- **Sayısal başarısızlık:** Newton'da Hessian tekil ise `FAILED` döndürülür; program çökmez.

---

## 5. Deneysel Sonuçlar

### 5.1 Deney düzeni

- **Başlangıç noktası:** Her iki fonksiyon için de $(-1.5,\ 1.5)$
- **Yakınsama toleransı:** $10^{-8}$
- **Yazılım:** Python 3.14.10, NumPy 2.5.5, Matplotlib 3.11.2
- **Ortam:** Windows, yerel geliştirme makinesi
- **Ölçüm:** Tek deterministik koşu; süreler donanıma ve sistem yüküne göre değişebilir.
- **Grafikler:** Her manzara için 3B yüzey, kontur-yörünge ve yarı-logaritmik yakınsama eğrisi üretilir; yakınsama grafiğinde sıfır kayıplar $10^{-30}$ görsel tabanına kırpılır.
- **Ölçekleme deneyi:** Ayrı bir betikte köşegen kuadratik kayıplar üzerinde GD/Adam'ın 1000 iterasyonu ile Newton'un tek adımı karşılaştırılır; süreler 5 tekrarın medyanıdır ve tek BLAS iş parçacığı kullanılmıştır.

Hiperparametreler:

| Fonksiyon | GD $\eta$ | GD maks. iterasyon | Adam $\eta$ | Adam maks. iterasyon | Newton maks. iterasyon |
|---|---:|---:|---:|---:|---:|
| Kuadratik | 0.1 | 1000 | 0.05 | 1000 | 100 |
| Rosenbrock | 0.002 | 5000 | 0.05 | 5000 | 100 |

Adam için $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$ kullanılmıştır.

### 5.2 Kuadratik kayıp sonuçları

Başlangıç kaybı: $f(-1.5,1.5)=8.375$

| Algoritma | İterasyon | Süre (sn) | Son Hata | Durum |
|---|---:|---:|---:|---|
| Gradient Descent | 130 | 0.0047 | $3.361\times10^{-17}$ | Yakınsadı |
| Adam | 371 | 0.0174 | $1.094\times10^{-17}$ | Yakınsadı |
| Newton-Raphson | 1 | 0.0002 | $0.000$ | Yakınsadı |

**Yorum.** Kuadratik fonksiyonda Hessian sabittir. Newton-Raphson, $H^{-1}\nabla f$ adımıyla tek iterasyonda tam minimuma ulaşır. GD 130, Adam ise 371 iterasyon gerektirmiştir. Adam'ın GD'den daha yavaş kalması, öğrenme oranı ve moment dinamiklerinin bu küçük ölçekli, iyi koşullu problemde GD lehine sonuç vermesinden kaynaklanır; bu, Adam'ın her problemde daha hızlı olacağı anlamına gelmez.

![Kuadratik kayıp fonksiyonunun 3B yüzeyi](docs/figures/kuadratik_3d.png)

*Şekil 1. Kuadratik kayıp fonksiyonunun 3B yüzeyi. Sarı çarpı, bilinen minimumu $(1,1)$ göstermektedir.*

![Kuadratik kayıp yüzeyinde algoritma yörüngeleri](docs/figures/kuadratik_yorunge.png)

*Şekil 2. Kuadratik kayıp yüzeyinin kontur haritası üzerinde üç algoritmanın yörüngeleri. Kırmızı: GD, mavi: Adam, yeşil: Newton-Raphson.*

Şekil 2'de Newton-Raphson'un tek adımda merkeze ulaştığı, GD'nin eğrilik nedeniyle kavisli bir yol izlediği, Adam'ın ise başlangıçta daha büyük bir yay çizdikten sonra minimuma indiği görülmektedir. Kontur elipslerinin yönleri $A$ matrisinin özvektörleriyle uyumludur.

![Kuadratik kayıp fonksiyonunda yakınsama eğrileri](docs/figures/kuadratik_yakinsama.png)

*Şekil 3. Kuadratik kayıp fonksiyonunda kayıp değerinin iterasyona göre değişimi (yarı-logaritmik ölçek). Newton-Raphson tek adımda $0$ hataya ulaştığı için eğrisi görsel taban olan $10^{-30}$ değerinden çizilmiştir.*

### 5.3 Rosenbrock kaybı sonuçları

Başlangıç kaybı: $f(-1.5,1.5)=62.5$

| Algoritma | İterasyon | Süre (sn) | Son Hata | Durum |
|---|---:|---:|---:|---|
| Gradient Descent | 5000 | 0.1753 | $5.555\times10^{-5}$ | Maks. İterasyon |
| Adam | 3775 | 0.1368 | $9.826\times10^{-17}$ | Yakınsadı |
| Newton-Raphson | 6 | 0.0004 | $5.192\times10^{-25}$ | Yakınsadı |

**Yorum.** Rosenbrock yüzeyinde GD, 5000 iterasyonda bile $10^{-8}$ toleransına ulaşamamış; hatayı yalnızca $5.56\times10^{-5}$ seviyesine indirebilmiştir. Bunun nedeni, vadinin tabanı boyunca gradyanın çok küçük olması ve Hessian'ın yüksek koşul sayısıdır. Adam, parametre başına ölçekleme sayesinde 3775 iterasyonda toleransa ulaşmıştır. Newton-Raphson ise yalnızca 6 iterasyonda çok daha düşük bir hataya ulaşmıştır.

![Rosenbrock kayıp fonksiyonunun 3B yüzeyi](docs/figures/rosenbrock_3d.png)

*Şekil 4. Rosenbrock kayıp fonksiyonunun 3B yüzeyi. Yüzeyin üst kısmı $z=200$ ile sınırlandırılmıştır; aksi halde dik duvarlar vadinin ayrıntısını gizlemektedir.*

![Rosenbrock kayıp yüzeyinde algoritma yörüngeleri](docs/figures/rosenbrock_yorunge.png)

*Şekil 5. Rosenbrock kayıp yüzeyinin kontur haritası üzerinde üç algoritmanın yörüngeleri. Kırmızı: GD, mavi: Adam, yeşil: Newton-Raphson.*

Şekil 5'te GD'nin vadiye girdikten sonra taban boyunca çok yavaş ilerlediği, Adam'ın vadiye inişte bir miktar salınım yaptıktan sonra minimuma ulaştığı, Newton-Raphson'un ise Hessian bilgisiyle birkaç büyük sıçrama yaparak yakınsadığı görülmektedir.

![Rosenbrock kayıp fonksiyonunda yakınsama eğrileri](docs/figures/rosenbrock_yakinsama.png)

*Şekil 6. Rosenbrock kayıp fonksiyonunda kayıp değerinin iterasyona göre değişimi (yarı-logaritmik ölçek). GD 5000 iterasyon sonunda $5.555\times10^{-5}$ seviyesinde kalırken Adam ve Newton-Raphson çok daha düşük kayıplara ulaşmaktadır.*

### 5.4 Süre ve karmaşıklık değerlendirmesi

Bu deneyde $n=2$ olduğu için Newton'un $O(n^3)$ ters matris maliyeti pratikte çok küçüktür; bu nedenle Newton hem en az iterasyonda hem de en kısa sürede yakınsamıştır. Ancak bu sonuç yüksek boyutlu problemlere genellenemez:

| Yöntem | İterasyon maliyeti | Bellek | Yüksek boyutta uygunluk |
|---|---|---|---|
| Gradient Descent | $O(n)$ | $O(n)$ | Yüksek |
| Adam | $O(n)$ | $O(n)$ (momentler) | Yüksek |
| Newton-Raphson | $O(n^3)$ | $O(n^2)$ | Düşük |

$n=10^6$ parametreli bir modelde Hessian $10^{12}$ eleman içerir; float64 ile yaklaşık 8 TB bellek gerekir. Ters matrisin hesaplanması ise pratikte imkânsızdır. Bu nedenle derin öğrenmede tam Newton yöntemi yerine birinci dereceden veya yaklaşık ikinci dereceden yöntemler kullanılır.

**CPU süresi notu.** Kod, `time.process_time()` ile CPU süresini de kaydeder. Windows'ta bu sayacın çözünürlüğü yaklaşık 15.6 ms olduğundan kısa koşularda `cpu_seconds` değeri 0 görünebilir. Bu nedenle tablolarda duvar saati süresi (`elapsed_seconds`) kullanılmıştır.

### 5.5 Ölçekleme analizi

Boyutun maliyet üzerindeki etkisini doğrudan ölçmek için `scaling_analysis.py` betiği çalıştırılmıştır. Deneyde $n$ boyutlu, köşegen Hessian'lı ve dışbükey

$$ f(\mathbf{x})=\frac{1}{2}\sum_{i=1}^{n} d_i x_i^2,\qquad d_i=\mathrm{geometrik}\;(1\ldots 100) $$

biçiminde ayrıştırılabilir kuadratik kayıplar kullanılmıştır. GD ($\eta=1/100$) ve Adam ($\eta=0.01$) her boyut için 1000 iterasyonla, Newton-Raphson ise tek adımla çalıştırılmış; her ölçüm 5 tekrarın medyanıdır ve tek BLAS iş parçacığı kullanılmıştır. Ölçülen duvar saati süreleri:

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

*Şekil 7. Parametre boyutuna göre ölçülen çalışma süreleri (log-log ölçek). GD ve Adam 1000 iterasyon, Newton-Raphson 1 adım çalıştırılmıştır.*

Küçük boyutlarda Python çağrı ve döngü giderleri baskın olduğundan GD ve Adam süreleri neredeyse yatay kalır. Buna karşılık Newton-Raphson'un tek adımı, $n$ büyüdükçe $O(n^3)$ ters matris ve $O(n^2)$ Hessian üretimi nedeniyle hızla artar: $n=1600$ için tek Newton adımı yaklaşık $0.295$ sn sürerken GD'nin 1000 iterasyonu yaklaşık $0.048$ sn ve Adam'ın 1000 iterasyonu yaklaşık $0.069$ sn sürmüştür. Bu sonuç, düşük boyutta iterasyon sayısındaki büyük avantajın yüksek boyutta yerini maliyet dezavantajına bıraktığını deneysel olarak göstermektedir. Süreler yerel makineye ve sistem yüküne göre değişir; tablo eğilimleri göstermek amacıyla yorumlanmalıdır. Ham ölçümler `outputs/olcekleme.csv` dosyasına yazılır.

### 5.6 Genel değerlendirme

- **Kuadratik yüzey:** Newton açık ara en verimli; GD ve Adam makul sürede yakınsıyor.
- **Rosenbrock yüzeyi:** Newton en az iterasyon; Adam en iyi pratik denge; GD yetersiz.
- **Yörüngeler:** Newton'un büyük sıçramaları, Hessian tersinin yerel kuadratik model üzerindeki etkisini gösteriyor.
- **Maliyet:** Küçük boyutta Newton'un iterasyon üstünlüğü baskın; büyük boyutta $O(n^3)$ maliyeti baskın hale gelir. Ölçekleme deneyi bu geçişi $n=1600$ civarında açıkça göstermektedir.
- **Ölçekleme:** GD ve Adam'ın 1000 iterasyonu $n=1600$'da Newton'un tek adımından daha kısa sürmüştür; ancak bu, daha az iterasyon isteyen Newton'un toplam maliyet üstünlüğünü ortadan kaldırmaz, yalnızca boyutun belirleyici olduğunu gösterir.

---

## 6. Eyer Noktaları ve Non-Convex Analiz

### 6.1 Teorik çerçeve

Eyer noktası, $\nabla f(\mathbf{x}^{\ast})=0$ olmasına rağmen Hessian'ın hem pozitif hem negatif özdeğere sahip olduğu kritik noktadır. Böyle bir noktada:

- pozitif özdeğere karşılık gelen yönde fonksiyon artar,
- negatif özdeğere karşılık gelen yönde fonksiyon azalır.

Gradient Descent, eyer noktasına yaklaşırken gradyan normu küçüldüğü için yavaşlar. Gürültüsüz ve tam gradyanlı birinci dereceden yöntem, tam eyer noktasında teorik olarak durabilir; pratikte sayısal hata veya momentum bu noktadan ayrılmayı sağlar. Newton yöntemi ise Hessian'ın negatif eğrilikli yönlerini kullanarak eyer noktasından uzaklaşabilir; ancak Hessian'ın belirsiz olması adımın iniş yönünde olmasını garanti etmez. Hessian tekil ise yöntem doğrudan başarısız olur.

### 6.2 Rosenbrock özelinde durum

Standart iki boyutlu Rosenbrock fonksiyonunun tek durağan noktası $(1,1)$ global minimumudur; yani klasik anlamda bir eyer noktası veya ikinci bir yerel minimum içermez. Buna rağmen:

- Hessian, $(0,2)$ gibi noktalarda negatif özdeğere sahiptir; bu, yüzeyin non-convex olduğunu gösterir.
- Vadi tabanındaki Hessian'ın koşul sayısı yaklaşık 2509'dur; yani bazı yönlerde eğrilik çok küçük, bazılarında çok büyüktür.
- Bu geometri, eyer noktalarının yol açtığı "gradyan küçülmesi" ve "yönsel dengesizlik" etkilerine benzer davranış üretir.

Bu nedenle Rosenbrock deneyi, gerçek bir eyer noktası testi değil; **kötü koşullu, non-convex bir vadi** testidir. Raporun bu ayrımı yapması, sonuçların doğru yorumlanması açısından önemlidir.

### 6.3 Gerçek bir eyer noktası testi (gelecek çalışma)

Eyer noktası davranışını ayrıca görmek için basit bir fonksiyon kullanılabilir:

$$ f(x,y)=x^2-y^2 $$

Bu fonksiyonun gradyanı $(2x,-2y)$, Hessian'ı $\mathrm{diag}(2,-2)$'dir. Orijinde gradyan sıfırdır; Hessian'ın özdeğerleri $+2$ ve $-2$ olduğundan orijin bir eyer noktasıdır. GD bu noktada $x$ yönünde sönümlenirken $y$ yönünde uzaklaşır; Newton ise negatif eğrilikli yönde büyük adımlar atarak eyer noktasından uzaklaşır. Bu fonksiyon mevcut projeye eklenmemiştir; gelecek çalışma olarak değerlendirilebilir.

---

## 7. Tartışma: Newton Neden Derin Öğrenmede Yaygın Değil?

Newton-Raphson'ın bu deneydeki üstünlüğü, yalnızca iki boyutlu ve deterministik bir ortamda geçerlidir. Derin öğrenmede karşılaşılan güçlükler şunlardır:

1. **Hesap maliyeti:** Hessian tersi $O(n^3)$'tür. Milyonlarca parametreli modellerde bu maliyet kabul edilemez.
2. **Bellek maliyeti:** Hessian $O(n^2)$ bellek gerektirir. $n=10^6$ için bu yaklaşık 8 TB'dır.
3. **Belirsiz Hessian:** Mini-batch kaybının Hessian'ı gürültülüdür ve sık sık pozitif tanımlı değildir. Saf Newton adımı iniş yönünde olmayabilir.
4. **Eyer noktaları:** Negatif eğrilikli yönlerde Newton'un davranışı kararsız olabilir; damping veya line search gerekir.
5. **Stokastik gradyanlar:** Newton, tam Hessian ve gradyan varsayar; SGD'nin gürültülü doğasıyla doğrudan uyumlu değildir.

Adam bu sorunlara şu şekilde yanıt verir:

- Hessian'ı hiç hesaplamaz; yalnızca gradyanın birinci ve ikinci momentlerini tutar.
- İkinci moment, parametre başına etkin öğrenme oranı oluşturur; farklı eğriliklere sahip yönleri dengeler.
- Momentum, düz bölgelerde ve küçük gradyanlı vadilerde ilerlemeyi sürdürür.
- Bellek ve işlem maliyeti $O(n)$'dir; milyonlarca parametreye ölçeklenir.
- Mini-batch eğitiminde doğrudan kullanılabilir.

Bununla birlikte Adam, gerçek eğrilik bilgisini kullanmadığı için Newton'un hızlı yerel yakınsamasını garanti etmez. Literatürde bu boşluğu doldurmak için L-BFGS, K-FAC, doğal gradyan ve Hessian-free yöntemler gibi ara yaklaşımlar önerilmiştir.

---

## 8. Sınırlılıklar

- Deneyler iki boyutlu, deterministik ve tam gradyanlıdır; gerçek derin öğrenme mini-batch gürültüsünü içermez.
- Tek bir başlangıç noktası ve tek bir koşu kullanılmıştır; istatistiksel hata çubukları yoktur.
- Hiperparametreler manuel seçilmiştir; algoritmalar arasında tam bir adil ayar optimizasyonu yapılmamıştır.
- Newton uygulaması saf Newton'dur; line search, damping veya Hessian düzenlileştirmesi içermez.
- Standart 2B Rosenbrock fonksiyonu gerçek bir eyer noktası içermez; bu nedenle eyer noktası analizi kısmen teorik düzeyde kalmıştır.
- Süre ölçümleri tek makineye özgüdür; CPU sayacının çözünürlüğü kısa koşularda sınırlıdır. Ölçekleme deneyi de tek BLAS iş parçacığıyla ve sınırlı sayıda tekrarla yapılmıştır.
- MATLAB portu bu ortamda MATLAB/Octave kurulu olmadığı için çalıştırılamamış; dosya/parantez dengesi, paket çözümlemesi ve test keşfi statik doğrulayıcılarla denetlenmiştir.
- Lojistik regresyon gibi gerçek bir makine öğrenmesi kaybı yerine kuadratik referans kullanılmıştır.

---

## 9. Sonuç

Bu projede üç optimizasyon algoritması, Clean Architecture ilkelerine uygun modüler bir Python mimarisi içinde sıfırdan uygulanmış ve iki farklı kayıp yüzeyinde karşılaştırılmıştır.

Elde edilen temel sonuçlar:

1. **Newton-Raphson**, kuadratik fonksiyonda 1, Rosenbrock'ta 6 iterasyonda yakınsayarak iterasyon açısından açık ara en verimli yöntem olmuştur.
2. **Adam**, Rosenbrock gibi kötü koşullu non-convex yüzeylerde GD'ye göre çok daha etkili olmuş; 3775 iterasyonda $10^{-8}$ toleransına ulaşmıştır.
3. **Gradient Descent**, basit ve ucuz olmasına rağmen Rosenbrock'ta 5000 iterasyonda bile istenen toleransa ulaşamamıştır.
4. Newton'un iterasyon üstünlüğü, yüksek boyutlu problemlerde $O(n^3)$ ters matris ve $O(n^2)$ bellek maliyeti nedeniyle kaybolur. Adam, $O(n)$ maliyetiyle bu ölçeklenme sorununa pratik bir çözüm sunar.
5. Rosenbrock deneyi, gerçek bir eyer noktası içermese de kötü koşullu non-convex vadilerin birinci dereceden yöntemleri nasıl yavaşlattığını ve Hessian tabanlı yöntemlerin neden kararsız olabileceğini göstermektedir.
6. Boyut ölçekleme deneyi, sabit bir iterasyon bütçesinde Newton'un tek adımının maliyetinin $n$ büyüdükçe hızla arttığını ve $n=1600$'da GD/Adam'ın 1000 iterasyonundan daha uzun sürdüğünü göstermektedir. Aynı üç algoritma saf MATLAB portunda da çalıştırılabilir durumdadır.

Proje; katmanlı mimarisi, değişmez sonuç nesneleri, kapsamlı testleri, Python ve MATLAB sürümleri ve Türkçe görselleştirmeleriyle hem deneysel hem de yazılım mühendisliği açısından tekrar üretilebilir bir karşılaştırma altyapısı sunmaktadır.

---

## 10. Çalıştırma ve Yeniden Üretim

Bağımlılıkları yükleme:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Benchmark ve grafikleri üretme:

```powershell
.\.venv\Scripts\python.exe main.py
```

Boyut ölçekleme deneyini çalıştırma:

```powershell
.\.venv\Scripts\python.exe scaling_analysis.py
```

Testleri çalıştırma:

```powershell
.\.venv\Scripts\python.exe -W error -m unittest discover -s tests -v
```

MATLAB portunu çalıştırma (proje kökünden veya `matlab` klasöründen):

```matlab
run('matlab/main.m')
addpath('matlab');
runtests('matlab/tests');
```

Üretilen çıktılar:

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

Rapor içindeki şekiller, ilgili PNG dosyalarının `docs/figures/` altındaki kopyalarıdır. MATLAB betiği aynı altı grafiği `matlab/outputs/` altına üretir. `outputs/` ve `matlab/outputs/` üretilen dosyalar olduğu için Git tarafından izlenmez.

---

## 11. Kaynaklar

1. Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer.
2. Boyd, S., & Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
3. Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR*.
4. Rosenbrock, H. H. (1960). An Automatic Method for Finding the Greatest or Least Value of a Function. *The Computer Journal*, 3(3), 175–184.
5. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
6. Dauphin, Y. N., Pascanu, R., Gulcehre, C., Cho, K., Ganguli, S., & Bengio, Y. (2014). Identifying and attacking the saddle point problem in high-dimensional non-convex optimization. *NeurIPS*.
7. Martens, J. (2010). Deep learning via Hessian-free optimization. *ICML*.

---

## Ek: Dosya Sorumlulukları

| Dosya | Sorumluluk |
|---|---|
| `domain/loss_function.py` | Kayıp fonksiyonu portu ve parametre doğrulama |
| `domain/quadratic_loss.py` | Dışbükey kuadratik kayıp |
| `domain/rosenbrock_loss.py` | Non-convex Rosenbrock kaybı |
| `use_cases/base_optimizer.py` | Ortak optimizasyon döngüsü ve metrik kaydı |
| `use_cases/gradient_descent.py` | GD güncellemesi |
| `use_cases/adam.py` | Adam güncellemesi ve moment durumu |
| `use_cases/newton_raphson.py` | Hessian tersi ile Newton adımı |
| `use_cases/optimization_result.py` | Değişmez koşu sonucu |
| `use_cases/benchmark_controller.py` | Ortak başlangıçlı benchmark orkestrasyonu |
| `use_cases/benchmark_result.py` | Benchmark bütünlük denetimleri |
| `interface_adapters/console_reporter.py` | Türkçe konsol tablosu |
| `interface_adapters/matplotlib_visualizer.py` | 3B yüzey, yörünge ve yakınsama grafikleri |
| `interface_adapters/labels.py` | Türkçe arayüz etiketleri |
| `main.py` | Ana benchmark composition root ve hiperparametreler |
| `scaling_analysis.py` | Boyut ölçekleme deneyi ve rapor grafiği |
| `tests/` | 39 Python birim testi |
| `matlab/+domain/`, `matlab/+use_cases/`, `matlab/+interface_adapters/` | Saf MATLAB portu (aynı katman sınırları) |
| `matlab/main.m` | MATLAB composition root |
| `matlab/tests/` | 39 MATLAB testi (4 test sınıfı) |
