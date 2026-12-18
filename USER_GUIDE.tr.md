# StrataScan Kullanım Kılavuzu (`v0.3.5`)

> 🌐 **Dil / Language:** [English (`USER_GUIDE.md`)](USER_GUIDE.md) · **Türkçe (`USER_GUIDE.tr.md`)**

**StrataScan**, yakın-yüzey sismik kırılma (**P** ve **SH**) verilerinde otomatik ilk varış seçimi (*first-break picking*), İnsan-Döngüde (*Human-in-the-Loop*, HIL) manuel kalite kontrolü, 1B/2B hız-derinlik modellemesi, harmonik $V_{s30}$ hesabı ve **%100 deterministik TBDY 2018 Tablo 16.1** zemin sınıfı raporlaması yapan açık kaynaklı bir iş istasyonudur.

> Bu kılavuz, arayüzdeki **her düğme, kaydırıcı, sekme, uyarı kodu ve dışa aktarım formatının** ne olduğunu, ne işe yaradığını ve saha/laboratuvar iş akışlarında nasıl kullanıldığını adım adım açıklar. Arayüz hem **Türkçe (`TR`)** hem **İngilizce (`EN`)** çalışır; kılavuzda her iki etiket de parantez içinde verilmiştir.

---

## İçindekiler

1. [Temel İlkeler ve Sistem Mimarisi](#1-temel-ilkeler-ve-sistem-mimarisi)
2. [Kurulum, Başlatma ve Ortam Değişkenleri](#2-kurulum-başlatma-ve-ortam-değişkenleri)
3. [Arayüzün Genel Düzeni ve Durum Çubuğu](#3-arayüzün-genel-düzeni-ve-durum-çubuğu)
4. [Sol Kenar Çubuğu (Sidebar) Rehberi](#4-sol-kenar-çubuğu-sidebar-rehberi)
   - [4.1 Tek Tıkla Demo Senaryoları](#41-tek-tıkla-demo-senaryoları)
   - [4.2 Veri Kaynağı ve Dalga Tipi (`P` / `SH`)](#42-veri-kaynağı-ve-dalga-tipi-p--sh)
   - [4.3 İlk Varış Algoritması (`Picker Engine`)](#43-ilk-varış-algoritması-picker-engine)
   - [4.4 Sinyal Ön İşleme (`Signal Preprocessing`)](#44-sinyal-ön-işleme-signal-preprocessing)
   - [4.5 Sismogram Görünümü (`Seismogram Display`)](#45-sismogram-görünümü-seismogram-display)
5. [5 Sekmenin Ayrıntılı Kullanım Rehberi](#5-5-sekmenin-ayrıntılı-kullanım-rehberi)
   - [5.1 Sekme 1: Sismogram & HIL](#51-sekme-1-sismogram--hil)
   - [5.2 Sekme 2: Spektrum & XAI](#52-sekme-2-spektrum--xai)
   - [5.3 Sekme 3: Hız Modeli & TBDY 2018](#53-sekme-3-hız-modeli--tbdy-2018)
   - [5.4 Sekme 4: Rapor & Dışa Aktarım](#54-sekme-4-rapor--dışa-aktarım)
   - [5.5 Sekme 5: Gelişmiş & Ekosistem (`B1` · `B2` · `B3`)](#55-sekme-5-gelişmiş--ekosistem-b1--b2--b3)
6. [Uçtan Uca Pratik Saha İş Akışları (4 Reçete)](#6-uçtan-uca-pratik-saha-iş-akışları-4-reçete)
7. [REST API ve Komut Satırı Kullanımı](#7-rest-api-ve-komut-satırı-kullanımı)
8. [Sık Sorulan Sorular ve Sorun Giderme](#8-sık-sorulan-sorular-ve-sorun-giderme)

---

## 1. Temel İlkeler ve Sistem Mimarisi

StrataScan üç katı mühendislik kuralı üzerine kurulmuştur:

1. **Ayrık Mimari (Decoupled FastAPI + Streamlit):**
   Tüm sinyal işleme, yapay zekâ (*LightGBM*), ters çözüm ve yönetmelik hesapları **FastAPI** sunucusunda (`:8000`) çalışır. **Streamlit** arayüzü (`:8501`) yalnızca görselleştirme ve kullanıcı etkileşimi sağlayan ince istemcidir.
2. **Jeofizik Bütünlük (`SPEC 5.1` — `P` ve `SH` Ayrımı):**
   - `P` dalgası kırılma modeli yalnızca $V_p$ katmanları üretir; $V_p$ değerinden doğrudan yönetmeliğe uygun $V_{s30}$ veya TBDY 2018 zemin sınıfı üretilmesi programatik olarak engellenir.
   - Gerçek $V_s$ ve yönetmeliğe esas $V_{s30}$ yalnızca **SH kırılma** veya içe aktarılan **Geopsy / MASW / sondaj `Vs(z)`** profilleriyle hesaplanır.
   - İstenirse P dalgası için kullanıcı onayıyla ampirik $V_p \to V_s$ kestirimi açılabilir; ancak bu durumda tüm çıktılar **"Ön Değerlendirme / Yönetmelik Uyumlu Değildir"** uyarısıyla damgalanır.
3. **Deterministik TBDY 2018 (Sıfır LLM / Sıfır Halüsinasyon):**
   Zemin sınıflandırması (`ZA–ZF`), sınır eşikleri ve özel zemin tetikleyicileri tamamen denetlenmiş deterministik Python kurallarıyla çalışır. Aynı girdi her zaman birebir aynı sonucu ve aynı **SHA-256** denetim özetini üretir.

---

## 2. Kurulum, Başlatma ve Ortam Değişkenleri

### Yöntem A — Yerel Python (`3.11+`) İle Çalıştırma (Önerilen Geliştirme Modu)

1. Bağımlılıkları kurun:
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip
   pip install -e ".[ml,api,viz,ui,dev]"
   ```
2. **İki ayrı terminalde** önce FastAPI arka ucunu, sonra Streamlit arayüzünü başlatın:
   ```bash
   # Terminal 1 — FastAPI Arka Uç (:8000)
   uvicorn stratascan.api.main:app --host 127.0.0.1 --port 8000

   # Terminal 2 — Streamlit İş İstasyonu (:8501)
   streamlit run src/stratascan/ui/app.py
   ```
3. Tarayıcıdan **`http://127.0.0.1:8501`** adresini açın.
   *(API dokümantasyonu/Swagger arayüzü: **`http://127.0.0.1:8000/docs`**)*

### Yöntem B — Docker Compose (API + UI Konteynerleri)

```bash
docker compose up --build
```
- Streamlit İş İstasyonu: `http://localhost:8501`
- FastAPI Swagger: `http://localhost:8000/docs`

### Yöntem C — Tek Konteyner Canlı Demo (Hugging Face Spaces / Render)

```bash
docker build -t stratascan-demo .
docker run --rm -p 7860:7860 stratascan-demo /app/scripts/start_demo.sh
```

### Ortam Değişkenleri (`.env.example`)

Yerel ayarlar için `.env.example` dosyasını `.env` olarak kopyalayıp özelleştirebilirsiniz (`.env` dosyası git'e eklenmez):

| Değişken | Varsayılan | Açıklama |
| :--- | :--- | :--- |
| `STRATASCAN_API_URL` | `http://127.0.0.1:8000` | Streamlit istemcisinin bağlanacağı FastAPI adresi |
| `STRATASCAN_MAX_UPLOAD_MB` | `25` | Yüklenebilecek en büyük SEG-2 / SEG-Y dosya boyutu (MB, 1–500) |
| `STRATASCAN_MAX_PDF_IMAGE_MB` | `5.0` | PDF raporuna gömülecek PNG grafiği boyut sınırı (MB) |
| `STRATASCAN_MODELS_DIR` | `models` | LightGBM `P` ve `SH` model dosyalarının dizini |
| `STRATASCAN_SAMPLE_DATA_DIR` | `data/sample` | Hazır örnek sismik dosyaların dizini |
| `STRATASCAN_LOG_LEVEL` | `INFO` | Log seviyesi (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `STRATASCAN_LOG_FORMAT` | `console` | Log biçimi (`console` veya `json`) |

---

## 3. Arayüzün Genel Düzeni ve Durum Çubuğu

Arayüz açıldığında en üstte **Komut Başlığı** ve **Dil Seçici**, solda **Kontrol Kenar Çubuğu**, ortada ise **5 Ana Sekme** yer alır.

### Üst Komut Çubuğu

Sol tarafta o an incelenen veri setinin özeti gösterilir:
`STRATASCAN · <dosya_adı> · <kanal_sayısı> ch · <P-Dalgası / SH-Dalgası>`

Sağ tarafta ise sistem sağlık göstergesi bulunur:
- 🟢 **Yeşil (`API ve LightGBM Hazır` / `API & LightGBM Ready`):** FastAPI çalışıyor ve hem `P` hem `SH` LightGBM modelleri belleğe yüklenmiş durumda.
- 🟡 **Sarı (`API Hazır (Model Eksik)` / `API Ready (Model Missing)`):** API ayakta ancak LightGBM modeli bulunamadı; klasik `AIC + Physics` veya `STA/LTA + Physics` modları kullanılabilir.
- 🔴 **Kırmızı (`API Kapalı` / `API Offline`):** `:8000` portundaki FastAPI sunucusuna ulaşılamıyor. Ekranda gösterilen `uvicorn` komutunu çalıştırın.

### Dil Seçimi (`EN | TR`)
Sağ üst köşedeki **`EN | TR`** anahtarı arayüzdeki tüm metinleri, XAI karar açıklamalarını, TBDY 2018 açıklamalarını ve **Sekme 4'te oluşturulan PDF raporunun dilini** anında değiştirir.

### Dinamik Sekme Rozetleri
5 sekmenin başlıkları mevcut analiz durumunu özetleyen canlı rozetler taşır:
1. `1. Sismogram & HIL (23/24)` → Geçerli ilk varış seçimi yapılan kanal / toplam kanal.
2. `2. Spektrum & XAI (50 Hz ✓)` → Aktif şebeke notch filtresi durumu (`50 Hz ✓`, `60 Hz ✓` veya `Notch Yok`).
3. `3. Hız Modeli & TBDY (ZC)` → `SH` verisinde TBDY sınıfı (`ZA–ZF`); `P` verisinde ampirik dönüşüm kapalıysa `Yalnızca Vp` (`Vp Only`).
4. `4. Rapor & Dışa Aktarım`
5. `5. Gelişmiş & Ekosistem`

---

## 4. Sol Kenar Çubuğu (Sidebar) Rehberi

Kenar çubuğu 5 bölümden oluşur. Burada yapılan her değişiklik (ön işleme, algoritma, görselleştirme) ilgili sekmeleri otomatik günceller.

### 4.1 Tek Tıkla Demo Senaryoları

Sistemi kendi verinizi yüklemeden test etmek veya sunum yapmak için 4 hazır senaryo bulunur:

| Düğme (`TR` / `EN`) | Veri Kaynağı ve Fiziksel Özellikleri | Ne İçin Kullanılır? |
| :--- | :--- | :--- |
| **Örnek Saha (24 Kanal SEG-Y)** / *Sample Field (24ch SEG-Y)* | Paketli 24 kanallı P-dalgası SEG-Y kaydı (Kanal 12 ölü) | Hızlı başlangıç, ölü kanal algılama ve temel P kırılma akışı |
| **Gerçek Saha SEG-2 — Yüzey Dalgası** / *Real Field SEG-2 — Ground Roll* | Açık kaynaklı MIT Refrapy Ex2 gerçek saha SEG-2 atışı (`refrapy_ex2_shot1.dat`, 4000 Hz, 24 kanal) | `150–350 ms` arası güçlü Rayleigh yüzey dalgasını reddedip zayıf kırılma baş dalgalarını yakalamayı ve uzak kanallarda düşük SNR uyarılarını göstermek |
| **Zorlu Şehir İçi (3 dB + 50 Hz + 2 Ölü)** / *Harsh Urban* | 24 kanallı, `3 dB` SNR, minimum fazlı `60 Hz` dalgacık, güçlü `50 Hz` şebeke gürültüsü, uzak-ofset sönümlemesi ve 2 ölü kanal (`Ch 6`, `Ch 18`, `seed=303`) | Şiddetli şehir içi gürültüde LightGBM + fizik filtresi + 50 Hz harmonik notch başarımını görmek |
| **SH Kayma Dalgası (Tam TBDY 2018)** / *SH Shear-Wave* | 24 kanallı, `14 dB` SNR, `45 Hz` SH sentetik veri; 3 katman `[180, 340, 620] m/s`, kalınlıklar `[5, 10] m`, `Ch 12` ölü (`seed=404`) | Gerçek $V_s$ modellemesi, $V_{s30}$ hesabı (`~368 m/s`, ZC/ZD sınırı yakını) ve tam TBDY 2018 JSON/PDF raporunu deneyimlemek |

### 4.2 Veri Kaynağı ve Dalga Tipi (`P` / `SH`)

- **Veri Kaynağı (`Data Input`):**
  - **Hazır Senaryo (`Preset Scenario`):** Yukarıdaki 4 senaryodan aktif olanı kullanır.
  - **SEG-2 / SEG-Y Yükle (`Upload SEG-2 / SEG-Y`):** Bilgisayarınızdan `.sgy`, `.segy`, `.sg2`, `.seg2` veya `.dat` uzantılı (varsayılan en fazla `25 MB`) saha atış kaydı yükler.
  - **Özel Sentetik (`Custom Synthetic`):** Kendi kontrollü deneyinizi oluşturmanız için 3 ayar açar:
    - `SNR (dB)` (`2.0–25.0`): Sinyal/gürültü oranı.
    - `Dalgacık` (`Wavelet`): `minimum_phase` (nedensel Berlage, gerçekçi çekiç/patlayıcı vuruşu) veya `ricker` (sıfır-fazlı simetrik dalgacık).
    - `Seed`: Tekrarlanabilir rastgele sayı tohumu.
- **Önemli Not:** Veri kaynağını veya senaryoyu değiştirdiğinizde, önceki veri setine ait manuel HIL düzeltmeleri, mute işaretleri ve özel TBDY zemin koşulları otomatik olarak sıfırlanır.

- **Dalga Tipi (`Wave Type` — `P` / `SH`):**
  Bu seçim arayüzdeki **4 mekanizmayı birden** değiştirir:
  1. **LightGBM Modeli:** `P` için `first_break_lgbm_p.txt` (836 KB), `SH` için `first_break_lgbm_sh.txt` (825 KB) modeli kullanılır.
  2. **Varsayılan Bandpass Aralığı:** `P` için `15–180 Hz`, `SH` için `8–120 Hz`.
  3. **Fizik Filtresi Hız Konisi:** `P` için `150–6500 m/s`, `SH` için `55–3500 m/s`.
  4. **TBDY 2018 Yetkisi:** `P` seçiliyken $V_{s30}$ kilitlidir (yalnızca açık onayla ampirik kestirim açılabilir); `SH` seçiliyken doğrudan $V_{s30}$ ve TBDY 2018 raporu üretilir.

### 4.3 İlk Varış Algoritması (`Picker Engine`)

| Seçenek | İçerik | Ne Zaman Tercih Edilmeli? |
| :--- | :--- | :--- |
| **Hibrit + Fizik** (`hybrid`) | Nedensel STA/LTA + Maeda AIC + 35 özellikli LightGBM + PAVA/Hız Konisi fizik filtresi | **Varsayılan mod.** Gürültülü saha/şehir içi verilerde ve güçlü yüzey dalgası (ground roll) içeren kayıtlarda en dengeli sonuçları verir. |
| **Yalnızca AIC + Fizik** (`aic_physics`) | ML çalıştırılmaz (`~42 ms` düşük gecikme); dalga tipine kalibre edilmiş Maeda AIC + fizik filtresi | Temiz saha SEG-2 kayıtlarında veya Sekme 2'deki XAI kartı *"ML ile AIC arasındaki medyan fark > 4.0 ms"* uyarısı verdiğinde en yüksek hassasiyet için idealdir. |
| **Yalnızca STA/LTA + Fizik** (`sta_lta_physics`) | ML çalıştırılmaz; klasik enerji oranı STA/LTA + fizik filtresi | Hızlı ön kontrol veya klasik enerji tabanlı kıyaslama yapmak istediğinizde. |

### 4.4 Sinyal Ön İşleme (`Signal Preprocessing`)

- **Bandpass (Hz) (`4.0 – 300.0 Hz`):** 2. dereceden Butterworth bant geçiren filtre. Alçak frekanslı yüzey dalgası/yürüyüş gürültüsü ve yüksek frekanslı rüzgâr/elektronik parazitleri bastırır (`P` varsayılanı `15–180 Hz`, `SH` varsayılanı `8–120 Hz`).
- **Şebeke Notch Filtresi (`Mains Power-Line Notch` — `Kapalı / 50 Hz / 60 Hz`):**
  - Türkiye ve Avrupa saha verileri için **`50 Hz`**, Amerika verileri için **`60 Hz`** seçin (hem `1.` hem `3.` harmoniği, ör. `50 Hz` ve `150 Hz` bastırır).
  - StrataScan, standart notch filtrelerin sessiz ilk-varış öncesi bölgeye yapay sinüs sızdırmasını önlemek için **sessiz-ağırlıklı Butler–Russell harmonik çıkarma** yöntemini kullanır ve dar bantta en az `+6 dB` spektral belirginlik varsa uygular.
- **Sıfır-Faz Filtre (`Zero-Phase Filter — sosfiltfilt`):**
  - Varsayılan olarak **kapalıdır** (`nedensel / causal` Butterworth kullanılır).
  - *Neden kapalı?* `sosfiltfilt` ileri+geri çalıştığı için keskin ilk varış öncesinde yapay **ön-çınlama (precursor ringing)** oluşturur ve STA/LTA/AIC seçimlerini birkaç milisaniye erkene çekebilir. Yalnızca görsel faz kaymasız inceleme yapmak istediğinizde açın.
- **AGC Normalizasyonu (`AGC Normalization`):**
  - Varsayılan olarak kapalıdır (her iz kendi tepe genliğine göre normalize edilir). Uzak ofsetlerde sinyal çok zayıf kalıyorsa görsel inceleme için AGC'yi açabilirsiniz.

### 4.5 Sismogram Görünümü (`Seismogram Display`)

- **Çizim Modu (`Render Mode`):**
  - **Hibrit (`Hybrid`):** Arkada çift kutuplu renk yoğunluğu + üstte wiggle izleri (varsayılan).
  - **Wiggle + Variable Area:** Klasik sismik dalga izi ve pozitif lob dolgusu.
  - **Bipolar Density (`p98`):** Saf renk haritası (çok kanallı yoğun kayıtlar için).
- **Kazanç (`Gain`, `0.4 – 3.0`):** Dalga izlerinin yatay genlik ölçeğini büyütür/küçültür; seçimleri değiştirmez, yalnızca görüntüyü etkiler.
- **Kontrast Kırpma Yüzdeliği (`Contrast Clip Percentile`, `95.0 – 99.5%`):** Dev yüzey dalgalarının renk skalasını doyurmasını engelleyip zayıf ilk kırılma dalgalarını görünür kılar.
- **Zaman Penceresi (`Time Window ms`):** Görüntülenen zaman aralığını (yukarıdan aşağıya `t = 0` başlangıçlı) daraltır/genişletir.
- **Eğri Katmanları (`STA/LTA`, `AIC`, `Hybrid+Physics`):** Sismogram üzerinde hangi algoritmanın pik işaretlerinin ve birleşik kırılma eğrisinin gösterileceğini seçer.

---

## 5. 5 Sekmenin Ayrıntılı Kullanım Rehberi

### 5.1 Sekme 1: Sismogram & HIL

Bu sekme otomatik ilk varış sonuçlarını görselleştirmek, düşük güvenli kanalları tespit etmek ve gerekirse mühendis müdahalesi (**Human-in-the-Loop**, HIL) yapmak içindir.

#### 1. Kanal Sağlık Şeridi (`Channel QC Health Ribbon`)
Sismogramın hemen üstünde her kanal için bir kutucuk bulunur. Fareyle kutucuğun üzerine geldiğinizde kanal numarası, ofset (`m`), seçilen varış zamanı (`ms`), yerel SNR (`dB`) ve durum nedeni görünür:

| Renk / Simge | Anlamı | Açıklama |
| :--- | :--- | :--- |
| 🟩 **Yeşil (`1, 2, ...`)** | Yüksek Güven (`high`, skor `≥ 0.72`) | Seçiciler uyumlu, yerel SNR iyi ve fizik filtresiyle tutarlı. |
| 🟨 **Sarı (`1, 2, ...`)** | Orta Güven (`medium`, skor `0.45 – 0.72`) | Kısmi gürültü veya seçiciler arası küçük fark var; gözle kontrol önerilir. |
| 🟥 **Kırmızı (`1, 2, ...`)** | Düşük Güven (`low`, skor `< 0.45`) | Uzak ofset zayıf sinyali, düşük yerel SNR veya seçiciler arası uyuşmazlık. **Bu bir yazılım hatası değil, sistemin belirsizliği dürüstçe işaretlemesidir.** |
| ⬜ **Gri (`×`)** | Ölü / Bozuk / Kapatılmış (*Mute*) | Fişi çekilmiş (`RMS < %3` medyan), bozuk veya kullanıcı tarafından kapatılmış kanal; hız modeline dahil edilmez. |
| 🟪 **Mor (`★`)** | Manuel Düzeltme (`manual_override`) | Mühendis tarafından elle zaman girilmiş kanal. |
| **Koyu Çerçeve** | Seçili İz | Aşağıdaki *Hızlı İz İnceleyici* ve Sekme 2'deki *Tek İz XAI* grafiğinde aktif olan kanal. |

#### 2. HIL Canlı Fark Çubuğu (`HIL Live Impact`) ve Sıfırlama
Bir kanalı düzelttiğinizde veya susturduğunuzda mor şerit üzerinde değişikliğinizin anlık etkisi görünür:
`Düzeltme: 1 · Mute: 0 | t-x RMSE: 2.43 → 1.65 ms | Vs30: 368.2 → 374.5 m/s | TBDY: ZC → ZC`
Tüm elle yapılan değişiklikleri tek tıkla geri almak için sağdaki **`Değişiklikleri Sıfırla` (`Reset All Edits`)** düğmesini kullanın.

#### 3. Dalgaformu Görünümü ve İnteraktif Sismogram
- **`İşlenmiş` / `Ham` / `Yan Yana` (`Processed` / `Raw` / `Side-by-Side`):** Ön işleme filtrelerinin (bandpass + notch) gürültüyü nasıl temizlediğini ham kayıtla kıyaslayın.
- **Tıklayarak İz Seçme:** Sismogram üzerindeki herhangi bir pik işaretine tıkladığınızda o kanal otomatik olarak aşağıdaki inceleyicide seçilir.
- *(Sismogramda zaman ekseni standart jeofizik kuralı gereği üstte `t = 0`, aşağı doğru artacak şekilde çizilir.)*

#### 4. Hızlı İz İnceleyici & HIL Düzeltme
- **`Yalnızca Bayraklı / Düşük Güvenli İzler` (`Flagged / Low-Confidence Traces Only`):** Sadece kontrol gerektiren sarı/kırmızı/ölü izler arasında gezinmek için işaretleyin.
- **`Önceki` / Açılır Liste / `Sonraki`:** Kanallar arasında gezinirken 5 metrik anlık güncellenir: **Son Pik (`ms`)**, **STA/LTA (`ms`)**, **AIC (`ms`)**, **Güven Skoru**, **Yerel SNR (`dB`)**.
- **Manuel Düzenleme:**
  - `Manuel Pick Düzeltme (ms)` kutusuna yeni zamanı yazın **veya** `İzi Kapat / Mute (Modelden Dışla)` kutusunu işaretleyin.
  - **`Uygula & Yeniden Hesapla` (`Apply & Recompute`)** düğmesine bastığınızda seçim, fizik eğrisi, hız modeli ve TBDY 2018 sınıfı yeniden hesaplanır.
  - *(Daha önce mute edilmiş bir kanalı zaman değerini değiştirmeden mute işaretini kaldırıp `Uygula` derseniz kanal tekrar otomatik seçime döner.)*

#### Bayrak Kodları (`flagged_reason`) Sözlüğü
| Kod | Anlamı |
| :--- | :--- |
| `dead_channel` | Sıfır/sabit iz veya fişi çekilmiş (`RMS < %3` medyan) kanal |
| `corrupted_channel` | Aşırı genlik sıçraması / elektriksel bozulma tespit edilen kanal |
| `physics_outlier_corrected` | Ham seçim hız konisi / monotonluk dışına taştığı için PAVA fizik filtresince düzeltildi |
| `low_local_snr` | İlk varış çevresinde yerel SNR düşük (genellikle uzak ofsetler) |
| `picker_disagreement` | STA/LTA, AIC ve LightGBM adayları tolerans sınırının ötesinde ayrıştı |
| `low_ml_confidence` | LightGBM olasılık zirvesi zayıf kaldı |
| `manual_muted` | Kullanıcı tarafından modelden dışlandı |

---

### 5.2 Sekme 2: Spektrum & XAI

Bu sekme *"Yapay zekâ ve sinyal işleme neden bu kararı verdi?"* sorusunu şeffaf biçimde yanıtlar.

1. **Neden Bu Karar? (Deterministik XAI Kartı):**
   - Kaç kanalda seçim yapıldığını, kaçının yüksek güvenli olduğunu, dışlanan (`dead` / `corrupted` / `muted`) ve fizik filtresiyle düzeltilen kanalları özetler.
   - **Akıllı Saha Uyarısı:** Eğer LightGBM ile klasik Maeda AIC arasındaki medyan fark `> 4.0 ms` ise kart otomatik olarak *"Temiz saha kayıtları için `Yalnızca AIC + Fizik` (`aic_physics`) modu önerilir"* tavsiyesini üretir.
   - Aktif `50/60 Hz` Butler–Russell notch filtresi bilgisini belirtir.
2. **Ham vs. İşlenmiş Ortalama FFT Güç Spektrumu:**
   - Tüm kanalların ortalama frekans spektrumunu `dB` cinsinden gösterir. `50 Hz` (ve `150 Hz` 3. harmoniği) şebeke tepesinin veya düşük frekanslı yüzey dalgasının ön işlemden sonra ne kadar bastırıldığını buradan doğrulayabilirsiniz.
3. **Tek İz Açıklanabilir Yapay Zekâ (XAI) 4 Panelli Grafik:**
   Sekme 1'de seçili olan kanal (`Ch N`) için 4 eşzamanlı panel çizer:
   - **Panel 1 — Dalgaformu:** Ham vs işlenmiş sinyal + STA/LTA, AIC ve Son Pik dikey çizgileri.
   - **Panel 2 — STFT Spektrogram:** Zaman-frekans enerji dağılımı (ilk varışın frekans içeriğini ve yüzey dalgasının düşük frekanslı gelişini net ayırır).
   - **Panel 3 — LightGBM $P(\text{first break})$:** Yapay zekânın her milisaniye için ürettiği ilk varış olasılık eğrisi.
   - **Panel 4 — Klasik STA/LTA ve Maeda AIC Eğrileri:** Klasik algoritmaların pik/minimum noktaları.

---

### 5.3 Sekme 3: Hız Modeli & TBDY 2018

İlk varış zamanlarını yeraltı katman hızlarına, kalınlıklarına, $V_{s30}$ değerine ve TBDY 2018 zemin sınıfına dönüştürür.

1. **Modelleme Parametreleri:**
   - **Kırılma Katman Sayısı (`Refraction Layers`):** `auto` (BIC bilgi kriteriyle 1, 2 veya 3 katman arasında otomatik seçim; `0.5 ms` taban gürültüsü ile aşırı uyumu önler) ya da elle `1`, `2`, `3` zorlama.
   - **Atış Tetik Gecikmesi (`Shot Trigger Delay — t0`):**
     - **Sabit `t0 = 0 ms` (Saha Varsayılanı):** Gerçek saha dosyalarında (`Upload` ve `Real Field SEG-2`) varsayılandır; sıfır tetik gecikmeli saha kayıtlarında 1. katman ile 2. katmanın karışmasını engeller.
     - **Otomatik `t0` Tahmini:** Sentetik verilerde veya tetik gecikmesi şüphesi olan kayıtlarda doğrudan dalga doğrusunun kesim noktasından $t_0$'ı kestirir.
2. **$t$–$x$ Zaman-Uzaklık Eğrisi ve 2B Hız-Derinlik Kesiti:**
   - Sol grafikte gözlenen pikler ile modellenen kırılma doğruları ve kesişim (*crossover*) mesafeleri gösterilir.
   - Sağ grafikte derinliğe bağlı katman hızları ve `30 m` $V_{s30}$ referans çizgisi yer alır.
3. **Modellenen Yeraltı Hız Katmanları Tablosu:**
   Her katman için `layer_index`, `wave_type`, `velocity_m_s`, `thickness_m` (`None` = taban yarı-uzayı), `top_depth_m`, `bottom_depth_m`, `intercept_time_s`, `vp_m_s`, `vs_m_s`, `is_measured_vs`, `is_empirical_estimate` sütunlarını içerir.
4. **Jeofizik Bütünlük Koruması (`SPEC 5.1` — `P` Dalgası Durumu):**
   - `P` dalgası analizinde TBDY 2018 bölümü kilitlidir.
   - İhtiyaç halinde **"Ön-değerlendirme amaçlı ampirik `Vp -> Vs` tahminini etkinleştir"** kutucuğunu işaretleyip **`Ampirik Vp / Vs Oranı`** (`1.50 – 3.00`, varsayılan `2.00`) belirleyebilirsiniz. Sonuç yönetmelik uyumlu değildir uyarısı taşır.
5. **TBDY 2018 Tablo 16.1 Eşik Ölçeği ve Zemin Sınıfı Rozeti:**
   - Parçalı ölçekli göstergede $V_{s30}$ değerinizin sınıf sınırlarına kaç `m/s` uzaklıkta olduğunu görürsünüz:

   | Zemin Sınıfı | $V_{s30}$ (m/s) | $(N_{60})_{30}$ (darbe/30 cm) | $(c_u)_{30}$ (kPa) |
   | :--- | :--- | :--- | :--- |
   | **ZA** | $> 1500$ | — | — |
   | **ZB** | $760 < V_{s30} \le 1500$ | — | — |
   | **ZC** | $360 < V_{s30} \le 760$ | $> 50$ | $> 250$ |
   | **ZD** | $180 \le V_{s30} \le 360$ | $15 \le (N_{60})_{30} \le 50$ | $70 \le (c_u)_{30} \le 250$ |
   | **ZE** | $< 180$ | $< 15$ | $< 70$ *(veya $>3\text{ m}$ yumuşak kil: $PI>20, w\ge 40\%, c_u<25$)* |
   | **ZF** | Sahaya özel araştırma gerekir | — | Özel zemin koşulları tetiklendiğinde tüm sınıfları ezer |

6. **TBDY 2018 Özel Zemin Koşulları (`ZF / ZE Tetikleyicileri`) & Sondaj Girdileri:**
   Genişletilebilir panelde saha/sondaj verilerinizi girebilirsiniz:
   - **`ZF` Tetikleyicileri:** Sıvılaşma potansiyeli, göçebilir/yüksek hassasiyetli kil, `> 3 m` turba/organik kil, `> 8 m` yüksek plastisiteli ($PI > 50$) kil, `> 35 m` kalınlığında yumuşak-orta katı kil ($c_u < 50\text{ kPa}$).
   - **`ZE` Yumuşak Kil Kriteri:** Kalınlık `> 3 m`, $PI > 20$, su içeriği $w \ge 40\%$, drenajsız kayma dayanımı $c_u < 25\text{ kPa}$.
   - **Sondaj Verileri:** `Sondaj SPT (N60)30` ve `Sondaj Drenajsız Kayma (cu)30`. Girildiğinde $V_{s30}$ ile karşılaştırılır; **muhafazakâr en kötü sınıf** (`ZE > ZD > ZC > ZB > ZA`) geçerli olur ve `governing_parameter` + parametreler arası uyumsuzluk uyarısı kaydedilir.

---

### 5.4 Sekme 4: Rapor & Dışa Aktarım

Tüm mühendislik çıktılarını ve denetlenebilir proje kayıtlarını tek yerden üretip indirebilirsiniz:

1. **Saha Kodu (`Site ID`):** Varsayılan `SITE-01`; indirilen tüm dosya adlarına ve PDF/JSON başlıklarına işlenir.
2. **`300 DPI PNG ve PDF Raporu Oluştur` (`Generate 300 DPI PNG & PDF Report`):** Ağır Matplotlib görselleştirme ve PDF derleme işlemi gereksiz beklemeyi önlemek için yalnızca bu düğmeye basıldığında çalışır; ürettikten sonra önbelleğe alır.
3. **6 İndirilebilir Çıktı:**
   - **`PDF Rapor İndir` (`stratascan_<SITE>_report.pdf`):** `fpdf2` + `DejaVuSans` ile Türkçe karakterleri eksiksiz basan, 300 DPI sismogram + 2B hız-derinlik grafiği + TBDY 2018 tablosu + XAI özetini içeren 1–2 sayfalık baskıya hazır rapor. Alt bilgide **SHA-256 `Audit` özeti** yer alır.
   - **`TBDY 2018 JSON İndir` (`stratascan_tbdy2018_<SITE>.json`):** Yönetmelik sınıflandırması, katman katkıları, uyum durumu ve uyarıları içeren tam şemalı JSON (`SH` veya ampirik $V_s$ açıkken aktif).
   - **`Markdown Rapor İndir` (`stratascan_tbdy2018_<SITE>.md`):** Raporlara doğrudan yapıştırılabilir metin özeti.
   - **`300 DPI PNG İndir`:** Baskı kalitesinde başlıksız/temiz Matplotlib sismogram grafiği.
   - **`CSV Pick Tablosu İndir` (`stratascan_picks_<kaynak>.csv`):** Excel, ReflexW veya SeisImager'a aktarılabilecek `channel, offset_m, sta_lta_ms, aic_ms, hybrid_ms, confidence, status, manual_override, muted` tablosu.
   - **`Denetim İzi (.stratascan.json)` (`<SITE>.stratascan.json`):** Girdi dosyasının SHA-256 özeti, tüm filtre ayarları, yapılan HIL değişiklikleri, model sonucu ve TBDY sınıfını kurcalamaya karşı korumalı tek bir SHA-256 `audit_sha256` mührüyle saklar. **PDF alt bilgisindeki özetle birebir eşleşir.**

Sekmenin alt kısmında **Markdown Rapor Önizleme** ve **CSV Pick Tablosu Önizleme** canlı olarak görüntülenir.

---

### 5.5 Sekme 5: Gelişmiş & Ekosistem (`B1` · `B2` · `B3`)

İleri saha teknikleri ve diğer jeofizik yazılımlarla veri alışverişi için 3 alt modül içerir:

#### B1 · Ekosistem Köprüleri (`.sgt` / SeisImager & Geopsy/MASW İçe Aktarım)
- **Sol Sütun — Pik Dışa Aktarma (`Export Format`):**
  - `sgt` (PyGIMLi / Refrapy unified traveltime formatı, saniye cinsinden `#x y` + `#s g t`) veya `seisimager` (SeisImager / Pickwin sekmeli metin formatı, ms cinsinden) seçip **`Generate Export`** → **`Download .sgt / .txt`** ile indirin.
- **Sağ Sütun — Geopsy / MASW / Sondaj `Vs(z)` İçe Aktarma:**
  Metin alanına 3 farklı formatta katmanlı $V_s$ profili yapıştırıp **`Compute Vs30 & TBDY 2018`** butonuna basabilirsiniz (Sekme 3'teki `n60_30`, `cu_30` ve özel zemin koşulları da bu hesaba otomatik dahil edilir):
  1. **2 sütun (`thickness_m, vs_m_s`):** Son satırda kalınlık `0`, `-`, `inf` veya `none` yarı-uzay anlamına gelir.
  2. **3 sütun (`top_depth_m, bottom_depth_m, vs_m_s`):** Derinlik aralığı formatı.
  3. **4 sütun Geopsy (`thickness_m  vp_m_s  vs_m_s  density`):** veya başlık satırlı `(top, bottom, vp, vs)` sondaj tablosu.

#### B2 · SH `+/-` Ters Polarite Yığma (`(S+ - S-) / 2`)
Saha SH çalışmalarında aynı noktaya sağdan (`S+`) ve soldan (`S-`) yapılan çekiç vuruşlarını yükleyin:
- **`Forward SH Shot (S+)`** ve **`Reverse SH Shot (S-)`** dosyalarını seçin ve **`Stack & Pick SH`** düğmesine basın.
- Sistem iki kayıt arasındaki tetikleme gecikmesini (*trigger lag*) otomatik hizalayıp `(S+ - S-) / 2` işlemini uygular; böylece aynı fazdaki parazit **P dalgası sızıntısını iptal eder**, ters fazdaki **SH dalgasını iki kat güçlendirir** ve SH modeliyle ilk varışları seçer.

#### B3 · Çoklu Atış `SurveyLine`, Karşılıklılık QC & Hagedoorn Plus-Minus 2B
Tek atışın göremediği **eğimli tabaka** geometrisini çözmek için en az bir ileri (`S_FWD`) ve bir ters (`S_REV`) atışı JSON olarak girip **`Run Reciprocal QC & Plus-Minus`** butonuna basın:
- **Karşılıklılık QC (`reciprocal_checks`):** İleri ve ters atışların birbirlerinin konumlarındaki varış sürelerini ($t_{AB} \approx t_{BA}$) karşılaştırır; fark `reciprocal_tolerance_ms` (varsayılan `2.0 ms`) üzerindeyse uyarır.
- **Hagedoorn Plus-Minus 2B Ters Çözüm (`plus_minus`):**
  - Eksi-zaman ($t^- = t_f - t_r + t_{AB}$) ve Artı-zaman ($t^+ = t_f + t_r - t_{AB}$) eğrilerini hesaplar.
  - 3 iterasyonlu eğim açısı ($\cos\theta$, $\arcsin$) düzeltmesiyle gerçek tabaka hızını (`V1`, `V2_true`), görünür hızları (`V2_app_fwd`, `V2_app_rev`), tahminî tabaka eğim açısını (`estimated_dip_deg`) ve ortak kırıcı jeofonlar altındaki **derinlik profilini (`x_m`, `depth_m`)** tablo halinde üretir. Eğim `> 10°` ise 2B tomografi çapraz kontrolü önerir.

---

## 6. Uçtan Uca Pratik Saha İş Akışları (4 Reçete)

### Reçete 1: Gerçek Saha P-Dalgası SEG-2 / SEG-Y Analizi ve PyGIMLi'ye Aktarım
1. Kenar çubuğundan **`SEG-2 / SEG-Y Yükle`** seçip `.dat` / `.sg2` / `.sgy` dosyanızı yükleyin; `Wave Type = P`.
2. Gürültü durumuna göre `Notch = 50 Hz` (Türkiye) ve `Bandpass = 15–180 Hz` bırakın; `Zero-Phase` kapalı kalsın.
3. Temiz saha verisinde `Hybrid + Physics` ile başlayın; Sekme 2 XAI kartı fark uyarısı verirse `AIC + Physics Only` moduna geçin.
4. Sekme 1'de `Yalnızca Bayraklı İzler` kutusunu açıp kırmızı/ölü kanalları gözden geçirin, gerekiyorsa elle düzeltin veya `Mute` yapın.
5. Sekme 3'te `Sabit t0 = 0 ms` ile katman hızlarını (`Vp`) doğrulayın.
6. Sekme 5 → **B1** altından **`sgt`** (veya `seisimager`) formatında pikleri indirin.

### Reçete 2: Çift Polariteli SH Verisinden Tam TBDY 2018 PDF Raporu
1. Eğer elinizde ayrı `S+` ve `S-` atışları varsa önce Sekme 5 → **B2** üzerinden `(S+ - S-) / 2` yığmasını çalıştırıp ortak-mod P gürültüsünü temizleyin; ya da yığma sonrası tek SH dosyanızı kenar çubuğundan yükleyip **`Wave Type = SH`** seçin.
2. Sekme 1'de HIL kontrolünü yapıp `t-x RMSE` ve `Vs30` değişimini canlı doğrulayın.
3. Sekme 3'te katmanları, 30 m $V_{s30}$ ekstrapolasyon uyarısı olup olmadığını ve TBDY eşik göstergesini kontrol edin; varsa `Sondaj (N60)30 / (cu)30` ve `ZF/ZE` özel zemin koşullarını girin.
4. Sağ üstten dili `TR` seçin, Sekme 4'te `Saha Kodu`nu yazıp **`300 DPI PNG ve PDF Raporu Oluştur`** düğmesine basın; hem `.pdf` raporu hem `.stratascan.json` denetim izini indirin.

### Reçete 3: Geopsy / MASW `Vs(z)` Profilini Sondaj Verisiyle Birleştirme
1. Sekme 3'teki `TBDY 2018 Özel Zemin Koşulları` paneline varsa sondaj `(N60)30`, `(cu)30` veya sıvılaşma/kil kalınlıklarını girin.
2. Sekme 5 → **B1** sağ sütununa Geopsy `gpdc` çıktısını (4 sütun) veya `thickness_m, vs_m_s` tablonuzu yapıştırıp **`Compute Vs30 & TBDY 2018`** butonuna basın.
3. Sistem tam harmonik $V_{s30}$ değerini ve tüm kuralları uygulayan deterministik TBDY 2018 özetini anında üretir.

### Reçete 4: Karşılıklı İki Atışla Eğimli Tabaka Çözümü (`SurveyLine`)
1. Her iki atış için Sekme 1/Sekme 4'ten pik zamanlarını (CSV) elde edin.
2. Sekme 5 → **B3** alanındaki örnek JSON yapısına kendi `shot_x_m`, `receiver_x_m` ve `pick_times_ms` dizilerinizi yerleştirin (`S_FWD` ve `S_REV`).
3. **`Run Reciprocal QC & Plus-Minus`** düğmesiyle $t_{AB} - t_{BA}$ farkının `≤ 2 ms` olduğunu doğrulayın ve her jeofon altındaki gerçek `V2_true`, eğim açısı ve derinlik profilini alın.

---

## 7. REST API ve Komut Satırı Kullanımı

FastAPI sunucusu çalışırken **`http://127.0.0.1:8000/docs`** üzerinden tüm uç noktalar etkileşimli olarak test edilebilir:

| Yöntem & Uç Nokta | İşlev |
| :--- | :--- |
| `GET /health` | Servis durumu ve `P` / `SH` LightGBM modellerinin yüklenme kontrolü |
| `POST /api/v1/pick` | SEG-2/SEG-Y yükleme veya JSON ön-ayar/sentetik ile ilk varış seçimi (`hybrid`, `aic_physics`, `sta_lta_physics`) |
| `POST /api/v1/pick/sh-polarity` | Çift dosya (`file_pos`, `file_neg`) SH `+/-` ters polarite yığma ve pikleme |
| `POST /api/v1/spectrum` | Ham vs işlenmiş ortalama FFT güç spektrumu + tek iz STFT spektrogram verisi |
| `POST /api/v1/model` | 1–3 katmanlı 1B kırılma modeli + harmonik $V_{s30}$ (`SPEC 5.1` P/SH korumalı) |
| `POST /api/v1/model/survey-line` | Çoklu atış karşılıklılık QC (`t_AB ≈ t_BA`) + Hagedoorn Plus-Minus 2B eğimli ters çözüm |
| `POST /api/v1/report` | Deterministik TBDY 2018 Tablo 16.1 JSON + Markdown raporu |
| `POST /api/v1/report/pdf` | 1–2 sayfalık iki dilli (`EN/TR`) mühendislik PDF raporu (`application/pdf`) |
| `POST /api/v1/interop/export-picks` | `.sgt` (PyGIMLi/Refrapy) veya SeisImager formatında pik dışa aktarımı |
| `POST /api/v1/interop/import-vs-profile` | Geopsy / MASW / sondaj `Vs(z)` profilinden doğrudan $V_{s30}$ ve TBDY 2018 raporu |

**Hızlı `curl` Kontrolü:**
```bash
curl -s http://127.0.0.1:8000/health | jq
```

**Geliştirici Kalite ve Benchmark Komutları:**
```bash
ruff check .
mypy src/
pytest -v --cov=stratascan
python benchmarks/run_benchmark.py --real-field
python benchmarks/eval_real_field_4sites.py
```

---

## 8. Sık Sorulan Sorular ve Sorun Giderme

**S: Gerçek saha sismogramında uzak kanallar (`12–24`) neden kırmızı görünüyor?**
> Uzak ofsetlerde kırılma baş dalgasının genliği çok düşüktür ve yüzey dalgası yakındır; yerel SNR düştüğü için sistem bunu bilerek `low` (kırmızı) olarak bayraklar. Bu bir hata değil, mühendise *"bu izlerin seçimi belirsiz olabilir, gözle kontrol et"* diyen güvenlik mekanizmasıdır.

**S: `Hybrid + Physics` yerine ne zaman `AIC + Physics` kullanmalıyım?**
> Gürültülü/şehir içi veya sentetik stres testlerinde `Hybrid + Physics` üstündür. Ancak çok temiz yüksek Q'lu gerçek saha P kayıtlarında bazen `AIC + Physics` daha düşük hata ve daha hızlı (`~42 ms`) sonuç verir. Sekme 2'deki XAI kartı fark `> 4 ms` gördüğünde sizi otomatik uyarır.

**S: Tek atışta `30 m` derinliğe inemezsem ne olur?**
> Kırılma serimi kısaysa profil örneğin `13 m`'de bitebilir. StrataScan 30 m'ye kadar alt katman hızını sabit uzatır (*extrapolation*), ancak `< 25 m` derinliklerde sonucu **"ön tarama"** olarak işaretler ve resmi TBDY 2018 uyumu için Sekme 5 → **B1** üzerinden derin MASW (`Geopsy`) veya sondaj `Vs(z)` profili girmenizi önerir.

**S: `P` dalgasında neden `TBDY 2018` raporu açılmıyor?**
> `SPEC 5.1` jeofizik bütünlük kuralı gereği $V_p$'den yönetmeliğe esas zemin sınıfı çıkarılamaz. `SH` dalga tipine geçin, `Vs(z)` içe aktarın veya ön-değerlendirme amaçlıysa Sekme 3'teki ampirik `Vp -> Vs` onay kutusunu işaretleyin.

**S: Arayüz açıldığında `API Kapalı` (`API Offline`) hatası alıyorum.**
> Streamlit tek başına hesaplama yapmaz; arka planda `:8000` portunda FastAPI'nin çalışması gerekir. Ayrı bir terminalde `uvicorn stratascan.api.main:app --host 127.0.0.1 --port 8000` komutunu başlatıp sayfayı yenileyin.

**S: Linux / Docker ortamında LightGBM yüklenirken `libgomp.so.1` hatası çıkıyor.**
> Projedeki `Dockerfile` bu kütüphaneyi otomatik kurar (`libgomp1`). Kendi Linux sunucunuzda manuel kurulum yapıyorsanız `sudo apt-get install -y libgomp1` çalıştırmanız yeterlidir.
