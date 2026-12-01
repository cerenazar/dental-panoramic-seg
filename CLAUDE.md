# CLAUDE.md — YZM393 Dönem Projesi: Panoramik Röntgende Diş Segmentasyonu

## Proje özeti

Samsun Üniversitesi, YZM393 Yapay Sinir Ağları (2026–2027 Güz, Doç. Dr. Musa Aydın) dersi için bireysel dönem projesi. Öğrenci: Ceren Azar (231118026).

Panoramik diş röntgenlerinde **ikili segmentasyon** (diş / arka plan) yapılacak ve iki model karşılaştırılacak:

- **Model A:** PyTorch ile sıfırdan yazılmış U-Net (baseline)
- **Model B:** ImageNet ön eğitimli ResNet-34 kodlayıcılı U-Net (kod çözücü elle yazılacak)

Araştırma sorusu: ~600 görüntülük küçük bir veri setinde ImageNet ön eğitimi sıfırdan eğitime göre ne kadar fayda sağlar, kodlayıcının ne kadarı dondurulmalı?

Süre: 4 hafta. Değerlendirmede en yüksek skor değil, **sızıntısız deney protokolü, gerekçeli tasarım, ablasyon ve dürüst raporlama** ölçülüyor.

## Çalışma biçimi (önemli)

- **Adım adım ilerle.** Bir seferde tek bir adımı (aşağıdaki "Yol haritası") ele al. Adım bitince ne yapıldığını özetle ve Ceren "devam" demeden sonraki adıma geçme. Bütün projeyi tek seferde yazma.
- **Açıklamalar Türkçe**, kod, dosya ve değişken adları İngilizce. Kod yorumları kısa ve İngilizce.
- Bir tasarım kararı verirken **nedenini** söyle. Formüller (Dice kaybı, IoU, HD95, Grad-CAM) için ilk ilkelerden kısa bir türetme ver.
- Yeni bir modül yazınca küçük bir **duman testi** ekle (ör. rastgele tensörle ileri geçiş ve çıktı boyutu, tek bir batch'e aşırı öğrenme).
- Ceren'e sormadan büyük bağımlılık ekleme, mimariyi değiştirme ya da deney planından sapma.
- Yapay zekâ desteği final raporunda beyan edilecek. Hangi dosyaların Claude ile yazıldığını `AI_USAGE.md` içinde kısaca tut.

## Ders kuralları (ihlal edilmemeli)

1. **Model eğitimi bizim kodumuzla.** Mimari, kayıp fonksiyonu ve eğitim döngüsü elle yazılır. `segmentation_models_pytorch`, `monai` modelleri, hazır eğitim betikleri, AutoML **kullanılmaz**. torchvision yalnızca `resnet34(weights=IMAGENET1K_V1)` omurgası için kullanılır.
2. **Nesne tespiti yok** (YOLO, Mask R-CNN vb.).
3. **Veri sızıntısı yok.** Train/val/test ayrık; hiperparametre seçimi yalnızca doğrulama kümesiyle; **test kümesi en sonda bir kez** kullanılır. Normalizasyon istatistikleri yalnızca eğitim kümesinden hesaplanır.
4. **Tekrarlanabilirlik.** Tohum sabitlenir (`random`, `numpy`, `torch`, `cuda`, DataLoader worker'ları). Kütüphane sürümleri ve GPU bilgisi kaydedilir. Kod GitHub'da tutulur.
5. Kullanılan kod, makale ve veri kaynaklarına atıf yapılır.

## Veri seti

- **Teeth Segmentation on Dental X-ray Images** — Humans in the Loop, 2023. Kaggle DOI: 10.34740/KAGGLE/DSV/5884500. Lisans: CC0 1.0.
- 598 panoramik röntgen (JPG), 32 diş sınıfı (diş numarasına göre). 3 görüntü etiketsiz → çıkarılır, 595 kalır.
- Görüntüler López vd.'nin panoramik radyografi veri tabanından türetilmiştir (tam atıf eklenecek).
- Bu projede 32 sınıf tek "diş" sınıfında birleştirilir (maske > 0 → 1).
- Hasta kimliği yok: her görüntü ayrı hasta kabul edilir. Görüntü özetiyle (hash) mükerrer kontrolü yapılır.
- Ham veri repoya **eklenmez** (`data/` gitignore'da).

## Deney protokolü

- **Bölme:** %70 / %15 / %15 (411 / 88 / 88), tohum 42 ile bir kez yapılır, `splits/{train,val,test}.txt` olarak repoya kaydedilir. Bütün deneyler aynı bölmeyi kullanır.
- **Mükerrerler (karar, 2026-12-01):** 8 mükerrer çift bulundu (7'si aynı çekimin farklı kontrastlı kopyası, 1'i aynı gün tekrar çekim). Her çiftten küçük numaralı tutulur, diğeri çıkarılır → 598 − 3 etiketsiz − 8 mükerrer = **587**. Gerekçe: Wilcoxon için bağımsız örnek varsayımı. Liste: `splits/excluded.txt`.
- **Etiketleyici tutarlılığı:** Mükerrer çiftlerin maskeleri arasında Dice ≈ 0,89–0,92 → model başarısı için pratik tavan; raporda tartışılacak.
- **Girdi:** 256×512 (yükseklik × genişlik), tek kanal. Model B için kanal 3'e kopyalanır.
- **Ön işleme:** görüntü bilineer, maske en yakın komşu ile yeniden boyutlandırılır. Model A: eğitim kümesi ortalama/std ile normalizasyon. Model B: ImageNet ortalama/std.
- **Veri artırma (yalnızca eğitim):** yatay çevirme, ±10° döndürme, ±%10 ölçekleme, parlaklık/kontrast. Görüntü ve maskeye aynı geometrik dönüşüm uygulanır.
- **Kayıp:** BCE + Dice (eşit ağırlık, logit üzerinden; Dice için sigmoid + smooth terimi).
- **Optimizasyon:** AdamW, lr 1e-3, weight decay 1e-4, kosinüs planı, batch 8, en fazla 100 epoch, AMP. Model B'de ince ayar yapılan kodlayıcı katmanları ayrı parametre grubunda lr 1e-4.
- **Erken durdurma:** doğrulama Dice'ına göre, sabır 15; en iyi kontrol noktası saklanır.
- **Metrikler:** Dice (ana), IoU, HD95 (piksel). Görüntü başına hesaplanıp ortalaması alınır. Piksel doğruluğu yalnızca bilgi amaçlı.
- **Tohumlar:** 0, 1, 2 → ortalama ± std. Model A ile en iyi Model B arasında görüntü başına Dice üzerinde eşleştirilmiş Wilcoxon testi.
- **Başarı ölçütü:** en iyi modelde test Dice ≥ 0,88.

## Modeller

**Model A — UNet (sıfırdan):** 4 kodlayıcı seviyesi, her seviyede `DoubleConv` (3×3 conv → BN → ReLU, iki kez, bias=False), 2×2 max pool. Filtreler 32-64-128-256, darboğaz 512. Kod çözücüde `ConvTranspose2d` ile üst örnekleme + atlamalı bağlantı + DoubleConv. Çıkış 1×1 conv, 1 kanal (logit). ≈7,76 M parametre.

**Model B — ResNetUNet:** torchvision ResNet-34 (fc ve avgpool çıkarılmış, ≈21,3 M). Atlamalı bağlantılar: conv1 çıkışı (64, H/2), layer1 (64, H/4), layer2 (128, H/8), layer3 (256, H/16); darboğaz layer4 (512, H/32). Kod çözücüde 5 blok: üst örnekleme (×2) + varsa atlamalı bağlantıyla birleştirme + DoubleConv; filtreler 256-128-64-32-16. Çıkış 1×1 conv. ≈3,2 M kod çözücü, toplam ≈24,4 M.

Model B parametreleri:
- `pretrained: true|false` (B-ImageNet / B-rastgele)
- `freeze: none | partial | full` — `partial`: conv1+bn1+layer1 donuk; `full`: bütün kodlayıcı donuk. Donuk katmanlarda BatchNorm `eval()` modunda tutulur.

**Alt sınır:** Otsu eşiklemesi (öğrenmesiz), aynı test kümesinde.

## Deney listesi

| Kod | Deney | Yapılandırmalar |
|---|---|---|
| D1 | Ana karşılaştırma | A, B-rastgele, B-ImageNet (freeze=none) |
| D2 | Dondurma düzeyi | B-ImageNet: full / partial / none |
| D3 | Kayıp | yalnızca BCE vs BCE+Dice (D1'in en iyisi üzerinde) |
| D4 | Veri artırma | var / yok (D1'in en iyisi üzerinde) |
| D5 | Veri miktarı (vakit kalırsa) | eğitim kümesinin %25 / %50 / %100'ü, A ve en iyi B |

Her yapılandırma × 3 tohum. D1–D4: 21 eğitim.

## Açıklanabilirlik

Grad-CAM segmentasyona uyarlanır: hedef skor = tahmin edilen maske içindeki piksellerin logit toplamı. Hedef katman: Model A'da darboğaz, Model B'de layer4. Test kümesinde en yüksek ve en düşük Dice'lı 5'er görüntü incelenir. Nicel ölçüt: ısı haritası enerjisinin gerçek maske içinde kalan oranı. Dolgu/kron/implant gibi parlak bölgelere tepki özellikle yorumlanır.

## Önerilen repo yapısı

```
dental-seg/
├── CLAUDE.md
├── AI_USAGE.md
├── README.md
├── requirements.txt
├── configs/            # her deney için bir YAML
├── data/               # gitignore — ham ve işlenmiş veri
├── splits/             # train.txt, val.txt, test.txt (repoda)
├── src/
│   ├── utils.py        # seed, cihaz, loglama, sürüm bilgisi
│   ├── dataset.py      # TeethDataset, maske ikilileştirme
│   ├── transforms.py   # eşli görüntü+maske artırmaları
│   ├── models/
│   │   ├── unet.py
│   │   └── resnet_unet.py
│   ├── losses.py       # BCE, Dice, BCE+Dice
│   ├── metrics.py      # Dice, IoU, HD95
│   ├── train.py        # eğitim döngüsü, erken durdurma, checkpoint
│   ├── evaluate.py     # val/test değerlendirme (test için --final bayrağı zorunlu)
│   ├── baseline_otsu.py
│   └── gradcam.py
├── scripts/            # make_splits.py, check_duplicates.py, data_stats.py
├── notebooks/          # colab_runner.ipynb (yalnızca config çalıştırır)
└── results/            # run başına metrics.csv + config kopyası
```

Eğitim Google Colab (T4) ya da Kaggle Notebooks'ta yapılır. Yerelde yalnızca CPU duman testleri çalıştırılır.

## Yol haritası

**Hafta 1 — Veri ve baseline**
1. Repo iskeleti, `requirements.txt`, `.gitignore`, `utils.py` (seed)
2. Veriyi indir, yapıyı incele; `data_stats.py`: çözünürlük ve diş piksel oranı → öneri formundaki [ÇÖZÜNÜRLÜK] ve [ORAN]
3. `check_duplicates.py`, `make_splits.py` → `splits/`
4. `dataset.py` + `transforms.py`; görüntü-maske çiftlerini görsel olarak kontrol et
5. `models/unet.py` + duman testi
6. `losses.py`, `metrics.py` + birim testleri (bilinen girdilerde elle hesaplanan Dice/IoU)
7. `train.py`; önce tek batch'e aşırı öğrenme testi, sonra Model A tam eğitim

**Hafta 2 — Transfer öğrenme**
8. `models/resnet_unet.py` (pretrained/freeze seçenekleri) + duman testi, parametre sayısı kontrolü
9. D1 ve D2 eğitimleri, `baseline_otsu.py`

**Hafta 3 — Ablasyon ve açıklanabilirlik**
10. D3, D4 (ve vakit kalırsa D5), 3 tohum
11. `evaluate.py --final` ile test kümesinde **tek seferlik** değerlendirme, Wilcoxon testi
12. `gradcam.py`, nitel ve nicel analiz

**Hafta 4 — Rapor ve sunum**
13. Sonuç tabloları ve şekiller, sınırlılıklar (tek kaynaklı veri, hasta kimliği yok, 32 sınıflı numaralandırma kapsam dışı)
14. Final raporu ve 10 dakikalık sunum

## Açık maddeler

- Öneri formunda doldurulacaklar: [E-POSTA], [ORAN], [ÇÖZÜNÜRLÜK], [BELLEK], [6] López vd. tam atfı
- Teslim tarihi (22.11.2026) geçti; öneri hocaya e-postayla gönderildi, onay/geri bildirim bekleniyor