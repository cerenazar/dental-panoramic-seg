# Panoramik Röntgende Diş Segmentasyonu

YZM393 Yapay Sinir Ağları dönem projesi, Samsun Üniversitesi, 2026–2027 Güz. Ceren Azar (231118026).

Panoramik diş röntgenlerinde ikili segmentasyon (diş / arka plan). Sıfırdan yazılan bir U-Net (Model A),
ResNet-34 kodlayıcılı bir U-Net ile (Model B) karşılaştırılır. Soru: yaklaşık 600 görüntülük bir veri setinde
ImageNet ön eğitimi ne kazandırır, kodlayıcının ne kadarı dondurulmalıdır?

- Rapor: [`report/rapor.docx`](report/rapor.docx) ([PDF](report/rapor.pdf))
- Sunum: [`report/sunum.pptx`](report/sunum.pptx)

## Sonuçlar (test, 88 görüntü, 3 tohum)

| Yapılandırma | Dice | IoU | HD95 (px) |
|---|---|---|---|
| **Model A, U-Net (7,76 M)** | **0,9075 ± 0,0006** | 0,8313 | 6,20 |
| Model B, ImageNet (24,35 M) | 0,9054 ± 0,0006 | 0,8279 | 6,31 |
| Model B, rastgele başlangıç | 0,9022 ± 0,0026 | 0,8227 | 6,33 |
| Model B, kısmi dondurma | 0,9044 ± 0,0016 | 0,8264 | 6,76 |
| Model B, tam dondurma | 0,9051 ± 0,0012 | 0,8274 | 6,01 |
| Otsu (öğrenmesiz) | 0,3453 | 0,2153 | 132,88 |

A ile B-ImageNet arasındaki fark tutarlı ama çok küçüktür (0,0021; Wilcoxon p = 0,0002). Ön eğitimin asıl
kazancı yakınsama hızıdır. Test kümesi, 33 eğitim bittikten sonra bir kez kullanılmıştır.
Tüm tablolar: `results/test_summary.csv`, `results/val_summary.csv`, `report/figures/test/comparisons.csv`.

## Çalıştırma

```bash
pip install -r requirements.txt
python src/losses.py && python src/metrics.py          # birim testleri

# Eğitim (GPU). notebooks/colab_runner.ipynb aynı komutları Colab'da çalıştırır.
python scripts/run_experiments.py --out-dir results --d5   # D1–D5, 33 eğitim; yarıda kalırsa kaldığı yerden sürer
python src/evaluate.py --results-dir results               # doğrulama özeti
python src/evaluate.py --results-dir results --final       # test: yalnızca bir kez çalışır

# Kayıtlı sonuçlardan şekil ve karşılaştırmalar (model çalıştırmaz)
python scripts/analyze_results.py --split test
```

Raporu yeniden üretmek için ek olarak `python-docx` (`report/build_report.py`), sunum için `pptxgenjs` gerekir.
Eğitilmiş ağırlıklar (`best.pt`) boyutları nedeniyle repoda yoktur.

## Veri

Ham veri repoya eklenmez; `data/` altına indirilir. Bölme listeleri `splits/` içindedir (411 / 88 / 88).

- Humans in the Loop, *Teeth Segmentation on Dental X-ray Images*, 2023, CC0 1.0. doi:10.34740/KAGGLE/DSV/5884500
- Röntgenlerin kaynağı: V. R. Fretes López vd., *Panoramic radiography database*, Zenodo, 2021, CC BY 4.0.
  doi:10.5281/zenodo.4457648. `report/` içindeki röntgenlere maske ve ısı haritası eklenmiştir.

## Yapay zekâ kullanımı

Kod, analiz ve rapor Claude Code desteğiyle hazırlanmıştır. Dosya dosya döküm: [`AI_USAGE.md`](AI_USAGE.md).
