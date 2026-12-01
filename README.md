# Dental Segmentation on Panoramic X-rays

YZM393 Yapay Sinir Ağları — dönem projesi (Samsun Üniversitesi).
Panoramik diş röntgenlerinde ikili segmentasyon (diş / arka plan); sıfırdan U-Net
ile ImageNet ön eğitimli ResNet-34 kodlayıcılı U-Net karşılaştırması.

Detaylı proje tanımı, protokol ve kurallar için `CLAUDE.md`.

## Kurulum

```bash
pip install -r requirements.txt
python src/utils.py   # smoke test: seeding + environment info
```

## Veri

Teeth Segmentation on Dental X-ray Images (Humans in the Loop, 2023, CC0).
Ham veri `data/` altında tutulur ve repoya **eklenmez** (bkz. `.gitignore`).

## Yapı

Repo yapısı ve yol haritası `CLAUDE.md` içinde açıklanmıştır.
