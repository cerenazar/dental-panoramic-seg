"""Build report/rapor.docx. Every number in tables and most numbers in the text are read from results/.

Usage: python report/build_report.py      (needs python-docx, pandas)
"""
import json
import sys
from pathlib import Path

import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

sys.path.insert(0, str(Path(__file__).parent))
import method_text as mt  # noqa: E402
from docx_kit import Report  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "report" / "figures"
A, B, R = "d1_unet", "d1_resunet_imagenet", "d1_resunet_random"
NAMES = {A: "Model A (U-Net)", R: "B, rastgele başlangıç", B: "B, ImageNet (dondurma yok)",
         "d2_resunet_partial": "B, ImageNet, kısmi dondurma", "d2_resunet_full": "B, ImageNet, tam dondurma",
         "d3_bce": "A, yalnızca BCE", "d4_noaug": "A, veri artırma yok", "otsu": "Otsu eşiklemesi"}


def tr(v, n=3):
    return f"{v:.{n}f}".replace("-", "−").replace(".", ",")


def pval(p):
    return "< 0,001" if p < 0.001 else "= " + tr(p)


test = pd.read_csv(RES / "test_summary.csv").set_index("config")
val = pd.read_csv(RES / "val_summary.csv").set_index("config")
comp = pd.read_csv(FIG / "test" / "comparisons.csv").set_index(["a", "b"])
wil = json.loads((RES / "wilcoxon.json").read_text())
cam = {m: pd.read_csv(RES / f"{m}_s0" / "gradcam_test.csv") for m in (A, B)}
runs = pd.read_csv(RES / "val_runs.csv")
main = comp.loc[(A, B)]
D = test.dice_mean
otsu_val = 0.3758  # python src/baseline_otsu.py


def pm(row, m, n):
    return tr(row[f"{m}_mean"], n) + ("" if pd.isna(row[f"{m}_std"]) else f" ± {tr(row[f'{m}_std'], n)}")


def first_epoch(config, level):
    out = []
    for s in range(3):
        m = pd.read_csv(RES / f"{config}_s{s}" / "metrics.csv")
        out.append(int(m.epoch[m.val_dice >= level].min()))
    return out


def ci(c, n=4):
    return f"[{tr(c.ci_low, n)}; {tr(c.ci_high, n)}]"


def front(r):
    c = WD_ALIGN_PARAGRAPH.CENTER
    p = r.doc.add_paragraph(style="Title"); p.alignment = c
    p.add_run("Panoramik Röntgende Diş Segmentasyonu: Sıfırdan U-Net ile ImageNet Ön Eğitimli Kodlayıcının Karşılaştırması")
    for line in ("Ceren Azar (231118026)", "YZM393 Yapay Sinir Ağları, Dönem Projesi Final Raporu",
                 "Dersin sorumlusu: Doç. Dr. Musa Aydın", "Samsun Üniversitesi, 2026–2027 Güz"):
        r.p(line, c).paragraph_format.space_after = Pt(2)
    r.h1("Özet")
    r.p(f"Küçük tıbbi veri setlerinde ImageNet ön eğitimli bir kodlayıcıyla başlamak yaygın bir alışkanlıktır. Bu çalışma, "
        f"587 panoramik diş röntgeninde bu tercihin karşılığını ölçer. Sıfırdan yazılıp eğitilen 7,76 milyon parametreli bir U-Net "
        f"(Model A), ResNet-34 kodlayıcılı 24,35 milyon parametreli bir U-Net ile (Model B) aynı bölme, kayıp ve eğitim düzeninde "
        f"karşılaştırılmıştır. On bir yapılandırmanın her biri üç tohumla, toplam 33 kez eğitilmiş; 88 görüntülük test kümesi "
        f"bir kez kullanılmıştır. Model A testte {pm(test.loc[A], 'dice', 4)} Dice'a, doğrulamada en iyi çıkan Model B "
        f"{pm(test.loc[B], 'dice', 4)} Dice'a ulaşmıştır. Fark tutarlı ama çok küçüktür ({tr(-main.mean_diff_b_minus_a, 4)}; Wilcoxon p = "
        f"{tr(wil['p_value'], 4)}). Ön eğitim, Model B'nin kendi rastgele başlatılmış hâline göre Dice'ı {tr(comp.loc[(R, B)].mean_diff_b_minus_a, 4)} "
        f"artırmış, asıl olarak yakınsamayı hızlandırmıştır. Kodlayıcının ne kadarının dondurulduğu ölçülebilir bir fark yaratmamıştır. "
        f"Eğitim verisi 103 görüntüye indiğinde bile iki modelin de Dice'ı {tr(D['d5_unet_25'])} düzeyinde kalmıştır. Bu veri setinde "
        f"küçük, sıfırdan eğitilmiş bir ağ yeterlidir.")
    r.p("**Anahtar sözcükler:** panoramik radyografi, diş segmentasyonu, U-Net, aktarım öğrenmesi, Grad-CAM")


def results(r):
    r.h1("5. Bulgular")
    r.p(f"Bu bölümdeki bütün değerler, aksi yazılmadıkça test kümesine aittir. En iyi modelin Dice'ı {tr(D[A])} olduğundan, başta "
        "konan 0,88 başarı ölçütü karşılanmıştır.")
    rows, order = [], [A, R, B, "d2_resunet_partial", "d2_resunet_full", "d3_bce", "d4_noaug", "otsu"]
    for k, cfg in enumerate(order):
        t = test.loc[cfg]
        v = pm(val.loc[cfg], "dice", 4) if cfg in val.index else tr(otsu_val, 4)
        rows.append([("D1", "D1", "D1, D2", "D2", "D2", "D3", "D4", "–")[k], NAMES[cfg], v, pm(t, "dice", 4), pm(t, "iou", 4), pm(t, "hd95", 2)])
    r.table("Doğrulama ve test sonuçları (üç tohumun ortalaması ± standart sapması). HD95 piksel cinsindendir, düşük olması iyidir.",
            ["Deney", "Yapılandırma", "Doğrulama Dice", "Test Dice", "Test IoU", "Test HD95"], rows,
            [1.5, 4.6, 2.6, 2.6, 2.6, 2.1], bold_rows=(0,), left_cols=(0, 1), size=9)
    r.figure(FIG / "test" / "configs.png", "Öğrenen yapılandırmaların test başarımı. Yatay eksen dar tutulmuştur: Dice "
             "panelinin tamamı yaklaşık 0,01'lik bir aralığı gösterir.")

    r.h2("5.1 Ana karşılaştırma (D1)")
    r.p(f"Model A ile B-ImageNet arasındaki ortalama Dice farkı {tr(-main.mean_diff_b_minus_a, 4)}'dir; A lehinedir (%95 güven aralığı "
        f"{tr(-main.ci_high, 4)}–{tr(-main.ci_low, 4)}, Wilcoxon p = {tr(wil['p_value'], 4)}). A, 88 görüntünün "
        f"{88 - wil['b_better_on']}'ında daha iyidir. Test anlamlıdır, çünkü fark görüntüler arasında tutarlıdır; büyüklüğü ise "
        "bir Dice puanının beşte biri kadardır. İki modelin görüntü başına Dice'ları da birlikte değişir (r = 0,96, Şekil 3). "
        "Yani zor görüntüler iki model için de zordur.")
    r.figure(FIG / "test" / "paired.png", "Test görüntülerinde iki modelin Dice değerleri. Kesikli çizginin altındaki noktalarda Model A daha iyidir.", 8.2)
    c = comp.loc[(R, B)]
    ea, er, eb = (first_epoch(x, 0.90) for x in (A, R, B))
    r.p(f"Ön eğitimin etkisi, mimarisi aynı olan iki Model B karşılaştırılınca görülür. ImageNet ağırlıkları Dice'ı "
        f"{tr(c.mean_diff_b_minus_a, 4)} artırmıştır ({ci(c)}, düzeltilmiş p {pval(c.p_holm_exploratory)}). Tohumlar arasındaki standart sapma da "
        f"{tr(test.dice_std[R], 4)}'dan {tr(test.dice_std[B], 4)}'ya inmiştir. En belirgin kazanç hızdadır (Şekil 4): B-ImageNet 0,90 doğrulama "
        f"Dice'ına her tohumda {eb[0]}. epokta ulaşırken Model A'nın bunun için {min(ea)}–{max(ea)}, B-rastgelenin {min(er)}–{max(er)} epoğa ihtiyacı olmuştur.")
    r.figure(FIG / "test" / "convergence.png", "Eğitim boyunca doğrulama Dice'ı. Her eğri, üç tohumdan ilk duranın son epoğunda biter. "
             "Model A'da 21. epoktaki çukur tek bir tohumun bir epokluk düşüşüdür.", 11.5)

    r.h2("5.2 Dondurma düzeyi (D2)")
    cp, cf = comp.loc[(B, "d2_resunet_partial")], comp.loc[(B, "d2_resunet_full")]
    r.p(f"Dondurma düzeyleri arasında ölçülebilir bir fark bulunmamıştır. Hiç dondurmamaya göre kısmi dondurmanın Dice farkı "
        f"{tr(cp.mean_diff_b_minus_a, 4)} {ci(cp)}, tam dondurmanınki {tr(cf.mean_diff_b_minus_a, 4)} {ci(cf)}'tür; ikisinde de "
        f"düzeltilmiş p = {tr(cp.p_holm_exploratory, 2)}. Kodlayıcının tamamı donukken yalnızca 3,06 milyon parametre eğitilir ve "
        "sonuç değişmez. ImageNet filtreleri, bu görev için olduğu gibi kullanılabilecek kadar geneldir.")
    r.p(f"Kısmi dondurmanın HD95'i ({pm(test.loc['d2_resunet_partial'], 'hd95', 2)}) yüksek görünse de bunun kaynağı tek bir görüntüdür. "
        "Tohum 2'de 495 numaralı röntgenin HD95'i 224 pikseldir; diğer iki tohumda aynı görüntü 5 pikselin altındadır. Bu büyüklükte bir uzaklık, "
        "modelin dişlerden uzak bir bölgeyi de diş saydığına işaret eder.")

    r.h2("5.3 Kayıp ve veri artırma (D3, D4)")
    c3, c4 = comp.loc[("d3_bce", A)], comp.loc[("d4_noaug", A)]
    r.p(f"Dice teriminin eklenmesi testte {tr(c3.mean_diff_b_minus_a, 4)} Dice kazandırmıştır, fakat güven aralığı sıfırı içerir ({ci(c3)}, "
        f"düzeltilmiş p = {tr(c3.p_holm_exploratory, 2)}). Yalnızca BCE ile eğitilen model daha düşük bir HD95 vermiştir "
        f"({tr(test.hd95_mean['d3_bce'], 2)}'e karşı {tr(test.hd95_mean[A], 2)}). Sınıf dengesizliği yaklaşık 1'e 6 düzeyindedir ve BCE'nin "
        f"bununla tek başına başa çıkabildiği anlaşılmaktadır. Veri artırma ise küçük ama tutarlı bir katkı verir: {tr(c4.mean_diff_b_minus_a, 4)} "
        f"({ci(c4)}, düzeltilmiş p {pval(c4.p_holm_exploratory)}).")

    r.h2("5.4 Veri miktarı (D5)")
    q, h = comp.loc[("d5_unet_25", "d5_resunet_25")], comp.loc[("d5_unet_50", "d5_resunet_50")]
    r.p(f"Eğitim kümesi 411 görüntüden 103'e indirildiğinde Model A'nın Dice'ı {tr(D[A])}'den {tr(D['d5_unet_25'])}'a, B-ImageNet'inki "
        f"{tr(D[B])}'ten {tr(D['d5_resunet_25'])}'a düşmüştür (Şekil 5). Verinin dörtte üçünü atmanın bedeli bir puandan azdır. "
        f"Yarı veride A hâlâ öndedir (fark {tr(-h.mean_diff_b_minus_a, 4)}, düzeltilmiş p {pval(h.p_holm_exploratory)}); çeyrek veride ise fark "
        f"kapanır ({tr(-q.mean_diff_b_minus_a, 4)}, düzeltilmiş p = {tr(q.p_holm_exploratory, 2)}). Ön eğitimin az veride göreli olarak daha "
        "çok işe yaradığı beklentisiyle uyumlu bir eğilimdir bu, ancak B bu aralıkta A'nın önüne geçmemiştir.")
    r.figure(FIG / "test" / "data_amount.png", "Eğitim verisi miktarının test Dice'ına etkisi.", 11.5)

    r.h2("5.5 Hata analizi ve Grad-CAM")
    ga, gb = cam[A], cam[B]
    r.p("En düşük Dice'lı beş görüntünün dördü iki modelde ortaktır (Şekil 6). Hatalar birkaç tipte toplanır. 511'de kontrast "
        "düşüktür ve Model A silik bir dişi tamamen kaçırır. 448 ve 443'te taçlar doğru bulunurken kök uçları eksik kalır; "
        "bu bölgede kök ile çene kemiğinin parlaklığı birbirine yakın görünmektedir. 495'te yalnızca birkaç diş vardır. Alan küçük olduğundan, sınırdaki bir iki "
        "piksellik kayma bile Dice'ı 0,84–0,86'ya indirir.")
    r.figure(FIG / "test" / "worst.png", "İki modelin en düşük Dice'lı ortak test görüntüleri (tohum 0). Yeşil dolgu tahmini, beyaz çizgi gerçek maskeyi gösterir. "
             "Röntgenler: López vd. [@lopez], CC BY 4.0; üzerlerine maske ve ısı haritası eklenmiştir.", 15.8)
    r.p(f"Test kümesinde Grad-CAM enerjisinin ortalama %{tr(100 * ga.energy_in_teeth.mean(), 0)}'i Model A'da, %{tr(100 * gb.energy_in_teeth.mean(), 0)}'sı "
        f"Model B'de gerçek diş alanının içindedir. Dişler görüntünün %{tr(100 * ga.tooth_area.mean(), 0)}'ünü kapladığından ikisi de rastlantı "
        "düzeyinin çok üstündedir ve oran 88 görüntünün hepsinde diş alanından büyüktür. İncelenen örneklerde haritalar diş kavsi üzerinde toplanır, "
        "kenardaki yazılara belirgin bir tepki görülmez. İki oran birbiriyle doğrudan karşılaştırılmamalıdır: B'nin haritası 8×16, A'nınki 16×32 "
        "hücrelidir ve kaba harita enerjiyi kaçınılmaz olarak diş dışına taşırır.")
    r.figure(FIG / "test" / "best.png", "Yüksek Dice'lı iki örnek. 72 numaralı röntgende üst çenedeki dişlerin çoğu parlak restorasyonludur. "
             "Röntgenler: López vd. [@lopez], CC BY 4.0; maske ve ısı haritası eklenmiştir.", 14)

    def ratios(g):
        b = g[g.bright_area > 0]
        return len(b), (b.energy_in_bright / b.bright_area).median(), (b.energy_in_teeth / b.tooth_area).median()
    (n, ba, ta), (_, bb, tb) = ratios(ga), ratios(gb)
    r.p(f"Dolgu, kron ve implant gibi çok parlak bölgeler {n} test görüntüsünde vardır. Bu görüntülerde ısı haritasının parlak bölgelerdeki "
        f"yoğunluğu görüntü ortalamasının Model A'da {tr(ba, 1)}, B'de {tr(bb, 1)} katıdır (ortanca). Diş alanının tamamında aynı değer {tr(ta, 1)} ve {tr(tb, 1)} "
        "kattır. Modeller parlak bölgelere biraz daha fazla ağırlık verir, B'de bu eğilim daha belirgindir. Başarımla bir ilişkisi ise görülmemiştir: "
        "parlak alan oranı ile Dice arasındaki Spearman korelasyonu iki modelde de −0,03'tür.")


def discussion(r):
    r.h1("6. Tartışma")
    r.p("**Ön eğitim neden öne geçmedi?** Üç olası neden vardır. Birincisi görevin yapısıdır: diş ile arka plan arasındaki "
        "ayrım büyük ölçüde yerel parlaklık ve kenar bilgisine dayanır, bu filtreler birkaç yüz görüntüyle de öğrenilebilir. D5 bunu "
        "destekler, çünkü 103 görüntü bile 0,90 Dice'a yaklaşmaya yetmiştir. İkincisi çözünürlüktür. Model A ilk seviyede 256×512'de çalışıp "
        "atlamalı bağlantıyla bu ayrıntıyı çıkışa taşır; ResNet-34'ün ilk katmanı ise çözünürlüğü hemen yarıya indirir. Üçüncüsü "
        "etiket gürültüsüdür. Bu nedenler deneylerle tek tek ayrıştırılmamıştır.")
    r.p("Sonuç, Raghu vd.'nin [@transfusion] sınıflandırmada bildirdiği tabloyla uyuşur: küçük bir ağ büyük ve ön eğitimli olana denktir, "
        "ön eğitimin değişmeyen yararı hızdır.")
    r.p("**Etiket tavanı.** Aynı çekimin iki maskesi arasındaki Dice 0,89–0,92'dir (Bölüm 2.2). Modeller 0,90–0,91 ile bu aralığın içindedir. "
        "Dolayısıyla yapılandırmalar arasındaki 0,002–0,003'lük farklar etiketleme belirsizliğinin çok altında kalır ve klinik bir anlam "
        "taşımaları beklenmez. Bu tavan yalnızca yedi çiftten hesaplanmıştır, kesin bir sınır sayılmamalıdır.")
    r.p(f"**Doğrulamadan teste düşüş.** Model A'nın Dice'ı {tr(val.dice_mean[A])}'ten {tr(D[A])}'ye inmiştir. Doğrulama kümesiyle seçim yapmak küçük bir "
        f"iyimserlik yaratır, ancak öğrenmesiz Otsu da {tr(otsu_val)}'dan {tr(D['otsu'])}'e düşmüştür. Demek ki test kümesi bir miktar daha zordur. "
        "Diş alanı %6'nın altında kalan görüntü sayısı testte 12, doğrulamada 3'tür. Asıl önemlisi, D1'deki sıralama iki kümede de aynıdır.")
    r.p("**Literatürle karşılaştırma.** Koch vd. [@koch] tek ağla 0,934 Dice bildirmiştir ve bu değer buradakinden yüksektir. Çalışmaları başka bir "
        "veri setine dayanır ve 1.201 eğitim görüntüsü kullanır. Etiketleme biçimi de farklı olduğundan iki sayı doğrudan kıyaslanamaz.")
    r.h2("6.1 Sınırlılıklar")
    r.bullets([
        "Bütün görüntüler tek merkezden ve tek cihazdandır. Başka bir cihazdaki başarım sınanmamıştır.",
        "Hasta kimliği yoktur. Mükerrerler ayıklanmış olsa da aynı hastanın farklı tarihli iki çekimi ayrı kümelere düşmüş olabilir.",
        "A ile B yalnızca ön eğitimle değil mimari, parametre sayısı ve normalizasyonla da ayrılır. Ön eğitimin etkisi yalnızca B-rastgele ile B-ImageNet "
        "arasından okunabilir. Orada da kodlayıcının öğrenme oranı farklıdır (10⁻³ ve 10⁻⁴), yani ölçülen etki “ön eğitim ve ona uygun ince ayar” "
        "birleşiminin etkisidir.",
        "Hiperparametreler modele göre aranmamış, baştan sabitlenmiştir. Ayrı ayrı ayarlanan modellerde küçük farkların yönü değişebilir.",
        "D5'te yığın boyutu ve epok sınırı sabit tutulduğundan az veriyle eğitilen modeller daha az güncelleme adımı görmüştür. Alt kümeler de tek bir "
        "rastgele seçimdir.",
        "Üç tohum, tohum değişkenliğini kabaca gösterir. İstatistik testleri görüntüler arasındaki değişkenliği ölçer, tohumlar arasındakini değil.",
        "Ölçüm 256×512 çözünürlüktedir. 32 sınıflı diş numaralandırması kapsam dışıdır; bitişik dişler tek bölge olarak birleşebilir."])
    r.h1("7. Sonuç")
    r.p("Yaklaşık 600 görüntülük bu veri setinde ImageNet ön eğitimi, sıfırdan eğitilen küçük bir U-Net'e üstünlük sağlamamıştır. Model A üçte bir "
        "parametreyle çok az farkla önde bitmiştir. Ön eğitimli kodlayıcı kullanılacaksa ne kadarının dondurulduğu sonucu "
        "değiştirmez; tam dondurma, eğitilen parametre sayısını 3,06 milyona indirdiği için makul bir seçimdir. Ön eğitim, eğitim "
        "süresinin kısıtlı olduğu durumda tercih edilebilir.")
    r.p("Skoru yükseltmek için mimariyi büyütmekten önce etiketleme tutarlılığına bakılmalıdır. Bir sonraki adım, modeli başka bir "
        "cihazın görüntüleriyle sınamak ve etiketleyiciler arası uyumu daha çok çiftle ölçmektir.")


def back(r):
    r.h1("Tekrarlanabilirlik")
    r.p("Kod, yapılandırma dosyaları, bölme listeleri, eğitim günlükleri ve görüntü başına sonuçlar github.com/cerenazar/dental-panoramic-seg adresindedir. "
        "Bütün rastgelelik kaynakları (Python, NumPy, PyTorch, CUDA, veri yükleyici) her eğitimde sabitlenmiştir. Ortam: Python 3.13.18, "
        "PyTorch 2.14.1 (CUDA 13.0), torchvision 0.29.1, NumPy 2.4.6, Tesla T4.")
    r.h1("Yapay zekâ kullanım beyanı")
    r.p("Bu projede kodun yazımında, deneylerin yürütülmesinde, sonuçların çözümlenmesinde ve bu raporun metninde Claude Code (Anthropic) kullanılmıştır. "
        "Dosya dosya döküm depodaki `AI_USAGE.md` belgesindedir. Rapordaki deney sonuçları, eğitim ve değerlendirme "
        "betiklerinin çıktı dosyalarından alınmıştır.")
    r.h1("Kaynaklar")
    r.references()


if __name__ == "__main__":
    r = Report(mt.REFS)
    r.doc.core_properties.title = "Panoramik Röntgende Diş Segmentasyonu"
    r.doc.core_properties.author = "Ceren Azar"
    front(r); mt.introduction(r); mt.data(r, FIG); mt.method(r, FIG); mt.protocol(r, "Tesla T4 GPU")
    results(r); discussion(r); back(r)
    r.doc.save(ROOT / "report" / "rapor.docx")
    print("saved report/rapor.docx")
