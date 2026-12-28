"""Report sections that do not depend on the results: background, data, method, protocol."""
from docx_kit import frac, par, sub, sup, t, total

REFS = {
    "unet": "O. Ronneberger, P. Fischer, T. Brox, “U-Net: Convolutional Networks for Biomedical Image Segmentation,” _MICCAI_, LNCS, s. 234–241, 2015. doi:10.1007/978-3-319-24574-4_28",
    "resnet": "K. He, X. Zhang, S. Ren, J. Sun, “Deep Residual Learning for Image Recognition,” _IEEE CVPR_, s. 770–778, 2016. doi:10.1109/CVPR.2016.90",
    "imagenet": "J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei, “ImageNet: A Large-Scale Hierarchical Image Database,” _IEEE CVPR_, s. 248–255, 2009. doi:10.1109/CVPR.2009.5206848",
    "vnet": "F. Milletari, N. Navab, S.-A. Ahmadi, “V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation,” _3DV_, s. 565–571, 2016. doi:10.1109/3DV.2016.79",
    "gradcam": "R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra, “Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,” _IEEE ICCV_, s. 618–626, 2017. doi:10.1109/ICCV.2017.74",
    "transfusion": "M. Raghu, C. Zhang, J. Kleinberg, S. Bengio, “Transfusion: Understanding Transfer Learning for Medical Imaging,” _NeurIPS_, 2019. arXiv:1902.07208",
    "koch": "T. L. Koch, M. Perslev, C. Igel, S. S. Brandt, “Accurate Segmentation of Dental Panoramic Radiographs with U-Nets,” _IEEE ISBI_, s. 15–19, 2019. doi:10.1109/ISBI.2019.8759563",
    "hitl": "Humans in the Loop, “Teeth Segmentation on Dental X-ray Images,” veri seti, Kaggle, 2023. doi:10.34740/KAGGLE/DSV/5884500 (CC0 1.0)",
    "lopez": "V. R. Fretes López, C. G. Adorno, J. C. Mello Román, J. L. Vázquez Noguera, R. Gariba Silva, H. Legal-Ayala, J. D. Mello-Román, R. D. Escobar Torres, J. Facon, “Panoramic radiography database,” veri seti, Zenodo, 2021. doi:10.5281/zenodo.4457648 (CC BY 4.0)",
    "roman": "J. C. M. Román, V. R. Fretes, C. G. Adorno vd., “Panoramic Dental Radiography Image Enhancement Using Multiscale Mathematical Morphology,” _Sensors_, c. 21, s. 9, 3110, 2021. doi:10.3390/s21093110",
    "otsu": "N. Otsu, “A Threshold Selection Method from Gray-Level Histograms,” _IEEE Trans. Systems, Man, and Cybernetics_, c. 9, s. 1, s. 62–66, 1979. doi:10.1109/TSMC.1979.4310076",
    "wilcoxon": "F. Wilcoxon, “Individual Comparisons by Ranking Methods,” _Biometrics Bulletin_, c. 1, s. 6, s. 80–83, 1945. doi:10.2307/3001968",
    "adamw": "I. Loshchilov, F. Hutter, “Decoupled Weight Decay Regularization,” _ICLR_, 2019. arXiv:1711.05101",
    "sgdr": "I. Loshchilov, F. Hutter, “SGDR: Stochastic Gradient Descent with Warm Restarts,” _ICLR_, 2017. arXiv:1608.03983",
    "torch": "A. Paszke vd., “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” _NeurIPS_, 2019. arXiv:1912.01703",
}

p_i, g_i = sub(t("p"), t("i")), sub(t("g"), t("i"))
SP, SG, SPG = total(t("i"), p_i), total(t("i"), g_i), total(t("i"), p_i + g_i)


def introduction(r):
    r.h1("1. Giriş")
    r.p("Panoramik röntgen, bütün dişleri ve çene kemiğini tek karede gösterir. Diş sınırlarının otomatik çıkarılması, "
        "diş numaralandırma ya da lezyon arama gibi sonraki adımların ön koşuludur. Elle çizim ise yavaştır: bu projede "
        "kullanılan 598 görüntülük veri setinde 15.318 ayrı çokgen işaretlenmiştir [@hitl].")
    r.p("Etiketli tıbbi görüntü az olduğunda yaygın çözüm, ImageNet [@imagenet] üzerinde önceden eğitilmiş bir kodlayıcıyla "
        "başlamaktır. Bu alışkanlığın getirisi tartışmalıdır. Raghu vd. [@transfusion], iki büyük tıbbi görüntü "
        "sınıflandırma görevinde ön eğitimin başarıma az katkı verdiğini, küçük ve basit ağların standart ImageNet "
        "mimarilerine yakın sonuç aldığını göstermiştir. Koch vd. [@koch] ise 1.500 panoramik röntgenlik başka bir veri "
        "setinde, ön eğitimsiz bir U-Net [@unet] ile 0,934 Dice bildirmiştir.")
    r.p("Buradan iki soru çıkar. Birincisi, yaklaşık 600 görüntülük bir diş segmentasyonu veri setinde ImageNet ön eğitimi "
        "sıfırdan eğitime göre ne kadar fayda sağlar? İkincisi, ön eğitimli kodlayıcının ne kadarı dondurulmalıdır? "
        "Yanıt için iki model aynı koşullarda karşılaştırılmıştır:")
    r.bullets(["**Model A:** sıfırdan yazılıp eğitilen U-Net (7,76 milyon parametre).",
               "**Model B:** kodlayıcısı ResNet-34 [@resnet] olan, kod çözücüsü bu projede yazılan U-Net (24,35 milyon parametre)."])


def data(r, figures):
    r.h1("2. Veri")
    r.h2("2.1 Kaynak")
    r.p("Çalışmada Humans in the Loop'un yayımladığı “Teeth Segmentation on Dental X-ray Images” veri seti "
        "kullanılmıştır [@hitl]. Röntgenler, Paraguay'daki Universidad Nacional de Asunción Diş Hekimliği Fakültesi'nde "
        "Owandy I-max Touch cihazıyla çekilmiş ve López vd. tarafından paylaşılmıştır [@lopez, @roman]. Görüntüler "
        "1.024 piksel yüksekliğinde, 1.394–2.045 piksel genişliğinde ve tek kanallıdır. Maskelerdeki 32 diş sınıfı tek bir “diş” "
        "sınıfında birleştirilmiştir. Diş pikselleri görüntünün ortalama %14,5'ini kaplar (std %5,0), yani arka plan baskındır.")
    r.h2("2.2 Temizlik ve bölme")
    r.p("Üç görüntü etiketsiz olduğu için çıkarılmıştır. Mükerrer taramasında sekiz çift bulunmuştur: yedisi aynı çekimin "
        "farklı kontrastlı kopyası, biri aynı gün yinelenmiş bir çekimdir. Çiftin iki üyesi farklı kümelere düşseydi "
        "eğitim görüntüsü testte yeniden görülürdü. Bu yüzden her çiftten yalnızca biri tutulmuş, geriye 587 görüntü kalmıştır.")
    r.p("Mükerrerlerin maskeleri birbirinden farklı olduğundan bu çiftler beklenmedik bir ölçüm de sağlar. Aynı çekime ait yedi çiftte iki maske "
        "arasındaki Dice 0,89–0,92, ortalama 0,91'dir; dosyası birebir aynı olan çiftte bile 0,90'dır. (Yeniden çekilen çiftte çene konumu "
        "değiştiğinden ölçüm anlamlı değildir.) Etiketleme bu kadar değişkense bir modelin bu aralığın çok üstüne "
        "çıkması beklenmez. Bu değer, sonuçlar yorumlanırken kaba bir tavan olarak kullanılmıştır.")
    r.p("Görüntüler 42 tohumuyla bir kez bölünmüştür: 411 eğitim, 88 doğrulama, 88 test. Listeler depodadır ve bütün "
        "deneyler aynı bölmeyi kullanır. Veri setinde hasta kimliği yoktur; her görüntü ayrı bir hasta sayılmıştır.")
    r.h2("2.3 Ön işleme ve veri artırma")
    r.p("Girdi boyutu 256×512 pikseldir. Görüntü bilineer yöntemle, maske ise yeni sınıf değeri üretmemek için en yakın "
        "komşuyla küçültülmüştür. Model A'da normalizasyon yalnızca eğitim kümesinden hesaplanan ortalama (0,342) ve standart "
        "sapmayla (0,213) yapılır. Model B'de tek kanal üçe kopyalanıp ImageNet istatistikleri uygulanır, çünkü ön "
        "eğitimli ağırlıklar bu dağılımı bekler.")
    r.p("Veri artırma yalnızca eğitimde çalışır: 0,5 olasılıkla yatay çevirme, ±10° döndürme, ±%10 ölçekleme ve ±%10 "
        "parlaklık/kontrast değişimi. Geometrik dönüşüm görüntüyle maskeye aynı matrisle uygulanır.")


def method(r, figures):
    r.h1("3. Yöntem")
    r.h2("3.1 Modeller")
    r.p("**Model A** dört kodlayıcı seviyesinden (32-64-128-256 filtre) ve 512 filtreli bir darboğazdan oluşur. Her seviyede iki "
        "kez 3×3 evrişim, toplu normalizasyon ve ReLU vardır. Kod çözücü, transpoze evrişimle büyüttüğü haritayı "
        "aynı çözünürlükteki kodlayıcı çıktısıyla birleştirir. Bu atlamalı bağlantılar, havuzlamada kaybolan ince sınır "
        "bilgisini geri taşır. Çıkış, 1×1 evrişimle üretilen tek kanallı logit haritasıdır.")
    r.p("**Model B**'de kodlayıcının yerini torchvision'ın ResNet-34'ü alır (21,28 milyon parametre). Atlamalı bağlantılar "
        "`conv1`, `layer1`, `layer2` ve `layer3` çıkışlarından gelir; `layer4` darboğazdır. Beş bloklu kod çözücü (3,06 milyon parametre) "
        "Model A'daki yapı taşlarıyla bu projede yazılmıştır. Dondurma üç düzeydedir: hiç, kısmi (`conv1`, `bn1`, `layer1`) ve tam "
        "(bütün kodlayıcı). Donuk katmanlarda toplu normalizasyon değerlendirme kipinde tutulur; aksi hâlde ağırlıklar "
        "sabitken istatistikler değişmeyi sürdürürdü.")
    r.figure(figures / "models.png", "İki modelin yapısı. Kutularda filtre sayısı ve çözünürlük yazar; soldaki sütun kodlayıcı, sağdaki kod çözücüdür.", 15.8)
    r.p("Öğrenmesiz alt sınır olarak her görüntüye ayrı Otsu eşiklemesi [@otsu] uygulanmış, eşiğin üstündeki pikseller diş sayılmıştır.")

    r.h2("3.2 Kayıp fonksiyonu")
    r.p("Piksel i için etiketi _g_, tahmin edilen olasılığı _p_ = σ(_x_) ile gösterelim. Etiket Bernoulli dağılımlı "
        "kabul edilirse negatif log-olabilirlik ikili çapraz entropiyi (BCE) verir:")
    L = lambda s: sub(t("L"), t(s, True))
    r.eq(L("BCE") + t(" = −") + frac(t("1"), t("N")) + total(t("i"), par(g_i + t(" log ") + p_i + t(" + (1 − ") + g_i + t(") log (1 − ") + p_i + t(")"))))
    r.p("Bunun logite göre türevi _p_ − _g_'dir (N ile bölünmüş olarak). Her pikselin katkısı eşit olduğundan, piksellerin "
        "yaklaşık %85'ini oluşturan arka plan toplamda ağır basar. Dice katsayısı ise iki kümenin örtüşmesini, kümelerin "
        "kendi büyüklüğüne oranlar:")
    r.eq(t("Dice = ") + frac(t("2|P ∩ G|"), t("|P| + |G|")) + t(" = ") + frac(t("2TP"), t("2TP + FP + FN")))
    r.p("Doğru negatifler (TN) formülde yer almaz; büyük arka plan skoru şişiremez. Küme üyeliği türevlenemediği için "
        "0/1 değerlerinin yerine olasılıklar konur [@vnet] ve paydaya sıfıra bölmeyi önleyen _s_ = 1 terimi eklenir:")
    r.eq(L("Dice") + t(" = 1 − ") + frac(t("2") + SPG + t(" + s"), SP + t(" + ") + SG + t(" + s")))
    r.p("Kullanılan kayıp ikisinin eşit ağırlıklı toplamıdır. BCE her pikselde düzgün bir gradyan verir, Dice terimi ise "
        "doğrudan değerlendirme ölçütüne yaklaşır. BCE, taşmayı önlemek için logit üzerinden max(_x_, 0) − _xg_ + log(1 + e^(−|_x_|)) "
        "biçiminde hesaplanmıştır.")

    r.h2("3.3 Değerlendirme ölçütleri")
    r.p("Ana ölçüt Dice'tır. Onunla birlikte kesişim/birleşim oranı (IoU) da verilir. IoU'nun paydası TP + FP + FN "
        "olduğundan ikisi birbirine dönüştürülebilir:")
    r.eq(t("IoU = ") + frac(t("TP"), t("TP + FP + FN")) + t(" = ") + frac(t("Dice"), t("2 − Dice")))
    r.p("Dönüşüm artan bir fonksiyondur, yani tek bir görüntüde iki ölçüt modelleri aynı sırada dizer. Farklı bilgiyi "
        "sınır hatası taşır. Tahminin sınırı ∂P, gerçek sınır ∂G olsun; _d_(a, B), a noktasının B kümesine en kısa uzaklığıdır. "
        "Hausdorff uzaklığı bu değerlerin en büyüğünü alır ve tek bir hatalı pikselle bozulur. Bu nedenle 95. yüzdelik kullanılmıştır:")
    P95 = lambda a, b: sub(t("P"), t("95")) + par(t(f"d(a, {b}) : a ∈ {a}"))
    r.eq(t("HD95 = max ") + par(P95("∂P", "∂G") + t(" , ") + P95("∂G", "∂P")))
    r.p("HD95 256×512'lik ızgarada, piksel cinsindendir. Bütün ölçütler görüntü başına hesaplanıp ortalanır. Piksel "
        "doğruluğu yalnızca bilgi amaçlı kaydedilmiştir: bütün pikselleri arka plan sayan bir model bile yaklaşık %85 alırdı.")

    r.h2("3.4 Grad-CAM'in segmentasyona uyarlanması")
    r.p("Grad-CAM [@gradcam] sınıflandırma için tasarlanmıştır ve tek bir sınıf skorunu açıklar. Segmentasyonda tek skor "
        "bulunmadığından, tahmin edilen maske _M_ içindeki logitlerin toplamı skor olarak alınmıştır. Hedef katmanın "
        "_k_ numaralı kanalı A olsun. Skorun birinci dereceden Taylor açılımı, kanal k'deki küçük bir değişimin skoru gradyanı "
        "oranında değiştirdiğini söyler. Gradyanın uzamsal ortalaması bu nedenle kanalın ağırlığıdır:")
    Ak = sup(t("A"), t("k"))
    r.eq(t("S = ") + total(t("i∈M"), sub(t("x"), t("i"))) + t(" ,   ") + sub(t("w"), t("k")) + t(" = ") + frac(t("1"), t("Z"))
         + total(t("u,v"), frac(t("∂S"), t("∂") + sub(Ak, t("uv")))) + t(" ,   H = ReLU") + par(total(t("k"), sub(t("w"), t("k")) + Ak)))
    r.p("ReLU yalnızca skoru artıran kanıtı bırakır. Hedef katman Model A'da darboğaz (16×32 hücre), Model B'de `layer4`'tür "
        "(8×16 hücre). Haritalar göz kararı yerine bir oranla özetlenmiştir: ısı haritası enerjisinin gerçek diş maskesi "
        "içinde kalan payı. Düzgün dağılmış bir haritada bu pay diş alanının oranına eşit olur, dolayısıyla karşılaştırma tabanı odur. "
        "Aynı pay, parlaklığı 230'un üstündeki diş pikselleri (dolgu, kron, implant) için de hesaplanmıştır.")


def protocol(r, fmt_hw):
    r.h1("4. Deney protokolü")
    r.p("Eğitimde AdamW [@adamw] (öğrenme oranı 10⁻³, ağırlık sönümü 10⁻⁴), kosinüs planı [@sgdr], 8'lik yığın ve karma "
        "duyarlık kullanılmıştır. Üst sınır 100 epoktur. Doğrulama Dice'ı 15 epok boyunca iyileşmezse eğitim durur ve en iyi "
        "epoğun ağırlıkları saklanır. Ön eğitimli kodlayıcı, öğrenilmiş filtreler bozulmasın diye 10⁻⁴ ile ince ayarlanır. "
        "Rastgele başlatılan kodlayıcının korunacak bir bilgisi olmadığından ona da 10⁻³ verilmiştir.")
    r.table("Deneyler. Her yapılandırma üç tohumla (0, 1, 2) eğitilmiştir; toplam 33 eğitim.",
            ["Kod", "Soru", "Yapılandırmalar"],
            [["D1", "Ön eğitim ne kazandırıyor?", "A; B-rastgele; B-ImageNet"],
             ["D2", "Kodlayıcının ne kadarı dondurulmalı?", "B-ImageNet: hiç, kısmi, tam"],
             ["D3", "Dice terimi gerekli mi?", "BCE+Dice; yalnızca BCE"],
             ["D4", "Veri artırma gerekli mi?", "Artırma var; yok"],
             ["D5", "Veri azaldıkça ne değişiyor?", "Eğitim kümesinin %25, %50 ve %100'ü; A ve B-ImageNet"]],
            [1.5, 6.2, 8], left_cols=(0, 1, 2))
    r.p("D3 ve D4, planlandığı gibi D1'in doğrulamada en iyi çıkan modeli üzerinde yapılmıştır; bu Model A'dır. D5'teki alt "
        "kümeler sabit bir tohumla seçilir ve bütün eğitim tohumlarında aynıdır.")
    r.p("**Sızıntıya karşı önlemler.** Bütün seçimler doğrulama kümesiyle yapılmıştır: en iyi epok, D3/D4'ün temel modeli "
        "ve istatistik testine girecek Model B. Test kümesi, 33 eğitimin tamamı bittikten sonra bir kez açılmıştır. "
        "Bu kural koda da yazılmıştır: değerlendirme betiği eksik eğitim varsa ya da test sonucu daha önce üretildiyse çalışmaz.")
    r.p("**İstatistik.** Önceden planlanan tek test, Model A ile doğrulamada en iyi Model B arasındaki eşleştirilmiş, iki "
        "yönlü Wilcoxon testidir [@wilcoxon]. Birim görüntüdür; her görüntünün Dice'ı önce üç tohum üzerinden ortalanır. "
        "Diğer bütün karşılaştırmalar keşif amaçlıdır ve p değerleri Holm yöntemiyle düzeltilmiştir. Farkların güven "
        "aralıkları görüntüler üzerinden 10.000 önyükleme örneğiyle hesaplanmıştır.")
    r.p(f"**Donanım ve yazılım.** Eğitimler Google Colab'da {fmt_hw} ile çalıştırılmıştır. Mimari, kayıp fonksiyonları, ölçütler ve "
        "eğitim döngüsü PyTorch [@torch] ile bu projede yazılmış, hazır segmentasyon kütüphanesi kullanılmamıştır. Hazır alınan tek "
        "model bileşeni torchvision'ın ResNet-34 kodlayıcısı ve ImageNet ağırlıklarıdır.")
