// Build report/sunum.pptx.  Usage: node report/build_slides.js deck.json <pptx skill dir>/scripts/apply_theme.js
// deck.json holds the chart series (mean validation Dice per epoch, mean test Dice) extracted from results/.
const fs = require("fs"), path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(path.resolve(process.argv[3]));
const D = JSON.parse(fs.readFileSync(process.argv[2]));
const FIG = path.join(__dirname, "figures"), OUT = path.join(__dirname, "sunum.pptx");

const THEME = { name: "Panoramik", headFontFace: "Cambria", bodyFontFace: "Calibri", colors: {
  dk1: "191919", lt1: "FFFFFF", dk2: "0E2A2E", lt2: "EAF3F1", accent1: "257DE0", accent2: "F47230",
  accent3: "00B894", accent4: "0B6B5D", accent5: "5A6664", accent6: "A9C4BF", hlink: "0B6B5D", folHlink: "5A6664" } };
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; pres.title = "Panoramik Röntgende Diş Segmentasyonu"; pres.author = "Ceren Azar"; pres.lang = "tr-TR";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const title = (color) => ({ placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 12.1, h: 1.0, fontSize: 34, bold: true, color, align: "left", valign: "middle", margin: 0 }, text: "" } });
pres.defineSlideMaster({ title: "KAPAK", background: { color: C.text2 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.5, w: 5.6, h: 2.6, fontSize: 40, bold: true, color: C.background1, align: "left", valign: "bottom", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 4.4, w: 5.6, h: 1.6, fontSize: 18, color: C.accent6, align: "left", valign: "top", margin: 0 }, text: "" } }] });
pres.defineSlideMaster({ title: "ICERIK", background: { color: C.background1 }, objects: [title(C.text1)],
  slideNumber: { x: 12.2, y: 6.95, w: 0.6, h: 0.3, fontSize: 11, color: C.accent5, align: "right" } });
pres.defineSlideMaster({ title: "KAPANIS", background: { color: C.text2 }, objects: [title(C.background1)] });

const add = (master, sec, t, notes) => { const s = pres.addSlide({ masterName: master, sectionTitle: sec }); s.addText(t, { placeholder: "title" }); s.addNotes(notes); return s; };
let n = 0;
const text = (s, t, o) => s.addText(t, { isTextBox: true, margin: 0, fontSize: 18, color: C.text1, valign: "top", objectName: `Metin ${++n}`, ...o });
const card = (s, x, y, w, h, fill = C.background2) => s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: `Kart ${++n}` });
const stat = (s, x, y, w, big, small, color = C.accent4) => { text(s, big, { x, y, w, h: 0.95, fontSize: 48, bold: true, color, fontFace: "+mj-lt" }); text(s, small, { x, y: y + 1.0, w, h: 0.8, fontSize: 16, color: C.accent5 }); };
const chartBase = () => ({ showTitle: false, showLegend: true, legendPos: "b", legendFontSize: 14, legendFontFace: "+mn-lt", legendColor: C.text1,
  catAxisLabelFontSize: 13, valAxisLabelFontSize: 13, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelColor: C.accent5, valAxisLabelColor: C.accent5,
  valGridLine: { color: "E1E8E6", size: 0.75 }, catGridLine: { style: "none" }, showCatAxisTitle: true, showValAxisTitle: true, catAxisTitleFontSize: 13, valAxisTitleFontSize: 13,
  catAxisTitleFontFace: "+mn-lt", valAxisTitleFontFace: "+mn-lt", catAxisTitleColor: C.accent5, valAxisTitleColor: C.accent5, lineSize: 2.75 });

// 1
pres.addSection({ title: "Giriş" });
let s = add("KAPAK", "Giriş", "Panoramik röntgende diş segmentasyonu",
  "(30 sn) Merhaba, ben Ceren Azar. Projemde panoramik röntgenlerde dişleri arka plandan ayıran iki modeli karşılaştırdım. Sağdaki görüntü test kümesinden: yeşil alan modelin tahmini, beyaz çizgi gerçek maske.");
s.addText([{ text: "Sıfırdan U-Net mi, ImageNet ön eğitimi mi?", options: { breakLine: true, color: C.background1 } }, { text: "Ceren Azar, 231118026", options: { breakLine: true } }, { text: "YZM393 Yapay Sinir Ağları, Samsun Üniversitesi" }], { placeholder: "body" });
s.addImage({ path: path.join(FIG, "test/title.png"), x: 6.7, y: 1.95, w: 6.1, h: 3.04, altText: "Test röntgeninde Model A'nın tahmini (yeşil) ve gerçek maske (beyaz çizgi)", objectName: "Kapak görseli" });
text(s, "Test görüntüsü no 564, Dice 0,935. Röntgen: López vd. 2021, CC BY 4.0; maske eklenmiştir.", { x: 6.7, y: 5.1, w: 6.1, h: 0.3, fontSize: 12, color: C.accent6 });
// 2
s = add("ICERIK", "Giriş", "Soru: Az veride ön eğitim ne kazandırır?",
  "(1 dk) Tıbbi görüntüde alışkanlık, ImageNet'te eğitilmiş bir kodlayıcıyla başlamaktır. Bunun küçük bir diş veri setinde işe yarayıp yaramadığını sınadım. Model A sıfırdan yazılıp eğitildi. Model B'de kodlayıcı hazır ResNet-34, kod çözücü ise projede yazıldı. Kesikli oklar atlamalı bağlantılar: ince sınır bilgisini çıkışa taşırlar. İkinci sorum, kodlayıcının ne kadarının dondurulması gerektiği.");
s.addImage({ path: path.join(FIG, "models.png"), x: 0.6, y: 1.6, w: 8.6, h: 8.6 * 4.9 / 9.6, altText: "Model A ve Model B'nin kodlayıcı-kod çözücü yapısı", objectName: "Model şeması" });
card(s, 9.6, 1.6, 3.1, 2.05); stat(s, 9.85, 1.72, 2.7, "7,76 M", "parametre, Model A (sıfırdan)", C.accent1);
card(s, 9.6, 3.95, 3.1, 2.05); stat(s, 9.85, 4.07, 2.7, "24,35 M", "parametre, Model B (ResNet-34)", C.accent2);
text(s, "Kayıp fonksiyonu, ölçütler ve eğitim döngüsü projenin kendi kodu; hazır segmentasyon kütüphanesi yok.", { x: 0.6, y: 6.3, w: 12, h: 0.4, fontSize: 16, color: C.accent5 });
// 3
pres.addSection({ title: "Yöntem" });
s = add("ICERIK", "Yöntem", "Veri: 587 röntgen, tek merkez, gürültülü etiket",
  "(1 dk) 598 görüntüden etiketsiz 3'ünü ve 8 mükerreri çıkardım. Mükerrerler kalsaydı aynı röntgen hem eğitimde hem testte olabilirdi. Bu çiftler bir şey daha öğretti: aynı çekimin iki maskesi arasındaki Dice ortalama 0,91. Yani etiketin kendisi bu kadar oynuyor; modelin bunun çok üstüne çıkmasını beklememek gerekir.");
[["598", "ham görüntü"], ["587", "3 etiketsiz ve 8 mükerrer çıkınca"], ["411 / 88 / 88", "eğitim / doğrulama / test"]].forEach(([b, t], i) => {
  const x = [0.6, 4.35, 8.1][i], w = [3.1, 3.1, 4.6][i]; card(s, x, 1.7, w, 2.0); stat(s, x + 0.25, 1.8, w - 0.4, b, t);
  if (i < 2) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + w + 0.13, y: 2.55, w: 0.4, h: 0.3, fill: { color: C.accent6 }, line: { color: C.accent6 }, objectName: `Ok ${i + 1}` }); });
card(s, 0.6, 4.15, 12.1, 2.3, C.text2);
text(s, "0,91", { x: 0.95, y: 4.55, w: 3.2, h: 1.4, fontSize: 72, bold: true, color: C.accent3, fontFace: "+mj-lt", valign: "middle" });
text(s, [{ text: "Aynı çekimin iki maskesi arasındaki ortalama Dice", options: { bold: true, fontSize: 22, breakLine: true } }, { text: "Yedi mükerrer çiftten hesaplandı, aralık 0,89–0,92. Modelin çıkabileceği düzey için kaba bir tavan." }], { x: 4.3, y: 4.6, w: 8.0, h: 1.4, color: C.background1, valign: "middle" });
// 4
s = add("ICERIK", "Yöntem", "Protokol: test kümesi yalnızca bir kez açıldı",
  "(1 dk) Her yapılandırmayı üç tohumla eğittim, toplam 33 eğitim. En iyi epok, ablasyonun temel modeli ve teste girecek Model B hep doğrulama kümesinde seçildi. Test kümesi bütün eğitimler bitince bir kez açıldı; kod, ikinci kez çalışmayı reddediyor. Önceden planladığım tek istatistik testi A ile en iyi B arasındaki eşleştirilmiş Wilcoxon.");
[["33", "eğitim", "11 yapılandırma × 3 tohum. En fazla 100 epok, 15 epok iyileşme olmazsa erken durdurma."],
 ["88", "doğrulama görüntüsü", "Bütün seçimler burada: en iyi epok, ablasyonun temel modeli, teste girecek Model B."],
 ["1", "test değerlendirmesi", "33 eğitim bittikten sonra. Betik, eksik eğitim varsa ya da test yapıldıysa çalışmıyor."]].forEach(([b, h, t], i) => {
  const x = 0.6 + i * 4.1; card(s, x, 1.7, 3.9, 3.5);
  text(s, b, { x: x + 0.3, y: 1.85, w: 3.3, h: 0.95, fontSize: 54, bold: true, color: C.accent4, fontFace: "+mj-lt" });
  text(s, h, { x: x + 0.3, y: 2.9, w: 3.3, h: 0.4, fontSize: 20, bold: true }); text(s, t, { x: x + 0.3, y: 3.45, w: 3.3, h: 1.6, fontSize: 16, color: C.accent5 }); });
text(s, [{ text: "Ortak düzen: ", options: { bold: true } }, { text: "256×512 girdi, BCE + Dice kaybı, AdamW, kosinüs planı, 8'lik yığın, yalnızca eğitimde veri artırma." }], { x: 0.6, y: 5.65, w: 12.1, h: 0.8, fontSize: 18 });
// 5
pres.addSection({ title: "Bulgular" });
s = add("ICERIK", "Bulgular", "Sıfırdan U-Net çok az farkla önde",
  "(1 dk 15 sn) Ana sonuç: Model A testte 0,9075, Model B 0,9054. Fark istatistiksel olarak anlamlı, çünkü 88 görüntünün 60'ında A daha iyi. Ama büyüklüğü 0,002; etiketin kendi belirsizliğinin çok altında. Yani doğru okuma şu: üç kat büyük, ön eğitimli model küçük modeli geçemedi. Baştaki 0,88 hedefi karşılandı. Öğrenmesiz Otsu eşiklemesi 0,35'te kalıyor.");
card(s, 0.6, 1.7, 3.0, 2.1); stat(s, 0.85, 1.82, 2.6, "0,9075", "Model A, test Dice", C.accent1);
card(s, 3.9, 1.7, 3.0, 2.1); stat(s, 4.15, 1.82, 2.6, "0,9054", "Model B (ImageNet), test Dice", C.accent2);
text(s, [{ text: "Fark 0,0021", options: { bold: true, breakLine: true } }, { text: "%95 güven aralığı 0,0009–0,0032; Wilcoxon p = 0,0002", options: { breakLine: true } },
  { text: "A, 88 görüntünün 60'ında daha iyi", options: { bold: true, breakLine: true } }, { text: "Fark tutarlı, ama etiket belirsizliğinin çok altında", options: { breakLine: true } },
  { text: "0,88 hedefi karşılandı", options: { bold: true, breakLine: true } }, { text: "Öğrenmesiz Otsu eşiklemesi: 0,345" }], { x: 0.6, y: 4.1, w: 6.4, h: 2.6, fontSize: 18, paraSpaceAfter: 5 });
s.addImage({ path: path.join(FIG, "test/paired.png"), x: 7.5, y: 1.6, w: 5.2, h: 5.2, altText: "88 test görüntüsünde Model A ve Model B Dice değerleri; noktaların çoğu köşegenin altında", objectName: "Eşleştirilmiş grafik" });
// 6
s = add("ICERIK", "Bulgular", "Ön eğitimin asıl kazancı hız",
  "(1 dk) Ön eğitimin etkisini aynı mimarinin iki hâli gösteriyor. ImageNet ağırlıklarıyla başlayan model 0,90 doğrulama Dice'ına 3. epokta ulaşıyor. Sıfırdan U-Net'e 8–10, rastgele başlayan ResNet'e 13–15 epok gerekiyor. Son skora katkısı ise 0,003. 21. epoktaki mavi çukur, tek bir tohumun bir epokluk düşüşü.");
const ep = D.conv.d1_unet.map((_, i) => String(i + 1));
s.addChart(pres.charts.LINE, [{ name: "Model A (U-Net)", labels: ep, values: D.conv.d1_unet }, { name: "B, ImageNet", labels: ep, values: D.conv.d1_resunet_imagenet }, { name: "B, rastgele başlangıç", labels: ep, values: D.conv.d1_resunet_random }],
  { ...chartBase(), x: 0.5, y: 1.5, w: 8.2, h: 5.2, chartColors: [C.accent1, C.accent2, C.accent3], lineDataSymbol: "none", valAxisMinVal: 0.74, valAxisMaxVal: 0.94, valAxisMajorUnit: 0.04, valAxisLabelFormatCode: "0.00",
    catAxisTitle: "epok", valAxisTitle: "doğrulama Dice (3 tohum ort.)", catAxisLabelFrequency: 5, altText: "Epoklara göre doğrulama Dice eğrileri", objectName: "Yakınsama grafiği" });
text(s, "0,90 doğrulama Dice'ına ulaşılan epok", { x: 9.2, y: 1.7, w: 3.5, h: 0.7, fontSize: 18, bold: true });
[["3", "B, ImageNet", C.accent2], ["8–10", "Model A", C.accent1], ["13–15", "B, rastgele başlangıç", C.accent4]].forEach(([b, t, c], i) => {
  text(s, b, { x: 9.2, y: 2.55 + i * 1.15, w: 3.5, h: 0.65, fontSize: 36, bold: true, color: c, fontFace: "+mj-lt" }); text(s, t, { x: 9.2, y: 3.2 + i * 1.15, w: 3.5, h: 0.35, fontSize: 16, color: C.accent5 }); });
text(s, "Son test Dice'ına katkısı: +0,003", { x: 9.2, y: 6.15, w: 3.5, h: 0.5, fontSize: 16, bold: true });
// 7
s = add("ICERIK", "Bulgular", "Dondurma fark yaratmadı, veri artırma yarattı",
  "(1 dk) Kodlayıcının tamamını dondurmak da hiç dondurmamak da aynı sonucu verdi. Yani ImageNet filtreleri bu iş için olduğu gibi yeterli ve tam dondurmada yalnızca 3 milyon parametre eğitiliyor. Dice kaybını eklemenin testte ölçülebilir katkısı yok. Veri artırmanın katkısı küçük ama anlamlı. Buradaki p değerleri keşif amaçlı ve Holm yöntemiyle düzeltilmiş.");
const H = (t, a = "left") => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, align: a } });
const row = (cells, strong) => cells.map((t, i) => ({ text: t, options: { align: i < 1 ? "left" : "center", bold: strong, color: strong ? C.text1 : C.accent5, fill: { color: strong ? C.background2 : C.background1 } } }));
s.addTable([[H("Karşılaştırma"), H("Dice farkı", "center"), H("%95 güven aralığı", "center"), H("Düzeltilmiş p", "center")],
  row(["Kısmi dondurma − dondurma yok", "−0,0010", "−0,0025 … 0,0003", "0,60"]), row(["Tam dondurma − dondurma yok", "−0,0003", "−0,0014 … 0,0008", "0,60"]),
  row(["BCE + Dice − yalnızca BCE", "+0,0011", "−0,0001 … 0,0024", "0,60"]), row(["Veri artırma var − yok", "+0,0025", "0,0006 … 0,0049", "0,016"], true),
  row(["ImageNet − rastgele başlangıç", "+0,0032", "0,0014 … 0,0053", "0,012"], true)],
  { x: 0.6, y: 1.7, w: 12.1, colW: [4.9, 2.1, 3.0, 2.1], rowH: 0.56, fontSize: 18, border: { type: "solid", pt: 0.75, color: "D5E0DD" }, valign: "middle", objectName: "Ablasyon tablosu" });
text(s, [{ text: "Tam dondurma pratik bir seçenek: ", options: { bold: true } }, { text: "24,35 milyon parametrenin yalnızca 3,06 milyonu eğitiliyor, Dice aynı kalıyor." }], { x: 0.6, y: 5.45, w: 12.1, h: 0.5, fontSize: 18 });
text(s, "Koyu satırlarda fark anlamlı. Test kümesi, 88 görüntü, 3 tohum ortalaması. Wilcoxon, Holm düzeltmesi; keşif amaçlı.", { x: 0.6, y: 6.2, w: 11.4, h: 0.4, fontSize: 14, color: C.accent5 });
// 8
s = add("ICERIK", "Bulgular", "Verinin dörtte biri bile 0,90'a yaklaşıyor",
  "(1 dk) Eğitim verisini 411'den 103 görüntüye indirdim. Dice bir puandan az düştü. Ön eğitim en çok az veride işe yarar beklentisi vardı. Çeyrek veride iki model eşitlendi, yani eğilim beklentiyle uyumlu, ama B öne geçmedi. Eksenin dar olduğunu belirteyim: grafiğin tamamı 0,014'lük bir aralık.");
const lab = ["103 görüntü (%25)", "206 görüntü (%50)", "411 görüntü (%100)"], T = D.t;
s.addChart(pres.charts.LINE, [{ name: "Model A (U-Net)", labels: lab, values: [T.d5_unet_25, T.d5_unet_50, T.d1_unet] }, { name: "B, ImageNet", labels: lab, values: [T.d5_resunet_25, T.d5_resunet_50, T.d1_resunet_imagenet] }],
  { ...chartBase(), x: 0.5, y: 1.5, w: 8.2, h: 5.2, chartColors: [C.accent1, C.accent2], lineDataSymbol: "circle", lineDataSymbolSize: 10, valAxisMinVal: 0.896, valAxisMaxVal: 0.91, valAxisMajorUnit: 0.002, valAxisLabelFormatCode: "0.000",
    catAxisTitle: "eğitim verisi", valAxisTitle: "test Dice (3 tohum ort.)", altText: "Eğitim verisi miktarına göre test Dice", objectName: "Veri miktarı grafiği" });
stat(s, 9.2, 1.75, 3.5, "−0,008", "Model A'nın kaybı, veri 411'den 103'e inince", C.accent1);
stat(s, 9.2, 3.9, 3.5, "0,899", "Çeyrek veride iki modelin de Dice'ı", C.accent4);
text(s, "Eksen dar: grafiğin tamamı 0,014'lük bir aralığı gösteriyor.", { x: 9.2, y: 6.0, w: 3.5, h: 0.6, fontSize: 14, color: C.accent5 });
// 9
s = add("ICERIK", "Bulgular", "Aynı röntgenler iki modeli de zorluyor",
  "(1 dk 15 sn) En kötü beş görüntünün dördü iki modelde ortak. 511'de kontrast düşük, Model A silik bir dişi kaçırıyor. 443 ve 448'de kök uçları eksik. 495'te az diş var, bu yüzden küçük bir sınır kayması Dice'ı çok düşürüyor. Isı haritaları diş kavsinde toplanıyor: enerjinin A'da %66'sı, B'de %46'sı diş içinde; dişler görüntünün %14'ü. Bu iki oranı birbiriyle kıyaslamıyorum, çünkü B'nin haritası daha kaba.");
s.addImage({ path: path.join(FIG, "test/worst.png"), x: 0.6, y: 1.5, w: 8.9, h: 8.9 * 7.4 / 14, altText: "En düşük Dice'lı dört ortak test görüntüsü: tahminler ve Grad-CAM haritaları", objectName: "Hata örnekleri" });
text(s, [{ text: "511: ", options: { bold: true } }, { text: "düşük kontrast, silik diş kaçıyor", options: { breakLine: true } }, { text: "448, 443: ", options: { bold: true } }, { text: "kök uçları eksik", options: { breakLine: true } },
  { text: "495: ", options: { bold: true } }, { text: "az diş, küçük alan; sınır hatası pahalı" }], { x: 9.9, y: 1.7, w: 2.9, h: 2.2, fontSize: 16, paraSpaceAfter: 8 });
text(s, "Grad-CAM enerjisi diş içinde", { x: 9.9, y: 4.05, w: 2.9, h: 0.35, fontSize: 16, bold: true });
text(s, [{ text: "%66", options: { color: C.accent1 } }, { text: "   " }, { text: "%46", options: { color: C.accent2 } }], { x: 9.9, y: 4.45, w: 2.9, h: 0.65, fontSize: 34, bold: true, fontFace: "+mj-lt" });
text(s, "Model A ve B. Dişlerin alan payı %14.", { x: 9.9, y: 5.15, w: 2.9, h: 0.6, fontSize: 14, color: C.accent5 });
text(s, "Yeşil: tahmin, beyaz çizgi: gerçek maske. Röntgenler: López vd. 2021, CC BY 4.0; maske ve ısı haritası eklenmiştir.", { x: 0.6, y: 6.5, w: 11.4, h: 0.35, fontSize: 12, color: C.accent5 });
// 10
pres.addSection({ title: "Sonuç" });
s = add("KAPANIS", "Sonuç", "Bu veride küçük bir U-Net yeterli",
  "(1 dk) Özetle: ön eğitim bu veri setinde skoru değil hızı artırdı, dondurma düzeyi fark yaratmadı, veri miktarı beklediğimden az etkiledi. Sınırlılıklar: veri tek cihazdan, hasta kimliği yok ve hiperparametreleri modele göre ayrı ayrı aramadım. Sıradaki adım, başka bir cihazın görüntüleriyle sınamak ve etiketleyiciler arası uyumu ölçmek. Kodun ve raporun hazırlanmasında Claude Code kullandım, dökümü depoda. Teşekkür ederim, sorularınızı alabilirim.");
const col = (x, h, items) => { text(s, h, { x, y: 1.75, w: 5.7, h: 0.45, fontSize: 22, bold: true, color: C.accent3 });
  text(s, items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })), { x, y: 2.4, w: 5.7, h: 3.4, fontSize: 18, color: C.background1, paraSpaceAfter: 12 }); };
col(0.6, "Bulgular", ["Ön eğitim, sıfırdan eğitilen küçük modeli geçemedi (0,9054'e karşı 0,9075).", "Kazancı hız: 0,90 Dice'a 3. epokta ulaşıyor.", "Kodlayıcı tamamen dondurulabilir, sonuç değişmiyor.", "Etiket gürültüsü skoru sınırlıyor olabilir."]);
col(7.0, "Sınırlılıklar ve sonraki adım", ["Tek merkez, tek cihaz; hasta kimliği yok.", "Hiperparametreler modele göre ayrı ayrı aranmadı.", "Sırada: başka cihazın görüntüleriyle sınama.", "Etiketleyiciler arası uyumu daha çok çiftle ölçme."]);
text(s, "github.com/cerenazar/dental-panoramic-seg   |   Kod ve metinde Claude Code kullanıldı, döküm: AI_USAGE.md", { x: 0.6, y: 6.6, w: 12.1, h: 0.35, fontSize: 14, color: C.accent6 });

pres.writeFile({ fileName: OUT }).then(() => applyTheme(OUT, THEME)).then(() => console.log("saved", OUT));
