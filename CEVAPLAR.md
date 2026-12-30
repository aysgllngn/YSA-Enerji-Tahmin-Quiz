# Değerlendirme Sorularının Cevapları

**1. Bu problem neden bir regresyon problemidir?**
Çünkü modelin tahmin ettiği şey bir sınıflandırma (örneğin "kedi" veya "köpek") değil, sürekli bir sayıdır yani regresyondur: günlük enerji tüketimi (örneğin 14,69 kWh).

**2. MSE ve MAE arasındaki fark nedir?**
MSE hataların karesinin, MAE ise hataların mutlak değerinin ortalamasını alır. Hatalar 1 ve 5 kWh ise MAE = (1 + 5) / 2 = 3, MSE = (1 + 25) / 2 = 13 olur. MAE'nin birimi kWh, MSE'nin birimi kWh² olduğu için MAE'yi yorumlamak daha kolaydır.

**3. Hangisi büyük tahmin hatalarına karşı daha duyarlıdır?**
MSE. Hatanın karesini aldığı için büyük hataları çok daha fazla cezalandırır. Hata 2 katına çıkınca MSE'ye etkisi 4 katına, MAE'ye etkisi 2 katına çıkar.

**4. Optimizer ve kayıp fonksiyonu arasındaki fark nedir?**
Kayıp fonksiyonu modelin ne kadar yanıldığını ölçer. Optimizer (burada Adam) bu hatayı azaltmak için ağırlıkları günceller. Yani biri hatayı ölçer, diğeri düzeltir.

**5. Modeli kaydetmenin ve yeniden yüklemenin avantajları nelerdir?**
Her seferinde yeniden eğitmek gerekmez, zaman kazanılır. Aynı model başka bir bilgisayarda veya uygulamada kullanılabilir ve aynı sonuçlar elde edilir. Ölçekleyici de kaydedilmelidir, çünkü yeni veriler modele eğitimdekiyle aynı ölçekte verilmelidir.
