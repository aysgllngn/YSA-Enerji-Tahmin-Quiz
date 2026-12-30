# Akıllı Ev Enerji Tüketimi Tahmin Sistemi

Ayşegül Birangan

Kod yapay zeka yardımıyla hazırlandı. Senaryoları ve soru cevaplarında şahsi katkılarım bulunmaktadır.

## Projenin amacı

Ortam sıcaklığı, evdeki kişi sayısı, aktif cihaz sayısı ve ortalama cihaz kullanım süresine bakarak bir evin günlük enerji tüketimini (kWh) tahmin eden bir yapay sinir ağı (YSA) geliştirmek.

## Dosyalar

| Dosya | Ne işe yarar? |
|---|---|
| `enerji_tahmin.py` | Veriyi üretir, iki modeli eğitir, karşılaştırır, iyi olanı kaydeder |
| `tahmin.py` | Kaydedilen modeli yükler, eğitim yapmadan 3 ev için tahmin üretir |
| `enerji_veri_seti.csv` | 2000 satırlık sentetik veri seti |
| `enerji_tahmin_modeli.keras` | Kaydedilen başarılı model |
| `olcekleyici.pkl` | Kaydedilen ölçeklendirme nesnesi (StandardScaler) |
| `model_karsilastirma.csv` | İki modelin test sonuçları |
| `grafikler/` | Performans grafikleri |
| `CEVAPLAR.md` | Değerlendirme sorularının cevapları |

## Nasıl çalıştırılır?

```bash
pip install -r requirements.txt
python enerji_tahmin.py
python tahmin.py
```

## Veri seti

Veriler gerçek ölçüm değildir, şu formülle üretilmiştir:

`enerji = 2 + 0.8 × kişi + 0.10 × cihaz × süre + 0.25 × |sıcaklık − 22| + rastgele sapma`

Hava 22 °C'den uzaklaştıkça ısıtma veya soğutma arttığı için tüketim yükselir. Rastgele sapmanın standart sapması 0,8 kWh'tir.

Veri %80 eğitim (1600 satır) ve %20 test (400 satır) olarak ayrılmıştır. Ölçekleyici yalnızca eğitim verisinden öğrenmiştir.

## Model mimarisi

| Katman | Nöron | Aktivasyon | Parametre |
|---|---|---|---|
| Giriş | 4 özellik | - | 0 |
| Gizli 1 | 64 | ReLU | 320 |
| Gizli 2 | 32 | ReLU | 2080 |
| Gizli 3 | 16 | ReLU | 528 |
| Çıkış | 1 | Linear | 17 |
| **Toplam** | | | **2945** |

Çıkışta linear kullanılmıştır, çünkü tahmin edilen değer 0-1 arasına sıkışmayan sürekli bir sayıdır.

## Kayıp fonksiyonları ve eğitim

Aynı mimari, aynı veri bölümleri ve aynı başlangıç ağırlıklarıyla iki model eğitilmiştir:

1. Mean Squared Error (MSE)
2. Mean Absolute Error (MAE)

Ortak ayarlar: Adam, öğrenme oranı 0.001, 20 epoch, batch size 32, validation split 0.20.

## Model karşılaştırma sonuçları

Aynı test verisi üzerinde:

| Model | MSE | MAE | RMSE | R² |
|---|---|---|---|---|
| MSE ile eğitilen | 1.2133 | 0.8765 | 1.1015 | 0.9598 |
| **MAE ile eğitilen** | **0.8988** | **0.7698** | **0.9480** | **0.9702** |

**Sonuç:** MAE ile eğitilen model dört ölçütün hepsinde daha başarılıdır. Tahminleri ortalama 0,77 kWh sapmaktadır. Bu, MAE'nin her zaman daha iyi olduğu anlamına gelmez: MSE modelinin kaybı 20. epoch'ta hâlâ düşüyordu, daha uzun eğitimde fark değişebilir.

![Kayıp grafikleri](grafikler/kayip_grafikleri.png)

![Gerçek ve tahmin](grafikler/gercek_vs_tahmin.png)

## Örnek tahminler

| Ev | Sıcaklık | Kişi | Cihaz | Süre | Tahmin |
|---|---|---|---|---|---|
| Tek kişilik ev, ılık gün | 22 °C | 1 | 4 | 3 saat | 5.41 kWh |
| 4 kişilik aile, sıcak yaz günü | 35 °C | 4 | 10 | 6 saat | 14.69 kWh |
| Kalabalık ev, soğuk kış günü | 0 °C | 6 | 18 | 10 saat | 29.72 kWh |

Eğitim başka bir bilgisayarda tekrarlanırsa sonuçlar küçük farklar gösterebilir.
