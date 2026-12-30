"""
Kaydedilen modeli yükler ve EĞİTİM YAPMADAN 3 ev için tahmin üretir.
Önce enerji_tahmin.py çalıştırılmış olmalıdır.
Çalıştırmak için:  python tahmin.py
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import joblib
import pandas as pd
import tensorflow as tf

model = tf.keras.models.load_model("enerji_tahmin_modeli.keras")
olcekleyici = joblib.load("olcekleyici.pkl")

senaryolar = pd.DataFrame(
    {
        "ortam_sicakligi": [22.0, 35.0, 0.0],
        "kisi_sayisi": [1, 4, 6],
        "aktif_cihaz_sayisi": [4, 10, 18],
        "ort_kullanim_suresi": [3.0, 6.0, 10.0],
    },
    index=["Tek kişilik ev, ılık gün", "4 kişilik aile, sıcak yaz günü",
           "Kalabalık ev, soğuk kış günü"],
)

# Yeni veriye de eğitimdeki ölçekleme uygulanmalı
tahminler = model.predict(olcekleyici.transform(senaryolar), verbose=0).ravel()

for ad, kwh in zip(senaryolar.index, tahminler):
    print(f"{ad}: {kwh:.2f} kWh/gün")
