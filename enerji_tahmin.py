"""
Akıllı Ev Enerji Tüketimi Tahmin Sistemi - Yapay Sinir Ağı (YSA)

Bu dosya: veri üretir -> hazırlar -> 2 model eğitir (MSE ve MAE)
          -> karşılaştırır -> iyi olan modeli kaydeder.
Çalıştırmak için:  python enerji_tahmin.py
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # gereksiz uyarı yazılarını gizler

import joblib
import matplotlib
matplotlib.use("Agg")  # grafikleri pencere açmadan dosyaya kaydeder
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers

SEED = 42  # rastgeleliği sabitler: her çalıştırmada aynı/çok yakın sonuç
tf.keras.utils.set_random_seed(SEED)
os.makedirs("grafikler", exist_ok=True)

# ---------------------------------------------------------------
# ADIM 1 - SENTETİK VERİ SETİ (Bölüm 2)
# ---------------------------------------------------------------
N = 2000  # satır sayısı (ödev en az 500 istiyor)
rng = np.random.default_rng(SEED)

sicaklik = rng.uniform(-5, 40, N).round(1)
kisi = rng.integers(1, 7, N)       # 1-6 kişi
cihaz = rng.integers(2, 21, N)     # 2-20 cihaz
sure = rng.uniform(1, 12, N).round(1)

# Enerji = sabit tüketim + kişi etkisi + cihaz x süre etkisi
#          + ısıtma/soğutma (22 dereceden uzaklaştıkça artar) + küçük sapma
enerji = (
    2.0
    + 0.8 * kisi
    + 0.10 * cihaz * sure
    + 0.25 * np.abs(sicaklik - 22)
    + rng.normal(0, 0.8, N)
)
enerji = np.clip(enerji, 0.5, None).round(2)  # tüketim negatif olamaz

pd.DataFrame({
    "ortam_sicakligi": sicaklik,
    "kisi_sayisi": kisi,
    "aktif_cihaz_sayisi": cihaz,
    "ort_kullanim_suresi": sure,
    "enerji_tuketimi_kwh": enerji,
}).to_csv("enerji_veri_seti.csv", index=False)

# ---------------------------------------------------------------
# ADIM 2 - VERİ ÖN İŞLEME (Bölüm 3)
# ---------------------------------------------------------------
df = pd.read_csv("enerji_veri_seti.csv")
print("Veri boyutu:", df.shape)
print(df.head(), "\n")
print("Eksik veri sayıları:\n", df.isnull().sum(), "\n")

# X = bağımsız değişkenler (girdiler), y = bağımlı değişken (tahmin edilecek)
X = df.drop(columns="enerji_tuketimi_kwh")
y = df["enerji_tuketimi_kwh"].to_numpy()

X_egitim, X_test, y_egitim, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED
)

# Ölçekleyici SADECE eğitim verisinden öğrenir (fit), teste yalnızca uygulanır.
olcekleyici = StandardScaler()
X_egitim_o = olcekleyici.fit_transform(X_egitim)
X_test_o = olcekleyici.transform(X_test)
print("Eğitim:", X_egitim_o.shape, " Test:", X_test_o.shape, "\n")


# ---------------------------------------------------------------
# ADIM 3 - YSA MİMARİSİ (Bölüm 4)
# ---------------------------------------------------------------
def model_olustur():
    return tf.keras.Sequential([
        layers.Input(shape=(4,)),              # 4 özellik
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="linear"),  # regresyon: serbest sayı çıkışı
    ])


model_mse = model_olustur()
model_mae = model_olustur()
model_mae.set_weights(model_mse.get_weights())  # aynı başlangıç ağırlıkları
model_mse.summary()
print("Toplam parametre sayısı:", model_mse.count_params(), "\n")


# ---------------------------------------------------------------
# ADIM 4 - EĞİTİM (Bölüm 5)
# ---------------------------------------------------------------
def egit(model, kayip):
    tf.keras.utils.set_random_seed(SEED)  # iki modelde de aynı karıştırma sırası
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=kayip,
        metrics=["mse", "mae"],
    )
    return model.fit(
        X_egitim_o, y_egitim,
        epochs=20, batch_size=32, validation_split=0.20, verbose=2,
    )


print("=== Model 1: MSE ile eğitim ===")
gecmis_mse = egit(model_mse, "mean_squared_error")
print("\n=== Model 2: MAE ile eğitim ===")
gecmis_mae = egit(model_mae, "mean_absolute_error")


# ---------------------------------------------------------------
# ADIM 5 - DEĞERLENDİRME (Bölüm 6)
# ---------------------------------------------------------------
def metrikler(tahmin):
    mse = mean_squared_error(y_test, tahmin)
    return {
        "MSE": mse,
        "MAE": mean_absolute_error(y_test, tahmin),
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_test, tahmin),
    }


tahmin_mse = model_mse.predict(X_test_o, verbose=0).ravel()
tahmin_mae = model_mae.predict(X_test_o, verbose=0).ravel()

sonuc = pd.DataFrame({
    "MSE ile eğitilen": metrikler(tahmin_mse),
    "MAE ile eğitilen": metrikler(tahmin_mae),
}).T
print("\nTest sonuçları (MSE, MAE, RMSE küçük; R2 büyük olan iyidir):")
print(sonuc.round(4), "\n")
sonuc.round(4).to_csv("model_karsilastirma.csv", index_label="model")

# --- Grafikler ---
MAVI, TURUNCU, GRI = "#257de0", "#f47230", "#52514e"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e5e1", "axes.axisbelow": True,
})

# Grafik 1: eğitim ve doğrulama kaybı
fig, eksenler = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, gecmis, ad, birim in [
    (eksenler[0], gecmis_mse, "MSE", "kWh²"),
    (eksenler[1], gecmis_mae, "MAE", "kWh"),
]:
    epoklar = range(1, 21)
    ax.plot(epoklar, gecmis.history["loss"], color=MAVI, lw=2, label="Eğitim kaybı")
    ax.plot(epoklar, gecmis.history["val_loss"], color=TURUNCU, lw=2, ls="--",
            label="Doğrulama kaybı")
    ax.set_title(f"{ad} ile eğitilen model")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"Kayıp ({ad}, {birim}, log ölçek)")
    ax.set_yscale("log")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("grafikler/kayip_grafikleri.png", dpi=150)

# Grafik 2: gerçek ve tahmin karşılaştırması
fig, eksenler = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)
sinir = [0, max(y_test.max(), tahmin_mse.max(), tahmin_mae.max()) + 1]
for ax, tahmin, ad in [
    (eksenler[0], tahmin_mse, "MSE ile eğitilen"),
    (eksenler[1], tahmin_mae, "MAE ile eğitilen"),
]:
    ax.scatter(y_test, tahmin, s=28, color=MAVI, alpha=0.6, edgecolor="white",
               linewidth=0.5, label="Test evleri")
    ax.plot(sinir, sinir, color=GRI, lw=1.5, ls="--", label="Kusursuz tahmin")
    ax.set_title(f"{ad} model (R² = {sonuc.loc[ad, 'R2']:.3f})")
    ax.set_xlabel("Gerçek tüketim (kWh)")
    ax.set_ylabel("Tahmin edilen tüketim (kWh)")
    ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig("grafikler/gercek_vs_tahmin.png", dpi=150)

# ---------------------------------------------------------------
# ADIM 6 - İYİ MODELİ KAYDETME (Bölüm 7)
# ---------------------------------------------------------------
# Ortak ölçüt: test RMSE değeri küçük olan model seçilir.
en_iyi_ad = sonuc["RMSE"].idxmin()
en_iyi = model_mse if en_iyi_ad.startswith("MSE") else model_mae
en_iyi.save("enerji_tahmin_modeli.keras")
joblib.dump(olcekleyici, "olcekleyici.pkl")
print("Daha başarılı model:", en_iyi_ad)
print("Kaydedildi: enerji_tahmin_modeli.keras ve olcekleyici.pkl")
