#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Perbandingan LSTM, XGBoost, dan SARIMA untuk prediksi harga beras
Target : rata-rata bulanan harga beras (Rp/kg) SETIAP provinsi (34 seri terpisah)
Data   : Harga_Pangan_Gabungan.xlsx, sheet 'Harga_Pangan_Asli' (data harian hari kerja)

Tahapan (argumen --stage):
  eda     : audit bulanan + Gambar 1-3 + tabel deskriptif  (butuh pandas, numpy, scipy, matplotlib)
  models  : tuning + prediksi SARIMA, XGBoost, LSTM, baseline naif (butuh statsmodels, xgboost, tensorflow)
  report  : metrik, tabel, Gambar 4-6 dari hasil 'models'
  all     : ketiganya berurutan

Contoh (Google Colab):
  !pip install statsmodels xgboost tensorflow openpyxl
  !python analisis_beras.py --data Harga_Pangan_Gabungan.xlsx --out hasil --stage all
Uji cepat : tambahkan  --provinces "Jawa Tengah" "DKI Jakarta"

Protokol evaluasi (sama untuk semua model):
  * Split kronologis 80/20 pada 96 bulan: 77 bulan latih (2018-01..2024-05), 19 bulan uji (2024-06..2025-12).
  * Validasi untuk tuning = 12 bulan terakhir DALAM data latih. Data uji tidak dipakai untuk tuning/seleksi.
  * Evaluasi = one-step-ahead (1 bulan ke depan) pada 19 bulan uji: setiap prediksi memakai nilai AKTUAL
    sampai bulan sebelumnya. Parameter model dibekukan setelah pelatihan (tanpa refit di periode uji).
  * Semua metrik dihitung pada skala Rp/kg asli.
"""
import argparse, itertools, json, os, sys, warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# ----------------------------------------------------------------- konfigurasi
SHEET = "Harga_Pangan_Asli"
SPLIT = 0.8          # proporsi latih (kronologis)
VAL_LEN = 12         # panjang validasi di dalam data latih (bulan)
S = 12               # periode musiman kandidat untuk SARIMA (data bulanan)
SEED = 42
N_SEEDS_TUNE = 1     # jumlah seed LSTM saat tuning
N_SEEDS_FINAL = 3    # jumlah seed LSTM pada model akhir (prediksi dirata-rata)
MODELS = ["LSTM", "XGBoost", "SARIMA", "Naive"]
COL = {"Actual": "black", "LSTM": "#d62728", "XGBoost": "#2ca02c", "SARIMA": "#1f77b4", "Naive": "#7f7f7f"}
FIG_PROVS = ["Jawa Tengah", "DKI Jakarta", "Kalimantan Tengah"]   # panel Gambar 4 (selain rata-rata nasional)

plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "figure.dpi": 150, "savefig.dpi": 300,
                     "axes.grid": True, "grid.alpha": 0.3})


# ----------------------------------------------------------------- data
def load_monthly(path):
    w = pd.read_excel(path, sheet_name=SHEET)
    w["Tanggal"] = pd.to_datetime(w["Tanggal"])
    w = w.sort_values("Tanggal").set_index("Tanggal")
    w = w[~w.index.duplicated(keep="first")]
    raw = w.resample("MS").mean()                  # NaN bila bulan tanpa observasi sama sekali
    n_obs = w.resample("MS").count()
    empty_months = raw.index[raw.isna().all(axis=1)]
    monthly = raw.interpolate(method="time", limit_area="inside")   # hanya mengisi bulan kosong (Des 2019)
    return monthly, raw, n_obs, empty_months


def split_idx(n):
    n_train = int(round(n * SPLIT))
    return n_train, VAL_LEN


def metrics(a, p):
    a, p = np.asarray(a, float), np.asarray(p, float)
    e = p - a
    return {"MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)),
            "MAPE": np.mean(np.abs(e / a)) * 100, "WAPE": np.sum(np.abs(e)) / np.sum(np.abs(a)) * 100}


def acf(x, nlags):
    x = np.asarray(x, float); x = x - x.mean(); den = (x ** 2).sum()
    return np.array([(x[k:] * x[:len(x) - k]).sum() / den for k in range(1, nlags + 1)])


# ----------------------------------------------------------------- EDA
def stage_eda(args):
    os.makedirs(args.out, exist_ok=True)
    m, raw, n_obs, empty = load_monthly(args.data)
    n_train, _ = split_idx(len(m))
    nat = m.mean(axis=1)
    split_date = m.index[n_train]

    audit = {"bulan_total": len(m), "n_provinsi": m.shape[1], "awal": str(m.index[0].date()),
             "akhir": str(m.index[-1].date()), "bulan_kosong_semua_provinsi": [d.strftime("%Y-%m") for d in empty],
             "min_obs_harian_per_bulan_provinsi": int(n_obs[n_obs > 0].min().min()),
             "n_latih": n_train, "n_uji": len(m) - n_train,
             "akhir_latih": str(m.index[n_train - 1].date()), "awal_uji": str(split_date.date())}
    json.dump(audit, open(os.path.join(args.out, "audit_bulanan.json"), "w"), indent=2, ensure_ascii=False)
    print(json.dumps(audit, indent=2, ensure_ascii=False))

    # tabel deskriptif
    pooled = m.stack().describe().to_frame("Rp/kg (rata-rata bulanan, seluruh provinsi)").T
    pooled.to_csv(os.path.join(args.out, "tabel_deskriptif_pooled.csv"))
    m.describe().T.to_csv(os.path.join(args.out, "tabel_deskriptif_per_provinsi.csv"))
    nat.groupby(nat.index.year).agg(["mean", "min", "max"]).to_csv(os.path.join(args.out, "tabel_rata_nasional_per_tahun.csv"))

    # Gambar 1: tren
    fig, ax = plt.subplots(figsize=(7.1, 2.8))
    for c in m.columns:
        ax.plot(m.index, m[c], color="0.75", lw=0.5)
    ax.plot(nat.index, nat.values, color="#d62728", lw=1.6, label="Rata-rata 34 provinsi")
    ax.axvline(split_date, color="k", ls="--", lw=0.8, label="Awal data uji")
    ax.plot([], [], color="0.7", lw=0.8, label="Provinsi (34 seri)")
    ax.set_xlabel("Bulan"); ax.set_ylabel("Harga beras (Rp/kg)")
    ax.legend(loc="upper left", ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "gambar1_tren.png")); plt.close(fig)

    # Gambar 2: distribusi (latih vs uji)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    tr_vals = m.iloc[:n_train].values.ravel(); te_vals = m.iloc[n_train:].values.ravel()
    bins = np.linspace(m.values.min(), m.values.max(), 30)
    ax.hist(tr_vals, bins=bins, alpha=0.65, label="Latih", color="#1f77b4")
    ax.hist(te_vals, bins=bins, alpha=0.65, label="Uji", color="#ff7f0e")
    ax.set_xlabel("Harga beras (Rp/kg)"); ax.set_ylabel("Frekuensi (provinsi-bulan)"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "gambar2_distribusi.png")); plt.close(fig)

    # Gambar 3: ACF selisih pertama + profil bulanan terdetrend (data LATIH saja)
    tr = m.iloc[:n_train]
    A = np.vstack([acf(np.diff(tr[c].values), 24) for c in tr.columns])
    lags = np.arange(1, 25)
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.5))
    axs[0].bar(lags, A.mean(axis=0), color="#1f77b4", width=0.7, label="Rata-rata 34 provinsi")
    axs[0].fill_between(lags, A.min(axis=0), A.max(axis=0), color="0.8", alpha=0.6, label="Rentang min-maks")
    ci = 1.96 / np.sqrt(n_train - 1)
    axs[0].axhline(ci, color="r", ls="--", lw=0.7); axs[0].axhline(-ci, color="r", ls="--", lw=0.7)
    axs[0].set_xlabel("Lag (bulan)"); axs[0].set_ylabel("ACF selisih pertama"); axs[0].legend(loc="upper right")
    axs[0].set_title("(a) ACF selisih pertama (data latih)")
    detr = tr - tr.rolling(12, center=True).mean()
    prof = detr.groupby(detr.index.month).mean()
    axs[1].errorbar(prof.index, prof.mean(axis=1), yerr=prof.std(axis=1), fmt="o-", color="#d62728", capsize=2, lw=1)
    axs[1].axhline(0, color="k", lw=0.6)
    axs[1].set_xlabel("Bulan"); axs[1].set_ylabel("Deviasi dari tren 12-bulan (Rp/kg)")
    axs[1].set_xticks(range(1, 13)); axs[1].set_title("(b) Profil bulanan terdetrend")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "gambar3_pola_temporal.png")); plt.close(fig)
    np.savetxt(os.path.join(args.out, "acf_selisih_rata2.csv"), np.c_[lags, A.mean(axis=0)], delimiter=",", header="lag,acf_mean")
    print("EDA selesai ->", args.out)


# ----------------------------------------------------------------- SARIMA
def sarima_forecast(y, n_train, n_val):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.stats.diagnostic import acorr_ljungbox
    p_adf = adfuller(y[:n_train], autolag="AIC")[1]
    d = 1 if p_adf > 0.05 else 0
    sub_n = n_train - n_val
    best = None
    for p, q, P, Q, D in itertools.product((0, 1, 2), (0, 1, 2), (0, 1), (0, 1), (0, 1)):
        order, sorder = (p, d, q), (P, D, Q, S)
        trend = "c" if (d + D) == 0 else None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = SARIMAX(y[:sub_n], order=order, seasonal_order=sorder, trend=trend,
                              enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=200)
                pv = np.asarray(res.apply(y[:n_train], refit=False)
                                .get_prediction(start=sub_n, end=n_train - 1, dynamic=False).predicted_mean)
            mae = float(np.mean(np.abs(y[sub_n:n_train] - pv)))
            if np.isfinite(mae) and (best is None or mae < best["val_mae"]):
                best = {"order": order, "seasonal_order": sorder, "trend": trend, "val_mae": mae, "aic_sub": float(res.aic)}
        except Exception:
            continue
    if best is None:
        raise RuntimeError("SARIMA: tidak ada kandidat yang konvergen")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(y[:n_train], order=best["order"], seasonal_order=best["seasonal_order"], trend=best["trend"],
                      enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=500)
        pt = np.asarray(res.apply(y, refit=False).get_prediction(start=n_train, end=len(y) - 1, dynamic=False).predicted_mean)
        lb = float(acorr_ljungbox(np.asarray(res.resid)[S + 1:], lags=[10], return_df=True)["lb_pvalue"].iloc[0])
    best.update({"adf_p_level_train": float(p_adf), "d": d, "ljung_box_p_lag10": lb,
                 "seasonal_terms_used": bool(best["seasonal_order"][:3] != (0, 0, 0)), "aic_final": float(res.aic)})
    return pt, best


# ----------------------------------------------------------------- XGBoost
def xgb_frame(y, dates, L):
    s = pd.Series(y, index=dates)
    d = s.diff()                                     # d_t = y_t - y_{t-1}
    X = pd.DataFrame(index=dates)
    for k in range(1, L + 1):
        X[f"d_lag{k}"] = d.shift(k)                  # hanya informasi sampai t-1
    for w in (3, 6):
        X[f"d_rm{w}"] = d.shift(1).rolling(w).mean() # rolling mean selisih, berakhir di t-1
    X["m_sin"] = np.sin(2 * np.pi * dates.month / 12)
    X["m_cos"] = np.cos(2 * np.pi * dates.month / 12)
    return X, d


def xgb_forecast(y, dates, n_train, n_val, seed=SEED):
    import xgboost as xgb
    sub_n = n_train - n_val
    best = None
    for L, ne, md, lr in itertools.product((3, 6, 12), (100, 300), (2, 3), (0.05, 0.1)):
        X, d = xgb_frame(y, dates, L)
        idx = np.where((X.notna().all(axis=1) & d.notna()).values)[0]
        tr, va = idx[idx < sub_n], idx[(idx >= sub_n) & (idx < n_train)]
        if len(tr) < 20 or len(va) != n_val:
            continue
        m = xgb.XGBRegressor(n_estimators=ne, max_depth=md, learning_rate=lr, subsample=0.8, colsample_bytree=0.8,
                             random_state=seed, n_jobs=1, tree_method="hist")
        m.fit(X.values[tr], d.values[tr])
        pv = y[va - 1] + m.predict(X.values[va])
        mae = float(np.mean(np.abs(y[va] - pv)))
        if best is None or mae < best["val_mae"]:
            best = {"lags": L, "n_estimators": ne, "max_depth": md, "learning_rate": lr, "val_mae": mae}
    X, d = xgb_frame(y, dates, best["lags"])
    idx = np.where((X.notna().all(axis=1) & d.notna()).values)[0]
    tr, te = idx[idx < n_train], np.arange(n_train, len(y))
    m = xgb.XGBRegressor(n_estimators=best["n_estimators"], max_depth=best["max_depth"], learning_rate=best["learning_rate"],
                         subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=1, tree_method="hist")
    m.fit(X.values[tr], d.values[tr])
    pt = y[te - 1] + m.predict(X.values[te])         # one-step-ahead: y_{t-1} aktual + selisih prediksi
    return pt, best


# ----------------------------------------------------------------- LSTM
def lstm_forecast(y, n_train, n_val):
    import tensorflow as tf
    from sklearn.preprocessing import StandardScaler
    d = np.diff(y, prepend=np.nan)                   # d[t] = y[t]-y[t-1]; d[0] = NaN
    sub_n = n_train - n_val

    def windows(ds, L, tidx):
        return np.stack([ds[t - L:t] for t in tidx])[..., None], ds[tidx]

    def build(L, units, lr, dropout=0.1):
        m = tf.keras.Sequential([tf.keras.layers.Input((L, 1)), tf.keras.layers.LSTM(units),
                                 tf.keras.layers.Dropout(dropout), tf.keras.layers.Dense(1)])
        m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mse")
        return m

    def run(L, units, lr, fit_end, pred_idx, seed, epochs=None, val_idx=None):
        sc = StandardScaler().fit(d[1:fit_end].reshape(-1, 1))      # scaler HANYA dari data latih
        ds = np.full_like(d, np.nan); ds[1:] = sc.transform(d[1:].reshape(-1, 1)).ravel()
        tr_idx = np.arange(L + 1, fit_end)
        Xtr, ytr = windows(ds, L, tr_idx)
        tf.keras.utils.set_random_seed(seed)
        model = build(L, units, lr)
        best_epoch = epochs
        if val_idx is not None:
            Xv, yv = windows(ds, L, val_idx)
            es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True)
            h = model.fit(Xtr, ytr, validation_data=(Xv, yv), epochs=300, batch_size=8, verbose=0, callbacks=[es])
            best_epoch = int(np.argmin(h.history["val_loss"]) + 1)
        else:
            model.fit(Xtr, ytr, epochs=epochs, batch_size=8, verbose=0)
        Xp, _ = windows(ds, L, pred_idx)
        dhat = sc.inverse_transform(model.predict(Xp, verbose=0)).ravel()
        return y[pred_idx - 1] + dhat, best_epoch

    best = None
    va = np.arange(sub_n, n_train)
    for L, units, lr in itertools.product((3, 6), (16, 32), (1e-3, 1e-2)):
        preds, eps = [], []
        for s_ in range(N_SEEDS_TUNE):
            p_, e_ = run(L, units, lr, sub_n, va, SEED + s_, val_idx=va)
            preds.append(p_); eps.append(e_)
        mae = float(np.mean(np.abs(y[va] - np.mean(preds, axis=0))))
        if best is None or mae < best["val_mae"]:
            best = {"window": L, "units": units, "learning_rate": lr, "val_mae": mae,
                    "epochs_final": int(max(20, np.median(eps))), "dropout": 0.1, "batch_size": 8, "optimizer": "Adam"}
    te = np.arange(n_train, len(y))
    pts = [run(best["window"], best["units"], best["learning_rate"], n_train, te, SEED + s_, epochs=best["epochs_final"])[0]
           for s_ in range(N_SEEDS_FINAL)]
    return np.mean(pts, axis=0), best


# ----------------------------------------------------------------- jalankan model
def stage_models(args):
    os.makedirs(os.path.join(args.out, "cache"), exist_ok=True)
    m, *_ = load_monthly(args.data)
    n_train, n_val = split_idx(len(m))
    provs = args.provinces or list(m.columns)
    for i, prov in enumerate(provs, 1):
        f = os.path.join(args.out, "cache", prov.replace(" ", "_") + ".json")
        if os.path.exists(f):
            print(f"[{i}/{len(provs)}] {prov}: cache ada, dilewati"); continue
        print(f"[{i}/{len(provs)}] {prov} ...", flush=True)
        y, dates = m[prov].values.astype(float), m.index
        te = np.arange(n_train, len(y))
        out = {"province": prov, "dates": [str(d.date()) for d in dates[te]], "actual": y[te].tolist(),
               "pred": {"Naive": y[te - 1].tolist()}, "cfg": {}}
        out["pred"]["SARIMA"], out["cfg"]["SARIMA"] = [np.asarray(v).tolist() if k == 0 else v for k, v in enumerate(sarima_forecast(y, n_train, n_val))]
        out["pred"]["XGBoost"], out["cfg"]["XGBoost"] = [np.asarray(v).tolist() if k == 0 else v for k, v in enumerate(xgb_forecast(y, dates, n_train, n_val))]
        out["pred"]["LSTM"], out["cfg"]["LSTM"] = [np.asarray(v).tolist() if k == 0 else v for k, v in enumerate(lstm_forecast(y, n_train, n_val))]
        json.dump(out, open(f, "w"), ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# ----------------------------------------------------------------- laporan
def stage_report(args):
    m, *_ = load_monthly(args.data)
    n_train, _ = split_idx(len(m))
    cdir = os.path.join(args.out, "cache")
    files = sorted(f for f in os.listdir(cdir) if f.endswith(".json"))
    R = [json.load(open(os.path.join(cdir, f))) for f in files]
    print("provinsi tersedia:", len(R))

    rows, long = [], []
    for r in R:
        a = np.array(r["actual"])
        for mod in MODELS:
            p = np.array(r["pred"][mod]); mt = metrics(a, p)
            rows.append({"Provinsi": r["province"], "Model": mod, **mt})
            for dt, av, pv in zip(r["dates"], a, p):
                long.append({"Provinsi": r["province"], "Tanggal": dt, "Model": mod, "Aktual": av, "Prediksi": pv})
    per = pd.DataFrame(rows); L = pd.DataFrame(long)
    per.to_csv(os.path.join(args.out, "metrik_per_provinsi.csv"), index=False)
    L.to_csv(os.path.join(args.out, "prediksi_uji.csv"), index=False)

    summ = per.groupby("Model")[["MAE", "RMSE", "MAPE", "WAPE"]].agg(["mean", "median"]).reindex(MODELS)
    summ.to_csv(os.path.join(args.out, "tabel_metrik_ringkasan.csv"))
    print(summ.round(2).to_string())

    # pemenang per provinsi (3 model utama) dan uji Wilcoxon berpasangan atas MAE per provinsi
    piv = per.pivot(index="Provinsi", columns="Model", values="MAE")
    wins = piv[["LSTM", "XGBoost", "SARIMA"]].idxmin(axis=1).value_counts()
    wins.to_csv(os.path.join(args.out, "jumlah_provinsi_terbaik_MAE.csv"))
    wil = []
    for a_, b_ in itertools.combinations(["LSTM", "XGBoost", "SARIMA", "Naive"], 2):
        if len(piv) >= 6:
            wil.append({"Pasangan": f"{a_} vs {b_}", "p_Wilcoxon_MAE": stats.wilcoxon(piv[a_], piv[b_]).pvalue})
    pd.DataFrame(wil).to_csv(os.path.join(args.out, "uji_wilcoxon_mae.csv"), index=False)

    # agregat nasional (rata-rata antarprovinsi) -- informasi tambahan
    nat = L.groupby(["Model", "Tanggal"])[["Aktual", "Prediksi"]].mean().reset_index()
    natm = {mod: metrics(g["Aktual"], g["Prediksi"]) for mod, g in nat.groupby("Model")}
    pd.DataFrame(natm).T.reindex(MODELS).to_csv(os.path.join(args.out, "tabel_metrik_agregat_nasional.csv"))

    # diagnostik SARIMA & konfigurasi terpilih
    cfg = pd.DataFrame([{"Provinsi": r["province"], "d": r["cfg"]["SARIMA"]["d"],
                         "order": str(tuple(r["cfg"]["SARIMA"]["order"])), "seasonal": str(tuple(r["cfg"]["SARIMA"]["seasonal_order"])),
                         "musiman_dipakai": r["cfg"]["SARIMA"]["seasonal_terms_used"],
                         "LjungBox_p": r["cfg"]["SARIMA"]["ljung_box_p_lag10"],
                         "ADF_p_level": r["cfg"]["SARIMA"]["adf_p_level_train"],
                         "XGB": json.dumps({k: v for k, v in r["cfg"]["XGBoost"].items() if k != "val_mae"}),
                         "LSTM": json.dumps({k: v for k, v in r["cfg"]["LSTM"].items() if k != "val_mae"})} for r in R])
    cfg.to_csv(os.path.join(args.out, "konfigurasi_terpilih.csv"), index=False)
    print("SARIMA: komponen musiman terpilih pada", int(cfg["musiman_dipakai"].sum()), "dari", len(cfg), "provinsi;",
          "Ljung-Box p>0.05 pada", int((cfg["LjungBox_p"] > 0.05).sum()), "provinsi; d=1 pada", int((cfg["d"] == 1).sum()))

    # Gambar 4: aktual vs prediksi
    dates_te = pd.to_datetime(R[0]["dates"])
    panels = [("Rata-rata provinsi tersedia", None)] + [(p, p) for p in FIG_PROVS if p in {r["province"] for r in R}]
    fig, axs = plt.subplots(2, 2, figsize=(7.1, 4.6), sharex=True)
    for ax, (title, prov) in zip(axs.ravel(), panels):
        if prov is None:
            tail = m[[r["province"] for r in R]].mean(axis=1).iloc[n_train - 18:n_train]
            ser = {"Actual": nat[nat.Model == "Naive"].set_index("Tanggal")["Aktual"]}
            for mod in MODELS: ser[mod] = nat[nat.Model == mod].set_index("Tanggal")["Prediksi"]
        else:
            tail = m[prov].iloc[n_train - 18:n_train]
            r = next(r for r in R if r["province"] == prov)
            ser = {"Actual": pd.Series(r["actual"], index=r["dates"])}
            for mod in MODELS: ser[mod] = pd.Series(r["pred"][mod], index=r["dates"])
        ax.plot(tail.index, tail.values, color="black", lw=1)
        ax.plot(dates_te, ser["Actual"].values, color="black", lw=1.6, label="Aktual")
        for mod in MODELS:
            ax.plot(dates_te, ser[mod].values, color=COL[mod], lw=1, ls="--" if mod == "Naive" else "-", label=mod)
        ax.axvline(dates_te[0], color="k", ls=":", lw=0.7)
        ax.set_title(title); ax.set_ylabel("Rp/kg")
    axs[0, 0].legend(ncol=2)
    for ax in axs[-1]: ax.set_xlabel("Bulan"); ax.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "gambar4_aktual_vs_prediksi.png")); plt.close(fig)

    # Gambar 5: perbandingan metrik
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.6))
    mm = per.groupby("Model")[["MAE", "RMSE", "MAPE"]].mean().reindex(MODELS)
    x = np.arange(2); wdt = 0.2
    for k, mod in enumerate(MODELS):
        axs[0].bar(x + (k - 1.5) * wdt, mm.loc[mod, ["MAE", "RMSE"]].values, wdt, color=COL[mod], label=mod)
        axs[1].bar(k, mm.loc[mod, "MAPE"], 0.6, color=COL[mod])
    axs[0].set_xticks(x); axs[0].set_xticklabels(["MAE", "RMSE"]); axs[0].set_ylabel("Rp/kg (rata-rata 34 provinsi)")
    axs[0].legend(); axs[0].set_title("(a) MAE dan RMSE")
    axs[1].set_xticks(range(4)); axs[1].set_xticklabels(MODELS); axs[1].set_ylabel("MAPE (%)"); axs[1].set_title("(b) MAPE")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "gambar5_perbandingan_metrik.png")); plt.close(fig)

    # Gambar 6: analisis error
    L["Error"] = L["Prediksi"] - L["Aktual"]
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.6))
    axs[0].boxplot([L[L.Model == mod]["Error"].values for mod in MODELS], showfliers=False)
    axs[0].set_xticks(range(1, len(MODELS) + 1)); axs[0].set_xticklabels(MODELS)
    axs[0].axhline(0, color="k", lw=0.6); axs[0].set_ylabel("Error prediksi (Rp/kg)"); axs[0].set_title("(a) Sebaran error (prediksi - aktual)")
    for mod in MODELS:
        g = L[L.Model == mod].groupby("Tanggal")["Error"].mean()
        axs[1].plot(pd.to_datetime(g.index), g.values, color=COL[mod], lw=1, ls="--" if mod == "Naive" else "-", label=mod)
    axs[1].axhline(0, color="k", lw=0.6); axs[1].set_ylabel("Rata-rata error (Rp/kg)"); axs[1].set_xlabel("Bulan")
    axs[1].tick_params(axis="x", rotation=30); axs[1].legend(); axs[1].set_title("(b) Bias rata-rata per bulan uji")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "gambar6_analisis_error.png")); plt.close(fig)
    print("Laporan selesai ->", args.out)


# ----------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    default_data = "/mnt/user-data/uploads/Harga_Pangan_Gabungan.xlsx"
    ap.add_argument("--data", default=default_data if os.path.exists(default_data) else "Harga_Pangan_Gabungan.xlsx")
    ap.add_argument("--out", default="hasil")
    ap.add_argument("--stage", choices=["eda", "models", "report", "all"], default="all")
    ap.add_argument("--provinces", nargs="*", default=None)
    a = ap.parse_args()
    if a.stage in ("eda", "all"): stage_eda(a)
    if a.stage in ("models", "all"): stage_models(a)
    if a.stage in ("report", "all"): stage_report(a)
