# Pilot: uc etiketleyiciyi denetler, insan denetim orneklemini cizer ve sonuclari degerlendirir.
# Butun sayim, birlestirme, orneklem ve istatistik islemleri burada (LLM'e yaptirilmaz).
#   py -3.10 -I kod\13_pilot_karsilastir.py --kontrol      ciktilari denetler, eksik ID listesi yazar
#   py -3.10 -I kod\13_pilot_karsilastir.py --ornekle      150 orneklik insan denetim dosyalarini uretir
#   py -3.10 -I kod\13_pilot_karsilastir.py --degerlendir  insan kararlarindan sonra raporu uretir
import sys, os, glob, json, argparse, hashlib
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, precision_recall_fscore_support

sys.stdout.reconfigure(encoding="utf-8")
KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(KOK, "pilot", *a)
SEED = 20261219
ETIKET = {"0", "1", "2", "-1"}; IRONI = {"var", "yok"}
HEDEF = {"kisi", "grup", "kurum-politika", "yok"}; BAGLAM = {"evet", "hayir"}

kor = pd.read_csv(P("girdi", "pilot_kor_400.csv"), keep_default_na=False)
IDS = list(kor["id"])

def _temiz(d):
    d.columns = [c.strip().lower().replace("﻿", "") for c in d.columns]
    for c in d.columns:
        d[c] = d[c].astype(str).str.strip()
    if "etiket" in d:
        d["etiket"] = d["etiket"].str.replace(".0", "", regex=False)
    for c in ("ironi", "hedef", "baglam_gerekli"):
        if c in d: d[c] = d[c].str.lower().str.replace("ı", "i").str.replace("ş", "s")
    return d

def denetle(ad, d, tam=True):
    """Gecerli satirlari dondurur; sorunlari raporlar."""
    sorun = {}
    yabanci = sorted(set(d["id"]) - set(IDS))
    if yabanci: sorun["bilinmeyen_id"] = yabanci[:20]
    d = d[d["id"].isin(IDS)]
    gec = d["etiket"].isin(ETIKET) & d["ironi"].isin(IRONI)
    if "hedef" in d: gec &= d["hedef"].isin(HEDEF)
    if "baglam_gerekli" in d: gec &= d["baglam_gerekli"].isin(BAGLAM)
    if "hedef" in d: gec &= ~((d["etiket"] == "2") & ~d["hedef"].isin({"kisi", "grup"}))
    gecersiz = sorted(set(d.loc[~gec, "id"]) - set(d.loc[gec, "id"]))
    if gecersiz: sorun["gecersiz_deger"] = gecersiz
    d = d[gec]
    yin = d["id"][d["id"].duplicated()].unique().tolist()
    if yin: sorun["yinelenen_id"] = yin
    d = d.drop_duplicates("id", keep="last")
    eksik = [i for i in IDS if i not in set(d["id"])]
    if tam and eksik: sorun["eksik_id_sayisi"] = len(eksik)
    print(f"[{ad}] gecerli {len(d)}/400" + (f"  sorunlar: {json.dumps(sorun, ensure_ascii=False)[:400]}" if sorun else "  sorun yok"))
    return d.set_index("id"), eksik

def yukle():
    c = _temiz(pd.read_csv(P("ham", "claude", "claude_pilot.csv"), dtype=str, keep_default_na=False))
    g_yol = P("ham", "gemma2", "gemma2_pilot.csv")
    g = _temiz(pd.read_csv(g_yol, dtype=str, keep_default_na=False)) if os.path.exists(g_yol) else pd.DataFrame(columns=["id", "etiket", "ironi"])
    g = g[g["etiket"] != "hata"] if len(g) else g  # _temiz kucuk harfe cevirmez; HATA asagida ayrica ele alinir
    g = g[g["etiket"] != "HATA"] if len(g) else g
    parca = sorted(glob.glob(P("ham", "chatgpt", "chatgpt_*.csv")))
    ch = pd.concat([_temiz(pd.read_csv(f, dtype=str, keep_default_na=False)) for f in parca], ignore_index=True) if parca else pd.DataFrame(columns=["id", "etiket", "ironi"])
    print(f"ChatGPT dosyalari: {[os.path.basename(f) for f in parca]}")
    C, ec = denetle("claude", c); G, eg = denetle("gemma2", g); CH, ech = denetle("chatgpt", ch)
    # Gemma2: iki denemede de gecersiz cikti veren ornekler "X" (hicbir etiketle uyusmaz) olarak tutulur
    gh = pd.read_csv(g_yol, dtype=str, keep_default_na=False) if os.path.exists(g_yol) else pd.DataFrame(columns=["id", "etiket"])
    gx = [i for i in eg if i in set(gh.loc[gh["etiket"] == "HATA", "id"])]
    if gx:
        G = pd.concat([G, pd.DataFrame({"etiket": "X", "ironi": "yok"}, index=pd.Index(gx, name="id"))])
        eg = [i for i in eg if i not in gx]
        print(f"[gemma2] gecersiz cikti (X olarak sayildi): {gx}")
    return C, G, CH, {"claude": ec, "gemma2": eg, "chatgpt": ech}

def kontrol():
    C, G, CH, eksik = yukle()
    for ad, e in eksik.items():
        if e and ad == "chatgpt" and len(e) < 400:
            kor[kor["id"].isin(e)].to_csv(P("girdi", "chatgpt", "yeniden_sor.csv"), index=False, encoding="utf-8-sig")
            print(f"  ChatGPT'ye yeniden sorulacak {len(e)} ID -> girdi\\chatgpt\\yeniden_sor.csv "
                  f"(sonucu ham\\chatgpt\\chatgpt_yeniden.csv olarak kaydet)")
    return C, G, CH, eksik

def kategori(c, ch, g):
    if c == ch == g: return "uc_uyum"
    if c == ch: return "C=Ch"
    if c == g: return "C=G"
    if ch == g: return "Ch=G"
    return "hepsi_farkli"

def ornekle():
    C, G, CH, eksik = kontrol()
    if any(eksik.values()):
        sys.exit("Uc etiketleyicinin de 400 ornegi tamamlanmadan orneklem cizilmez.")
    if os.path.exists(P("gizli", "insan_ornek_anahtar.csv")):
        sys.exit("Orneklem zaten cizilmis; yeniden cizilmez (kor denetimin butunlugu icin).")
    df = pd.DataFrame({"C": C.loc[IDS, "etiket"], "Ch": CH.loc[IDS, "etiket"], "G": G.loc[IDS, "etiket"]}, index=IDS)
    df["kategori"] = [kategori(*r) for r in df[["C", "Ch", "G"]].values]
    kota = {"uc_uyum": 60, "C=Ch": 25, "C=G": 25, "Ch=G": 20, "hepsi_farkli": 20}
    rng = np.random.default_rng(SEED); secim = []
    say = df["kategori"].value_counts()
    artan = sum(max(0, k - say.get(c, 0)) for c, k in kota.items())
    kota["uc_uyum"] += artan
    for c, k in kota.items():
        havuz = df.index[df["kategori"] == c].tolist()
        k = min(k, len(havuz))
        secim += list(rng.choice(havuz, size=k, replace=False))
    if len(secim) < 150:  # yine eksikse kalan herhangi bir kategoriden tamamla
        kalan = [i for i in IDS if i not in secim]
        secim += list(rng.choice(kalan, size=150 - len(secim), replace=False))
    s = df.loc[secim].copy()
    s["agirlik"] = s["kategori"].map(say) / s["kategori"].map(s["kategori"].value_counts())
    s = s.sample(frac=1, random_state=SEED)
    s["grup"] = [f"{i // 25 + 1:02d}" for i in range(len(s))]
    os.makedirs(P("insan"), exist_ok=True); os.makedirs(P("ham", "insan"), exist_ok=True)
    s[["kategori", "agirlik", "grup"]].rename_axis("id").to_csv(P("gizli", "insan_ornek_anahtar.csv"), encoding="utf-8-sig")
    k = kor.set_index("id").loc[s.index]
    for gname, idx in s.groupby("grup").groups.items():
        out = k.loc[idx, ["metin", "baglam"]].rename_axis("id").reset_index()
        out["etiket"] = ""; out["ironi"] = ""; out["not"] = ""
        out.to_csv(P("insan", f"insan_grup_{gname}.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame({"grup": sorted(s["grup"].unique()), "baslangic": "", "bitis": ""}).to_csv(
        P("ham", "insan", "insan_sureler.csv"), index=False, encoding="utf-8-sig")
    print("Kategori dagilimi (400):", say.to_dict())
    print("Orneklem:", s["kategori"].value_counts().to_dict(), "->", len(s), "ornek,", s["grup"].nunique(), "grup")

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; m = p + z * z / (2 * n); r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((m - r) / d, (m + r) / d)

def degerlendir():
    C, G, CH, eksik = yukle()
    an = pd.read_csv(P("gizli", "insan_ornek_anahtar.csv"), dtype={"grup": str}).set_index("id")
    hf = sorted(glob.glob(P("ham", "insan", "insan_grup_*.csv")))
    H = pd.concat([_temiz(pd.read_csv(f, dtype=str, keep_default_na=False)) for f in hf], ignore_index=True)
    H = H[H["etiket"].isin(ETIKET) & H["ironi"].isin(IRONI)].drop_duplicates("id", keep="last").set_index("id")
    eks = [i for i in an.index if i not in H.index]
    print(f"insan kararlari: {len(H)}/{len(an)}" + (f"  eksik: {eks[:20]}" if eks else ""))
    if eks: sys.exit("Insan kararlarinin tamami gelmeden rapor uretilmez (ara uyum gosterilmez).")
    key = pd.read_csv(P("gizli", "pilot_anahtar.csv")).set_index("pilot_id")
    df = pd.DataFrame({"C": C.loc[IDS, "etiket"], "Ch": CH.loc[IDS, "etiket"], "G": G.loc[IDS, "etiket"],
                       "C_ironi": C.loc[IDS, "ironi"], "v1": key.loc[IDS, "etiket_v1"].astype(str),
                       "kaynak": key.loc[IDS, "kaynak_grup"], "p_secim": key.loc[IDS, "secim_olasiligi"]}, index=IDS)
    df["kategori"] = [kategori(*r) for r in df[["C", "Ch", "G"]].values]
    a = an.join(df.drop(columns=["kategori"])).join(H[["etiket", "ironi"]].rename(columns={"etiket": "H", "ironi": "H_ironi"}))
    # agirlik: kategori agirligi (400'e) x 1/pilot secim olasiligi (egitim verisine)
    a["w400"] = a["agirlik"]; a["wpop"] = a["agirlik"] / a["p_secim"]
    rap = []; tab = {}
    def yaz(s=""): rap.append(s); print(s)
    yaz("# Pilot sonuc raporu"); yaz()
    yaz(f"Insan etiketli ornek: {len(a)}. Agirlikli tahminler 400 pilot ornegini (w400) ve egitim verisini (wpop) temsil eder.")
    yaz("Agirliksiz sayimlar ve Wilson %95 araliklari yalnizca 150 ornek uzerindedir; kucuk hucrelerde belirsizlik buyuktur."); yaz()
    # 1) Tek etiketleyiciler
    yaz("## Etiketleyiciler insan kararina gore"); yaz()
    yaz("| Etiketleyici | Dogruluk (w400) | Macro F1 (agirliksiz) | Kappa | Ortuk P | Ortuk R | Zararsiz ironiyi ortuk sayma |"); yaz("|---|---|---|---|---|---|---|")
    zi = (a["H"] == "0") & (a["H_ironi"] == "var")
    for ad in ["C", "Ch", "G", "v1"]:
        acc = np.average(a[ad] == a["H"], weights=a["w400"])
        f1 = f1_score(a["H"], a[ad], labels=["0", "1", "2"], average="macro", zero_division=0)
        kp = cohen_kappa_score(a["H"], a[ad])
        p, r, _, _ = precision_recall_fscore_support(a["H"], a[ad], labels=["2"], zero_division=0)
        zo = (a.loc[zi, ad] == "2").mean() if zi.any() else np.nan
        yaz(f"| {ad} | {acc:.3f} | {f1:.3f} | {kp:.3f} | {p[0]:.3f} | {r[0]:.3f} | {zo:.3f} (n={int(zi.sum())}) |")
    yaz(); yaz("v1 = eski etiketler (yalniz karsilastirma icin, etiketleme sirasinda kimseye gosterilmedi).")
    # 2) Uzlasi ciftleri
    yaz(); yaz("## Uzlasi ciftleri"); yaz()
    yaz("| Cift | Kabul orani (400) | Kabul: normal / acik / ortuk | Kabul edilenlerde hata (w400) | Wilson %95 (agirliksiz) | Kabul edilen ortukte hata | Insan-ortuklerin elenme orani (wpop) |")
    yaz("|---|---|---|---|---|---|---|")
    for x, y in [("C", "Ch"), ("C", "G"), ("Ch", "G")]:
        kab = (df[x] == df[y]) & (df[x] != "-1")
        dag = df.loc[kab, x].value_counts()
        ak = a[(a[x] == a[y]) & (a[x] != "-1")]
        hata = 1 - np.average(ak[x] == ak["H"], weights=ak["w400"]) if len(ak) else np.nan
        k_ = int((ak[x] != ak["H"]).sum()); lo, hi = wilson(k_, len(ak))
        ao = ak[ak[x] == "2"]; ho = 1 - (ao["H"] == "2").mean() if len(ao) else np.nan
        hum2 = a[a["H"] == "2"]
        elen = np.average(~((hum2[x] == hum2[y]) & (hum2[x] == "2")), weights=hum2["wpop"]) if len(hum2) else np.nan
        yaz(f"| {x}+{y} | {kab.mean():.3f} | {dag.get('0',0)} / {dag.get('1',0)} / {dag.get('2',0)} | {hata:.3f} (n={len(ak)}) | {lo:.3f}-{hi:.3f} | {ho:.3f} (n={len(ao)}) | {elen:.3f} |")
        tab[f"{x}+{y}"] = {"kabul_orani": round(kab.mean(), 4), "hata_w400": round(hata, 4), "ortuk_hata": None if pd.isna(ho) else round(ho, 4)}
    # sinif bazinda uzlasma orani (Claude etiketine gore)
    yaz(); yaz("### Sinif bazinda uzlasma orani (Claude'un etiketine gore, 400 ornek)"); yaz()
    yaz("| Claude etiketi | n | C=Ch | C=G |"); yaz("|---|---|---|---|")
    for e in ["0", "1", "2", "-1"]:
        m = df["C"] == e
        yaz(f"| {e} | {int(m.sum())} | {(df.loc[m,'C']==df.loc[m,'Ch']).mean():.3f} | {(df.loc[m,'C']==df.loc[m,'G']).mean():.3f} |")
    # 3) Secim yanliligi: kabul edilen ve elenen
    yaz(); yaz("## Secim yanliligi (C+Ch ve C+G icin)"); yaz()
    for x, y in [("C", "Ch"), ("C", "G")]:
        kab = (df[x] == df[y]) & (df[x] != "-1")
        yaz(f"### {x}+{y}"); yaz()
        yaz("| | Kabul | Elenen |"); yaz("|---|---|---|")
        for kn in sorted(df["kaynak"].unique()):
            yaz(f"| kaynak={kn} | {(df.loc[kab,'kaynak']==kn).mean():.3f} | {(df.loc[~kab,'kaynak']==kn).mean():.3f} |")
        yaz(f"| Claude ironi=var | {(df.loc[kab,'C_ironi']=='var').mean():.3f} | {(df.loc[~kab,'C_ironi']=='var').mean():.3f} |")
        for e in ["0", "1", "2"]:
            ek = a[(a[x] == a[y]) & (a[x] != "-1")]; ee = a[~((a[x] == a[y]) & (a[x] != "-1"))]
            yaz(f"| insan etiketi={e} (w400) | {np.average(ek['H']==e, weights=ek['w400']) if len(ek) else float('nan'):.3f} | {np.average(ee['H']==e, weights=ee['w400']) if len(ee) else float('nan'):.3f} |")
        yaz()
    # 4) Ucte bir hipotezi: eski ortuklerin zararsiz ironi payi
    o1 = a[a["v1"] == "2"]
    if len(o1):
        pay = np.average((o1["H"] == "0") & (o1["H_ironi"] == "var"), weights=o1["wpop"])
        pay0 = np.average(o1["H"] == "0", weights=o1["wpop"])
        yaz(f"## Eski ortuk etiketleri (v1=2, denetlenen n={len(o1)})"); yaz()
        yaz(f"- Insanin normal dedigi pay (wpop): {pay0:.3f}; bunlardan zararsiz ironi (normal + ironi var): {pay:.3f}"); yaz()
    # 5) Sure ve is yuku
    try:
        sr = pd.read_csv(P("ham", "insan", "insan_sureler.csv"), dtype=str).dropna()
        dk = sum((pd.to_datetime(b, format="%H:%M") - pd.to_datetime(s_, format="%H:%M")).seconds / 60 for s_, b in zip(sr["baslangic"], sr["bitis"]))
        n_ = 25 * len(sr); sn = dk * 60 / n_
        yaz(f"## Sure"); yaz(); yaz(f"- Olculen: {dk:.0f} dk / {n_} ornek = {sn:.1f} sn/ornek"); yaz()
        tab["sn_ornek"] = round(sn, 1)
    except Exception as e:
        yaz(f"## Sure"); yaz(); yaz(f"- Sure dosyasi okunamadi ({e})"); yaz()
    # 6) Gecme kosullari
    yaz("## Gecme kosullari (plan v2.1)"); yaz()
    for cift in ["C+Ch", "C+G"]:
        t = tab[cift]; oo = df[df["C"] == "2"]; x, y = cift.split("+")
        ou = (oo[x] == oo[y]).mean()
        yaz(f"- {cift}: kabul edilenlerde hata {t['hata_w400']:.3f} (esik <=0.10) -> {'GECTI' if t['hata_w400'] <= 0.10 else 'KALDI'}; "
            f"ortukte hata {t['ortuk_hata']} (esik <=0.15); ortuk uzlasma orani {ou:.3f} (esik >=0.40) -> {'GECTI' if ou >= 0.40 else 'KALDI'}")
    open(P("kontrol", "pilot_sonuc_raporu.md"), "w", encoding="utf-8").write("\n".join(rap))
    json.dump(tab, open(P("kontrol", "pilot_sonuc_ozet.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    a.to_csv(P("islenmis", "pilot_insan_denetimli_150.csv"), encoding="utf-8-sig")
    df.to_csv(P("islenmis", "pilot_uc_etiketleyici_400.csv"), encoding="utf-8-sig")
    print("\nRapor: pilot\\kontrol\\pilot_sonuc_raporu.md")

ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--kontrol", action="store_true"); g.add_argument("--ornekle", action="store_true"); g.add_argument("--degerlendir", action="store_true")
x = ap.parse_args()
kontrol() if x.kontrol else ornekle() if x.ornekle else degerlendir()



