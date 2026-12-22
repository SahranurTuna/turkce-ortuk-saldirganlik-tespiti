# Salt okunur: ham kaynaklarda henuz kullanilmamis ornek sayisi (kaynak ve katman bazinda). Hicbir sey yazmaz.
import sys, re, ast, glob, unicodedata
import pandas as pd, pyarrow as pa
sys.stdout.reconfigure(encoding="utf-8")
RAW = r"C:\Users\ASUS\Desktop\turkish-implicity-toxicity-nlp\data\raw"; B = r"C:\Users\ASUS\Desktop\NLP_Denetim"
def n(s):
    s = unicodedata.normalize("NFC", str(s)).lower()
    s = re.sub(r"https?://\S+|www\.\S+|@\w+|#\w+|<\w+>", " ", s)
    return re.sub(r"[^\wçğıöşü]+", "", s)
kul = set()
for f, c in [(B + r"\v2\toplu\girdi\mevcut_kor.csv", "metin"), (B + r"\v2\toplu\girdi\yeni_kor.csv", "metin"), (B + r"\v2\pilot\girdi\pilot_kor_400.csv", "metin")] + \
            [(p, "text") for p in glob.glob(B + r"\girdi\teknik_paket\ml_checkpoint\*.csv")] + [(B + r"\girdi\veri_paketi\veri\labeling_final_3000.csv", "text")]:
    try: kul |= set(pd.read_csv(f, dtype=str, keep_default_na=False)[c].map(n))
    except Exception as e: print("atlandi", f, e)
print("kullanilmis benzersiz metin", len(kul))
def arrow(p):
    with open(p, "rb") as fh: return pa.ipc.open_stream(fh).read_all().to_pandas()
oz = []
ir = [ast.literal_eval(l) for l in open(RAW + r"\tr-irony.jsonl", encoding="utf-8") if l.strip()]
ir = pd.DataFrame(ir); ir["oy"] = ir["annotations"].map(lambda a: sum(bool(v) for v in a.values()) if isinstance(a, dict) else 0)
ir["katman"] = ir["oy"].map(lambda v: f"ironi oy{v}"); ir["metin"] = ir["text"] if "text" in ir else ir.iloc[:, 0]
oz.append(ir[["metin", "katman"]].assign(kaynak="tr-irony"))
for sp in ("train", "test"):
    o = arrow(glob.glob(RAW + rf"\offenseval2020_tr\{sp}\*.arrow")[0])
    oz.append(pd.DataFrame({"metin": o["text"], "katman": f"offenseval {sp} " + o["label"].astype(str), "kaynak": "offenseval"}))
t = arrow(glob.glob(RAW + r"\turkish_toxic\train\*.arrow")[0])
oz.append(pd.DataFrame({"metin": t["text"], "katman": t["source"].astype(str) + " toksik=" + t["is_toxic"].astype(str) + " " + t["target"].astype(str), "kaynak": "turkish_toxic"}))
d = pd.concat(oz); d["k"] = d["metin"].map(n); d = d[d["k"].str.len() >= 15].drop_duplicates("k")
d["kullanildi"] = d["k"].isin(kul)
g = d.groupby(["kaynak", "katman"]).agg(toplam=("k", "size"), kullanilan=("kullanildi", "sum")); g["kalan"] = g.toplam - g.kullanilan
pd.set_option("display.width", 200); print(g.to_string()); print(d.groupby("kaynak").kullanildi.agg(["size", "sum"]))
print("annotations ornek:", ir["annotations"].head(3).tolist())

