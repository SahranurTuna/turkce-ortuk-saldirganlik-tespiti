# Kullanim: py -3.10 -I kod\claude_toplu_ekle.py goster M0001 M0050
#           py -3.10 -I kod\claude_toplu_ekle.py ekle < satirlar.txt   (satir: id|etiket|ironi|hedef|baglam_gerekli|gerekce)
import sys, os, csv
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8"); sys.stdin.reconfigure(encoding="utf-8")
T = r"C:\Users\ASUS\Desktop\NLP_Denetim\v2\toplu2"
kor = pd.read_csv(T + r"\girdi\yeni2_kor.csv", keep_default_na=False)
OUT = T + r"\ham\claude\claude_yeni2.csv"
if sys.argv[1] == "goster":
    s = kor[(kor["id"] >= sys.argv[2]) & (kor["id"] <= sys.argv[3])]
    for r in s.itertuples():
        print(f"[{r.id}] {r.metin}" + (f"\n   BAGLAM: {r.baglam[:400]}" if r.baglam else ""))
    sys.exit()
var = set(pd.read_csv(OUT, dtype=str)["id"]) if os.path.exists(OUT) else set()
ids = set(kor["id"]); yeni = []; hata = []
for l in sys.stdin:
    l = l.strip()
    if not l: continue
    p = [x.strip() for x in l.split("|")] + [""] * 6
    i, e, ir, h, b, g = p[:6]
    ok = i in ids and e in {"0", "1", "2", "-1"} and ir in {"var", "yok"} and h in {"kisi", "grup", "kurum-politika", "yok"} \
        and b in {"evet", "hayir"} and not (e == "2" and h not in {"kisi", "grup"}) and not (e == "-1" and not g)
    if not ok or i in var: hata.append(l); continue
    var.add(i); yeni.append([i, e, ir, h, b, g])
yaz = not os.path.exists(OUT)
with open(OUT, "a", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    if yaz: w.writerow(["id", "etiket", "ironi", "hedef", "baglam_gerekli", "gerekce"])
    w.writerows(yeni)
print(f"eklendi {len(yeni)}, toplam {len(var)}, hatali/yinelenen {len(hata)}"); [print("  HATA:", x) for x in hata]


