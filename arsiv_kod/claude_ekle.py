# Claude etiketlerini ham dosyaya ekler ve denetler: id|etiket|ironi|hedef|baglam_gerekli|gerekce
import sys, csv, os, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
OUT = r"pilot\ham\claude\claude_pilot.csv"
kor = pd.read_csv(r"pilot\girdi\pilot_kor_400.csv", keep_default_na=False)
ids = set(kor.id)
mevcut = set(pd.read_csv(OUT).id) if os.path.exists(OUT) else set()
yeni = []
for ln in sys.stdin.read().strip().splitlines():
    p = [x.strip() for x in ln.split("|")]
    assert len(p) == 6, ln
    i, e, ir, h, bg, g = p
    assert i in ids, i; assert i not in mevcut and i not in {y[0] for y in yeni}, "yinelenen " + i
    assert e in {"0","1","2","-1"} and ir in {"var","yok"} and h in {"kisi","grup","kurum-politika","yok"} and bg in {"evet","hayir"}, ln
    assert not (e == "2" and h not in {"kisi","grup"}), "tutarsiz " + ln
    yeni.append(p)
yaz = not os.path.exists(OUT)
with open(OUT, "a", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    if yaz: w.writerow(["id","etiket","ironi","hedef","baglam_gerekli","gerekce"])
    w.writerows(yeni)
print("eklenen", len(yeni), "toplam", len(mevcut) + len(yeni))
