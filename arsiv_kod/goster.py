import sys, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
a, b = int(sys.argv[1]), int(sys.argv[2])
d = pd.read_csv(r"pilot\girdi\pilot_kor_400.csv", keep_default_na=False).iloc[a:b]
for r in d.itertuples():
    c = r.baglam
    if len(c) > 600: c = "…" + c[-600:]
    print(f"{r.id}| {r.metin}" + (f"\n   [B] {c}" if c else ""))
