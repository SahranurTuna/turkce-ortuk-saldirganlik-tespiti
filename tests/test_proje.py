"""Otomatik testler (yalnız sentetik veri). Çalıştırma: python -m unittest discover -s tests -v

BERTurk çıkarım testi, modeller/nihai_s42 (ya da MODEL_DIR) klasöründe model yoksa atlanır.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
SRC, ORNEK = KOK / "src", Path(__file__).resolve().parent / "ornek_veri"
sys.path.insert(0, str(SRC))
import ortak
from onisleme import temizle
from ortak import VeriHatasi

MODEL = os.environ.get("MODEL_DIR", str(KOK / "modeller" / "nihai_s42"))


def calistir(*arg, **ortam):
    return subprocess.run([sys.executable, *map(str, arg)], capture_output=True, text=True, encoding="utf-8",
                          env={**os.environ, "PYTHONIOENCODING": "utf-8", **ortam}, cwd=KOK)


class OnIsleme(unittest.TestCase):
    def test_maskeleme(self):
        for girdi, beklenen in (("@biri merhaba", "@USER merhaba"), ("bak https://ornek.com/a?b=1 güzel", "bak <URL> güzel"),
                                ("yaz: deneme@ornek.com tamam", "yaz: <EPOSTA> tamam"), ("ara 0555 000 00 00 olur", "ara <TELEFON> olur"),
                                ("çok iyi #ironi 😂!!", "çok iyi 😂!!"), ("  iki   boşluk ", "iki boşluk")):
            self.assertEqual(temizle(girdi), beklenen)

    def test_harf_tekrari_varsayilan_kapali(self):
        self.assertEqual(temizle("çoook güzel"), "çoook güzel")
        self.assertEqual(temizle("çoook güzel", harf_tekrari=True), "çook güzel")

    def test_bos_kalan(self):
        self.assertEqual(temizle(" #ironi "), "")

    def test_ikinci_kez_uygulama_degistirmez(self):
        for s in ("@a https://x.com 0555 000 00 00 #sarcasm tamam", "a@b.com yazdı"):
            self.assertEqual(temizle(temizle(s)), temizle(s))


class VeriKontrol(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory(); self.addCleanup(self.t.cleanup)

    def yaz(self, icerik, ad="train.csv"):
        yol = os.path.join(self.t.name, ad)
        with open(yol, "w", encoding="utf-8") as f:
            f.write(icerik)
        return yol

    def hata(self, icerik, parca):
        self.yaz(icerik)
        with self.assertRaisesRegex(VeriHatasi, parca):
            ortak.oku_egitim(self.t.name, "train")

    def test_gecerli(self):
        d = ortak.oku_egitim(ORNEK, "train")
        self.assertEqual(len(d), 24); self.assertEqual(sorted(set(d["w"])), [0.5, 1.0])

    def test_agirlik_yoksa_bir(self):
        self.yaz("metin,label\na b,0\nc d,1\ne f,2\n")
        self.assertEqual(ortak.oku_egitim(self.t.name, "train")["w"].tolist(), [1.0, 1.0, 1.0])

    def test_hatalar(self):
        self.hata("yazi,label\na,0\n", "gerekli sütun eksik: metin")
        self.hata("metin,label\na,0\n ,1\nc,2\n", "boş metin")
        self.hata("metin,label\na,0\nb,-1\nc,2\n", "geçersiz etiket")
        self.hata("metin,label\na,0\nb,\nc,2\n", "geçersiz etiket")
        self.hata("metin,label\na,0\nb,1\n", "örneği olmayan sınıf: 2")
        self.hata("metin,label\n", "geçerli örnek yok")
        for w in ("0", "-1", "inf", "nan", "x", ""):
            self.hata(f"metin,label,w\na,0,1\nb,1,{w}\nc,2,1\n", "sonlu ve pozitif")

    def test_dosya_yok(self):
        with self.assertRaisesRegex(VeriHatasi, "Dosya bulunamadı"):
            ortak.oku_egitim(self.t.name, "test")

    def test_degerlendirme_belirsizi_cikarir(self):
        d, n = ortak.oku_degerlendirme(ORNEK / "degerlendirme.csv")
        self.assertEqual((len(d), n), (3, 1))
        d, n = ortak.oku_degerlendirme(self.yaz("text,label\na,0\nb,-1\n", "x.csv"))
        self.assertEqual((len(d), n), (1, 1))

    def test_degerlendirme_gecerli_kalmazsa(self):
        with self.assertRaisesRegex(VeriHatasi, "geçerli örnek kalmadı"):
            ortak.oku_degerlendirme(self.yaz("metin,etiket\na,-1\n", "x.csv"))

    def test_cakisma(self):
        d = {ad: ortak.oku_egitim(ORNEK, ad) for ad in ("train", "validation", "test")}
        self.assertEqual(set(ortak.cakisma_kontrol(d)), {"train-validation", "train-test", "validation-test"})
        d["test"] = d["test"].copy(); d["test"].iloc[0, 0] = d["train"].iloc[0, 0].upper().replace("I", "ı").lower()
        with self.assertRaisesRegex(VeriHatasi, "Veri sızıntısı"):
            ortak.cakisma_kontrol(d)

    def test_yakin_tekrar_uyarir(self):
        d = {ad: ortak.oku_egitim(ORNEK, ad) for ad in ("train", "test")}
        d["test"] = d["test"].copy(); d["test"].iloc[0, 0] = d["train"].iloc[0, 0] + " !"
        with contextlib.redirect_stdout(io.StringIO()) as c:
            self.assertEqual(ortak.cakisma_kontrol(d)["train-test"], 1)
        self.assertIn("UYARI", c.getvalue())


class Olcum(unittest.TestCase):
    def test_elle_hesap(self):
        s = ortak.olc([0, 0, 1, 2], [0, 2, 1, 2])
        self.assertAlmostEqual(s["macro_f1"], (2 / 3 + 1 + 2 / 3) / 3)
        self.assertEqual(s["karisiklik"], [[1, 0, 1], [0, 1, 0], [0, 0, 1]])
        self.assertEqual([v["destek"] for v in s["sinif"].values()], [2, 1, 1])

    def test_eksik_sinifta_uc_sinif_sabit(self):
        self.assertAlmostEqual(ortak.macro_f1([0, 1], [0, 1]), 2 / 3)

    def test_tutarsiz_girdi(self):
        for y, p in (([], []), ([0, 1], [0]), ([0, -1], [0, 1])):
            with self.assertRaises(VeriHatasi):
                ortak.olc(y, p)


class ModelBilgisi(unittest.TestCase):
    def test_yaz_oku_ve_varsayilan(self):
        with tempfile.TemporaryDirectory() as t:
            b = ortak.bilgi_oku(t)
            self.assertEqual((b["max_len"], b["harf_tekrari"]), (256, False)); self.assertNotIn("sonuclar", b)
            ortak.bilgi_yaz(t, {"max_len": 128, "seed": 7})
            self.assertEqual((ortak.bilgi_oku(t)["max_len"], ortak.bilgi_oku(t)["seed"]), (128, 7))
            ortak.bilgi_yaz(t, {"etiketler": {"0": "Başka"}})
            with self.assertRaisesRegex(VeriHatasi, "etiket eşlemesi"):
                ortak.bilgi_oku(t)


class Betikler(unittest.TestCase):
    def test_klasik_ornek_veriyle(self):
        r = calistir(SRC / "klasik.py", "--veri", ORNEK)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(set(json.loads(r.stdout[r.stdout.index("{"):])), {"LR", "SVM"})

    def test_bert_egit_yalniz_kontrol(self):
        with tempfile.TemporaryDirectory() as t:
            r = calistir(SRC / "bert_egit.py", "--veri", ORNEK, "--cikti", Path(t) / "m", "--yalniz_kontrol")
            self.assertEqual(r.returncode, 0, r.stderr); self.assertIn("Veri kontrolü tamam", r.stdout)
            self.assertEqual(os.listdir(t), [])

    def test_eksik_model_mesaji(self):
        with tempfile.TemporaryDirectory() as t:
            r = calistir(KOK / "app" / "app.py", MODEL_DIR=t)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("Model dosyaları bulunamadı", r.stderr); self.assertNotIn("Traceback", r.stderr)


@unittest.skipUnless(os.path.isfile(os.path.join(MODEL, "config.json")), "kayıtlı BERTurk modeli yok")
class KayitliModel(unittest.TestCase):
    def test_degerlendirme_betigi(self):
        r = calistir(SRC / "degerlendir.py", "--model", MODEL, "--csv", ORNEK / "degerlendirme.csv")
        self.assertEqual(r.returncode, 0, r.stderr)
        s = json.loads(r.stdout[r.stdout.index("{"):])
        self.assertEqual((s["n"], s["belirsiz_cikarilan"]), (3, 1)); self.assertEqual(sum(map(sum, s["karisiklik"])), 3)

    def test_arayuz(self):
        sys.path.insert(0, str(KOK / "app"))
        import app
        import gradio as gr
        etiket, skor, metin = app.tahmin("@biri Sen tam bir geri zekalısın, ağzını açma bir daha.")
        self.assertEqual((etiket, metin[:5]), ("Açık saldırganlık", "@USER")); self.assertAlmostEqual(sum(skor.values()), 1, places=4)
        for bos in ("", "   ", " #ironi "):
            with self.assertRaises(gr.Error):
                app.tahmin(bos)
        self.assertNotIn("F1", app.aciklama({}))
        self.assertIn("macro F1 0,650, örtük F1 0,300", app.aciklama({"sonuclar": {"test": {"n": 420, "macro_f1": 0.65, "ortuk_f1": 0.3}}}))


if __name__ == "__main__":
    unittest.main()
