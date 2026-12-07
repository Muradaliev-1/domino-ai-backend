"""Bağımlılıksız test çalıştırıcı (pytest varsa `pytest -q tests` de çalışır). Backend klasöründen: python tests/run.py"""
import os
import sys
import time
import traceback
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib  # noqa: E402

# test_demo: uygulama (oda, protokol, 2 kişilik akış); test_roomhub: oda katmanı, sahte oyunla (Ü1). Diğerleri: motor testleri, tezden çatallandı (A-11).
DEMO = ["test_demo", "test_roomhub", "test_accounts"]   # test_accounts: hesap/arkadaş (Ü3)
ENGINE = ["tests.test_round", "tests.test_match", "tests.test_invariants", "tests.test_belief", "tests.test_info",
          "tests.test_record", "tests.test_agents", "tests.test_oracle", "tests.test_search", "tests.test_weighted",
          "tests.test_two_player", "tests.test_n_player",
          "tests.test_telefon"]
NPLAYER = ["tests.test_n_player"]
TELEFON = ["tests.test_telefon"]           # Telefon (F-07); mutantları hızlı koşmak için ayrı grup          # takımsız 101 (F-08); mutantları hızlı koşmak için ayrı grup


def main():
    passed = failed = skipped = 0
    t0 = time.time()
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    mods = {"demo": DEMO, "accounts": ["test_accounts"], "engine": ENGINE, "nplayer": NPLAYER, "telefon": TELEFON}.get(only, DEMO + ENGINE)
    for modname in mods:
        passed, failed, skipped = run_module(importlib.import_module(modname), passed, failed, skipped)
    print(f"\n{passed} geçti, {failed} kaldı" + (f", {skipped} atlandı" if skipped else "") + f", {time.time() - t0:.1f}s")
    return 1 if failed else 0


def run_module(mod, passed, failed, skipped):
    short = mod.__name__.split(".")[-1]
    for name in sorted(n for n in dir(mod) if n.startswith("test_")):
        t = time.time()
        try:
            getattr(mod, name)()
            passed += 1
            print(f"  ok   {short}::{name}  ({time.time() - t:.2f}s)")
        except unittest.SkipTest as ex:
            skipped += 1
            print(f"  atlandı {short}::{name}: {ex}")
        except Exception:
            failed += 1
            print(f"  FAIL {short}::{name}")
            traceback.print_exc()
    return passed, failed, skipped


if __name__ == "__main__":
    sys.exit(main())
