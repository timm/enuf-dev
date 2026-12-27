#!/usr/bin/env -S python3 -B
"full2 : EXPERIMENT. rules with all bins / all negative bins, all files."
import glob, os, sys, multiprocessing
exec(open("abl.py").read().split("random.seed(1)")[0])
def go(file):
  try:
    out = []
    for top in ("all", "neg"):
      for how in ("sum", "z"):
        out += [round(x) for x in one(file, 5, 200, top, how)]
    return (*out, os.path.basename(file))
  except Exception as e: return ("ERR", repr(e)[:60], os.path.basename(file))
if __name__ == "__main__":
  done = {l.split()[-1] for l in open(os.path.expanduser("~/tmp/full.out"))}
  files = [f for f in glob.glob(os.path.expanduser(
           "~/gits/moot/classify/*.csv")) if os.path.basename(f) in done]
  with multiprocessing.get_context("fork").Pool(6) as pool:
    for x in pool.imap_unordered(go, files): print(*x, flush=True)
