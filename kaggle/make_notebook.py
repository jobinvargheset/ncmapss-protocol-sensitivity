"""Build pm07_kaggle.ipynb (Kaggle CPU session, no GPU) from ../code/pm07.py. Run: python make_notebook.py"""
import os, nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
script = open(os.path.join(HERE, "..", "code", "pm07.py"), encoding="utf-8").read()
nb = nbf.v4.new_notebook(); C = nb.cells
C.append(nbf.v4.new_markdown_cell("""# PM-07: how much do evaluation-protocol choices change RUL model rankings on N-CMAPSS?

Pre-registered design: `PREREGISTRATION.md` (fixed 11 Dec 2026). **Settings:** Accelerator **None (CPU)**, Internet **On** (only for `pip install baycomp`; everything else is preinstalled on Kaggle). Input:
- dataset **bishals098/nasa-cmapss-2-engine-degradation** (N-CMAPSS; 9 of its 10 HDF5 files are used)

Run all cells (Save Version → Save & Run All). Uses no GPU quota.
If the session stops early (12 h limit), add this notebook's own output as an input and run again: finished work is skipped."""))
C.append(nbf.v4.new_code_cell("""!pip install -q baycomp || echo "baycomp not installed: the S5 Bayesian table will say so; everything else runs"
import os, sys, time, json, glob, subprocess
import numpy, pandas, sklearn, lightgbm, torch, h5py, scipy
print("numpy", numpy.__version__, "| pandas", pandas.__version__, "| sklearn", sklearn.__version__, "| lightgbm", lightgbm.__version__,
      "| torch", torch.__version__, "| CPUs", os.cpu_count())"""))
C.append(nbf.v4.new_code_cell("%%writefile /kaggle/working/pm07.py\n" + script))
C.append(nbf.v4.new_code_cell("""os.chdir("/kaggle/working")
os.environ["PM07_T0"] = str(time.time())          # the 10.5 h time guard counts from here
SCRIPT = "/kaggle/working/pm07.py"
subprocess.run([sys.executable, SCRIPT, "--prepare"], check=True)   # about 10-20 min: reads 9 HDF5 files + SHA-256
man = json.load(open("/kaggle/working/results/data_manifest.json"))
for ds, info in man.items():
    print(ds, {k: info.get(k) for k in ("file", "n_dev", "n_test", "cycles", "eol_range", "knee_rul_range", "missing", "opens")})"""))
C.append(nbf.v4.new_markdown_cell("Check the printout: 9 sub-datasets (DS01–DS07, DS08a, DS08c), each with dev/test unit counts, EOL range roughly 50–100 cycles and a knee-RUL range below the EOL. If a file is `missing`, stop and tell me."))
C.append(nbf.v4.new_code_cell("""n = max(1, min(4, os.cpu_count() or 1))
env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
procs = [subprocess.Popen([sys.executable, SCRIPT, "--worker", str(k), "--nworkers", str(n)], env=env,
                          stdout=open(f"/kaggle/working/results/stdout_w{k}.txt", "a"), stderr=subprocess.STDOUT) for k in range(n)]
jobs = json.load(open("/kaggle/working/results/jobs.json"))
nt, nc = sum(j["type"] == "tune" for j in jobs), sum(j["type"] == "cell" for j in jobs)
while any(p.poll() is None for p in procs):
    time.sleep(300)
    print(time.strftime("%H:%M"), f"tuning {len(glob.glob('/kaggle/working/results/tuning/*.json'))}/{nt}",
          f"cells {len(glob.glob('/kaggle/working/results/cells/*.npz'))}/{nc}", flush=True)
print("".join(open("/kaggle/working/results/run_log.txt", encoding="utf-8").readlines()[-10:]))
print("FAILED jobs:", [os.path.basename(f) for f in glob.glob("/tmp/pm07work/claims/*.failed")] or "none")"""))
C.append(nbf.v4.new_code_cell("""subprocess.run([sys.executable, SCRIPT, "--analyse"], check=True)   # 5-20 min
from IPython.display import Markdown, display
display(Markdown(open("/kaggle/working/results/SUMMARY.md", encoding="utf-8").read()))"""))
C.append(nbf.v4.new_code_cell("""import shutil
os.makedirs("/kaggle/working/results/tune_partial", exist_ok=True)
for f in glob.glob("/tmp/pm07work/tune_partial/*.json"): shutil.copy2(f, "/kaggle/working/results/tune_partial/")
shutil.make_archive("/kaggle/working/results_pm07", "zip", "/kaggle/working/results")
print("Download results_pm07.zip from the Output tab and send it back.")"""))
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["kaggle"] = {"accelerator": "none", "isInternetEnabled": True, "isGpuEnabled": False}
nbf.write(nb, os.path.join(HERE, "pm07_kaggle.ipynb"))
print("wrote pm07_kaggle.ipynb with", len(C), "cells")
