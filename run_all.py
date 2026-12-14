"""
Run every phase in order, from the project folder:

    python run_all.py

Phase 6c (CatBoost) is the longest step, about 2.5 hours. To skip it,
put a # in front of its line in the list below.
Charts are saved as PNG files instead of being shown in windows.
"""
import os
import subprocess
import sys
import time

phases = [
    "phase0_environment_setup",
    "phase1_data_audit",
    "phase2_airport_fix",
    "phase3_clean_split",
    "phase4_preprocessing",
    "phase5_regression_models",
    "phase6_classification_models",
    "phase6b_feature_engineering",
    "phase6c_catboost",
    "phase7_final_test",
    "phase8_model_export",
    "phase9_presentation_charts",
]

# The pinned library versions (requirements.txt) exist for Python 3.10 to 3.13
if sys.version_info < (3, 10) or sys.version_info >= (3, 14):
    print("This project needs Python 3.10 to 3.13 (3.13 recommended); this is Python",
          sys.version.split()[0])
    print("On Windows, after installing Python 3.13:  py -3.13 -m pip install -r requirements.txt")
    print("                                           py -3.13 run_all.py")
    sys.exit(1)

settings = dict(os.environ)
settings["MPLBACKEND"] = "Agg"    # save the charts, do not open windows

for name in phases:
    print("=" * 70)
    print("Running", name)
    start = time.time()
    result = subprocess.run([sys.executable, "src/" + name + ".py"], env=settings)
    if result.returncode != 0:
        print("Stopped: " + name + " failed. Fix the error above and run again.")
        sys.exit(1)
    print(name, "finished in", round((time.time() - start) / 60, 1), "min")

print("All phases finished. Outputs: data/outputs/ and model/")