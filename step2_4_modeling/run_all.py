"""
run_all.py - run Steps 2-4 in order.

    python run_all.py           # sentiment -> regression -> Random Forest + SHAP
    python run_all.py --xgb     # also run the optional XGBoost check
"""
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import step2_sentiment
import step3_regression
import step4_validation

for name, step in [("Step 2: sentiment", step2_sentiment),
                   ("Step 3: regression (main method)", step3_regression),
                   ("Step 4: Random Forest + SHAP (validation)", step4_validation)]:
    t = time.time()
    print("\n" + "=" * 70 + f"\n{name}\n" + "=" * 70)
    step.main()
    print(f"[done in {time.time() - t:.0f}s]")
print("\nAll outputs are in the 'outputs' folder.")
