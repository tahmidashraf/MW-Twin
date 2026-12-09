"""Replace the C4 rows of main.csv and collusion.csv with the rerun after the twin-uncertainty fix."""
import pandas as pd
for base, new in (("main", "main_c4"), ("collusion", "collusion_c4")):
    a = pd.read_csv(f"../results/old_v2/{base}.csv")
    b = pd.read_csv(f"../results/{new}.csv")
    a = a[a.config != "C4"]
    out = pd.concat([a, b[a.columns.intersection(b.columns)]], ignore_index=True)
    out.to_csv(f"../results/{base}.csv", index=False)
    print(base, len(out))
