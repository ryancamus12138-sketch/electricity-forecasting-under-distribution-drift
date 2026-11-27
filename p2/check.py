import sys
import pandas as pd
from demand_features import build_table, feature_names, check_no_leakage

df = pd.read_csv(sys.argv[1], parse_dates=["timestamp"], index_col="timestamp").sort_index()
t = build_table(df)
print(len(feature_names(t)), "features")
print("no leakage:", check_no_leakage(df, "2014-06-02"))