import pandas as pd, yaml
from src.preprocessing import clean_dataset

cfg = yaml.safe_load(open("config_adult.yaml"))
df = clean_dataset(pd.read_csv(cfg["data"]["path"]), cfg["diagnostics"])
print("rows:", len(df))
for col in ["workclass", "occupation", "native_country"]:
    print(f"\n{col}: {df[col].isna().sum()} missing")
    print(df[col].value_counts(dropna=False).head(5))