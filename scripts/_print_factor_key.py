import pandas as pd
p = r"C:\Users\3SOBS\Desktop\AI论文比赛\results\factor_tw\factorial_contrasts.csv"
df = pd.read_csv(p)
keep = df["contrast"].isin([
    "T_on_minus_off", "W_on_minus_off", "both_minus_none", "both_minus_T", "interaction_TW",
    "T_increment_GPP_minus_APAR", "W_increment_GPP_minus_APAR", "both_increment_GPP_minus_APAR",
])
sub = df[keep].copy()
for c in ("diff", "ci025", "ci975"):
    sub[c] = sub[c].map(lambda x: f"{x:.1f}")
print(sub[["protocol", "cutoff", "carbon", "contrast", "scheme", "diff", "ci025", "ci975", "share_boot_lt0"]].to_string(index=False))
