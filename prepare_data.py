"""Build X.npy / y.npy in this folder from the authors' data.
Clone https://github.com/GlitterinTechRnD/ConvSpec next to this folder (../ConvSpec) and check out
commit 706ac03567cc6897f588cd69a72893eeb8c5218e. The authors' data and code are not redistributed (academic non-commercial licence)."""
import os, hashlib, pandas as pd, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
f = "../ConvSpec/SVR&DFNN models for biomaker analysis/Blood_glucose_spectral_datasets_multi_participents.xlsx"
h = hashlib.sha256(open(f, "rb").read()).hexdigest(); print("sha256", h)
assert h == "a2d59e0316f201a293340a86591ab7fe806c2698e184385465e760b2f7b94f3e", "unexpected data file"
d = pd.read_excel(f, header=0, index_col=0)
np.save("X.npy", d.iloc[:, :-1].values.astype(float)); np.save("y.npy", d.iloc[:, -1].values.astype(float)); print(d.shape)
