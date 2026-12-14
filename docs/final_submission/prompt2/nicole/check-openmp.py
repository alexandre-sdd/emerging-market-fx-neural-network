import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
rng = np.random.default_rng(0)
X = rng.normal(size=(1500,15))
y = rng.normal(size=1500)
print("libraries imported; torch threads",torch.get_num_threads(),flush=True)
m = torch.nn.Sequential(torch.nn.Linear(15, 16),torch.nn.ReLU(),torch.nn.Linear(16, 1))
opt=torch.optim.Adam(m.parameters())
data=torch.tensor(X[:32],dtype=torch.float32)
torch.nn.HuberLoss()(m(data).squeeze(),torch.tensor(y[:32],dtype=torch.float32)).backward()
opt.step()
print("torch fit ran",flush=True)
r = Ridge(alpha=10).fit(X,y)
print("ridge fit ran",flush=True)
m = XGBRegressor(n_estimators=500,learning_rate=0.03,max_depth=3,subsample=0.8,colsample_bytree=0.8,min_child_weight=20,
                 reg_lambda=5.0,early_stopping_rounds=20,random_state=0,n_jobs=-1,tree_method="hist")
m.fit(X[:1000],y[:1000],eval_set=[(X[1000:],y[1000:])],verbose=False)
print("xgboost fit ran",m.best_iteration,flush=True)
