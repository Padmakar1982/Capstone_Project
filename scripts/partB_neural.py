"""Stage 3 PyTorch MLP challenger. Requires torch and completed Stage 2."""
from pathlib import Path
import json,joblib,numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score,precision_score,recall_score
from src.model_utils import business_cost
ROOT=Path(__file__).resolve().parents[1]; DATA=ROOT/'data'; MODELS=ROOT/'models'; REPORTS=ROOT/'reports'; SEED=42
np.random.seed(SEED); torch.manual_seed(SEED); torch.use_deterministic_algorithms(True,warn_only=True)
train=pd.read_csv(DATA/'train.csv'); test=pd.read_csv(DATA/'test.csv'); y=train.cancelled.to_numpy(); yt=test.cancelled.to_numpy()
pipe=joblib.load(MODELS/'cancel_pipeline.joblib'); features=pipe.named_steps['features']; pre=pipe.named_steps['preprocess']; A=pre.transform(features.transform(train.drop(columns=['cancelled']))); T=pre.transform(features.transform(test.drop(columns=['cancelled']))); A=A.toarray() if hasattr(A,'toarray') else A; T=T.toarray() if hasattr(T,'toarray') else T
ix=np.arange(len(y)); tr,va=train_test_split(ix,test_size=.2,stratify=y,random_state=SEED)
class CancelMLP(nn.Module):
 def __init__(self,n):
  super().__init__(); self.net=nn.Sequential(nn.Linear(n,64),nn.BatchNorm1d(64),nn.ReLU(),nn.Linear(64,32),nn.BatchNorm1d(32),nn.ReLU(),nn.Linear(32,1)); self.apply(self.init)
 @staticmethod
 def init(m):
  if isinstance(m,nn.Linear): nn.init.kaiming_normal_(m.weight,nonlinearity='relu'); nn.init.zeros_(m.bias)
 def forward(self,x): return self.net(x).squeeze(1)
model=CancelMLP(A.shape[1]); formula=(A.shape[1]*64+64)+(64*32+32)+(32*1+1)+2*64+2*32; actual=sum(p.numel() for p in model.parameters()); assert formula==actual
pos=(y[tr]==0).sum()/(y[tr]==1).sum(); lossfn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos,dtype=torch.float32)); opt=torch.optim.Adam(model.parameters(),lr=1e-3); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=3)
loader=DataLoader(TensorDataset(torch.tensor(A[tr],dtype=torch.float32),torch.tensor(y[tr],dtype=torch.float32)),batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(SEED)); xv=torch.tensor(A[va],dtype=torch.float32); yv=y[va]
history=[]; best=-1; wait=0
for epoch in range(1,61):
 model.train(); losses=[]
 for xb,yb in loader:
  opt.zero_grad(); logits=model(xb); loss=lossfn(logits,yb); loss.backward(); opt.step(); losses.append(loss.item())
 model.eval()
 with torch.no_grad(): pv=torch.sigmoid(model(xv)).numpy()
 ap=average_precision_score(yv,pv); lr=opt.param_groups[0]['lr']; history.append([epoch,np.mean(losses),ap,lr]); sched.step(ap)
 if ap>best+1e-5: best=ap; wait=0; torch.save(model.state_dict(),MODELS/'cancel_mlp.pt')
 else: wait+=1
 if wait>=8: break
fresh=CancelMLP(A.shape[1]); fresh.load_state_dict(torch.load(MODELS/'cancel_mlp.pt',weights_only=True)); fresh.eval(); model.load_state_dict(torch.load(MODELS/'cancel_mlp.pt',weights_only=True)); model.eval()
with torch.no_grad(): assert np.allclose(model(xv).numpy(),fresh(xv).numpy(),atol=1e-6); pn=torch.sigmoid(model(torch.tensor(T,dtype=torch.float32))).numpy()
th=json.loads((MODELS/'cancel_threshold.json').read_text())['threshold']; zn=pn>=th; neural=[average_precision_score(yt,pn),recall_score(yt,zn),precision_score(yt,zn),business_cost(yt,pn,th)[0]]
pt=pipe.predict_proba(test.drop(columns=['cancelled']))[:,1]; zt=pt>=th; tree=[average_precision_score(yt,pt),recall_score(yt,zt),precision_score(yt,zt),business_cost(yt,pt,th)[0]]
comp=pd.DataFrame([['Stage 2 pipeline',*tree],['PyTorch MLP',*neural]],columns=['model','pr_auc','recall','precision','cost_inr_per_1000']); winner=comp.sort_values(['cost_inr_per_1000','pr_auc'],ascending=[True,False]).iloc[0]['model']
report=f'''# Part B Stage 3: Neural Challenger\n\nArchitecture: input -> Linear(64) -> BatchNorm -> ReLU -> Linear(32) -> BatchNorm -> ReLU -> Linear(1). He initialization is applied to linear layers. Parameter count formula/library: **{formula}/{actual}** (assertion passed). BCEWithLogitsLoss uses positive-class weight {pos:.4f}; Adam optimizer; batch size 256.\n\n## Epoch history\n{pd.DataFrame(history,columns=['epoch','train_loss','val_pr_auc','learning_rate']).to_markdown(index=False)}\n\nEarly stopping triggered at epoch **{history[-1][0]}** with patience 8 and cap 60. Scheduler changes are shown in the learning-rate column. Checkpoint reload logits agree within 1e-6.\n\n## Same-test comparison at Stage 2 threshold {th:.2f}\n{comp.to_markdown(index=False)}\n\n## Recommendation (<=150 words)\nServe **{winner}** because it gives the better operating-cost-first result on the untouched test set, with PR-AUC used as the imbalance-aware accuracy check. The Stage 2 tree pipeline offers stronger feature-level interpretability through SHAP and simpler operational debugging; the MLP can capture nonlinear interactions but is harder to explain and depends on a fixed preprocessing artifact. Retain the challenger only if its cost improvement is material and stable under monitoring; otherwise prefer the Stage 2 pipeline for transparency, lower deployment complexity and easier incident diagnosis.\n'''
REPORTS.mkdir(exist_ok=True); (REPORTS/'partB_neural_challenger.md').write_text(report)
print(f'NEURAL FINAL: epochs={history[-1][0]} params={actual} served={winner}')
