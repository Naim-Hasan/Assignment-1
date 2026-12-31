"""
Assignment 2: Privacy-Preserving Federated Learning for ECG Arrhythmia Classification
Dataset: ECG5000 (UCR time-series archive)
Experiments: FedAvg IID, FedAvg Non-IID (Dirichlet label skew), centralized reference.
"""
import argparse, copy, io, os, random, urllib.request, zipfile
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, average_precision_score)

URL = "https://www.timeseriesclassification.com/Downloads/ECG5000.zip"
SEED = 42

def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def load_ecg5000(data_dir):
    """Download and load the official UCR ECG5000 train/test TSV files."""
    os.makedirs(data_dir, exist_ok=True)
    archive=os.path.join(data_dir,"ECG5000.zip")
    if not os.path.exists(archive):
        print("Downloading ECG5000 dataset...")
        urllib.request.urlretrieve(URL,archive)
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        train_name=next(n for n in names if n.lower().endswith("ecg5000_train.tsv"))
        test_name=next(n for n in names if n.lower().endswith("ecg5000_test.tsv"))
        train=pd.read_csv(z.open(train_name),sep=r"\s+",header=None)
        test=pd.read_csv(z.open(test_name),sep=r"\s+",header=None)
    df=pd.concat([train,test],ignore_index=True)
    y=df.iloc[:,0].astype(int).to_numpy()
    X=df.iloc[:,1:].astype(float).to_numpy()
    # UCR samples are fixed-length; reject non-finite rows and standardize each beat.
    good=np.isfinite(X).all(axis=1)
    X,y=X[good],y[good]
    X=(X-X.mean(axis=1,keepdims=True))/(X.std(axis=1,keepdims=True)+1e-8)
    return X.astype(np.float32),y

class ECGCNN(nn.Module):
    def __init__(self,n_classes):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv1d(1,16, kernel_size=7,padding=3),nn.BatchNorm1d(16),nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16,32,kernel_size=5,padding=2),nn.BatchNorm1d(32),nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32,64,kernel_size=3,padding=1),nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Dropout(.2),nn.Linear(64,n_classes))
    def forward(self,x): return self.classifier(self.features(x))

def make_clients(y, n_clients, mode, alpha=.5, seed=SEED):
    """Return client index shards; IID is stratified, Non-IID uses Dirichlet label skew."""
    rng=np.random.default_rng(seed)
    indices=np.arange(len(y)); shards=[[] for _ in range(n_clients)]
    if mode=="iid":
        # Shuffle each class and distribute evenly to preserve approximate class balance.
        for cls in np.unique(y):
            ids=indices[y==cls]; rng.shuffle(ids)
            for j,part in enumerate(np.array_split(ids,n_clients)): shards[j].extend(part.tolist())
    else:
        # Dirichlet allocation independently per class; retry to avoid empty clients.
        for _ in range(100):
            shards=[[] for _ in range(n_clients)]
            for cls in np.unique(y):
                ids=indices[y==cls]; rng.shuffle(ids)
                proportions=rng.dirichlet(np.repeat(alpha,n_clients))
                cuts=(np.cumsum(proportions)*len(ids)).astype(int)[:-1]
                for j,part in enumerate(np.split(ids,cuts)): shards[j].extend(part.tolist())
            if min(map(len,shards))>5: break
    return [np.asarray(s,dtype=int) for s in shards if len(s)>0]

def local_train(model, X, y, idx, epochs, batch_size, lr, device):
    # A client receives its own shard only; the central raw-data collection is not used in aggregation.
    tr,va=train_test_split(idx,test_size=.15,random_state=SEED,stratify=y[idx] if len(np.unique(y[idx]))>1 else None)
    loader=DataLoader(TensorDataset(torch.tensor(X[tr,None]),torch.tensor(y[tr])),
                      batch_size=batch_size,shuffle=True)
    model.train(); opt=torch.optim.Adam(model.parameters(),lr=lr); loss_fn=nn.CrossEntropyLoss()
    for _ in range(epochs):
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device); opt.zero_grad()
            loss=loss_fn(model(xb),yb); loss.backward(); opt.step()
    return copy.deepcopy(model.state_dict()),len(tr)

def fedavg(states,counts):
    total=sum(counts); result={}
    for key in states[0]:
        if states[0][key].is_floating_point():
            result[key]=sum(s[key]*n for s,n in zip(states,counts))/total
        else: result[key]=states[0][key].clone()
    return result

def evaluate(model,X,y,device,classes):
    model.eval()
    with torch.no_grad():
        logits=model(torch.tensor(X[:,None]).to(device)).cpu().numpy()
    pred=logits.argmax(axis=1); probs=torch.softmax(torch.tensor(logits),dim=1).numpy()
    result={"accuracy":accuracy_score(y,pred),
      "precision_macro":precision_score(y,pred,average="macro",zero_division=0),
      "precision_weighted":precision_score(y,pred,average="weighted",zero_division=0),
      "recall_macro":recall_score(y,pred,average="macro",zero_division=0),
      "recall_weighted":recall_score(y,pred,average="weighted",zero_division=0),
      "f1_macro":f1_score(y,pred,average="macro",zero_division=0),
      "f1_weighted":f1_score(y,pred,average="weighted",zero_division=0)}
    try:
        result["roc_auc_ovr_macro"]=roc_auc_score(y,probs,labels=np.arange(len(classes)),multi_class="ovr",average="macro")
        result["pr_auc_macro"]=average_precision_score(label_binarize(y,classes=np.arange(len(classes))),probs,average="macro")
    except ValueError: result["roc_auc_ovr_macro"]=result["pr_auc_macro"]=float("nan")
    return result,pred,probs

def run_federated(Xtr,ytr,Xte,yte,classes,mode,args,device):
    shards=make_clients(ytr,args.clients,mode,args.alpha)
    global_model=ECGCNN(len(classes)).to(device); history=[]; state=global_model.state_dict()
    for rnd in range(1,args.rounds+1):
        selected=np.random.choice(len(shards),max(1,int(args.fraction*len(shards))),replace=False)
        states,counts=[],[]
        for cid in selected:
            client=ECGCNN(len(classes)).to(device); client.load_state_dict(state)
            s,n=local_train(client,Xtr,ytr,shards[cid],args.local_epochs,args.batch_size,args.lr,device)
            states.append(s);counts.append(n)
        state=fedavg(states,counts); global_model.load_state_dict(state)
        metrics,_,_=evaluate(global_model,Xte,yte,device,classes)
        history.append({"round":rnd,**metrics})
        print(f"{mode.upper()} round {rnd:02d}: accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['f1_macro']:.4f}")
    return global_model,pd.DataFrame(history),shards

def run_centralized(Xtr,ytr,Xte,yte,classes,args,device):
    model=ECGCNN(len(classes)).to(device)
    loader=DataLoader(TensorDataset(torch.tensor(Xtr[:,None]),torch.tensor(ytr)),
                      batch_size=args.batch_size,shuffle=True)
    opt=torch.optim.Adam(model.parameters(),lr=args.lr); loss_fn=nn.CrossEntropyLoss()
    # Match approximate total local training exposure: rounds x local epochs.
    for epoch in range(args.rounds*args.local_epochs):
        model.train()
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device);opt.zero_grad()
            loss=loss_fn(model(xb),yb);loss.backward();opt.step()
    metrics,pred,probs=evaluate(model,Xte,yte,device,classes)
    return model,metrics,pred,probs

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",default="data");p.add_argument("--output-dir",default="results")
    p.add_argument("--clients",type=int,default=5);p.add_argument("--rounds",type=int,default=20)
    p.add_argument("--local-epochs",type=int,default=2);p.add_argument("--fraction",type=float,default=1.0)
    p.add_argument("--alpha",type=float,default=.3);p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--lr",type=float,default=.001);p.add_argument("--seed",type=int,default=SEED)
    args=p.parse_args();seed_everything(args.seed);os.makedirs(args.output_dir,exist_ok=True)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X,y=load_ecg5000(args.data_dir);classes=np.unique(y)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=args.seed,stratify=y)
    # Hold out test data before client allocation; client validation is created inside local training.
    print(f"Dataset: {X.shape}, classes={classes}, device={device}")
    results={}
    for mode in ["iid","noniid"]:
        model,hist,shards=run_federated(Xtr,ytr,Xte,yte,classes,mode,args,device)
        hist.to_csv(os.path.join(args.output_dir,f"fedavg_{mode}_round_metrics.csv"),index=False)
        metrics,pred,probs=evaluate(model,Xte,yte,device,classes);results[f"FedAvg {mode.upper()}"]=metrics
        np.save(os.path.join(args.output_dir,f"confusion_{mode}.npy"),confusion_matrix(yte,pred,labels=classes))
        with open(os.path.join(args.output_dir,f"report_{mode}.txt"),"w") as f:
            f.write(classification_report(yte,pred,labels=classes,zero_division=0))
    _,metrics,pred,probs=run_centralized(Xtr,ytr,Xte,yte,classes,args,device)
    results["Centralized"]=metrics
    pd.DataFrame(results).T.to_csv(os.path.join(args.output_dir,"comparison.csv"))
    # Learning curves
    plt.figure()
    for mode in ["iid","noniid"]:
        h=pd.read_csv(os.path.join(args.output_dir,f"fedavg_{mode}_round_metrics.csv"))
        plt.plot(h["round"],h["accuracy"],label=f"FedAvg {mode.upper()} accuracy")
        plt.plot(h["round"],h["f1_macro"],linestyle="--",label=f"FedAvg {mode.upper()} Macro F1")
    plt.xlabel("Communication round");plt.ylabel("Test score");plt.title("Federated learning dynamics")
    plt.legend();plt.tight_layout();plt.savefig(os.path.join(args.output_dir,"learning_curves.png"),dpi=160)
    print("\nFinal comparison:\n",pd.DataFrame(results).T.round(4))
    print(f"\nSaved outputs in: {args.output_dir}")
if __name__=="__main__": main()
