import argparse
import collections
import re
import time
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset


class Recurrent(nn.Module):
    def __init__(self,vocab=3000,kind='GRU',layers=1,bidirectional=False,hidden=48):
        super().__init__()
        self.embedding=nn.Embedding(vocab,32,padding_idx=0)
        layer={'RNN':nn.RNN,'LSTM':nn.LSTM,'GRU':nn.GRU}[kind]
        self.rnn=layer(32,hidden,batch_first=True,num_layers=layers,bidirectional=bidirectional)
        self.fc=nn.Linear(hidden*(2 if bidirectional else 1),2)

    def forward(self,x):
        lengths=(x!=0).sum(1).clamp(min=1)
        emb=self.embedding(x)
        packed=nn.utils.rnn.pack_padded_sequence(emb,lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,hidden=self.rnn(packed)
        if isinstance(hidden,tuple):
            hidden=hidden[0]
        if self.rnn.bidirectional:
            h=torch.cat((hidden[-2],hidden[-1]),dim=1)
        else:
            h=hidden[-1]
        return self.fc(h)


class MemoryModel(nn.Module):
    def __init__(self,kind):
        super().__init__()
        cls={'RNN':nn.RNN,'LSTM':nn.LSTM,'GRU':nn.GRU}[kind]
        self.rnn=cls(1,24,batch_first=True)
        self.head=nn.Linear(24,2)

    def forward(self,x):
        _,h=self.rnn(x)
        if isinstance(h,tuple):
            h=h[0]
        return self.head(h[-1])


def memory_task(kind,steps=12,epochs=5):
    torch.manual_seed(42)
    model=MemoryModel(kind)
    x=torch.zeros(256,steps,1)
    y=torch.randint(0,2,(256,))
    x[:,0,0]=y.float()*2-1
    x[:,1:,0]=torch.randn(256,steps-1)*0.05
    opt=torch.optim.Adam(model.parameters(),lr=0.01)
    start=time.perf_counter()
    for epoch in range(epochs):
        opt.zero_grad()
        loss=nn.functional.cross_entropy(model(x),y)
        loss.backward()
        raw=torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0)
        opt.step()
    accuracy=(model(x).argmax(1)==y).float().mean().item()
    gradient_norm=raw.item()
    print(f'task=memory,kind={kind},accuracy={accuracy:.3f},gradient_norm={gradient_norm:.4f},time_s={time.perf_counter()-start:.2f}')
    return accuracy,gradient_norm


def tokenize(text):
    return re.findall(r'[a-z]+',text.lower())


def sentiment_data(n=1600):
    from datasets import load_dataset
    data=load_dataset('stanfordnlp/imdb')
    train=list(data['train'].shuffle(seed=42).select(range(n)))
    test=list(data['test'].shuffle(seed=42).select(range(400)))
    counts=collections.Counter(w for row in train for w in tokenize(row['text']))
    vocab={w:i+2 for i,(w,_) in enumerate(counts.most_common(2998))}
    def tensorize(rows):
        xs=[]
        ys=[]
        for row in rows:
            ids=[vocab.get(w,1) for w in tokenize(row['text'])[:100]]
            xs.append(ids+[0]*(100-len(ids)))
            ys.append(row['label'])
        return TensorDataset(torch.tensor(xs),torch.tensor(ys))
    return tensorize(train),tensorize(test)


def benchmark(kind,layers,bidir,train,test,epochs=2):
    torch.manual_seed(42)
    model=Recurrent(kind=kind,layers=layers,bidirectional=bidir)
    opt=torch.optim.Adam(model.parameters(),lr=0.002)
    start=time.perf_counter()
    for _ in range(epochs):
        model.train()
        for x,y in DataLoader(train,batch_size=32,shuffle=True):
            opt.zero_grad()
            nn.functional.cross_entropy(model(x),y).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            opt.step()
    model.eval()
    correct=0
    with torch.no_grad():
        for x,y in DataLoader(test,batch_size=64):
            correct+=(model(x).argmax(1)==y).sum().item()
    accuracy=correct/len(test)
    parameters=sum(p.numel() for p in model.parameters())
    elapsed=time.perf_counter()-start
    print(f'kind={kind},layers={layers},bidirectional={bidir},accuracy={accuracy:.3f},params={parameters},time_s={elapsed:.2f}')
    return accuracy,parameters,elapsed


def plot_benchmarks(memory,sentiment):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig = plt.figure(figsize=(12,6.5),layout='constrained')
    memory_panel,sentiment_panel = fig.subfigures(2,1,height_ratios=[1,1.35])
    memory_panel.suptitle('Memory task')
    sentiment_panel.suptitle('IMDb sentiment classification')
    groups = (
        (memory_panel.subplots(1,2),memory,('Accuracy','Gradient norm'),('.1%','.4f')),
        (sentiment_panel.subplots(1,3),sentiment,('Test accuracy','Parameters','Elapsed seconds'),('.1%',',d','.2f')),
    )
    for axes, results, labels, formats in groups:
        positions = range(len(results))
        for index, (ax, label, number_format) in enumerate(zip(axes,labels,formats)):
            values = [result[index] for result in results.values()]
            bars = ax.barh(positions,values)
            ax.set_yticks(positions, list(results) if index==0 else ['']*len(results))
            ax.invert_yaxis()
            ax.set_xlabel(label)
            ax.bar_label(bars,labels=[format(value,number_format) for value in values],padding=3)
            if index==0:
                ax.set_xlim(0,1)
                ax.xaxis.set_major_formatter(PercentFormatter(1))
            else:
                ax.set_xlim(0,max(values)*1.3 or 1)
    fig.savefig('recurrent_model_benchmarks.png',dpi=130)
    plt.close(fig)
    print('saved=recurrent_model_benchmarks.png')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--demo',action='store_true')
    p.add_argument('--epochs',type=int,default=2)
    args=p.parse_args()
    memory={kind: memory_task(kind,epochs=2 if args.demo else 5)
            for kind in ('RNN','LSTM','GRU')}
    if args.demo:
        sample=torch.tensor([[2,3,4,0,0],[3,2,0,0,0]])
        for kind in ('RNN','LSTM','GRU'):
            model=Recurrent(kind=kind,layers=2,bidirectional=True)
            assert model(sample).shape==(2,2)
            print(f'kind={kind},masked_forward=passed,parameters={sum(p.numel() for p in model.parameters())}')
        return
    train,test=sentiment_data()
    configurations = [
        ('RNN','RNN',1,False), ('LSTM','LSTM',1,False), ('GRU','GRU',1,False),
        ('GRU (2 layers)','GRU',2,False), ('GRU (bidirectional)','GRU',1,True),
    ]
    sentiment = {name: benchmark(kind,layers,bidir,train,test,args.epochs)
                 for name,kind,layers,bidir in configurations}
    plot_benchmarks(memory,sentiment)


if __name__=='__main__':
    main()
