import argparse
import collections
import random
import re
import time
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset


def tokens(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?",text.lower())


def corrupt(text,p=0.15):
    words=text.split()
    for i,word in enumerate(words):
        if len(word)>3 and random.random()<p:
            j=random.randrange(len(word)-1)
            words[i]=word[:j]+word[j+1]+word[j]+word[j+2:]
    return ' '.join(words)


class News(Dataset):
    def __init__(self,rows,vocab,length=64,noise=False):
        self.rows=rows
        self.vocab=vocab
        self.length=length
        self.noise=noise

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        text=corrupt(row['text']) if self.noise else row['text']
        ids=[self.vocab.get(w,1) for w in tokens(text)[:self.length]]
        ids=ids+[0]*(self.length-len(ids))
        return torch.tensor(ids),torch.tensor(row['label'])


class TextCNN(nn.Module):
    def __init__(self,vocab_size,mode='cnn'):
        super().__init__()
        self.mode=mode
        self.emb=nn.Embedding(vocab_size,64,padding_idx=0)
        if mode!='mean':
            self.convs=nn.ModuleList([nn.Conv1d(64,64,k,padding='same') for k in (3,5,7)])
        self.gate=nn.Conv1d(64,64,1) if mode=='gated' else None
        width=64 if mode=='mean' else 192
        self.head=nn.Linear(width,4)

    def forward(self,x):
        z=self.emb(x)
        if self.mode=='mean':
            mask=(x!=0).unsqueeze(-1)
            pooled=(z*mask).sum(1)/mask.sum(1).clamp(min=1)
        else:
            z=z.transpose(1,2)
            if self.gate is not None:
                z=z*torch.sigmoid(self.gate(z))
            pooled=torch.cat([torch.relu(conv(z)).amax(-1) for conv in self.convs],dim=1)
        return self.head(pooled)


def build_vocab(rows,limit=10000):
    counts=collections.Counter(w for row in rows for w in tokens(row['text']))
    return {w:i+2 for i,(w,_) in enumerate(counts.most_common(limit))}


def experiment(mode,train,test,vocab,epochs):
    torch.manual_seed(42)
    model=TextCNN(len(vocab)+2,mode)
    opt=torch.optim.Adam(model.parameters(),lr=0.001)
    for epoch in range(epochs):
        model.train()
        for x,y in DataLoader(News(train,vocab),batch_size=64,shuffle=True):
            opt.zero_grad()
            loss=nn.functional.cross_entropy(model(x),y)
            loss.backward()
            opt.step()
    model.eval()
    accuracies=[]
    for noisy in (False,True):
        correct=total=0
        with torch.no_grad():
            for x,y in DataLoader(News(test,vocab,noise=noisy),batch_size=128):
                correct+=(model(x).argmax(1)==y).sum().item()
                total+=len(y)
        accuracy=correct/total
        accuracies.append(accuracy)
        print(f'model={mode},spelling_noise={noisy},accuracy={accuracy:.3f}')
    return accuracies


def plot_accuracy(results):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    modes = {'mean': 'Mean-pooled embeddings', 'cnn': 'Multi-kernel CNN', 'gated': 'Gated CNN'}
    positions = np.arange(len(modes))
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    for index, (offset,label) in enumerate(((-0.18,'Clean text'),(0.18,'With spelling noise'))):
        values = [results[mode][index] for mode in modes]
        bars = ax.bar(positions+offset, values, width=0.36, label=label)
        ax.bar_label(bars, labels=[f'{value:.1%}' for value in values], padding=3)
    ax.set_xticks(positions, modes.values())
    ax.set(title='AG News accuracy with and without typos', ylabel='Test accuracy', ylim=(0,1.1))
    ax.set_yticks([0,0.25,0.50,0.75,1])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(loc='upper left')
    fig.savefig('ag_news_accuracy.png', dpi=130)
    plt.close(fig)
    print('saved=ag_news_accuracy.png')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--demo',action='store_true')
    p.add_argument('--epochs',type=int,default=2)
    args=p.parse_args()
    random.seed(42)
    if args.demo:
        sample=torch.randint(0,50,(4,64))
        for mode in ('mean','cnn','gated'):
            model=TextCNN(50,mode)
            assert model(sample).shape==(4,4)
            print(f'model={mode},parameters={sum(p.numel() for p in model.parameters())},shape={tuple(model(sample).shape)}')
        print('noise_example='+corrupt('Science technology markets and sports updates',1))
        return
    from datasets import load_dataset
    data=load_dataset('fancyzhx/ag_news')
    train=list(data['train'].shuffle(seed=42).select(range(4000)))
    test=list(data['test'].shuffle(seed=42).select(range(1000)))
    vocab=build_vocab(train)
    results = {mode: experiment(mode,train,test,vocab,args.epochs)
               for mode in ('mean','cnn','gated')}
    plot_accuracy(results)


if __name__=='__main__':
    main()
