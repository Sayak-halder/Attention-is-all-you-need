import torch 
from torch.utils.data import Dataset

class DummyTranslationDataset(Dataset):
    def __init__(self,num_samples=10,seq_len=5,vocab_size=20):
        self.data=[]
        for _ in range(num_samples):
            src=torch.randint(1,vocab_size-1,(seq_len,))
            trg=src.clone()
            self.data.append((src,trg))

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self,idx):
        return self.data[idx]