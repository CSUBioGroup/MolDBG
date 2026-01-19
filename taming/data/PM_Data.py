import os
import json
import random
import numpy as np
from torch.utils.data import Dataset

class CustomBase(Dataset):
    def __init__(self, *args, **kwargs):
        super().__init__() 
        self.data = []
        self.data_seed=56

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        example = self.data[i]
        return example

class DataTrain(CustomBase):
    def __init__(self, training_list_file):
        super().__init__()

        random.seed(self.data_seed)
        with open(training_list_file, "r") as f:
            self.data = json.load(f)
        random.shuffle(self.data)

        
class DataVal(CustomBase):
    def __init__(self, val_list_file):
        super().__init__()

        random.seed(self.data_seed)
        with open(val_list_file, "r") as f:
            self.data = json.load(f)
        random.shuffle(self.data)
