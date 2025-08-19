
import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from torch.utils.data import DataLoader
import random
from model import *


cwd = os.getcwd()
Load = True
# Load = False
SL, SW, Ds = 60, 10, 2
device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
# path = 'data/0 Drive Cycle'
path = '/mnt/data1/abdikhab_AllData/Backup/Reorganized Tesla data xcels/data/0 Drive Cycle'
files = os.listdir(os.path.join(cwd,'data'))
shuffle, batch_size, epoch = True, 256, 40

hidden_size, input_size, num_layers = 512, 6, 32

# pathx = r'data/0 Drive Cycle/X0.xlsx'
pathx = '/mnt/data1/abdikhab_AllData/Backup/Reorganized Tesla data xcels/data/0 Drive Cycle/X0.xlsx'
pathy = '/mnt/data1/abdikhab_AllData/Backup/Reorganized Tesla data xcels/data/0 Drive Cycle/Y0.xlsx'
SOCestimator = SOC(input_size, hidden_size,num_layers, 1, device).to(device)
criterion = nn.MSELoss()  # For classification tasks
optimizer = optim.Adam(SOCestimator.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.25)
if Load:
    X = pd.read_excel(pathx)
    X['dt'] = np.diff(X['Time'],prepend=X['Time'][0])
    X['Energy'] = X['Voltage']*X['Current']
    X['Power'] = X['Energy']/(X['dt']+ 1e-6)
    X= X.drop(columns='Time').to_numpy()
    Y = pd.read_excel(pathy).drop(columns='Time').to_numpy()
    dataset_xy = dataset(X, Y, SL, SW, Ds,path, device)


else:
    dataset_xy = dataset(None, None, SL, SW, Ds,path, device)

dataset_size = len(dataset_xy)
indices = list(range(dataset_size))
if shuffle :
    random.seed(40)
    random.shuffle(indices)
train_indices, val_indices = indices[:int(dataset_size*0.8)], indices[int(dataset_size*0.8):]
train_sampler = SubsetRandomSampler(train_indices)
valid_sampler = SubsetRandomSampler(val_indices)
trainset = DataLoader(dataset_xy, batch_size=batch_size, 
                                           sampler=train_sampler)
testset = DataLoader(dataset_xy, batch_size=batch_size,
                                                sampler=valid_sampler)



train(SOCestimator,trainset, testset, criterion,optimizer, scheduler, epoch)
print("Training Done")
evaluate(SOCestimator, testset)
print("Evaluation Done")