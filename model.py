import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import os
from ConvLSTM import ConvLSTMCell

class SOC(nn.Module):
    def __init__(self, input_size, hidden_size,num_layer, output_size, device):
        super(SOC, self).__init__()
        self.LN = nn.LayerNorm(input_size)
        # self.LN = nn.BatchNorm1d(30)
        self.FC0 = nn.Linear(input_size, hidden_size)
        self.FC1 = nn.Linear(hidden_size, hidden_size)
        self.LNlstm = nn.LayerNorm(hidden_size)
        # self.LSTM1 = nn.LSTM(hidden_size,hidden_size=hidden_size,num_layers= num_layer, batch_first=True)
        # self.Classifier = Classifier(hidden_size, 30)
        self.ConvLSTM = ConvLSTMCell(hidden_size, hidden_size, device)
        self.drp = nn.Dropout1d(0.2)
        self.LSTM2 = nn.LSTM(hidden_size,hidden_size=hidden_size,num_layers= num_layer, batch_first=True)
        self.drp2 = nn.Dropout1d(0.2)
        self.LN2 = nn.LayerNorm(hidden_size)
        self.FCend0 = nn.Linear(hidden_size, 2*hidden_size)
        self.FCend1 = nn.Linear(hidden_size*2, output_size)
        # self.FClstm = nn.Linear(hidden_size, hidden_size)
        self.LR = nn.LeakyReLU()
        self.LNF = nn.LayerNorm(hidden_size)

    def forward(self, x):
        # x = self.LN(x)
        x = self.FC0(x)
        xlr = self.LR(x)
        xf = self.FC1(xlr + x)
        x = self.LNF(xf + x)
        # x = Variable(torch.rand(b, c, h, w))
        # x = self.LNlstm(x)
        xc,_ = self.ConvLSTM(x.permute(0,2,1).unsqueeze(-1), None)
        xc = self.drp(xc.squeeze(-1).permute(0,2,1))
        # x = self.LR(x)
        
        # x = self.FClstm(x)
        # x, _ = self.LSTM2(x)
        x = self.FCend0(xc + x)
        x = self.FCend1(F.relu(x))
        return x

class Classifier(nn.Module):
    def __init__(self, hidden_size, SL):
        super(Classifier, self).__init__()
        self.conv1 = nn.Conv1d(SL,  SL, 7, 2, 3)
        self.conv2 = nn.Conv1d(SL//2,  SL, 7, 2, 3)
        self.conv3 = nn.Conv1d(SL//4+1,  SL, 7, 2, 3)
        self.conv4 = nn.Conv1d(SL//8+1,  SL, 7, 2, 3)
        # self.conv4 = nn.MaxPool2d((1,8), stride=(1,4))
        self.out = nn.Linear(hidden_size//2, hidden_size//2)
        self.LN = nn.LayerNorm(hidden_size)
        self.Rezero = nn.Parameter(torch.zeros(hidden_size//2))
        self.dropout = nn.Dropout(0.25)
        
    def forward(self, h):
        # h = h.unsqueeze(1)
        x0 = F.relu(self.conv1(h))
        x1 = F.relu(self.conv2(h[:,::2]))
        x2 = F.relu(self.conv3(h[:,::4]))
        x3 = F.relu(self.conv4(h[:,1::8]))
        # x3 = F.leaky_relu(self.conv4(h[:,::6]))
        x = self.dropout(x0 + x1 + x2+ x3)
        # x = self.LN(x)
        x = self.out(x)*self.Rezero + x
        return x

class dataset(Dataset):
    def __init__(self, X, Y, SL, SW, Ds,path, device):
        self.device= device
        if X is None:
            self.load(path)
        else:
            self.slicing(X, Y, SL, SW, Ds)
            self.save(path)
        # self.x = torch.empty(0,SL,X.size(-1), device = device)
        # self.y = torch.empty(0,SL,Y.size(-1), device = device)
    def slicing(self, X, Y, SL, SW, Ds):
        x = []
        y = []
        for seq in range(0, X.shape[0] - 2*SL, SW):
            x.append(torch.tensor(X[seq:seq+SL:Ds]))
            y.append(torch.tensor(Y[seq:seq+SL:Ds]))
        x = torch.stack(x).to(device = self.device).float()
        y = torch.stack(y).to(device = self.device).float()
        # y_shifted = y
        # y_shifted[:,1:] = y[:,:-1]
        # x = torch.cat((x,y_shifted), dim = -1)
        self.x = x
        self.y = y

    def save(self, path):
        torch.save(self.x, os.path.join(path, 'x.pt'))
        torch.save(self.y, os.path.join(path, 'y.pt'))
    
    def load(self, path):
        self.x = torch.load(os.path.join(path, 'x.pt'), weights_only=True).to(self.device)
        self.y = torch.load(os.path.join(path, 'y.pt'), weights_only=True).to(self.device)


    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

    

def train(model, traindata, testdata, criterion, optimizer, scheduler, epochs=10):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        real_loss = 0
        final_loss = 0
        for x, y in traindata:
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            total_loss += loss.item()
            real_loss += (1- (outputs - y).abs()/y).mean()
            final_loss += (1- (outputs[:,-1] - y[:,-1]).abs()/y[:,-1]).mean()
        scheduler.step()
        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {100*total_loss/len(traindata):.1f}, Real Loss {100*real_loss/len(traindata):.1f}, Final Loss {100*final_loss/len(traindata):.1f}")
        if epoch % 10 ==0:
            evaluate(model, testdata)
            model.train()

            
def evaluate(model, testdata):
    model.eval()
    testloss = 0
    real_loss = 0
    final_loss = 0
    with torch.no_grad():
        for x, y in testdata:
            outputs = model(x)
            testloss += F.mse_loss(outputs,y)
            real_loss += (1- (outputs - y).abs()/y).mean()
            final_loss += (1- (outputs[:,-1] - y[:,-1]).abs()/y[:,-1]).mean()
    print(f"Accuracy: {testloss/len(testdata)} %, Real Loss {100*real_loss/len(testdata):.1f}, Final Loss {100*final_loss/len(testdata):.1f}")


