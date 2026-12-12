import torch.optim
import torch.random
import lightning as pl
import numpy as np
import networkx as nx
from sklearn.neighbors import NearestNeighbors
#from networks.reg import Offline

class AutoregressiveWrapper(pl.LightningModule):
    """
    Helper class which deals with autoregressive model logic, including non BPTT based methods.
    """
    def __init__(self, network, 
                 warmup=10,
                 loss = torch.nn.MSELoss(),
                 learning_rate=1e-3,
                 forcing=0, 
                 optimizer = torch.optim.Adam,
                 difference = False,
                 ):
        super().__init__()
        self.network = network               # Callable model that follows torch.nn.Module conventions.
        self.loss = loss                     # Losss function to record. Also used for BP-based optimization.
        self.learning_rate = learning_rate   # Learning rate, only applicable for BP-based optimizers
        self.warmup = warmup                 # Number of steps to **always** use ground truth input and **not** included in optimization. Set to a reasonable value to avoid intiialization transients
        self.optimizer = optimizer           # Optimizer for BP-based models. 
        self.forcing = forcing               # Probability of receiving G.T. after burn-in. This will become a scheduler in the future
        self.difference = difference         # If true, network target is delta, and "prediction" explicitly adds in the input value. Often outperforms pure input-output methods
        
        self.hist_train = list()            
        self.hist_val = list()
    
    def forward(self, x, forcing=None):
        """
        Iterates through all timesteps of x.
        For t > self.warmup will probabalistically draw own prediction instead of x[:,t]
        """
        if forcing is None:
            forcing = self.forcing

        state = None
        outputs = list()

        for t in range(0, self.warmup):
            pred, state = self.network(x[:,t], state)
            outputs.append(pred)
        pred = pred.detach()

        for t in range(self.warmup, x.shape[1]):
            if np.random.uniform() < self.forcing:
                pred, state = self.network(x[:,t], state)
                outputs.append(pred)
            else:
                pred, state = self.network(pred, state)
                outputs.append(pred)

        outputs = torch.stack(outputs,1)
        return outputs
    
    def training_step(self, batch, batch_idx):
        pred = self.forward(batch[0])
        if self.difference:
            pred = pred[:,:-1]
            targ = torch.diff(batch[0], axis=1)
            pred = pred[:, self.warmup:]
            targ = targ[:, self.warmup:]
            loss =  self.loss(pred, targ)
        else:
            targ =  batch[1][:,self.warmup:]
            loss = self.loss(pred[:,self.warmup:], batch[1][:,self.warmup:])
        self.log_dict({"train_loss":loss,"val_loss":torch.nan}, on_epoch=True, on_step=False)    
        self.hist_train.append(loss)
        
        # "Offline" nodes are updated after every batch. 
        if isinstance(self.network[-1], Offline):
            if self.difference:
                pred = pred[:,:-1]
                targ = torch.diff(batch[0], axis=1)
            else:
                pred = pred[:,]
                targ = batch[1]
            self.network[-1].fit(targ)

        return loss

    def validation_step(self, batch, batch_idx):
        pred = self.forward(batch[0])
        if self.difference:
            pred = pred[:,:-1]
            targ = torch.diff(batch[0], axis=1)
            pred = pred[:, self.warmup:]
            targ = targ[:, self.warmup:]
            loss =  self.loss(pred, targ)
        else:
            #loss = self.loss(pred, batch[1])
            loss = self.loss(pred[:,self.warmup:], batch[1][:,self.warmup:])
        self.log_dict({"train_loss":torch.nan,"val_loss":loss}, on_epoch=True, on_step=False)    
        self.hist_val.append(loss)
        return loss
    
    def predict(self, x, n=0):
        # Steps over all frames of x, then proceeds for an additional n steps into the future (rollout)
        preds = list()
        state = None

        for t in range(0, x.shape[1]):
            pred, state = self.network(x[:,t], state)
            if self.difference:
                pred = pred + x[:,t]
            preds.append(pred)

        for t in range(0, n):
            pred, state = self.network(pred, state)
            if self.difference:
                pred = preds[-1] + x[:,t]
            preds.append(pred)

        pred = torch.stack(preds, dim=1)
        return pred
    
    def configure_optimizers(self):
        if isinstance(self.network[-1], Offline):
            return None
        else:
            optimizer = self.optimizer(self.network.parameters(), lr=(self.learning_rate or self.lr))
        return optimizer
class DirectProbe():
    def __init__(self, target):
        self.data = list()
        self.target = target
        self.activate()
    def getActivation(self):
        def hook(model, input, output):
            if isinstance(output, tuple):
                self.data.append(output[0].detach())
            else: 
                self.data.append(output.detach())
        return hook
    
    def activate(self):
        self.h = self.target.register_forward_hook(self.getActivation())

def build_knn_graph(x, y, k=8):
    coords = np.stack([x, y], axis=1)

    nbrs = NearestNeighbors(n_neighbors=k).fit(coords)
    A = nbrs.kneighbors_graph(coords).tocoo()

    G = nx.DiGraph()
    for i in range(coords.shape[0]):
        G.add_node(i)

    for i, j in zip(A.row, A.col):
        G.add_edge(i, j)

    return G

def nx2pyg(G):
    return torch.tensor(np.asarray(G.edges), dtype=torch.long).t().contiguous()