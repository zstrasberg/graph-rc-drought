from typing import Any, Callable, List, NamedTuple, Optional, Union
import inspect
import torch.nn as nn
import numpy as np
import numpy as np
import torch
import torch.nn.functional as F
import copy
import itertools
import networkx as nx

# %%
class State(torch.nn.Module):
    def __init__(self, 
                 activation,
                 tau = 10, 
                 rest = 0,
                 scale_leak = 1,
                 reset = None,
                 ):
        """
        activation: Instance of an activation function to apply on each step
        tau: Time scale of the leak, in frames. 
        rest: potential to decay to in absence of inputs
        scale_leak: 0 to turn off leakys (full integrator), 1 to scale at same rate as input integration
        reset: Function for explicit spiking
        """
        super().__init__()
        self.tau = tau
        self.act = activation
        self.rest = rest
        self.scale_leak = scale_leak
        self.reset = reset

    def forward(self, x, state=None):
        if state is None:
            state = torch.zeros_like(x)

        ds = (self.scale_leak*(self.rest - state) + x) / self.tau
        state = state + ds
        y = self.act(state)

        if self.reset is not None:
            y, state = self.reset(y, state)

        return y, state

def is_stateful(x):
    if inspect.isfunction(x):
        signature = inspect.signature(x)
        return "state" in signature.parameters
    else:
        signature = inspect.signature(x.forward)
        return "state" in signature.parameters or isinstance(x, torch.nn.RNNBase) or isinstance(x, torch.nn.RNNCellBase)

# %%
class CRNN2d(nn.Module):
    def __init__(self, input_size, hidden_size,
                 kernel_size, 
                 activation=F.tanh,
                 padding=None,
                 normalization = torch.nn.Identity(),
                 stride=1,
                 dropout = 0.0):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.activation = activation
        self.normalization = normalization
        self.dropout = torch.nn.Dropout(dropout)

        self.stateful = is_stateful(self.activation)

        if padding is None:
            if isinstance(kernel_size, tuple):
                padding = (self.kernel_size[0] // 2, self.kernel_size[1]//2)
            else:
                padding = self.kernel_size // 2

        self.padding = padding

        self.w_ih = nn.Conv2d(input_size, hidden_size, kernel_size=kernel_size, padding=padding, bias=False, stride=stride)
        self.w_hh = nn.Conv2d(hidden_size, hidden_size, kernel_size=kernel_size, padding=padding, stride=stride)

    def forward(self, x, state=None):
        p1 = self.w_ih(x)
        if state is None:
            state = (torch.zeros_like(p1), None)
        p2 = self.w_hh(state[0])

        if self.stateful:
            s0, state = self.activation(p1+p2, state[1])
            out = self.dropout(self.normalization(s0))
            return out, (out, state)
        else:
            s0 = self.activation(p1+p2)
            out = self.dropout(self.normalization(s0))
            return out, (out, None)


class CRNN1d(nn.Module):
    def __init__(self, input_size, hidden_size,
                 kernel_size, 
                 activation=F.tanh,
                 padding=None,
                 normalization = torch.nn.Identity(),
                 dropout = 0.0,
                 bias = True):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.activation = activation
        self.normalization = normalization
        self.dropout = torch.nn.Dropout(dropout)

        self.stateful = is_stateful(self.activation)

        if padding is None:
            if isinstance(kernel_size, tuple):
                padding = (self.kernel_size[0] // 2, self.kernel_size[1]//2)
            else:
                padding = self.kernel_size // 2

        self.padding = padding

        self.w_ih = nn.Conv1d(input_size, hidden_size, kernel_size=kernel_size, padding=padding, bias=False)
        self.w_hh = nn.Conv1d(hidden_size, hidden_size, kernel_size=kernel_size, padding=padding, bias=True)

    def forward(self, x, state=None):
        p1 = self.w_ih(x)
        if state is None:
            state = (torch.zeros_like(p1), None)
        p2 = self.w_hh(state[0])

        if self.stateful:
            out, state = self.activation(p1+p2, state[1])
            out = self.dropout(self.normalization(out))
            return out, (out, state)
        else:
            out = self.activation(p1+p2)
            out = self.dropout(self.normalization(out))
            return out, (out, None)

# %%
class TopographicIdentity(torch.nn.Module):
    def __init__(self, chans):
        super().__init__()
        self.chans = chans
        self.w = torch.eye(chans,chans).unsqueeze(-1).unsqueeze(-1)
        
    def forward(self, x):
        return torch.nn.functional.conv2d(x, self.w)


# # %%
# def SpectralSparse(N, density=0.05, rho=0.9):
#     """
#     Create a sparse connectivity matrix with normalized spectra. 
#     N: Number of recurrent units
#     density: Sparsity of the created matrix. Set to 1 for a dense spectral normalized matrix
#     rho: Normalized eigenvalues. Less than 1 for stable, greater than 1 for chaotic.
#     """
#     W = 2*(torch.rand([N**2])-0.5)
#     # inds = torch.randperm(N**2)[0:int((N**2)*density)] # Old code that mistook density for sparsity
#     inds = torch.randperm(N**2)[0:int((N**2)*(1-density))]
#     W[inds] = 0
#     W = W.reshape([N,N])

#     abs_eigs = torch.abs(torch.linalg.eigvals(W))
#     W = W * (rho / torch.max(abs_eigs))
#     return W

def SpectralSparse(N, density=0.05, rho=0.9):
    """
    Create a sparse recurrent connectivity matrix with a normalized
    spectral radius.

    Parameters
    ----------
    N : int
        Number of recurrent units.
    density : float
        Fraction of recurrent weights that are nonzero. Must be in (0, 1].
        For example, density=0.05 produces approximately 5% nonzero
        weights and 95% sparsity.
    rho : float
        Target spectral radius.
    """
    if not 0.0 < density <= 1.0:
        raise ValueError(
            f"density must be in (0, 1], but received {density}"
        )

    # Initially generate all recurrent weights.
    W = 2 * (torch.rand(N**2) - 0.5)

    # Zero 1 - density of the weights, leaving density nonzero.
    n_zeros = int((N**2) * (1.0 - density))
    zero_indices = torch.randperm(N**2)[:n_zeros]
    W[zero_indices] = 0.0

    W = W.reshape(N, N)

    abs_eigs = torch.abs(torch.linalg.eigvals(W))
    max_abs_eig = torch.max(abs_eigs)

    if max_abs_eig == 0:
        raise ValueError(
            "The generated recurrent matrix has a spectral radius of zero. "
            "Increase density or use a larger reservoir."
        )

    W = W * (rho / max_abs_eig)
    return W


class Reservoir(nn.Module):
    """
    Untrained recurrent network
    """
    def __init__(self, n_hidden,
                 alpha = 0.1,
                 density=0.1, rho=1.0,
                 act=F.tanh, bias=False):

        # --- Setup --- #
        super().__init__()
        self.n_hidden = n_hidden

        self.act = act
        self.alpha = alpha

        self.density = density
        self.rho = rho
        
        # --- Recurrent --- #
        self.w_hh = torch.nn.Parameter(SpectralSparse(self.n_hidden, 
                                                       density = self.density,
                                                       rho = self.rho),
                                                       requires_grad = False)
        if bias:
            bias = torch.rand(self.n_hidden)
            self.bias = torch.nn.Parameter(bias, requires_grad=False)
        else:
            self.bias = 0
        

    def forward(self, x, state=None):
        if state is None:
            state = torch.zeros(x.shape[0], self.n_hidden, device=x.device)

        act_rec = F.linear(self.act(state), self.w_hh)
        
        state = (1-self.alpha) * state + (self.alpha) * (act_rec + x + self.bias)
        out = self.act(state)
        return out, state


# %%
class NVAR(torch.nn.Module):
    """
    Nonlinear vector autoregression, or "next generation reservoir". Creates a buffer of delayed inputs and calculates N'th order products of all dimension*delay values.
    n_in: Dimensionality of the input
    delay: Number of timesteps to add to buffer
    order: Power of interactions. 1st order is a linear vector autoregression. Most literature caps out at order 2, but greater values can be useful for PDEs
    """

    def __init__(self, n_in, delay=2, order=2):
        super().__init__()
        
        self.n_in = n_in
        self.delay = delay
        self.order = order

    def forward(self, x, state=None):
        # x = [batch, n_in]
        # state = [batch, delay, n_in]
        if state is None:
            state = torch.stack([torch.zeros_like(x) for delay in range(0,self.delay)], axis=1)

        # update state buffer
        state = torch.roll(state, -1, dims=1)
        state[:, -1] = x

        # create linear and nonlinear features
        fets = list()
        for order in range(1, self.order+1):
            x = [x for x in itertools.combinations_with_replacement(np.arange(0, self.n_in*self.delay), order)]
            fets.append(torch.stack([torch.prod(state.flatten(1)[:,i],dim=1) for i in x],dim=1))
        fets = torch.concat(fets, dim=1)

        return fets, state

# %%
class RNN(torch.nn.Module):
    def __init__(self, n_in, n_hidden):
        super().__init__()
        self.n_in = n_in
        self.n_hidden = n_hidden

        self.ih = torch.nn.Linear(n_in, n_hidden, bias=False)
        self.hh = torch.nn.Linear(n_hidden, n_hidden, bias=False)

    def forward(self, x, state = None):
        ff = self.ih(x)
        if state is None:
            state = torch.zeros_like(ff)
        fr = self.hh(state)
        y = F.tanh(ff+fr)
        return y, y


# %%
class StopGrad(torch.nn.Module):
    """
    Detaching module to assure gradients don't flow backwards through a reservoir.
    """
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.detach()
        
# %%
class GraphReservoir(torch.nn.Module):
    """
    Graph-embedded reseroivors, where each spatial location follows it's own dynamics.
    If no lateral connections are enabled, this is simply a collection of nodes operating in parallel.

    Inputs should be of shape: [batch, channels, dim0, dim1,...]

    graph: 
        Spatial: List of the number of nodes in each dimension [M,N,P,...] 
        Graph: NetworkX **directed** graph which specifies nodes and edges

    Activation: Dynamics of each node, defaults to an echo-state configured reservoir
    clone: Whether each node should have the EXACT same structure or not. If true (default) initializes and clones. If false, performs seperate initializations

    n_per: Dimensionality of each node. Number of hidden units for Reservoir or RNN, nonsense for NVAR.
    **kwargs: Additional arguments which are passed to the "activation" initialization (number of hidden units, time contants, etc)
    """
    def __init__(self,
                 graph,
                 activation = Reservoir,
                 clone = True,
                 n_per = 100,
                 **kwargs):
        super().__init__()

        self.clone = clone
        self.n_per = n_per
        self.graph = graph

        if not isinstance(graph, (nx.DiGraph, nx.MultiDiGraph)):
            raise ValueError("Graph must be a DiGraph or MultiDiGraph")
        self.n = len(graph.nodes)

        ### --- initialize nodes --- ###
        if self.clone:
            template = activation(n_per, **kwargs)
            self.nodes = nn.ModuleList([copy.deepcopy(template) for x in range(self.n)])
        else:
            self.nodes = nn.ModuleList([activation(n_per, **kwargs) for x in range(self.n)])

    def forward(self, x, state=None):
        if state is None:
            state = [None for _ in range(self.n)]

        x = x.flatten(2)
        #x = x.flatten(2) if x.dim() > 2 else x.unsqueeze(-1) # ???

        # if len(self.graph.edges) > 0:
        #     # --- propagate --- #
        #     for i, j in self.graph.edges:
        #         x[:,i,:] += self.graph[i][j]['weight'] * x[:,j,:]

        out, state = zip(*[self.nodes[i](x[:,i,:], state[i]) for i in range(self.n)])
        out = torch.stack(out, dim=1)

        return out, state
    
