import torch
import torch.nn as nn
import torch.nn.functional as F
from signal_processing import clamp

class LinearClassifier(nn.Module):
    def __init__(self, num_features):
        super(LinearClassifier, self).__init__()
        self.linear = nn.Linear(num_features, 1)

    def forward(self, x):
        return self.linear(x)

class ConvBlock2x_Opt(torch.nn.Module):
    def __init__(self, nfilters, kernel_size):
        super().__init__()
        ninp = 1
        self.kernel_size = kernel_size
        self.conv = nn.ModuleList()
        for i, nfilter in enumerate(nfilters):
            self.conv.append(nn.Conv2d(in_channels=ninp, out_channels=nfilter,
                                       kernel_size=(1,kernel_size),
                                       padding=(0,1),stride=(1,2)))
            self.conv.append(nn.Conv2d(in_channels=nfilter, out_channels=nfilter,
                                       kernel_size=(1,kernel_size),
                                       padding=(0,1),stride=(1,1)))
            ninp = nfilter

    def forward(self, x):
        for i in range(0, len(self.conv), 2):
            x = F.relu(self.conv[i](x))
            x = F.relu(self.conv[i + 1](x))
            x = F.max_pool2d(x, kernel_size=(1,2), stride=(1,2))
        return x

class EEGconvnet(torch.nn.Module):
    def __init__(self, conv_blocks, n_channels, kernel_size=3):
        super().__init__()
        self.filters = list(map(int, conv_blocks.split("-")))
        self.n_channels = n_channels
        self.kernel_size = kernel_size
        self.convblock = ConvBlock2x_Opt(self.filters, kernel_size=kernel_size)

    def forward(self, inp):
        # Feature extractor
        N, C, S = inp.shape # (N,NCHAN,NSAMPLES)
        X = self.convblock(clamp(inp.unsqueeze(1))) # (N,NFILT,NCHAN,NSAMPLES)
        X = torch.mean(X, 3).unsqueeze(3) # Global average pooling (N,NFILT,NCHAN,1)
        # Channel aggregation - max over channels
        #  Ilse et al. http://proceedings.mlr.press/v80/ilse18a/ilse18a.pdf
        x = F.max_pool2d(X, kernel_size=(C, 1)).squeeze(2,3)
        return x

    def __repr__(self):
        return "EEGNet_[" + str(self.filters).replace(', ','_')[1:-1] + "]"

class EEGClassifier(nn.Module):
    def __init__(self, filters, n_channels=20, kernel_size=3):
        super().__init__()
        self.feat_ext = EEGconvnet(filters, n_channels=n_channels, kernel_size=3)
        self.linear = nn.Linear(self.feat_ext.filters[-1], 1)

    def forward(self, x):
        x = self.feat_ext(x)
        z = self.linear(x)
        return z

class Projector(nn.Module):
    # Projector for Barlow Twins
    def __init__(self, feature_dim, projector):
        super().__init__()
        self.layers = nn.ModuleList()
        mlp_spec = f"{feature_dim:d}-{projector}"
        f = list(map(int, mlp_spec.split("-")))
        # NOTE: The Barlow Twins projector includes batch norm but according to the
        #       paper it has little effect. It is omitted here because batch norm
        #       requires some care w.r.t. learning rate and bias terms
        for i in range(len(f) - 1):
            self.layers.append(nn.Linear(f[i], f[i + 1]))

    def forward(self, x):
        for i in range(len(self.layers) - 1):
            x = F.relu(self.layers[i](x))
        x = self.layers[-1](x)
        return x

class EncoderProjector(nn.Module):
    def __init__(self, conv_blocks, projector):
        super().__init__()
        self.feat_ext = EEGconvnet(conv_blocks, n_channels=20, kernel_size=3)
        self.proj = Projector(self.feat_ext.filters[-1], projector)

    def forward(self, x):
        x = self.feat_ext(x)
        z = self.proj(x)
        return z