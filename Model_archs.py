# -*- coding: utf-8 -*-
"""
Created on Mon Oct 14 11:05:54 2024
Architecture for Neural networks based on  nn.Module for pytorch 
Assumption: Each network has 3 inputs (x,y,t) and 1 output
Input shape: [N, 3] where N is the number of collocation points
Output shape: [N, 1] where N is the number of collocation points
@author: shinj
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np


class MLP_Net(nn.Module):
    def __init__(self):
        super(MLP_Net, self).__init__()
        self.hidden_layer1 = nn.Linear(3,150)
        self.hidden_layer2 = nn.Linear(150,150)
        self.hidden_layer3 = nn.Linear(150,150)
        self.hidden_layer4 = nn.Linear(150,150)
        self.hidden_layer5 = nn.Linear(150,150)        
        self.output_layer = nn.Linear(150,1)

    def forward(self, x):
        
        layer1_out = F.relu(self.hidden_layer1(x))
        layer2_out = F.relu(self.hidden_layer2(layer1_out))
        layer3_out = F.relu(self.hidden_layer3(layer2_out))
        layer4_out = F.relu(self.hidden_layer4(layer3_out))
        layer5_out = F.relu(self.hidden_layer5(layer4_out))       
        output = self.output_layer(layer5_out) 
        return output



class MLP_Net_tanh(nn.Module):
    def __init__(self, k=1.5):
        super(MLP_Net_tanh, self).__init__()
        self.hidden_layer1 = nn.Linear(3, 150)
        self.hidden_layer2 = nn.Linear(150, 150)
        self.hidden_layer3 = nn.Linear(150, 150)
        self.hidden_layer4 = nn.Linear(150, 150)
        self.hidden_layer5 = nn.Linear(150, 150)
        self.output_layer = nn.Linear(150, 1)
        self.k = k
        self.use_tanh = False  # Flag to control tanh activation

    def forward(self, x):
        layer1_out = F.relu(self.hidden_layer1(x))
        layer2_out = F.relu(self.hidden_layer2(layer1_out))
        layer3_out = F.relu(self.hidden_layer3(layer2_out))
        layer4_out = F.relu(self.hidden_layer4(layer3_out))
        layer5_out = F.relu(self.hidden_layer5(layer4_out))
        output = self.output_layer(layer5_out)
        
        # Apply tanh activation only if the flag is set
        if self.use_tanh:
            output = torch.tanh(output)
        return output
    
class MLP_SiREN_Net(nn.Module):
    def __init__(self, omega_0=.3):
        super(MLP_SiREN_Net, self).__init__()
        self.omega_0 = omega_0  # Frequency scaling factor for SIREN

        self.hidden_layer1 = nn.Linear(3, 100)
        self.hidden_layer2 = nn.Linear(100, 100)
        self.hidden_layer3 = nn.Linear(100, 100)
        self.hidden_layer4 = nn.Linear(100, 100)
        self.hidden_layer5 = nn.Linear(100, 100)
        self.output_layer = nn.Linear(100, 1)

        self.init_weights()

    def init_weights(self):
        # SIREN-specific weight initialization
        with torch.no_grad():
            self.hidden_layer1.weight.uniform_(-1 / self.omega_0, 1 / self.omega_0)
            for layer in [self.hidden_layer2, self.hidden_layer3, self.hidden_layer4, self.hidden_layer5]:
                layer.weight.uniform_(-np.sqrt(6 / layer.in_features) / self.omega_0,
                                      np.sqrt(6 / layer.in_features) / self.omega_0)
            self.output_layer.weight.uniform_(-np.sqrt(6 / self.hidden_layer5.out_features),
                                              np.sqrt(6 / self.hidden_layer5.out_features))

    def forward(self, x):
        # Replace ReLU with sinusoidal activation
        layer1_out = torch.sin(self.omega_0 * self.hidden_layer1(x))
        layer2_out = torch.sin(self.omega_0 * self.hidden_layer2(layer1_out))
        layer3_out = torch.sin(self.omega_0 * self.hidden_layer3(layer2_out))
        layer4_out = torch.sin(self.omega_0 * self.hidden_layer4(layer3_out))
        layer5_out = torch.sin(self.omega_0 * self.hidden_layer5(layer4_out))
        output = self.output_layer(layer5_out)
        return output