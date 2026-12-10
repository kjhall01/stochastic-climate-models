import torch 
import torch.nn as nn 

class NN(nn.Module):
    
    def __init__(
            self, 
            input_features = 36,
            hidden_layer_widths = [128],
            activation = nn.SiLU,
            output_features = 36
        ):
        super().__init__() 

        layers = [ nn.Linear(input_features, hidden_layer_widths[0]) ]
        for _ in range(len(hidden_layer_widths)-1):
            layers.append(activation())
            layers.append( nn.Linear( hidden_layer_widths[_], hidden_layer_widths[_+1]) )
        layers.append(activation())
        layers.append(nn.Linear(hidden_layer_widths[-1], output_features))
        
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
        
    def rollout(self, ic, steps=3600):
        x = self.network(ic)

        rlo = [x]
        for _ in range(steps):
            x = self.network(x)
            rlo.append(x)
        return torch.cat(x, dim=0)



