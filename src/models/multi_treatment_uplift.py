import torch
import torch.nn as nn

# Multi tower uplift model 
class MultiTreatmentUpliftModel(nn.Module):
    def __init__(
        self,
        input_features=28,
        hidden_features=64,
        representation_features=32,
        n_treatments=4
    ):
        super().__init__()

        # Adding layers to the neural network with activation functions to add non-linearity
        self.shared_network = nn.Sequential(
            nn.Linear(input_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, representation_features),
            nn.ReLU()
        )

        # Treatment towers for each treatment
        self.treatment_towers = nn.ModuleList(
            [
                nn.Linear(representation_features, 1)
                for _ in range(n_treatments)
            ]
        )

    def forward(self, features):
        representation = self.shared_network(features)

        # generating treatment output for each tower
        treatment_outputs = [
            tower(representation)
            for tower in self.treatment_towers
        ]

        return torch.cat(treatment_outputs, dim=1)