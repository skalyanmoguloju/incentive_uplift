import torch
import torch.nn as nn

# Multi tower uplift model 
class MultiTreatmentUpliftModel(nn.Module):
    def __init__(
        self,
        input_features=28,
        hidden_features=64,
        representation_features=32,
        n_treatments=4,
        dropout_rate=0.0,
        treatment_embedding_features=0,
        tower_hidden_features=0,
        offer_features=0
    ):
        super().__init__()

        self.treatment_embedding_features = (
            treatment_embedding_features
        )

        self.offer_features = offer_features

        # Adding layers to the neural network with activation functions to add non-linearity
        self.shared_network = nn.Sequential(
            nn.Linear(
                input_features,
                hidden_features
            ),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(
                hidden_features,
                representation_features
            ),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

        if treatment_embedding_features > 0:
            self.treatment_embeddings = nn.Embedding(
                n_treatments,
                treatment_embedding_features
            )
        else:
            self.treatment_embeddings = None

        tower_input_features = (
            representation_features
            + treatment_embedding_features
            + offer_features
        )

        # Treatment towers for each treatment
        if tower_hidden_features > 0:
            self.treatment_towers = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(
                            tower_input_features,
                            tower_hidden_features
                        ),
                        nn.ReLU(),
                        nn.Dropout(dropout_rate),
                        nn.Linear(
                            tower_hidden_features,
                            1
                        )
                    )
                    for _ in range(n_treatments)
                ]
            )
        else:
            self.treatment_towers = nn.ModuleList(
                [
                    nn.Linear(
                        tower_input_features,
                        1
                    )
                    for _ in range(n_treatments)
                ]
            )

    def forward(
        self,
        features,
        treatment_offer_features=None
    ):
        representation = self.shared_network(
            features
        )

        if (
            self.offer_features > 0
            and treatment_offer_features is None
        ):
            raise ValueError(
                "treatment_offer_features are required "
                "when offer_features > 0."
            )

        treatment_outputs = []

        for treatment_index, tower in enumerate(
            self.treatment_towers
        ):
            tower_inputs = [
                representation
            ]

            if self.treatment_embeddings is not None:
                treatment_ids = torch.full(
                    (
                        features.shape[0],
                    ),
                    treatment_index,
                    dtype=torch.long,
                    device=features.device
                )

                treatment_embedding = (
                    self.treatment_embeddings(
                        treatment_ids
                    )
                )

                tower_inputs.append(
                    treatment_embedding
                )

            if treatment_offer_features is not None:
                offer_features_for_treatment = (
                    treatment_offer_features[
                        :,
                        treatment_index,
                        :
                    ]
                )

                tower_inputs.append(
                    offer_features_for_treatment
                )

            tower_input = torch.cat(
                tower_inputs,
                dim=1
            )

            treatment_output = tower(
                tower_input
            )

            treatment_outputs.append(
                treatment_output
            )

        return torch.cat(
            treatment_outputs,
            dim=1
        )
