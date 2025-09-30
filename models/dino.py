import os
import torch
import torch.nn as nn

torch.hub._validate_not_a_forked_repo = lambda a, b, c: True

class DinoV2Encoder(nn.Module):
    def __init__(self, name, feature_key):
        super().__init__()
        self.name = name

        if name.startswith("dinov3_"):
            repo = os.environ["DINOV3_REPO"]                   
            weights = os.environ.get("DINOV3_WEIGHTS", None)   
            self.base_model = torch.hub.load(repo, name, source="local", weights=weights)
        else:
            self.base_model = torch.hub.load("rwmutel/dinov2:python38-type-hints", name)

        self.feature_key = feature_key

        self.emb_dim = getattr(self.base_model, "num_features",
                               getattr(self.base_model, "embed_dim"))
        self.patch_size = self.base_model.patch_size

        if feature_key == "x_norm_patchtokens":
            self.latent_ndim = 2
        elif feature_key == "x_norm_clstoken":
            self.latent_ndim = 1
        else:
            raise ValueError(f"Invalid feature key: {feature_key}")

    def forward(self, x):
        emb = self.base_model.forward_features(x)[self.feature_key]
        if self.latent_ndim == 1:          # CLS -> (B,E) -> (B,1,E)
            emb = emb.unsqueeze(1)
        return emb

