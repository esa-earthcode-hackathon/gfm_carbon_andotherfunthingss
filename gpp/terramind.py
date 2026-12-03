"""TerraMind: input standardisation and frozen embedding on the 14 x 14 token grid."""
import numpy as np

from .config import NCELL, TM_STATS


def standardise(x, modality):
    """(T, C, H, W) -> standardised with TerraMind v1 pre-training mean / std (S1 in dB)."""
    from terratorch.models.backbones.terramind.model.terramind_register import (
        v1_pretraining_mean as M, v1_pretraining_std as S)
    key = TM_STATS[modality]
    m = np.asarray(M[key], "float32")[None, :, None, None]
    s = np.asarray(S[key], "float32")[None, :, None, None]
    return ((x - m) / s).astype("float32")


def build_encoder(model_name, modalities, pretrained=True):
    from terratorch import BACKBONE_REGISTRY
    return BACKBONE_REGISTRY.build(model_name, pretrained=pretrained, modalities=list(modalities))


def to_grid(tok):
    """Last-layer tokens (b, 196, dim) -> (b, dim, 14, 14)."""
    b, n, d = tok.shape
    g = int(round(np.sqrt(n)))
    return tok.reshape(b, g, g, d).transpose(0, 3, 1, 2) if isinstance(tok, np.ndarray) \
        else tok.reshape(b, g, g, d).permute(0, 3, 1, 2)


class Embedder:
    """Frozen TerraMind encoder. Call with {"S2L2A": (T,12,224,224) refl x 1e4, "S1GRD": (T,2,224,224) dB}."""

    def __init__(self, model_name="terramind_v1_tiny", modalities=("S2L2A", "S1GRD")):
        import torch
        self.torch, self.modalities = torch, list(modalities)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = build_encoder(model_name, self.modalities).eval().to(self.device)

    def __call__(self, arrays, batch=8):
        n, out = len(next(iter(arrays.values()))), []
        with self.torch.no_grad():
            for i in range(0, n, batch):
                x = {m: self.torch.from_numpy(standardise(arrays[m][i:i + batch], m)).to(self.device)
                     for m in self.modalities}
                tok = self.model(x)[-1].float().cpu().numpy()        # last layer (b, 196, dim)
                out.append(to_grid(tok))
        emb = np.concatenate(out).astype("float16")
        assert emb.shape[-1] == NCELL, emb.shape
        return emb
