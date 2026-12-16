"""Three explicitly scoped frozen-feature probes. No forward accepts labels."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

class ReProbe(nn.Module):
    """Official projection/readout, paper 512/1/16; only this step's tokens."""
    def __init__(self, width: int, hidden: int = 512, heads: int = 16):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(width, 2*hidden), nn.LayerNorm(2*hidden),
            nn.GELU(), nn.Dropout(.1), nn.Linear(2*hidden, hidden), nn.LayerNorm(hidden), nn.GELU())
        encoder = nn.TransformerEncoderLayer(hidden, heads, 2048, .1, 'gelu', batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder, 1, enable_nested_tensor=False)
        self.readout = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
            nn.GELU(), nn.Dropout(.1), nn.Linear(hidden, 1))

    def forward(self, tokens: torch.Tensor, mask=None):
        assert tokens.ndim == 3 and tokens.shape[1] > 0
        if mask is None:
            mask = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        assert mask.dtype == torch.bool and mask.any(1).all()
        z = self.encoder(self.projection(tokens), src_key_padding_mask=~mask)
        z = (z * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return self.readout(z).squeeze(-1)  # correctness logit, not hallucination logit

class InternalMonologue(nn.Module):
    """Map tokens before max. Running feature max retains history gradients."""
    def __init__(self, width: int):
        super().__init__()
        self.map = nn.Sequential(nn.Linear(width, 1024), nn.GELU(), nn.Linear(1024,512),
            nn.GELU(), nn.Linear(512,256), nn.GELU())
        self.readout = nn.Linear(256,1)

    def forward(self, steps):
        state = None; logits = []
        for tokens in steps:
            assert tokens.ndim == 2 and len(tokens)
            # Chunking is pointwise; keep graph and use first-index max tie semantics.
            for part in tokens.split(256):
                mapped = checkpoint(self.map, part, use_reentrant=False) if self.training else self.map(part)
                value = mapped.max(0).values
                state = value if state is None else torch.where(value > state, value, state)
            logits.append(self.readout(state).squeeze(-1))
        return torch.stack(logits)

class RSP(nn.Module):
    """Two independent boundary-transition heads with full state BPTT."""
    def __init__(self, width: int):
        super().__init__()
        def head():
            return nn.Sequential(nn.Dropout(.1), nn.Linear(2*width,width), nn.GELU(),
                                 nn.Dropout(.1), nn.Linear(width,1))
        self.break_head = head(); self.repair_head = head()

    def forward(self, boundaries: torch.Tensor):
        assert boundaries.ndim == 2 and len(boundaries)
        previous = torch.cat((torch.zeros_like(boundaries[:1]), boundaries[:-1]))
        pairs = torch.cat((previous,boundaries),dim=-1)
        br = self.break_head(pairs).squeeze(-1).sigmoid()
        rp = self.repair_head(pairs).squeeze(-1).sigmoid()
        state = boundaries.new_zeros(()); result = []
        for a,b in zip(br,rp):
            state = (1-state)*a + state*(1-b)
            result.append(state)
        return torch.stack(result)

def make(method: str, width: int):
    return {'ReProbe':ReProbe, 'InternalMonologue':InternalMonologue, 'RSP':RSP}[method](width)
