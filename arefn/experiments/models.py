"""Frozen P0/v2, DirectCenter, E3.3 and E3.4-U experiment factories."""
import hashlib

import torch
from torch import nn

from arefn import build_arefn
from baselines.Normalization.FDAM.v3.references import StatisticalReferenceBank, center_views
from experiments_records.fdam_scale_only_exploratory_v1.architecture import MainScaleAdapter, ScaleOnlyFDAM
from scripts.fdam_new_benchmark.stage_b.fdam_current_v3 import LowSharedPatchTST, LowSharedPatchTSTConfig, V3

REFERENCES = ("NoShift", "AllMean", "Recent96", "Recent48", "Recent24", "LastValue")
SLOTS = {f"{ref}_S1": index for index, ref in enumerate(REFERENCES)}
SLOTS["AllMean_S0"] = 1
CONTROL = set(SLOTS) | {"Uniform_S1", "StaticChannel_S1", "NoResidual_S1"}


def state_sha(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class StaticChannelGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(channels, 6))

    def forward_references(self, views):
        logits = self.logits.unsqueeze(0).expand(views[0].shape[0], -1, -1)
        return logits.softmax(-1), logits


class GlobalGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(6))

    def forward_references(self, views):
        batch, _, channels = views[0].shape
        shape = (batch, channels, 6)
        return self.logits.softmax(0).expand(shape), self.logits.expand(shape)


class GlobalLearned(ScaleOnlyFDAM):
    def __init__(self, config):
        super().__init__(config)  # consume the original Gate's RNG draws
        self.native_init_sha256 = state_sha(self.state_dict())
        self.gate = GlobalGate()


class P0Control(LowSharedPatchTST):
    def __init__(self, config, variant):
        super().__init__(config)
        self.variant = variant
        self.construction_initial_sha = dict(
            patchtst=state_sha(self.patchtst.state_dict()),
            residual=state_sha(self.residual_branch.state_dict()),
            native_router=state_sha(self.gate.state_dict()))
        if variant != "AllMean_S0":
            self.patchtst = MainScaleAdapter(self.patchtst)
        if variant != "NoResidual_S1":
            del self.gate
        if variant == "StaticChannel_S1":
            self.gate = StaticChannelGate(config.enc_in)
        if variant == "NoResidual_S1":
            del self.residual_branch

    def forward(self, x_raw, return_components=False):
        check_history(x_raw, self.config.enc_in)
        low, residual = self.decomposition(x_raw)
        references = self.reference_bank(low)
        shape = (len(low), self.config.enc_in, 6)
        if self.variant in SLOTS:
            index = SLOTS[self.variant]
            weights = low.new_zeros(shape)
            weights[..., index] = 1.0
            mu = references[index]
        else:
            weights = (low.new_full(shape, 1/6) if self.variant == "Uniform_S1"
                       else self.gate.forward_references(center_views(low, references))[0])
            mu = (torch.stack(references, dim=-1) * weights.unsqueeze(1)).sum(-1)
        centered = low - mu
        self.patchtst_forward_calls += 1
        main = self.patchtst(centered, None, 0, 0, self.training) + mu
        correction = (torch.zeros_like(main) if self.variant == "NoResidual_S1"
                      else self.residual_branch(residual)[0])
        prediction = add_forecasts(main, correction, self.config, len(low))
        if not return_components:
            return prediction
        return prediction, dict(x_low=low, x_res=residual, weights=weights, mu_ref=mu,
                                centered=centered, y_main=main, y_res=correction)


def check_history(x, channels):
    if (x.ndim != 3 or x.shape[1:] != (336, channels) or not x.is_floating_point()
            or not torch.isfinite(x).all()):
        raise ValueError("Expected a finite floating history [B,336,C]")


def add_forecasts(main, residual, config, batch):
    prediction = main + residual
    if prediction.shape != (batch, config.pred_len, config.enc_in) or not torch.isfinite(prediction).all():
        raise ValueError("Forecast shape or finiteness")
    return prediction


class DirectCenterCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 44, kernel_size=3, padding=1)
        self.activation = nn.GELU()
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.flatten = nn.Flatten(start_dim=1)
        self.head = nn.Linear(44 * 4, 1)

    def forward(self, low):
        if low.ndim != 3 or low.shape[1] != 336:
            raise ValueError("Center CNN history shape")
        batch, length, channels = low.shape
        traces = low.permute(0, 2, 1).reshape(batch * channels, 1, length)
        center = self.head(self.flatten(self.pool(self.activation(self.conv(traces)))))
        return center.reshape(batch, channels).unsqueeze(1)


class IntervalCenter(nn.Module):
    def __init__(self, historical_cnn):
        super().__init__()
        self.cnn = historical_cnn
        self.bank = StatisticalReferenceBank()

    def details(self, x_low):
        refs = torch.stack(self.bank(x_low), dim=-1)
        low, high = refs.amin(-1), refs.amax(-1)
        alpha = self.cnn(x_low).sigmoid()
        width = high - low
        center = low + alpha * width
        tolerance = 4 * torch.finfo(center.dtype).eps * torch.maximum(
            torch.maximum(low.abs(), high.abs()), torch.ones_like(low))
        if not torch.isfinite(center).all() or not ((low-tolerance <= center) & (center <= high+tolerance)).all():
            raise ValueError("BoundedDirectCenter range or finiteness")
        return refs, (center, low, high, width, alpha)

    def forward(self, x_low):
        return self.details(x_low)[1][0]


class DirectCenter(LowSharedPatchTST):
    def __init__(self, config, seed):
        super().__init__(config)
        self.construction_initial_sha = dict(
            patchtst=state_sha(self.patchtst.state_dict()),
            residual=state_sha(self.residual_branch.state_dict()),
            native_router=state_sha(self.gate.state_dict()))
        self.patchtst = MainScaleAdapter(self.patchtst)
        self.native_initial_sha256 = state_sha(self.state_dict())
        del self.gate
        del self.reference_bank
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.direct_center = DirectCenterCNN()
        self.construction_initial_sha["direct_center"] = state_sha(self.direct_center.state_dict())

    def forward(self, x_raw, return_components=False):
        check_history(x_raw, self.config.enc_in)
        low, residual = self.decomposition(x_raw)
        mu = self.direct_center(low)
        if mu.shape != (len(low), 1, self.config.enc_in) or not torch.isfinite(mu).all():
            raise ValueError("Direct center shape or finiteness")
        centered = low - mu
        self.patchtst_forward_calls += 1
        main = self.patchtst(centered, None, 0, 0, self.training) + mu
        correction, mu_res, z_res = self.residual_branch(residual)
        prediction = add_forecasts(main, correction, self.config, len(low))
        if not return_components:
            return prediction
        return prediction, dict(x_low=low, x_res=residual, mu_ref=mu, centered=centered, y_main=main,
                                y_res=correction, mu_res=mu_res, z_res=z_res)


class BoundedDirectCenter(DirectCenter):
    def __init__(self, config, seed):
        super().__init__(config, seed)
        self.direct_init_sha256 = state_sha(self.state_dict())
        self.direct_center = IntervalCenter(self.direct_center)


def make(strategy, horizon, channels, seed):
    config = LowSharedPatchTSTConfig(V3, horizon, channels, 336)
    if strategy == "ARefN":
        return build_arefn(horizon, channels)
    if strategy == "A0":
        return LowSharedPatchTST(config)
    if strategy in CONTROL:
        return P0Control(config, strategy)
    if strategy == "GlobalLearned":
        return GlobalLearned(config)
    if strategy == "DirectCenter":
        return DirectCenter(config, seed)
    if strategy == "BoundedDirectCenter":
        return BoundedDirectCenter(config, seed)
    raise ValueError(f"Unbound strategy {strategy!r}")


def optimizer_for(model, recipe, adam, *, group_frozen=False):
    """Use the original four scopes. E3.3 records frozen attention scalars too."""
    groups = {name: [] for name in ("patchtst", "residual", "gate", "remaining")}
    prefixes = {"patchtst": ("patchtst.",), "residual": ("residual_branch.",),
                "gate": ("gate.", "direct_center.")}
    names = {name: [] for name in groups}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad or group_frozen:
            group = next((label for label, prefix in prefixes.items() if name.startswith(prefix)), "remaining")
            groups[group].append(parameter)
            names[group].append(name)
    if not groups["patchtst"] or groups["remaining"]:
        raise ValueError("Parameter group membership mismatch")
    rates = dict(patchtst=recipe["lr_main"], residual=recipe["lr_residual"],
                 gate=recipe["lr_router"], remaining=recipe["lr_remaining"])
    opt = torch.optim.Adam([dict(params=parameters, lr=rates[name], weight_decay=recipe["weight_decay"])
                            for name, parameters in groups.items()],
                           lr=recipe["lr_router"], weight_decay=recipe["weight_decay"],
                           betas=tuple(adam["betas"]), eps=adam["eps"], amsgrad=adam["amsgrad"])
    schedule = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=recipe["milestones"], gamma=recipe["gamma"])
    return opt, schedule, names
