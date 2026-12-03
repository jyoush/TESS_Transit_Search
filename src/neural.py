"""Neural networks that tell real search signals from null ones by the folded light curve."""
import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

from config import CV_SEED
from src import candidates, vetting
from src.features import VIEW_BINS

CLIP = 5.0  # the views are in units of the transit depth; noisier bins say nothing more


def branch(bins):
    """Convolutions over one view; the global view is longer and gets one more."""
    layers = [nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
              nn.Conv1d(16, 32, 5, padding=2), nn.ReLU()]
    if bins > 100:
        layers += [nn.MaxPool1d(2), nn.Conv1d(32, 32, 5, padding=2), nn.ReLU()]
    return nn.Sequential(*layers, nn.AdaptiveMaxPool1d(8), nn.Flatten())


class Network(nn.Module):
    """One convolutional branch per folded view."""

    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList([branch(bins) for bins in VIEW_BINS])
        self.head = nn.Sequential(nn.Linear(256 * len(VIEW_BINS), 64), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        parts = torch.split(x.clamp(-CLIP, CLIP)[:, None, :], VIEW_BINS, dim=2)
        return self.head(torch.cat([b(p) for b, p in zip(self.branches, parts)], 1)).squeeze(1)


def mirrored(x):
    """Reverse each folded view in phase."""
    return torch.cat([part.flip(1) for part in torch.split(x, VIEW_BINS, dim=1)], dim=1)


def fit(x, y, weight, groups, seed=CV_SEED, epochs=40, patience=6, batch=256):
    """Train on folded views, holding out a tenth of the stars to pick the epoch to keep."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train, check = next(GroupShuffleSplit(1, test_size=0.1, random_state=seed)
                        .split(x, y, groups))
    x, y, weight = (torch.as_tensor(np.asarray(a), dtype=torch.float32) for a in (x, y, weight))
    flipped = mirrored(x)
    model = Network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss = nn.BCEWithLogitsLoss(reduction="none")

    def cost(rows, inputs):
        return (loss(model(inputs), y[rows]) * weight[rows]).sum() / weight[rows].sum()

    best, kept, waited = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        order = rng.permutation(train)
        for rows in np.array_split(order, max(1, len(order) // batch)):
            flip = torch.as_tensor(rng.random(len(rows)) < 0.5)[:, None]
            optimizer.zero_grad()
            cost(rows, torch.where(flip, flipped[rows], x[rows])).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            now = float(cost(check, x[check]))
        if now < best:
            best, waited = now, 0
            kept = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited == patience:
                break
    model.load_state_dict(kept)
    return model.eval()


def score(model, x):
    """Real-signal probability of each row of folded views."""
    x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    with torch.inference_mode():
        logits = torch.cat([(model(part) + model(mirrored(part))) / 2
                            for part in torch.split(x, 4096)])
    return torch.sigmoid(logits.double()).numpy()


def star_unseen_scores(training, views, rows, row_views, log=print):
    """The first network's score of every training signal and of every signal in `rows`,
    each from a network that never saw its star.

    Training signals get the network of the fold their star is held out of, and so do
    `rows` on those stars; `rows` on stars no training signal is on get the network
    fitted on everything. Returns (training scores, scores of `rows`).
    """
    y = training.label.to_numpy(dtype=int)
    tic = training.tic.to_numpy()
    weight = candidates.signal_weights(training)
    held_out, scores = np.zeros(len(y)), np.full(len(rows), np.nan)
    for number, (train, test) in enumerate(vetting.folds(training), 1):
        away = rows.tic.isin(tic[test]).to_numpy()
        network = fit(views[train], y[train], weight[train], tic[train])
        both = score(network, np.concatenate([views[test], row_views[away]]))
        held_out[test], scores[away] = both[:len(test)], both[len(test):]
        log(f"Fold {number}: {away.sum()} more signals scored")
    new = np.isnan(scores)
    if new.any():
        scores[new] = score(fit(views, y, weight, tic), row_views[new])
    return held_out, scores
