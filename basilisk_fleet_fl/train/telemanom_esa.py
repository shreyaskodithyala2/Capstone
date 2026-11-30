"""Telemanom-ESA baseline: a PyTorch port of ESA-ADB's TimeEval algorithm, unchanged in behaviour.

Source: ESA-ADB/TimeEval-algorithms/telemanom_esa (Kotowski et al. 2024), Mission-1 "subset" config
(mission1_experiments.py): input = target channels, output = target channels, layers [80, 80],
epochs 1000, early-stopping patience 20, threshold_scores 1, min_error_value 0; all other values the
CustomParameters defaults (batch 70, window 250, 10-step prediction, dropout 0.3, MSE, Adam, delta 3e-4,
smoothing 30 / 0.05, error_buffer 100, p 0.13, max 1000 steps per epoch, seed 42).

Only the network is re-written (Keras -> PyTorch, with Keras' default initialisers and Adam epsilon).
The data generator is copied line for line; thresholding and pruning call the official errors.py
file itself, imported from the ESA-ADB folder.

Same rows as our solo arm: weights on nominal rows of [a, es), early stopping on nominal rows of
[es, v0) (the 30-day regime when FED_FIT_DAYS=30), scored once on the test half.

  FL_FLEET=../data/fleet_1 FED_OUT=../results/fleet_1_hist30d FED_FIT_DAYS=30 python telemanom_esa.py SAT_1
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import baselines as B  # noqa: E402

ESA = os.path.join(os.path.dirname(ROOT), "ESA-ADB", "TimeEval-algorithms", "telemanom_esa", "telemanom", "errors.py")
_spec = importlib.util.spec_from_file_location("telemanom_errors", ESA)
TE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TE)

FLEET = os.environ.get("FL_FLEET", os.path.join(ROOT, "data", "fleet_1"))
OUT = os.environ.get("FED_OUT", os.path.join(ROOT, "results", "fleet_1"))
FIT_DAYS = int(os.environ.get("FED_FIT_DAYS", 0))
# subset: Mission-1 config 1 (inputs = targets, [80, 80]); full: config 2 (inputs = every data column,
# i.e. all channels incl. the AOCS mode and all telecommands, targets = target channels, [134, 134])
VARIANT = os.environ.get("TM_VARIANT", "subset")
SUB = "telemanom" if VARIANT == "subset" else "telemanom_full"
VAL_DAYS, RPD = 45, 2880                      # same constants as fedsim.py (45-day detector window, 30 s rows)


class Cfg(dict):
    __getattr__ = dict.__getitem__


CFG = Cfg(batch_size=70, smoothing_window_size=30, smoothing_perc=0.05, error_buffer=100, dropout=0.3,
          epochs=1000, layers=[80, 80], patience=20, min_delta=0.0003, window_size=250, l_s=250,
          prediction_window_size=10, p=0.13, min_error_value=0.0, random_state=42)


# ------------------------------------------------------------ generator (copied from generators.py)
class TelemanomGenerator:
    def __init__(self, data, train_means, train_stds, input_channel_indices, target_channels_indices, window_size=250,
                 prediction_window_size=10, batch_size=1, shuffle=True, prediction_mode=False):
        self.data, self.train_means, self.train_stds = data, train_means, train_stds
        self.input_channel_indices, self.target_channels_indices = input_channel_indices, target_channels_indices
        self.window_size, self.prediction_window_size = window_size, prediction_window_size
        self.batch_size, self.prediction_mode, self.shuffle = batch_size, prediction_mode, shuffle
        self.indices = []
        for i, arr in enumerate(self.data):
            last_indices_to_remove = 0 if prediction_mode else self.prediction_window_size
            for j in range(len(arr) - self.window_size - last_indices_to_remove):
                self.indices.append((i, j))
        self.nb_samples = len(self.indices)
        self.on_epoch_end()

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(self.nb_samples / self.batch_size))

    def __getitem__(self, index):
        start = index * self.batch_size
        end = min(start + self.batch_size, self.nb_samples)
        indices = self.indices[start:end]
        if self.shuffle and start + self.batch_size > self.nb_samples:
            nb_to_add = self.batch_size - len(indices)
            indices_to_add = np.array(self.indices)[np.random.choice(start, nb_to_add, replace=False)]
            indices = np.concatenate((indices, indices_to_add))
        inp, outp = [], []
        for i, j in indices:
            we = j + self.window_size
            inp.append(((self.data[i][we - self.window_size:we, self.input_channel_indices] - self.train_means[self.input_channel_indices])
                        / self.train_stds[self.input_channel_indices]).astype(np.float32))
            outp.append(((self.data[i][we:we + self.prediction_window_size, self.target_channels_indices] - self.train_means[self.target_channels_indices])
                         / self.train_stds[self.target_channels_indices]).astype(np.float32))
        if self.prediction_mode:
            return np.array(inp)
        return np.array(inp), np.array(outp)


# ------------------------------------------------------------ network (modeling.py, Keras -> PyTorch)
class Net(nn.Module):
    """LSTM(80, return_sequences) - Dropout - LSTM(80) - Dropout - Dense(n*10, linear) - Reshape(10, n)."""

    def __init__(self, n_in, n_out, layers, dropout, L):
        super().__init__()
        self.l1 = nn.LSTM(n_in, layers[0], batch_first=True)
        self.l2 = nn.LSTM(layers[0], layers[1], batch_first=True)
        self.d1, self.d2 = nn.Dropout(dropout), nn.Dropout(dropout)
        self.fc = nn.Linear(layers[1], n_out * L)
        self.L, self.n_out = L, n_out
        for lstm in (self.l1, self.l2):           # Keras LSTM defaults: glorot_uniform, orthogonal, zeros + unit forget bias
            h = lstm.hidden_size
            nn.init.xavier_uniform_(lstm.weight_ih_l0)
            nn.init.orthogonal_(lstm.weight_hh_l0)
            nn.init.zeros_(lstm.bias_ih_l0)
            nn.init.zeros_(lstm.bias_hh_l0)
            with torch.no_grad():
                lstm.bias_ih_l0[h:2 * h] = 1.0        # gate order i, f, g, o in both libraries
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        y, _ = self.l1(x)
        y = self.d1(y)
        y, _ = self.l2(y)
        y = self.d2(y[:, -1])
        return self.fc(y).view(-1, self.L, self.n_out)


def fragments(vals, nominal, a, b):
    """Nominal stretches inside rows [a, b) (algorithm.py _prepare_training_data with validation_date_split)."""
    ok = nominal[a:b]
    out, i = [], 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j < len(ok) and ok[j]:
                j += 1
            out.append(vals[a + i:a + j])
            i = j
        else:
            i += 1
    return out


def main(sat):
    t0 = time.time()
    np.random.seed(CFG.random_state)
    torch.manual_seed(CFG.random_state)
    raw = f"{FLEET}/{sat}"
    ch = pd.read_csv(f"{raw}/channels.csv")
    tg = sorted(ch.Channel[ch.Target == "YES"].tolist())          # get_valid_channels(sort=True)
    tr = pd.read_csv(f"{raw}/resampled_30s_train.csv")
    te = pd.read_csv(f"{raw}/resampled_30s_test.csv")
    data_cols = [c for c in tr.columns if c != "timestamp" and not c.startswith("is_anomaly")]
    inputs = tg if VARIANT == "subset" else sorted(data_cols)
    used = list(dict.fromkeys(inputs + tg))                         # algorithm.py all_used_channels
    ixin, ix = [used.index(c) for c in inputs], [used.index(c) for c in tg]
    Xtr, Xte = tr[used].values.astype(np.float32), te[used].values.astype(np.float32)
    nominal = (tr[[f"is_anomaly_{c}" for c in tg]].values == 0).all(1)
    ntr = len(Xtr)
    v0 = ntr - VAL_DAYS * RPD
    a = max(v0 - FIT_DAYS * RPD, 0) if FIT_DAYS else 0
    es = a + int(0.85 * (v0 - a))
    train_data, val_data = fragments(Xtr, nominal, a, es), fragments(Xtr, nominal, es, v0)

    cat = np.concatenate(train_data)                                # channel.py shape_data
    binary = [np.sum(cat[:, i].astype(np.int64) - cat[:, i]) == 0 and len(np.unique(cat[:, i])) == 2 for i in range(len(used))]
    mins, maxs = cat.min(0), cat.max(0)
    means = np.where(binary, mins, cat.mean(0))
    stds = np.where(binary, maxs - mins, cat.astype(float).std(0))
    stds = np.where(stds == 0, 1, stds)
    gtr = TelemanomGenerator(train_data, means, stds, ixin, ix, CFG.window_size, CFG.prediction_window_size, CFG.batch_size, shuffle=True)
    gva = TelemanomGenerator(val_data, means, stds, ixin, ix, CFG.window_size, CFG.prediction_window_size, CFG.batch_size, shuffle=False)

    dev = torch.device("mps" if torch.backends.mps.is_available() and os.environ.get("TM_CPU") != "1" else "cpu")
    layers = CFG.layers if VARIANT == "subset" else [134, 134]
    net = Net(len(inputs), len(tg), layers, CFG.dropout, CFG.prediction_window_size).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-7)   # Keras Adam defaults
    steps = min(1000, len(gtr))
    best, best_es, wait, hist = np.inf, np.inf, 0, []
    os.makedirs(f"{OUT}/{SUB}", exist_ok=True)
    mp = f"{OUT}/{SUB}/{sat}.pt"
    # TM_EVAL_ONLY=1: training was interrupted after early stopping had already settled; score the saved
    # best checkpoint (what Keras' ModelCheckpoint + load_model would use) without retraining
    eval_only = os.environ.get("TM_EVAL_ONLY") == "1" and os.path.exists(mp)
    for ep in range(0 if eval_only else CFG.epochs):
        net.train()
        tl = 0.0
        for k in range(steps):
            x, y = gtr[k]
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            loss = ((net(x) - y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += float(loss)
        gtr.on_epoch_end()
        net.eval()
        se, n = 0.0, 0
        with torch.no_grad():
            for k in range(len(gva)):
                x, y = gva[k]
                p = net(torch.from_numpy(x).to(dev)).cpu().numpy()
                se += float(((p - y) ** 2).mean()) * len(x)
                n += len(x)
        vl = se / max(n, 1)
        hist.append((ep + 1, tl / steps, vl))
        print(f"{sat} ep{ep + 1} loss {tl / steps:.5f} val {vl:.5f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if vl < best:                                               # ModelCheckpoint(save_best_only)
            best = vl
            torch.save(net.state_dict(), mp)
        if vl < best_es - CFG.min_delta:                            # EarlyStopping(min_delta, patience)
            best_es, wait = vl, 0
        else:
            wait += 1
            if wait >= CFG.patience:
                break
    net.load_state_dict(torch.load(mp))
    net.eval()

    # execute: predict the test series (prediction mode, first predicted step), then official errors.py
    test = Xte[None]
    gte = TelemanomGenerator(test, means, stds, ixin, ix, CFG.window_size, CFG.prediction_window_size, CFG.batch_size,
                             shuffle=False, prediction_mode=True)
    yh = []
    with torch.no_grad():
        for k in range(len(gte)):                                   # batch by batch, as modeling.py batch_predict
            yh.append(net(torch.from_numpy(gte[k]).to(dev)).cpu().numpy()[:, 0, :])
            if dev.type == "mps" and k % 500 == 0:
                torch.mps.empty_cache()                             # keep unified memory small (RAM limit)
    yh = np.concatenate(yh) * stds[ix] + means[ix]

    class Chan:
        id = tg
        generator_test = gte

    class Mod:
        y_hat = yh

    conf = Cfg(CFG, target_channel_indices=ix)
    errs = TE.Errors(Chan, Mod, conf, "run", save=False)
    P = np.zeros_like(yh, dtype=np.uint8)
    for c in ix:
        errs.process_batches(Chan, c)
        for s0, s1 in errs.E_seq:
            P[s0:s1, ix.index(c)] = 1
    P = np.concatenate([np.zeros((CFG.window_size, len(ix)), np.uint8), P])
    res = {"all": B.score(raw, te.timestamp, P, tg, B.SEL), "anomalies": B.score(raw, te.timestamp, P, tg, B.SEL_ANOM),
           "epochs": len(hist), "best_val": best, "alarm_rows": int(P.any(1).sum()), "minutes": (time.time() - t0) / 60}
    json.dump(res, open(f"{OUT}/{SUB}/{sat}.json", "w"), indent=1)
    np.save(f"{OUT}/{SUB}/{sat}_alarms.npy", P)
    print(sat, "TEST F0.5 anomalies", round(res["anomalies"].get("global_EW_F_0.50", 0), 3),
          "all", round(res["all"].get("global_EW_F_0.50", 0), 3), f"{res['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
