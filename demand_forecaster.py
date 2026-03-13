"""
Spatio-Temporal Spectrum Demand Forecasting
============================================
Input  : region_id, timestamp, num_users, signal_traffic, bandwidth_usage
Output : predicted spectrum demand for the next 24 hours
Model  : Temporal Transformer (encoder-only) with region embeddings
"""

import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import List, Tuple, Dict

# ── Config ─────────────────────────────────────────────────────────────────────
LOOKBACK_HOURS   = 48          # history window fed to the model
FORECAST_HORIZON = 24          # predict next 24 h
BATCH_SIZE       = 64
EPOCHS           = 40
LR               = 3e-4
D_MODEL          = 128
N_HEADS          = 4
N_LAYERS         = 3
DROPOUT          = 0.1
DEVICE           = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FEATURE_COLS = [
    "num_users", "user_traffic_mbps", "bandwidth_usage_pct",
    "signal_strength_dbm", "interference_level", "snr_db",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]


# ── Preprocessing ──────────────────────────────────────────────────────────────

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    h = df["timestamp"].dt.hour
    d = df["timestamp"].dt.dayofweek
    df["hour_sin"] = np.sin(2 * math.pi * h / 24)
    df["hour_cos"] = np.cos(2 * math.pi * h / 24)
    df["dow_sin"]  = np.sin(2 * math.pi * d / 7)
    df["dow_cos"]  = np.cos(2 * math.pi * d / 7)
    return df


def build_region_sequences(
    df: pd.DataFrame,
    lookback: int = LOOKBACK_HOURS,
    horizon: int  = FORECAST_HORIZON,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      X      : (N, lookback, n_features)
      y      : (N, horizon)              — target = bandwidth_usage_pct
      reg_ids: (N,)                      — integer region id
    """
    df = df.sort_values(["base_station_id", "timestamp"])
    df = add_time_features(df)

    scaler = StandardScaler()
    df[FEATURE_COLS] = scaler.fit_transform(df[FEATURE_COLS].fillna(0))

    le = LabelEncoder()
    df["region_id"] = le.fit_transform(df["base_station_id"])

    Xs, ys, rids = [], [], []

    for rid, grp in df.groupby("region_id"):
        grp = grp.reset_index(drop=True)
        feats  = grp[FEATURE_COLS].values.astype(np.float32)
        target = grp["bandwidth_usage_pct"].values.astype(np.float32)

        for i in range(len(grp) - lookback - horizon + 1):
            Xs.append(feats[i:i + lookback])
            ys.append(target[i + lookback:i + lookback + horizon])
            rids.append(rid)

    return np.array(Xs), np.array(ys), np.array(rids), scaler, le


class SpectrumDataset(Dataset):
    def __init__(self, X, y, reg_ids):
        self.X       = torch.tensor(X,       dtype=torch.float32)
        self.y       = torch.tensor(y,       dtype=torch.float32)
        self.reg_ids = torch.tensor(reg_ids, dtype=torch.long)

    def __len__(self):  return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.reg_ids[idx]


# ── Positional Encoding ────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


# ── Model ──────────────────────────────────────────────────────────────────────

class SpectrumTransformer(nn.Module):
    """
    Temporal Transformer encoder + region embedding → 24-hour demand forecast.
    Input  : x      (B, T, n_features)
             reg_id (B,)
    Output : (B, horizon)  — normalised bandwidth demand
    """

    def __init__(
        self,
        n_features:  int,
        n_regions:   int,
        d_model:     int = D_MODEL,
        n_heads:     int = N_HEADS,
        n_layers:    int = N_LAYERS,
        horizon:     int = FORECAST_HORIZON,
        dropout:     float = DROPOUT,
    ):
        super().__init__()
        self.input_proj  = nn.Linear(n_features, d_model)
        self.region_emb  = nn.Embedding(n_regions + 1, d_model)
        self.pos_enc     = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer    = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm        = nn.LayerNorm(d_model)
        self.head        = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, horizon),
        )

    def forward(self, x: torch.Tensor, reg_id: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        proj  = self.input_proj(x)                        # (B, T, D)
        r_emb = self.region_emb(reg_id).unsqueeze(1)      # (B, 1, D)
        proj  = proj + r_emb                              # broadcast region info
        proj  = self.pos_enc(proj)
        enc   = self.transformer(proj)                    # (B, T, D)
        # Mean-pool over time
        ctx   = self.norm(enc.mean(dim=1))                # (B, D)
        return self.head(ctx)                             # (B, horizon)


# ── Training ───────────────────────────────────────────────────────────────────

def train(
    X: np.ndarray,
    y: np.ndarray,
    reg_ids: np.ndarray,
    n_regions: int,
    save_path: str = "demand_forecaster.pt",
):
    split    = int(0.85 * len(X))
    tr_ds    = SpectrumDataset(X[:split],  y[:split],  reg_ids[:split])
    vl_ds    = SpectrumDataset(X[split:],  y[split:],  reg_ids[split:])
    tr_ld    = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    vl_ld    = DataLoader(vl_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model     = SpectrumTransformer(
        n_features=X.shape[-1], n_regions=n_regions
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, steps_per_epoch=len(tr_ld), epochs=EPOCHS
    )
    criterion = nn.HuberLoss(delta=1.0)

    best_val = float("inf")
    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        tr_loss = 0.0
        for Xb, yb, rid in tr_ld:
            Xb, yb, rid = Xb.to(DEVICE), yb.to(DEVICE), rid.to(DEVICE)
            optimizer.zero_grad()
            pred = model(Xb, rid)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tr_loss += loss.item()
        tr_loss /= len(tr_ld)

        # Validate
        model.eval()
        vl_loss = 0.0
        with torch.no_grad():
            for Xb, yb, rid in vl_ld:
                Xb, yb, rid = Xb.to(DEVICE), yb.to(DEVICE), rid.to(DEVICE)
                vl_loss += criterion(model(Xb, rid), yb).item()
        vl_loss /= len(vl_ld)

        print(f"Epoch {epoch:03d}/{EPOCHS}  train={tr_loss:.4f}  val={vl_loss:.4f}")

        if vl_loss < best_val:
            best_val = vl_loss
            torch.save({
                "model_state": model.state_dict(),
                "n_features": X.shape[-1],
                "n_regions": n_regions,
                "val_loss": vl_loss,
            }, save_path)

    print(f"\nBest val loss: {best_val:.4f}  → saved to {save_path}")
    return model


# ── Inference wrapper ──────────────────────────────────────────────────────────

class DemandForecaster:
    """
    Usage:
        fc  = DemandForecaster("demand_forecaster.pt")
        out = fc.forecast(history_df, region_id=42)
        # out["forecast_24h"] → list of 24 demand values
    """

    def __init__(self, checkpoint_path: str, scaler: StandardScaler = None):
        ckpt = torch.load(checkpoint_path, map_location=DEVICE)
        self.model = SpectrumTransformer(
            n_features=ckpt["n_features"],
            n_regions=ckpt["n_regions"],
        ).to(DEVICE)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.scaler = scaler

    @torch.no_grad()
    def forecast(
        self,
        history_df: pd.DataFrame,
        region_id: int,
    ) -> Dict:
        """
        history_df : last LOOKBACK_HOURS rows for a single base station
        region_id  : integer-encoded region identifier
        """
        history_df = add_time_features(history_df)
        feats = history_df[FEATURE_COLS].fillna(0).values[-LOOKBACK_HOURS:]
        if self.scaler:
            feats = self.scaler.transform(feats)

        x   = torch.tensor(feats, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        rid = torch.tensor([region_id], dtype=torch.long).to(DEVICE)
        out = self.model(x, rid).squeeze(0).cpu().numpy()

        return {
            "region_id":     region_id,
            "forecast_24h":  out.tolist(),
            "peak_hour":     int(out.argmax()),
            "peak_demand":   float(out.max()),
            "mean_demand":   float(out.mean()),
        }


# ── Quick demo ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Build tiny demo dataset
    n = 200
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    demo_df = pd.DataFrame({
        "base_station_id":   ["BS0001"] * n,
        "timestamp":         dates,
        "num_users":         rng.integers(10, 500, n),
        "user_traffic_mbps": rng.uniform(5, 300, n),
        "bandwidth_usage_pct": rng.uniform(10, 95, n),
        "signal_strength_dbm": rng.uniform(-100, -50, n),
        "interference_level":  rng.uniform(0, 0.5, n),
        "snr_db":              rng.uniform(5, 40, n),
    })

    X, y, reg_ids, scaler, le = build_region_sequences(demo_df, lookback=48, horizon=24)
    print(f"Sequences: X={X.shape}  y={y.shape}")

    if len(X) > 10:
        model = train(X, y, reg_ids, n_regions=le.classes_.shape[0], save_path="/tmp/demo_forecaster.pt")
        fc    = DemandForecaster("/tmp/demo_forecaster.pt", scaler=scaler)
        result = fc.forecast(demo_df.tail(48), region_id=0)
        print("\n24-hour forecast:", [f"{v:.2f}" for v in result["forecast_24h"]])
        print(f"Peak at hour {result['peak_hour']}  demand={result['peak_demand']:.2f}")
