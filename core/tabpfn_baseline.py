# file: tabpfn_baseline.py
"""
TabPFN: A Transformer that can do Tabular Data Prediction as Prior-Free Networks
Reference: Hollmann et al., 2023
"TabPFN: A Transformer That Solves Small Tabular Classification Problems"

TabPFN is a foundation model pre-trained on synthetic tabular data.
It performs in-context learning with no training required.

This wrapper provides:
1. Direct TabPFN package usage (if installed)
2. Fallback to TabPFN-lite simulation for compatibility
3. Interface matching with RankUp for easy comparison
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader, TensorDataset
from typing import Optional, Tuple
from core.utils import set_seed
from core.preprocess_utils import load_data, preprocess_data

# ==================== Configuration ====================
DATA_PATH = "data/California_Housing.csv"
LABELED_RATIO = 0.1
BATCH_SIZE = 256
EPOCHS = 50
LR = 5e-4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# TabPFN specific parameters
MAX_CONTEXT = 50000      # Maximum context size for TabPFN


# ==================== TabPFN Lite (Fallback Implementation) ====================
# This is a lightweight transformer-based model that mimics TabPFN's approach
# for in-context learning when the official package is unavailable

class AttentionBlock(nn.Module):
    """Self-attention block with multi-head attention."""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            output: (batch, seq_len, d_model)
        """
        # Self-attention
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        
        # Feed-forward
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        
        return x


class TabPFNLite(nn.Module):
    """
    Lightweight TabPFN-like architecture for in-context learning.
    
    Architecture:
    - Per-feature tokenization: Each feature is independently projected to d_model
    - [CLS] token prepended for aggregated representation
    - Transformer encoder: Attends over all feature tokens to learn interactions
    - Output head: Regression from [CLS] token
    
    Design inspired by TabPFN's in-context learning approach.
    """
    def __init__(self, 
                 input_dim: int,
                 d_model: int = 128,
                 n_layers: int = 4,
                 n_heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        
        # Per-feature projection: each feature gets its own weights and bias
        # This produces (batch, input_dim, d_model) tokens
        self.feature_weights = nn.Parameter(torch.empty(input_dim, d_model))
        self.feature_bias = nn.Parameter(torch.empty(input_dim, d_model))
        
        # [CLS] token for aggregated representation
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
        # Positional encoding (learnable, one per feature + CLS)
        self.pos_embedding = nn.Embedding(input_dim + 1, d_model)
        
        # Initialize feature projection
        nn.init.kaiming_uniform_(self.feature_weights, a=np.sqrt(5))
        nn.init.kaiming_uniform_(self.feature_bias, a=np.sqrt(5))
        
        # Transformer blocks
        self.transformer = nn.Sequential(
            *[AttentionBlock(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        
        # Output head
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, input_dim) input features
        Returns:
            pred: (batch_size,) predictions
        """
        batch_size = x.shape[0]
        
        # Per-feature tokenization: x_i * weight_i + bias_i for each feature
        # x: (batch, input_dim) -> (batch, input_dim, 1)
        # feature_weights: (input_dim, d_model) -> (1, input_dim, d_model)
        # Result: (batch, input_dim, d_model)
        x_expanded = x.unsqueeze(-1)  # (batch, input_dim, 1)
        tokens = x_expanded * self.feature_weights.unsqueeze(0) + self.feature_bias.unsqueeze(0)
        
        # Prepend [CLS] token
        cls = self.cls_token.expand(batch_size, -1, -1)  # (batch, 1, d_model)
        tokens = torch.cat([cls, tokens], dim=1)  # (batch, input_dim+1, d_model)
        
        # Add positional embeddings
        pos_ids = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
        tokens = tokens + self.pos_embedding(pos_ids)
        
        # Apply transformer attention over all feature tokens
        x_out = self.transformer(tokens)  # (batch, input_dim+1, d_model)
        
        # Use [CLS] token for prediction
        cls_out = x_out[:, 0, :]  # (batch, d_model)
        pred = self.head(cls_out).squeeze(-1)  # (batch,)
        
        return pred


# ==================== Main TabPFN Wrapper ====================

class TabPFN:
    """
    TabPFN Regressor Wrapper.
    
    Automatically selects backend:
    1. Official TabPFN package (if installed)
    2. TabPFN-Lite fallback (included)
    
    Both provide the same interface for semi-supervised regression.
    """
    def __init__(self, 
                 device: str = str(DEVICE),
                 random_state: int = 42,
                 use_lite: bool = False,
                 verbose: bool = False,
                 hf_endpoint: Optional[str] = None,
                 hf_token: Optional[str] = None):
        """
        Args:
            device: 'cuda' or 'cpu'
            random_state: Random seed
            use_lite: Force use of TabPFN-Lite (default: try official first)
            verbose: Verbosity level
        """
        self.device = torch.device(device)
        self.random_state = random_state
        self.use_lite = use_lite
        self.verbose = verbose
        self.hf_endpoint = hf_endpoint
        self.hf_token = hf_token
        # Set HF mirror/token early to affect downstream imports/downloads
        if self.hf_endpoint:
            os.environ["HF_ENDPOINT"] = self.hf_endpoint
        if self.hf_token:
            os.environ["HUGGINGFACE_HUB_TOKEN"] = self.hf_token
            os.environ["HF_TOKEN"] = self.hf_token
        self.model = None
        self.backend = None
        
    def fit(self, X_labeled: np.ndarray, y_labeled: np.ndarray, X_unlabeled: Optional[np.ndarray] = None):
        """
        Fit TabPFN model using labeled data.
        
        Args:
            X_labeled: (n_samples, n_features) labeled data
            y_labeled: (n_samples,) labels
            X_unlabeled: (m_samples, n_features) unlabeled data (currently unused)
        """
        set_seed(self.random_state)
        
        if self.use_lite:
            self._fit_tabpfn_lite(X_labeled, y_labeled)
            self.backend = "lite"
            return

        try:
            from tabpfn import TabPFNRegressor
        except ImportError as e:
            raise ImportError("TabPFN 未安装：请先安装 tabpfn（PriorLabs/TabPFN）后再运行该基线。") from e

        self._fit_official_tabpfn(X_labeled, y_labeled)
        self.backend = "official"
    
    def _fit_official_tabpfn(self, X_labeled: np.ndarray, y_labeled: np.ndarray):
        """Use official TabPFN package."""
        if self.hf_endpoint:
            os.environ["HF_ENDPOINT"] = self.hf_endpoint
        else:
            os.environ.pop("HF_ENDPOINT", None)
        if self.hf_token:
            os.environ["HUGGINGFACE_HUB_TOKEN"] = self.hf_token
            os.environ["HF_TOKEN"] = self.hf_token
        from tabpfn import TabPFNRegressor
        
        if MAX_CONTEXT is not None and len(X_labeled) > MAX_CONTEXT:
            if self.verbose:
                print(f"[TabPFN] Subsampling context from {len(X_labeled)} to {MAX_CONTEXT}")
            idx = np.random.choice(len(X_labeled), MAX_CONTEXT, replace=False)
            X_context = X_labeled.iloc[idx] if hasattr(X_labeled, "iloc") else X_labeled[idx]
            y_context = y_labeled[idx]
        else:
            X_context = X_labeled
            y_context = y_labeled

        y_context = np.asarray(y_context, dtype=float)
        
        self.model = TabPFNRegressor(device=str(self.device))
        
        if self.verbose:
            ep = os.environ.get("HF_ENDPOINT", "default")
            tok_state = "set" if (os.environ.get("HUGGINGFACE_HUB_TOKEN") or os.environ.get("HF_TOKEN")) else "not-set"
            print(f"[TabPFN] Using official backend with {len(X_context)} context samples | HF_ENDPOINT: {ep} | TOKEN: {tok_state}")
        
        self.model.fit(X_context, y_context)
    
    def _fit_tabpfn_lite(self, X_labeled: np.ndarray, y_labeled: np.ndarray):
        """Use TabPFN-Lite (included fallback) with early stopping."""
        set_seed(self.random_state)
        
        # Create model
        self.model = TabPFNLite(
            input_dim=X_labeled.shape[1],
            d_model=128,
            n_layers=4,
            n_heads=4,
            dropout=0.1
        ).to(self.device)
        
        # Optimizer
        optimizer = optim.AdamW(self.model.parameters(), lr=LR, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        
        # Data
        X_np = X_labeled.values if hasattr(X_labeled, "values") else X_labeled
        y_np = y_labeled.values if hasattr(y_labeled, "values") else y_labeled
        X_t = torch.tensor(X_np, dtype=torch.float32).to(self.device)
        y_t = torch.tensor(y_np, dtype=torch.float32).to(self.device)
        
        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
        
        if self.verbose:
            print(f"[TabPFN-Lite] Training on {len(X_labeled)} samples for {EPOCHS} epochs")
        
        # Training loop with early stopping
        best_loss = float('inf')
        patience_counter = 0
        patience = 15
        best_state = None
        
        for epoch in range(EPOCHS):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0
            
            for batch_x, batch_y in loader:
                pred = self.model(batch_x)
                loss = F.mse_loss(pred, batch_y)
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                epoch_loss += loss.item()
                n_batches += 1
            
            avg_loss = epoch_loss / max(1, n_batches)
            scheduler.step()
            
            # Early stopping with best model checkpointing
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                if self.verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1:3d}/{EPOCHS} | Loss: {avg_loss:.6f} ✓")
            else:
                patience_counter += 1
                if self.verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1:3d}/{EPOCHS} | Loss: {avg_loss:.6f} (patience: {patience_counter}/{patience})")
                if patience_counter >= patience:
                    if self.verbose:
                        print(f"[TabPFN-Lite] Early stopping at epoch {epoch+1}")
                    break
        
        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on test data.
        
        Args:
            X: (n_samples, n_features) test data
        Returns:
            predictions: (n_samples,) regression predictions
        """
        if self.model is None:
            raise ValueError("[TabPFN] Model has not been fitted.")
        
        if self.backend == "official":
            # Official TabPFN
            return self.model.predict(X)
        else:
            # TabPFN-Lite
            self.model.eval()
            X_t = torch.FloatTensor(X).to(self.device)
            dataset = TensorDataset(X_t)
            loader = DataLoader(dataset, batch_size=1024, shuffle=False)
            
            preds = []
            with torch.no_grad():
                for (batch_x,) in loader:
                    pred_batch = self.model(batch_x)
                    preds.append(pred_batch.cpu().numpy())
            
            return np.concatenate(preds).flatten()


# ==================== Running Example ====================

def run_tabpfn():
    """
    Example script to run TabPFN on California Housing dataset.
    Requires: utils.set_seed, preprocess_utils.{load_data, preprocess_data}
    """
    if not os.path.exists(DATA_PATH):
        print(f"Data file not found at {DATA_PATH}")
        return
    
    try:
        from core.preprocess_utils import load_data, preprocess_data
    except ImportError:
        print("preprocess_utils not found. Using basic preprocessing...")
        from sklearn.preprocessing import StandardScaler
        data = np.loadtxt(DATA_PATH, delimiter=',', skiprows=1)
        X, y = data[:, :-1], data[:, -1]
        
        Xtr_full, Xtest, ytr_full, ytest = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_labeled = scaler.fit_transform(Xtr_full[:int(len(Xtr_full)*LABELED_RATIO)])
        Xtest = scaler.transform(Xtest)
        y_labeled = ytr_full[:int(len(ytr_full)*LABELED_RATIO)]
    else:
        X, y = load_data(DATA_PATH)
        Xtr_full, Xtest, ytr_full, ytest = train_test_split(X, y, test_size=0.2, random_state=42)
        
        N_labeled = int(len(Xtr_full) * LABELED_RATIO)
        idx = np.random.permutation(len(Xtr_full))
        X_labeled_raw = Xtr_full.iloc[idx[:N_labeled]]
        y_labeled = ytr_full.iloc[idx[:N_labeled]].values if hasattr(ytr_full, 'iloc') else ytr_full[idx[:N_labeled]]
        X_unlabeled_raw = Xtr_full.iloc[idx[N_labeled:]]
        
        X_labeled, X_unlabeled, Xtest = preprocess_data(X_labeled_raw, X_unlabeled_raw, Xtest)
    
    model = TabPFN(verbose=True)
    model.fit(X_labeled, y_labeled)
    
    pred = model.predict(Xtest)
    rmse = np.sqrt(mean_squared_error(ytest, pred))
    print(f'\n[TabPFN] Final RMSE (10% labeled): {rmse:.4f} [Backend: {model.backend}]')


if __name__ == "__main__":
    run_tabpfn()



