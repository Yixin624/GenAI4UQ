import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.n1 = nn.InstanceNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.n2 = nn.InstanceNorm2d(ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        y = self.act(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return self.act(x + y)


class Encoder(nn.Module):
    """forward(x) -> (z, None)"""
    def __init__(self, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.InstanceNorm2d(32), nn.LeakyReLU(0.2, True),
            ResidualBlock(32),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.InstanceNorm2d(64), nn.LeakyReLU(0.2, True),
            ResidualBlock(64),
            nn.Conv2d(64,128, 3, stride=2, padding=1), nn.InstanceNorm2d(128), nn.LeakyReLU(0.2, True),
            ResidualBlock(128),
            nn.Conv2d(128,256,3, stride=2, padding=1), nn.InstanceNorm2d(256), nn.LeakyReLU(0.2, True),
            ResidualBlock(256),
            nn.Conv2d(256,512,3, stride=2, padding=1), nn.InstanceNorm2d(512), nn.LeakyReLU(0.2, True),
            ResidualBlock(512),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512*2*4, 256), nn.ReLU(True),
            nn.Linear(256, latent_dim),
        )

    def forward(self, x):
        x = x.unsqueeze(1)  # (B,H,W) -> (B,1,H,W)
        feat = self.net(x)  # (B,512,2,4)
        z = self.fc(feat)   # (B,latent_dim)
        return z, None     


class Decoder(nn.Module):
    """forward(z, _skips) -> x_hat"""
    def __init__(self, latent_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.ReLU(True),
            nn.Linear(256, 512*2*4),
            nn.Unflatten(1, (512, 2, 4)),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(512,256,4,2,1), nn.InstanceNorm2d(256), nn.LeakyReLU(0.2, True),
            ResidualBlock(256),
            nn.ConvTranspose2d(256,128,4,2,1), nn.InstanceNorm2d(128), nn.LeakyReLU(0.2, True),
            ResidualBlock(128),
            nn.ConvTranspose2d(128, 64,4,2,1), nn.InstanceNorm2d(64),  nn.LeakyReLU(0.2, True),
            ResidualBlock(64),
            nn.ConvTranspose2d( 64, 32,4,2,1), nn.InstanceNorm2d(32),  nn.LeakyReLU(0.2, True),
            ResidualBlock(32),
            nn.ConvTranspose2d( 32, 16,4,2,1), nn.InstanceNorm2d(16),  nn.LeakyReLU(0.2, True),
            nn.Conv2d(16, 1, 3, padding=1),
            nn.Sigmoid(),  
        )

    def forward(self, z, _skips=None):
        x = self.fc(z)
        x = self.deconv(x)     # (B,1,H,W)
        return x.squeeze(1)    # (B,H,W)


class AutoEncoder(nn.Module):
    def __init__(self, latent_dim=20):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def forward(self, x):
        z, _ = self.encoder(x)
        x_hat = self.decoder(z, None)
        return x_hat


    def get_loss(self, x, reconstruction):
        mse_loss = F.mse_loss(reconstruction, x)

        def total_variation_loss(img):
            # (B,H,W) -> (B,1,H,W)
            if img.dim() == 3:
                img = img.unsqueeze(1)
            tv_h = torch.abs(img[:, :, 1:, :] - img[:, :, :-1, :]).mean()
            tv_w = torch.abs(img[:, :, :, 1:] - img[:, :, :, :-1]).mean()
            return 0.5 * (tv_h + tv_w)

        tv_loss = total_variation_loss(reconstruction)

        def feature_loss(x_true, x_pred):
            return F.mse_loss(
                F.avg_pool2d(x_pred.unsqueeze(1), kernel_size=4),
                F.avg_pool2d(x_true.unsqueeze(1), kernel_size=4)
            )

        perceptual_loss = feature_loss(x, reconstruction)

        total_loss = mse_loss + 0.01 * tv_loss + 0.01 * perceptual_loss
        return total_loss


class DRWrapper:
    """
      - .inverse_transform(Z) -> (N, H*W)， scaler （N*H, W）
      - .n_components
    """
    def __init__(self, decoder: nn.Module, n_components: int, scaler=None, H=64, W=128, device='cpu'):
        self.decoder = decoder.to(device).eval()
        for p in self.decoder.parameters():
            p.requires_grad_(False)
        self.n_components = n_components
        self.scaler = scaler
        self.H, self.W = H, W
        self.device = device

    @torch.no_grad()
    def inverse_transform(self, Z_np: np.ndarray) -> np.ndarray:
        # Z_np: (N, n_components)
        Z = torch.as_tensor(Z_np, dtype=torch.float32, device=self.device)
        X_rec = self.decoder(Z, None)                 # (N, H, W)
        X_rec = X_rec.detach().cpu().numpy()          # (N, H, W)

        if self.scaler is not None:
            N, H, W = X_rec.shape
            X_flat_HW = X_rec.reshape(N * H, W)       # (N*H, W)
            X_inv = self.scaler.inverse_transform(X_flat_HW)
            X_inv = X_inv.reshape(N, H, W)            # (N, H, W)
            return X_inv.reshape(N, H * W)          # (N, H*W)
        else:
            return X_rec.reshape(Z_np.shape[0], -1)

