import torch
import torch.nn as nn


class PatchTokenizer(nn.Module):
    """History tokens of patch_size hours each, and the query token of the step to predict.

    Per hour the channels are the state values (0 where missing), their validity flags and the
    forcing context. A window of L hours is cut into L / patch_size patches without overlap;
    the last patch ends at the last hour of the window. With patch_size 1 a patch is one hour.
    """

    def __init__(self, n_forcing_context, n_window, n_input, d_model, patch_size):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        n_hourly_channels = 2 * n_window + n_forcing_context
        self.patch_projection = nn.Linear(patch_size * n_hourly_channels, d_model)
        self.step_projection = nn.Linear(n_input, d_model)

    def hourly_channels(self, state_window, X_dyn_window):
        """(N, L, H, W, channels) windows -> (N*H*W, L, C): values, flags, forcings per hour."""
        values = torch.nan_to_num(state_window, nan=0.0)
        mask = torch.isfinite(state_window).to(state_window.dtype)
        # forcings must be NaN-free too: one NaN token poisons the whole
        # sequence through attention, and NaN activations poison the weight
        # gradients even for samples the masked loss excludes
        forcing_values = torch.nan_to_num(X_dyn_window, nan=0.0)
        full_window = torch.cat([values, mask, forcing_values], dim=-1)
        N, L, H, W, C = full_window.shape
        return full_window.permute(0, 2, 3, 1, 4).reshape(-1, L, C)

    def to_patches(self, hourly):
        """(B, L, C) -> (B, L / patch_size, patch_size * C), hours oldest to newest in a patch."""
        B, L, C = hourly.shape
        if L % self.patch_size != 0:
            raise ValueError(f"a window of {L} hours is not a multiple of patch_size={self.patch_size}")
        n_patches = L // self.patch_size
        return hourly.reshape(B, n_patches, self.patch_size * C)

    def forward(self, state_window, X_dyn_window, step_X_dyn):
        hourly = self.hourly_channels(state_window, X_dyn_window)
        patches = self.to_patches(hourly)
        patch_tokens = self.patch_projection(patches)

        step_values = torch.nan_to_num(step_X_dyn, nan=0.0)
        step_token = self.step_projection(step_values).reshape(-1, self.d_model).unsqueeze(1)

        tokens = torch.cat([patch_tokens, step_token], dim=1)

        return tokens
