import torch

NUM_CHANNELS = 32
BLOCK_DILATIONS = [1, 2, 4, 8, 16, 32, 16, 8, 4, 2, 1]
KERNEL_SIZE = 3
DISP_SCALE = (
    128.0  # Input disparity scaling. Fixed, since trained weights depend on it.
)


class ResidualBlock(torch.nn.Module):
    """Pre-activation residual block: x + conv(relu(norm(x))).

    The dilated convolution keeps the height and width unchanged.

    Args:
        dilation: Dilation of the 3x3 convolution.
        channels: Number of input and output channels.
    """

    def __init__(self, dilation, channels=NUM_CHANNELS):
        super().__init__()
        self.batch_norm = torch.nn.BatchNorm2d(channels)
        self.relu = torch.nn.ReLU()
        self.conv = torch.nn.Conv2d(
            channels,
            channels,
            kernel_size=KERNEL_SIZE,
            dilation=dilation,
            padding=dilation * (KERNEL_SIZE - 1) // 2,
        )

    def forward(self, x):
        return x + self.conv(self.relu(self.batch_norm(x)))


class RefineNet(torch.nn.Module):
    """Refine an SGM disparity map and predict its per-pixel uncertainty.

    Outputs SGM's disparity plus a learned correction, and the log of a
    Laplacian scale b (the expected absolute error, in pixels). The final
    convolution is zero-initialized, so an untrained network returns SGM's
    disparity unchanged, with b = 1 everywhere.

    Args:
        in_channels: Number of input channels.
        channels: Width of the network.
        dilations: Dilation of each residual block.
    """

    def __init__(self, in_channels=5, channels=NUM_CHANNELS, dilations=BLOCK_DILATIONS):
        super().__init__()
        self.config = {
            "in_channels": in_channels,
            "channels": channels,
            "dilations": list(dilations),
        }
        self.stem = torch.nn.Conv2d(in_channels, channels, KERNEL_SIZE, padding=1)
        self.blocks = torch.nn.Sequential(
            *[ResidualBlock(d, channels=channels) for d in dilations]
        )
        head_conv = torch.nn.Conv2d(channels, 2, KERNEL_SIZE, padding=1)
        self.head = torch.nn.Sequential(
            torch.nn.BatchNorm2d(channels), torch.nn.ReLU(), head_conv
        )

        torch.nn.init.zeros_(head_conv.weight)
        assert head_conv.bias is not None
        torch.nn.init.zeros_(head_conv.bias)

    def forward(self, x):
        """Run the network.

        Args:
            x: (B, 5, H, W) input. Channels, in order: SGM disparity divided
                by DISP_SCALE (holes set to 0), SGM validity mask (0 or 1),
                and the left image's R, G, B, divided by 255.

        Returns:
            (refined, log_b): two (B, 1, H, W) tensors. refined is the
            refined disparity in pixels; log_b is the log of the Laplacian
            scale b.
        """
        features = self.blocks(self.stem(x))
        out = self.head(features)
        correction = out[:, 0:1]
        log_b = out[:, 1:2]

        sgm = x[:, 0:1] * DISP_SCALE
        refined = sgm + correction
        return refined, log_b
