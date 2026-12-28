"""The network: a POD-DeepONet (Lu et al. 2022).

In a DeepONet the trunk network gives a basis over the nodes. Here the trunk is replaced by the
fixed POD modes (pod.py), so the branch network only predicts the POD coefficients from the
12 inputs. A second, small network predicts the buckling factor. Widths, depth, sigmoid
activations and initialisations follow the paper's MLPs (Pollet et al. 2026).

ShellCNN (end of the file): the paper's CNN (Section 2.3.2, Table 6). As the branch of the
CNN-DeepONet it predicts the POD coefficients from the height map and the 4 scalars; the buckling
CNN predicts the buckling factor.
"""
import torch
import torch.nn as nn


def build_mlp(in_dim, hidden_dim, out_dim, num_layers):
    """`num_layers` hidden layers of width `hidden_dim`, sigmoid activations."""
    layers = [nn.Linear(in_dim, hidden_dim), nn.Sigmoid()]
    for _ in range(num_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid()]
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class ShellPODDeepONet(nn.Module):
    def __init__(self, n_in=12, n_modes=64, branch_hidden=4096, buck_hidden=128, num_layers=3):
        super().__init__()
        self.cfg = dict(n_in=n_in, n_modes=n_modes, branch_hidden=branch_hidden,
                        buck_hidden=buck_hidden, num_layers=num_layers)
        self.branch_net = build_mlp(n_in, branch_hidden, n_modes, num_layers)   # stress coefficients
        self.buck_net = build_mlp(n_in, buck_hidden, 1, num_layers)             # buckling factor

        for m in self.branch_net:                      # semi-orthogonal init (paper, stress MLP)
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight)
                nn.init.zeros_(m.bias)
        for m in self.buck_net:                        # Xavier init (paper, buckling MLP)
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """x (N, n_in) -> POD coefficients (N, n_modes), buckling target (N, 1)."""
        return self.branch_net(x), self.buck_net(x)


# ---------------- CNN (Pollet et al. 2026, Section 2.3.2 and Table 6) ----------------
ACTIVATIONS = dict(relu=nn.ReLU, tanh=nn.Tanh)
POOLS = dict(max=nn.MaxPool2d, mean=nn.AvgPool2d)

# Table 6 of the paper (output size added when the model is built)
STRESS_CNN = dict(n_conv=4, n_kernels=4, kernel_size=7, pool_size=3, pool="max", n_features=15,
                  n_hidden=4, hidden=1024, activation="relu")
BUCK_CNN = dict(n_conv=3, n_kernels=4, kernel_size=9, pool_size=3, pool="max", n_features=29,
                n_hidden=4, hidden=256, activation="tanh")


class ShellCNN(nn.Module):
    """[convolution -> activation -> pooling] x n_conv on the height map (stride 1, no padding), a
    linear layer to n_features numbers, then the 4 scalars are added and fully connected layers give
    the output (POD coefficients or buckling factor)."""

    def __init__(self, n_conv, n_kernels, kernel_size, pool_size, pool, n_features, n_hidden, hidden,
                 activation, n_out, n_scalars=4, image_size=99):
        super().__init__()
        self.cfg = dict(n_conv=n_conv, n_kernels=n_kernels, kernel_size=kernel_size, pool_size=pool_size,
                        pool=pool, n_features=n_features, n_hidden=n_hidden, hidden=hidden,
                        activation=activation, n_out=n_out, n_scalars=n_scalars, image_size=image_size)
        act = ACTIVATIONS[activation]

        # feature extraction: each conv removes kernel_size - 1 pixels, each pooling pool_size - 1
        layers, in_ch = [], 1
        for _ in range(n_conv):
            layers += [nn.Conv2d(in_ch, n_kernels, kernel_size), act(), POOLS[pool](pool_size, stride=1)]
            in_ch = n_kernels
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():                          # size of the flattened feature maps
            n_flat = self.conv(torch.zeros(1, 1, image_size, image_size)).numel()

        # image features -> n_features numbers ("features fed into the fully connected layers")
        self.to_features = nn.Sequential(nn.Linear(n_flat, n_features), act())

        # fully connected layers: image features + scalars -> output
        fc, in_dim = [], n_features + n_scalars
        for _ in range(n_hidden):
            fc += [nn.Linear(in_dim, hidden), act()]
            in_dim = hidden
        fc.append(nn.Linear(in_dim, n_out))
        self.fc = nn.Sequential(*fc)

        for m in self.modules():                       # Xavier uniform initialisation (Table 6)
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, image, scalars):
        """image (B, 1, 99, 99), scalars (B, 4) -> (B, n_out)"""
        f = self.to_features(self.conv(image).flatten(1))
        return self.fc(torch.cat([f, scalars], dim=1))
