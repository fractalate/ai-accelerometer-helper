import optuna
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


class DenoiseModel(nn.Module):
    def __init__(
        self,
        dimensions: int,
        input_size: int,
        hidden_layer_size: int=16,
        number_of_nonlinear_steps: int=1,
        kernel_size: int=5,
    ):
        super().__init__()

        assert dimensions >= 1
        assert input_size >= 1
        assert hidden_layer_size >= 1
        assert number_of_nonlinear_steps >= 1
        assert kernel_size >= 1

        self.dimensions = dimensions
        self.input_size = input_size
        self.hidden_layer_size = hidden_layer_size
        self.number_of_nonlinear_steps = number_of_nonlinear_steps
        self.kernel_size = kernel_size

        layers = [
            nn.Conv1d(
                1,
                hidden_layer_size,
                kernel_size=kernel_size,
                padding="same",
            ),
            nn.ReLU(),
        ]

        for _ in range(number_of_nonlinear_steps - 1):
            layers.extend([
                nn.Conv1d(
                    hidden_layer_size,
                    hidden_layer_size,
                    kernel_size=kernel_size,
                    padding="same",
                ),
                nn.ReLU(),
            ])
        
        layers.extend([
            nn.Conv1d(
                hidden_layer_size,
                1,
                kernel_size=kernel_size,
                padding="same",
            ),
        ])

        self.determine_noise = nn.Sequential(*layers)

    def forward(self, x):
        batch, dimensions, input_size = x.shape

        z = x.reshape(batch * dimensions, 1, input_size)
        noise = self.determine_noise(z)
        noise = noise.reshape(batch, dimensions, input_size)

        return x - noise


class GenericDataset(Dataset):
    def __init__(self, samples, targets):
        self.samples = samples
        self.targets = targets
        self.transform = None

    def __len__(self):
        return self.samples.shape[0]

    def __getitem__(self, idx):
        noisy = self.samples[idx, :, :]
        target = self.targets[idx, :, :]
        if self.transform:
            noisy = self.transform(noisy)
        return noisy, target


def make_linear_signal(dimensions, input_size):
    channels = []
    for _ in range(dimensions):
        scale = torch.rand(1)[0] * 20
        start, end = ((torch.rand(2) * 2 - 1) * scale).tolist()
        channels.append(torch.linspace(start, end, input_size))
    return torch.stack(channels)


def make_multiple_linear_signals(count, dimensions, input_size):
    signals = []
    for _ in range(count):
        signals.append(make_linear_signal(dimensions, input_size))
    return torch.stack(signals)


def make_noise(dimensions, input_size):
    channels = []
    for _ in range(dimensions):
        amplitude = torch.rand(1)[0] * 3
        channels.append(
            ((torch.rand(input_size) * 2) - 1) * amplitude
        )
    return torch.stack(channels)


def make_multiple_noise(count, dimensions, input_size):
    signals = []
    for _ in range(count):
        signals.append(make_noise(dimensions, input_size))
    return torch.stack(signals)


def train_denoise_model(
    dimensions: int,
    input_size: int,
):
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using {device} device")

    best_loss = float('inf')
    best_model = None

    def objective(trial):
        nonlocal best_loss, best_model

        hidden_layer_size = trial.suggest_int("hidden_layer_size", 8, 64)
        number_of_nonlinear_steps = trial.suggest_int("number_of_nonlinear_steps", 1, 4)
        kernel_size = trial.suggest_categorical(
            "kernel_size",
            [3, 5, 7, 9],
        )
        lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)

        def train(dataloader, model: DenoiseModel, loss_fn, optimizer):
            model.train()
            for batch, (X, y) in enumerate(dataloader):
                X, y = X.to(device), y.to(device)

                optimizer.zero_grad()

                # Compute prediction error
                pred = model(X)
                loss = loss_fn(pred, y)

                # Backpropagation
                loss.backward()
                optimizer.step()

        def test(dataloader, model: DenoiseModel, loss_fn):
            num_batches = len(dataloader)
            model.eval()
            test_loss = 0
            with torch.no_grad():
                for X, y in dataloader:
                    X, y = X.to(device), y.to(device)
                    pred = model(X)
                    test_loss += loss_fn(pred, y).item()
            test_loss /= num_batches
            return test_loss

        model = DenoiseModel(
            dimensions=dimensions,
            input_size=input_size,
            hidden_layer_size=hidden_layer_size,
            number_of_nonlinear_steps=number_of_nonlinear_steps,
            kernel_size=kernel_size,
        ).to(device)

        targets = make_multiple_linear_signals(1024, dimensions, input_size)
        noise = torch.rand((1024, dimensions, input_size)) * torch.rand((1024, 1, 1))
        samples = targets + noise
        train_data = GenericDataset(samples, targets)
        train_dataloader = DataLoader(train_data, batch_size=8, shuffle=True)

        test_targets = make_multiple_linear_signals(1024, dimensions, input_size)
        test_noise = torch.rand((1024, dimensions, input_size)) * torch.rand((1024, 1, 1))
        test_samples = test_targets + test_noise
        test_data = GenericDataset(test_samples, test_targets)
        test_dataloader = DataLoader(test_data, batch_size=8, shuffle=True)

        loss_fn = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        print(
            "trial:", trial.number,
            "hidden_layer_size:", hidden_layer_size,
            "steps:", number_of_nonlinear_steps,
            "kernel:", kernel_size,
            "x:", samples.shape,
        )

        print(
            "params:",
            sum(p.numel() for p in model.parameters())
        )

        epochs = 250
        for _ in range(epochs):
            train(train_dataloader, model, loss_fn, optimizer)

        test_loss = test(test_dataloader, model, loss_fn)

        print("test_loss:", test_loss)

        if test_loss < best_loss:
            best_loss = test_loss
            best_model = model.to("cpu")

        return test_loss

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=100)

    print(study.best_params)
    print("loss:", best_loss)

    return best_model


# we usually have 10 channels, but we're not denoising the time component, so we make a model handling 9 channels
model = train_denoise_model(9, 133)
