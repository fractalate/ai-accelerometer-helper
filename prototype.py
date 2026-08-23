from collections import defaultdict
import numpy as np
import numpy.typing as npt
import torch
from torch import nn
from typing import List, Tuple
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import pyarrow.parquet as pq
import re


"""
model inputs:

accelerometer, magnetometer, gyroscope readings, and initial velocity

(N, 1) + (N, 3) + (N, 3) + (N, 3) + (1, )

(N, 10) samples 


using the model:

keep a rolling history of N accelerometer readings, run the model on that data to produce N etries of delta-velocity data points.


"""

FRAME_LENGTH = 80


def load_simulation_accelerometer_in_space_data(
    in_dir: Path,
    noisy_columns: List[str],
    target_columns: List[str],
) -> Tuple[npt.NDArray, npt.NDArray]:
    """
    Load noisy and target simulation data. Returns a pair of numpy arrays of shape:

    * (number_of_simulations, len(noisy_columns), len(number_of_samples))
    * (number_of_simulations, len(target_columns), len(number_of_samples))

    where number_of_simulations and number_of_samples is determined from the simulation data that was loaded.
    Data is loaded into columns in the order specified.
    """
    simulations = defaultdict(dict)
    number_of_samples = -1

    # Look through the dir for the noisy and target data files.
    # Keep track of the
    for file in in_dir.iterdir():
        if not file.is_file():
            continue

        m = re.match(r"^(noisy|target)_(\d+).parquet$", file.name)
        if not m:
            continue

        kind = m.group(1)
        simulation_no = int(m.group(2))

        num_rows = pq.read_metadata(file).num_rows
        if number_of_samples == -1:
            number_of_samples = num_rows
        elif number_of_samples != num_rows:
            raise RuntimeError(f"found {num_rows} rows in {file} but expected {number_of_samples} based on previously seen files. corrupt simulation data?")

        simulations[simulation_no][kind] = file

    for simulation_no, files in list(simulations.items()):
        if "noisy" not in files:
            print(f"warning: {simulation_no=} has no noisy file. skipping")
            del simulations[simulation_no]
            continue

        if "target" not in files:
            print(f"warning: {simulation_no=} has no target file. skipping")
            del simulations[simulation_no]
            continue

    if not simulations:
        raise RuntimeError("no simulation data to load. is it the right directory?")

    noisy_data = []
    target_data = []

    for files in simulations.values():
        noisy_simulation_data = []
        noisy_table = pq.read_table(
            files["noisy"], 
            columns=noisy_columns,
        )
        for column in noisy_columns:
            data = noisy_table[column].to_numpy()
            noisy_simulation_data.append(data)
        noisy_data.append(noisy_simulation_data)

        target_simulation_data = []
        target_table = pq.read_table(
            files["target"], 
            columns=target_columns,
        )
        for column in target_columns:
            data = target_table[column].to_numpy()
            target_simulation_data.append(data)
        target_data.append(target_simulation_data)

    return np.array(noisy_data), np.array(target_data)


def split_train_and_test_sets(
    noisy_data: npt.NDArray,
    target_data: npt.NDArray,
    training_fraction: float = 0.80,
) -> Tuple[
    Tuple[npt.NDArray, npt.NDArray],
    Tuple[npt.NDArray, npt.NDArray],
]:
    number_of_simulations = noisy_data.shape[0]
    number_of_training_simulations = max(
        int(number_of_simulations * training_fraction),
        1,
    )
    if number_of_simulations - number_of_training_simulations < 1:
        raise RuntimeError(f"not enough simulation data in simulation with {number_of_simulations=}")

    train_data = (
        noisy_data[:number_of_training_simulations, :, :],
        target_data[:number_of_training_simulations, :, :],
    )
    test_data = (
        noisy_data[number_of_training_simulations:, :, :],
        target_data[number_of_training_simulations:, :, :],
    )

    return train_data, test_data


# XXX idk what to call these except for "frames", but it essentially splits the long-form data into predictible
# sized batches of a certain length.
def split_single_simulation_to_frames(
    noisy_data: npt.NDArray,  # Shape should be (len(noisy_columns), number_of_samples)
    target_data: npt.NDArray,  # Shape should be (len(target_columns), number_of_samples)
    frame_length: int,
    frame_stride: int,
):
    if frame_stride < 1:
        raise ValueError(f"{frame_stride=} must be 1 or greater")

    frame_start = 0
    frame_end = frame_length
    number_of_samples = noisy_data.shape[1]

    # XXX I hate my naming in this function
    noisy_result = []
    target_result = []

    while frame_end < number_of_samples:
        noisy_frame_data = noisy_data[:, frame_start:frame_end]
        target_frame_data = target_data[:, frame_start:frame_end]

        noisy_result.append(noisy_frame_data)
        target_result.append(target_frame_data)

        frame_start += frame_stride
        frame_end += frame_stride
        break  # XXX we have to assume velocity is 0 from the start so the rest of the samples are kinda non-useful in this version

    return np.array(noisy_result), np.array(target_result)


def split_to_frames(
    noisy_data: npt.NDArray,  # Shape should be (number_of_simulations, len(noisy_columns), number_of_samples)
    target_data: npt.NDArray,  # Shape should be (number_of_simulations, len(target_columns), number_of_samples)
    frame_length: int,
    frame_stride: int,
) -> Tuple[npt.NDArray, npt.NDArray]:
    number_of_simulations = noisy_data.shape[0]

    noisy_result = []
    target_result = []

    for i in range(number_of_simulations):
        noisy_frames, target_frames = split_single_simulation_to_frames(
            noisy_data[i, :, :],
            target_data[i, :, :],
            frame_length=frame_length,
            frame_stride=frame_stride,
        )
        noisy_result.append(noisy_frames)
        target_result.append(target_frames)

    noisy_result = np.array(noisy_result)
    target_result = np.array(target_result)

    noisy_result = noisy_result.reshape(noisy_result.shape[0] * noisy_result.shape[1], *noisy_result.shape[2:])
    target_result = target_result.reshape(target_result.shape[0] * target_result.shape[1], *target_result.shape[2:])

    return noisy_result, target_result


def normalize_frames(
    noisy_data: npt.NDArray,
    target_data: npt.NDArray,
):
    # normalize time to start at 0, use time deltas
    noisy_data = noisy_data.copy()
    noisy_data[:, 0, 1:] -= noisy_data[:, 0, :-1]
    noisy_data[:, 0, 0] = 0
    # normalize position and velocity data to start at 0
    target_data = target_data.copy()
    for i in range(target_data.shape[0]):
        for j in range(target_data.shape[1]):
            target_data[i, j, :] -= target_data[i, j, 0]
    return noisy_data, target_data

noisy_data_raw, target_data_raw = load_simulation_accelerometer_in_space_data(
    Path("/home/kate/projects/simulation-accelerometer-in-space/out"),
    noisy_columns=[
        "time",
        "accelerometer_x",
        "accelerometer_y",
        "accelerometer_z",
        "magnetometer_x",
        "magnetometer_y",
        "magnetometer_z",
        "gyroscope_x",
        "gyroscope_y",
        "gyroscope_z",
    ],
    target_columns=[
        "x",
        "y",
        "z",
    ],
)

print(noisy_data_raw.shape)
print(target_data_raw.shape)

(
    (train_noisy_data, train_target_data),
    (test_noisy_data, test_target_data),
) = split_train_and_test_sets(
    noisy_data_raw,
    target_data_raw,
)

train_noisy_data, train_target_data = split_to_frames(
    train_noisy_data,
    train_target_data,
    frame_length=FRAME_LENGTH,
    frame_stride=20,
)

test_noisy_data, test_target_data = split_to_frames(
    test_noisy_data,
    test_target_data,
    frame_length=FRAME_LENGTH,
    frame_stride=20,
)

train_noisy_data, train_target_data = normalize_frames(train_noisy_data, train_target_data)
test_noisy_data, test_target_data = normalize_frames(test_noisy_data, test_target_data)

# XXX why the heck are my values float32???
train_noisy_data = torch.tensor(train_noisy_data, dtype=torch.float32)
train_target_data = torch.tensor(train_target_data, dtype=torch.float32)
test_noisy_data = torch.tensor(test_noisy_data, dtype=torch.float32)
test_target_data = torch.tensor(test_target_data, dtype=torch.float32)

print(train_noisy_data.shape)
print(train_target_data.shape)
print(test_noisy_data.shape)
print(test_target_data.shape)


class SensorDataset(Dataset):
    def __init__(self, noisy_data, target_data):
        self.noisy_data = noisy_data
        self.target_data = target_data
        self.transform = None  # XXX do I need this?

    def __len__(self):
        return self.noisy_data.shape[0]

    def __getitem__(self, idx):
        noisy = self.noisy_data[idx, :, :]
        target = self.target_data[idx, :, :]
        if self.transform:
            noisy = self.transform(noisy)
        return noisy, target


class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        #self.stack = nn.Sequential(
        #    nn.Linear(10 * FRAME_LENGTH * 2, 3 * FRAME_LENGTH)
        #)
        self.denoiser = nn.Sequential(
            nn.Conv1d(10, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 10, kernel_size=5, padding=2),
        )
        """
        self.denoiser = nn.Sequential(
            nn.Conv1d(input_size, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, input_size, kernel_size=5, padding=2),
        )
        """
        self.gru = nn.GRU(
            input_size=10,
            hidden_size=10 * 64,
            num_layers=10,
            batch_first=True,
        )
        self.output = nn.Linear(10 * 64, 3)
        self.gru2 = nn.GRU(
            input_size=3,
            hidden_size=3 * 64,
            num_layers=2,
            batch_first=True,
        )
        self.output2 = nn.Linear(3 * 64, 3)

    def forward(self, x):
        x = x.transpose(1, 2)
        noise_correction = self.denoiser(x.transpose(1, 2)).transpose(1, 2)
        x = noise_correction + x
        x, _ = self.gru(x)
        x = self.output(x)
        x, _ = self.gru2(x)
        x = self.output2(x)
        x = x.transpose(1, 2)
        return x

train_data = SensorDataset(train_noisy_data, train_target_data)
test_data = SensorDataset(test_noisy_data, test_target_data)

batch_size = 256
train_dataloader = DataLoader(train_data, batch_size=batch_size)
test_dataloader = DataLoader(test_data, batch_size=batch_size)


device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
print(f"Using {device} device")

model = NeuralNetwork().to(device)
#for name, param in model.named_parameters():
#    print(f"{name}: requires_grad={param.requires_grad}")

loss_fn = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=5,
)

def train(dataloader, model: NeuralNetwork, loss_fn, optimizer):
    size = len(dataloader.dataset)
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

        if batch % 1 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            #print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

def test(dataloader, model: NeuralNetwork, loss_fn):
    num_batches = len(dataloader)
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
    test_loss /= num_batches
    print("LR:", optimizer.param_groups[0]["lr"])
    print(f"Test Error: Avg loss: {test_loss:>8f} \n")
    return test_loss

epochs = 200
for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train(train_dataloader, model, loss_fn, optimizer)
    loss = test(test_dataloader, model, loss_fn)
    scheduler.step(loss)

    import random
    k = 0 #random.randint(0, test_noisy_data.shape[0] - 1) # fewer test cases than train cases!

    X, y = train_noisy_data[k:k+1,:,:].to(device), train_target_data[k:k+1,:,:].to(device)
    pred = model(X)
    print("training sample result")
    print((pred - y)[0,:,-5:])
    print(pred[0,:,-5:])
    print(y[0,:,-5:])
    print()

    """
    X, y = test_noisy_data[k:k+1,:,:].to(device), test_target_data[k:k+1,:,:].to(device)
    scale = X[:,1:4,:].abs().sum() / (20 * 3)
    pred = model(X)
    print(pred.shape, y.shape)
    print("test sample pred:", (pred - y)[0,:,-5:], y[0,:,-1])
    """

print("Done!")

torch.save(model.state_dict(), "model.pth")
print("Saved PyTorch Model State to model.pth")

