from collections import defaultdict
import json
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
        noisy_data[:number_of_training_simulations, :, :],
        target_data[:number_of_training_simulations, :, :],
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
    pass  # target data goes from absolute to delta for the frame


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
        "velocity_x",
        "velocity_y",
        "velocity_z",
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

noisy_data, target_data = split_to_frames(
    train_noisy_data,
    train_target_data,
    frame_length=40,
    frame_stride=20,
)

print(noisy_data.shape)
print(target_data.shape)

import sys
sys.exit(0)







# Loads samples and associated labels. Translates time instances into the evenly spaced
# samples.
def load_(target_path: str, noisy_path: str):
    pass


def create_batches_from_samples(data):
    datas = []
    for i in range(0, data.shape[0], 40):  # Advance 40 samples between portions of the same set of samples
        j = i + NUM_SAMPLES
        if j <= data.shape[0]:  # Lazy check to make sure we stay in bounds. There's got to be a better way.
            datas.append(data[i:j,:])
    return datas

class SensorDataset(Dataset):
    def __init__(self, sample_identifiers, transform=None):
        self.data = []
        self.labels = []
        self.transform = transform

        for sample_identifier in sample_identifiers:
            data, labels = load_samples_full(sample_identifier + '_noisy.csv', sample_identifier + '_target.csv')
            self.data.extend(create_batches_from_samples(data))
            self.labels.extend(create_batches_from_samples(labels))

        self.data = torch.tensor(np.array(self.data), dtype=torch.float32, requires_grad=True)
        self.labels = torch.tensor(np.array(self.labels), dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        sample = self.data[idx]
        label = self.labels[idx]
        if self.transform:
            sample = self.transform(sample)
        return sample, label

# Neural network should receive 9 channels of sample data over a 1 second
# interval with evenly spaced samples. My unit collected 132 samples per
# second typically. It's tempting to just use 132 samples in the 1 second,
# but since they may vary in the time difference between samples, it makes
# sense to over-sample the dataset and use a bigger number of samples than
# are available in the time period so that the unevenness in timing can be
# modeled and we don't lose readings (unless they are too close together).
# 256 is a little shy of 132*2.
#
# Proposed input shape: (BATCH_SIZE, 256, 9)
# Proposed output shape: (BATCH_SIZE, 256, 9)
#
# During training, use BATCH_SIZE of whatever's clever.
# During inference (evaluation), use BATCH_SIZE of 1.
class NeuralNetwork(nn.Module):
    def __init__(self):
        self.NUM_CHANNELS = 9
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(self.NUM_CHANNELS * NUM_SAMPLES, self.NUM_CHANNELS * NUM_SAMPLES),
            nn.ReLU(),
            nn.Linear(self.NUM_CHANNELS * NUM_SAMPLES, self.NUM_CHANNELS * NUM_SAMPLES),  # TODO: What's good in the middle?
            nn.ReLU(),
            nn.Linear(self.NUM_CHANNELS * NUM_SAMPLES, self.NUM_CHANNELS * NUM_SAMPLES),  # TODO: Really, we could have fewer items in output since we only care about the tail end of the output (we would have evaluated the model on a portion of the input before the current invocation).
        )

    def forward(self, x):
        x = self.flatten(x)  # (BATCH_SIZE, 256, 9) -> (BATCH_SIZE, 2304)
        x = self.linear_relu_stack(x)
        x = x.unflatten(1, (NUM_SAMPLES, self.NUM_CHANNELS))  # (BATCH_SIZE, 2304) -> (BATCH_SIZE, 256, 9)
        return x


training_items = []
for i in range(0, 800):
    training_items.append(f'data/out_{i:03d}')
test_items = []
for i in range(800, 1000):
    test_items.append(f'data/out_{i:03d}')
training_data = SensorDataset(training_items)
test_data = SensorDataset(test_items)

batch_size = 64
train_dataloader = DataLoader(training_data, batch_size=batch_size)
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
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)  # Stochastic gradient descent

def train(dataloader, model: NeuralNetwork, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # Compute prediction error
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 1 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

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
    print(f"Test Error: Avg loss: {test_loss:>8f} \n")

epochs = 200
for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train(train_dataloader, model, loss_fn, optimizer)
    with torch.no_grad():
        test(test_dataloader, model, loss_fn)
print("Done!")

torch.save(model.state_dict(), "model.pth")
print("Saved PyTorch Model State to model.pth")
