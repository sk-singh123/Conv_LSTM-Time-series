# Forecasting Ocean Chlorophyll with ConvLSTM and Graph Neural Networks

Can a model look at the last 5 days of satellite chlorophyll data and tell you what the next 15 days will look like?

That's the question behind this project. I started with a **ConvLSTM Encoder-Decoder**, a model that treats each day as an image and learns how it changes over time. Then I wanted to know whether a completely different way of looking at the same data, treating the ocean as a **graph** of connected points, would do better. So this repo now contains both, and a fair side-by-side comparison.

---

## About this project

Phytoplankton are tiny plants floating in the ocean. They produce a large share of the oxygen we breathe and feed almost everything else in the sea. Satellites can't count them directly, but they can measure **chlorophyll-a**, the green pigment inside them. More chlorophyll usually means more phytoplankton.

Being able to forecast chlorophyll a couple of weeks ahead is useful in practice. Fishing fleets follow it, scientists use it to spot algal blooms early, and it helps track how the ocean responds to monsoon winds and upwelling.

This is a **spatiotemporal forecasting** problem: the answer depends on both *where* (space) and *when* (time). Every day is a 48 × 48 map, and what happens at one point depends on its neighbours and on the days before. That's why I picked models that handle space and time together, rather than forecasting each pixel on its own.

**What I did, step by step:**

1. Took 4 years of daily satellite chlorophyll data for one patch of the Indian Ocean and cut it into 48 × 48 maps.
2. Cleaned it (missing values set to 0) and normalised it (z-score).
3. Turned the long series into training examples: every 5 consecutive days is one input, and the 15 days after it are the target.
4. Built a **ConvLSTM Encoder-Decoder** in TensorFlow/Keras. It reached **R² = 0.8185 on day 1** and **0.5157 averaged over 15 days**.
5. Rebuilt everything in **PyTorch** and added two graph-based models (**GNN-LSTM** and **GNN-LSTM Encoder-Decoder**) plus a simple persistence baseline, all trained and tested in exactly the same way.

**Key points at a glance**

| | |
|---|---|
| Problem | Multi-step spatiotemporal forecasting (5 days in → 15 days out) |
| Data | Satellite Chlorophyll-a, 1,492 days, 48 × 48 grid |
| Main model | ConvLSTM Encoder-Decoder (~319K parameters) |
| Compared with | GNN-LSTM, GNN-LSTM Encoder-Decoder, Persistence |
| Metrics | MSE, MAE, R² for each forecast day |
| Frameworks | TensorFlow/Keras (original), PyTorch (comparison) |

---

## What's in this repo

| File | What it is |
|---|---|
| `Chlorophyll_CHL.ipynb` | My original ConvLSTM Encoder-Decoder in TensorFlow/Keras on the chlorophyll data |
| `Untitled7adt.ipynb` | An earlier experiment with the same model on sea surface height (ADT) data |
| `Compare_Models_PyTorch.ipynb` | **The comparison notebook (version 2).** ConvLSTM-ED vs GNN-LSTM vs GNN-LSTM Encoder-Decoder, all in PyTorch, 3 seeds each |
| `images/` | Charts and maps from the version 1 run |
| `compare_models_pytorch.py` | The same code as a Python file (opens as cells in VS Code) |
| `requirements.txt` | Libraries you need |

---

## The data

- **What:** Chlorophyll-a (CHL) concentration measured by satellite, in mg/m³. Chlorophyll tells you how much phytoplankton is in the water, which is basically the base of the ocean food chain.
- **Where:** A 48 × 48 grid covering 6–8°N and 51–53°E, in the western Indian Ocean off the coast of Somalia.
- **When:** 1,492 daily maps, from 1 December 2016 to 31 December 2020.
- **File:** `filtered6_8_51_53.nc` (NetCDF, about 14 MB). It isn't in this repo because of its size.

**The task:** give the model 5 days of maps, and ask it to predict the next 15 days of maps.

```
  Input: 5 days                         Output: 15 days
  [d1][d2][d3][d4][d5]   ──model──>     [d6][d7] ... [d20]
   each one is a 48 × 48 map             each one is a 48 × 48 map
```

---

## The models

### 1. ConvLSTM Encoder-Decoder (my original model)

A normal LSTM is good at sequences but knows nothing about space. A **ConvLSTM** fixes that by replacing the matrix multiplications inside the LSTM with **3 × 3 convolutions**. So every pixel's memory is updated using its own past *and* its neighbours.

The **encoder** reads the 5 input days and squeezes them into a memory state. The **decoder** starts from that memory and unrolls 15 steps, one per future day. A couple of small convolution layers at the end turn the decoder's output into a chlorophyll map.

```mermaid
flowchart LR
    A["5 input days<br/>5 × 48 × 48"] --> B["Encoder<br/>ConvLSTM, 64 filters, 3×3"]
    B -- "memory (h, c)" --> C["Decoder<br/>ConvLSTM, 64 filters<br/>runs 15 steps"]
    C --> D["BatchNorm → Conv 3×3 (32) → ReLU<br/>BatchNorm → Conv 1×1 (1)"]
    D --> E["15 predicted days<br/>15 × 48 × 48"]
```

About **319K parameters**.

**Layer by layer** (from the Keras model summary, batch size shown as `None`):

| # | Layer | What it does | Output shape | Parameters |
|---|---|---|---|---|
| 1 | Input (encoder) | 5 past days | (None, 5, 48, 48, 1) | 0 |
| 2 | ConvLSTM2D, 64 filters, 3×3 | Reads the 5 days and keeps only its final memory (h, c) | 2 × (None, 48, 48, 64) | 150,016 |
| 3 | Input (decoder) | 15 empty (all-zero) frames, one per future day | (None, 15, 48, 48, 1) | 0 |
| 4 | ConvLSTM2D, 64 filters, 3×3 | Starts from the encoder's memory and unrolls 15 steps | (None, 15, 48, 48, 64) | 150,016 |
| 5 | BatchNormalization | Keeps values in a stable range | (None, 15, 48, 48, 64) | 256 |
| 6 | TimeDistributed Conv2D, 32 filters, 3×3, ReLU | Refines each predicted day | (None, 15, 48, 48, 32) | 18,464 |
| 7 | BatchNormalization | | (None, 15, 48, 48, 32) | 128 |
| 8 | TimeDistributed Conv2D, 1 filter, 1×1, linear | Turns 32 features into 1 chlorophyll value per pixel | (None, 15, 48, 48, 1) | 33 |
| | **Total** | | | **318,913** (318,721 trainable) |

Where the 150,016 comes from: each ConvLSTM has 4 gates (input, forget, output, candidate). Each gate is a 3×3 convolution over the input (1 channel) plus the previous memory (64 channels), giving 64 output filters: 4 × (3 × 3 × 65 × 64 + 64) = 150,016.

**How I trained it**

| Setting | Value |
|---|---|
| Loss | Mean Squared Error (MSE) |
| Optimiser | Adam, learning rate 0.0001, gradient clipping 1.0 |
| Batch size | 2 |
| Epochs | up to 50, early stopping with patience 5 (best weights kept) |
| Split | first 80% of windows for training, last 20% for testing (in time order, no shuffling across the split) |
| Normalisation | z-score: (value − mean) / std |

### Turning the grid into a graph

For the next two models, I stopped thinking of the data as an image. Instead:

- Every grid cell is a **node**. That's 48 × 48 = **2,304 nodes**.
- Each node is **connected to its 8 neighbours** (and to itself).

```
   o───o───o
   │ ╲ │ ╱ │        the middle cell is connected to all 8 cells
   o───●───o        around it, like a king's moves in chess
   │ ╱ │ ╲ │
   o───o───o
```

A **Graph Convolution (GCN)** layer then updates each node by mixing in information from its neighbours:

**new features = ReLU( Â · X · W )**

Here **X** is the node features, **W** is a learned weight matrix, and **Â** is the connection matrix. In version 2, Â simply **averages** each cell with its neighbours (every row adds up to 1), so a corner cell with 4 links and a middle cell with 9 links end up on the same scale.

Why bother? On a regular grid like this one, a GCN and a convolution are similar. But the graph version opens the door to things a CNN can't easily do: connecting points by ocean currents instead of distance, dropping land or cloud pixels cleanly, or working with irregular stations. This comparison is the first step: does the graph idea hold up on a simple grid?

### 2. GNN-LSTM

The simplest graph model I could think of:

1. For **each** input day, two GCN layers (32 → 64 features) let every cell look at its neighbours.
2. **One shared LSTM** reads each cell's 5-day sequence. All 2,304 cells use the same LSTM weights, so it learns one general rule for how chlorophyll evolves.
3. A small dense layer takes the LSTM's final state and outputs **all 15 future days in one go**.

```mermaid
flowchart LR
    A["5 input days<br/>2304 nodes each"] --> B["GCN (32) → GCN (64)<br/>applied to every day"]
    B --> C["Shared LSTM (64)<br/>one 5-step sequence per node"]
    C --> D["Dense (64) → Dense (15)"]
    D --> E["15 predicted days<br/>reshaped back to 48 × 48"]
```

About **41K parameters**, roughly 8× smaller than the ConvLSTM.

| # | Layer | Output shape | Parameters |
|---|---|---|---|
| 1 | Input, reshaped from image to nodes | (B, 5, 2304, 1) | 0 |
| 2 | GCN 1 → 32, ReLU | (B, 5, 2304, 32) | 64 |
| 3 | GCN 32 → 64, ReLU | (B, 5, 2304, 64) | 2,112 |
| 4 | Dropout 0.1, then reshaped to one sequence per node | (B × 2304, 5, 64) | 0 |
| 5 | LSTM, 64 units (last state only) | (B × 2304, 64) | 33,280 |
| 6 | Dense 64, ReLU | (B × 2304, 64) | 4,160 |
| 7 | Dense 15 (one value per future day) | (B × 2304, 15) | 975 |
| 8 | Reshaped back to maps | (B, 15, 1, 48, 48) | 0 |
| | **Total** | | **40,591** |

### 3. GNN-LSTM Encoder-Decoder

This is the graph version of my ConvLSTM-ED. The encoder is the same as above, but instead of predicting all 15 days at once, a **decoder LSTM** steps through the future one day at a time. After decoding, one more GCN layer makes neighbouring cells agree with each other, so the predicted maps stay smooth.

```mermaid
flowchart LR
    A["5 input days"] --> B["GCN (32) → GCN (64)"]
    B --> C["Encoder LSTM (64)"]
    C -- "memory (h, c)" --> D["Decoder LSTM (64)<br/>runs 15 steps"]
    D --> E["LayerNorm → GCN (32) → Linear (1)"]
    E --> F["15 predicted days<br/>48 × 48"]
```

About **71K parameters**.

| # | Layer | Output shape | Parameters |
|---|---|---|---|
| 1 | Input, reshaped to nodes | (B, 5, 2304, 1) | 0 |
| 2 | GCN 1 → 32, ReLU | (B, 5, 2304, 32) | 64 |
| 3 | GCN 32 → 64, ReLU | (B, 5, 2304, 64) | 2,112 |
| 4 | Encoder LSTM, 64 units → memory (h, c) | 2 × (B × 2304, 64) | 33,280 |
| 5 | Decoder LSTM, 64 units, 15 steps (gets h as input at every step) | (B × 2304, 15, 64) | 33,280 |
| 6 | LayerNorm | (B × 2304, 15, 64) | 128 |
| 7 | GCN 64 → 32, ReLU (applied to each future day) | (B, 15, 2304, 32) | 2,080 |
| 8 | Linear 32 → 1 | (B, 15, 2304, 1) | 33 |
| 9 | Reshaped back to maps | (B, 15, 1, 48, 48) | 0 |
| | **Total** | | **70,977** |

`B` is the batch size. Every node shares the same LSTM weights, which is why the graph models stay so small.

### All three side by side

| | ConvLSTM-ED | GNN-LSTM | GNN-LSTM-ED |
|---|---|---|---|
| How it sees space | 3×3 convolution inside the LSTM | 2 GCN layers before the LSTM | 2 GCN layers before, 1 after |
| How it sees time | ConvLSTM encoder + decoder | One LSTM per node (shared weights) | LSTM encoder + LSTM decoder |
| How it predicts 15 days | Decoder unrolls 15 steps | All 15 days at once from one dense layer | Decoder unrolls 15 steps |
| Parameters | 318,913 | 40,591 | 70,977 |

### Baseline: Persistence

Before trusting any model, it's worth asking how well a "dumb" guess does. Persistence just says **the next 15 days will look exactly like today**. Chlorophyll changes slowly, so this is surprisingly hard to beat for the first few days. If a model can't beat it, it hasn't really learned anything.

---

## Keeping the comparison fair

All four approaches see exactly the same thing:

- Same data, same NaN handling, same 5-in / 15-out windows
- Same **test set**: the last 20% of the time series, never seen during training
- Same training setup for every model: MSE loss, Adam, gradient clipping at 1.0, the same batch size and the same early-stopping rule
- Same metrics: MSE, MAE and R² for each of the 15 forecast days

Two things I changed from my original notebook while building this:

1. **Early stopping now watches a separate validation set.** In the original notebook it watched the test set, which quietly leaks information about the test data into training. Now the validation set is carved out of the training period instead.
2. **Normalisation uses training data only.** The mean and standard deviation are calculated from the training period, not the whole dataset.

Because of these changes, the ConvLSTM numbers from the new notebook won't exactly match my original ones. They're a more honest version of them.

---

## Results

### Version 1 (first PyTorch run, one seed)

Settings: z-score normalisation, models predict the full map, Adam with learning rate 1e-4, batch size 2, early stopping after 5 epochs, seed 42. Trained on an RTX 4060 laptop GPU.

| Model | Parameters | R² day 1 | R² day 15 | R² average | RMSE (mg/m³) | Training time |
|---|---|---|---|---|---|---|
| **GNN-LSTM-ED** | 70,977 | **0.860** | **0.392** | **0.529** | **0.0714** | 218 s |
| GNN-LSTM | 40,591 | 0.844 | 0.387 | 0.507 | 0.0730 | 152 s |
| ConvLSTM-ED | 318,721 | 0.847 | 0.338 | 0.492 | 0.0741 | 196 s |
| Persistence | 0 | 0.860 | 0.046 | 0.301 | 0.0869 | - |

![R² and MSE per forecast day, version 1](images/v1_metrics_per_day.png)

**What I took from this:**

- **The graph models won, and they're much smaller.** GNN-LSTM-ED had the best average R² (0.529) with 4.5× fewer parameters than the ConvLSTM. Even the simple GNN-LSTM beat the ConvLSTM on average.
- **All three models are far better than persistence for longer forecasts.** By day 15, persistence is basically useless (R² 0.05), while the models still explain about 34–39% of the variation.
- **But on day 1, no model beat persistence.** Chlorophyll changes slowly, so "tomorrow = today" is very hard to beat for the first day or two.
- **The predicted maps are too smooth and have a frame around the edges.** You can see it below: the models get the big pattern right but lose fine detail, and there's a bright or dark border.
- **Training stopped early (8–11 epochs) and training loss stayed far above validation loss.** That points to a few extreme bloom values dominating the loss.

![Actual vs predicted, day 1](images/v1_maps_day1.png)
![Actual vs predicted, day 15](images/v1_maps_day15.png)

The differences between the three models are small (0.49 to 0.53) and come from a single run, so I can't call a clear winner from this alone.

### Version 2 (current notebook)

Each change targets one of the problems above:

| Change | Why |
|---|---|
| **Predict the change from the last day** instead of the whole map. Each model starts out exactly equal to persistence and only learns what's different. | Day 1 no better than persistence; blurry maps |
| **Log-transform chlorophyll** before normalising (metrics are still in mg/m³) | A few bloom spikes dominated training |
| **Replicate padding** in the ConvLSTM, **neighbour averaging** in the graph | Frame around the edges of the maps |
| **Learning rate 1e-3 that halves when progress stalls**, patience 10, up to 100 epochs, batch size 8 | Training stopped too early |
| **3 random seeds per model**, reported as mean ± std | One run can't separate a real difference from luck |
| **Skill vs persistence** chart, day by day | Shows clearly where each model adds value |

Version 2 results: *running now, I'll add them here.*

---

## How to run it

1. **Clone the repo and install the libraries**
   ```bash
   git clone https://github.com/sk-singh123/Conv_LSTM-Time-series.git
   cd Conv_LSTM-Time-series
   pip install -r requirements.txt
   ```

2. **Get PyTorch with GPU support (optional but much faster).** On Windows, a plain `pip install torch` gives you the CPU version. Use the command for your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/), for example:
   ```bash
   pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
   ```
   Check it with:
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

3. **Put the data file** `filtered6_8_51_53.nc` in the same folder.

4. **Open `Compare_Models_PyTorch.ipynb` and run all cells.** The first line printed tells you whether it's using the GPU. To test quickly without the data file, set `USE_SYNTHETIC_DATA = True` at the top. For a faster single run, set `SEEDS = [42]`.

   Results go into `results/` (tables, charts, maps) and the trained weights into `saved_models/`.

---

## What I'd like to try next

- Build the graph from **correlation** between cells (or let the model learn it) instead of just physical neighbours
- Try **graph attention (GAT)** instead of plain GCN, so the model decides which neighbours matter more
- Use a longer input window (10 or 15 days) to see if more history helps the later forecast days

---

## Tools

Python, PyTorch, TensorFlow/Keras (original notebook), xarray, NumPy, pandas, scikit-learn, Matplotlib.

*Author: [sk-singh123](https://github.com/sk-singh123)*
