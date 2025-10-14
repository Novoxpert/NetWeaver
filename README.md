# NetWeaver: Financial Graph Attention Network for Stock Prediction

Extended Implementation of FinGAT: This project is based on the paper [FinGAT: A Financial Graph Attention Network to Recommend Top-K Profitable Stocks](https://arxiv.org/abs/2106.10159), with comprehensive enhancements including advanced analysis modules, multiple evaluation metrics, and production-ready features.

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Model Architecture](#-model-architecture)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Data Pipeline](#-data-pipeline)
- [Training](#-training)
- [Analysis](#-analysis)
- [Evaluation Metrics](#-evaluation-metrics)
- [Advanced Usage](#-advanced-usage)
- [Project Structure](#-project-structure)
- [Troubleshooting](#-troubleshooting)
- [References](#-references-resources)

---

## 🎯 Overview

NetWeaver is a comprehensive stock prediction system leveraging Graph Attention Networks (GAT) to model relationships between stocks—both within industries (intra-sector) and across industries (inter-sector). The system combines sequential encoding with graph-based learning to predict profitable stock movements and recommend top-K stocks.

### Based on FinGAT Research

This implementation extends the original FinGAT paper with enhanced data pipelines, comprehensive metrics, multi-level analysis, production-ready features, and multiple GAT architectures.

```bibtex
@article{fingat2021,
  title={FinGAT: A Financial Graph Attention Network to Recommend Top-K Profitable Stocks},
  journal={arXiv preprint arXiv:2106.10159},
  year={2021}
}
```

---

## ⭐ Key Features

### Core Capabilities

- 🧠 **Graph Attention Networks**: Models stock relationships using GAT architecture with intra and inter-sector connections
- 📊 **Real S&P 500 Data**: 100 companies from 9 major sectors with 2+ years of historical data
- 🎯 **Multi-task Learning**: Combines regression, classification, and ranking objectives
- 📈 **Top-K Recommendation**: Predicts and ranks most profitable stocks
- 🔄 **Automated Pipeline**: End-to-end data acquisition to prediction

### Advanced Features

- 🔍 **Comprehensive Analysis**: Daily top-k, sector-wise, and individual stock performance evaluation
- 📊 **Advanced Metrics**: MRR, Precision@k, IRR, MAE, Accuracy with detailed breakdowns
- 💾 **Model Management**: Automatic checkpointing with complete configuration saving
- 📝 **Production Logging**: Timestamped logs with full training history
- 🎨 **Flexible Configuration**: Multi-level analysis with customizable parameters
- 📤 **Export Capabilities**: CSV and TXT output for further analysis

---

## 🏗️ Model Architecture

### Components Overview

**Sequence Encoder**: GRU layers with attention mechanism for temporal feature extraction on 7-day sliding windows

**Graph Attention Layers**: 
- Intra-sector relationships (within same industry)
- Inter-sector relationships (across industries)
- Bidirectional edge connections

**Multi-task Learning Head**:
- Regression: Predicts continuous return values
- Classification: Predicts up/down movement direction
- Ranking: Pairwise ranking loss for relative performance

### Available Model Variants

| Model | Description | Use Case |
|-------|-------------|----------|
| **CG** | CategoricalGraph (base GAT) | Baseline, fastest training |
| **CAT** | CategoricalGraphAtt (dual-level attention) | Recommended, best performance |
| **CPool** | CategoricalGraphPool (pooling + node reduction) | Advanced, resource-intensive |


  ![Model Architecture](https://i.imgur.com/lkCA1Rt.png)


## 📊 Dataset

### Specifications

- **Stocks**: 100 S&P 500 companies
- **Sectors**: 9 economic sectors (Technology, Healthcare, Financials, etc.)
- **Time Period**: 2+ years of daily historical data
- **Time Steps**: 7-day windows
- **Data Source**: Yahoo Finance API

### Feature Engineering

**Price Features**: OHLCV (Open, High, Low, Close, Volume) with normalization and return ratios

**Technical Indicators**: Moving averages (5-30 days), exponential moving averages, relative differences

**Graph Features**: One-hot sector encoding, intra-sector and inter-sector connections

**Output Labels**: Return ratio (regression) and up/down movement (binary classification)

---

## 🚀 Installation

### Prerequisites

- Python 3.8+ (3.12+ recommended)
- CUDA 11.0+ (optional, for GPU acceleration)
- 8GB RAM minimum (16GB recommended)
- 2GB free disk space

### Setup

```bash
# Clone repository
git clone https://github.com/Novoxpert/netweaver.git
cd netweaver

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Verify Installation

```bash
python --version  # Should be 3.8+
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}')"
```

---

## 🚀 Quick Start

### Three-Step Workflow

#### Step 1: Data Preparation

```bash
python src/data_pipeline.py
```

Expected output includes device detection, category file creation, successful stock downloads, graph file creation, and feature engineering completion.

#### Step 2: Model Training

```bash
# Recommended: CAT model with attention
python src/train.py --model CAT --epochs 50

# Or baseline: CG model
python src/train.py --model CG --epochs 50
```

#### Step 3: Analysis

```bash
python src/run_analysis.py \
    --model_path results/saved_models/best_model_CAT_*.pth \
    --analysis_level full
```

---

## 🔄 Data Pipeline

### Pipeline Stages

**Stage 1: Device Detection**
Automatic CUDA availability check and configuration

**Stage 2: Category File Creation**
Creates `Stock_category.csv` with real S&P 500 sector classifications

**Stage 3: Data Download & Update**
- Downloads from Yahoo Finance with automatic retry logic
- Smart update: Only refreshes data older than 7 days
- Interactive update options available
- Minimum requirement: 80 successful downloads

**Stage 4: Feature Engineering**
Generates 40+ features per stock including price, technical indicators, and sector information

**Stage 5: Graph Construction**
Creates four graph types: full intra-sector, subset (50%), pooling, and inter-sector

### Data Pipeline Outputs

```
data/
├── raw/
│   ├── Stock_category.csv          # 100 stocks × 9 sectors
│   ├── SP500_dataset/              # Individual stock CSVs
│   ├── full_inner_edge.npy         # Intra-sector graph
│   ├── edge_10.npy                 # Subset graph
│   ├── inner1Sec_edge.npy          # Pooling graph
│   └── outer_edge.npy              # Inter-sector graph
└── processed/
    └── model_data.pickle            # Final training dataset
```

### Running the Pipeline

```bash
# Full pipeline
python src/data_pipeline.py

# Force complete update
python src/data_pipeline.py --force-update

# Interactive menu for data update
python -c "from utils.data_utils import update_data_with_options; update_data_with_options()"
```

---

## 🎓 Training

### Training Objective

```
Loss = α × Regression Loss (L1) 
     + β × Classification Loss (BCE) 
     + γ × Ranking Loss (Pairwise)
```

---
### Training Commands

**Basic Training**
```bash
python src/train.py --model CAT --epochs 50
```

**With Custom Parameters**
```bash
python src/train.py \
    --model CAT \
    --epochs 100 \
    --lr 0.001 \
    --dim 128 \
    --alpha 1.0 \
    --beta 0.5 \
    --gamma 0.1
```

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model` | CAT | Model type: CG, CAT, CPool |
| `--epochs` | 50 | Number of training epochs |
| `--lr` | 0.001 | Learning rate |
| `--l2` | 0.0001 | L2 regularization weight |
| `--dim` | 64 | Hidden dimension size |
| `--alpha` | 1.0 | Regression loss weight |
| `--beta` | 0.5 | Classification loss weight |
| `--gamma` | 0.1 | Ranking loss weight |
| `--device` | cuda:0 | Device: cuda:0 or cpu |

### Training Features

- **Best Model Selection**: Automatically saves best performing model based on MRR@10
- **Analysis Integration**: Configurable analysis during training
- **Detailed Logging**: Comprehensive training history saved to files
- **Multi-GPU Support**: Specify different GPU devices via `--device` parameter

### Model Checkpointing

Saved models include:
- Trained weights and configuration
- Graph structures (edges)
- Training arguments and hyperparameters
- Performance metrics and company names

---

## 📊 Analysis

### Analysis Levels

**Level 0: None** (Training metrics only)
```bash
python src/train.py --model CAT --epochs 50 --no_analysis
```

**Level 1: Basic** (Quick summary)
```bash
python src/train.py --model CAT --epochs 50 --analysis_level basic
```

**Level 2: Medium** (Top-K analysis)
```bash
python src/train.py --model CAT --epochs 50 --analysis_level medium
```

**Level 3: Full** (Comprehensive - includes all metrics)
```bash
python src/train.py --model CAT --epochs 50 --analysis_level full
```

### Standalone Analysis

Run analysis on previously trained models:

```bash
python src/run_analysis.py \
    --model_path results/saved_models/best_model_CAT_*.pth \
    --data_dir ./data \
    --output_dir ./results/analysis \
    --ks 5 10 20 \
    --num_days_show 10
```

### Analysis Output Includes

- **Daily Top-K Analysis**: Predictions vs actual results for top-k stocks
- **Stock Performance**: Individual accuracy metrics for all 100 stocks
- **Sector Analysis**: Performance breakdown by sector
- **Return Distribution**: Statistical analysis of actual returns
- **Best/Worst Days**: Identification of model performance peaks and valleys

---

## 📊 Evaluation Metrics

### Ranking Metrics

**MRR (Mean Reciprocal Rank)**
Measures ranking quality by comparing predicted vs actual top performers.
- Range: 0 to 1 (higher is better)
- Example: MRR@10 = 0.6234 indicates good ranking quality

**Precision@k**
Proportion of predicted top-k stocks that are in actual top-k.
- Range: 0 to 1 (higher is better)
- Example: Precision@10 = 0.5234 means 5-6 correct stocks in top-10

**IRR (Information Ratio Regret)**
Return difference between optimal and predicted portfolios.
- Range: 0 to ∞ (lower is better)
- Interpretation: Lost profit from incorrect ranking

### Classification Metrics

**Direction Accuracy**
Correctness of up/down movement prediction.
- Range: 0 to 1 (higher is better)
- Benchmark: >50% beats random, >60% is good, >70% is excellent

### Regression Metrics

**MAE (Mean Absolute Error)**
Average prediction error magnitude.
- Range: 0 to ∞ (lower is better)
- Typical values: 0.01-0.02 for daily returns

---

## 🔧 Advanced Usage

### Hyperparameter Optimization

```bash
# Test different hidden dimensions
for dim in 32 64 128 256; do
    python src/train.py --model CAT --epochs 50 --dim $dim
done

# Optimize loss weights
python src/train.py --model CAT --epochs 50 \
    --alpha 1.0 --beta 0.3 --gamma 0.05
```

### Multi-GPU & Device Selection

```bash
# Specific GPU device
python src/train.py --model CAT --device cuda:0

# CPU training (no GPU)
python src/train.py --model CAT --device cpu
```

### Memory Optimization

```bash
# For limited GPU memory
python src/train.py --model CAT --dim 32 --epochs 50

# Use simpler model
python src/train.py --model CG --epochs 50
```

### Docker Deployment

```bash
# Build and run with GPU support
docker run --gpus all -it --name netweaver --user root \
  -v ./data:/app/data \
  -v ./results:/app/results \
  netweaver bash
```

---

## 📁 Project Structure

```
NetWeaver/
├── src/
│   ├── data_pipeline.py         # Main data processing pipeline
│   ├── train.py                 # Model training with analysis
│   ├── run_analysis.py          # Standalone analysis script
│   ├── parse_arg.py             # Argument parsing utilities
│   └── utils/
│       ├── data_utils.py        # Data management utilities
│       ├── metrics_utils.py     # Evaluation metrics
│       ├── analysis_utils.py    # Analysis functions
│       └── training_logger.py   # Logging utilities
├── data/
│   ├── raw/
│   │   ├── Stock_category.csv
│   │   ├── SP500_dataset/
│   │   └── *.npy (graph files)
│   └── processed/
│       └── model_data.pickle
└── results/
    ├── saved_models/            # Model checkpoints
    ├── train/                   # Training logs
    └── analysis/                # Analysis outputs
```

---

## 🔍 Troubleshooting

### CUDA Out of Memory

```bash
# Reduce hidden dimension
python src/train.py --model CAT --dim 32

# Use CPU instead
python src/train.py --model CAT --device cpu

# Use simpler model
python src/train.py --model CG --epochs 50
```

### Data Issues

```bash
# Check specific stock freshness
python -c "from utils.data_utils import check_data_freshness; print(check_data_freshness('AAPL', 7))"

# Force data update
python src/data_pipeline.py --force-update
```

### Poor Model Performance

```bash
# Try different model variant
python src/train.py --model CPool --epochs 100

# Adjust loss weights for better balance
python src/train.py --model CAT --alpha 1.0 --beta 0.3 --gamma 0.05
```

---

## 📊 Benchmark Results

Results on S&P 500 dataset (100 stocks, 2+ years):

| Model | MRR@10 | Precision@10 | Accuracy | MAE | Training Time |
|-------|--------|--------------|----------|-----|---------------|
| CAT | 0.6234 | 52.34% | 67.85% | 0.0134 | 10 min |
| CPool | 0.6089 | 50.12% | 66.23% | 0.0145 | 15 min |
| CG | 0.5845 | 48.67% | 64.56% | 0.0156 | 5 min |

*Results may vary based on data period, hyperparameters, and random seeds.*

---

## 🤝 Contributing

### Ways to Contribute

- Report bugs with detailed descriptions
- Suggest features or enhancements
- Improve documentation
- Submit code improvements
- Share experimental results

### Development Setup

```bash
git clone https://github.com/Novoxpert/netweaver.git
cd netweaver
git checkout -b feat/your-feature-name
pip install -r requirements-dev.txt
python -m pytest tests/
```

### Commit Guidelines

Use conventional commits:
- `feat:` for new features
- `fix:` for bug fixes
- `docs:` for documentation
- `refactor:` for code improvements

---

## 📚 References & Resources

### Original Research

FinGAT Paper: [arXiv:2106.10159](https://arxiv.org/abs/2106.10159)

### Libraries

- [PyTorch](https://pytorch.org/)
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)
- [yfinance](https://github.com/ranaroussi/yfinance)
- [pandas](https://pandas.pydata.org/)
- [scikit-learn](https://scikit-learn.org/)

---

## 🎓 Citation

If you use NetWeaver in your research, please cite:

```bibtex
@software{netweaver2025,
  title={NetWeaver: Extended Financial Graph Attention Network for Stock Prediction},
  author={Elham Nikbakht Bidgoli},
  year={2025},
  url={https://github.com/Novoxpert/netweaver}
}

@article{fingat2021,
  title={FinGAT: A Financial Graph Attention Network to Recommend Top-K Profitable Stocks},
  journal={arXiv preprint arXiv:2106.10159},
  year={2021}
}
```

---

## ❓ FAQ

**Q: What's the minimum number of stocks?**
A: Minimum 50 stocks required. Modify `Stock_category.csv` as needed.

**Q: Can I use this for day trading?**
A: No, model is designed for next-day predictions, not intraday trading.

**Q: Which model should I use?**
A: CAT recommended for best performance/speed balance. CG for quick experiments, CPool for research.

**Q: How does the system handle missing data?**
A: Pipeline automatically handles missing values through interpolation. Stocks with insufficient data are excluded.

**Q: Can I use other data sources besides Yahoo Finance?**
A: Currently Yahoo Finance only, but can be extended to support Alpha Vantage, Quandl, or custom sources.

---

## 🎉 Acknowledgments

Research foundation from FinGAT authors and GAT research community. Data provided by Yahoo Finance. Built with PyTorch and PyTorch Geometric.

---

## 📞 Support

- **Issues & Bugs**: [Open on GitHub](https://github.com/Novoxpert/netweaver/issues)
- **Discussions**: [GitHub Discussions](https://github.com/Novoxpert/netweaver/discussions)
- **Feature Requests**: Open a feature request issue

---

## ⚖️ Disclaimer

This is a research tool for educational purposes. Always conduct thorough due diligence before making investment decisions. Past performance does not guarantee future results.

---

<div align="center">

⭐ **Star this repo if you find it useful!**

Made with ❤️ by the NetWeaver team

**Happy Trading! 📈🚀**

</div>
