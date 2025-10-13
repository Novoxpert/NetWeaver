# NetWeaver Analysis Module

This document explains how to use the separate analysis module for NetWeaver.

## 🚀 Usage Methods

### Method 1: Analysis During Training

During training, complete analysis runs automatically:

```bash
python src/train.py --model CAT --epochs 50 --device cuda:0
```

This method:
- ✅ Trains the model
- ✅ Saves the best model
- ✅ Runs complete analysis at the end
- ✅ Saves all outputs in a single log file

---

### Method 2: Standalone Analysis on Trained Model

If you've already trained a model and only want to run a new analysis:

```bash
python src/run_analysis.py \
    --model_path results/saved_models/best_model_CAT_20250113_1830.pth \
    --data_dir ./data \
    --output_dir ./results/analysis \
    --ks 5 10 20 \
    --num_days_show 5
```

**Parameters:**
- `--model_path`: Path to saved model file (.pth)
- `--data_dir`: Path to data directory (default: ./data)
- `--output_dir`: Path to save analysis results (default: ./results/analysis)
- `--ks`: k values for top-k analysis (default: 5 10 20)
- `--num_days_show`: Number of first/last days to show details (default: 5)

This method:
- ✅ Loads the model from file
- ✅ Loads test data
- ✅ Runs complete analysis
- ✅ Saves results in CSV and TXT files

---

## 📊 Analysis Outputs

### 1. Daily Top-K Analysis (`print_daily_top_stocks_analysis`)

For each k value (5, 10, 20):
- 📅 **Daily Details**: Shows top stocks for first and last few days
- 📊 **Overall Statistics**: Return direction accuracy and classification accuracy
- 📈 **Stock-wise Statistics**: How often each stock appears in top-k and with what accuracy
- 🏭 **Sector Statistics**: Performance of each sector in top-k
- 🔝 **Most Frequent Stocks**: Stocks that appear most often in top-k

**Sample Output:**
```
Day 1 - Top 5 Stocks:
 1. AAPL      Pred Ret:  0.0234 (↑) Real Ret:  0.0198 (↑) | Pred Dir: ↑ Real Dir: ↑ | Ret Match: ✓ Dir Match: ✓
 2. MSFT      Pred Ret:  0.0189 (↑) Real Ret:  0.0156 (↑) | Pred Dir: ↑ Real Dir: ↑ | Ret Match: ✓ Dir Match: ✓
 ...

📊 OVERALL STATISTICS (Top-5):
  Return Direction Accuracy: 67.85%
  Classification Accuracy: 73.21%
  Total Predictions: 1830

📈 STOCK-WISE ACCURACY (Top-5 selections):
Company    | Frequency | Return Acc | Cls Acc | Total Selections
AAPL       |     45.1% |      71.2% |  76.8% |  165/366
MSFT       |     38.5% |      68.9% |  74.3% |  141/366
...
```

### 2. Complete All-Stocks Analysis (`analyze_all_stocks_all_days`)

- 📊 **Overall Metrics**: Model's overall accuracy on all predictions
- 📅 **Daily Performance**: Best and worst days for the model
- 📈 **Stock-by-Stock Performance**: Accuracy for each individual stock
- 🏭 **Sector Performance**: Average performance per sector
- 💹 **Real Returns Distribution**: Complete statistics of actual returns

**Sample Output:**
```
📊 OVERALL PERFORMANCE METRICS:
  Return Direction Accuracy:  64.23%
  Classification Accuracy:    71.56%
  Mean Absolute Error (MAE):   0.012345
  Total Predictions:          36,600

📅 TOP 10 BEST DAYS (Return Direction Accuracy):
Rank Day   | Return Acc | Cls Acc | MAE      | Avg Actual
   1. Day 145 |     89.3% |   91.2% | 0.00789 |    0.01234
   2. Day  67 |     87.1% |   88.9% | 0.00812 |    0.01156
...

📈 INDIVIDUAL STOCK PERFORMANCE:
Company    | Return Acc | Cls Acc | MAE      | Avg Pred | Avg Actual | Best | Worst | Sector
AAPL       |     72.1% |  78.3% | 0.01123 |  0.00234 |    0.00198 |   45 |   234 | Technology
MSFT       |     69.8% |  76.1% | 0.01187 |  0.00189 |    0.00176 |   78 |   189 | Technology
...

🏭 SECTOR-WISE PERFORMANCE:
Sector           | Count | Return Acc | Cls Acc | MAE
Technology       |    15 |     71.2% |  77.8% | 0.01098
Healthcare       |    12 |     68.5% |  74.3% | 0.01156
...
```

### 3. CSV Output Files (Method 2 only)

When using `run_analysis.py`, results are also saved in CSV files:

```
results/analysis/
├── analysis_20250113_183045.txt          # Complete analysis log
├── stock_performance_20250113_183045.csv # Performance per stock
├── sector_performance_20250113_183045.csv # Performance per sector
└── daily_performance_20250113_183045.csv  # Daily performance
```

These files can be opened in Excel, pandas, or any other tool.

---

## 🎯 Common Use Cases

### ✅ After Training a New Model
```bash
# Training + analysis together
python src/train.py --model CAT --epochs 50
```

### ✅ Comparing Multiple Models
```bash
# Analyze first model
python src/run_analysis.py --model_path results/saved_models/model_CAT.pth

# Analyze second model
python src/run_analysis.py --model_path results/saved_models/model_CPool.pth

# Compare CSV files
```

### ✅ Analysis with Different k Values
```bash
# Only top-3 and top-15
python src/run_analysis.py \
    --model_path results/saved_models/best_model.pth \
    --ks 3 15
```

### ✅ Detailed Analysis with More Days Shown
```bash
python src/run_analysis.py \
    --model_path results/saved_models/best_model.pth \
    --num_days_show 10
```

---

## 📝 Important Notes

1. **Module Independence**: `analysis_utils.py` is completely independent and can be used in other projects
2. **Automatic Saving**: All outputs are automatically saved in log and CSV files
3. **Customizable**: You can easily add new functions to `analysis_utils.py`
4. **No Retraining Required**: You can run new analyses on previous models anytime
5. **Multi-Model Support**: Supports all models: CG, CAT, and CPool

---

## 🔧 Troubleshooting

### Problem: "Model dictionary instead of model object"
**Cause**: A dictionary was passed instead of a model object  
**Solution**: Make sure you're passing the actual model (not the checkpoint)

### Problem: "File not found"
**Cause**: Model or data file path is incorrect  
**Solution**: Check your `--model_path` and `--data_dir` paths

### Problem: CUDA out of memory error
**Cause**: Insufficient GPU memory  
**Solution**:
```bash
# Use CPU instead
python src/run_analysis.py --model_path ... --device cpu
```

---

## 📚 Main Functions in analysis_utils.py

| Function | Description | Output |
|----------|-------------|--------|
| `run_complete_analysis()` | Complete analysis (combines all analyses) | tuple of results |
| `print_daily_top_stocks_analysis()` | Daily top-k analysis | None (prints) |
| `analyze_all_stocks_all_days()` | Complete analysis of all stocks | tuple of DataFrames |
| `compute_stock_stats()` | Calculate statistics for one stock | tuple of stats |
| `compute_metrics()` | Calculate overall metrics | tuple of metrics |

---

## 💡 Advanced Tips

```python
# Load model
checkpoint = torch.load('results/saved_models/best_model.pth')
# ... initialize model and load state_dict ...

# Run analysis
stock_perf, sector_perf, daily_perf = run_complete_analysis(...)
```