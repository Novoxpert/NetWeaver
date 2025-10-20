"""
NetWeaver Stock Prediction System

Loads trained model and makes predictions on new/recent stock data.
Provides investment recommendations with risk analysis.

Usage:
    python predict.py --model_path results/saved_models/best_model_CAT_20241020_1430.pth
    python predict.py --model_path results/saved_models/best_model_CAT_20241020_1430.pth --top_k 10
    python predict.py --model_path results/saved_models/best_model_CAT_20241020_1430.pth --save_results
"""

import pickle
import numpy as np
import pandas as pd
import os
import torch
import torch.nn as nn
import sys
import argparse
from datetime import datetime, timedelta
import yfinance as yf
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Add relative path
sys.path.append(os.path.join(os.path.dirname(__file__), "../apps/Financial-GraphAttention"))
from model.graph_pool import CategoricalGraph, CategoricalGraphAtt, CategoricalGraphPool

# Setup paths
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
data_dir = os.path.join(project_root, "data", "raw")
results_dir = os.path.join(project_root, "results", "predictions")
os.makedirs(results_dir, exist_ok=True)


class StockPredictor:
    """
    Main prediction system for NetWeaver model.
    
    Handles model loading, data preparation, prediction, and result analysis.
    """
    
    def __init__(self, model_path, device='cuda:0'):
        """
        Initialize predictor with trained model.
        
        Args:
            model_path (str): Path to saved model checkpoint
            device (str): PyTorch device ('cuda:0', 'cuda:1', or 'cpu')
        """
        self.device = torch.device(device if torch.cuda.is_available() and 'cuda' in device else 'cpu')
        self.model = None
        self.model_config = None
        self.company_names = None
        self.sp500_df = None
        self.scalers = {}
        
        print(f"🔧 Initializing predictor on device: {self.device}")
        self.load_model(model_path)
        self.load_company_info()
    
    def load_model(self, model_path):
        """
        Load trained model from checkpoint file.
        
        Args:
            model_path (str): Path to .pth model file
        """
        print(f"📦 Loading model from: {model_path}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        
        self.model_config = checkpoint['model_config']
        self.company_names = checkpoint['company_names']
        
        # Extract edge information
        edges = checkpoint['edges']
        inner_edge = torch.tensor(edges['inner_edge'], dtype=torch.int64).to(self.device)
        inner10_edge = torch.tensor(edges['inner10_edge'], dtype=torch.int64).to(self.device)
        inner1Sec_edge = torch.tensor(edges['inner1Sec_edge'], dtype=torch.int64).to(self.device)
        outer_edge = torch.tensor(edges['outer_edge'], dtype=torch.int64).to(self.device)
        
        # Recreate model architecture
        model_name = self.model_config['model_name']
        input_dim = self.model_config['input_dim']
        time_step = self.model_config['time_step']
        hidden_dim = self.model_config['hidden_dim']
        agg_week_num = self.model_config['agg_week_num']
        use_gru = self.model_config['use_gru']
        num_sectors = self.model_config['num_sectors']
        max_stocks = self.model_config['max_stocks']
        
        if model_name == "CG":
            self.model = CategoricalGraph(
                input_dim, time_step, hidden_dim, inner10_edge,
                outer_edge, agg_week_num, self.device
            ).to(self.device)
        elif model_name == "CAT":
            self.model = CategoricalGraphAtt(
                input_dim, time_step, hidden_dim, inner_edge, outer_edge,
                agg_week_num, use_gru, num_sectors, max_stocks, self.device
            ).to(self.device)
        elif model_name == "CPool":
            self.model = CategoricalGraphPool(
                input_dim, time_step, hidden_dim, inner_edge, inner1Sec_edge,
                outer_edge, agg_week_num, use_gru, num_sectors, max_stocks, self.device
            ).to(self.device)
        
        # Load trained weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"✅ Model loaded successfully")
        print(f"   - Architecture: {model_name}")
        print(f"   - Best MRR@10: {checkpoint['best_MRR']:.4f}")
        print(f"   - Trained epoch: {checkpoint['epoch']}")
        print(f"   - Companies: {len(self.company_names)}")
    
    def load_company_info(self):
        """Load company sector information."""
        stock_category_path = os.path.join(data_dir, "Stock_category.csv")
        self.sp500_df = pd.read_csv(stock_category_path)
        print(f"✅ Loaded {len(self.sp500_df)} company sector mappings")
    
    def download_recent_data(self, days_back=60):
        """
        Download recent stock data for prediction.
        
        Args:
            days_back (int): Number of days of historical data to download
            
        Returns:
            dict: Dictionary of stock dataframes
        """
        print(f"\n📥 Downloading recent {days_back} days of data...")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)
        
        stock_data = {}
        failed = []
        
        for i, symbol in enumerate(self.company_names):
            try:
                if (i + 1) % 20 == 0:
                    print(f"   Progress: {i+1}/{len(self.company_names)}")
                
                ticker = yf.Ticker(symbol)
                data = ticker.history(
                    start=start_date.strftime("%Y-%m-%d"),
                    end=end_date.strftime("%Y-%m-%d"),
                    interval="1d",
                    auto_adjust=True,
                    prepost=False
                )
                
                if len(data) < 30:
                    print(f"   ⚠️ {symbol}: Insufficient data ({len(data)} days)")
                    failed.append(symbol)
                    continue
                
                data = data.reset_index()
                data['Date'] = data['Date'].dt.strftime('%Y-%m-%d')
                
                stock_data[symbol] = data
                
            except Exception as e:
                print(f"   ❌ {symbol}: {str(e)}")
                failed.append(symbol)
        
        print(f"\n✅ Downloaded data for {len(stock_data)}/{len(self.company_names)} stocks")
        if failed:
            print(f"   ⚠️ Failed: {len(failed)} stocks")
        
        return stock_data
    
    def prepare_features(self, stock_data):
        """
        Prepare features from raw stock data (same as training pipeline).
        
        Args:
            stock_data (dict): Dictionary of stock dataframes
            
        Returns:
            dict: Features for each stock
        """
        print("\n⚙️ Computing features...")
        
        features = {}
        
        for symbol, data in stock_data.items():
            df = data.copy()
            
            # Normalize close prices
            scaler = StandardScaler()
            nor_close = scaler.fit_transform(df['Close'].values.reshape(-1, 1)).ravel()
            df['nor_close'] = nor_close
            self.scalers[symbol] = scaler
            
            # Return ratio
            return_ratio = []
            close_prices = df['Close'].values
            for i in range(len(close_prices)):
                if i == 0:
                    return_ratio.append(0)
                else:
                    return_ratio.append((close_prices[i] - close_prices[i-1]) / close_prices[i-1])
            df['return ratio'] = return_ratio
            
            # Relative price differences
            df['c_open'] = (df['Open'] / df['Close']) - 1
            df['c_high'] = (df['High'] / df['Close']) - 1
            df['c_low'] = (df['Low'] / df['Close']) - 1
            
            # Moving averages
            for window in [5, 10, 15, 20, 25, 30]:
                ma_values = []
                for day in range(len(df)):
                    if day >= window - 1:
                        ma = df['Close'].iloc[day - window + 1:day + 1].mean()
                        ma_values.append((ma / df['Close'].iloc[day]) - 1)
                    else:
                        ma_values.append(0)
                df[f'{window}-days'] = ma_values
            
            # Sector labels (one-hot encoding)
            sector = self.sp500_df[self.sp500_df['company'] == symbol]['category'].iloc[0]
            for cat in self.sp500_df['category'].unique():
                df[f'label_{cat}'] = 1 if cat == sector else 0
            
            features[symbol] = df
        
        print(f"✅ Features computed for {len(features)} stocks")
        return features
    
    def create_prediction_sequences(self, features, num_weeks=4):
        """
        Create sliding window sequences for prediction (last available data).
        
        Args:
            features (dict): Feature dataframes for each stock
            num_weeks (int): Number of weeks to use (default 4)
            
        Returns:
            list: List of tensors [week1, week2, week3, week4]
        """
        print(f"\n🔨 Creating {num_weeks}-week sequences...")
        
        # Skip first 30 days (for moving average warmup)
        processed_features = {}
        for symbol, df in features.items():
            processed_features[symbol] = df.iloc[30:, 7:].reset_index(drop=True)
        
        # Get reference stock (shortest length)
        ref_symbol = min(processed_features.keys(), 
                        key=lambda x: len(processed_features[x]))
        ref_length = len(processed_features[ref_symbol])
        
        print(f"   Reference stock: {ref_symbol} with {ref_length} days")
        
        if ref_length < 7 + num_weeks:
            raise ValueError(f"Insufficient data: need at least {7 + num_weeks} days, got {ref_length}")
        
        # Create sequences for last available period
        sequences = []
        
        for week_offset in range(num_weeks):
            week_data = []
            start_idx = ref_length - 7 - (num_weeks - 1 - week_offset)
            
            for symbol in self.company_names:
                if symbol in processed_features:
                    df = processed_features[symbol]
                    week_slice = df.iloc[start_idx:start_idx + 7].values
                    week_data.append(week_slice)
                else:
                    # Handle missing stocks with zeros
                    week_data.append(np.zeros((7, processed_features[ref_symbol].shape[1])))
            
            sequences.append(torch.tensor(np.array(week_data), dtype=torch.float32).to(self.device))
        
        print(f"✅ Created sequences: {[s.shape for s in sequences]}")
        return sequences
    
    def predict(self, sequences):
        """
        Make predictions using loaded model.
        
        Args:
            sequences (list): List of weekly data tensors
            
        Returns:
            tuple: (predicted_returns, predicted_directions)
        """
        print("\n🔮 Making predictions...")
        
        with torch.no_grad():
            # Unsqueeze to add batch dimension
            batch_sequences = [seq.unsqueeze(0) for seq in sequences]
            
            # Use only required number of weeks
            agg_week_num = self.model_config['agg_week_num']
            batch_sequences = batch_sequences[-agg_week_num:]
            
            # Predict
            reg_pred, cls_pred = self.model(batch_sequences)
            
            # Convert to numpy
            predicted_returns = reg_pred.cpu().numpy().flatten()
            predicted_directions = cls_pred.cpu().numpy().flatten()
        
        print("✅ Predictions completed")
        return predicted_returns, predicted_directions
    
    def analyze_predictions(self, predicted_returns, predicted_directions, top_k=10):
        """
        Analyze predictions and generate investment recommendations.
        
        Args:
            predicted_returns (np.array): Predicted return ratios
            predicted_directions (np.array): Predicted price directions
            top_k (int): Number of top stocks to recommend
            
        Returns:
            pd.DataFrame: Ranked recommendations
        """
        print(f"\n📊 Analyzing top {top_k} recommendations...")
        
        # Create results dataframe
        results = pd.DataFrame({
            'Symbol': self.company_names[:len(predicted_returns)],
            'Predicted_Return': predicted_returns,
            'Predicted_Direction': predicted_directions,
            'Direction_Binary': (predicted_directions > 0.5).astype(int)
        })
        
        # Add sector information
        results = results.merge(
            self.sp500_df[['company', 'category']].rename(columns={'company': 'Symbol'}),
            on='Symbol',
            how='left'
        )
        results.rename(columns={'category': 'Sector'}, inplace=True)
        
        # Sort by predicted return
        results = results.sort_values('Predicted_Return', ascending=False).reset_index(drop=True)
        
        # Add rank and confidence score
        results['Rank'] = range(1, len(results) + 1)
        results['Confidence'] = (results['Predicted_Direction'] * 100).round(2)
        
        # Filter only upward predictions for recommendations
        buy_recommendations = results[results['Direction_Binary'] == 1].head(top_k)
        
        return results, buy_recommendations
    
    def display_recommendations(self, recommendations, show_all=False):
        """
        Display formatted investment recommendations.
        
        Args:
            recommendations (pd.DataFrame): Top stock recommendations
            show_all (bool): Show all analysis or just summary
        """
        print("\n" + "="*100)
        print("🎯 INVESTMENT RECOMMENDATIONS")
        print("="*100)
        
        if len(recommendations) == 0:
            print("⚠️ No buy recommendations found (all stocks predicted to go down)")
            return
        
        print(f"\n📈 Top {len(recommendations)} BUY Recommendations:")
        print("-"*100)
        
        for idx, row in recommendations.iterrows():
            print(f"\n{row['Rank']}. {row['Symbol']} - {row['Sector']}")
            print(f"   Expected Return: {row['Predicted_Return']*100:+.2f}%")
            print(f"   Direction Confidence: {row['Confidence']:.1f}%")
            print(f"   Recommendation: {'STRONG BUY' if row['Confidence'] > 70 else 'BUY' if row['Confidence'] > 55 else 'HOLD'}")
        
        # Sector diversification analysis
        if show_all:
            print("\n" + "="*100)
            print("📊 SECTOR DIVERSIFICATION")
            print("="*100)
            sector_counts = recommendations['Sector'].value_counts()
            for sector, count in sector_counts.items():
                pct = (count / len(recommendations)) * 100
                print(f"   {sector}: {count} stocks ({pct:.1f}%)")
            
            # Risk analysis
            print("\n" + "="*100)
            print("⚠️ RISK ANALYSIS")
            print("="*100)
            avg_confidence = recommendations['Confidence'].mean()
            std_return = recommendations['Predicted_Return'].std()
            
            print(f"   Average Confidence: {avg_confidence:.1f}%")
            print(f"   Return Volatility: {std_return*100:.2f}%")
            
            if avg_confidence > 70:
                risk_level = "LOW"
            elif avg_confidence > 60:
                risk_level = "MEDIUM"
            else:
                risk_level = "HIGH"
            
            print(f"   Overall Risk Level: {risk_level}")
    
    def save_results(self, results, buy_recommendations, filename=None):
        """
        Save prediction results to CSV files.
        
        Args:
            results (pd.DataFrame): All predictions
            buy_recommendations (pd.DataFrame): Top buy recommendations
            filename (str): Optional custom filename
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"predictions_{timestamp}"
        
        # Save full results
        full_path = os.path.join(results_dir, f"{filename}_full.csv")
        results.to_csv(full_path, index=False)
        print(f"\n💾 Full results saved to: {full_path}")
        
        # Save buy recommendations
        buy_path = os.path.join(results_dir, f"{filename}_recommendations.csv")
        buy_recommendations.to_csv(buy_path, index=False)
        print(f"💾 Buy recommendations saved to: {buy_path}")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='NetWeaver Stock Prediction System')
    
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint (.pth file)')
    parser.add_argument('--top_k', type=int, default=10,
                       help='Number of top stocks to recommend (default: 10)')
    parser.add_argument('--days_back', type=int, default=60,
                       help='Days of historical data to download (default: 60)')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='Device to use for prediction (default: cuda:0)')
    parser.add_argument('--save_results', action='store_true',
                       help='Save prediction results to CSV files')
    parser.add_argument('--show_all', action='store_true',
                       help='Show detailed analysis including sectors and risk')
    
    return parser.parse_args()


def main():
    """Main execution function."""
    print("\n" + "="*100)
    print("NetWeaver STOCK PREDICTION SYSTEM")
    print("="*100)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    args = parse_args()
    
    try:
        # Initialize predictor
        predictor = StockPredictor(args.model_path, args.device)
        
        # Download recent data
        stock_data = predictor.download_recent_data(args.days_back)
        
        if len(stock_data) < 50:
            print(f"\n❌ Error: Insufficient stock data ({len(stock_data)} stocks)")
            print("   Need at least 50 stocks for reliable predictions")
            return
        
        # Prepare features
        features = predictor.prepare_features(stock_data)
        
        # Create sequences
        sequences = predictor.create_prediction_sequences(features)
        
        # Make predictions
        predicted_returns, predicted_directions = predictor.predict(sequences)
        
        # Analyze results
        all_results, buy_recommendations = predictor.analyze_predictions(
            predicted_returns, predicted_directions, args.top_k
        )
        
        # Display recommendations
        predictor.display_recommendations(buy_recommendations, args.show_all)
        
        # Save results if requested
        if args.save_results:
            predictor.save_results(all_results, buy_recommendations)
        
        print("\n" + "="*100)
        print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("✅ PREDICTION COMPLETED SUCCESSFULLY!")
        print("="*100)
        
    except Exception as e:
        print("\n" + "="*100)
        print("❌ ERROR DURING PREDICTION")
        print("="*100)
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()