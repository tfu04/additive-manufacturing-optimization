import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, integrate
from scipy.interpolate import interp1d
from scipy.signal import find_peaks
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings('ignore')


class PSDAnalyzer:
    """
    Advanced Particle Size Distribution Analysis
    """
    
    def __init__(self, psd_data: Dict, config):
        self.psd_data = psd_data
        self.config = config
        self.psd_metrics = {}
        
    def comprehensive_psd_analysis(self):
        """Execute full PSD analysis pipeline"""
        print("\n" + "=" * 80)
        print("PARTICLE SIZE DISTRIBUTION ANALYSIS")
        print("=" * 80)
        
        # 1. Extract and clean PSD data
        virgin_psd, recycled_psd = self._extract_psd_curves()
        
        # 2. Calculate distribution metrics
        self._calculate_psd_metrics(virgin_psd, recycled_psd)
        
        # 3. Statistical comparison
        self._statistical_comparison(virgin_psd, recycled_psd)
        
        # 4. Visualizations
        self._visualize_psd_comparison(virgin_psd, recycled_psd)
        
        return self.psd_metrics
    
    def _extract_psd_curves(self):
        """Extract and structure PSD data - FIXED for actual CSV format"""
        print("\n" + "-" * 80)
        print("PSD DATA EXTRACTION")
        print("-" * 80)
        
        virgin_curves = []
        recycled_curves = []
        
        # Process virgin PSD data
        # Format: First row contains labels "Size Classes (?m)" and "Volume Density (%)"
        # Data starts from row 1 (index 1)
        # Each pair of columns = (Size, Volume Density)
        
        if 'virgin' in self.psd_data:
            for df in self.psd_data['virgin']:
                # Each pair of columns is one PSD curve
                # Columns are: [Sample1, Sample1.1, Sample2, Sample2.1, ...]
                # where odd indices = Size, even indices = Volume Density
                
                cols = df.columns.tolist()
                
                for i in range(0, len(cols), 2):
                    if i+1 < len(cols):
                        size_col = cols[i]
                        volume_col = cols[i+1]
                        
                        # Skip first row (contains labels), extract numeric data
                        size_data = pd.to_numeric(df[size_col].iloc[1:], errors='coerce')
                        volume_data = pd.to_numeric(df[volume_col].iloc[1:], errors='coerce')
                        
                        # Remove NaN values
                        valid_mask = ~(size_data.isna() | volume_data.isna())
                        
                        if valid_mask.sum() > 10:  # At least 10 valid points
                            virgin_curves.append({
                                'size': size_data[valid_mask].values,
                                'volume': volume_data[valid_mask].values,
                                'sample_id': size_col  # Use column name as sample ID
                            })
        
        # Process recycled PSD data (same format)
        if 'recycled' in self.psd_data:
            df = self.psd_data['recycled']
            cols = df.columns.tolist()
            
            for i in range(0, len(cols), 2):
                if i+1 < len(cols):
                    size_col = cols[i]
                    volume_col = cols[i+1]
                    
                    size_data = pd.to_numeric(df[size_col].iloc[1:], errors='coerce')
                    volume_data = pd.to_numeric(df[volume_col].iloc[1:], errors='coerce')
                    
                    valid_mask = ~(size_data.isna() | volume_data.isna())
                    
                    if valid_mask.sum() > 10:
                        recycled_curves.append({
                            'size': size_data[valid_mask].values,
                            'volume': volume_data[valid_mask].values,
                            'sample_id': size_col
                        })
        
        print(f"✓ Virgin PSD curves extracted: {len(virgin_curves)}")
        print(f"✓ Recycled PSD curves extracted: {len(recycled_curves)}")
        
        if len(virgin_curves) > 0:
            print(f"  Virgin samples: {[c['sample_id'] for c in virgin_curves[:3]]}...")
        if len(recycled_curves) > 0:
            print(f"  Recycled samples: {[c['sample_id'] for c in recycled_curves[:3]]}...")
        
        return virgin_curves, recycled_curves
    
    def _calculate_psd_metrics(self, virgin_curves, recycled_curves):
        """Calculate key PSD metrics"""
        print("\n" + "-" * 80)
        print("PSD METRICS CALCULATION")
        print("-" * 80)
        
        def calculate_metrics(curves):
            """Calculate metrics for a set of curves"""
            metrics = []
            
            for curve in curves:
                size = curve['size']
                volume = curve['volume']
                
                if len(size) < 10 or volume.sum() == 0:
                    continue
                
                # Normalize volume to cumulative distribution
                cumulative = np.cumsum(volume) / volume.sum()
                
                # Interpolate for percentile calculation
                interp_func = interp1d(cumulative, size, 
                                      bounds_error=False, 
                                      fill_value=(size[0], size[-1]))
                
                # Calculate D10, D50, D90
                try:
                    d10 = float(interp_func(0.10))
                    d50 = float(interp_func(0.50))
                    d90 = float(interp_func(0.90))
                    
                    # Calculate span
                    span = (d90 - d10) / d50 if d50 > 0 else np.nan
                    
                    # Calculate mean and std
                    mean_size = np.average(size, weights=volume)
                    variance = np.average((size - mean_size)**2, weights=volume)
                    std_size = np.sqrt(variance)
                    
                    # Calculate skewness
                    skewness = np.average((size - mean_size)**3, weights=volume) / (std_size**3)
                    
                    # Find peak
                    peak_idx = np.argmax(volume)
                    peak_size = size[peak_idx]
                    
                    # Calculate fines fraction (< 10 µm)
                    fines_mask = size < 10
                    fines_fraction = volume[fines_mask].sum() / volume.sum() * 100 if fines_mask.any() else 0
                    
                    # Calculate coarse fraction (> 50 µm)
                    coarse_mask = size > 50
                    coarse_fraction = volume[coarse_mask].sum() / volume.sum() * 100 if coarse_mask.any() else 0
                    
                    metrics.append({
                        'sample_id': curve['sample_id'],
                        'D10': d10,
                        'D50': d50,
                        'D90': d90,
                        'Span': span,
                        'Mean': mean_size,
                        'Std': std_size,
                        'Skewness': skewness,
                        'Peak': peak_size,
                        'Fines_pct': fines_fraction,
                        'Coarse_pct': coarse_fraction
                    })
                    
                except Exception as e:
                    print(f"  ⚠ Error calculating metrics for {curve['sample_id']}: {e}")
                    continue
            
            return pd.DataFrame(metrics)
        
        # Calculate for both powder types
        virgin_metrics = calculate_metrics(virgin_curves)
        recycled_metrics = calculate_metrics(recycled_curves)
        
        print("\nVirgin Powder Statistics:")
        if not virgin_metrics.empty:
            print(virgin_metrics[['D10', 'D50', 'D90', 'Span']].describe())
        
        print("\nRecycled Powder Statistics:")
        if not recycled_metrics.empty:
            print(recycled_metrics[['D10', 'D50', 'D90', 'Span']].describe())
        
        self.psd_metrics['virgin'] = virgin_metrics
        self.psd_metrics['recycled'] = recycled_metrics
    
    def _statistical_comparison(self, virgin_curves, recycled_curves):
        """Statistical tests comparing virgin vs recycled"""
        print("\n" + "-" * 80)
        print("STATISTICAL COMPARISON: Virgin vs Recycled")
        print("-" * 80)
        
        virgin_metrics = self.psd_metrics.get('virgin')
        recycled_metrics = self.psd_metrics.get('recycled')
        
        if virgin_metrics is None or recycled_metrics is None:
            print("  ⚠ Insufficient data for statistical comparison")
            return
        
        if virgin_metrics.empty or recycled_metrics.empty:
            print("  ⚠ Empty metrics dataframe")
            return
        
        # Compare key metrics
        metrics_to_compare = ['D10', 'D50', 'D90', 'Span', 'Fines_pct', 'Coarse_pct']
        
        print("\nT-Test Results:")
        print("-" * 60)
        
        comparison_results = []
        
        for metric in metrics_to_compare:
            if metric not in virgin_metrics.columns or metric not in recycled_metrics.columns:
                continue
            
            virgin_values = virgin_metrics[metric].dropna()
            recycled_values = recycled_metrics[metric].dropna()
            
            if len(virgin_values) < 2 or len(recycled_values) < 2:
                continue
            
            # Perform t-test
            t_stat, p_value = stats.ttest_ind(virgin_values, recycled_values)
            
            # Calculate effect size (Cohen's d)
            pooled_std = np.sqrt((virgin_values.std()**2 + recycled_values.std()**2) / 2)
            cohens_d = (virgin_values.mean() - recycled_values.mean()) / pooled_std if pooled_std > 0 else 0
            
            # Interpretation
            if abs(cohens_d) < 0.2:
                effect = "negligible"
            elif abs(cohens_d) < 0.5:
                effect = "small"
            elif abs(cohens_d) < 0.8:
                effect = "medium"
            else:
                effect = "large"
            
            significance = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
            
            print(f"{metric:15s}: Virgin={virgin_values.mean():7.2f}, Recycled={recycled_values.mean():7.2f}")
            print(f"                 t={t_stat:7.3f}, p={p_value:.4f} {significance}, d={cohens_d:+.3f} ({effect})")
            print()
            
            comparison_results.append({
                'Metric': metric,
                'Virgin_Mean': virgin_values.mean(),
                'Recycled_Mean': recycled_values.mean(),
                'Difference': virgin_values.mean() - recycled_values.mean(),
                'p_value': p_value,
                'Cohens_d': cohens_d,
                'Effect_Size': effect,
                'Significant': p_value < 0.05
            })
        
        self.psd_metrics['comparison'] = pd.DataFrame(comparison_results)
        
        # Kolmogorov-Smirnov test for distribution shape
        print("\nKolmogorov-Smirnov Test (Distribution Shape):")
        print("-" * 60)
        
        if len(virgin_curves) > 0 and len(recycled_curves) > 0:
            # Use D50 values for KS test
            virgin_d50 = virgin_metrics['D50'].dropna().values
            recycled_d50 = recycled_metrics['D50'].dropna().values
            
            if len(virgin_d50) > 0 and len(recycled_d50) > 0:
                ks_stat, ks_p = stats.ks_2samp(virgin_d50, recycled_d50)
                print(f"KS Statistic: {ks_stat:.4f}")
                print(f"P-value: {ks_p:.4f}")
                
                if ks_p < 0.05:
                    print("✓ Distributions are significantly different")
                else:
                    print("○ Distributions are not significantly different")
    
    def _visualize_psd_comparison(self, virgin_curves, recycled_curves):
        """Create comprehensive PSD visualizations"""
        print("\n" + "-" * 80)
        print("GENERATING PSD VISUALIZATIONS")
        print("-" * 80)
        
        # Check if we have any data
        if len(virgin_curves) == 0 and len(recycled_curves) == 0:
            print("  ⚠ No PSD curves available - skipping visualization")
            return
        
        fig = plt.figure(figsize=(24, 16))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Overlay of all curves
        ax1 = fig.add_subplot(gs[0, :2])
        
        # Plot virgin curves
        for curve in virgin_curves[:10]:  # Limit to first 10
            ax1.plot(curve['size'], curve['volume'], 
                    color='blue', alpha=0.3, linewidth=1)
        
        # Plot recycled curves
        for curve in recycled_curves[:10]:
            ax1.plot(curve['size'], curve['volume'], 
                    color='red', alpha=0.3, linewidth=1)
        
        # Calculate and plot means
        if len(virgin_curves) > 0:
            # Interpolate all to common size grid
            common_sizes = np.logspace(np.log10(0.01), np.log10(100), 100)
            virgin_interp = []
            
            for curve in virgin_curves:
                interp_func = interp1d(curve['size'], curve['volume'], 
                                      bounds_error=False, fill_value=0)
                virgin_interp.append(interp_func(common_sizes))
            
            virgin_mean = np.mean(virgin_interp, axis=0)
            ax1.plot(common_sizes, virgin_mean, 
                    color='darkblue', linewidth=3, label='Virgin (mean)')
        
        if len(recycled_curves) > 0:
            recycled_interp = []
            
            for curve in recycled_curves:
                interp_func = interp1d(curve['size'], curve['volume'], 
                                      bounds_error=False, fill_value=0)
                recycled_interp.append(interp_func(common_sizes))
            
            recycled_mean = np.mean(recycled_interp, axis=0)
            ax1.plot(common_sizes, recycled_mean, 
                    color='darkred', linewidth=3, label='Recycled (mean)')
        
        ax1.set_xscale('log')
        ax1.set_xlabel('Particle Size (µm)', fontsize=12)
        ax1.set_ylabel('Volume Density (%)', fontsize=12)
        ax1.set_title('Particle Size Distribution Comparison', 
                     fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # 2. Box plots of key metrics
        ax2 = fig.add_subplot(gs[0, 2])
        
        virgin_metrics = self.psd_metrics.get('virgin')
        recycled_metrics = self.psd_metrics.get('recycled')
        
        if (virgin_metrics is not None and recycled_metrics is not None and
            not virgin_metrics.empty and not recycled_metrics.empty and
            'D50' in virgin_metrics.columns and 'D50' in recycled_metrics.columns):
            d50_data = [
                virgin_metrics['D50'].dropna().values,
                recycled_metrics['D50'].dropna().values
            ]
            
            bp = ax2.boxplot(d50_data, labels=['Virgin', 'Recycled'],
                            patch_artist=True)
            bp['boxes'][0].set_facecolor('lightblue')
            bp['boxes'][1].set_facecolor('lightcoral')
            
            ax2.set_ylabel('D50 (µm)', fontsize=12)
            ax2.set_title('Median Particle Size\nComparison', 
                         fontsize=12, fontweight='bold')
            ax2.grid(axis='y', alpha=0.3)
        
        # 3. D10, D50, D90 comparison
        ax3 = fig.add_subplot(gs[1, 0])
        
        if (virgin_metrics is not None and recycled_metrics is not None and
            not virgin_metrics.empty and not recycled_metrics.empty):
            metrics = ['D10', 'D50', 'D90']
            # Check if all metrics exist
            if all(m in virgin_metrics.columns and m in recycled_metrics.columns for m in metrics):
                x = np.arange(len(metrics))
                width = 0.35
                
                virgin_means = [virgin_metrics[m].mean() for m in metrics]
                recycled_means = [recycled_metrics[m].mean() for m in metrics]
                
                ax3.bar(x - width/2, virgin_means, width, label='Virgin', color='steelblue')
                ax3.bar(x + width/2, recycled_means, width, label='Recycled', color='coral')
                
                ax3.set_xticks(x)
                ax3.set_xticklabels(metrics)
                ax3.set_ylabel('Particle Size (µm)', fontsize=12)
                ax3.set_title('Percentile Comparison', fontsize=12, fontweight='bold')
                ax3.legend()
                ax3.grid(axis='y', alpha=0.3)
        
        # 4. Span comparison
        ax4 = fig.add_subplot(gs[1, 1])
        
        if (virgin_metrics is not None and recycled_metrics is not None and
            not virgin_metrics.empty and not recycled_metrics.empty and
            'Span' in virgin_metrics.columns and 'Span' in recycled_metrics.columns):
            span_data = [
                virgin_metrics['Span'].dropna().values,
                recycled_metrics['Span'].dropna().values
            ]
            
            bp = ax4.boxplot(span_data, labels=['Virgin', 'Recycled'],
                            patch_artist=True)
            bp['boxes'][0].set_facecolor('lightblue')
            bp['boxes'][1].set_facecolor('lightcoral')
            
            ax4.set_ylabel('Span (D90-D10)/D50', fontsize=12)
            ax4.set_title('Distribution Width\nComparison', 
                         fontsize=12, fontweight='bold')
            ax4.grid(axis='y', alpha=0.3)
        
        # 5. Fines and coarse fractions
        ax5 = fig.add_subplot(gs[1, 2])
        
        if (virgin_metrics is not None and recycled_metrics is not None and
            not virgin_metrics.empty and not recycled_metrics.empty and
            'Fines_pct' in virgin_metrics.columns and 'Coarse_pct' in virgin_metrics.columns):
            categories = ['Fines\n(<10µm)', 'Coarse\n(>50µm)']
            x = np.arange(len(categories))
            width = 0.35
            
            virgin_fractions = [
                virgin_metrics['Fines_pct'].mean(),
                virgin_metrics['Coarse_pct'].mean()
            ]
            recycled_fractions = [
                recycled_metrics['Fines_pct'].mean(),
                recycled_metrics['Coarse_pct'].mean()
            ]
            
            ax5.bar(x - width/2, virgin_fractions, width, 
                   label='Virgin', color='steelblue')
            ax5.bar(x + width/2, recycled_fractions, width, 
                   label='Recycled', color='coral')
            
            ax5.set_xticks(x)
            ax5.set_xticklabels(categories)
            ax5.set_ylabel('Fraction (%)', fontsize=12)
            ax5.set_title('Extreme Size Fractions', fontsize=12, fontweight='bold')
            ax5.legend()
            ax5.grid(axis='y', alpha=0.3)
        
        # 6. Cumulative distributions
        ax6 = fig.add_subplot(gs[2, :2])
        
        for curve in virgin_curves[:5]:
            cumulative = np.cumsum(curve['volume']) / curve['volume'].sum() * 100
            ax6.plot(curve['size'], cumulative, color='blue', alpha=0.3, linewidth=1)
        
        for curve in recycled_curves[:5]:
            cumulative = np.cumsum(curve['volume']) / curve['volume'].sum() * 100
            ax6.plot(curve['size'], cumulative, color='red', alpha=0.3, linewidth=1)
        
        # Add median lines
        ax6.axhline(50, color='gray', linestyle='--', alpha=0.5, linewidth=1)
        ax6.axhline(10, color='gray', linestyle='--', alpha=0.5, linewidth=0.5)
        ax6.axhline(90, color='gray', linestyle='--', alpha=0.5, linewidth=0.5)
        
        ax6.set_xscale('log')
        ax6.set_xlabel('Particle Size (µm)', fontsize=12)
        ax6.set_ylabel('Cumulative Volume (%)', fontsize=12)
        ax6.set_title('Cumulative Size Distributions', fontsize=12, fontweight='bold')
        ax6.grid(True, alpha=0.3)
        
        # 7. Statistical summary table
        ax7 = fig.add_subplot(gs[2, 2])
        ax7.axis('off')
        
        if 'comparison' in self.psd_metrics:
            comparison_df = self.psd_metrics['comparison']
            
            # Create text summary
            summary_text = "STATISTICAL SUMMARY\n" + "="*40 + "\n\n"
            
            for _, row in comparison_df.iterrows():
                metric = row['Metric']
                sig = "***" if row['p_value'] < 0.001 else "**" if row['p_value'] < 0.01 else "*" if row['Significant'] else "ns"
                
                summary_text += f"{metric}:\n"
                summary_text += f"  V: {row['Virgin_Mean']:.2f}\n"
                summary_text += f"  R: {row['Recycled_Mean']:.2f}\n"
                summary_text += f"  p: {row['p_value']:.4f} {sig}\n"
                summary_text += f"  d: {row['Cohens_d']:+.3f}\n\n"
            
            ax7.text(0.1, 0.9, summary_text, 
                    fontsize=9, fontfamily='monospace',
                    verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        plt.suptitle('Comprehensive Particle Size Distribution Analysis',
                    fontsize=16, fontweight='bold', y=0.995)
        
        plt.savefig(self.config.FIGURES_PATH / 'psd_comprehensive_analysis.png',
                   dpi=self.config.DPI, bbox_inches='tight')
        plt.close()
        
        print("  ✓ PSD visualization saved")
        
        # Generate conclusion
        self._generate_psd_conclusion()
    
    def _generate_psd_conclusion(self):
        """Generate conclusions about PSD impact"""
        print("\n" + "-" * 80)
        print("PSD ANALYSIS CONCLUSIONS")
        print("-" * 80)
        
        if 'comparison' not in self.psd_metrics:
            print("\n  ⚠ No PSD data available for analysis")
            print("  ℹ PSD files may have incompatible format or no valid data points")
            return
        
        comparison = self.psd_metrics['comparison']
        significant_diffs = comparison[comparison['Significant']]
        
        print("\n✓ Key Findings:")
        
        if len(significant_diffs) == 0:
            print("  • No statistically significant differences detected between")
            print("    Virgin and Recycled powder particle size distributions")
            print("  • Recycling process maintains powder characteristics")
            print("  ➜ RECOMMENDATION: Recycled powder is viable for production")
        else:
            print(f"  • {len(significant_diffs)} significant differences detected:")
            
            for _, row in significant_diffs.iterrows():
                direction = "increased" if row['Difference'] < 0 else "decreased"
                print(f"    - {row['Metric']}: {direction} in recycled powder")
                print(f"      (effect size: {row['Effect_Size']})")
            
            # Check for problematic changes
            if 'Fines_pct' in significant_diffs['Metric'].values:
                fines_row = significant_diffs[significant_diffs['Metric'] == 'Fines_pct'].iloc[0]
                if fines_row['Recycled_Mean'] > fines_row['Virgin_Mean']:
                    print("\n  ⚠ WARNING: Increased fines in recycled powder")
                    print("  ➜ May affect powder flowability and part quality")
            
            if 'D50' in significant_diffs['Metric'].values:
                d50_row = significant_diffs[significant_diffs['Metric'] == 'D50'].iloc[0]
                change_pct = abs(d50_row['Difference']) / d50_row['Virgin_Mean'] * 100
                print(f"\n  • Median particle size changed by {change_pct:.1f}%")
                
                if change_pct < 5:
                    print("  ➜ Change is statistically significant but practically small")
                else:
                    print("  ➜ Significant practical change - monitor quality impact")


def main_psd_analysis(psd_data, config):
    """Execute PSD analysis"""
    analyzer = PSDAnalyzer(psd_data, config)
    results = analyzer.comprehensive_psd_analysis()
    return results


if __name__ == "__main__":
    from sandia_am_analysis import Config, DataPipeline
    
    config = Config()
    pipeline = DataPipeline(config)
    pipeline.load_all_data()
    
    if pipeline.psd_data is not None:
        results = main_psd_analysis(pipeline.psd_data, config)
