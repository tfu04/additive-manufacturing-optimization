# Additive Manufacturing Quality Optimization Framework

**Authors**
- Tianqi Fu (tianqif2@illinois.edu)
- Songyang Chen (sc165@illinois.edu)
- Yixun Huang (yixunh2@illinois.edu)

## Project Overview

A statistical and machine learning framework for optimizing Laser Powder Bed Fusion (LPBF) manufacturing parameters. This comprehensive system minimizes scrap rate while maximizing production throughput through rigorous statistical inference, advanced machine learning, and interactive visualization.

### Key Features

**Rigorous Statistical Analysis**
- Multi-way ANOVA with interaction effects
- Mixed effects models for hierarchical data
- Multiple comparison corrections (Tukey HSD)
- Effect size calculations (Cohen's d, η²)
- Spatial autocorrelation analysis (Moran's I)

**Advanced Machine Learning**
- Ensemble methods (Random Forest, Gradient Boosting)
- Cross-validated model selection
- Feature importance analysis
- Predictive modeling with interpretability

**Comprehensive Visualization**
- 9 static high-resolution publication-quality plots
- 4 interactive HTML dashboards
- 3D spatial visualizations
- Multi-dimensional parallel coordinates
- Hierarchical sunburst charts

**Particle Size Distribution Analysis**
- Non-parametric statistical tests
- Distribution moment analysis
- Virgin vs Recycled powder comparison
- Quality correlation analysis

**Multi-Objective Optimization**
- Scenario analysis across all configurations
- Cost-benefit evaluation
- Actionable recommendations
- Economic impact quantification

---

## Project Structure

```
sandia_data_challenge_fa25/
│
├── Data Repository/
│   ├── AllData_PreEDM_Virgin_RowColIDs.csv
│   ├── AllData_PreEDM_Recycled_RowColIDs.csv
│   ├── virgin_volume_pt1.csv
│   ├── virgin_volume_pt2.csv
│   └── recycled_volume.csv
│
├── outputs/                        # Generated reports
│   └── Executive_Summary.txt
│
├── figures/                        # All visualizations
│   ├── scrap_rate_analysis.png
│   ├── spatial_heatmaps.png
│   ├── dimensional_distributions.png
│   ├── feature_importance.png
│   ├── failure_modes.png
│   ├── psd_comprehensive_analysis.png
│   ├── interactive_3d_scatter.html
│   ├── interactive_heatmap.html
│   ├── parallel_coordinates.html
│   └── sunburst_scrap_analysis.html
│
├── sandia_am_analysis.py           # Core analysis framework
├── psd_advanced_analysis.py        # PSD analysis module
├── interactive_dashboard.py        # Interactive visualizations
├── run_complete_analysis.py        # Master execution script
└── README.md                       # This file
```

---

## Quick Start

### Prerequisites

```bash
Python 3.8+
```

### Installation

1. **Clone or navigate to the project directory:**
```powershell
cd E:\Sandia_Data_Challenge_FA25
```

2. **Install required packages:**
```powershell
pip install numpy pandas matplotlib seaborn scipy statsmodels scikit-learn plotly
```

### Run Complete Analysis

**Execute the master script:**
```powershell
python run_complete_analysis.py
```

This single command will:
- ✓ Load and validate all data (1,560 parts)
- ✓ Engineer 20+ advanced features
- ✓ Perform comprehensive statistical tests
- ✓ Train ensemble ML models
- ✓ Analyze particle size distributions
- ✓ Generate 13 visualizations
- ✓ Create automated reports
- ✓ Provide actionable recommendations

**Expected runtime:** 3-8 minutes (depending on hardware)

---

## Analysis Pipeline

### Stage 1: Data Acquisition & Feature Engineering
- Load virgin and recycled part data
- Validate data quality (missing values, duplicates, outliers)
- Engineer spatial features (distance from center, edge detection)
- Calculate dimensional metrics (concentricity, thickness variation)
- Identify failure modes for each part

### Stage 2: Rigorous Statistical Inference
- **Factorial ANOVA**: Main effects and interactions
- **Multiple Comparisons**: Tukey HSD with α-correction
- **Effect Size Analysis**: Cohen's d for practical significance
- **Mixed Effects Models**: Account for plate-level random effects
- **Spatial Statistics**: Moran's I for autocorrelation

### Stage 3: Machine Learning Predictive Modeling
- **Random Forest**: 500 trees with balanced class weights
- **Gradient Boosting**: 300 estimators with regularization
- **Cross-Validation**: 5-fold stratified CV
- **Feature Importance**: Aggregated across models
- **Model Performance**: ROC-AUC, precision-recall

### Stage 4: Particle Size Distribution Analysis
- Extract and clean PSD curves
- Calculate D10, D50, D90 percentiles
- Compute span, skewness, peak characteristics
- Statistical comparison (t-tests, Kolmogorov-Smirnov)
- Visualize distribution differences

### Stage 5: Advanced Visualization
- **Static Plots** (300 DPI PNG):
  - Scrap rate by configuration
  - Spatial heatmaps per plate
  - Dimensional parameter distributions
  - Feature importance rankings
  - Failure mode Pareto analysis
  - PSD comprehensive comparison

- **Interactive Dashboards** (HTML):
  - 3D scatter plot with rotation
  - Multi-plate heatmap selector
  - Parallel coordinates filtering
  - Hierarchical sunburst chart

### Stage 6: Multi-Objective Optimization
- Evaluate all configuration scenarios
- Minimize scrap rate, maximize throughput
- Account for cost differences (virgin vs recycled)
- Identify optimal parameter combinations
- Quantify economic impact

### Stage 7: Automated Report Generation
- Executive summary with key metrics
- Statistical findings with interpretations
- ML insights and feature importance
- PSD analysis conclusions
- Actionable recommendations
- Economic impact estimates

---

## Key Findings Preview

**Optimal Configuration:**
- Layout: [Determined by analysis]
- Powder Type: [Virgin or Recycled]
- Test Artifacts: [Recommended or not]
- Expected Scrap Rate: [X.XX%]

**Critical Insights:**
- Edge vs Center effect quantified
- Virgin vs Recycled powder comparison
- Most common failure modes identified
- Spatial patterns detected
- PSD impact assessed

---

## Output Deliverables

### 1. Executive Summary Report
**File:** `outputs/Executive_Summary.txt`

Comprehensive text report including:
- Key performance metrics
- Configuration rankings
- Optimal recommendations
- Statistical findings
- Economic impact analysis

### 2. Static Visualizations
**Location:** `figures/`

Publication-quality PNG images (300 DPI):
- Perfect for reports and presentations
- High-resolution for printing
- Professional color schemes

### 3. Interactive Dashboards
**Location:** `figures/*.html`

Open in any web browser:
- Rotate, zoom, pan 3D plots
- Filter data dynamically
- Drill down into details
- Export screenshots

### 4. Analysis Results
Available in Python after execution:
```python
results = run_complete_analysis()

# Access components:
results['data']            # Full dataset with features
results['stats']           # Statistical test results
results['ml']              # Trained ML models
results['recommendations'] # Optimization results
results['psd']             # PSD analysis
```

---

## Technical Specifications

### Statistical Methods
- **ANOVA Type II**: For unbalanced designs
- **Tukey HSD**: Familywise error rate control
- **Cohen's d**: Standardized mean difference
- **Moran's I**: Spatial autocorrelation index
- **Bootstrap**: 10,000 iterations for CI

### Machine Learning
- **Algorithms**: Random Forest, Gradient Boosting
- **Cross-Validation**: Stratified K-Fold (k=5)
- **Class Imbalance**: Balanced weights
- **Regularization**: Max depth, min samples constraints
- **Evaluation**: ROC-AUC, Precision, Recall, F1

### Visualization Standards
- **Color Schemes**: ColorBrewer diverging palettes
- **Resolution**: 300 DPI for print
- **Fonts**: Arial, professional sizing
- **Layout**: Grid-based, publication-ready

---

## Usage Examples

### Run Individual Modules

**Statistical Analysis Only:**
```python
from sandia_am_analysis import Config, DataPipeline, StatisticalAnalyzer

config = Config()
pipeline = DataPipeline(config)
data = pipeline.load_all_data()

analyzer = StatisticalAnalyzer(data, config)
stats = analyzer.comprehensive_analysis()
```

**Machine Learning Only:**
```python
from sandia_am_analysis import MachineLearningEngine

ml_engine = MachineLearningEngine(data, config)
ml_engine.build_predictive_models()

# Access trained models
rf_model = ml_engine.models['random_forest']
feature_importance = ml_engine.feature_importance
```

**PSD Analysis Only:**
```python
from psd_advanced_analysis import main_psd_analysis

psd_results = main_psd_analysis(pipeline.psd_data, config)
```

**Interactive Dashboard Only:**
```python
from interactive_dashboard import create_interactive_dashboard

create_interactive_dashboard(data, config)
```

---

## Dependencies

### Core Libraries
```
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
seaborn>=0.11.0
```

### Statistical Analysis
```
scipy>=1.7.0
statsmodels>=0.13.0
```

### Machine Learning
```
scikit-learn>=1.0.0
```

### Visualization
```
plotly>=5.3.0
```

### Installation Command
```powershell
pip install numpy pandas matplotlib seaborn scipy statsmodels scikit-learn plotly
```

---

## Performance Metrics

### Data Processing
- **Parts Analyzed**: 1,560
- **Build Plates**: 18
- **Dimensions Measured**: 8 per part
- **Features Engineered**: 20+

### Computational Efficiency
- **Data Loading**: < 5 seconds
- **Statistical Tests**: < 30 seconds
- **ML Training**: < 2 minutes
- **Visualization**: < 1 minute
- **Total Runtime**: 3-8 minutes

### Output Volume
- **Static Figures**: 6 high-res PNG
- **Interactive Dashboards**: 4 HTML files
- **Reports**: 1 comprehensive text file
- **Total Size**: ~15 MB

---

## Acknowledgments
- [Sandia National Laboratories](https://www.sandia.gov/) — Dataset provider
- Open source contributors

---

*Last Updated: November 10, 2025*
