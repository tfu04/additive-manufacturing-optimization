import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from pathlib import Path


class InteractiveDashboard:
    
    def __init__(self, data: pd.DataFrame, config):
        self.data = data
        self.config = config
        
    def create_dashboard(self):
        print("\n" + "=" * 80)
        print("INTERACTIVE DASHBOARD GENERATION")
        print("=" * 80)
        
        self._create_3d_scatter()
        self._create_interactive_heatmap()
        self._create_parallel_coordinates()
        
        print(f"\n✓ Interactive HTML dashboards saved to: {self.config.FIGURES_PATH}")
    
    def _create_3d_scatter(self):
        print("\n  Creating 3D spatial scatter plot...")
        
        # Use ALL data for complete visualization
        sample_data = self.data.copy()
        
        # Add BuildWeek as numeric for Z-axis
        sample_data['BuildWeek_numeric'] = sample_data['BuildWeek']
        
        fig = go.Figure()
        
        # Conforming parts
        conforming = sample_data[sample_data['IsConforming']]
        fig.add_trace(go.Scatter3d(
            x=conforming['ColID'],
            y=conforming['RowID'],
            z=conforming['BuildWeek_numeric'],
            mode='markers',
            name='Conforming',
            marker=dict(
                size=3,
                color='#00CC00',  # Bright green
                opacity=0.6,
                line=dict(width=0.3, color='darkgreen')
            ),
            text=[f"<b>Plate {p}</b><br>Row: {r}, Col: {c}<br>Layout: {l}<br>Powder: {pw}<br>Week: {w}" 
                  for p, r, c, l, pw, w in zip(conforming['PlateID'], conforming['RowID'], 
                                       conforming['ColID'], conforming['Layout'],
                                       conforming['Powder'], conforming['BuildWeek'])],
            hovertemplate='%{text}<extra></extra>'
        ))
        
        # Non-conforming parts (scrapped)
        nonconforming = sample_data[~sample_data['IsConforming']]
        fig.add_trace(go.Scatter3d(
            x=nonconforming['ColID'],
            y=nonconforming['RowID'],
            z=nonconforming['BuildWeek_numeric'],
            mode='markers',
            name='Scrapped',
            marker=dict(
                size=4,  # Slightly larger to stand out
                color='#FF0000',  # Bright red
                opacity=0.9,
                symbol='circle',
                line=dict(width=0.5, color='darkred')
            ),
            text=[f"<b>⚠ SCRAPPED - Plate {p}</b><br>Row: {r}, Col: {c}<br>Layout: {l}<br>Powder: {pw}<br>Week: {w}" 
                  for p, r, c, l, pw, w in zip(nonconforming['PlateID'], nonconforming['RowID'], 
                                       nonconforming['ColID'], nonconforming['Layout'],
                                       nonconforming['Powder'], nonconforming['BuildWeek'])],
            hovertemplate='%{text}<extra></extra>'
        ))
        
        fig.update_layout(
            title=dict(
                text='3D Spatial-Temporal Distribution: All 1,560 Parts<br><sub>Rotate, zoom, and hover to explore patterns</sub>',
                font=dict(size=20, family='Arial Black')
            ),
            scene=dict(
                xaxis_title='Column Position',
                yaxis_title='Row Position',
                zaxis_title='Build Week',
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.3)
                ),
                xaxis=dict(gridcolor='lightgray'),
                yaxis=dict(gridcolor='lightgray'),
                zaxis=dict(gridcolor='lightgray')
            ),
            width=1600,
            height=1000,
            hovermode='closest',
            showlegend=True,
            legend=dict(
                x=0.02,
                y=0.98,
                bgcolor='rgba(255,255,255,0.9)',
                bordercolor='black',
                borderwidth=2,
                font=dict(size=14)
            ),
            paper_bgcolor='white',
            plot_bgcolor='white'
        )
        
        # Save
        output_path = self.config.FIGURES_PATH / 'interactive_3d_scatter.html'
        fig.write_html(str(output_path))
        print(f"    ✓ Saved: {output_path.name}")
    
    def _create_interactive_heatmap(self):
        print("\n  Creating interactive heatmap...")
        
        # Group plates by configuration for aggregation
        config_groups = {
            '6X6 Virgin (Plates A, E)': ['A', 'E'],
            '6X6TA Virgin (Plates B, F, G)': ['B', 'F', 'G'],
            '11X11TA Virgin (Plates C, D, H, J, K)': ['C', 'D', 'H', 'J', 'K'],
            '11X11TA Recycled (Plates L, M, N, O, P, Q, R)': ['L', 'M', 'N', 'O', 'P', 'Q', 'R']
        }
        
        # Create figure with dropdown
        fig = go.Figure()
        
        # Add trace for each plate
        for display_name, plates in config_groups.items():
            plate_data = self.data[self.data['PlateID'].isin(plates)].copy()
            
            if len(plate_data) == 0:
                continue
            
            # Create pivot for heatmap - aggregate if multiple plates
            # Use observed=True to only include actual row/col combinations
            scrap_matrix = plate_data.pivot_table(
                values='IsConforming',
                index='RowID',
                columns='ColID',
                aggfunc=lambda x: (~x).mean() * 100,
                dropna=False  # Keep NaN for positions without data
            )
            
            # Get metadata
            layout = plate_data['Layout'].iloc[0] if len(plate_data) > 0 else 'Unknown'
            powder = plate_data['Powder'].iloc[0] if len(plate_data) > 0 else 'Unknown'
            
            # Create text annotations for each cell
            # Show numbers only where data exists, empty string for NaN (TA positions)
            text_values = [[f'{val:.0f}' if not np.isnan(val) else '' 
                          for val in row] 
                         for row in scrap_matrix.values]
            
            is_first = display_name == list(config_groups.keys())[0]
            
            # Create heatmap with custom handling for sparse data (TA positions)
            # Replace NaN with -1 to give it a distinct color (white/gray for TA)
            z_values = scrap_matrix.values.copy()
            z_display = np.where(np.isnan(z_values), -10, z_values)  # -10 for TA positions
            
            # Custom colorscale: white for TA (-10), green to red for scrap rates
            colorscale = [
                [0.0, '#FFFFFF'],   # White for TA positions (-10 maps to 0.0)
                [0.09, '#FFFFFF'],  # Keep white up to just before 0%
                [0.1, '#006400'],   # Dark green for 0% scrap
                [0.3, '#90EE90'],   # Light green  
                [0.5, '#FFFF99'],   # Yellow
                [0.7, '#FFA500'],   # Orange
                [0.9, '#FF4500'],   # Red-orange
                [1.0, '#8B0000']    # Dark red for 100% scrap
            ]
            
            # Update text to show "TA" for test artifact positions
            text_display = [[f'{val:.0f}' if not np.isnan(val) else 'TA' 
                           for val in row] 
                          for row in z_values]
            
            fig.add_trace(go.Heatmap(
                z=z_display,
                x=scrap_matrix.columns,
                y=scrap_matrix.index,
                colorscale=colorscale,
                zmin=-10,
                zmax=100,
                colorbar=dict(
                    title='Scrap Rate (%)',
                    tickvals=[0, 25, 50, 75, 100],
                    ticktext=['0%', '25%', '50%', '75%', '100%']
                ),
                text=text_display,
                texttemplate='%{text}',
                textfont=dict(size=10, color='black', family='Arial Black'),
                hovertemplate='Row: %{y}<br>Column: %{x}<br>%{text}<extra></extra>',
                visible=is_first,
                name=display_name,
                xgap=2,
                ygap=2
            ))
        
        # Create dropdown buttons
        buttons = []
        for i, display_name in enumerate(config_groups.keys()):
            visibility = [j == i for j in range(len(config_groups))]
            
            buttons.append(dict(
                label=display_name,
                method='update',
                args=[
                    {'visible': visibility},
                    {'title': f'{display_name} Scrap Rate Heatmap'}
                ]
            ))
        
        first_name = list(config_groups.keys())[0]
        fig.update_layout(
            title=f'{first_name} Scrap Rate Heatmap',
            xaxis_title='Column ID',
            yaxis_title='Row ID',
            width=1200,
            height=800,
            updatemenus=[dict(
                buttons=buttons,
                direction='down',
                x=0.01,
                y=0.99,
                xanchor='left',
                yanchor='top',
                bgcolor='white',
                bordercolor='black',
                borderwidth=1
            )]
        )
        
        output_path = self.config.FIGURES_PATH / 'interactive_heatmap.html'
        fig.write_html(str(output_path))
        print(f"    ✓ Saved: {output_path.name}")
    
    def _create_parallel_coordinates(self):
        print("\n  Creating parallel coordinates plot...")
        
        # Sample for performance
        plot_data = self.data.sample(min(500, len(self.data))).copy()
        
        # Normalize dimensions to 0-1 scale for better visualization
        dimension_cols = list(self.config.SPECS.keys())
        
        for col in dimension_cols:
            lower, upper = self.config.SPECS[col]
            # Normalize to spec range
            plot_data[f'{col}_norm'] = (plot_data[col] - lower) / (upper - lower)
        
        # Create figure
        dimensions = []
        
        # Add key dimensions
        key_params = ['B3_DATUM_B_LOC', 'B3_REF_OD', 'C1_LOC_INSIDE_PLN', 
                     'C4_LOC_TOP_PLN', 'MeanThickness']
        
        for param in key_params:
            if param in dimension_cols:
                norm_col = f'{param}_norm'
            else:
                # For derived features
                norm_col = param
                plot_data[norm_col] = (plot_data[param] - plot_data[param].min()) / \
                                     (plot_data[param].max() - plot_data[param].min())
            
            dimensions.append(dict(
                label=param.replace('_', ' '),
                values=plot_data[norm_col],
                range=[0, 2]  # Extended range to show out-of-spec
            ))
        
        # Add categorical dimensions
        plot_data['Layout_code'] = pd.Categorical(plot_data['Layout']).codes
        dimensions.append(dict(
            label='Layout',
            values=plot_data['Layout_code'],
            tickvals=list(range(len(plot_data['Layout'].unique()))),
            ticktext=sorted(plot_data['Layout'].unique())
        ))
        
        plot_data['Powder_code'] = (plot_data['Powder'] == 'Virgin').astype(int)
        dimensions.append(dict(
            label='Powder',
            values=plot_data['Powder_code'],
            tickvals=[0, 1],
            ticktext=['Recycled', 'Virgin']
        ))
        
        # Color by conformity
        plot_data['Conformity_color'] = plot_data['IsConforming'].astype(int)
        
        fig = go.Figure(data=go.Parcoords(
            line=dict(
                color=plot_data['Conformity_color'],
                colorscale=[[0, 'red'], [1, 'green']],
                showscale=True,
                cmin=0,
                cmax=1,
                colorbar=dict(
                    title='Conforming',
                    tickvals=[0, 1],
                    ticktext=['No', 'Yes']
                )
            ),
            dimensions=dimensions
        ))
        
        fig.update_layout(
            title=dict(
                text='Multi-Dimensional Parameter Analysis<br><sub>Drag on axes to filter data</sub>',
                font=dict(size=18, family='Arial Black')
            ),
            width=1600,
            height=800,
            margin=dict(l=150, r=150, t=100, b=50)
        )
        
        output_path = self.config.FIGURES_PATH / 'parallel_coordinates.html'
        fig.write_html(str(output_path))
        print(f"    ✓ Saved: {output_path.name}")


def create_interactive_dashboard(data, config):
    dashboard = InteractiveDashboard(data, config)
    dashboard.create_dashboard()


if __name__ == "__main__":
    from sandia_am_analysis import Config, DataPipeline
    
    config = Config()
    pipeline = DataPipeline(config)
    data = pipeline.load_all_data()
    
    create_interactive_dashboard(data, config)
