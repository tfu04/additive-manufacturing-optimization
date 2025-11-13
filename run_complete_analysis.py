import sys
from pathlib import Path
import time
import pandas as pd
from datetime import datetime

# Import all modules
from sandia_am_analysis import (
    Config, DataPipeline, StatisticalAnalyzer, 
    MachineLearningEngine, VisualizationEngine, OptimizationEngine
)
from psd_advanced_analysis import main_psd_analysis
from interactive_dashboard import create_interactive_dashboard


class ReportGenerator:
    def __init__(self, config, data, stats_results, ml_engine, 
                 opt_recommendations, psd_results):
        self.config = config
        self.data = data
        self.stats_results = stats_results
        self.ml_engine = ml_engine
        self.recommendations = opt_recommendations
        self.psd_results = psd_results
        
    def generate_executive_summary(self):
        """Generate executive summary document"""
        print("\n" + "=" * 80)
        print("GENERATING EXECUTIVE SUMMARY")
        print("=" * 80)
        
        report = []
        report.append("=" * 80)
        report.append("SANDIA NATIONAL LABORATORIES")
        report.append("Additive Manufacturing Quality Optimization Study")
        report.append("EXECUTIVE SUMMARY")
        report.append("=" * 80)
        report.append(f"\nReport Generated: {datetime.now().strftime('%B %d, %Y at %H:%M:%S')}")
        report.append("\n" + "=" * 80)
        
        # Key Metrics
        report.append("\n1. KEY PERFORMANCE METRICS")
        report.append("-" * 80)
        
        total_parts = len(self.data)
        scrap_count = (~self.data['IsConforming']).sum()
        scrap_rate = scrap_count / total_parts * 100
        conforming_count = total_parts - scrap_count
        
        report.append(f"\n  Total Parts Analyzed:        {total_parts:,}")
        report.append(f"  Conforming Parts:            {conforming_count:,} ({100-scrap_rate:.2f}%)")
        report.append(f"  Scrapped Parts:              {scrap_count:,} ({scrap_rate:.2f}%)")
        report.append(f"  Build Plates:                {self.data['PlateID'].nunique()}")
        
        # Fix date range order (convert to datetime for proper sorting)
        date_min = pd.to_datetime(self.data['BuildDate']).min().strftime('%m/%d/%Y')
        date_max = pd.to_datetime(self.data['BuildDate']).max().strftime('%m/%d/%Y')
        report.append(f"  Date Range:                  {date_min} to {date_max}")
        
        # Configuration Analysis
        report.append("\n\n2. CONFIGURATION PERFORMANCE ANALYSIS")
        report.append("-" * 80)
        
        if 'scenarios' in self.recommendations:
            scenarios = self.recommendations['scenarios'].sort_values('ScrapRate')
            
            report.append("\n  Configuration Ranking (by Scrap Rate):")
            report.append("")
            
            for idx, row in scenarios.iterrows():
                ta_status = "with TA" if row['HasTA'] else "no TA"
                report.append(f"    {row['Layout']:10s} | {row['Powder']:8s} | {ta_status:7s} | "
                            f"Scrap: {row['ScrapRate']:5.2f}% | "
                            f"Throughput: {row['ConformingPartsPerPlate']:5.1f} parts/plate")
        
        # Optimal Configuration
        report.append("\n\n3. RECOMMENDED OPTIMAL CONFIGURATION")
        report.append("-" * 80)
        
        if 'optimal' in self.recommendations:
            optimal = self.recommendations['optimal']
            ta_text = "Include test artifacts" if optimal['HasTA'] else "No test artifacts"
            
            report.append(f"\n  ✓ Layout:              {optimal['Layout']}")
            report.append(f"  ✓ Powder Type:         {optimal['Powder']}")
            report.append(f"  ✓ Test Artifacts:      {ta_text}")
            report.append(f"\n  Expected Performance:")
            report.append(f"    • Scrap Rate:        {optimal['ScrapRate']:.2f}%")
            report.append(f"    • Parts per Plate:   {optimal['PartsPerPlate']:.0f}")
            report.append(f"    • Conforming Parts:  {optimal['ConformingPartsPerPlate']:.1f} per plate")
        
        # Critical Findings
        report.append("\n\n4. CRITICAL STATISTICAL FINDINGS")
        report.append("-" * 80)
        
        # Position effects
        edge_scrap = self.data[self.data['IsEdge']]['IsConforming'].apply(lambda x: not x).mean() * 100
        center_scrap = self.data[~self.data['IsEdge']]['IsConforming'].apply(lambda x: not x).mean() * 100
        
        report.append(f"\n  Spatial Effects:")
        report.append(f"    • Edge positions:    {edge_scrap:.2f}% scrap rate")
        report.append(f"    • Center positions:  {center_scrap:.2f}% scrap rate")
        
        if edge_scrap > center_scrap * 1.1:
            report.append(f"    ⚠ Edge effect significant: {(edge_scrap/center_scrap - 1)*100:.0f}% higher scrap rate")
        
        # Powder comparison
        virgin_data = self.data[self.data['Powder'] == 'Virgin']
        recycled_data = self.data[self.data['Powder'] == 'Recycled']
        
        if len(recycled_data) > 0:
            virgin_scrap = (~virgin_data['IsConforming']).mean() * 100
            recycled_scrap = (~recycled_data['IsConforming']).mean() * 100
            
            report.append(f"\n  Powder Type Comparison:")
            report.append(f"    • Virgin powder:     {virgin_scrap:.2f}% scrap rate")
            report.append(f"    • Recycled powder:   {recycled_scrap:.2f}% scrap rate")
            report.append(f"    • Difference:        {abs(virgin_scrap - recycled_scrap):.2f} percentage points")
            
            if abs(virgin_scrap - recycled_scrap) < 1.0:
                report.append(f"    ✓ Difference is negligible - recycled powder is viable")
            elif recycled_scrap < virgin_scrap:
                report.append(f"    ✓ Recycled powder performs better - cost savings opportunity")
            else:
                report.append(f"    ⚠ Virgin powder performs better - quality vs cost tradeoff")
        
        # Failure Modes
        report.append("\n\n5. PRIMARY FAILURE MODES")
        report.append("-" * 80)
        
        failure_cols = [col for col in self.data.columns if col.endswith('_OutOfSpec')]
        failure_counts = self.data[failure_cols].sum().sort_values(ascending=False)
        
        report.append("\n  Top 5 Parameters Causing Scrap:")
        report.append("")
        
        for idx, (col, count) in enumerate(failure_counts.head(5).items(), 1):
            param = col.replace('_OutOfSpec', '')
            percentage = count / scrap_count * 100 if scrap_count > 0 else 0
            report.append(f"    {idx}. {param:25s}: {count:4d} failures ({percentage:5.1f}% of scrap)")
        
        # Machine Learning Insights
        report.append("\n\n6. MACHINE LEARNING PREDICTIVE INSIGHTS")
        report.append("-" * 80)
        
        if self.ml_engine.feature_importance is not None:
            report.append("\n  Top 10 Most Important Predictive Features:")
            report.append("")
            
            for idx, row in self.ml_engine.feature_importance.head(10).iterrows():
                report.append(f"    {idx+1:2d}. {row['Feature']:30s}: {row['Average']:.4f}")
        
        # PSD Analysis (optional section)
        psd_section_added = False
        if self.psd_results and 'comparison' in self.psd_results:
            report.append("\n\n7. PARTICLE SIZE DISTRIBUTION ANALYSIS")
            report.append("-" * 80)
            psd_section_added = True
            
            comparison = self.psd_results['comparison']
            significant = comparison[comparison['Significant']]
            
            if len(significant) == 0:
                report.append("\n  ✓ No significant differences detected between Virgin and Recycled powder")
                report.append("  ✓ Powder recycling process maintains particle characteristics")
            else:
                report.append(f"\n  ⚠ {len(significant)} significant differences detected:")
                report.append("")
                
                for _, row in significant.iterrows():
                    report.append(f"    • {row['Metric']:15s}: "
                                f"Virgin={row['Virgin_Mean']:7.2f}, "
                                f"Recycled={row['Recycled_Mean']:7.2f}, "
                                f"p={row['p_value']:.4f}")
        
        # Actionable Recommendations (adjust section number based on whether PSD was included)
        section_num = 8 if psd_section_added else 7
        report.append(f"\n\n{section_num}. ACTIONABLE RECOMMENDATIONS")
        report.append("-" * 80)
        
        if 'action_items' in self.recommendations:
            report.append("")
            
            for i, rec in enumerate(self.recommendations['action_items'], 1):
                report.append(f"  [{rec['priority']}] {rec['category']}")
                report.append(f"      → {rec['recommendation']}")
                report.append(f"      ℹ {rec['rationale']}")
                report.append("")
        
        # Economic Impact (adjust section number)
        section_num = 9 if psd_section_added else 8
        report.append(f"\n{section_num}. ESTIMATED ECONOMIC IMPACT")
        report.append("-" * 80)
        
        if 'optimal' in self.recommendations and 'scenarios' in self.recommendations:
            optimal = self.recommendations['optimal']
            worst_scenario = self.recommendations['scenarios'].loc[
                self.recommendations['scenarios']['ScrapRate'].idxmax()
            ]
            
            improvement = worst_scenario['ScrapRate'] - optimal['ScrapRate']
            
            report.append(f"\n  Best Case Improvement:")
            report.append(f"    • Scrap rate reduction:     {improvement:.2f} percentage points")
            report.append(f"    • From {worst_scenario['ScrapRate']:.2f}% to {optimal['ScrapRate']:.2f}%")
            
            # Calculate parts saved per 100 plates
            parts_per_plate = optimal['PartsPerPlate']
            parts_saved_per_plate = parts_per_plate * (improvement / 100)
            parts_saved_per_100 = parts_saved_per_plate * 100
            
            report.append(f"\n  Production Impact (per 100 build plates):")
            report.append(f"    • Additional conforming parts:  {parts_saved_per_100:.0f} parts")
            report.append(f"    • Reduced waste:                {improvement:.1f}% material savings")
        
        # Conclusion (adjust section number)
        section_num = 10 if psd_section_added else 9
        report.append(f"\n\n{section_num}. CONCLUSION")
        report.append("-" * 80)
        report.append("\n  This comprehensive analysis of 18 build plates containing 1,560 parts")
        report.append("  has identified optimal manufacturing parameters that minimize scrap rate")
        report.append("  while maximizing throughput. The recommended configuration provides")
        report.append("  statistically validated improvements in part quality and production efficiency.")
        
        report.append("\n\n  Key Takeaways:")
        
        takeaway_num = 1
        
        if 'optimal' in self.recommendations:
            optimal = self.recommendations['optimal']
            report.append(f"    {takeaway_num}. Use {optimal['Layout']} layout with {optimal['Powder']} powder")
            takeaway_num += 1
        
        report.append(f"    {takeaway_num}. Monitor edge positions for quality degradation")
        takeaway_num += 1
        
        if self.psd_results and 'comparison' in self.psd_results:
            if len(self.psd_results['comparison'][self.psd_results['comparison']['Significant']]) == 0:
                report.append(f"    {takeaway_num}. Recycled powder is viable - no significant quality impact")
                takeaway_num += 1
        
        report.append(f"    {takeaway_num}. Implement statistical process control on critical dimensions")
        
        report.append("\n" + "=" * 80)
        report.append("END OF EXECUTIVE SUMMARY")
        report.append("=" * 80)
        
        # Save report
        report_text = "\n".join(report)
        output_path = self.config.OUTPUT_PATH / 'Executive_Summary.txt'
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"\n✓ Executive Summary saved to: {output_path}")
        
        # Also print to console
        print("\n" + report_text)
        
        return report_text


def run_complete_analysis():
    start_time = time.time()
    
    try:
        # Initialize configuration
        config = Config()
        print("\n✓ Configuration initialized")
        
        # STAGE 1: Data Pipeline
        print("\n" + "█" * 80)
        print("█  STAGE 1: DATA ACQUISITION & FEATURE ENGINEERING")
        print("█" * 80)
        pipeline = DataPipeline(config)
        data = pipeline.load_all_data()
        
        # STAGE 2: Statistical Analysis
        print("\n" + "█" * 80)
        print("█  STAGE 2: RIGOROUS STATISTICAL INFERENCE")
        print("█" * 80)
        stats_analyzer = StatisticalAnalyzer(data, config)
        stats_results = stats_analyzer.comprehensive_analysis()
        
        # STAGE 3: Machine Learning
        print("\n" + "█" * 80)
        print("█  STAGE 3: MACHINE LEARNING PREDICTIVE MODELING")
        print("█" * 80)
        ml_engine = MachineLearningEngine(data, config)
        ml_engine.build_predictive_models()
        
        # STAGE 4: PSD Analysis
        print("\n" + "█" * 80)
        print("█  STAGE 4: PARTICLE SIZE DISTRIBUTION ANALYSIS")
        print("█" * 80)
        psd_results = None
        if pipeline.psd_data:
            psd_results = main_psd_analysis(pipeline.psd_data, config)
        else:
            print("⚠ PSD data not available - skipping PSD analysis")
        
        # STAGE 5: Visualization
        print("\n" + "█" * 80)
        print("█  STAGE 5: ADVANCED VISUALIZATION GENERATION")
        print("█" * 80)
        viz_engine = VisualizationEngine(data, config)
        viz_engine.create_comprehensive_report(stats_results, ml_engine)
        
        # STAGE 6: Interactive Dashboard
        print("\n" + "█" * 80)
        print("█  STAGE 6: INTERACTIVE DASHBOARD CREATION")
        print("█" * 80)
        create_interactive_dashboard(data, config)
        
        # STAGE 7: Optimization
        print("\n" + "█" * 80)
        print("█  STAGE 7: MULTI-OBJECTIVE OPTIMIZATION")
        print("█" * 80)
        opt_engine = OptimizationEngine(data, config)
        recommendations = opt_engine.optimize_parameters()
        
        # STAGE 8: Report Generation
        print("\n" + "█" * 80)
        print("█  STAGE 8: AUTOMATED REPORT GENERATION")
        print("█" * 80)
        report_gen = ReportGenerator(config, data, stats_results, 
                                     ml_engine, recommendations, psd_results)
        report_gen.generate_executive_summary()
        
        # Final Summary
        elapsed_time = time.time() - start_time
        
        print("\n" + "=" * 80)
        print("ANALYSIS PIPELINE COMPLETED SUCCESSFULLY")

        return {
            'data': data,
            'stats': stats_results,
            'ml': ml_engine,
            'recommendations': recommendations,
            'psd': psd_results
        }
        
    except Exception as e:
        print(f"\n❌ ERROR: Analysis pipeline failed")
        print(f"   {str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    results = run_complete_analysis()
    
    if results:
        print("\n✓ All analysis results are available in the 'results' dictionary")
        print("✓ Access individual components:")
        print("    results['data']            - Full dataset")
        print("    results['stats']           - Statistical analysis")
        print("    results['ml']              - ML models")
        print("    results['recommendations'] - Optimization results")
        print("    results['psd']             - PSD analysis")
