"""
Comparison utilities for RAGAS and DeepEval results
"""
import json
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

from config import config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style for matplotlib
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def compare_frameworks(
    ragas_results: Dict[str, Any],
    deepeval_results: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Compare results from RAGAS and DeepEval frameworks
    
    Args:
        ragas_results: RAGAS evaluation results
        deepeval_results: DeepEval evaluation results
        
    Returns:
        Comparison dictionary
    """
    # Map metrics between frameworks
    metric_mapping = {
        'answer_relevancy': 'AnswerRelevancyMetric',
        'faithfulness': 'FaithfulnessMetric',
        'context_precision': 'ContextualPrecisionMetric',
        'context_recall': 'ContextualRecallMetric',
        'context_relevancy': 'ContextualRelevancyMetric'
    }
    
    comparison = {
        'ragas_score': ragas_results.get('overall_score', 0),
        'deepeval_score': deepeval_results.get('overall_score', 0),
        'score_difference': ragas_results.get('overall_score', 0) - deepeval_results.get('overall_score', 0),
        'metric_comparison': {},
        'unique_metrics': {
            'ragas': [],
            'deepeval': []
        }
    }
    
    # Compare common metrics
    for ragas_metric, deepeval_metric in metric_mapping.items():
        ragas_value = ragas_results.get('metrics', {}).get(ragas_metric, {}).get('mean', None)
        deepeval_value = deepeval_results.get('metrics', {}).get(deepeval_metric, {}).get('mean_score', None)
        
        if ragas_value is not None and deepeval_value is not None:
            comparison['metric_comparison'][ragas_metric] = {
                'ragas': ragas_value,
                'deepeval': deepeval_value,
                'difference': ragas_value - deepeval_value,
                'relative_difference': ((ragas_value - deepeval_value) / ragas_value * 100) if ragas_value != 0 else 0
            }
    
    # Identify unique metrics
    ragas_metrics = set(ragas_results.get('metrics', {}).keys())
    deepeval_metrics = set(deepeval_results.get('metrics', {}).keys())
    
    # RAGAS unique metrics
    ragas_unique = ragas_metrics - set(metric_mapping.keys())
    for metric in ragas_unique:
        comparison['unique_metrics']['ragas'].append({
            'name': metric,
            'value': ragas_results['metrics'][metric].get('mean', 0)
        })
    
    # DeepEval unique metrics
    deepeval_mapped = set(metric_mapping.values())
    deepeval_unique = deepeval_metrics - deepeval_mapped
    for metric in deepeval_unique:
        comparison['unique_metrics']['deepeval'].append({
            'name': metric,
            'value': deepeval_results['metrics'][metric].get('mean_score', 0)
        })
    
    return comparison


def visualize_comparison(
    comparison: Dict[str, Any],
    save_path: Optional[Path] = None
) -> None:
    """
    Create visualizations comparing RAGAS and DeepEval results
    
    Args:
        comparison: Comparison dictionary from compare_frameworks
        save_path: Optional path to save visualizations
    """
    if save_path is None:
        save_path = config.results_dir
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('RAGAS vs DeepEval Comparison', fontsize=16, fontweight='bold')
    
    # 1. Overall Score Comparison
    ax1 = axes[0, 0]
    frameworks = ['RAGAS', 'DeepEval']
    scores = [comparison['ragas_score'], comparison['deepeval_score']]
    colors = ['#3498db', '#e74c3c']
    
    bars = ax1.bar(frameworks, scores, color=colors, alpha=0.7)
    ax1.set_ylabel('Overall Score', fontweight='bold')
    ax1.set_title('Overall Framework Scores', fontweight='bold')
    ax1.set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, score in zip(bars, scores):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 2. Metric-wise Comparison
    ax2 = axes[0, 1]
    if comparison['metric_comparison']:
        metrics = list(comparison['metric_comparison'].keys())
        ragas_scores = [comparison['metric_comparison'][m]['ragas'] for m in metrics]
        deepeval_scores = [comparison['metric_comparison'][m]['deepeval'] for m in metrics]
        
        x = range(len(metrics))
        width = 0.35
        
        ax2.bar([i - width/2 for i in x], ragas_scores, width, label='RAGAS', color='#3498db', alpha=0.7)
        ax2.bar([i + width/2 for i in x], deepeval_scores, width, label='DeepEval', color='#e74c3c', alpha=0.7)
        
        ax2.set_xlabel('Metrics', fontweight='bold')
        ax2.set_ylabel('Score', fontweight='bold')
        ax2.set_title('Common Metrics Comparison', fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels([m.replace('_', ' ').title() for m in metrics], rotation=45, ha='right')
        ax2.legend()
        ax2.set_ylim(0, 1)
    
    # 3. Score Differences
    ax3 = axes[1, 0]
    if comparison['metric_comparison']:
        metrics = list(comparison['metric_comparison'].keys())
        differences = [comparison['metric_comparison'][m]['difference'] for m in metrics]
        
        colors_diff = ['green' if d > 0 else 'red' for d in differences]
        ax3.barh(range(len(metrics)), differences, color=colors_diff, alpha=0.7)
        ax3.set_yticks(range(len(metrics)))
        ax3.set_yticklabels([m.replace('_', ' ').title() for m in metrics])
        ax3.set_xlabel('Score Difference (RAGAS - DeepEval)', fontweight='bold')
        ax3.set_title('Metric Score Differences', fontweight='bold')
        ax3.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        
        # Add value labels
        for i, (metric, diff) in enumerate(zip(metrics, differences)):
            ax3.text(diff, i, f'{diff:.3f}', va='center', 
                    ha='left' if diff > 0 else 'right', fontweight='bold')
    
    # 4. Unique Metrics
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Create text summary for unique metrics
    text = "Unique Metrics\n" + "="*30 + "\n\n"
    
    if comparison['unique_metrics']['ragas']:
        text += "RAGAS Only:\n"
        for metric in comparison['unique_metrics']['ragas']:
            text += f"  • {metric['name']}: {metric['value']:.3f}\n"
        text += "\n"
    
    if comparison['unique_metrics']['deepeval']:
        text += "DeepEval Only:\n"
        for metric in comparison['unique_metrics']['deepeval']:
            text += f"  • {metric['name']}: {metric['value']:.3f}\n"
    
    ax4.text(0.1, 0.9, text, transform=ax4.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace')
    
    plt.tight_layout()
    
    # Save figure
    plot_path = save_path / f"comparison_plot_{timestamp}.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    logger.info(f"Saved comparison plot to {plot_path}")
    
    # Create interactive Plotly visualization
    create_interactive_comparison(comparison, save_path, timestamp)


def create_interactive_comparison(
    comparison: Dict[str, Any],
    save_path: Path,
    timestamp: str
) -> None:
    """
    Create interactive Plotly visualizations
    
    Args:
        comparison: Comparison dictionary
        save_path: Path to save visualizations
        timestamp: Timestamp for file naming
    """
    # Create radar chart for metric comparison
    if comparison['metric_comparison']:
        metrics = list(comparison['metric_comparison'].keys())
        ragas_scores = [comparison['metric_comparison'][m]['ragas'] for m in metrics]
        deepeval_scores = [comparison['metric_comparison'][m]['deepeval'] for m in metrics]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatterpolar(
            r=ragas_scores,
            theta=[m.replace('_', ' ').title() for m in metrics],
            fill='toself',
            name='RAGAS',
            line_color='blue'
        ))
        
        fig.add_trace(go.Scatterpolar(
            r=deepeval_scores,
            theta=[m.replace('_', ' ').title() for m in metrics],
            fill='toself',
            name='DeepEval',
            line_color='red'
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )),
            showlegend=True,
            title="RAGAS vs DeepEval: Metric Comparison Radar Chart"
        )
        
        # Save interactive plot
        html_path = save_path / f"comparison_radar_{timestamp}.html"
        fig.write_html(str(html_path))
        logger.info(f"Saved interactive radar chart to {html_path}")


def generate_report(
    ragas_results: Dict[str, Any],
    deepeval_results: Dict[str, Any],
    comparison: Dict[str, Any],
    save_path: Optional[Path] = None
) -> str:
    """
    Generate a comprehensive comparison report
    
    Args:
        ragas_results: RAGAS evaluation results
        deepeval_results: DeepEval evaluation results
        comparison: Comparison results
        save_path: Optional path to save report
        
    Returns:
        Report as string
    """
    if save_path is None:
        save_path = config.results_dir
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    report = f"""
# RAG System Evaluation Report
Generated: {timestamp}

## Executive Summary
- **RAGAS Overall Score**: {comparison['ragas_score']:.3f}
- **DeepEval Overall Score**: {comparison['deepeval_score']:.3f}
- **Score Difference**: {comparison['score_difference']:.3f}
- **Number of Test Samples**: {ragas_results.get('num_samples', 'N/A')}

## Framework Comparison

### Common Metrics Performance
"""
    
    if comparison['metric_comparison']:
        report += "\n| Metric | RAGAS | DeepEval | Difference | Relative Diff (%) |\n"
        report += "|--------|-------|----------|------------|------------------|\n"
        
        for metric, data in comparison['metric_comparison'].items():
            report += f"| {metric.replace('_', ' ').title()} | "
            report += f"{data['ragas']:.3f} | "
            report += f"{data['deepeval']:.3f} | "
            report += f"{data['difference']:+.3f} | "
            report += f"{data['relative_difference']:+.1f}% |\n"
    
    report += "\n### Unique Metrics\n\n"
    
    if comparison['unique_metrics']['ragas']:
        report += "#### RAGAS Exclusive Metrics\n"
        for metric in comparison['unique_metrics']['ragas']:
            report += f"- **{metric['name']}**: {metric['value']:.3f}\n"
        report += "\n"
    
    if comparison['unique_metrics']['deepeval']:
        report += "#### DeepEval Exclusive Metrics\n"
        for metric in comparison['unique_metrics']['deepeval']:
            report += f"- **{metric['name']}**: {metric['value']:.3f}\n"
        report += "\n"
    
    report += """
## Key Insights

### Strengths and Weaknesses

#### RAGAS
- **Strengths**: Well-established metrics, good for traditional RAG evaluation
- **Weaknesses**: Limited to specific metric set, less flexibility

#### DeepEval
- **Strengths**: More comprehensive metric suite, includes bias and toxicity checks
- **Weaknesses**: May be slower due to additional metrics

### Recommendations
1. Use both frameworks for comprehensive evaluation
2. Focus on metrics where frameworks agree for reliable assessment
3. Investigate large discrepancies between frameworks
4. Consider domain-specific requirements when choosing metrics

## Detailed Metrics

### RAGAS Metrics
"""
    
    for metric_name, metric_data in ragas_results.get('metrics', {}).items():
        report += f"\n**{metric_name}**\n"
        report += f"- Mean: {metric_data.get('mean', 0):.3f}\n"
        report += f"- Min: {metric_data.get('min', 0):.3f}\n"
        report += f"- Max: {metric_data.get('max', 0):.3f}\n"
    
    report += "\n### DeepEval Metrics\n"
    
    for metric_name, metric_data in deepeval_results.get('metrics', {}).items():
        report += f"\n**{metric_name}**\n"
        report += f"- Mean Score: {metric_data.get('mean_score', 0):.3f}\n"
        report += f"- Pass Rate: {metric_data.get('pass_rate', 0):.1%}\n"
        report += f"- Min Score: {metric_data.get('min_score', 0):.3f}\n"
        report += f"- Max Score: {metric_data.get('max_score', 0):.3f}\n"
    
    # Save report
    timestamp_file = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = save_path / f"evaluation_report_{timestamp_file}.md"
    
    with open(report_path, 'w') as f:
        f.write(report)
    
    logger.info(f"Saved evaluation report to {report_path}")
    
    return report


def load_and_compare_results(
    ragas_path: str,
    deepeval_path: str,
    generate_visuals: bool = True
) -> Dict[str, Any]:
    """
    Load and compare results from saved files
    
    Args:
        ragas_path: Path to RAGAS results JSON
        deepeval_path: Path to DeepEval results JSON
        generate_visuals: Whether to generate visualizations
        
    Returns:
        Comparison results
    """
    # Load results
    with open(ragas_path, 'r') as f:
        ragas_results = json.load(f)
    
    with open(deepeval_path, 'r') as f:
        deepeval_results = json.load(f)
    
    # Compare frameworks
    comparison = compare_frameworks(ragas_results, deepeval_results)
    
    # Generate visualizations if requested
    if generate_visuals:
        visualize_comparison(comparison)
    
    # Generate report
    generate_report(ragas_results, deepeval_results, comparison)
    
    return comparison
