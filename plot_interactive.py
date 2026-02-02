"""
plot_interactive.py
Creates an interactive Plotly heatmap visualization of unschedulable GPUs
with detailed hover information including resource usage and job lists.
"""

import numpy as np
import os
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, Any, Optional, Tuple


def build_customdata(results: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build compact numeric arrays for hover details.

    Returns:
        customdata: (n_nodes x n_bins x n_fields) numeric array
        job_counts: (n_nodes x n_bins) array
    """
    # job_counts is bin-major in results, transpose to match heatmap orientation
    job_counts = np.array(
        [[len(jobs) for jobs in row] for row in results['bin_jobs']],
        dtype=np.int32
    ).T

    used_cores = results['used_cores'].T
    used_mem = results['used_mem_gb'].T
    used_gpus = results['used_gpus'].T
    avail_cores = results['available_cores'].T
    avail_mem = results['available_mem_gb'].T
    avail_gpus = results['available_gpus'].T
    schedulable = results['schedulable_gpus'].T

    customdata = np.stack(
        [
            used_cores,
            used_mem,
            used_gpus,
            avail_cores,
            avail_mem,
            avail_gpus,
            schedulable,
            job_counts,
        ],
        axis=2
    )
    return customdata, job_counts


def plot_unschedulable_heatmap(
    results: Dict[str, Any],
    output_file: Optional[str] = "gpu_unschedulable_heatmap.html",
    show: bool = True,
    title: str = "GPU Unschedulable Analysis - Resource Blocking Over Time"
) -> go.Figure:
    """
    Create an interactive Plotly heatmap of unschedulable GPUs.
    
    Args:
        results: Dictionary from analyze_gpu_unschedulable()
        output_file: Path to save the HTML file (None to skip saving)
        show: Whether to open the figure in a browser
        title: Plot title
    
    Returns:
        Plotly Figure object
    """
    # Transpose data to have nodes on Y-axis (n_nodes x n_bins)
    z_data = results['unschedulable_gpus'].T
    
    # Build compact hover data to avoid massive HTML size
    customdata, _ = build_customdata(results)

    hovertemplate = (
        "<b>Node:</b> %{y}<br>"
        "<b>Time:</b> %{x}<br>"
        "<br>"
        "<b>Unschedulable GPUs:</b> %{z:.0f}<br>"
        "<b>Schedulable GPUs:</b> %{customdata[6]:.0f}<br>"
        "<br>"
        "<b>Used Resources:</b><br>"
        "  Cores: %{customdata[0]:.1f} / " + str(results['config']['CORES_PER_NODE']) + "<br>"
        "  Memory: %{customdata[1]:.1f} / " + str(results['config']['TOTAL_RAM_GB']) + " GB<br>"
        "  GPUs: %{customdata[2]:.1f} / " + str(results['config']['GPUS_PER_NODE']) + "<br>"
        "<br>"
        "<b>Available Resources:</b><br>"
        "  Cores: %{customdata[3]:.1f}<br>"
        "  Memory: %{customdata[4]:.1f} GB<br>"
        "  GPUs: %{customdata[5]:.1f}<br>"
        "<br>"
        "<b>Jobs:</b> %{customdata[7]:.0f}"
        "<extra></extra>"
    )
    
    # Create figure
    fig = go.Figure()
    
    # Add heatmap
    fig.add_trace(go.Heatmap(
        z=z_data,
        x=results['bin_centers'],
        y=results['node_names'],
        colorscale='YlOrRd',  # Yellow-Orange-Red scale for blocking severity
        colorbar=dict(
            title=dict(
                text='Unschedulable<br>GPUs',
                side='right'
            ),
            tickmode='linear',
            dtick=1,
        ),
        customdata=customdata,
        hovertemplate=hovertemplate,
        zmin=0,
        zmax=max(4, int(np.max(z_data))),  # Max of 4 GPUs per node
    ))
    
    # Update layout
    fig.update_layout(
        title=dict(
            text=title,
            x=0.5,
            xanchor='center',
            font=dict(size=18)
        ),
        dragmode='zoom',
        xaxis=dict(
            title='Time',
            tickformat='%Y-%m-%d %H:%M',
            tickangle=-45,
            rangeslider=dict(visible=True),  # Add range slider for time navigation
        ),
        yaxis=dict(
            title='Node',
            tickfont=dict(size=8),
            dtick=1,  # Show every node
            fixedrange=False,
        ),
        height=800 + len(results['node_names']) * 2,  # Dynamic height based on nodes
        width=1400,
        margin=dict(l=100, r=50, t=80, b=150),
        hoverlabel=dict(
            bgcolor='white',
            font_size=11,
            font_family='monospace',
            align='left',
        ),
    )
    
    # Add configuration for interactivity
    config = {
        'scrollZoom': True,
        'displayModeBar': True,
        'modeBarButtonsToAdd': ['drawline', 'drawopenpath', 'eraseshape'],
        'toImageButtonOptions': {
            'format': 'png',
            'filename': 'gpu_unschedulable_heatmap',
            'height': 1200,
            'width': 2000,
            'scale': 2
        }
    }
    
    # Save to file
    if output_file:
        fig.write_html(
            output_file,
            config=config,
            include_plotlyjs='cdn',
            full_html=True
        )
        print(f"Saved interactive heatmap to {output_file}")
    
    # Show in browser
    if show:
        fig.show(config=config)
    
    return fig


def _subset_results_by_bins(results: Dict[str, Any], bin_indices: np.ndarray) -> Dict[str, Any]:
    """
    Create a shallow copy of results with arrays subset to selected bins.
    """
    bin_indices = np.asarray(bin_indices, dtype=int)
    bin_edges = results['bin_edges']
    if len(bin_indices) == 0:
        raise ValueError("No bins selected for monthly plot.")

    first = int(bin_indices[0])
    last = int(bin_indices[-1])

    return {
        **results,
        'bin_edges': bin_edges[first:last + 2],
        'bin_centers': results['bin_centers'][bin_indices],
        'unschedulable_gpus': results['unschedulable_gpus'][bin_indices, :],
        'total_unschedulable_per_bin': results['total_unschedulable_per_bin'][bin_indices],
        'used_cores': results['used_cores'][bin_indices, :],
        'used_mem_gb': results['used_mem_gb'][bin_indices, :],
        'used_gpus': results['used_gpus'][bin_indices, :],
        'available_cores': results['available_cores'][bin_indices, :],
        'available_mem_gb': results['available_mem_gb'][bin_indices, :],
        'available_gpus': results['available_gpus'][bin_indices, :],
        'schedulable_gpus': results['schedulable_gpus'][bin_indices, :],
        'bin_jobs': [results['bin_jobs'][i] for i in bin_indices],
    }


def plot_monthly_heatmaps(
    results: Dict[str, Any],
    output_dir: str = "monthly_plots",
    show: bool = False,
    title_prefix: str = "GPU Unschedulable Analysis"
) -> None:
    """
    Create a separate heatmap HTML for each month in results.
    """
    os.makedirs(output_dir, exist_ok=True)

    bin_centers = results['bin_centers']
    month_labels = np.array([dt.strftime('%Y-%m') for dt in bin_centers])
    unique_months = np.unique(month_labels)

    for month in unique_months:
        month_mask = month_labels == month
        month_indices = np.where(month_mask)[0]
        month_results = _subset_results_by_bins(results, month_indices)

        output_file = os.path.join(output_dir, f"gpu_unschedulable_heatmap_{month}.html")
        title = f"{title_prefix} - {month}"
        plot_unschedulable_heatmap(
            month_results,
            output_file=output_file,
            show=show,
            title=title
        )


def plot_monthly_reports(
    results: Dict[str, Any],
    output_dir: str = "monthly_plots",
    show: bool = False,
    title_prefix: str = "GPU Unschedulable Analysis"
) -> None:
    """
    Create a separate full report HTML for each month in results.
    """
    os.makedirs(output_dir, exist_ok=True)

    bin_centers = results['bin_centers']
    month_labels = np.array([dt.strftime('%Y-%m') for dt in bin_centers])
    unique_months = np.unique(month_labels)

    for month in unique_months:
        month_mask = month_labels == month
        month_indices = np.where(month_mask)[0]
        month_results = _subset_results_by_bins(results, month_indices)

        output_file = os.path.join(output_dir, f"gpu_unschedulable_report_{month}.html")
        title = f"{title_prefix} - {month}"
        plot_full_report(
            month_results,
            output_file=output_file,
            show=show,
            title=title
        )


def plot_summary_dashboard(
    results: Dict[str, Any],
    output_file: Optional[str] = "gpu_summary_dashboard.html",
    show: bool = True
) -> go.Figure:
    """
    Create a multi-panel dashboard with summary statistics.
    
    Args:
        results: Dictionary from analyze_gpu_unschedulable()
        output_file: Path to save the HTML file
        show: Whether to open the figure in a browser
    
    Returns:
        Plotly Figure object
    """
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Total Unschedulable GPUs Over Time',
            'Unschedulable GPUs Distribution',
            'Top 20 Most Affected Nodes',
            'Resource Usage Summary'
        ),
        specs=[
            [{"type": "scatter"}, {"type": "histogram"}],
            [{"type": "bar"}, {"type": "bar"}]
        ],
        vertical_spacing=0.12,
        horizontal_spacing=0.1
    )
    
    # 1. Time series of total unschedulable GPUs
    fig.add_trace(
        go.Scatter(
            x=results['bin_centers'],
            y=results['total_unschedulable_per_bin'],
            mode='lines',
            name='Unschedulable GPUs',
            line=dict(color='#d62728', width=1),
            fill='tozeroy',
            fillcolor='rgba(214, 39, 40, 0.3)'
        ),
        row=1, col=1
    )
    
    # 2. Histogram of unschedulable GPU counts
    fig.add_trace(
        go.Histogram(
            x=results['total_unschedulable_per_bin'],
            nbinsx=50,
            name='Distribution',
            marker_color='#1f77b4'
        ),
        row=1, col=2
    )
    
    # 3. Top 20 nodes by average unschedulable GPUs
    avg_unschedulable = np.mean(results['unschedulable_gpus'], axis=0)
    top_node_indices = np.argsort(avg_unschedulable)[::-1][:20]
    top_nodes = [results['node_names'][i] for i in top_node_indices]
    top_values = avg_unschedulable[top_node_indices]
    
    fig.add_trace(
        go.Bar(
            x=top_nodes,
            y=top_values,
            name='Avg Unschedulable',
            marker_color='#ff7f0e'
        ),
        row=2, col=1
    )
    
    # 4. Resource usage breakdown
    config = results['config']
    total_used_cores = np.mean(np.sum(results['used_cores'], axis=1))
    total_used_mem = np.mean(np.sum(results['used_mem_gb'], axis=1))
    total_used_gpus = np.mean(np.sum(results['used_gpus'], axis=1))
    
    n_nodes = len(results['node_names'])
    total_cores = config['CORES_PER_NODE'] * n_nodes
    total_mem = config['TOTAL_RAM_GB'] * n_nodes
    total_gpus = config['GPUS_PER_NODE'] * n_nodes
    
    categories = ['CPU Cores', 'Memory (GB/10)', 'GPUs']
    used_vals = [total_used_cores, total_used_mem / 10, total_used_gpus]
    total_vals = [total_cores, total_mem / 10, total_gpus]
    
    fig.add_trace(
        go.Bar(
            x=categories,
            y=used_vals,
            name='Used (avg)',
            marker_color='#2ca02c'
        ),
        row=2, col=2
    )
    fig.add_trace(
        go.Bar(
            x=categories,
            y=total_vals,
            name='Total',
            marker_color='rgba(44, 160, 44, 0.3)'
        ),
        row=2, col=2
    )
    
    # Update layout
    fig.update_layout(
        title=dict(
            text='GPU Unschedulable Analysis - Summary Dashboard',
            x=0.5,
            xanchor='center',
            font=dict(size=18)
        ),
        height=900,
        width=1400,
        showlegend=True,
        barmode='overlay'
    )
    
    # Update axes
    fig.update_xaxes(title_text='Time', row=1, col=1)
    fig.update_yaxes(title_text='Unschedulable GPUs', row=1, col=1)
    fig.update_xaxes(title_text='Count', row=1, col=2)
    fig.update_yaxes(title_text='Frequency', row=1, col=2)
    fig.update_xaxes(title_text='Node', tickangle=-45, tickfont=dict(size=8), row=2, col=1)
    fig.update_yaxes(title_text='Avg Unschedulable GPUs', row=2, col=1)
    fig.update_xaxes(title_text='Resource', row=2, col=2)
    fig.update_yaxes(title_text='Amount', row=2, col=2)
    
    # Save and show
    if output_file:
        fig.write_html(
            output_file,
            include_plotlyjs='cdn',
            full_html=True
        )
        print(f"Saved summary dashboard to {output_file}")
    
    if show:
        fig.show()
    
    return fig


def plot_full_report(
    results: Dict[str, Any],
    output_file: Optional[str] = "gpu_unschedulable_report.html",
    show: bool = True,
    title: str = "GPU Unschedulable Analysis - Full Report"
) -> go.Figure:
    """
    Create a full report with the heatmap, time-series, and summary plots.
    """
    z_data = results['unschedulable_gpus'].T
    customdata, _ = build_customdata(results)
    hovertemplate = (
        "<b>Node:</b> %{y}<br>"
        "<b>Time:</b> %{x}<br>"
        "<br>"
        "<b>Unschedulable GPUs:</b> %{z:.0f}<br>"
        "<b>Schedulable GPUs:</b> %{customdata[6]:.0f}<br>"
        "<br>"
        "<b>Used Resources:</b><br>"
        "  Cores: %{customdata[0]:.1f} / " + str(results['config']['CORES_PER_NODE']) + "<br>"
        "  Memory: %{customdata[1]:.1f} / " + str(results['config']['TOTAL_RAM_GB']) + " GB<br>"
        "  GPUs: %{customdata[2]:.1f} / " + str(results['config']['GPUS_PER_NODE']) + "<br>"
        "<br>"
        "<b>Available Resources:</b><br>"
        "  Cores: %{customdata[3]:.1f}<br>"
        "  Memory: %{customdata[4]:.1f} GB<br>"
        "  GPUs: %{customdata[5]:.1f}<br>"
        "<br>"
        "<b>Jobs:</b> %{customdata[7]:.0f}"
        "<extra></extra>"
    )

    # Compute limiting factor counts
    config = results['config']
    sched_by_core = np.floor(results['available_cores'] / config['CORES_PER_GPU'])
    sched_by_mem = np.floor(results['available_mem_gb'] / config['RAM_PER_GPU_GB'])
    cpu_limited = sched_by_core < sched_by_mem
    mem_limited = sched_by_mem < sched_by_core
    unsched_any = results['unschedulable_gpus'] > 0
    cpu_limited_bins = int(np.sum(np.any(cpu_limited & unsched_any, axis=1)))
    mem_limited_bins = int(np.sum(np.any(mem_limited & unsched_any, axis=1)))
    equal_bins = int(np.sum(np.any((~cpu_limited & ~mem_limited) & unsched_any, axis=1)))

    avg_unschedulable = np.mean(results['unschedulable_gpus'], axis=0)
    top_node_indices = np.argsort(avg_unschedulable)[::-1][:20]
    top_nodes = [results['node_names'][i] for i in top_node_indices]
    top_values = avg_unschedulable[top_node_indices]

    fig = make_subplots(
        rows=3, cols=2,
        specs=[
            [{"type": "heatmap", "colspan": 2}, None],
            [{"type": "scatter"}, {"type": "histogram"}],
            [{"type": "bar"}, {"type": "pie"}],
        ],
        subplot_titles=(
            "Unschedulable GPUs Per Node Over Time",
            "Total Unschedulable GPUs Over Time",
            "Unschedulable GPUs Distribution",
            "Top 20 Most Affected Nodes",
            "Limiting Factor (Bins)"
        ),
        vertical_spacing=0.08,
        horizontal_spacing=0.08
    )

    # Heatmap
    fig.add_trace(
        go.Heatmap(
            z=z_data,
            x=results['bin_centers'],
            y=results['node_names'],
            colorscale='YlOrRd',
            colorbar=dict(
                title=dict(text='Unschedulable<br>GPUs', side='right'),
                tickmode='linear',
                dtick=1,
            ),
            customdata=customdata,
            hovertemplate=hovertemplate,
            zmin=0,
            zmax=max(4, int(np.max(z_data))),
        ),
        row=1, col=1
    )

    # Line plot: total unschedulable GPUs
    fig.add_trace(
        go.Scatter(
            x=results['bin_centers'],
            y=results['total_unschedulable_per_bin'],
            mode='lines',
            name='Unschedulable GPUs',
            line=dict(color='#d62728', width=1),
            fill='tozeroy',
            fillcolor='rgba(214, 39, 40, 0.3)'
        ),
        row=2, col=1
    )

    # Histogram
    fig.add_trace(
        go.Histogram(
            x=results['total_unschedulable_per_bin'],
            nbinsx=50,
            name='Distribution',
            marker_color='#1f77b4'
        ),
        row=2, col=2
    )

    # Top nodes bar
    fig.add_trace(
        go.Bar(
            x=top_nodes,
            y=top_values,
            name='Avg Unschedulable',
            marker_color='#ff7f0e'
        ),
        row=3, col=1
    )

    # Limiting factor pie
    fig.add_trace(
        go.Pie(
            labels=['CPU-limited', 'Memory-limited', 'Equal'],
            values=[cpu_limited_bins, mem_limited_bins, equal_bins],
            textinfo='label+percent',
            hole=0.4,
            name='Limiting Factor'
        ),
        row=3, col=2
    )

    fig.update_layout(
        title=dict(
            text=title,
            x=0.5,
            xanchor='center',
            font=dict(size=18)
        ),
        height=1400,
        width=1600,
        showlegend=False,
        margin=dict(l=100, r=50, t=80, b=120),
        dragmode='zoom',
        hoverlabel=dict(
            bgcolor='white',
            font_size=11,
            font_family='monospace',
            align='left',
        ),
    )

    # Axis updates
    fig.update_xaxes(title_text='Time', row=2, col=1)
    fig.update_yaxes(title_text='Unschedulable GPUs', row=2, col=1)
    fig.update_xaxes(title_text='Count', row=2, col=2)
    fig.update_yaxes(title_text='Frequency', row=2, col=2)
    fig.update_xaxes(title_text='Node', tickangle=-45, tickfont=dict(size=8), row=3, col=1)
    fig.update_yaxes(title_text='Avg Unschedulable GPUs', row=3, col=1)
    fig.update_xaxes(fixedrange=False, row=1, col=1)
    fig.update_yaxes(fixedrange=False, row=1, col=1)

    if output_file:
        fig.write_html(
            output_file,
            include_plotlyjs='cdn',
            full_html=True
        )
        print(f"Saved full report to {output_file}")

    if show:
        fig.show()

    return fig


if __name__ == '__main__':
    # Load results from pickle
    import pickle
    
    try:
        with open('gpu_analysis_results.pkl', 'rb') as f:
            results = pickle.load(f)
        
        # Create visualizations
        plot_full_report(results)
        plot_summary_dashboard(results)
        
    except FileNotFoundError:
        print("Error: gpu_analysis_results.pkl not found.")
        print("Please run gpu_analysis.py first to generate the results.")
