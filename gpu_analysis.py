"""
gpu_analysis.py
Analyzes SLURM sacct data to identify time bins where GPUs
are unschedulable due to insufficient CPU cores or memory on nodes.

A GPU is unschedulable if:
  - Less than 1 CPU core is available per GPU, OR
  - Less than 4 GB of RAM is available per GPU

Assumptions:
  - 4 GPUs per node
  - 503 GB total RAM per node
  - 64 CPU cores per node (standard GPU node configuration)
"""

import re
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional


# Configuration constants
GPUS_PER_NODE = 4
TOTAL_RAM_GB = 503
CORES_PER_NODE = 64
CORES_PER_GPU = 1    # Minimum cores needed per schedulable GPU
RAM_PER_GPU_GB = 4   # Minimum RAM (GB) needed per schedulable GPU
BIN_WIDTH_MINUTES = 15


def generate_gpu_nodes() -> List[str]:
    """
    Generate list of GPU-capable node names.
    rack01-01 through rack15-16 (15 racks × 16 nodes)
    rack16-01 through rack16-12 (12 additional nodes)
    Total: 252 nodes
    """
    gpu_nodes = []
    # rack01-01 through rack15-16
    for i in range(1, 16):
        for j in range(1, 17):
            gpu_nodes.append(f"rack{i:02d}-{j:02d}")
    # rack16-01 through rack16-12
    for j in range(1, 13):
        gpu_nodes.append(f"rack16-{j:02d}")
    return gpu_nodes


def parse_node_list(node_list: str) -> List[str]:
    """
    Parse SLURM node list string, handling ranges like rack01-[01-16,03-05].
    
    Args:
        node_list: String like 'rack01-11', 'rack01-[01-16]', or 'rack01-[01-03,05-07]'
    
    Returns:
        List of individual node names
    """
    if not node_list or node_list == 'None assigned' or pd.isna(node_list):
        return []
    
    # Simple case: single node like rack01-11
    if '[' not in node_list:
        return [node_list]
    
    nodes = []
    # Pattern: prefix[range1,range2,...]
    pattern = r'([a-zA-Z0-9\-]+)\[([^\]]+)\]'
    matches = re.findall(pattern, node_list)
    
    if matches:
        for prefix, ranges_str in matches:
            ranges = ranges_str.split(',')
            for range_part in ranges:
                if '-' in range_part:
                    bounds = range_part.split('-')
                    start_num = int(bounds[0])
                    end_num = int(bounds[1])
                    num_width = len(bounds[0])
                    for n in range(start_num, end_num + 1):
                        node_name = f"{prefix}{n:0{num_width}d}"
                        nodes.append(node_name)
                else:
                    # Single number in range
                    nodes.append(f"{prefix}{range_part}")
    else:
        # Fallback: treat as single node
        nodes = [node_list]
    
    return nodes


def extract_memory_gb(tres: str) -> float:
    """
    Extract memory from TRES string and convert to GB.
    
    Args:
        tres: TRES string like 'billing=648,cpu=1,gres/gpu=1,mem=8G,node=1'
    
    Returns:
        Memory in GB
    """
    if not tres or pd.isna(tres):
        return 0.0
    
    # Look for patterns like mem=500M, mem=8G, mem=1T
    match = re.search(r'mem=(\d+\.?\d*)([KMGT]?)', tres)
    if match:
        value = float(match.group(1))
        unit = match.group(2).upper() if match.group(2) else ''
        
        if unit == 'K':
            return value / (1024 * 1024)
        elif unit == 'M':
            return value / 1024
        elif unit == 'G':
            return value
        elif unit == 'T':
            return value * 1024
        else:
            # Assume bytes if no unit
            return value / (1024 ** 3)
    return 0.0


def extract_gpu_count(tres: str) -> int:
    """
    Extract GPU count from TRES string.
    
    Args:
        tres: TRES string like 'billing=648,cpu=1,gres/gpu=1,mem=8G,node=1'
    
    Returns:
        Number of GPUs allocated
    """
    if not tres or pd.isna(tres):
        return 0
    
    # Look for patterns like gres/gpu=1 or gres/gpu:l40s=1
    match = re.search(r'gres/gpu[^,]*=(\d+)', tres)
    if match:
        return int(match.group(1))
    return 0


def analyze_gpu_unschedulable(csv_file: str, verbose: bool = True) -> Dict[str, Any]:
    """
    Main analysis function to compute unschedulable GPUs per time bin per node.
    
    Args:
        csv_file: Path to the SLURM jobs CSV file (pipe-delimited)
        verbose: Print progress messages
    
    Returns:
        Dictionary containing all analysis results
    """
    if verbose:
        print("=== GPU UNSCHEDULABLE ANALYSIS ===")
        print("Configuration:")
        print(f"  GPUs per node: {GPUS_PER_NODE}")
        print(f"  Total RAM per node: {TOTAL_RAM_GB} GB")
        print(f"  Cores per node: {CORES_PER_NODE}")
        print(f"  Min cores per GPU: {CORES_PER_GPU}")
        print(f"  Min RAM per GPU: {RAM_PER_GPU_GB} GB")
        print()
    
    # Load data
    if verbose:
        print(f"Loading {csv_file}...")
    
    df = pd.read_csv(csv_file, delimiter='|', dtype=str)
    
    if verbose:
        print(f"Loaded {len(df)} job records")
    
    # Generate GPU node list
    gpu_nodes = generate_gpu_nodes()
    n_nodes = len(gpu_nodes)
    node_index_map = {node: idx for idx, node in enumerate(gpu_nodes)}
    
    if verbose:
        print(f"GPU-capable nodes: {n_nodes}")
    
    # Parse timestamps
    if verbose:
        print("Parsing job start/end times...")
    
    # Handle 'None' values in Start/End columns
    df['Start'] = pd.to_datetime(df['Start'], format='%Y-%m-%dT%H:%M:%S', errors='coerce')
    df['End'] = pd.to_datetime(df['End'], format='%Y-%m-%dT%H:%M:%S', errors='coerce')
    
    # Sort by start time
    df = df.sort_values('Start').reset_index(drop=True)
    
    # Parse numeric columns
    df['NCPUS'] = pd.to_numeric(df['NCPUS'], errors='coerce').fillna(0).astype(int)
    df['NNodes'] = pd.to_numeric(df['NNodes'], errors='coerce').fillna(1).astype(int)
    
    # Parse memory and GPU from AllocTRES
    if verbose:
        print("Parsing job resource allocations...")
    
    df['allocMemGB'] = df['AllocTRES'].apply(extract_memory_gb)
    df['allocGPUs'] = df['AllocTRES'].apply(extract_gpu_count)
    
    # Filter valid jobs
    valid_mask = (
        (df['NodeList'] != 'None assigned') &
        (df['NodeList'] != '') &
        (df['NodeList'].notna()) &
        (df['State'] != 'PENDING') &
        (df['State'] != 'CANCELLED') &
        (df['State'] != 'RUNNING') &
        (df['Start'].notna()) &
        (df['End'].notna())
    )
    
    valid_df = df[valid_mask].copy()
    
    if verbose:
        print(f"Valid jobs for analysis: {len(valid_df)} of {len(df)}")
    
    # Determine time range and create bins
    min_time = valid_df['Start'].min().floor('h')
    max_time = valid_df['End'].max().ceil('h')
    
    # Create time bins
    bin_edges = pd.date_range(start=min_time, end=max_time, freq=f'{BIN_WIDTH_MINUTES}min')
    n_bins = len(bin_edges) - 1
    bin_centers = bin_edges[:-1] + pd.Timedelta(minutes=BIN_WIDTH_MINUTES / 2)
    
    if verbose:
        print(f"\nTime range: {min_time} to {max_time}")
        print(f"Number of bins: {n_bins}")
    
    # Initialize resource tracking matrices
    used_cores = np.zeros((n_bins, n_nodes))
    used_mem_gb = np.zeros((n_bins, n_nodes))
    used_gpus = np.zeros((n_bins, n_nodes))
    bin_jobs = [[[] for _ in range(n_nodes)] for _ in range(n_bins)]
    
    # Pre-compute bin indices for all jobs using vectorized binning
    if verbose:
        print("\nAggregating resource usage per bin...")
    start_bins = pd.cut(
        valid_df['Start'],
        bins=bin_edges,
        right=False,
        include_lowest=True,
        labels=False
    )
    end_bins = pd.cut(
        valid_df['End'],
        bins=bin_edges,
        right=True,
        include_lowest=True,
        labels=False
    )

    start_bins = start_bins.to_numpy()
    end_bins = end_bins.to_numpy()

    # Aggregate resources per bin per node
    n_valid_jobs = len(valid_df)
    iterator = valid_df.itertuples(index=False)
    if verbose:
        from tqdm import tqdm
        iterator = tqdm(iterator, total=n_valid_jobs, desc="Processing jobs", unit="job")

    for i, row in enumerate(iterator):
        job_start = row.Start
        job_end = row.End
        job_cpus = row.NCPUS
        job_mem_gb = row.allocMemGB
        job_gpus = row.allocGPUs
        job_id = row.JobID
        
        if job_cpus <= 0:
            continue
        
        # Get nodes for this job
        nodes = parse_node_list(row.NodeList)
        n_job_nodes = max(len(nodes), 1)
        
        # Distribute resources across nodes
        cpus_per_node = job_cpus / n_job_nodes
        mem_per_node = job_mem_gb / n_job_nodes
        gpus_per_node = job_gpus / n_job_nodes
        
        # Skip if outside time range or binning failed
        start_bin = start_bins[i]
        end_bin = end_bins[i]
        if np.isnan(start_bin) or np.isnan(end_bin):
            continue
        start_bin = int(max(0, start_bin))
        end_bin = int(min(n_bins - 1, end_bin))
        
        if start_bin > end_bin:
            continue
        
        overlapping_bins = range(start_bin, end_bin + 1)
        
        # Compute time fraction for each bin
        bin_fracs = []
        for b in overlapping_bins:
            bin_start = bin_edges[b]
            bin_end = bin_edges[b + 1]
            overlap_start = max(job_start, bin_start)
            overlap_end = min(job_end, bin_end)
            frac = (overlap_end - overlap_start).total_seconds() / (BIN_WIDTH_MINUTES * 60)
            bin_fracs.append(max(0, min(1, frac)))
        
        # Add resources to each node
        for node_name in nodes:
            if node_name in node_index_map:
                node_idx = node_index_map[node_name]
                for b, frac in zip(overlapping_bins, bin_fracs):
                    used_cores[b, node_idx] += cpus_per_node * frac
                    used_mem_gb[b, node_idx] += mem_per_node * frac
                    used_gpus[b, node_idx] += gpus_per_node * frac
                    bin_jobs[b][node_idx].append(job_id)
    
    if verbose:
        print("Resource aggregation complete.")
    
    # Compute unschedulable GPUs per bin per node
    if verbose:
        print("\nComputing unschedulable GPUs...")
    
    # Available resources per bin per node
    available_cores = np.maximum(CORES_PER_NODE - used_cores, 0)
    available_mem_gb = np.maximum(TOTAL_RAM_GB - used_mem_gb, 0)
    available_gpus = np.maximum(GPUS_PER_NODE - used_gpus, 0)
    
    # Schedulable GPUs based on resource constraints
    schedulable_by_core = np.floor(available_cores / CORES_PER_GPU)
    schedulable_by_mem = np.floor(available_mem_gb / RAM_PER_GPU_GB)
    
    # Schedulable GPUs = min of constraints, capped by available GPUs
    schedulable_gpus = np.minimum(schedulable_by_core, schedulable_by_mem)
    schedulable_gpus = np.minimum(schedulable_gpus, np.floor(available_gpus))
    schedulable_gpus = np.maximum(schedulable_gpus, 0)
    
    # Unschedulable GPUs = GPUs that are free but can't be scheduled
    unschedulable_gpus = np.floor(available_gpus) - schedulable_gpus
    unschedulable_gpus = np.maximum(unschedulable_gpus, 0)
    
    # Total unschedulable GPUs per bin
    total_unschedulable_per_bin = np.sum(unschedulable_gpus, axis=1)
    
    # Summary statistics
    if verbose:
        print("\n=== SUMMARY STATISTICS ===\n")
        
        total_bins_with_blocking = np.sum(total_unschedulable_per_bin > 0)
        total_unschedulable_gpu_hours = np.sum(total_unschedulable_per_bin) * BIN_WIDTH_MINUTES / 60
        
        print(f"Total bins: {n_bins}")
        print(f"Bins with unschedulable GPUs: {total_bins_with_blocking} ({100 * total_bins_with_blocking / n_bins:.1f}%)")
        print(f"Total unschedulable GPU-hours: {total_unschedulable_gpu_hours:.2f}")
        print(f"Average unschedulable GPUs per bin: {np.mean(total_unschedulable_per_bin):.2f}")
        print(f"Max unschedulable GPUs in any bin: {int(np.max(total_unschedulable_per_bin))}")
        
        # Peak blocking periods
        sorted_idx = np.argsort(total_unschedulable_per_bin)[::-1]
        print("\n--- Top 10 Peak Blocking Periods ---")
        print(f"{'Time Period':<25} {'Unschedulable GPUs':>20}")
        print("-" * 50)
        for i in range(min(10, len(sorted_idx))):
            idx = sorted_idx[i]
            if total_unschedulable_per_bin[idx] > 0:
                print(f"{str(bin_centers[idx]):<25} {int(total_unschedulable_per_bin[idx]):>20}")
        
        print("\n=== ANALYSIS COMPLETE ===")
    
    # Return results
    return {
        'bin_edges': bin_edges,
        'bin_centers': bin_centers,
        'node_names': gpu_nodes,
        'unschedulable_gpus': unschedulable_gpus,
        'total_unschedulable_per_bin': total_unschedulable_per_bin,
        'used_cores': used_cores,
        'used_mem_gb': used_mem_gb,
        'used_gpus': used_gpus,
        'available_cores': available_cores,
        'available_mem_gb': available_mem_gb,
        'available_gpus': available_gpus,
        'schedulable_gpus': schedulable_gpus,
        'bin_jobs': bin_jobs,
        'config': {
            'GPUS_PER_NODE': GPUS_PER_NODE,
            'TOTAL_RAM_GB': TOTAL_RAM_GB,
            'CORES_PER_NODE': CORES_PER_NODE,
            'CORES_PER_GPU': CORES_PER_GPU,
            'RAM_PER_GPU_GB': RAM_PER_GPU_GB,
            'BIN_WIDTH_MINUTES': BIN_WIDTH_MINUTES,
        },
        'dataframe': valid_df,
    }


if __name__ == '__main__':
    # Run analysis on jobs2.csv
    results = analyze_gpu_unschedulable('jobs2.csv')
    
    # Save results to pickle
    import pickle
    with open('gpu_analysis_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print("\nResults saved to gpu_analysis_results.pkl")
