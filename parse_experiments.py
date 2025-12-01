#!/usr/bin/env python3
"""Unified experiment parsing tool for cholesky, hpccg, and matmul benchmarks."""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import pandas as pd

# Marker selections shared by all plots
MARKERS: Sequence[str] = ['o', 's', '^', 'v', 'D', 'p', '*', 'h', 'H', '+', 'x', 'd', '<', '>', '|', '_']
UNFILLED_MARKERS = {'+', 'x', '|', '_', '.', ','}


@dataclass(frozen=True)
class BenchmarkSpec:
    """Encapsulates benchmark-specific parsing and plotting metadata."""

    name: str
    parse_dirname: Callable[[str], Optional[Dict[str, str]]]
    parse_outfile: Callable[[str], Tuple[Optional[float], Optional[float]]]
    numeric_casts: Dict[str, Callable[[str], int]]
    size_keys: Sequence[str]
    line_mode: str  # 'per_size' or 'global'
    line_x_keys: Sequence[str]
    bar_group_keys: Sequence[str]
    combination_label: Callable[[pd.Series], str]
    ts_filter_key: Optional[str] = None

    def pick_size_key(self, available_columns: Iterable[str]) -> Optional[str]:
        for key in self.size_keys:
            if key in available_columns:
                return key
        return None

    def pick_line_x_key(self, available_columns: Iterable[str]) -> Optional[str]:
        for key in self.line_x_keys:
            if key in available_columns:
                return key
        return None


@dataclass(frozen=True)
class PlotMetric:
    """Describes which column/labels to use when plotting."""

    column: str
    label: str
    title_label: str
    filename_token: str
    std_dev_pct_column: str


def parse_out_file_cholesky(filepath: str) -> Tuple[Optional[float], Optional[float]]:
    """Extract time/performance from cholesky outputs."""

    try:
        with open(filepath, 'r', encoding='utf-8') as handle:
            lines = handle.readlines()
        result_lines = [line for line in lines if 'Printing result:' in line]
        if result_lines:
            match = re.search(r':\s+([\d.e+-]+)\s+([\d.e+-]+)\s+', result_lines[0])
            if match:
                return float(match.group(1)), float(match.group(2))
    except Exception as exc:  # pragma: no cover - logging only
        print(f"Warning: Error parsing {filepath}: {exc}", file=sys.stderr)
    return (None, None)


def parse_out_file_hpccg(filepath: str) -> Tuple[Optional[float], Optional[float]]:
    """Extract time/performance from hpccg outputs."""

    try:
        with open(filepath, 'r', encoding='utf-8') as handle:
            lines = handle.readlines()
        total_lines = [line for line in lines if 'Total   :' in line]
        if len(total_lines) >= 3:
            time_match = re.search(r':\s*([\d.]+)', total_lines[0])
            perf_match = re.search(r':\s*([\d.]+)', total_lines[2])
            if time_match and perf_match:
                return float(time_match.group(1)), float(perf_match.group(1))
    except Exception as exc:  # pragma: no cover - logging only
        print(f"Warning: Error parsing {filepath}: {exc}", file=sys.stderr)
    return (None, None)


def parse_out_file_matmul(filepath: str) -> Tuple[Optional[float], Optional[float]]:
    """Extract time (and optional perf) from matmul outputs."""

    pattern = re.compile(r'Printing result\s+([\d.eE+-]+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.eE+-]+)')
    try:
        with open(filepath, 'r', encoding='utf-8') as handle:
            for line in handle:
                match = pattern.search(line)
                if match:
                    time_value = float(match.group(1))
                    perf_value = float(match.group(6))
                    return time_value, perf_value
    except Exception as exc:  # pragma: no cover - logging only
        print(f"Warning: Error parsing {filepath}: {exc}", file=sys.stderr)
    return (None, None)


def parse_directory_name_cholesky(dirname: str) -> Optional[Dict[str, str]]:
    """Parse parameter encoding for cholesky directories."""

    dirname = dirname.rstrip('/')
    
    # Try standard format first
    pattern = (
        r'^(.+?)_imm(true|false)_ppn(\d+)_n(\d+)_ts(\d+)' \
        r'_tgenabled([01])_lower(\w+)_upper(\w+)_affflex([01])$'
    )
    match = re.match(pattern, dirname)
    if match:
        return {
            'prefix': match.group(1),
            'imm': match.group(2),
            'ppn': match.group(3),
            'n': match.group(4),
            'ts': match.group(5),
            'tgenabled': match.group(6),
            'lower': match.group(7),
            'upper': match.group(8),
            'affflex': match.group(9),
        }
    
    # Try alternative format: prefix_imm_ppn_n_ts_tgenabled_lower (no upper, no affflex)
    pattern_alt = (
        r'^(.+?)_imm(true|false)_ppn(\d+)_n(\d+)_ts(\d+)' \
        r'_tgenabled([01])_lower(\w+)$'
    )
    match = re.match(pattern_alt, dirname)
    if match:
        return {
            'prefix': match.group(1),
            'imm': match.group(2),
            'ppn': match.group(3),
            'n': match.group(4),
            'ts': match.group(5),
            'tgenabled': match.group(6),
            'lower': match.group(7),
            'upper': 'node',  # Default value when not present
            'affflex': '0',  # Default value when not present
        }
    
    print(f"Warning: Could not parse directory name: {dirname}", file=sys.stderr)
    return None


def parse_directory_name_hpccg(dirname: str) -> Optional[Dict[str, str]]:
    """Parse parameter encoding for hpccg directories."""

    dirname = dirname.rstrip('/')
    pattern = (
        r'^(.+?)_imm(true|false)_ppn(\d+)_ntasks(\d+)' \
        r'_tgenabled([01])_lower(\w+)_upper(\w+)_affflex([01])$'
    )
    match = re.match(pattern, dirname)
    if match:
        return {
            'prefix': match.group(1),
            'imm': match.group(2),
            'ppn': match.group(3),
            'ntasks': match.group(4),
            'tgenabled': match.group(5),
            'lower': match.group(6),
            'upper': match.group(7),
            'affflex': match.group(8),
        }
    print(f"Warning: Could not parse directory name: {dirname}", file=sys.stderr)
    return None


def parse_directory_name_matmul(dirname: str) -> Optional[Dict[str, str]]:
    """Parse parameter encoding for matmul directories."""

    dirname = dirname.rstrip('/')
    pattern = (
        r'^(.+?)_imm(true|false)_ppn(\d+)_nsize(\d+)_ts(\d+)'
        r'_tgenabled([01])_lower(\w+)_upper(\w+)_affflex([01])$'
    )
    match = re.match(pattern, dirname)
    if match:
        return {
            'prefix': match.group(1),
            'imm': match.group(2),
            'ppn': match.group(3),
            'nsize': match.group(4),
            'ts': match.group(5),
            'tgenabled': match.group(6),
            'lower': match.group(7),
            'upper': match.group(8),
            'affflex': match.group(9),
        }

    print(f"Warning: Could not parse directory name: {dirname}", file=sys.stderr)
    return None


def parse_directory(dirpath: str, parse_outfile: Callable[[str], Tuple[Optional[float], Optional[float]]]) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], int]:
    """Collect averages for every .out* file in a directory."""

    out_files = glob.glob(os.path.join(dirpath, '*.out*'))
    if not out_files:
        print(f"Warning: No .out files found in {dirpath}", file=sys.stderr)
        return (None, None, None, None, 0)

    times: List[float] = []
    perfs: List[float] = []
    for out_file in out_files:
        time, perf = parse_outfile(out_file)
        if time is not None:
            times.append(time)
        if perf is not None:
            perfs.append(perf)

    if not times and not perfs:
        print(f"Warning: No valid data found in {dirpath}", file=sys.stderr)
        return (None, None, None, None, 0)

    avg_time = sum(times) / len(times) if times else None
    avg_perf = sum(perfs) / len(perfs) if perfs else None
    num_reps = len(times) if times else len(perfs)

    if len(perfs) > 1 and avg_perf is not None:
        perf_variance = sum((perf - avg_perf) ** 2 for perf in perfs) / (len(perfs) - 1)
        std_dev_perf_pct = ((perf_variance ** 0.5) / avg_perf) * 100 if avg_perf != 0 else 0.0
    elif perfs:
        std_dev_perf_pct = 0.0
    else:
        std_dev_perf_pct = None

    if len(times) > 1 and avg_time is not None:
        time_variance = sum((value - avg_time) ** 2 for value in times) / (len(times) - 1)
        std_dev_time_pct = ((time_variance ** 0.5) / avg_time) * 100 if avg_time != 0 else 0.0
    elif times:
        std_dev_time_pct = 0.0
    else:
        std_dev_time_pct = None

    return (avg_time, avg_perf, std_dev_perf_pct, std_dev_time_pct, num_reps)


def parse_directory_all_data(dirpath: str, parse_outfile: Callable[[str], Tuple[Optional[float], Optional[float]]]) -> List[Tuple[str, float, float]]:
    """Collect all individual data points from .out* files in a directory."""

    out_files = glob.glob(os.path.join(dirpath, '*.out*'))
    if not out_files:
        print(f"Warning: No .out files found in {dirpath}", file=sys.stderr)
        return []

    all_data: List[Tuple[str, float, float]] = []
    for out_file in out_files:
        time, perf = parse_outfile(out_file)
        if time is None and perf is None:
            continue
        filename = os.path.basename(out_file)
        all_data.append((filename, time if time is not None else float('nan'), perf if perf is not None else float('nan')))

    if not all_data:
        print(f"Warning: No valid data found in {dirpath}", file=sys.stderr)

    return all_data


def find_directories(prefix: str) -> List[str]:
    """Discover directories that match a prefix path."""

    pattern = f"{prefix}*/"
    dirs = glob.glob(pattern)
    return sorted(dir_path for dir_path in dirs if os.path.isdir(dir_path))


def combination_label_cholesky(row: pd.Series) -> str:
    return f"{row['imm']}+{row['lower']}+{row['upper']}+{row['tgenabled']}tg"


def combination_label_hpccg(row: pd.Series) -> str:
    return f"{row['imm']}+{row['ppn']}ppn+{row['lower']}+{row['upper']}+{row['tgenabled']}tg"


def combination_label_matmul(row: pd.Series) -> str:
    return f"{row['imm']}+{row['ppn']}ppn+{row['lower']}+{row['upper']}+{row['tgenabled']}tg"


BENCHMARK_SPECS: Dict[str, BenchmarkSpec] = {
    'cholesky': BenchmarkSpec(
        name='cholesky',
        parse_dirname=parse_directory_name_cholesky,
        parse_outfile=parse_out_file_cholesky,
        numeric_casts={'ppn': int, 'n': int, 'ts': int, 'tgenabled': int, 'affflex': int},
        size_keys=('n', 'nsize'),
        line_mode='per_size',
        line_x_keys=('ts',),
        bar_group_keys=('n', 'ts'),
        combination_label=combination_label_cholesky,
        ts_filter_key='ts',
    ),
    'hpccg': BenchmarkSpec(
        name='hpccg',
        parse_dirname=parse_directory_name_hpccg,
        parse_outfile=parse_out_file_hpccg,
        numeric_casts={'ppn': int, 'ntasks': int, 'tgenabled': int, 'affflex': int},
        size_keys=('n', 'nsize'),
        line_mode='global',
        line_x_keys=('ntasks',),
        bar_group_keys=('ntasks',),
        combination_label=combination_label_hpccg,
    ),
    'matmul': BenchmarkSpec(
        name='matmul',
        parse_dirname=parse_directory_name_matmul,
        parse_outfile=parse_out_file_matmul,
        numeric_casts={'ppn': int, 'nsize': int, 'ts': int, 'tgenabled': int, 'affflex': int},
        size_keys=('nsize', 'n'),
        line_mode='per_size',
        line_x_keys=('ts',),
        bar_group_keys=('nsize', 'ts'),
        combination_label=combination_label_matmul,
        ts_filter_key='ts',
    ),
}


def apply_common_filters(df: pd.DataFrame, ignore_immtrue: bool) -> pd.DataFrame:
    """Apply filters shared across benchmarks."""

    filtered = df.copy()
    if ignore_immtrue and 'imm' in filtered.columns:
        filtered = filtered[filtered['imm'].astype(str).str.lower() == 'false']
        if filtered.empty:
            print('Warning: No data remaining after filtering imm=true for plots.', file=sys.stderr)
            return filtered

    if {'tgenabled', 'lower'} <= set(filtered.columns):
        filtered = filtered[(filtered['tgenabled'] == 1) | ((filtered['tgenabled'] == 0) & (filtered['lower'] == 'node'))]

    return filtered


def build_style_maps(df: pd.DataFrame) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Assign colors/markers for each combination string."""

    unique_combinations = sorted(df['combination'].unique())
    colors = plt.cm.tab10(range(max(len(unique_combinations), 1)))

    combination_color_map: Dict[str, str] = {}
    if 'lower' in df.columns:
        lower_lookup = df.drop_duplicates('combination').set_index('combination')['lower'].to_dict()
        unique_lower = sorted(df['lower'].unique())
        lower_colors = {lower: colors[idx % len(colors)] for idx, lower in enumerate(unique_lower)}
        for idx, comb in enumerate(unique_combinations):
            lower_value = lower_lookup.get(comb)
            combination_color_map[comb] = lower_colors.get(lower_value, colors[idx % len(colors)])
    else:
        combination_color_map = {comb: colors[idx % len(colors)] for idx, comb in enumerate(unique_combinations)}

    marker_map = {comb: MARKERS[idx % len(MARKERS)] for idx, comb in enumerate(unique_combinations)}
    return combination_color_map, marker_map


def ensure_numeric_columns(df: pd.DataFrame, spec: BenchmarkSpec) -> pd.DataFrame:
    """Cast numeric columns based on spec metadata."""

    casted = df.copy()
    for column, caster in spec.numeric_casts.items():
        if column in casted.columns:
            casted[column] = casted[column].astype(caster)
    for numeric in ('avg_time', 'avg_perf', 'std_dev_pct', 'std_dev_time_pct'):
        if numeric in casted.columns:
            casted[numeric] = casted[numeric].astype(float)
    return casted


def generate_line_plots(
    df: pd.DataFrame,
    spec: BenchmarkSpec,
    metric: PlotMetric,
    output_dir: str,
    prefix_name: str,
    machine: Optional[str],
    title_prefix: Optional[str] = None,
) -> None:
    if metric.column not in df.columns:
        print(f"Warning: Column {metric.column} missing for plotting. Skipping line plots.", file=sys.stderr)
        return

    combination_color_map, marker_map = build_style_maps(df)
    title_parts = []
    if title_prefix:
        title_parts.append(title_prefix)
    title_parts.append(prefix_name)
    if machine:
        title_parts.append(f"(machine={machine})")
    title_suffix = ' '.join(title_parts)
    
    # Extract PPN value if all rows have the same PPN (for filename suffix)
    ppn_suffix = ''
    if 'ppn' in df.columns and df['ppn'].nunique() == 1:
        ppn_value = df['ppn'].iloc[0]
        ppn_suffix = f'_ppn{ppn_value}'

    if spec.line_mode == 'per_size':
        size_key = spec.pick_size_key(df.columns)
        x_key = spec.pick_line_x_key(df.columns)
        if not size_key or not x_key:
            print('Warning: Missing size or x-axis key for line plots. Skipping line plots.', file=sys.stderr)
            return

        unique_sizes = sorted(df[size_key].unique())
        for size_value in unique_sizes:
            subset = df[df[size_key] == size_value]
            if subset.empty:
                continue
            fig, ax = plt.subplots(figsize=(12, 8))
            for combination in sorted(df['combination'].unique()):
                series = subset[subset['combination'] == combination].sort_values(x_key)
                if series.empty:
                    continue
                marker = marker_map[combination]
                color = combination_color_map[combination]
                x_values = series[x_key]
                y_values = series[metric.column]
                if marker in UNFILLED_MARKERS:
                    ax.plot(
                        x_values,
                        y_values,
                        marker=marker,
                        color=color,
                        markersize=8,
                        linewidth=2,
                        alpha=0.7,
                        label=combination,
                    )
                else:
                    ax.plot(
                        x_values,
                        y_values,
                        marker=marker,
                        color=color,
                        markersize=8,
                        linewidth=2,
                        alpha=0.7,
                        label=combination,
                        markeredgecolor='black',
                        markeredgewidth=0.5,
                    )

            ax.set_xlabel(f'{x_key}', fontsize=12)
            ax.set_ylabel(metric.label, fontsize=12)
            ax.set_title(f'{metric.title_label} for {size_key}={size_value} ({title_suffix})', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_xticks(sorted(subset[x_key].unique()))
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
            plt.tight_layout()
            filename = os.path.join(output_dir, f'{metric.filename_token}_{size_key}{size_value}{ppn_suffix}.png')
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"Generated plot: {filename}", file=sys.stderr)
        return

    if spec.line_mode == 'global':
        x_key = spec.pick_line_x_key(df.columns)
        if not x_key:
            print('Warning: Missing x-axis key for global line plot. Skipping.', file=sys.stderr)
            return
        fig, ax = plt.subplots(figsize=(14, 8))
        for combination in sorted(df['combination'].unique()):
            series = df[df['combination'] == combination].sort_values(x_key)
            if series.empty:
                continue
            marker = marker_map[combination]
            color = combination_color_map[combination]
            if marker in UNFILLED_MARKERS:
                ax.plot(
                    series[x_key],
                    series[metric.column],
                    marker=marker,
                    color=color,
                    markersize=8,
                    linewidth=2,
                    alpha=0.7,
                    label=combination,
                )
            else:
                ax.plot(
                    series[x_key],
                    series[metric.column],
                    marker=marker,
                    color=color,
                    markersize=8,
                    linewidth=2,
                    alpha=0.7,
                    label=combination,
                    markeredgecolor='black',
                    markeredgewidth=0.5,
                )

        ax.set_xlabel(x_key, fontsize=12)
        ax.set_ylabel(metric.label, fontsize=12)
        ax.set_title(f'{metric.title_label} vs {x_key} ({title_suffix})', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xticks(sorted(df[x_key].unique()))
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        plt.tight_layout()
        filename = os.path.join(output_dir, f'{metric.filename_token}_vs_{x_key}{ppn_suffix}.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"Generated plot: {filename}", file=sys.stderr)


def generate_bar_plots(
    df: pd.DataFrame,
    spec: BenchmarkSpec,
    metric: PlotMetric,
    output_dir: str,
    prefix_name: str,
    machine: Optional[str],
    title_prefix: Optional[str] = None,
) -> None:
    if metric.column not in df.columns:
        print(f"Warning: Column {metric.column} missing for bar plots. Skipping.", file=sys.stderr)
        return

    combination_color_map, _ = build_style_maps(df)
    title_parts = []
    if title_prefix:
        title_parts.append(title_prefix)
    title_parts.append(prefix_name)
    if machine:
        title_parts.append(f"(machine={machine})")
    title_suffix = ' '.join(title_parts)
    
    # Extract PPN value if all rows have the same PPN (for filename suffix)
    ppn_suffix = ''
    if 'ppn' in df.columns and df['ppn'].nunique() == 1:
        ppn_value = df['ppn'].iloc[0]
        ppn_suffix = f'_ppn{ppn_value}'
    
    group_keys = spec.bar_group_keys
    if not group_keys:
        return

    grouped = df.groupby(list(group_keys))
    for key_tuple, subset in grouped:
        if subset.empty:
            continue
        if not isinstance(key_tuple, tuple):
            key_tuple = (key_tuple,)
        labels = ', '.join(f"{name}={value}" for name, value in zip(group_keys, key_tuple))
        fig, ax = plt.subplots(figsize=(12, 8))
        subset = subset.sort_values('combination')
        std_pct_column = metric.std_dev_pct_column if metric.std_dev_pct_column in subset.columns else None
        if std_pct_column:
            std_pct_series = subset[std_pct_column].fillna(0.0)
        else:
            std_pct_series = pd.Series(0.0, index=subset.index)
        std_devs = (std_pct_series / 100.0) * subset[metric.column]
        x_pos = range(len(subset))
        bars = ax.bar(
            x_pos,
            subset[metric.column],
            yerr=std_devs,
            color=[combination_color_map[comb] for comb in subset['combination']],
            alpha=0.7,
            edgecolor='black',
            linewidth=0.5,
            capsize=5,
            error_kw={'elinewidth': 1, 'ecolor': 'black'},
        )
        for bar, metric_value, std in zip(bars, subset[metric.column], std_devs):
            height = bar.get_height() + std
            ax.text(bar.get_x() + bar.get_width() / 2.0, height, f'{metric_value:.2f}', ha='center', va='bottom', fontsize=8)

        ax.set_xlabel('Configuration', fontsize=12)
        ax.set_ylabel(metric.label, fontsize=12)
        ax.set_title(f'{metric.title_label} for {labels} ({title_suffix})', fontsize=14, fontweight='bold')
        ax.set_xticks(list(x_pos))
        ax.set_xticklabels(subset['combination'], rotation=45, ha='right', fontsize=8)
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        plt.tight_layout()
        filename = os.path.join(
            output_dir,
            f"{metric.filename_token}_barplot_{'_'.join(f'{name}{value}' for name, value in zip(group_keys, key_tuple))}{ppn_suffix}.png",
        )
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"Generated bar plot: {filename}", file=sys.stderr)


def write_stdout_csv(results: List[Dict[str, object]]) -> None:
    ordered_columns = [
        'prefix', 'imm', 'ppn', 'n', 'nsize', 'ts', 'ntasks', 'tgenabled', 'lower', 'upper', 'affflex',
        'avg_time', 'avg_perf', 'std_dev_pct', 'std_dev_time_pct', 'num_reps',
    ]
    fieldnames = [column for column in ordered_columns if any(column in row for row in results)]
    writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
    writer.writeheader()
    for row in results:
        writer.writerow({key: row.get(key) for key in fieldnames})


def write_all_data_csv(all_data_results: List[Dict[str, object]], output_file: str) -> None:
    """Write all individual data points to a CSV file."""
    if not all_data_results:
        print(f"Warning: No data to write to {output_file}", file=sys.stderr)
        return
    
    ordered_columns = [
        'prefix', 'imm', 'ppn', 'n', 'nsize', 'ts', 'ntasks', 'tgenabled', 'lower', 'upper', 'affflex',
        'filename', 'time', 'perf',
    ]
    fieldnames = [column for column in ordered_columns if any(column in row for row in all_data_results)]
    
    with open(output_file, 'w', encoding='utf-8', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_data_results:
            writer.writerow({key: row.get(key) for key in fieldnames})
    
    print(f"Saved all data CSV: {output_file}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Parse benchmark experiment directories and generate CSV output or plots.'
    )
    parser.add_argument('--benchmark', required=True, choices=sorted(BENCHMARK_SPECS.keys()), help='Benchmark name (cholesky, hpccg, or matmul).')
    parser.add_argument('--plot', action='store_true', help='Generate plots (and CSV file) instead of streaming CSV to stdout.')
    parser.add_argument('--plot-on', choices=('time', 'perf'), default='time', help='Select y-axis metric for plots (time or perf). Defaults to time.')
    parser.add_argument('--ignore-immtrue', action='store_true', help='Exclude imm=true configurations from plots.')
    parser.add_argument('--machine', type=str, help='Machine name to include in output directory and plot titles.')
    parser.add_argument('--title-prefix', type=str, help='Prefix to add to plot titles.')
    parser.add_argument('--separate-ppn', action='store_true', help='Separate different PPN values into different plots.')
    parser.add_argument('--prefix-list', nargs='+', dest='prefix_list', help='Additional prefixes to aggregate (compatibility helper).')
    parser.add_argument('prefixes', nargs='*', help='One or more prefix strings (relative to out/) to parse.')
    parser.add_argument('--ts', type=str, metavar='TS', help='Comma-separated tile sizes (only used by benchmarks with a ts parameter).')
    args = parser.parse_args()

    spec = BENCHMARK_SPECS[args.benchmark]
    plot_time = args.plot_on == 'time'
    metric = PlotMetric(
        column='avg_time' if plot_time else 'avg_perf',
        label='Time (s)' if plot_time else 'Performance (GFlops)',
        title_label='Time' if plot_time else 'Performance',
        filename_token='time' if plot_time else 'performance',
        std_dev_pct_column='std_dev_time_pct' if plot_time else 'std_dev_pct',
    )

    prefixes: List[str] = []
    prefixes.extend(args.prefixes or [])
    prefixes.extend(args.prefix_list or [])
    if not prefixes:
        parser.error('At least one prefix (positional argument or --prefix-list) is required.')

    # Deduplicate while preserving order
    seen = set()
    unique_prefixes: List[str] = []
    for prefix in prefixes:
        if prefix not in seen:
            seen.add(prefix)
            unique_prefixes.append(prefix)
    prefix_name = ','.join(unique_prefixes)

    directories: List[str] = []
    directory_prefix_map: Dict[str, str] = {}
    for prefix in unique_prefixes:
        out_prefix = os.path.join('out', prefix)
        dirs = find_directories(out_prefix)
        for dir_path in dirs:
            directories.append(dir_path)
            directory_prefix_map.setdefault(dir_path, prefix)

    directories = sorted(set(directories))
    print(f"Found directories: {directories}", file=sys.stderr)

    if not directories:
        print(f"Error: No directories found with prefix(es) {unique_prefixes}", file=sys.stderr)
        sys.exit(1)

    results: List[Dict[str, object]] = []
    all_data_results: List[Dict[str, object]] = []
    
    for dirpath in directories:
        dirname = os.path.basename(dirpath.rstrip('/'))
        params = spec.parse_dirname(dirname)
        if params is None:
            print(f"Skipping directory: {dirpath}", file=sys.stderr)
            continue

        avg_time, avg_perf, std_dev_pct, std_dev_time_pct, num_reps = parse_directory(dirpath, spec.parse_outfile)
        if avg_time is None and avg_perf is None:
            print(f"Skipping directory (no valid data): {dirpath}", file=sys.stderr)
            continue

        params['prefix'] = directory_prefix_map.get(dirpath, prefix_name)
        result = {
            **params,
            'avg_time': avg_time,
            'avg_perf': avg_perf,
            'std_dev_pct': std_dev_pct,
            'std_dev_time_pct': std_dev_time_pct,
            'num_reps': num_reps,
        }
        results.append(result)
        
        # Collect all individual data points
        all_data = parse_directory_all_data(dirpath, spec.parse_outfile)
        for filename, time, perf in all_data:
            per_dir_params = dict(params)
            per_dir_params['prefix'] = directory_prefix_map.get(dirpath, prefix_name)
            all_data_result = {
                **per_dir_params,
                'filename': filename,
                'time': time,
                'perf': perf,
            }
            all_data_results.append(all_data_result)

    if not results:
        print('Error: No valid experiments found', file=sys.stderr)
        sys.exit(1)

    if not args.plot:
        write_stdout_csv(results)
        print(f"\nSuccessfully processed {len(results)} experiments", file=sys.stderr)
        return

    summary_name = prefix_name.replace(',', '_') or 'summary'
    output_dir = f"summary_{summary_name}"
    if args.machine and args.machine.strip():
        output_dir = f"summary_{args.machine}_{summary_name}"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Created directory: {output_dir}", file=sys.stderr)

    df = pd.DataFrame(results)
    df = ensure_numeric_columns(df, spec)

    if args.ts:
        if not spec.ts_filter_key:
            print('Warning: --ts specified but benchmark has no ts parameter. Ignoring filter.', file=sys.stderr)
        else:
            try:
                ts_values = [int(value.strip()) for value in args.ts.split(',')]
            except ValueError as exc:
                print('Error: Invalid tile size format. Use comma-separated integers, e.g. --ts 192,256.', file=sys.stderr)
                raise SystemExit(1) from exc
            df = df[df[spec.ts_filter_key].isin(ts_values)]
            if df.empty:
                print(f"Error: No data found for ts values {ts_values}", file=sys.stderr)
                sys.exit(1)

    csv_filename = os.path.join(output_dir, f"summary_{summary_name}.csv")
    df.to_csv(csv_filename, index=False)
    print(f"Saved CSV: {csv_filename}", file=sys.stderr)

    # Save all individual data points to a separate CSV
    all_data_csv_filename = os.path.join(output_dir, f"all_data_{summary_name}.csv")
    write_all_data_csv(all_data_results, all_data_csv_filename)

    df_for_plots = apply_common_filters(df, args.ignore_immtrue)
    if df_for_plots.empty:
        print('Warning: No data available after filtering for plots.', file=sys.stderr)
        sys.exit(1)

    df_for_plots['combination'] = df_for_plots.apply(spec.combination_label, axis=1)

    # Handle separate-ppn mode: generate plots for each PPN value separately
    if args.separate_ppn and 'ppn' in df_for_plots.columns:
        unique_ppn_values = sorted(df_for_plots['ppn'].unique())
        for ppn_value in unique_ppn_values:
            ppn_df = df_for_plots[df_for_plots['ppn'] == ppn_value].copy()
            if ppn_df.empty:
                continue
            ppn_title_prefix = f"PPN={ppn_value}"
            if args.title_prefix:
                ppn_title_prefix = f"{args.title_prefix} {ppn_title_prefix}"
            generate_line_plots(
                ppn_df,
                spec,
                metric,
                output_dir,
                prefix_name,
                args.machine.strip() if args.machine else None,
                ppn_title_prefix,
            )
            generate_bar_plots(
                ppn_df,
                spec,
                metric,
                output_dir,
                prefix_name,
                args.machine.strip() if args.machine else None,
                ppn_title_prefix,
            )
    else:
        generate_line_plots(
            df_for_plots,
            spec,
            metric,
            output_dir,
            prefix_name,
            args.machine.strip() if args.machine else None,
            args.title_prefix,
        )
        generate_bar_plots(
            df_for_plots,
            spec,
            metric,
            output_dir,
            prefix_name,
            args.machine.strip() if args.machine else None,
            args.title_prefix,
        )

    print(f"\nSuccessfully processed {len(results)} experiments", file=sys.stderr)
    print(f"Results saved in: {output_dir}", file=sys.stderr)


if __name__ == '__main__':
    main()
