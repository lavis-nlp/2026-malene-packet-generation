from typing import Optional
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch
import seaborn as sns

COLOR_CLIENT = 'blue'
COLOR_SERVER = 'red'
FIXED_YLIM = 10000  # Set a predefined range for consistency across plots

def visualize_flow_by_packet(csv_file: str, y_limit: Optional[int] = None, max_rows: Optional[int] = 100):
    max_rows = max_rows if max_rows else 100
    df = read_flow_csv(csv_file, max_rows)
    y_limit = y_limit if y_limit else 10000

    df['package_number'] = range(1, len(df) + 1)
    df['signed_size'] = df.apply(
        lambda row: row['frame.len'] if row['is_client'] else -row['frame.len'],
        axis=1
    )

    # Plot the chart
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = df['is_client'].map({True: COLOR_CLIENT, False: COLOR_SERVER})
    ax.bar(df['package_number'], df['signed_size'], color=colors)

    # Draw the x-axis line
    ax.axhline(0, color='black', linewidth=1)

    # Set labels and title
    ax.set_xlabel("Package Number")
    ax.set_ylabel("Package Size (Log Scale)")

    # Set logarithmic y-axis scale (using symmetric log)
    ax.set_yscale('symlog')

    # Only integer values on x-axis
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Set a fixed symmetric y-axis limit
    ax.set_ylim(-y_limit, y_limit)

    plt.grid(axis='y', linestyle='--', alpha=0.7)

    legend_elements = [
        Patch(facecolor=COLOR_CLIENT, label='Client'),
        Patch(facecolor=COLOR_SERVER, label='Server')
    ]
    ax.legend(handles=legend_elements, loc='upper right')

    return fig


def visualize_flow_by_packet_df(df):
    y_limit = 10000

    df['package_number'] = range(1, len(df) + 1)
    df['signed_size'] = df.apply(
        lambda row: row['frame.len'] if row['is_client'] else -row['frame.len'],
        axis=1
    )

    # Plot the chart
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = df['is_client'].map({1: COLOR_CLIENT, 0: COLOR_SERVER})
    ax.bar(df['package_number'], df['signed_size'], color=colors)

    # Draw the x-axis line
    ax.axhline(0, color='black', linewidth=1)

    # Set labels and title
    ax.set_xlabel("Package Number")
    ax.set_ylabel("Package Size (Log Scale)")

    # Set logarithmic y-axis scale (using symmetric log)
    ax.set_yscale('symlog')

    # Only integer values on x-axis
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Set a fixed symmetric y-axis limit
    ax.set_ylim(-y_limit, y_limit)

    plt.grid(axis='y', linestyle='--', alpha=0.7)

    legend_elements = [
        Patch(facecolor=COLOR_CLIENT, label='Client'),
        Patch(facecolor=COLOR_SERVER, label='Server')
    ]
    ax.legend(handles=legend_elements, loc='upper right')

    return fig


def visualize_flow_by_time(csv_file: str, time_range: Optional[float] = None, y_limit: Optional[int] = None, method: str = "vertical_lines"):
    df = read_flow_csv(csv_file)  # Assuming read_flow_csv function is available
    y_limit = y_limit if y_limit else 10000
    
    # Filter by time_range if provided
    if time_range is not None:
        df = df[df['relative_time'] <= time_range]
    
    df['signed_size'] = df.apply(
        lambda row: row['frame.len'] if row['is_client'] else -row['frame.len'],
        axis=1
    )
    
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = df['is_client'].map({True: COLOR_CLIENT, False: COLOR_SERVER})
    
    if method == "scatter":
        ax.scatter(df['relative_time'], df['signed_size'], c=colors, alpha=0.7, s=20)
    elif method == "vertical_lines":
        ax.vlines(df['relative_time'], 0, df['signed_size'], colors=colors)
    elif method == "histogram":
        sns.histplot(df, x="relative_time", bins=100, kde=True, ax=ax)
        ax.set_ylabel("Packet Count")  # Adjust y-axis label for heatmap
        ax.yaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    
    # Draw the x-axis line
    ax.axhline(0, color='black', linewidth=1)
    
    # Set labels and title
    ax.set_xlabel("Time (s)")

    if method != "histogram":
        ax.set_ylabel("Package Size (Log Scale)")
        ax.set_yscale('symlog')
        ax.set_ylim(-y_limit, y_limit)
    
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    
    legend_elements = [
        Patch(facecolor=COLOR_CLIENT, label='Client'),
        Patch(facecolor=COLOR_SERVER, label='Server')
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    return fig
    



# frame.number,frame.time_epoch,frame.len,frame.cap_len,eth.src,eth.dst,ip.src,ip.dst,ip.proto,tcp.srcport,tcp.dstport,tcp.flags,tcp.len,udp.srcport,udp.dstport,udp.length,frame.protocols
# ["frame.number", "frame.time_epoch", "frame.len", "frame.cap_len", "eth.src", "eth.dst", "ip.src", "ip.dst", "ip.proto", "tcp.srcport", "tcp.dstport", "tcp.flags", "tcp.len", "udp.srcport", "udp.dstport", "udp.length", "frame.protocols"]
def read_flow_csv(csv_file: str, max_rows: Optional[int] = None) -> pd.DataFrame:

    df = pd.read_csv(csv_file)
    if "frame.number" in df: # Skip for generated files
        df = df.sort_values(by=["frame.time_epoch", "frame.number"], ascending=[True, True])

    if max_rows:
        df = df.head(max_rows)
    
    if "ip.src" in df: # Skip for generated files
        client_ip = df["ip.src"][0]
        df['is_client'] = df['ip.src'] == client_ip
    else:
        df = df.astype({'is_client': 'bool'})

    # Normalize time to start from 0
    df['relative_time'] = df['frame.time_epoch'] - df['frame.time_epoch'].iloc[0]

    colums_order = ["frame.number", "is_client", "relative_time", "frame.time_epoch", "frame.len", "ip.src", "ip.dst", "ip.proto", "tcp.srcport", "tcp.dstport", "tcp.flags", "tcp.len", "udp.srcport", "udp.dstport", "udp.length", "frame.protocols", "frame.cap_len", "eth.src", "eth.dst"]
    df = df.reindex(columns=colums_order)
    return df

