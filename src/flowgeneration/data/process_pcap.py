import csv
import io
import subprocess
import sys
import hashlib
import os
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


def parse_pcap(filepath: str):
    cmd = [
        "tshark",
        "-T", "fields",
        "-e", "frame.time_epoch",
        "-e", "frame.len",
        "-e", "frame.cap_len",
        "-e", "eth.src",
        "-e", "eth.dst",
        "-e", "ip.src",
        "-e", "ip.dst",
        "-e", "ip.proto",
        "-e", "ip.id",
        "-e", "tcp.srcport",
        "-e", "tcp.dstport",
        "-e", "tcp.flags",
        "-e", "tcp.len",
        "-e", "tcp.seq",
        "-e", "udp.srcport",
        "-e", "udp.dstport",
        "-e", "udp.length",
        "-e", "frame.protocols",
        "-e", "vlan.etype",
        "-e", "_ws.malformed",
        "-E", "header=y",
        "-E", "separator=,",
        "-E", "quote=d",
        "-E", "occurrence=f",
        "-r", filepath,
    ]
    process = subprocess.run(cmd, capture_output=True)
    if process.returncode != 0:
        print(process.stdout.decode("ascii"))
        print(process.stderr.decode("ascii"), file=sys.stderr)
        raise RuntimeError(
            f'executing "{" ".join(cmd)}" returned with non-zero exit code: {process.returncode}, '
            f"stdout and stderr output is printed above"
        )

    result = process.stdout.decode("utf-8")
    csv_dict_reader = csv.DictReader(io.StringIO(result))
    rows, fieldnames = remove_duplicate_capture(csv_dict_reader, filename=filepath)

    new_filepath = filepath.removesuffix(".pcap") + ".csv"

    with open(new_filepath, "w", newline="") as csvfile:
        dict_writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        dict_writer.writeheader()
        dict_writer.writerows(rows)


def remove_duplicate_capture(dict_reader, time_threshold=0.0001, filename=""):
    rows = list(dict_reader)

    # Sort by timestamp
    rows.sort(key=lambda r: float(r.get("frame.time_epoch", "0") or "0"))

    seen = {}
    unique_rows = []
    duplicates = 0

    for row in rows:
        try:
            ts = float(row.get("frame.time_epoch", "0") or "0")
        except ValueError:
            ts = 0.0

        packet_hash = hash_packet_content(row)

        # Check for existing near-duplicate
        is_duplicate = False
        if packet_hash in seen:
            for prev_ts in seen[packet_hash]:
                if abs(ts - prev_ts) <= time_threshold:
                    is_duplicate = True
                    break

        if not is_duplicate:
            unique_rows.append(row)
            seen.setdefault(packet_hash, []).append(ts)
        else:
            duplicates += 1

    if duplicates >= len(rows)/2:
        # print(f"Removed {duplicates}/{len(rows)} duplicate packets from {filename}.")
        return unique_rows, dict_reader.fieldnames
    else:
        return rows, dict_reader.fieldnames

def hash_packet_content(row):
    fields_to_hash = [
        "ip.src", "ip.dst",
        "ip.id",
        "tcp.srcport", "tcp.dstport",
        "udp.srcport", "udp.dstport",
        "tcp.len", "udp.length",
        "tcp.seq",
        "frame.len",
    ]
    key = "|".join(str(row.get(f, "")).strip() for f in fields_to_hash)
    return hashlib.md5(key.encode("utf-8")).hexdigest()


def parse_dir_recursively(start_from: int = 0, parallel: bool = True):
    if len(sys.argv) != 2:
        print("Usage: python process_pcap.py <directory_path>")
        sys.exit(1)

    directory = sys.argv[1]

    print(f"Searching for PCAP files in directory: {directory}")
    pcap_files = [
        os.path.join(root, file)
        for root, _, files in os.walk(directory)
        for file in files
        if not file.startswith("._") and file.endswith(".pcap")
    ]
    pcap_files = pcap_files[start_from:]
    print("Filtered PCAP files:")

    max_workers = min(32, os.cpu_count())  # you can tune this
    print(f"Using {max_workers} threads for processing.")
    if parallel:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(parse_pcap, file): file for file in pcap_files}

            with tqdm(total=len(futures), desc="Processing PCAP files", unit="file") as pbar:
                for future in as_completed(futures):
                    file = futures[future]
                    try:
                        future.result()
                    except Exception as e:
                        print(f"Error processing {file}: {e}", file=sys.stderr)
                    pbar.update(1)
    else:
        for file in tqdm(pcap_files, desc="Processing PCAP files", unit="file"):
            try:
                parse_pcap(file)
            except Exception as e:
                print(f"Error processing {file}: {e}", file=sys.stderr)

def parse_file():
    if len(sys.argv) != 2:
        print("Usage: python process_pcap.py <path_to_pcap_file>")
        sys.exit(1)

    pcap_file = sys.argv[1]
    try:
        parse_pcap(pcap_file)
    except Exception as e:
        print(f"Error processing pcap file: {e}", file=sys.stderr)
        sys.exit(1)



if __name__ == "__main__":
    parse_dir_recursively(parallel=True)

