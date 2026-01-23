import io
import time
import pandas as pd
import random
from scapy.all import rdpcap, wrpcap, Ether, IP, TCP, UDP, Raw, conf, Padding
import dpkt
from dpkt.udp import UDP_HDR_LEN
from dpkt.ethernet import ETH_HDR_LEN, Ethernet
import numpy as np
import hashlib

from flowgeneration.data.bayesian_network_dataloader import is_client
import flowgeneration.generation.net_ssm.config as NETSSM_CONFIG



def _packet_fingerprint(pkt):
    """Hash packet bytes to detect capture-level duplicates."""
    try:
        raw = bytes(pkt)
    except Exception:
        raw = bytes(pkt.original)
    return hashlib.md5(raw).hexdigest()


def _detect_capture_duplication(fingerprints, timestamps, time_threshold=50e-6):
    """
    Returns True if the PCAP contains capture-level duplication.
    Conditions:
      1) Packets come in pairs with identical fingerprints
      2) Timestamp difference of each pair < time_threshold
      3) At least 80–95% of packets follow this pattern
    """
    if len(fingerprints) < 4:
        return False  # too small to decide

    pair_count = 0
    total_pairs = len(fingerprints) // 2

    for i in range(0, len(fingerprints) - 1, 2):
        if (
            fingerprints[i] == fingerprints[i + 1]
            and abs(timestamps[i] - timestamps[i + 1]) < time_threshold
        ):
            pair_count += 1

    ratio = pair_count / total_pairs
    return ratio > 0.9  # 90% threshold to avoid false positives


def _remove_capture_duplicates(packets):
    timestamps = np.array([pkt.time for pkt in packets])
    fingerprints = [_packet_fingerprint(pkt) for pkt in packets]

    # Decide if this PCAP has capture-level duplication
    is_duplicated = _detect_capture_duplication(fingerprints, timestamps)

    if not is_duplicated:
        return packets  # unchanged

    # Remove every second packet of each duplicate pair
    cleaned = [packets[i] for i in range(0, len(packets), 2)]
    return cleaned


def _scapy_protocols(pkt):
    layers = []
    current = pkt
    while True:
        layers.append(current.name.lower())
        if not hasattr(current, "payload") or current.payload is None:
            break
        current = current.payload
        if current.name == "NoPayload":
            break
    return ":".join(layers)

def pcap_tcp_extract_infos(pcap_path: str) -> dict:
    packets = rdpcap(pcap_path)

    infos = {
        "eth.src": None,
        "eth.dst": None,
        "ip.src": None,
        "ip.dst": None,
        "ip.ttl": None,
        "tcp.srcport": None,
        "tcp.dstport": None,
    }

    first_packet = packets[0]
    if Ether in first_packet:
        infos["eth.src"] = first_packet[Ether].src
        infos["eth.dst"] = first_packet[Ether].dst
    else:
        raise ValueError("No Ethernet layer found in the first packet.")

    if IP in first_packet:
        infos["ip.src"] = first_packet[IP].src
        infos["ip.dst"] = first_packet[IP].dst
        infos["ip.ttl"] = first_packet[IP].ttl
    else:
        raise ValueError("No IP layer found in the first packet.")

    if TCP in first_packet:
        infos["tcp.srcport"] = first_packet[TCP].sport
        infos["tcp.dstport"] = first_packet[TCP].dport
    else:
        raise ValueError("No TCP layer found in the first packet.")

    return infos


def pcap_to_df(
    pcap: str | bytes, filter_duplicates: bool = False
) -> pd.DataFrame:  # TODO: Filter duplicates
    """
    pcap
    """
    if type(pcap) is str:
        packets = rdpcap(pcap)
    elif type(pcap) is bytes:
        packets = rdpcap(io.BytesIO(pcap))
    else:
        raise TypeError(f"Type {type(pcap)} is not supported.")

    if filter_duplicates:
        packets = _remove_capture_duplicates(packets)

    data = []
    for pkt in packets:
        # Initialize packet data with default None values
        row = {
            "frame.time_epoch": getattr(pkt, "time", None),
            "frame.len": len(pkt),
            "frame.cap_len": len(pkt),
            "frame.protocols": _scapy_protocols(pkt),
            "eth.src": None,
            "eth.dst": None,
            "ip.src": None,
            "ip.dst": None,
            "ip.proto": None,
            "tcp.srcport": None,
            "tcp.dstport": None,
            "tcp.flags": None,
            "tcp.len": None,
            "udp.srcport": None,
            "udp.dstport": None,
            "udp.length": None,
        }

        # Ethernet
        if Ether in pkt:
            row["eth.src"] = pkt[Ether].src
            row["eth.dst"] = pkt[Ether].dst

        # IP
        if IP in pkt:
            row["ip.src"] = pkt[IP].src
            row["ip.dst"] = pkt[IP].dst
            row["ip.proto"] = pkt[IP].proto

        # TCP
        if TCP in pkt:
            row["tcp.srcport"] = pkt[TCP].sport
            row["tcp.dstport"] = pkt[TCP].dport
            row["tcp.len"] = len(pkt[TCP].payload) - (len(pkt[Padding]) if Padding in pkt else 0)

            row["tcp.flags"] = f"0x{int(pkt[TCP].flags):04x}"

        # UDP
        if UDP in pkt:
            row["udp.srcport"] = pkt[UDP].sport
            row["udp.dstport"] = pkt[UDP].dport
            row["udp.length"] = pkt[UDP].len  - (len(pkt[Padding]) if Padding in pkt else 0)

        data.append(row)

    df = pd.DataFrame(data)
    return df.astype(str)


def extract_headers_from_pcap(pcap_path, max_header_len=94):
    packets = []
    with open(pcap_path, "rb") as f:
        pcap = dpkt.pcap.Reader(f)
        for _, buf in pcap:
            try:
                eth = dpkt.ethernet.Ethernet(buf)
            except Exception:
                continue
            ip = eth.data
            if not isinstance(ip, dpkt.ip.IP):
                continue

            ip_header_len = ip.hl * 4  # 32-bit words

            transport = ip.data

            transport_header_len = 0
            if isinstance(transport, dpkt.tcp.TCP):
                transport_header_len = transport.off * 4  # 32-bit words
            elif isinstance(transport, dpkt.udp.UDP):
                transport_header_len = UDP_HDR_LEN
            else:
                continue

            total_len = ETH_HDR_LEN + ip_header_len + transport_header_len
            if total_len > max_header_len:
                total_len = max_header_len

            header_bytes = buf[:total_len]

            # Convert to list of ints in [0, 255]
            header_vals = list(header_bytes)
            packets.append(header_vals)
    return packets


def pcap_to_tokens(pcap_path: str, label: str, max_header_len=94, add_end_token=True):
    packets = extract_headers_from_pcap(
        pcap_path=pcap_path, max_header_len=max_header_len
    )

    label_token = f"<|{label}|>"
    packet_separation_token = NETSSM_CONFIG.PKT_TOKEN

    result_tokens = [label_token]

    for packet in packets:
        result_tokens.extend([str(x) for x in packet])
        result_tokens.append(packet_separation_token)

    if add_end_token:
        result_tokens.append(NETSSM_CONFIG.END_TOKEN)

    return result_tokens


def tokens_to_pcap(tokens, add_padding=True) -> bytes:
    """
    Convert a list of tokens back into a PCAP file, padding payloads with zeros
    so Wireshark won’t complain about truncated packets.
    """
    packet_sep_token = NETSSM_CONFIG.PKT_TOKEN
    packets = []

    # Parse tokens
    current_packet = []
    for tok in tokens:
        if tok is None or (
            tok.startswith("<|") and tok.endswith("|>") and tok != packet_sep_token
        ):
            continue
        elif tok == packet_sep_token:
            if current_packet:
                try:
                    pkt_bytes = bytes([int(x) for x in current_packet if x.isdigit()])
                    if len(pkt_bytes) >= 14:  # minimum Ethernet header
                        packets.append(pkt_bytes)
                except ValueError:
                    pass
            current_packet = []
        else:
            if tok.isdigit():
                current_packet.append(tok)
    if current_packet:
        packets.append(bytes([int(x) for x in current_packet]))

    # Write packets
    buf = io.BytesIO()
    writer = dpkt.pcap.Writer(buf)
    ts = time.time()

    for i, pkt_data in enumerate(packets):
        try:
            if len(pkt_data) < 14:
                print(
                    f"Skipping short in packet {i+1}/{len(packets)} ({len(pkt_data)} bytes): {pkt_data[:20]}."
                )
                continue

            eth = Ethernet(pkt_data)
            ip = eth.data

            # If IP packet and it's truncated
            if add_padding and isinstance(ip, dpkt.ip.IP):
                ip_bytes = bytes(ip)
                expected_len = ip.len
                actual_len = len(ip_bytes)
                if actual_len < expected_len:
                    # Pad missing payload bytes with zeros
                    padding_len = expected_len - actual_len
                    ip.data = bytes(ip.data) + b"\x00" * padding_len
                    # Rebuild Ethernet frame
                    eth.data = ip
                    pkt_data = bytes(eth)
            writer.writepkt(pkt_data, ts)
            ts += 0.000001  # TODO: Replace, when model can generate time features.
        except Exception as e:
            print(f"Skipping invalid packet: {e}")

    buf.seek(0)
    result = buf.read()

    writer.close()

    return result


def tokens_to_csv(tokens):
    pcap_bytes = tokens_to_pcap(tokens=tokens, add_padding=True)

    df = pcap_to_df(pcap_bytes)

    return df


### Plan
# Gegeben:
# - Dataframe mit folgenden Attributen
#   - Is Client: Kommt Packet von client oder server
#   - package length: Packet Länge eines einzelnen Packetes
#   - time diff (optional): Zeitdifference zum vorherigen Packet
#   - TCP / UDP
#   - TCP Flags (falls tcp)
# Was fehlt:
# - Time diff (evtl.): Falls fehlt, immer um festen Betrag erhöhen
# - Startzeitpunkt: 0 oder als parameter
# - Ip Adressen: Standard IP Adressen (erstmal hardcoden) oder als parameter
# - Max Adressen: Hardcoden oder als parameter
# - Ports: Hardcoen oder als parameter
# - TCP Spezifisch
#   - Ack / Seq Nummern: Random Werte Anfange und algorithmisch erhöhen
#   - Window Size: Festwert
# Algorithmus:
# - Df checken, ob valide
# - Packet für Packet erstellen
# - Zu einem Flow zusammenfügen


# return df[['frame.time_epoch', 'frame.len', 'is_client', 'tcp.flags', 'flow_label', 'is_tcp']]
def df_to_pcap(
    df,
    output_file="output.pcap",
    client_ip="11.11.1.1",
    server_ip="22.22.2.2",
    client_port=12345,
    server_port=1000,
    client_mac="00:11:22:33:44:55",
    server_mac="66:77:88:99:AA:BB",
    ttl=64,
    start_time=0.0,
    default_time_step=0.001,
):

    # Detect protocol globally
    if "is_tcp" in df.columns:
        tcp = bool(df["is_tcp"].iloc[0])
    else:
        # Check for tcp flags. If they exist, check if the first one is not NaN, -1
        if (
            "tcp.flags" in df.columns
            and not pd.isna(df["tcp.flags"].iloc[0])
            and int(df["tcp.flags"].iloc[0], base=16) != -1
        ):
            tcp = True
        else:
            tcp = False

    # Validate protocol for all rows
    if "is_tcp" in df.columns:
        if not df["is_tcp"].eq(tcp).all():
            raise ValueError("Not all packets share the same protocol")

    # Init TCP seq numbers if needed
    if tcp:
        tcp_state = TCPStateMachine()
    ip_id_state = IPIDStateMachine()

    packets = []
    current_time = start_time

    # Pre-calc header sizes
    ETHERNET_HEADER = 14
    IP_HEADER = 20
    TCP_HEADER = 20
    UDP_HEADER = 8

    for _, row in df.iterrows():

        # Direction
        if row["is_client"]:
            src_ip, dst_ip = client_ip, server_ip
            src_port, dst_port = client_port, server_port
            src_mac, dst_mac = client_mac, server_mac
            direction = "client"
        else:
            src_ip, dst_ip = server_ip, client_ip
            src_port, dst_port = server_port, client_port
            src_mac, dst_mac = server_mac, client_mac
            direction = "server"

        # Ethernet Layer
        eth = Ether(src=src_mac, dst=dst_mac)

        # Time
        if "time_diff" in df.columns and not pd.isna(row.get("time_diff")):
            current_time += float(row["time_diff"])

        elif "frame.time_epoch" in df.columns and not pd.isna(
            row.get("frame.time_epoch")
        ):
            current_time = float(row["frame.time_epoch"])

        else:
            current_time += default_time_step

        # Payload length
        if "payload_length" in df.columns:
            payload_len = int(row["payload_length"])
        elif "frame.len" in df.columns:
            frame_len = int(row["frame.len"])

            if tcp:
                header_len = ETHERNET_HEADER + IP_HEADER + TCP_HEADER
            else:
                header_len = ETHERNET_HEADER + IP_HEADER + UDP_HEADER

            payload_len = frame_len - header_len
        else:
            payload_len = 0

        if payload_len < 0:
            payload_len = 0
        payload = Raw(bytes([0] * payload_len))

        # IP Layer
        ip_id = ip_id_state.process_packet(direction=direction)
        ip = IP(src=src_ip, dst=dst_ip, ttl=ttl, id=ip_id)

        # Protocol (TCP / UDP)
        if tcp:
            flags = row.get("tcp.flags", "")  # Currentlz string (0x0012) => Convert?
            if flags is None or pd.isna(flags):
                flags_val = 0
            elif isinstance(flags, str):
                flags_val = int(flags, base=16)
            else:
                print(f"Warning: Unrecognized tcp.flags value: {flags}. Type: {type(flags)}")
                raise ValueError(f"Unrecognized tcp.flags value: {flags}")

            seq, ack, flags_val, tcp_otions = tcp_state.process_packet(
                direction=direction, payload_len=payload_len, flags=flags_val
            )

            tcp_layer = TCP(
                sport=src_port,
                dport=dst_port,
                flags=flags_val,
                seq=seq,
                ack=ack,
                options=tcp_otions,
                window=64240,
            )
            pkt = eth / ip / tcp_layer / payload
        else:
            udp_layer = UDP(sport=src_port, dport=dst_port)
            pkt = eth / ip / udp_layer / payload

        # Add timestamp
        pkt.time = current_time
        packets.append(pkt)

    wrpcap(output_file, packets)
    # print(f"PCAP saved as: {output_file}")

class IPIDStateMachine:
    """
    Minimal IPv4 Identification field simulator.
    """

    MAX16 = 2**16

    def __init__(self):
        # Initial IP IDs (randomized like real stacks)
        self.ip_id_next = {
            "client": random.randint(0, self.MAX16 - 1),
            "server": random.randint(0, self.MAX16 - 1),
        }

    def _wrap16(self, value):
        """Ensure a 16-bit IP ID."""
        return value % self.MAX16

    def process_packet(self, direction):
        """
        direction: "client" or "server"

        Returns:
          ip_id (int)
        """

        ip_id = self.ip_id_next[direction]

        # Increment for next packet
        self.ip_id_next[direction] = self._wrap16(ip_id + 1)

        return ip_id   

class TCPStateMachine:
    """
    Minimal TCP sequence/ack simulator for synthetic PCAP reconstruction.
    """

    MAX32 = 2**32

    def __init__(self):
        # Initial random sequence numbers (ISNs)
        self.seq_next = {
            "client": random.randint(0, 2**32 - 1),
            "server": random.randint(0, 2**32 - 1),
        }

        # ACKs start by acknowledging the peer ISN
        self.ack_next = {
            "client": self.seq_next["server"],  # what client will ACK
            "server": self.seq_next["client"],  # what server will ACK
        }

    def _wrap32(self, value):
        """Ensure a 32-bit TCP number."""
        return value % self.MAX32

    # -------------------------------------------------------------
    def decode_flags(self, flag_value):
        """Return dict for SYN/FIN flags from int flag."""
        return {
            "FIN": bool(flag_value & 0x01),
            "SYN": bool(flag_value & 0x02),
            "RST": bool(flag_value & 0x04),
            "PSH": bool(flag_value & 0x08),
            "ACK": bool(flag_value & 0x10),
            "URG": bool(flag_value & 0x20),
            "ECE": bool(flag_value & 0x40),
            "CWR": bool(flag_value & 0x80),
        }

    # -------------------------------------------------------------
    def process_packet(self, direction, payload_len, flags):
        """
        direction: "client" or "server"
        payload_len: integer
        flags: int or hex string (e.g. "0x0012")

        Returns:
          (seq, ack, flags_val, tcp_options)
        """

        # Parse flags
        if isinstance(flags, str):
            flags_val = int(flags, 16)
        else:
            flags_val = int(flags)

        flags_dict = self.decode_flags(flags_val)

        sender = direction
        receiver = "server" if direction == "client" else "client"

        # ---------------------------
        # Emit current SEQ/ACK
        # ---------------------------
        seq = self.seq_next[sender]
        ack = self.ack_next[sender]

        # ---------------------------
        # Advance sender SEQ
        # ---------------------------
        delta = payload_len
        tcp_options = []

        # SYN/FIN each consume +1 sequence space
        if flags_dict["SYN"]:
            delta += 1
        if flags_dict["FIN"]:
            delta += 1
        if flags_dict["SYN"] and not flags_dict["ACK"]:
            ack = 0  # Initial SYN has no ACK
            tcp_options = [
                ("MSS", 1460),
                ("NOP", None),
                ("WScale", 8),
                ("NOP", None),
                ("NOP", None),
                ("SAckOK", b""),
            ]
        if flags_dict["SYN"] and flags_dict["ACK"]:
            tcp_options = [
                ("MSS", 1460),
            ]

        self.seq_next[sender] = self._wrap32(self.seq_next[sender] + delta)

        # ---------------------------
        # After sender sends something,
        # the receiver will ACK the new next_seq
        # ---------------------------
        self.ack_next[receiver] = self.seq_next[sender]

        return seq, ack, flags_val, tcp_options

def is_client(df: pd.DataFrame, is_tcp: bool):
    result = True

    src_port = df.loc[0, "tcp.srcport"] if is_tcp else df.loc[0, "udp.srcport"]
    dst_port = df.loc[0, "tcp.dstport"] if is_tcp else df.loc[0, "udp.dstport"]

    if src_port != dst_port and src_port < dst_port:
        result = False

    if is_tcp:
        flags = df.loc[0, "tcp.flags"]
        if flags == "0x0002":
            # start of the handshake
            result = True
        elif flags == "0x0012":
            # response to the initial SYN
            result = False

    return result


def pcap_to_pcap(pcap_path: str, output_path: str, filter_duplicates: bool = False, remove_timestamps: bool = True):
    df = pcap_to_df(pcap_path, filter_duplicates=filter_duplicates)
    pcap_info = pcap_tcp_extract_infos(pcap_path)
    src_ip = pcap_info["ip.src"]
    dst_ip = pcap_info["ip.dst"]
    ttl = pcap_info["ip.ttl"]
    src_mac = pcap_info["eth.src"]
    dst_mac = pcap_info["eth.dst"]
    src_port = pcap_info["tcp.srcport"]
    dst_port = pcap_info["tcp.dstport"]

    fp_is_client = is_client(df, True)
    first_ip = df.iloc[0]["ip.src"]
    df["is_client"] = (
        df["ip.src"] == first_ip if fp_is_client else df["ip.src"] != first_ip
    )
    df["payload_length"] = df["tcp.len"]
    df["is_tcp"] = True

    if remove_timestamps:
        df = df.drop(columns=["frame.time_epoch"])
    
    df_to_pcap(
        df,
        output_file=output_path,
        client_ip=src_ip if fp_is_client else dst_ip,
        server_ip=dst_ip if fp_is_client else src_ip,
        client_mac=src_mac if fp_is_client else dst_mac,
        server_mac=dst_mac if fp_is_client else src_mac,
        client_port=src_port if fp_is_client else dst_port,
        server_port=dst_port if fp_is_client else src_port,
        ttl=ttl,
    )



def compare_dfs(df1, df2):
    message = ""

    cols = ['frame.time_epoch', 'frame.len', 'frame.cap_len',
         'eth.src', 'eth.dst', 'ip.src', 'ip.dst', 'ip.proto', 'tcp.srcport',
         'tcp.dstport', 'tcp.flags', 'tcp.len', 'udp.srcport', 'udp.dstport',
         'udp.length']

    # Replace NaN and None with a "None" string
    df1 = df1.fillna("None").replace({None: "None"})
    df2 = df2.fillna("None").replace({None: "None"})

    # dfs to string for comparison
    df1 = df1[cols].astype(str).reset_index(drop=True)
    df2 = df2[cols].astype(str).reset_index(drop=True)

    df1['frame.time_epoch'] = df1['frame.time_epoch'].astype(float).map(lambda x: f"{x:.6f}")
    df2['frame.time_epoch'] = df2['frame.time_epoch'].astype(float).map(lambda x: f"{x:.6f}")


    # Check shape
    if df1.shape != df2.shape:
        message = f"DataFrames have different shapes: df1={df1.shape}, df2={df2.shape}"
        return False, message

    
    mismatch = df1[cols] != df2[cols]
    matches = ~mismatch.any().any()
    if not matches:
        diff_indices = mismatch.stack()[mismatch.stack()].index
        for idx in diff_indices:
            col = idx[1]
            val1 = df1.at[idx[0], col]
            val2 = df2.at[idx[0], col]
            message += f"Mismatch at row {idx[0]}, column '{col}': df1='{val1}' vs df2='{val2}'\n"

    return matches, message

