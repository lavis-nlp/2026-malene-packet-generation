from collections import Counter, defaultdict
from typing import List
import pandas as pd

# TODO: 
#   - Check if for loops can be replaced for efficency
#   - Check if it makes sense to normalize the attributes

ATTRIBUTE_NAMES_FLOW = ["flow_label", "is_tcp"] # "package_count" not considered, will be calculated
ATTRIBUTE_NAMES_PACKET = ["is_client", "time_diff", "tcp_flags"]

def count_attributes(flows: List[pd.DataFrame]): 
    flow_level_attributes = defaultdict(Counter)
    packet_level_attributes = defaultdict(Counter)

    flow_count = len(flows)
    packet_count = 0

    for flow in flows:
        first_packet = flow.iloc[0]

        # Flow-level attributes from first packet
        for attr in ATTRIBUTE_NAMES_FLOW:
            value = first_packet[attr]
            flow_level_attributes[attr][value] += 1

        # Flow length
        flow_length = len(flow)
        flow_level_attributes["flow_length"][flow_length] += 1

        # Packet-level attributes (vectorized counting)
        packet_count += flow_length
        for attr in ATTRIBUTE_NAMES_PACKET:
            counts = flow[attr].value_counts()
            for val, count in counts.items():
                packet_level_attributes[attr][val] += count

    return flow_level_attributes, packet_level_attributes

