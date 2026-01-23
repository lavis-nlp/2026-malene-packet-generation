

from flowgeneration.evaluation.evaluator_abcs import Evaluator
from flowgeneration.flow_summary.flow_summary import FlowSummary
from flowgeneration.flow_summary.tshark import Layer4Proto


class DomainKnowledgeTest(Evaluator):

    def eval(self, generated_data: dict[str, FlowSummary] | list[FlowSummary]):
        # Generall metrics
        all_count = len(generated_data)
        valid_package_size = 0
        initial_package_from_client_count = 0
        timestamps_increasing_count = 0

        tcp_udp_not_mixed = 0

        # Udp based metrics
        udp_count = 0
        no_tcp_flags_count = 0

        # TCP based metrics
        tcp_count = 0
        proper_three_way_handshake_count = 0
        proper_termination_count = 0
        no_data_before_handshake_count = 0
        no_data_after_termination_count = 0
        no_duplicate_handshake_count = 0
        tcp_state_count = 0
        


        if isinstance(generated_data, dict):
            generated_data = generated_data.values()

        
        for flow_summary in generated_data:
            transport_layers = flow_summary.transport_layers or {}
            flow_tcp_udp_mixed = False
            features = flow_summary.features
            if not features:
                continue

            # Directional and timestamp checks
            if features.get("direction") == "CLIENT_TO_SERVER":
                initial_package_from_client_count += 1
            if features.get("start_timestamp") and features.get("end_timestamp"):
                if features["start_timestamp"] <= features["end_timestamp"]:
                    timestamps_increasing_count += 1

            if Layer4Proto.TCP in transport_layers and Layer4Proto.UDP in transport_layers:
                flow_tcp_udp_mixed = True

            min_size = features.get("bytes.total.min", 0)

            if Layer4Proto.TCP in transport_layers:
                tcp_count += 1
                # Check valid TCP payload size (excluding IP header)
                if min_size >= 20:
                    valid_package_size += 1

                tcp_state = flow_summary.tcp_state
                if tcp_state:
                    tcp_state_count += 1
                    if tcp_state.handshake_finished:
                        proper_three_way_handshake_count += 1
                    if tcp_state.termination_finished:
                        proper_termination_count += 1
                    if not tcp_state.data_before_handshake:
                        no_data_before_handshake_count += 1
                    if not tcp_state.duplicate_handshake:
                        no_duplicate_handshake_count += 1
                    if tcp_state.flags.get("INVALID", 0) > 0:
                        flow_tcp_udp_mixed = True
                    if not tcp_state.data_after_termination:
                        no_data_after_termination_count += 1

            elif Layer4Proto.UDP in transport_layers:
                udp_count += 1
                if min_size >= 8:
                    valid_package_size += 1
                if not flow_summary.tcp_state:
                    no_tcp_flags_count += 1
            else:
                if min_size >= 0:
                    valid_package_size += 1

            if not flow_tcp_udp_mixed:
                tcp_udp_not_mixed += 1

        # Avoid divide-by-zero
        all_count = max(all_count, 1)
        tcp_count_safe = max(tcp_count, 1)
        udp_count_safe = max(udp_count, 1)

        metrics = {
            "valid_package_size_ratio": valid_package_size / all_count,
            "initial_package_from_client_ratio": initial_package_from_client_count / all_count,
            # "timestamps_increasing_ratio": timestamps_increasing_count / all_count,
            # "udp_no_tcp_flags_ratio": no_tcp_flags_count / udp_count_safe,
            "tcp_proper_three_way_handshake_ratio": proper_three_way_handshake_count / tcp_count_safe,
            "tcp_proper_termination_ratio": proper_termination_count / tcp_count_safe,
            "tcp_no_data_before_handshake_ratio": no_data_before_handshake_count / tcp_count_safe,
            "tcp_no_data_after_termination_ratio": no_data_after_termination_count / tcp_count_safe,
            "tcp_no_duplicate_handshake_ratio": no_duplicate_handshake_count / tcp_count_safe,
            "tcp_upd_not_mixed": tcp_udp_not_mixed / all_count,
        }

        return metrics

