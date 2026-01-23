from collections import defaultdict

from flowgeneration.flow_summary.tshark import Layer4Proto

SYN = 0x02
ACK = 0x10
SYN_ACK = 0x12
FIN_ACK = 0x11
RST = 0x04
RST_ACK = 0x14
FIN = 0x01
TCP_INVALID = -0x01


class TcpHandshakeStateMachine:
    def __init__(self):
        self._current_state = None
        self._handshake_started = False
        self._handshake_finished = False
        self._duplicate_handshake = False
        self._data_before_handshake = False

    def update(self, packet_tcp_flags):
        """
        Updates the state based on incoming TCP flags.
        
        packet_tcp_flags: The TCP flags from the incoming packet.
        """
        # Check for duplicate handshake: SYN after handshake has finished
        if self._handshake_finished:
            if packet_tcp_flags == SYN:
                self._duplicate_handshake = True
        
        # Check if any data or control packet arrives before handshake
        if not self._handshake_started and packet_tcp_flags != SYN:
            self._data_before_handshake = True  # Data/control packets before handshake
        
        # Start handshake with SYN
        if packet_tcp_flags == SYN and not self._handshake_started:
            self._handshake_started = True
            self._current_state = "SYN"

        # SYN_ACK: Proceed with handshake if SYN was seen
        elif packet_tcp_flags == SYN_ACK and self._current_state == "SYN":
            self._current_state = "SYN_ACK"

        # ACK: Complete handshake if SYN_ACK was seen
        elif packet_tcp_flags == ACK and self._current_state == "SYN_ACK":
            self._handshake_finished = True
            self._current_state = "ACK"
        else:
            self._current_state = None  # Reset state for other flags

    @property
    def started(self):
        return self._handshake_started

    @property
    def finished(self):
        return self._handshake_finished

    @property
    def duplicate(self):
        """ Returns True if a duplicate handshake was detected. """
        return self._duplicate_handshake

    @property
    def data_before_handshake(self):
        """ Returns True if data or control packets were seen before handshake was complete. """
        return self._data_before_handshake and self._handshake_started

    def reset_state(self):
        """ Manually reset the machine after one flow is processed. """
        self.__init__()


class TcpTerminationStateMachine:
    _current_state = None
    _termination_started = False
    _termination_finished = False
    _data_after_termination = False

    def update(self, packet_tcp_flags):
        # Handle forceful termination first
        if packet_tcp_flags in [RST, RST_ACK]:
            self._termination_started = True
            self._termination_finished = True
            self._current_state = RST
        # Handle graceful termination (FIN/ACK)
        elif packet_tcp_flags == FIN_ACK:
            self._termination_started = True
            self._current_state = FIN_ACK
        elif packet_tcp_flags == ACK and self._current_state in [FIN_ACK, ACK]:
            self._current_state = ACK
            self._termination_finished = True

        if self._termination_finished:
            if packet_tcp_flags not in [FIN_ACK, ACK, RST, RST_ACK]:
                self._data_after_termination = True

    @property
    def started(self):
        return self._termination_started

    @property
    def finished(self):
        return self._termination_finished

    @property
    def data_after_termination(self):
        return self._data_after_termination


class TcpState:
    def __init__(self):
        self._handshake_state = TcpHandshakeStateMachine()
        self._termination_state = TcpTerminationStateMachine()
        self._flags = defaultdict(int)
        self._payload_bytes = 0

    def update(self, packet):
        if packet.transport_layer != Layer4Proto.TCP:
            raise ValueError("Only TCP packets are supported")

        # measure how much data was exchanged
        if packet.payload_size:
            self._payload_bytes += int(packet.payload_size)

        if packet.tcp_flags == SYN_ACK:
            self._flags["SYN/ACK"] += 1
        elif packet.tcp_flags == SYN:
            self._flags["SYN"] += 1
        elif packet.tcp_flags == ACK:
            self._flags["ACK"] += 1
        elif packet.tcp_flags == RST:
            self._flags["RST"] += 1
        elif packet.tcp_flags == RST_ACK:
            self._flags["RST/ACK"] += 1
        elif packet.tcp_flags == FIN_ACK:
            self._flags["FIN/ACK"] += 1
        elif packet.tcp_flags == TCP_INVALID:
            self._flags["INVALID"] += 1
        else:
            self._flags["OTHER"] += 1

        self._handshake_state.update(packet.tcp_flags)
        self._termination_state.update(packet.tcp_flags)

    @property
    def flags(self):
        return dict(self._flags)

    @property
    def handshake_finished(self):
        return self._handshake_state.finished

    @property
    def termination_finished(self):
        return self._termination_state.finished

    @property
    def payload_bytes(self):
        return self._payload_bytes

    @property
    def data_before_handshake(self):
        return self._handshake_state.data_before_handshake

    @property
    def duplicate_handshake(self):
        return self._handshake_state.duplicate

    @property
    def data_after_termination(self):
        return self._termination_state.data_after_termination

