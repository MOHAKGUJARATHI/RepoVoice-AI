"""Pure PCM s16le byte-alignment helper preventing odd-length frames from shifting samples."""


class PcmSampleAligner:
    """Buffers any trailing odd byte across binary PCM frames so output lengths stay even."""

    def __init__(self) -> None:
        self._carry: bytes = b""
        self.odd_input_frames: int = 0
        self.dropped_bytes: int = 0

    def push(self, frame: bytes) -> bytes:
        """Align frame to 2-byte s16le sample boundaries, carrying any trailing odd byte."""
        if not frame:
            return b""
        if len(frame) % 2 == 1:
            self.odd_input_frames += 1
        data = self._carry + frame if self._carry else frame
        even_len = len(data) & ~1
        if even_len == len(data):
            self._carry = b""
            return data
        self._carry = data[even_len:]
        return data[:even_len]

    def flush(self) -> int:
        """Drop any incomplete trailing byte at chunk/turn end and return bytes dropped."""
        dropped = len(self._carry)
        if dropped:
            self.dropped_bytes += dropped
            self._carry = b""
        return dropped

    def reset(self) -> None:
        """Clear carry byte and counters for a fresh turn."""
        self._carry = b""
        self.odd_input_frames = 0
        self.dropped_bytes = 0
