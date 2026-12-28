from app.voice.pcm_align import PcmSampleAligner


def test_pcm_aligner_odd_frame_carries_trailing_byte() -> None:
    """Single odd-length frame emits even prefix and carries trailing byte into next frame."""
    aligner = PcmSampleAligner()
    out1 = aligner.push(b"\x01\x02\x03")
    assert out1 == b"\x01\x02"
    assert aligner.odd_input_frames == 1
    out2 = aligner.push(b"\x04\x05\x06")
    assert out2 == b"\x03\x04\x05\x06"
    assert aligner.odd_input_frames == 2
    assert aligner.flush() == 0
    assert aligner.dropped_bytes == 0


def test_pcm_aligner_many_odd_frames_preserve_exact_sample_stream() -> None:
    """Stream of 1-byte and 3-byte frames reassembles identically with no sample shift."""
    aligner = PcmSampleAligner()
    raw_stream = bytes(range(10))
    chunks = [raw_stream[0:1], raw_stream[1:4], raw_stream[4:5], raw_stream[5:8], raw_stream[8:10]]
    emitted = b"".join(aligner.push(chunk) for chunk in chunks)
    assert emitted == raw_stream
    assert aligner.odd_input_frames == 4
    assert aligner.flush() == 0


def test_pcm_aligner_single_byte_and_flush_drops_incomplete_sample() -> None:
    """Dangling single byte is dropped on flush and counted."""
    aligner = PcmSampleAligner()
    assert aligner.push(b"\xaa") == b""
    assert aligner.odd_input_frames == 1
    assert aligner.flush() == 1
    assert aligner.dropped_bytes == 1
    assert aligner.flush() == 0


def test_pcm_aligner_empty_frame_is_noop() -> None:
    """Empty input emits empty bytes and does not increment odd frame counter."""
    aligner = PcmSampleAligner()
    assert aligner.push(b"") == b""
    assert aligner.odd_input_frames == 0
    assert aligner.flush() == 0
