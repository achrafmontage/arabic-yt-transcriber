from transcriber.audio.chunking import Span, build_chunks


def test_merges_close_spans_and_respects_gap():
    spans = [Span(0, 2), Span(2.5, 5), Span(10, 12)]
    chunks = build_chunks(spans, merge_gap_s=1.0)
    assert [(c.start, c.end) for c in chunks] == [(0, 5), (10, 12)]
    assert [c.index for c in chunks] == [0, 1]


def test_never_exceeds_max_chunk():
    spans = [Span(i * 10, i * 10 + 9.5) for i in range(10)]  # فجوات 0.5s
    chunks = build_chunks(spans, max_chunk_s=30, merge_gap_s=1.0)
    assert all(c.duration <= 30 for c in chunks)
    assert chunks[0].start == 0 and chunks[-1].end == 99.5


def test_long_span_is_split_evenly():
    chunks = build_chunks([Span(0, 70)], max_chunk_s=30, merge_gap_s=0)
    assert len(chunks) == 3
    assert all(c.duration <= 30 for c in chunks)
    assert abs(sum(c.duration for c in chunks) - 70) < 1e-9


def test_overlapping_spans_are_merged():
    chunks = build_chunks([Span(0, 5), Span(4, 8)], merge_gap_s=0)
    assert [(c.start, c.end) for c in chunks] == [(0, 8)]


def test_drops_tiny_chunks_and_clamps_to_duration():
    chunks = build_chunks(
        [Span(0, 0.1), Span(5, 20)], min_chunk_s=0.3, merge_gap_s=0, total_duration=10
    )
    assert [(c.start, c.end) for c in chunks] == [(5, 10)]


def test_empty_input():
    assert build_chunks([]) == []
