def _format_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds % 1) * 1000))
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_srt(segments: list[dict]) -> str:
    if not segments:
        return ""
    parts = []
    for i, seg in enumerate(segments, 1):
        start = _format_timestamp(seg["start"])
        end = _format_timestamp(seg["end"])
        parts.append(f"{i}\n{start} --> {end}\n{seg['text']}\n")
    return "\n".join(parts)


def format_text(segments: list[dict]) -> str:
    return "\n".join(seg["text"] for seg in segments)
