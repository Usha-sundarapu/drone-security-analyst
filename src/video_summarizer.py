"""Generate evidence-based summaries from indexed video descriptions."""

class VideoSummarizer:
    def __init__(self, indexer):
        self.indexer = indexer

    def summarize(self, video_file: str) -> dict:
        if not video_file or not video_file.strip():
            raise ValueError("Please provide a video filename.")

        frames = self.indexer.search_videos(
            video_file=video_file.strip(),
            include_mock=True,
        )

        if not frames:
            return {
                "video_file": video_file,
                "summary": "No indexed frame descriptions were found.",
                "frame_count": 0,
                "objects": [],
                "locations": [],
                "is_mock_data": False,
            }

        descriptions = [
            str(frame.get("description", "")).strip()
            for frame in frames
            if frame.get("description")
        ]

        all_text = " ".join(descriptions).lower()
        is_mock = any("mock vlm" in d.lower() for d in descriptions)

        objects = []
        if "vehicle" in all_text:
            objects.append("vehicle")
        if "person" in all_text:
            objects.append("person")

        locations = list(dict.fromkeys(
            frame.get("location", "Unknown") for frame in frames
        ))

        object_text = (
            " and ".join(objects) if objects else "no specifically identified objects"
        )

        data_label = "synthetic test footage" if is_mock else "indexed video footage"

        summary = (
            f"The {data_label} contains {len(frames)} indexed frames "
            f"from {', '.join(locations)}, with descriptions indicating "
            f"{object_text}."
        )

        return {
            "video_file": video_file,
            "summary": summary,
            "frame_count": len(frames),
            "objects": objects,
            "locations": locations,
            "is_mock_data": is_mock,
        }