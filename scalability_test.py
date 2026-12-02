import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

from src.database import Database
from src.models import FrameRecord, DetectedObject

print("\nDRONE SECURITY ANALYST - SCALABILITY TEST")
print("=" * 65)

for size in (100, 500, 1000):
    with tempfile.TemporaryDirectory() as temp_dir:
        db = Database(Path(temp_dir) / "scalability.db")
        db.init_schema()

        start_time = datetime(2026, 1, 1, 12, 0, 0)

        frames = [
            FrameRecord(
                frame_id=f"LOAD-{size}-{i:05d}",
                timestamp=start_time + timedelta(seconds=i),
                location=f"Test Zone {i % 5}",
                description=f"Simulated frame showing a vehicle near security zone {i % 5}",
                objects=(DetectedObject("Blue vehicle", "vehicle", 0.95),),
            )
            for i in range(size)
        ]

        insert_start = time.perf_counter()
        counts = db.load_dataset([], frames, [])
        insert_time = time.perf_counter() - insert_start

        search_start = time.perf_counter()
        results = db.search_frames(tokens=["vehicle"])
        search_time = time.perf_counter() - search_start

        print(f"\nDataset size:       {size} frames")
        print(f"Frames inserted:    {counts['frames']}")
        print(f"Search results:     {len(results)}")
        print(f"Insertion time:     {insert_time:.4f} seconds")
        print(f"Search time:        {search_time:.4f} seconds")
        print(f"Search throughput:  {len(results) / search_time:.2f} results/sec")

        assert counts["frames"] == size
        assert len(results) == size

print("\nSCALABILITY TEST COMPLETED SUCCESSFULLY")
