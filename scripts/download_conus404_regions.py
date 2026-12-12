from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.preprocessing.conus404_downloader import CONUS404RegionDownloader

if __name__ == "__main__":
    dl = CONUS404RegionDownloader(Path("src/configs/regions.yaml"))
    outputs = dl.process_all_regions()
    for k, p in list(outputs.items()):
        print(f"{k}: {p}")
