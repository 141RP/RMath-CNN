import csv
import os
from datetime import datetime

class CSVLogger:
    def __init__(self, experiment_name="main", log_dir="outputs/logs"):
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = os.path.join(log_dir, f"{experiment_name}_{timestamp}.csv")
        self.headers_written = False

    def log_epoch(self, stats_dict):
        headers = list(stats_dict.keys())
        mode = 'a' if self.headers_written else 'w'
        
        with open(self.filename, mode, newline='') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            if not self.headers_written:
                writer.writeheader()
                self.headers_written = True
            
            # Format floats to reasonable precision
            formatted_dict = {}
            for k, v in stats_dict.items():
                if isinstance(v, float):
                    formatted_dict[k] = f"{v:.6f}"
                else:
                    formatted_dict[k] = v
                    
            writer.writerow(formatted_dict)
