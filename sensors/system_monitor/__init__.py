import psutil
import platform
import os

class SystemMonitor:
    """
    Sensor module that allows the AI to monitor its host system's hardware,
    including CPU usage, System RAM, and GPU VRAM if available.
    """
    def __init__(self):
        pass
        
    def get_system_status(self) -> str:
        """Returns a formatted string containing current system metrics."""
        status_lines = [
            f"OS: {platform.system()} {platform.release()}",
            f"CPU Cores: {psutil.cpu_count(logical=False)} Physical / {psutil.cpu_count(logical=True)} Logical",
            f"CPU Usage: {psutil.cpu_percent(interval=0.5)}%"
        ]
        
        # System RAM
        ram = psutil.virtual_memory()
        process = psutil.Process()
        proc_ram = process.memory_info().rss / 1024**3
        status_lines.append(f"System RAM Total: {ram.total / 1024**3:.1f} GB")
        status_lines.append(f"System RAM Used: {ram.used / 1024**3:.1f} GB ({ram.percent}%)")
        status_lines.append(f"AI Process RAM: {proc_ram:.2f} GB")
        
        # GPU / VRAM
        try:
            import torch
            if torch.cuda.is_available():
                device = torch.cuda.current_device()
                vram_total = torch.cuda.get_device_properties(device).total_memory / 1024**3
                vram_reserved = torch.cuda.memory_reserved(device) / 1024**3
                vram_allocated = torch.cuda.memory_allocated(device) / 1024**3
                
                status_lines.append(f"GPU: {torch.cuda.get_device_name(device)}")
                status_lines.append(f"VRAM Total: {vram_total:.1f} GB")
                status_lines.append(f"VRAM Allocated (Weights): {vram_allocated:.2f} GB")
                status_lines.append(f"VRAM Reserved (Cache): {vram_reserved:.2f} GB")
            else:
                status_lines.append("GPU: Not available or CUDA not installed.")
        except ImportError:
            status_lines.append("GPU: PyTorch not installed, cannot read VRAM.")
            
        return "\n".join(status_lines)
