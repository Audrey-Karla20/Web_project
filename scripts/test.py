import sys
print(sys.path)  # Check Python paths
try:
    import pandas; print("pandas OK")
    import numpy; print("numpy OK") 
    import sdv; print("sdv OK")
except ImportError as e:
    print(f"Import failed: {e}")