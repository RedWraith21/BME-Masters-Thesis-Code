"""comparison_run.py with the elbow despike installed. Usage: python run_compare.py CONFIG OUT"""
import runpy
import sys

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon",
                "/path/to/project/work/vicon/despike"]
import despike  # noqa: E402

despike.install()
sys.argv = ["/path/to/project/work/vicon/comparison_run.py", *sys.argv[1:3]]
runpy.run_path(sys.argv[0], run_name="__main__")
