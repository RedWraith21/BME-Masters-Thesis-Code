"""comparison_run.py with the shoulder-model FK handling installed (harmless for the standard
model). Usage: python run_compare_any.py CONFIG OUT"""
import runpy
import sys

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon",
                "/path/to/project/work/vicon/candidates"]
import shoulder_patch  # noqa: E402, F401

sys.argv = ["/path/to/project/work/vicon/comparison_run.py", *sys.argv[1:3]]
runpy.run_path(sys.argv[0], run_name="__main__")
