import os
import sys
import unittest

if __name__ == "__main__":
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    top_level_dir = os.path.abspath(os.path.join(tests_dir, "..", ".."))
    test_suite = unittest.defaultTestLoader.discover(tests_dir, pattern="test_*.py", top_level_dir=top_level_dir)
    test_runner = unittest.TextTestRunner(resultclass=unittest.TextTestResult)
    result = test_runner.run(test_suite)
    sys.exit(not result.wasSuccessful())
