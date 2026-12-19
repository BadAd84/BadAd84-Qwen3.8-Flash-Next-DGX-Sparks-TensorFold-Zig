import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from lib import *
t = sys.argv[1]; env_rules(t); env_valid(t); print("0044 resolved")
