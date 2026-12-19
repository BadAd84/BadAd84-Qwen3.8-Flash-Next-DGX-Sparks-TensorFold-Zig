import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from lib import env_rules, env_valid
t = sys.argv[1]; env_rules(t); env_valid(t); print("0005 resolved")
