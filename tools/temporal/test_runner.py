import importlib.util, sys
spec = importlib.util.spec_from_file_location("runner", "run_temporal_experiment.py"); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
D = [60, 300, 600, 900, 1200, 1500]
assert R.plan_starts(D, 3000, 2.0) == D                                   # a long episode keeps what was asked
assert R.plan_starts(D, 1000, 2.0) == [60, 300, 600, 900]                 # starts past the end are dropped
s = R.plan_starts(D, 30.7, 2.0)                                           # the 30 s clip that crashed: spread evenly, all inside
assert len(s) == 6 and all(x + 2.0 <= 30.7 for x in s) and s == sorted(s), s
assert R.plan_starts(D, 4.0, 2.0) == []                                   # too short for two clips
print("planner ok", s)
