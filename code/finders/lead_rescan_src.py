"""Lead, IDEAS A226 / A227: which stored input of arm V (test build) a table uses in the file: the repaired one, else the ordinary one."""
import os
REP = ('T06', 'T17', 'T21', 'T23', 'T30', 'T35', 'T36')
def SRC(t, s):  # T38o: positive control, T38 with the old G9 copy that its labeled rows showed to be wrong (IDEAS A212)
    return f"cache/tv{s}/icl_gin2_test_s{s}_T38.npz" if t == 'T38o' else f"cache/{'lever_hunt2/critic2/t22gate/v' if t == 'T22' else 'lever_hunt2/critic2/g9gate/v' if t == 'T38' else f'a211/{t}/v' if t in REP else 'tv'}{s}/icl_gin2_test_s{s}_{t}.npz"
