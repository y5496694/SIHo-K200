import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import guard


def sample():
    card = dict(root="test", speed="5.0 GT/s PCIe", width=8, aer=dict(cor=0, nonfatal=0, fatal=0))
    return dict(driver="4.33.0", cards={"board":card}, cpu_c=43, pds={
        i:dict(pci="board", slot=i, die_c=35, hbm_c=36, used_mib=0,
               total_mib=8064, state="RUNNING", resets=0, tasks_issued=0)
        for i in (0,1)})


class Guard(unittest.TestCase):
    def test_monitor(self):
        a=sample()
        guard.check(a)
        b=copy.deepcopy(a)
        b["pds"][1].update(tasks_issued=73, used_mib=256)
        guard.check(b,a)
        for k,v in [("resets",1),("state","ERROR"),("die_c",72),("hbm_c",0),("hbm_c",float("nan"))]:
            b=copy.deepcopy(a)
            b["pds"][1][k]=v
            with self.subTest(k=k,v=v), self.assertRaises(RuntimeError):
                guard.check(b,a)
        for change in [lambda b:b.update(cpu_c=75),lambda b:b["pds"].pop(0),
                       lambda b:b["cards"]["board"]["aer"].update(cor=1)]:
            b=copy.deepcopy(a)
            change(b)
            with self.assertRaises(RuntimeError):
                guard.check(b,a)

    def test_exclusive(self):
        with tempfile.TemporaryDirectory() as d, patch.object(guard,"K",Path(d)):
            with guard.lock(), self.assertRaises(RuntimeError):
                with guard.lock():
                    self.fail("double lock")

    def test_queue(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            lines="".join(f"tq{i} : NORMAL / 0 / 0 / {i} / 0 / 0 / 0\n" for i in range(8))
            (p/"tqinfo").write_text(lines)
            self.assertEqual(guard.tasks_issued(p),28)
            (p/"tqinfo").write_text(lines.replace("NORMAL","ERROR",1))
            with self.assertRaises(RuntimeError):
                guard.tasks_issued(p)
