"""Run after the trained QA cell. BUNDLE is the preceding cell's existing variable."""

import base64
import gzip
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

SCAN_SOURCES = """
H4sIAAAAAAACE6U6i27jOJK/wslhASmtqP1I0j3BebCZ7cf13W06SPfsAGsbAi3RtsZ6RZQcO0H+/aqKlETJsnv2NoNpS2Sx
3lWsovhyJnaZyMNYJIV866cRX7xdBYknfZ642f7shp3N6L8vyVLkIvEFi3gBv3u2THNWrAUTO+4XrMh5mIiA5YIHInfZXQqA
CxFJBmBB+pREKQ+kq5DNklkSxlmaF4znq4znUtQDfprt65c1l+soXNTvYSHyIk0jWY/8IVNAtszTmGW8QGCmZ+7h1SCUlHG2
Z1yyJKvHijT313o1PVdrk8QcdZOkmliWiV+EacIjRPVpVsHJ3HfFchlEbpwGIqrA4bHgXl5GooZ0H7m3ysoKAtXiZXyPvwhz
xyZsPJglX+7uPj7g8yz5+vCBHq3ZWcKLcCtmZw6bnWXc34hAPaO5Zmc2IpglfsSlBPFx2koS9+9pAAzYN7OEwZ+ywDceCybD
Hcvy9A9BIkn2FBZrNBf+pmVB1l2WkqzqlzmZ37AgYgvEknlemISF51lSREuHxQ5Ls4oa/skSPMyy3RrObubCJYtdjpr/aQKs
rcC3Ao+0lohidobcWLG7BqxusLYRyLp02Hhk40zsoqtmuchYCHZNC/C6RBiU8Q/8Ugr2Dx6V4mOepzlo8WsS7ZlSJfv84Y5d
7sYj5BINgho1+EOR3AWXwlGPaQaGIAkbmIjvRS7RQLH76KFCkd1N/bStn1b106J+4vTUJZmLVSjB2b1FuYTAA6YbQ6HJlV/6
vLCmmfskwtW6cANRcH9t2RSZoJJEcza3f4i9pbHZ2TKMYFYCofZMQ7U9jn81H9Mbhw3mDROkFT9NtsNA6aV53upne97GZ7vf
XZgpwlWZltKyDTZ+rKgcfAhVFLu3XpSuarW4kOks2zY9F3h84nmgHXdnOi04ZkdIIkdpLkxW7SnMhKSaUHqrHAJaJHwRQfTZ
B3A7V655JqbDmzl583D03mHwTx9kUOwzgVAK+RJyRDEeGbrodfWHEhQXt5390z14eFin8DRh018dJA3/z1sOH4Mf107fDD/D
8Cc3ghTPc2ung6FxyXZEV5ECQdkTkI8O2zhs6zAMdgeYfvIWYCKHcaDx7MosCgur1ov5D0T+pe2wIIwnF0O7FytGoQSnICVb
F8NmJeQMtF4is1QKCyZGKlAk+mjskiem0VZYlkZl2x0SK0R+obwOWGfnoBGZLossAh/l7A3mqMJbhFzaB6TamPYO8wBZszv0
xNMnN0nzmEfhs0COtNDOacDNKcBtz1ilfVeGqzgNwWO7nPcsWnXGutJhinRTD9my9l189qF10P2VNsOotNAtDIxQQnQ9aF/5
aJpZz9oXdcrSbzm5Vm0Pp+ZH5ygDfy6KMk8IAP3Z2utdFPPDluchTwqL9nRzWwMRyqgANrBagQwjMnxQcBo3+tYiSv0N+peC
d+ldGtLQgBuHO5EDMr1lG4NumCQiJ8oVYeJW4xNbHlkGv34aQzElrDSTFadb3Phwc3rZ3LBloncH8JNlgowBpAtFVQxJ9rWi
sARotWzaVBw6QwvMKoTutREzgWLCAasAPrWuQtnOp7hBW1WeXGItIEDbLo9ABsaTgO1VbmSTCXKhXuwfbefL2dkLMvB6w6Bm
yaBsUUiAL0WD+WsBVljyMOps7kG4RFn37ALpGTkQElwORdyEUcq1EM7lCxDIjfkO9hDHnCA3t9lb4lm9uFCCxZkXh4k1FBfD
kd2peHbsFwYTY2QSCf3CRuLislfSWymh5IUUeyAtsOIBU5OXePdK/JKlvGg0eYGX15akymxTXDkHsaZawnnLqRSQ4U08g3Fh
LZPKCDIMwDpVGVAG3P1WQMEfV/sczrtPHIo8qcYNSFVA1jOVSqjmNMD0NGIyTY9u5lEk8WQlrKuuW6Bnq5ETJFusEYWDJXKf
+Os8TTCZ6lnY0LN1W+q//fbh9jMOW0ekoDUW/QsZiQhOuiLJAgzmo5PVvGMv5kMJ2hokLJA0M6jm2kIWQhZQi7icfMTzI0yy
Cq1T4wJDF2k0AXe7gi22emyVQRVug7k+ooarKCIVjjopIXTjP7HgsmxnozQPVKkcQdFm1d2cCw1CXCJOaEMs6ncq/wh4gXXB
S3LDpqqopLxFMEYKarKZykDWv+08PZ4AUucF2pO6ANO5P27BzyxV9XlQfYFVJt/zUthd2nUqIFygYB9U0uBPs76hHlYQbdig
veuKi5FOGiGFT0P2FxaJxFKv9vxAASAPKE8liE7Z28PoEcVSz9pVblvBDdYDUVtTPSLXWRs8QjHq8iwTSWApFiEBZtCrovox
CmDLhJpiOBgMIDUrzhQevRPhtpNkzU60NXcizNxbG/LygGTcooxIt/YuU0qVqD/hjgB2v0/DpKiK7y8JLAgDplyiTslZCGUA
qBzog+aCFAoVseSwo3t5srJGg9GVDTt/IVZgLOsOPA7UMIHxwcBhd5UH5RgufVtxHR/Tm5Fp6VxR5HkOMd1oEbcuequOEeam
aEij2Tc65qdNEFDGIoA6ycrtbrV4DpOPJZRQsPeagFPSwBwS0i6UE6hW2XTggtjQObo/v7uaQxWaUoowEbZ3q5dmYnZWQq96
Q1I45rAi56lZTCFdjqHIV2pzDBtX9VALVbqFHlPp50arRc+/qoz3V13ZVE2Wh8Ug+i5l2DKx8HjKYX5WTj5xqGkrD1LLpCi8
pIy9Yo0HaNIa2t1Z3f15MS/iMsJTDz+UkC/By9ZQ0sJWULuXLlfDBKohrH0FpVDzpMnCwzHL86BqFp4HGyPsXx5aGQ8aFIib
ZM+AsUrDYhv6uPfPzkCC2RlGETxQdY5jkATxUKimji0A/oIdLbW2LmC53gJemuLypmK5OdW66Rbf2ElWNSpK5JYZWMvsnBSd
ifoxjEc6nMAurDO254EtUXUguQFG3fZkdrbMoMc2Tz6oBp9QCjFGJVR4kZCTO2PsicM2lk2ujKHvE2xxjGXgQp5My9yHtS/t
aIEKXR94Yu07uro+bqYNtlFgz8W+oHTkrsUuCFcCQ+YwR1MPAqY1Tnabc0NvI/IELIVjxtrK/dtZE2xuFvX6GDUPizSpqgEi
SiedBvYKlCIoMesJcocm91Dv0TI8TpgHFL22p5oFQsuswSBolC8olUGSUYxO1I/pBxCXsESv1qOE5eDgKcshMYMqP3+48779
7Rb++X778B21qf1OMQjEUd8YKtQtlHKtCgIdBekThsB03mRulFabiSLMsVsxBsOCw36g7EblGaDu7PoLXuAZNiCB1vqgzNkB
RZUTpjcEOW+is4oaHQWtA6eOQ63r2Fbt7HQwp7ZnqAzminghggC2O2vXPUEBsVXgI2QV9igPsYMD9PB66MES+utKPcpnlCKo
S24rwjyIolUTzFrVoh5AKkyzqke2oHVbBBxqlkkM+9NkR20zt+vGOVYNPfltp3c2/3rOLU4TM9RJUiHx9f+TeJHvj9DG9hM9
jZSi3egIaJtVoxv80RHCAc1kmSq76xYTDG0eVbweZfUw5fThrtKB2XDY/UvAA6fkFXMKhmXaY7idL7KCWeY5qmOcODidnhze
IZ+sIexDnwZs/DQEWH5ggZ/+nAWoujwujNapypy4xwFhe3ozvhrM+xeZCezzw+39f3nf/ufL/f3HDxhQbYw9iav7twBf3BwE
uawqc3juLMQqyH0ChUGfJHaFhd/v3KCMM2lhXoDcSXmBDoQhagEXFVzw++pgzZ4+QTZPdAnVxd3NzZ8fvv52T98CKM9Qcjkh
FFimFp7iLH3qMYwhMjmxX3QyOWY5tVp28vO/mMXqDKawUWdyPCKgIARGGgc/hNDsVsbpt+j0hCuSd6jcPXd+BKdz+ilAYvTE
/Pk0T0t0I+FPW9X8fLoB7xzbTXVDDc/8T+Da4UeEzjpslGhop9IrUjMKfqR2ErVaUSW3eVPNHFnUY5tj5cXD7e/oI6p56FSH
FEtHy8AeR+/NqJpk5xNgzcB/f/t6d/Ah0IjaQ1Fe+oXW5ZAK7ql+O6YhKILSqIwTin7lc+xXHQ2qawA/YKpZwCcqNeFXz9XG
Y9ppotRbhxX8kVl9oIoHo140OpC5Ya3KSjqeeuBee8akgA2PQ2UlJxYip8i/wfqw8zXF6XbZlRXbn0HpbgN+fcfq1vPUju5B
fxhCQVtvKXS5Ajv/6qKFe5uvSrzucU8zVbug4FweBB7XAMDlxUVaFvS9GavCe3LCXDyWYS4C07GOrQZPu6Djd8TB6VMhdFgS
lADpH5bXHQeswkJD46EfxCQr9rCBxncX+HEI2gXcHuEGEMDec5Gl3d00d1noa+jH5fLD/9af/x3VqLnsFpu4jPxJMs4k1LGR
0M0eJeA1xNvhNRZ9k6TTELVe3YgnqxJqeCwPiqg6NVBzf4SFOikgv7T+6bDfHfZw+/2jw379cvsN2t+vD3932NffvlebRBbi
MXER4VdYqCJiLwysgdbWAlUJ82/fsks1stYjf6kGgBmh1nN1eDegT6R6X4OZNTuHAfaGIOsTJ72GzhCQPZhfV0RDLo1ZZNuY
xQ7BmEVxNO7qCP1xYMz/DpPD4RXS92uAYQfg3fX71vyoMz9+f9maH3fm65nNAenR+0ELoEv6/c/Xrfku6athi/XN+JCAOb89
YOBy0AboMjAcjFrCbbscXF+2JNh2OYANxJjHA31t22eRp9KyMCbAIRwcajeCdPGrOfXFr7fmdoJH4ws8eiURCzyFvRoNGoCW
nf8JIJnBBx2D9AG0FUZfNvvA2lLh33+wj7ssCv0Q9j1eSh6xgkNTw7cphEPMNxDgdNEpCSEg1iHmpj3bCh8TNYvSNLvweZ6H
Iqi+bRqSDA84uEBZkQOoObncTAr2y4RBM54CiXwycAcGZy1/rZYPB5cH60dH1o/71l9dH6wf96/fHGdfa/tPCLE5IUQPliOi
bE6I0oPliEDb4wJpv/gTAm1PCNSD5YhA2xMC9WA5ItCqnXArJ2/nNcq96ogXAKt7HN01KiGtzZYp5089yK+G1wQI/2BGN74h
K2C8RXWB28ZCWoChdbesEJkCglIqjMsYAfBIf4DYYPgJRBSWYP9JX78dhndorKE7AN0M3Ct4ESrfROmKht+wVo8XCJ/vDS70
LRwka4YFQECOOacd5Q0G6TntHW8w4M5pm3iDsYOPY8MFYdmGlm1w2YaWbXDZhpZtcNmGlm2MZXjjaEvLtrhsS8u2uGxLy7a4
bEvLtuMOkzBoWOzR7jDTnt7YHaLt6W1XA+wtTT/mhWUYBIfgB0k/6q8vA9A5KFtcjC7tAxZOIUEGN6eRZLnQVQouUJsMLMIr
gnieP69XmyfCMgxKjl8QyKvBQ7bgH8r254TRbn9EF3SVSk2r9zcGCRisUE5xwGE3Rvu1P+Tu8ZA7GB24w3fX795dX/98Nfr5
+np8/f6d+YUALYIe29IXYkWm9m1Eg/FwdIWJDfV1ZbeZQXhEd64qpnOVA1qm7lyQwhksqC0oDgFrd++t06d5sYmKzGeHqdtQ
0mHqwpS6K4WE669TIpHqws9p8Lq/PHIPEm+6YOv5jFN4sN66M8nLIvW5LBr4g8+rnVuNeAPj8FZj1HzCAFae3SQIYzxno4s2
z/rm5WCO+UeNJNCq4DdfTOTn5+PhAdnWveHqa65qI9VZek2QkJOirIaSvuAGexDEB91cfn+pnpp/odCyG6Z5sjdaarzUSx/e
fsKrkeq5mUUV6itTME8Pnckf3SDVVinIKsaF2/axFd55ICpQ8z2HmaWdQo9KuuES+oXZENqnNfmxuujSENUNGd3Fxq6MjFtT
ou6s1vW+vo4j4qzY92gci9Lqk8yk0typrxvdGzxqhVUtNeWhFm1qXUJwGXTtuXVeswsRj19zsZWUk6F6gfyyEvixu/UZew/N
6+v/AXa2FyiGMQAA
"""


def launch_scan(bundle, cpu_check=False):
    if not bundle:
        raise RuntimeError("Run the trained qa_gpu_cell.py cell first")
    archive_data = base64.b64decode(bundle)
    if not zipfile.is_zipfile(io.BytesIO(archive_data)):
        raise ValueError("BUNDLE must come from the trained QA cell, not the shape sweep")
    src = gzip.decompress(base64.b64decode(SCAN_SOURCES))
    if (
        hashlib.sha256(src).hexdigest()
        != "8f4942d8dbe7e32ed7295b33ee21be7d0670ad8b40a7d6a0a81df60d8e3cbc5a"
    ):
        raise ValueError("Incomplete scan cell")
    filename = "gdn_scan_cpu.json" if cpu_check else "gdn_scan_raw.json"
    target = Path.cwd() / filename
    with tempfile.TemporaryDirectory(prefix="gdn_scan_") as folder:
        root = Path(folder)
        with zipfile.ZipFile(io.BytesIO(archive_data)) as z:
            if "experiments/colab/payload.npz" not in z.namelist():
                raise RuntimeError("No frozen QA payload found in BUNDLE")
            z.extractall(root)
        for name, source in json.loads(src).items():
            (root / name).write_bytes(source.encode("utf-8"))
        args = [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "experiments.colab.gdn_scan",
            "--out",
            str(target),
        ]
        if cpu_check:
            args.append("--cpu-check")
        with subprocess.Popen(
            args, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
            if process.wait():
                raise RuntimeError("Scan failed. See the diagnostic above.")


launch_scan(globals().get("BUNDLE"))
