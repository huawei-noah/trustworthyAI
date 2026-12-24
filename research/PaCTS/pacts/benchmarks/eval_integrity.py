"""Fail-closed evaluation completeness checks against the released GIFT-Eval manifest. Incomplete results receive a PARTIAL marker and a nonzero exit code."""

import json
import math
from datetime import datetime
from pathlib import Path

from pacts.benchmarks.metrics import SN_DATA

EXPECTED_ALL97 = frozenset(SN_DATA)


def _term_counts(cfgs):
    c = {"short": 0, "medium": 0, "long": 0}
    for k in cfgs:
        t = k.rsplit("/", 1)[-1]
        if t in c:
            c[t] += 1
    return c


TERM_SPLIT_ALL97 = {"short": 55, "medium": 21, "long": 21}


def _canonical_selfcheck():
    other = set(
        json.loads(
            (
                Path(__file__).resolve().parents[2] / "benchmark/gift_eval_all97.json"
            ).read_text()
        )
    )
    if set(EXPECTED_ALL97) != other:
        raise AssertionError("SN reference and GIFT evaluation manifest disagree")
    if _term_counts(EXPECTED_ALL97) != TERM_SPLIT_ALL97 or len(EXPECTED_ALL97) != 97:
        raise AssertionError("Expected 97 configurations: 55 short, 21 medium, 21 long")


_canonical_selfcheck()
ALL97_SCOPES = {"all", "all97"}


class EvalPlan:
    """一次评测的完整性台账。用法:

    plan = EvalPlan(planned_configs, scope=args.datasets, out_csv=out_csv)
    for ...:
        try: ...
        except Exception as e: plan.failed(ds_config, "SKIP", e); continue
        plan.done(ds_config, mase, crps)
    if plan.finalize():          # 打印 [INTEGRITY] 横幅
        ...打 headline...
    sys.exit(plan.exit_code)
    """

    def __init__(self, planned, scope, out_csv, run_label=""):
        self.planned = list(planned)
        self.scope = str(scope)
        self.out_csv = Path(out_csv)
        self.run_label = run_label or self.out_csv.stem
        self.results = {}
        self.dupes = []
        self.failures = []
        self.ok = False
        self._check_plan()

    def _check_plan(self):
        """跑之前就能查出来的问题,别等烧完 GPU 再说。"""
        pset = set(self.planned)
        if len(pset) != len(self.planned):
            seen, dup = (set(), [])
            for c in self.planned:
                dup.append(c) if c in seen else seen.add(c)
            raise AssertionError(
                f"[INTEGRITY] 计划里就有重复 config:{sorted(set(dup))}"
            )
        self.is_all97_scope = self.scope in ALL97_SCOPES
        if self.is_all97_scope and pset != set(EXPECTED_ALL97):
            raise AssertionError(
                "[INTEGRITY] `--datasets %s` 展开出来的不是 canonical 97 config,拒绝开跑。\n  missing=%s\n  extra=%s"
                % (
                    self.scope,
                    sorted(set(EXPECTED_ALL97) - pset),
                    sorted(pset - set(EXPECTED_ALL97)),
                )
            )
        tc = _term_counts(pset)
        print(
            f"[INTEGRITY] plan: {len(self.planned)} configs (short/medium/long = {tc['short']}/{tc['medium']}/{tc['long']}) | scope={self.scope} | ALL97 口径={('是' if self.is_all97_scope else '否')}"
        )

    def done(self, cfg, mase, crps):
        if cfg in self.results:
            self.dupes.append(cfg)
        self.results[cfg] = (float(mase), float(crps))

    def failed(self, cfg, kind, reason):
        self.failures.append((cfg, kind, str(reason).replace("\n", " ")[:300]))

    def _problems(self):
        got = set(self.results)
        missing = sorted(set(self.planned) - got)
        extra = sorted(got - set(self.planned))
        nonfinite = sorted(
            (
                c
                for (c, (m, k)) in self.results.items()
                if not (math.isfinite(m) and m > 0 and math.isfinite(k) and (k > 0))
            )
        )
        return (missing, extra, sorted(set(self.dupes)), nonfinite)

    @property
    def exit_code(self):
        return 0 if self.ok else 1

    def finalize(self):
        """打印 `[INTEGRITY]` 横幅并落 PARTIAL 标记。返回 True = 允许打正式 headline。"""
        missing, extra, dupes, nonfinite = self._problems()
        self.ok = not (missing or extra or dupes or nonfinite or self.failures)
        got = set(self.results)
        tc = _term_counts(got)
        head = f"[INTEGRITY] {('PASS' if self.ok else 'FAIL')} | {self.run_label} | scope={self.scope} | done {len(got)}/{len(self.planned)} | s/m/l {tc['short']}/{tc['medium']}/{tc['long']}"
        if self.ok and self.is_all97_scope:
            head += " | ALL97 ✅ 集合与 canonical 完全相等"
        print("\n" + head)
        if self.ok:
            return True
        for tag, xs in (
            ("missing", missing),
            ("extra", extra),
            ("duplicate", dupes),
            ("non-finite", nonfinite),
        ):
            if xs:
                print(
                    f"[INTEGRITY]   {tag}({len(xs)}): {' '.join(xs[:20])}"
                    + (f" …(+{len(xs) - 20})" if len(xs) > 20 else "")
                )
        for cfg, kind, reason in self.failures:
            print(f"[INTEGRITY]   [{kind}] {cfg}: {reason}")
        marker = self.out_csv.with_suffix(self.out_csv.suffix + ".PARTIAL.json")
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            json.dumps(
                {
                    "run": self.run_label,
                    "csv": str(self.out_csv),
                    "scope": self.scope,
                    "when": datetime.now().isoformat(timespec="seconds"),
                    "planned": len(self.planned),
                    "done": len(got),
                    "missing": missing,
                    "extra": extra,
                    "duplicate": dupes,
                    "nonfinite": nonfinite,
                    "failures": [
                        {"config": c, "kind": k, "reason": r}
                        for (c, k, r) in self.failures
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        print(f"[INTEGRITY] 这份 CSV 不完整,已标记 partial:{marker}")
        print(
            "[INTEGRITY] 不打 ALL97 headline;下游(csv_to_perconfig / 结果总表)请勿采用。"
        )
        return False


def partial_marker(csv_path):
    """给下游工具用:这份 CSV 有没有被标成 partial。"""
    p = Path(str(csv_path) + ".PARTIAL.json")
    return p if p.exists() else None
