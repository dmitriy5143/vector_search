"""Build a self-contained TREC audit from runs checked in the research environment."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.audit_xquad import BUDGETS, LEADER_RULES, RESCUE_RULES, RUNS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
LABELS = {
    "gdn_mean": "Gated DeltaNet, среднее",
    "linear_mean": "Linear Attention, среднее",
    "linear_live": "Linear Attention, единогласие",
    "primary": "Основной метод",
    "forward": "Прямой порядок Qwen",
    "adaptive": "Прежний каскад",
    "wide": "BGE без Qwen",
    "mini100": "Локальный повтор mini-FRIDA + BGE",
    "primary_full": "Два порядка + BGE, окно 1 024",
    "forward_full": "Прямой порядок, окно 1 024",
    "wide_full": "BGE без Qwen, окно 1 024",
    "mini100_full": "mini-FRIDA + BGE, окно 1 024",
    "gdn_tail": "Linear и Qwen, места 2–5 по BGE и GDN",
    "gdn_bge_tail": "Linear и Qwen, места 2–5 по BGE",
    "gdn_reader": "Отбор по уверенности читателя GDN",
    "gdn_document_tail": "Linear и Qwen, места 2–5 по сумме логитов BGE и GDN",
    "gdn_risk": "Обученный риск по BGE и GDN",
    "gdn_risk_bge_only": "Обученный риск только по BGE",
    "gdn_compact": "Отбор GDN, сокращённые абзацы",
    "gdn_full": "Отбор GDN, полные абзацы",
    "gdn_joint": "Отбор GDN, оба вида абзацев",
    "gdn_pairs": "Проверка 16 пар по BGE и GDN",
    "bge_pairs": "Проверка 16 пар только по BGE",
}
for budget in BUDGETS:
    LABELS.update(
        {
            f"all{budget}_gdn_check": f"{budget} вызовов, проверка с GDN",
            f"all{budget}_bge_gap": f"{budget} вызовов, проверка по отрыву BGE",
            f"all{budget}_pool2": f"{budget} вызовов, сумма BGE и Qwen",
            f"all{budget}_gdn_signed": f"{budget} вызовов, знаковая поправка GDN",
            f"rescue{budget}_gdn": f"{budget} вызовов, сумма и единогласие GDN",
            f"rescue{budget}_mha": f"{budget} вызовов, сумма и единогласие MHA",
        }
    )


def leader_methods(budget, qids, doc_ids, gold):
    """Rebuild ranks without qrels, then compare the NPZ, TREC and reported metrics."""
    import numpy as np

    from scripts.xquad_infer import trec
    from src.effdl import leader_eval, rescue
    from src.experiment.metrics import per_question

    if budget not in BUDGETS:
        raise ValueError(f"Unknown call budget {budget}")
    extra = budget == 166
    scope = f"all{budget}_"
    leader = leader_eval.compute(extra=extra)
    rescued = rescue.rankings(extra=extra)[0]
    archive, report = leader_eval.paths(extra)
    for path, data in ((archive, leader), (rescue.order_file(extra), rescued)):
        with np.load(path, allow_pickle=False) as saved:
            np.testing.assert_equal(dict(saved), data)
        np.testing.assert_array_equal(qids, data["qid"])
    np.testing.assert_array_equal(leader[scope + "pool2"], rescued["control"])
    np.testing.assert_array_equal(leader[scope + "rows"], leader["rows"])
    if len(leader["rows"]) != budget:
        raise ValueError(f"Unexpected number of calls for {scope}")
    tokens = int(leader[scope + "tokens"].sum())
    base = json.loads(report.read_text())
    followup = json.loads((OUT / f"effdl/rescue_{budget}.json").read_text())
    for name, result in (("leader", base), ("rescue", followup)):
        protocol = (ROOT / f"docs/gdn_{name}_protocol.md").read_bytes()
        if hashlib.sha256(protocol).hexdigest() != result["protocol_sha256"]:
            raise ValueError(f"Changed protocol for {name}")
    fresh = followup["fresh"]
    if fresh["calls"] != budget or fresh["tokens"] != tokens:
        raise ValueError(f"Wrong rescue budget for {scope}")
    methods = {}

    def check(tag, order, record):
        stored = gzip.decompress((OUT / f"{RUNS[tag]}.trec.gz").read_bytes())
        if stored != trec(qids, doc_ids, order, tag):
            raise ValueError(f"TREC does not match reconstructed ranks for {tag}")
        values = per_question(order, gold)
        metrics = {k: float(v.mean()) for k, v in values.items()}
        np.testing.assert_equal(record["correct"], int(values["hit1"].sum()))
        np.testing.assert_equal(record["metrics"], metrics)
        methods[tag] = metrics

    for rule in LEADER_RULES:
        tag = scope + rule
        record = base["methods"][tag]
        if record["calls"] != budget or record["tokens"] != tokens:
            raise ValueError(f"Wrong leader budget for {tag}")
        check(tag, leader[tag], record)
    np.testing.assert_equal(fresh["methods"]["control"]["metrics"], methods[scope + "pool2"])
    for rule in RESCUE_RULES:
        check(f"rescue{budget}_{rule}", rescued[rule], fresh["methods"][rule])
    return methods


def reference_methods():
    """Rebuild live and two-order variants from raw scores, independent of pipeline.json."""
    import numpy as np

    from scripts.pipeline_audit import retrieval
    from scripts.xquad_infer import trec
    from src.effdl.gdn_pairs import evaluate

    reference = json.loads((OUT / "xquad_challenge.json").read_text())
    extra = json.loads((OUT / "xquad_length.json").read_text())
    reference["methods"].update({k + "_full": v for k, v in extra["methods"].items()})
    info = json.loads((OUT / "effdl/route_controls.json").read_text())
    reference["methods"].update(
        gdn_mean=info["controls"]["gated_deltanet_mean"]["metrics"],
        linear_mean=info["controls"]["linear_attn_mean"]["metrics"],
        linear_live=info["live"],
    )
    methods = reference["methods"]
    with np.load(OUT / "xquad.npz") as data:
        gold, qids = data["gold"], data["qid"]
    doc_ids = json.loads((OUT / "xquad_document_ids.json").read_text())
    for report, archive, variants in (
        ("gdn_xquad", "gdn_orders", {"gdn_tail": "gdn_tail", "gdn_bge_tail": "bge_tail"}),
        (
            "gdn_reading",
            "gdn_reading_orders",
            {"gdn_reader": "gated_deltanet_reader", "gdn_document_tail": "document_tail"},
        ),
        ("gdn_risk", "gdn_risk_orders", {"gdn_risk": "gdn", "gdn_risk_bge_only": "bge_only"}),
    ):
        recorded = json.loads((OUT / f"effdl/{report}.json").read_text())["methods"]
        with np.load(OUT / f"effdl/{archive}.npz") as orders:
            np.testing.assert_array_equal(qids, orders["qid"])
            for name, key in variants.items():
                stored = (OUT / f"{RUNS[name]}.trec.gz").read_bytes()
                if gzip.decompress(stored) != trec(qids, doc_ids, orders[key], name):
                    raise ValueError(f"TREC does not match stored ranks for {name}")
                methods[name] = recorded[key]["metrics"]

    # Verifies the exact TREC bytes, budget decisions and reranking from the three NPZs.
    live, controls = retrieval(True, gold, qids)
    # Reconstruct the two sets of 16 pairs and their outcomes without calling Qwen.
    pairs = evaluate(verify=True, with_text=False)["methods"]
    methods.update(
        gdn_compact=live["compressed"],
        gdn_full=controls["same_budget_full"],
        gdn_joint=controls["joint"],
        gdn_pairs=pairs["gdn"],
        bge_pairs=pairs["bge"],
    )
    for budget in BUDGETS:
        methods.update(leader_methods(budget, qids, doc_ids, gold))
    return {name: methods[name] for name in RUNS}


def contents():
    meta = json.loads((OUT / "xquad_audit.json").read_text())
    if meta["run_count"] != len(RUNS) or meta["runs"].keys() != RUNS.keys():
        raise ValueError("Rerun scripts/audit_xquad.py --write before packaging")
    methods = reference_methods()
    files = {"scripts/audit_xquad.py": (ROOT / "scripts/audit_xquad.py").read_bytes()}
    for name in (
        "audit.json",
        "challenge.json",
        "positions.csv",
        "frontier.json",
        "protocol.md",
        "length.json",
    ):
        path = (ROOT / "docs" if name.endswith(".md") else OUT) / ("xquad_" + name)
        files[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    for path in (
        "docs/effdl_xquad_protocol.md",
        "docs/gdn_xquad_protocol.md",
        "docs/gdn_risk_protocol.md",
        "docs/gdn_pair_protocol.md",
        "docs/gdn_leader_protocol.md",
        "docs/gdn_rescue_protocol.md",
        "results/effdl/route_controls.json",
        "results/effdl/xquad_route.json",
        "results/effdl/gdn_xquad.json",
        "results/effdl/gdn_reading.json",
        "results/effdl/gdn_risk.json",
        "results/effdl/gdn_pairs.json",
        "results/effdl/leader_a.json",
        "results/effdl/leader_b.json",
        "results/effdl/rescue_93.json",
        "results/effdl/rescue_166.json",
    ):
        files[path] = (ROOT / path).read_bytes()
    rows = []
    for k, stem in RUNS.items():
        name = f"results/{stem}.trec.gz"
        files[name] = (ROOT / name).read_bytes()
        v = meta["runs"][k]
        for metric, field in (("ndcg10", "ndcg10"), ("recall1", "hit1"), ("recall10", "hit10")):
            if not math.isclose(v[metric], methods[k][field], abs_tol=1e-12, rel_tol=0):
                raise ValueError(f"Different {metric} for {k}")
        rows.append(
            f"| {LABELS[k]} | {v['ndcg10']:.8f} | {v['recall1']:.8f} | {v['recall10']:.8f} | `{stem}.trec.gz` |"
        )
    table = "\n".join(rows)
    files["README.md"] = f"""# rus-XQuAD dev · Проверка nDCG@10 по файлам TREC

**На открытой выборке dev лучший результат среди 35 проверенных выдач равен 0,99647840 nDCG@10.** Два варианта с 93 вызовами Qwen, проверкой GDN либо MHA, вернули одинаковые списки и 1 179 верных первых мест из 1 190. Прирост к сумме BGE и Qwen получен на одном вопросе, после разбора которого предложили правило. При 166 вызовах оба варианта потеряли одно верное первое место. Эти сравнения не доказывают превосходства одной архитектуры. Первоначальная оценка по протоколу — 0,99312.

## Как повторить расчёт

Распакуйте архив и выполните `python3 scripts/audit_xquad.py` из каталога с этим файлом. Нужен только Python 3.11 или новее и доступ к Hugging Face. Скрипт проверяет контрольные суммы трёх открытых файлов. Локальные файлы можно передать параметром `--directory`. Для этого нужны `queries.jsonl`, `corpus.jsonl` и `dev.tsv` по ссылкам в коде. Модели и готовые метрики для расчёта не требуются.

На каждый из 1 190 ID приходится один правильный абзац из 240. Для позиции r от 1 до 10 используем 1/log₂(1+r), для пропуска ноль. Архив содержит {len(RUNS)} полных выдач. Каждая охватывает все 1 190 ID и содержит десять разных документов на каждый запрос. Выданные баллы в файлах кодируют порядок.

Команда `python3 scripts/audit_xquad.py --directory путь_к_данным --write` сохраняет независимый расчёт в `results/xquad_audit.json`. Поле `leader_comparisons` показывает ID выигранных и проигранных вопросов против соответствующего контроля при том же бюджете. В `budget_166_minus_93` каждый вариант сопоставлен с тем же правилом при 93 вызовах. В обоих разделах `changed_gold_ranks` считает изменения позиции размеченного абзаца. Изменения других позиций на этот счётчик не влияют.

## Выдачи на 1 190 вопросах

| Метод | nDCG@10 | Recall@1 | Recall@10 | Файл в results |
|---|---:|---:|---:|---|
{table}

## Как читать сравнение

Основной метод передаёт 95 сложных вопросов в Qwen3.6-27B с пятью абзацами в двух порядках. Ранги основаны на вероятностях цифр первого токена и логитах BGE. Контроль с одним порядком дал более высокую оценку. Правило выбора основного метода сохранено в docs/xquad_protocol.md. Четыре варианта с окном 1 024 проверялись после обнаружения усечённого ответа. Их результаты описательные. Лучший из них дал 0,99454.

В опытах с EffDL проверили ранний выход по классификаторам на признаках E5. При единогласии трёх моделей Linear Attention с BGE система пропускает Qwen. Получено 0,99502 при 61 вызове вместо 93. Этот вариант выбран после анализа dev. Исходный протокол сохраняет основную оценку 0,99312.

Шесть последующих вариантов повторно используют прямые оценки Qwen. Три из них дают nDCG@10 = 0,995238. В первом Linear решает, когда обращаться к Qwen, а места 2–5 сохраняют порядок BGE. Добавление к логитам BGE средних логитов документного классификатора Gated DeltaNet (GDN) на местах 2–5 меняет 27 списков, сохраняя ранг эталона во всех 1 190 случаях. Тот же балл даёт выбор вопросов по риску ошибки BGE, предсказанному регрессией на оценках BGE после обучения на SberQuAD validation. Условия и контроли приведены в docs/gdn_xquad_protocol.md и docs/gdn_risk_protocol.md.

Для сравнения полных и сокращённых абзацев BGE и GDN отбирают одинаковый набор из 61 вопроса для Qwen. Сжатие сохраняет два абзаца полностью и ограничивает остальные три фрагментами до 40 слов. Оно сокращает расход с 91 012 до 58 271 входного токена. Совместное правило усредняет оценки двух проходов и требует 122 вызова.

Парные варианты проверяют лидера после 61 обращения по обученному риску BGE. Для 16 пар Qwen сравнивает два полных абзаца в обоих порядках. Соперник занимает первое место, только если выигрывает дважды. Обе схемы требуют 93 вызова. В первой пары выбирают BGE и GDN, во второй только BGE. Протокол приведён в docs/gdn_pair_protocol.md, число замен и расход токенов — в results/effdl/gdn_pairs.json. При сборке выдачи для сравнения сжатия и пар восстановлены по исходным оценкам NPZ.

## Проверка первого места при 93 и 166 вызовах

В каждом из двух бюджетов сравниваются шесть правил по одним и тем же оценкам. При 93 вызовах отрыв первых двух документов BGE меньше 3. При 166 к этим вопросам добавлены ещё 73 с отрицательным максимумом BGE и отрывом не менее 3. По остальным вопросам остаётся порядок BGE. Оба опыта охватывают все 1 190 вопросов. Бюджет 166 включает исходные 93 вызова.

- В [первой серии](docs/gdn_leader_protocol.md) основное правило `gdn_check` требует дополнительного подтверждения, если GDN поддерживает лидера BGE. У `bge_gap` учитывается только отрыв BGE от кандидата Qwen. В варианте `gdn_signed` вклад GDN может как повысить, так и понизить порог. При каждом бюджете основное правило выигрывает у `bge_gap` один вопрос и проигрывает два.
- В `pool2` складываются два распределения по пяти абзацам после отдельных softmax BGE и Qwen. В [дополнительной серии](docs/gdn_rescue_protocol.md) классификаторы могут поддержать кандидата Qwen, если сумма сохранила лидера BGE. Нужно единогласие трёх моделей одной архитектуры. Контроль совпадает с `pool2` во всех 11 900 позициях при каждом бюджете, поэтому отдельную копию выдачи не включали.
- Во всех шести парах дополнительные 73 вызова привели к потере первого места на вопросе `57111380a58dae1900cd6bd7`. Новых верных первых мест не появилось. Это наблюдение на одной выборке.

При сборке двенадцать выдач восстановлены по сохранённым оценкам из полного репозитория и сверены с NPZ и файлами TREC. В `results/effdl/leader_a.json`, `leader_b.json`, `rescue_93.json` и `rescue_166.json` есть также другие диагностические варианты. Файлы TREC в архиве покрывают варианты из таблицы. Для независимого пересчёта их метрик NPZ не нужны.

## Границы сравнения

Для той же задачи максимум [RusBEIR](https://huggingface.co/spaces/kaengreg/rusBEIR) равен 0,99026, максимум [Lite](https://huggingface.co/spaces/sergeyzh/rusBEIR-lite) равен 0,99093 на 28 декабря 2026 года. Снимки приведены в results/xquad_frontier.json. Это сравнение чисел для одного открытого раздела после знакомства с первыми результатами. Парные тесты в results/xquad_challenge.json относятся к локальным повторным запускам. Внешние прогнозы по вопросам недоступны. Официальной регистрации нет.

В results/xquad_positions.csv приведены позиции правильного абзаца при окне 512. Ноль означает промах в десятке. В results/xquad_audit.json дополнительно приведены метрики при глубинах 1, 3, 5 и 10, проверки без повторяющихся вопросов и с исключением целых статей. Контрольные суммы файлов архива записаны в SHA256SUMS.
""".encode()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in sorted(files.items())
    ).encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = contents()
    with ZipFile(args.output, "w") as archive:
        for path, data in sorted(files.items()):
            archive.writestr(ZipInfo("XQuAD/" + path), data, compress_type=ZIP_DEFLATED)
    print(args.output)


if __name__ == "__main__":
    main()
