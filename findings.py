import sys
import json

RULES_FILE = "skill_rules.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def criterion_id(label):
    """'D1 squat depth' -> 'D1'"""
    return label.split()[0]


def fill(template, values):
    """Fill {blanks} from values. Missing values become an empty string."""
    class Safe(dict):
        def __missing__(self, key):
            return ""
    return " ".join(template.format_map(Safe(values)).split())


def write_finding(item, rules, rep=None):
    cid = criterion_id(item["criterion"])
    rule = rules["criteria"].get(cid)
    if rule is None:
        return None
    result = item.get("result", "cannot assess")
    values = {
        "rep": rep if rep is not None else "",
        "frame": item.get("frame", ""),
        "time_s": item.get("time_s", ""),
        "measurement": item.get("measurement", ""),
        "explanation": item.get("explanation", ""),
    }
    near_parallel = bool(item.get("near_parallel"))
    measured = bool(item.get("measured_only")) and "measured" in rule

    if measured:
        text = fill(rule["measured"]["text"], values)
        advice = rule["measured"]["advice"]
        label = "measured, no pass or fail"
    else:
        text = fill(rule["results"][result], values)
        advice = rule["advice"][result]
        label = "almost at standard" if near_parallel else result

    when = ""
    if rep is not None and item.get("time_s", "") != "":
        when = f"bottom of the rep at {item['time_s']} s into the video (frame {item.get('frame', '')})"

    return {
        "rep": rep,
        "when": when,
        "criterion": f"{cid} {rule['name']}",
        "source": rule["source"],
        "result": result,
        "label": label,
        "near_parallel": near_parallel,
        "measured": measured,
        "text": text,
        "advice": advice,
        "basis": item.get("basis", ""),
    }


def build_report(evidence, rules):
    findings = []
    for rep in evidence["reps"]:
        for item in rep["findings"]:
            f = write_finding(item, rules, rep=rep["rep"])
            if f:
                findings.append(f)
    for item in evidence.get("video_level", []):
        f = write_finding(item, rules)
        if f:
            findings.append(f)

    total = len(findings)
    clear = sum(1 for f in findings if f["result"] != "cannot assess")
    almost = sum(1 for f in findings if f["result"] == "cannot assess" and f["near_parallel"])
    measured = sum(1 for f in findings if f["result"] == "cannot assess" and f["measured"])
    not_assessed = total - clear - almost - measured

    parts = []
    if clear:
        parts.append(f"{clear} with a clear result")
    if almost:
        parts.append(f"{almost} almost at standard")
    if measured:
        parts.append(f"{measured} measured without a pass or fail")
    if not_assessed:
        parts.append(f"{not_assessed} that could not be assessed")
    lead = (f"This video had {evidence['reps_found']} repetition(s) and {total} checks: "
            + ", ".join(parts) + ".")
    if clear == 0 and almost == 0 and measured == 0:
        lead += " " + rules["overall"]["none_assessed"]

    not_assessable = ", ".join(x["criterion"] + " (" + x["source"] + ")"
                               for x in evidence.get("not_assessable_from_side_view", []))
    note = fill(rules["not_assessable_note"], {"list": not_assessable})
    return {"overall": lead, "findings": findings, "not_assessable_note": note}


def print_report(report):
    print(report["overall"])
    print()
    for f in report["findings"]:
        label = f"Rep {f['rep']}" if f["rep"] is not None else "Whole video"
        print(f"{label} | {f['criterion']} | {f['source']} | {f['label'].upper()}")
        print(f"  {f['text']}")
        print(f"  What to do next: {f['advice']}")
        if f["when"]:
            print(f"  When: {f['when']}")
        if f["basis"]:
            print(f"  Based on: {f['basis']}")
        print()
    print(report["not_assessable_note"])


if __name__ == "__main__":
    evidence_file = sys.argv[1] if len(sys.argv) > 1 else "evidence.json"
    evidence = load_json(evidence_file)
    rules = load_json(RULES_FILE)
    print_report(build_report(evidence, rules))