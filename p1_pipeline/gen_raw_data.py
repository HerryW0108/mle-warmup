# gen_raw_data.py —— 生成练习用的合成原始数据(项目一的输入)
# 只用 Python 标准库,无需安装任何依赖。
# 用法: python gen_raw_data.py --out data/raw --seed 42
import argparse, csv, json, os, random
from datetime import datetime, timedelta


def main():
    ap = argparse.ArgumentParser(description="Generate synthetic raw logs for the pipeline exercise")
    ap.add_argument("--out", default="data/raw", help="output directory")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-users", type=int, default=40)
    ap.add_argument("--n-tasks", type=int, default=600)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    base = datetime(2026, 3, 1)

    # ---------- users.csv ----------
    users = []
    for i in range(args.n_users):
        users.append({
            "user_id": f"u{i:03d}",
            "signup_date": (base - timedelta(days=rng.randint(10, 200))).date().isoformat(),
            "plan_tier": rng.choice(["free", "pro", "pro", "team"]),
        })
    with open(f"{args.out}/users.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["user_id", "signup_date", "plan_tier"])
        w.writeheader(); w.writerows(users)

    # ---------- tasks.csv ----------
    tasks = []
    for j in range(args.n_tasks):
        created = base + timedelta(hours=rng.randint(0, 24 * 60))
        est = round(rng.uniform(0.5, 16.0), 1)
        due = created + timedelta(hours=est * rng.uniform(1.2, 6.0))
        tasks.append({
            "task_id": f"t{j:05d}",
            "user_id": rng.choice(users)["user_id"],
            "created_at": created.isoformat(),
            "due_at": due.isoformat() if rng.random() > 0.03 else "",
            "estimated_hours": est,
            "priority": rng.choice(["low", "med", "med", "high"]),
        })
    for _ in range(8):
        tasks.append(dict(rng.choice(tasks)))
    rng.shuffle(tasks)
    with open(f"{args.out}/tasks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tasks[0].keys()))
        w.writeheader(); w.writerows(tasks)

    # ---------- events.jsonl ----------
    events, eid = [], 0
    def emit(task, etype, ts, payload=None):
        nonlocal eid
        events.append({
            "event_id": f"e{eid:06d}", "task_id": task["task_id"], "user_id": task["user_id"],
            "event_type": etype, "ts": ts.isoformat(), "payload": payload or {},
        }); eid += 1

    for t in tasks[: args.n_tasks]:
        if rng.random() < 0.05:
            continue
        cur = datetime.fromisoformat(t["created_at"])
        emit(t, "task_created", cur)
        if rng.random() < 0.9:
            cur += timedelta(hours=rng.uniform(0.1, 48)); emit(t, "task_started", cur)
            for _ in range(rng.randint(0, 2)):
                if rng.random() < 0.35 and t["due_at"]:
                    cur += timedelta(hours=rng.uniform(1, 24))
                    new_due = datetime.fromisoformat(t["due_at"]) + timedelta(hours=rng.uniform(4, 72))
                    emit(t, "task_rescheduled", cur, {"new_due_at": new_due.isoformat()})
            r = rng.random()
            if r < 0.70:
                cur += timedelta(hours=float(t["estimated_hours"]) * rng.uniform(0.6, 2.2))
                emit(t, "task_completed", cur)
            elif r < 0.85:
                cur += timedelta(hours=rng.uniform(1, 120)); emit(t, "task_abandoned", cur)

    for _ in range(12):
        fake = {"task_id": f"t9{rng.randint(1000,9999)}", "user_id": rng.choice(users)["user_id"]}
        emit(fake, "task_started", base + timedelta(hours=rng.randint(0, 900)))
    for _ in range(6):
        events.append(dict(rng.choice(events)))
    rng.shuffle(events)

    with open(f"{args.out}/events.jsonl", "w") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")

    print(json.dumps({"users": len(users), "tasks_rows": len(tasks),
                      "events_rows": len(events), "out": args.out}))


if __name__ == "__main__":
    main()

