from pathlib import Path
import math
import shutil
import tempfile

import pandas as pd
from database import connect_db, init_db
from recommender import GiftRecommender

SOURCE = Path(__file__).with_name("gifts.db")


def main():
    with connect_db(SOURCE) as conn:
        targets = conn.execute("""SELECT recipient_id, gift_id FROM Interactions
            WHERE interaction_id IN (SELECT MAX(interaction_id) FROM Interactions
            GROUP BY recipient_id,gift_id) AND rating=1 ORDER BY recipient_id,gift_id""").fetchall()
    results = []
    skipped = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "gifts.db"
        for recipient, gift in targets:
            shutil.copyfile(SOURCE, path)
            init_db(path)
            with connect_db(path) as conn:
                args = (recipient, gift)
                conn.execute("DELETE FROM Interactions WHERE recipient_id=? AND gift_id=?", args)
                conn.execute("DELETE FROM Favorites WHERE recipient_id=? AND gift_id=?", args)
            model = GiftRecommender(path)
            rows = model.hybrid_recommend(1, recipient, 100000, limit=len(model.gifts))
            if rows.empty or gift not in set(rows.gift_id):
                skipped.append(args)
                continue
            for name, score in (("Гибридная", "final_score"), ("По контенту", "content_score"),
                                ("По бюджету", "budget_score"), ("По соседям", "cf_score")):
                ranked = rows.dropna(subset=[score]).sort_values([score, "price", "gift_id"], ascending=[False, True, True])
                if score == "final_score":
                    ranked = rows
                ids = ranked.gift_id.tolist()
                rank = ids.index(gift) + 1 if gift in ids else None
                results.append(dict(method=name, recipient=recipient, gift=gift, candidates=len(rows),
                                    ranked=len(ids), rank=rank, hit5=int(rank is not None and rank <= 5),
                                    hit10=int(rank is not None and rank <= 10),
                                    ndcg10=1 / math.log2(rank + 1) if rank is not None and rank <= 10 else 0))
    if not results:
        raise SystemExit("Нет подходящих лайков для проверки. CSV оставлен без изменений.")
    df = pd.DataFrame(results)
    df.to_csv(SOURCE.with_name("evaluation.csv"), index=False, encoding="utf-8-sig")
    print("Targets", len(targets), "skipped", skipped)
    print(df.groupby("method")[["hit5","hit10","ndcg10","ranked"]].agg(["sum","mean"]).round(4))
    print(df.groupby(["method","recipient"]).hit10.agg(["sum","count"]))
    print(df.candidates.min(),df.candidates.max())


if __name__ == "__main__":
    main()
