"""GiftFinder PRO 2.6: hybrid recommendations and profile-similarity model."""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from database import connect_db
from recommendation_math import TfidfEncoder, cosine_similarity

INTEREST_TERMS = {
    "Хобби и спорт": "sport hobby fishing outdoor fitness running cycling camping",
    "Книги": "books reading literature fiction science education",
    "Электроника": "electronics gadgets appliances audio gaming smart devices",
    "Кулинария": "cooking baking kitchen food coffee tea gourmet",
    "Впечатления": "experience relax spa travel entertainment culture workshop",
    "Игры": "games boardgames gaming puzzle strategy fun",
    "Красота": "beauty perfume cosmetics skincare grooming care",
    "Дом и уют": "home decor cozy comfort lighting organization plants",
    "Творчество": "art drawing painting craft creativity hobby",
    "Детям": "kids children toys education games creativity",
}
INTEREST_TO_CATEGORIES = {
    "Хобби и спорт": {"Хобби и спорт"},
    "Книги": {"Книги"},
    "Электроника": {"Электроника"},
    "Кулинария": {"Кулинария"},
    "Впечатления": {"Впечатления"},
    "Игры": {"Игры"},
    "Красота": {"Красота"},
    "Дом и уют": {"Дом и уют"},
    "Творчество": {"Творчество"},
    "Детям": {"Детям"},
}
FEATURE_COLUMNS = ["name", "category", "tags_en", "description"]


class GiftRecommender:
    def __init__(self, db_path=None):
        self.db_path = str(db_path or Path(__file__).with_name("gifts.db"))
        self.load_data()

    def _connect(self):
        return connect_db(self.db_path)

    def load_data(self):
        with self._connect() as conn:
            self.gifts = pd.read_sql_query("SELECT * FROM Gifts", conn)
            self.interactions = pd.read_sql_query("SELECT * FROM Interactions", conn)
        for col, default in (("tags_en", ""), ("description", ""), ("gender", "U"),
                             ("min_age", 0), ("max_age", 120), ("image_url", "")):
            if col not in self.gifts:
                self.gifts[col] = default
        if "rating" not in self.interactions:
            self.interactions["rating"] = self.interactions.get("action", pd.Series(dtype=str)).map({"like": 1, "dislike": -1})
        self.gifts["gift_id"] = pd.to_numeric(self.gifts["gift_id"], errors="coerce")
        self.interactions["rating"] = pd.to_numeric(self.interactions["rating"], errors="coerce")

    @staticmethod
    def _safe_text(value):
        return "" if pd.isna(value) else str(value)

    # ---------- Preference matrix and persisted similarity matrix ----------
    def build_preference_matrix(self):
        """Return sparse preference matrix: explicit ratings override implicit favorites.

        Like=1, dislike=-1, favorite=0.5, no action=0. A favorite is used
        only when there is no explicit like/dislike for that profile and gift.
        """
        with self._connect() as conn:
            events = pd.read_sql_query(
                """SELECT i.recipient_id, i.gift_id, i.action, i.rating, i.interaction_id
                   FROM Interactions i
                   JOIN (SELECT recipient_id,gift_id,MAX(interaction_id) AS last_id
                         FROM Interactions WHERE recipient_id IS NOT NULL AND gift_id IS NOT NULL
                         GROUP BY recipient_id,gift_id) latest
                   ON latest.last_id=i.interaction_id
                   WHERE i.recipient_id IS NOT NULL AND i.gift_id IS NOT NULL""", conn)
            favorites = pd.read_sql_query(
                """SELECT DISTINCT recipient_id, gift_id FROM Favorites
                   WHERE recipient_id IS NOT NULL AND gift_id IS NOT NULL""", conn)
        records = []
        if not events.empty:
            events["rating"] = pd.to_numeric(events["rating"], errors="coerce")
            events["rating"] = events["rating"].fillna(events["action"].map({"like": 1, "dislike": -1}))
            events = events.dropna(subset=["rating"])
            records.extend((int(r.recipient_id), int(r.gift_id), float(r.rating)) for r in events.itertuples())
        explicit_pairs = {(r[0], r[1]) for r in records}
        if not favorites.empty:
            for row in favorites.itertuples(index=False):
                pair = (int(row.recipient_id), int(row.gift_id))
                if pair not in explicit_pairs:
                    records.append((pair[0], pair[1], 0.5))
        if not records:
            return csr_matrix((0, 0), dtype=np.float32), [], []
        profile_ids = sorted({r[0] for r in records})
        gift_ids = sorted({r[1] for r in records})
        p_index = {value: i for i, value in enumerate(profile_ids)}
        g_index = {value: i for i, value in enumerate(gift_ids)}
        rows = [p_index[r[0]] for r in records]
        cols = [g_index[r[1]] for r in records]
        data = [r[2] for r in records]
        matrix = csr_matrix((data, (rows, cols)), shape=(len(profile_ids), len(gift_ids)), dtype=np.float32)
        return matrix, profile_ids, gift_ids

    def rebuild_similarity_matrix(self):
        """Persist signed cosine similarities and normalized distances [0, 1]."""
        matrix, profile_ids, _ = self.build_preference_matrix()
        records = []
        if matrix.shape[0] > 1 and matrix.nnz:
            similarities = cosine_similarity(matrix)
            for i, profile_id in enumerate(profile_ids):
                for j, other_id in enumerate(profile_ids):
                    if i == j:
                        continue
                    sim = float(np.clip(similarities[i, j], -1.0, 1.0))
                    # d=(1-sim)/2 maps cosine [-1,1] to distance [0,1].
                    distance = float((1.0 - sim) / 2.0)
                    records.append((profile_id, other_id, sim, distance))
        with self._connect() as conn:
            conn.execute("DELETE FROM RecipientSimilarities")
            conn.executemany(
                """INSERT INTO RecipientSimilarities
                   (profile_id, neighbor_profile_id, similarity, distance, computed_at)
                   VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)""", records)
        return len(records)

    def get_similarity_matrix(self):
        with self._connect() as conn:
            pairs = pd.read_sql_query(
                "SELECT profile_id, neighbor_profile_id, similarity, distance FROM RecipientSimilarities ORDER BY profile_id, neighbor_profile_id", conn)
        if pairs.empty:
            return pd.DataFrame()
        return pairs.pivot(index="profile_id", columns="neighbor_profile_id", values="similarity").fillna(0)

    def get_preference_matrix(self):
        """Dense display view of the sparse profile-by-gift preference matrix."""
        matrix, profile_ids, gift_ids = self.build_preference_matrix()
        if not profile_ids or not gift_ids:
            return pd.DataFrame()
        return pd.DataFrame(matrix.toarray(), index=profile_ids, columns=gift_ids)

    def get_similarity_matrix_full(self):
        """Return a square profile similarity matrix, including zero-similarity pairs."""
        _, profile_ids, _ = self.build_preference_matrix()
        if not profile_ids:
            return pd.DataFrame()
        result = pd.DataFrame(0.0, index=profile_ids, columns=profile_ids)
        for profile_id in profile_ids:
            result.loc[profile_id, profile_id] = 1.0
        with self._connect() as conn:
            pairs = pd.read_sql_query(
                "SELECT profile_id, neighbor_profile_id, similarity FROM RecipientSimilarities", conn)
        for row in pairs.itertuples(index=False):
            if row.profile_id in result.index and row.neighbor_profile_id in result.columns:
                result.loc[row.profile_id, row.neighbor_profile_id] = float(row.similarity)
        return result

    def get_distance_matrix(self):
        """Distance matrix d=(1-similarity)/2; diagonal is zero."""
        similarities = self.get_similarity_matrix_full()
        if similarities.empty:
            return similarities
        # Signed cosine similarity is in [-1, 1], so normalize distance to [0, 1].
        distances = (1.0 - similarities) / 2.0
        for profile_id in distances.index:
            distances.loc[profile_id, profile_id] = 0.0
        return distances

    def matrix_summary(self):
        matrix, profile_ids, gift_ids = self.build_preference_matrix()
        possible = matrix.shape[0] * matrix.shape[1]
        density = (matrix.nnz / possible) if possible else 0.0
        with self._connect() as conn:
            similarity_count = conn.execute("SELECT COUNT(*) FROM RecipientSimilarities").fetchone()[0]
        return {"profiles": len(profile_ids), "gifts": len(gift_ids), "ratings": int(matrix.nnz),
                "density": density, "similarity_pairs": int(similarity_count)}

    # ---------- Feedback and favorites ----------
    def save_feedback(self, user_id, recipient_id, gift_id, action):
        if action not in {"like", "dislike"}:
            raise ValueError("action должен быть 'like' или 'dislike'")
        rating = 1 if action == "like" else -1
        with self._connect() as conn:
            conn.execute("DELETE FROM Interactions WHERE user_id=? AND recipient_id=? AND gift_id=?",
                         (int(user_id), int(recipient_id), int(gift_id)))
            conn.execute("INSERT INTO Interactions (user_id,recipient_id,gift_id,action,rating,created_at) VALUES (?,?,?,?,?,CURRENT_TIMESTAMP)",
                         (int(user_id), int(recipient_id), int(gift_id), action, rating))
        self.load_data()
        self.rebuild_similarity_matrix()

    def add_favorite(self, user_id, recipient_id, gift_id):
        with self._connect() as conn:
            conn.execute("INSERT OR IGNORE INTO Favorites(user_id,recipient_id,gift_id) VALUES(?,?,?)",
                         (int(user_id), int(recipient_id), int(gift_id)))
        self.rebuild_similarity_matrix()
        self.load_data()

    def remove_favorite(self, user_id, recipient_id, gift_id):
        with self._connect() as conn:
            conn.execute("DELETE FROM Favorites WHERE user_id=? AND recipient_id=? AND gift_id=?",
                         (int(user_id), int(recipient_id), int(gift_id)))
        self.rebuild_similarity_matrix()
        self.load_data()

    def is_favorite(self, user_id, recipient_id, gift_id):
        with self._connect() as conn:
            return conn.execute("SELECT 1 FROM Favorites WHERE user_id=? AND recipient_id=? AND gift_id=?",
                                (int(user_id), int(recipient_id), int(gift_id))).fetchone() is not None

    def get_favorites(self, user_id, recipient_id):
        with self._connect() as conn:
            return pd.read_sql_query("""SELECT g.* FROM Favorites f JOIN Gifts g ON g.gift_id=f.gift_id
                WHERE f.user_id=? AND f.recipient_id=? ORDER BY f.created_at DESC""", conn,
                params=(int(user_id), int(recipient_id)))

    # ---------- Catalogue ----------
    def get_catalog(self, max_budget=None, category=None, gender=None, age=None, search=""):
        gifts = self.gifts.copy()
        gifts["price"] = pd.to_numeric(gifts["price"], errors="coerce")
        gifts = gifts[gifts["price"].notna()]
        if max_budget is not None:
            gifts = gifts[gifts["price"] <= float(max_budget)]
        if category and category != "Все категории":
            gifts = gifts[gifts["category"] == category]
        if gender in {"M", "F"}:
            gifts = gifts[gifts["gender"].fillna("U").isin([gender, "U"])]
        if age is not None:
            gifts = gifts[(pd.to_numeric(gifts["min_age"], errors="coerce").fillna(0) <= int(age)) &
                          (pd.to_numeric(gifts["max_age"], errors="coerce").fillna(120) >= int(age))]
        if search.strip() and not gifts.empty:
            cols = [c for c in FEATURE_COLUMNS if c in gifts]
            mask = gifts[cols].fillna("").astype(str).agg(" ".join, axis=1).str.contains(search.strip(), case=False, regex=False)
            gifts = gifts[mask]
        return gifts.sort_values("price").reset_index(drop=True)

    @staticmethod
    def marketplace_links(name):
        query = urllib.parse.quote_plus(str(name or "").strip())
        return {"wb_link": f"https://www.wildberries.ru/catalog/0/search.aspx?search={query}",
                "ozon_link": f"https://www.ozon.ru/search/?text={query}",
                "google_link": f"https://www.google.com/search?q={query}+купить"}

    def _latest_profile_ratings(self, recipient_id):
        with self._connect() as conn:
            return pd.read_sql_query(
                """SELECT i.recipient_id, i.gift_id,
                          COALESCE(i.rating, CASE i.action WHEN 'like' THEN 1 WHEN 'dislike' THEN -1 END) AS rating
                   FROM Interactions i
                   JOIN (SELECT recipient_id,gift_id,MAX(interaction_id) AS last_id
                         FROM Interactions GROUP BY recipient_id,gift_id) latest
                   ON latest.last_id=i.interaction_id WHERE i.recipient_id=?""", conn,
                params=(int(recipient_id),))

    def _neighbor_scores(self, recipient_id, candidate_ids):
        """Weighted collaborative score from positively similar profiles only."""
        with self._connect() as conn:
            neighbors = pd.read_sql_query(
                "SELECT neighbor_profile_id, similarity FROM RecipientSimilarities WHERE profile_id=? AND similarity>0.05 ORDER BY similarity DESC",
                conn, params=(int(recipient_id),))
            if neighbors.empty:
                return {}
            ids = neighbors["neighbor_profile_id"].astype(int).tolist()
            placeholders = ",".join("?" for _ in ids)
            ratings = pd.read_sql_query(
                f"""SELECT recipient_id, gift_id, rating FROM (
                      SELECT i.recipient_id, i.gift_id,
                             COALESCE(i.rating, CASE i.action WHEN 'like' THEN 1 WHEN 'dislike' THEN -1 END) AS rating
                      FROM Interactions i
                      JOIN (SELECT recipient_id,gift_id,MAX(interaction_id) AS last_id
                            FROM Interactions GROUP BY recipient_id,gift_id) latest
                      ON latest.last_id=i.interaction_id
                      WHERE i.recipient_id IN ({placeholders})
                      UNION ALL
                      SELECT f.recipient_id, f.gift_id, 0.5 AS rating
                      FROM Favorites f
                      WHERE f.recipient_id IN ({placeholders})
                        AND NOT EXISTS (SELECT 1 FROM Interactions i2
                                        WHERE i2.recipient_id=f.recipient_id AND i2.gift_id=f.gift_id)
                    )""", conn, params=ids + ids)
        if ratings.empty:
            return {}
        weight_map = dict(zip(neighbors.neighbor_profile_id.astype(int), neighbors.similarity.astype(float)))
        ratings = ratings[ratings["gift_id"].isin([int(x) for x in candidate_ids])].copy()
        scores = {}
        for gift_id, group in ratings.groupby("gift_id"):
            weights = group["recipient_id"].astype(int).map(weight_map).fillna(0).to_numpy(dtype=float)
            values = pd.to_numeric(group["rating"], errors="coerce").fillna(0).to_numpy(dtype=float)
            denom = float(weights.sum())
            if denom > 0:
                weighted_rating = float(np.dot(weights, values) / denom)  # [-1, 1]
                # Preserve neutral evidence as 0.5; negative neighbor ratings lower score.
                scores[int(gift_id)] = float(np.clip((weighted_rating + 1.0) / 2.0, 0.0, 1.0))
        return scores

    def hybrid_recommend(self, user_id, recipient_id, max_budget, limit=8, category=None, search=""):
        """Hybrid ranking with explicit interest alignment, feedback, CF and transparent reasons.

        Match percent is a normalized ranking score, not a probability or model accuracy.
        """
        with self._connect() as conn:
            rows = pd.read_sql_query("SELECT * FROM Recipients WHERE recipient_id=? AND user_id=?", conn,
                                     params=(int(recipient_id), int(user_id)))
        if rows.empty or self.gifts.empty:
            return pd.DataFrame()
        recipient = rows.iloc[0]
        budget = float(max_budget) if max_budget is not None else 1_000_000.0
        if budget <= 0:
            budget = 1_000_000.0

        gifts = self.gifts.copy()
        gifts["price"] = pd.to_numeric(gifts["price"], errors="coerce")
        gifts = gifts[gifts["price"].notna() & (gifts["price"] <= budget)].copy()
        if category and category != "Все категории":
            gifts = gifts[gifts["category"] == category].copy()
        if search.strip() and not gifts.empty:
            text = gifts.reindex(columns=FEATURE_COLUMNS, fill_value="").fillna("").astype(str).agg(" ".join, axis=1)
            gifts = gifts[text.str.contains(search.strip(), case=False, regex=False)].copy()
        gender = self._safe_text(recipient.get("gender", "U"))
        if gender in {"M", "F"}:
            gifts = gifts[gifts["gender"].fillna("U").isin([gender, "U"])].copy()
        age = pd.to_numeric(pd.Series([recipient.get("age")]), errors="coerce").iloc[0]
        if pd.notna(age):
            gifts = gifts[(pd.to_numeric(gifts["min_age"], errors="coerce").fillna(0) <= age) &
                          (pd.to_numeric(gifts["max_age"], errors="coerce").fillna(120) >= age)].copy()
        history = self._latest_profile_ratings(recipient_id)
        evaluated_ids = set(history["gift_id"].astype(int)) if not history.empty else set()
        gifts = gifts[~gifts["gift_id"].astype(int).isin(evaluated_ids)].copy()
        if gifts.empty:
            return pd.DataFrame()

        interests = [part.strip() for part in self._safe_text(recipient.get("interests", "")).split(",") if part.strip()]
        mapped_categories = set()
        for interest in interests:
            mapped_categories.update(INTEREST_TO_CATEGORIES.get(interest, set()))
        profile_text = " ".join(INTEREST_TERMS.get(part, part.lower()) for part in interests)
        all_features = self.gifts.reindex(columns=FEATURE_COLUMNS, fill_value="").fillna("").astype(str).agg(" ".join, axis=1)
        gifts["_features"] = gifts.reindex(columns=FEATURE_COLUMNS, fill_value="").fillna("").astype(str).agg(" ".join, axis=1)

        # Content similarity is complemented by an explicit category match. This avoids
        # accidental category matches caused by generic words in product descriptions.
        vectorizer = TfidfEncoder().fit(all_features.tolist())
        candidate_vectors = vectorizer.transform(gifts["_features"].tolist())
        profile_vector = vectorizer.transform([profile_text])
        lexical = cosine_similarity(profile_vector, candidate_vectors).ravel()
        gifts["content_score"] = np.clip(lexical, 0.0, 1.0)
        if mapped_categories:
            gifts["category_score"] = gifts["category"].isin(mapped_categories).astype(float)
            # Category match is the main direct-interest signal; TF-IDF differentiates
            # products inside that category. Unrelated categories retain only a tiny
            # lexical score and cannot outrank a direct category match by accident.
            lexical_scores = gifts["content_score"].to_numpy(dtype=float)
            category_scores = gifts["category_score"].to_numpy(dtype=float)
            gifts["content_score"] = np.where(
                category_scores > 0,
                0.75 + 0.25 * lexical_scores,
                np.minimum(0.20, 0.20 * lexical_scores),
            )
        else:
            gifts["category_score"] = 0.0

        liked = history.loc[history["rating"] > 0, "gift_id"].astype(int).tolist() if not history.empty else []
        disliked = history.loc[history["rating"] < 0, "gift_id"].astype(int).tolist() if not history.empty else []
        liked_sim = np.zeros(len(gifts), dtype=float)
        disliked_sim = np.zeros(len(gifts), dtype=float)
        if liked or disliked:
            if liked:
                liked_rows = self.gifts[self.gifts["gift_id"].astype(int).isin(liked)]
                liked_text = liked_rows.reindex(columns=FEATURE_COLUMNS, fill_value="").fillna("").astype(str).agg(" ".join, axis=1).tolist()
                if liked_text:
                    liked_sim = cosine_similarity(candidate_vectors, vectorizer.transform(liked_text)).max(axis=1)
            if disliked:
                disliked_rows = self.gifts[self.gifts["gift_id"].astype(int).isin(disliked)]
                disliked_text = disliked_rows.reindex(columns=FEATURE_COLUMNS, fill_value="").fillna("").astype(str).agg(" ".join, axis=1).tolist()
                if disliked_text:
                    disliked_sim = cosine_similarity(candidate_vectors, vectorizer.transform(disliked_text)).max(axis=1)
            gifts["feedback_score"] = np.clip(0.5 + 0.5 * (liked_sim - disliked_sim), 0.0, 1.0)
        else:
            gifts["feedback_score"] = np.nan

        self.rebuild_similarity_matrix()
        cf_scores = self._neighbor_scores(recipient_id, gifts["gift_id"].astype(int).tolist())
        gifts["cf_score"] = gifts["gift_id"].astype(int).map(cf_scores).astype(float)
        # Budget is a soft preference, not a proxy for relevance: a mid-budget item
        # scores better than an arbitrarily cheapest item, while all candidates stay <= cap.
        target_price = 0.65 * budget
        gifts["budget_score"] = np.clip(1.0 - (gifts["price"] - target_price).abs() / max(target_price, 1.0), 0.0, 1.0)

        # CF is intentionally weaker than direct interests and personal feedback.
        base_weights = {"content_score": 0.55, "cf_score": 0.20, "feedback_score": 0.20, "budget_score": 0.05}
        final_scores, evidence_sources, reasons, cf_supports = [], [], [], []
        for _, row in gifts.iterrows():
            components = []
            if interests:
                components.append(("content_score", base_weights["content_score"], float(row["content_score"])))
            if pd.notna(row["cf_score"]):
                components.append(("cf_score", base_weights["cf_score"], float(row["cf_score"])))
            if not history.empty:
                components.append(("feedback_score", base_weights["feedback_score"], float(row["feedback_score"])))
            # Budget is always a small tie-breaker, never the only personalization signal.
            if components:
                components.append(("budget_score", base_weights["budget_score"], float(row["budget_score"])))
            if components:
                total_weight = sum(weight for _, weight, _ in components)
                score = sum(weight * value for _, weight, value in components) / total_weight
            else:
                # Cold start: no interests/ratings/neighbor evidence. Do not invent
                # personalization; rank a neutral starter assortment by category balance/price.
                score = 0.30 + 0.05 * float(row["budget_score"])
            final_scores.append(float(np.clip(score, 0.0, 1.0)))
            src, why = [], []
            if interests and row["content_score"] >= 0.35:
                src.append("интересы")
                why.append("категория или описание соответствует интересам получателя")
            elif mapped_categories and row["category_score"] == 0:
                why.append("не относится напрямую к указанным интересам")
            if pd.notna(row["cf_score"]):
                src.append("похожие профили")
                if row["cf_score"] >= 0.65:
                    why.append("положительно оценён похожими получателями")
                elif row["cf_score"] <= 0.35:
                    why.append("похожие получатели чаще отклоняли этот товар")
            if not history.empty and row["feedback_score"] >= 0.62:
                src.append("история оценок")
                why.append("похож на товары, которые ранее понравились получателю")
            if row["budget_score"] >= 0.5:
                why.append("цена соответствует заданному бюджету")
            if not interests and history.empty and pd.isna(row["cf_score"]):
                src.append("холодный старт")
                why.append("персональных данных пока недостаточно; показан нейтральный вариант из каталога")
            if not why:
                why.append("прошёл ограничения по бюджету, возрасту и доступности")
            evidence_sources.append(", ".join(src) if src else "ограничения и базовый рейтинг")
            reasons.append("Рекомендован потому, что " + "; ".join(why) + ".")
            cf_supports.append(float(row["cf_score"]) if pd.notna(row["cf_score"]) else np.nan)

        gifts["final_score"] = final_scores
        gifts["match_percent"] = [int(round(value * 100)) for value in final_scores]
        gifts["recommendation_source"] = evidence_sources
        gifts["reason"] = reasons
        gifts = gifts.sort_values(["final_score", "content_score", "budget_score", "price"],
                                  ascending=[False, False, False, True], kind="stable")
        result = gifts.head(max(1, int(limit))).copy()
        result["recipient_name"] = self._safe_text(recipient.get("name"))
        result["recipient_age"] = recipient.get("age")
        result["recipient_interests"] = self._safe_text(recipient.get("interests"))
        links = result["name"].apply(self.marketplace_links)
        for key in ("wb_link", "ozon_link", "google_link"):
            result[key] = links.apply(lambda value: value[key])
        with self._connect() as conn:
            saved = {r[0] for r in conn.execute("SELECT gift_id FROM Favorites WHERE user_id=? AND recipient_id=?", (int(user_id), int(recipient_id)))}
        result["is_favorite"] = result["gift_id"].isin(saved)
        return result.drop(columns=["_features"], errors="ignore").reset_index(drop=True)

    def get_profile_neighbors(self, recipient_id, min_similarity=0.0):
        """Return similar profiles with similarity, distance and number of shared ratings."""
        self.rebuild_similarity_matrix()
        with self._connect() as conn:
            neighbors = pd.read_sql_query(
                """SELECT r.recipient_id, r.name, rs.similarity, rs.distance
                   FROM RecipientSimilarities rs
                   JOIN Recipients r ON r.recipient_id=rs.neighbor_profile_id
                   WHERE rs.profile_id=? AND rs.similarity>?
                   ORDER BY rs.similarity DESC""", conn,
                params=(int(recipient_id), float(min_similarity)))
            if neighbors.empty:
                return neighbors
            # Count shared item IDs for each neighbor (not merely total ratings).
            own = {int(row[0]) for row in conn.execute(
                "SELECT DISTINCT gift_id FROM Interactions WHERE recipient_id=?", (int(recipient_id),))}
            shared_counts = []
            for neighbor_id in neighbors['recipient_id'].astype(int):
                other = {int(row[0]) for row in conn.execute(
                    "SELECT DISTINCT gift_id FROM Interactions WHERE recipient_id=?", (int(neighbor_id),))}
                shared_counts.append(len(own & other))
            neighbors['shared_ratings'] = shared_counts
        return neighbors

    def get_neighbor_gift_recommendations(self, recipient_id, max_budget=100000, limit=10):
        """Explain concrete unseen gifts positively rated by similar profiles."""
        self.rebuild_similarity_matrix()
        with self._connect() as conn:
            neighbors = pd.read_sql_query(
                "SELECT neighbor_profile_id, similarity FROM RecipientSimilarities WHERE profile_id=? AND similarity>0 ORDER BY similarity DESC",
                conn, params=(int(recipient_id),))
            own_rated = {int(row[0]) for row in conn.execute(
                "SELECT DISTINCT gift_id FROM Interactions WHERE recipient_id=?", (int(recipient_id),))}
            if neighbors.empty:
                return pd.DataFrame()
            ids = neighbors['neighbor_profile_id'].astype(int).tolist()
            placeholders = ','.join('?' for _ in ids)
            ratings = pd.read_sql_query(
                f"""SELECT i.recipient_id, i.gift_id, i.rating, r.name AS neighbor_name
                    FROM Interactions i JOIN Recipients r ON r.recipient_id=i.recipient_id
                    JOIN (SELECT recipient_id,gift_id,MAX(interaction_id) AS last_id
                          FROM Interactions GROUP BY recipient_id,gift_id) latest
                    ON latest.last_id=i.interaction_id
                    WHERE i.recipient_id IN ({placeholders}) AND i.rating>0""", conn, params=ids)
            if ratings.empty:
                return pd.DataFrame()
            ratings = ratings[~ratings['gift_id'].astype(int).isin(own_rated)]
            if ratings.empty:
                return pd.DataFrame()
            weights = dict(zip(neighbors.neighbor_profile_id.astype(int), neighbors.similarity.astype(float)))
            ratings['weight'] = ratings['recipient_id'].astype(int).map(weights).fillna(0.0)
            grouped = ratings.groupby('gift_id').agg(
                cf_weight=('weight', 'sum'),
                neighbor_count=('recipient_id', 'nunique'),
                neighbor_names=('neighbor_name', lambda x: ', '.join(sorted(set(map(str, x))))))
            grouped['cf_score'] = (grouped['cf_weight'] / grouped['neighbor_count'].clip(lower=1)).clip(0, 1)
            gifts = self.gifts[self.gifts['gift_id'].astype(int).isin(grouped.index)].copy()
            gifts = gifts[pd.to_numeric(gifts['price'], errors='coerce').fillna(float('inf')) <= float(max_budget)]
            target = conn.execute("SELECT gender, age FROM Recipients WHERE recipient_id=?", (int(recipient_id),)).fetchone()
            if target:
                target_gender, target_age = target
                if target_gender in {"M", "F"}:
                    gifts = gifts[gifts['gender'].fillna('U').isin([target_gender, 'U'])]
                if target_age is not None:
                    gifts = gifts[(pd.to_numeric(gifts['min_age'], errors='coerce').fillna(0) <= int(target_age)) &
                                  (pd.to_numeric(gifts['max_age'], errors='coerce').fillna(120) >= int(target_age))]
            if gifts.empty:
                return pd.DataFrame()
            gifts = gifts.join(grouped, on='gift_id').sort_values(['cf_score', 'neighbor_count'], ascending=False).head(int(limit))
            gifts['recommendation_source'] = 'Оценки похожих получателей'
            gifts['reason'] = gifts.apply(lambda row: f"Подарок понравился похожим получателям: {row['neighbor_names']}. Сходство учитывается с весом в алгоритме.", axis=1)
            return gifts.reset_index(drop=True)

    def create_demo_profiles(self):
        """Create a reproducible, clearly labelled demo cohort to demonstrate CF."""
        with self._connect() as conn:
            # Remove only profiles generated by this demo helper; real profiles are untouched.
            old_ids = [int(row[0]) for row in conn.execute(
                "SELECT recipient_id FROM Recipients WHERE is_demo=1").fetchall()]
            for rid in old_ids:
                conn.execute("DELETE FROM Recipients WHERE recipient_id=?", (rid,))
            profiles = [
                ('[ТЕСТ] Алексей', 'M', 28, 'Электроника, Хобби и спорт'),
                ('[ТЕСТ] Мария', 'F', 26, 'Электроника, Книги'),
                ('[ТЕСТ] Ирина', 'F', 31, 'Книги, Творчество'),
            ]
            ids = []
            for name, gender, age, interests in profiles:
                cur = conn.execute(
                    "INSERT INTO Recipients(user_id,name,gender,age,interests,is_demo) VALUES(1,?,?,?,?,1)",
                    (name, gender, age, interests))
                ids.append(int(cur.lastrowid))
            gift_rows = conn.execute("SELECT gift_id FROM Gifts ORDER BY gift_id LIMIT 8").fetchall()
            gift_ids = [int(row[0]) for row in gift_rows]
            if len(gift_ids) < 7:
                raise RuntimeError('Для демонстрации нужно не менее 7 товаров в каталоге.')
            # Алексей и Мария разделяют положительные/отрицательные оценки; Мария
            # дополнительно любит товар, который Алексей ещё не оценивал.
            patterns = [
                [(gift_ids[0], 'like'), (gift_ids[1], 'dislike'), (gift_ids[2], 'like')],
                [(gift_ids[0], 'like'), (gift_ids[1], 'dislike'), (gift_ids[2], 'like'), (gift_ids[4], 'like')],
                [(gift_ids[5], 'like'), (gift_ids[6], 'like'), (gift_ids[1], 'like')],
            ]
            for rid, pattern in zip(ids, patterns):
                for gid, action in pattern:
                    rating = 1 if action == 'like' else -1
                    conn.execute(
                        "INSERT INTO Interactions(user_id,recipient_id,gift_id,action,rating,created_at) VALUES(1,?,?,?,?,CURRENT_TIMESTAMP)",
                        (rid, gid, action, rating))
        self.load_data()
        self.rebuild_similarity_matrix()
        return ids

    def remove_demo_profiles(self):
        with self._connect() as conn:
            ids = [int(row[0]) for row in conn.execute(
                "SELECT recipient_id FROM Recipients WHERE is_demo=1").fetchall()]
            for rid in ids:
                conn.execute("DELETE FROM Recipients WHERE recipient_id=?", (rid,))
        self.load_data()
        self.rebuild_similarity_matrix()
        return len(ids)

    def update_recipient(self, recipient_id, name, gender, age, interests):
        with self._connect() as conn:
            cur = conn.execute("UPDATE Recipients SET name=?, gender=?, age=?, interests=? WHERE recipient_id=?",
                               (name.strip(), gender, int(age), ", ".join(interests) if isinstance(interests, (list, tuple)) else str(interests), int(recipient_id)))
            return cur.rowcount > 0

    def delete_recipient(self, recipient_id):
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM Recipients WHERE recipient_id=?", (int(recipient_id),))
            deleted = cur.rowcount > 0
        self.load_data()
        self.rebuild_similarity_matrix()
        return deleted

    def add_catalog_product(self, product):
        name = str(product.get("name") or "").strip()
        if not name:
            raise ValueError("У товара должно быть название")
        product_url = str(product.get("product_url") or "").strip()
        try:
            price = float(product.get("price")) if product.get("price") not in (None, "") else None
        except (TypeError, ValueError):
            price = None
        with self._connect() as conn:
            if product_url:
                existing = conn.execute("SELECT gift_id FROM Gifts WHERE product_url=?", (product_url,)).fetchone()
                if existing:
                    return int(existing[0]), False
            existing = conn.execute("SELECT gift_id FROM Gifts WHERE lower(name)=lower(?)", (name,)).fetchone()
            if existing:
                return int(existing[0]), False
            next_id = int(conn.execute("SELECT COALESCE(MAX(gift_id),0)+1 FROM Gifts").fetchone()[0])
            conn.execute("""INSERT INTO Gifts (gift_id,name,category,tags_en,gender,price,description,image_url,min_age,max_age,source,product_url,updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)""",
                (next_id, name, str(product.get("category") or "Из интернета"), str(product.get("tags_en") or name.lower()),
                 "U", price, str(product.get("description") or product.get("price_text") or "Товар найден в интернет-магазине"),
                 str(product.get("image_url") or ""), 0, 120, "online", product_url))
        self.load_data()
        return next_id, True

    @staticmethod
    def search_online_products(query, api_key=None, limit=12):
        if not api_key or not str(query).strip():
            return []
        params = urllib.parse.urlencode({"engine": "google_shopping", "q": str(query).strip(),
                                         "api_key": str(api_key), "hl": "ru", "gl": "ru", "num": int(limit)})
        request = urllib.request.Request("https://serpapi.com/search.json?" + params,
                                         headers={"User-Agent": "GiftFinderPRO/2.5"})
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError("Поиск недоступен. Проверьте соединение и ключ SerpAPI.") from None
        if not isinstance(payload, dict) or payload.get("error"):
            raise RuntimeError("SerpAPI не выполнил запрос. Проверьте ключ и лимит запросов.")
        results = []
        for item in payload.get("shopping_results", [])[:int(limit)]:
            label = str(item.get("price") or "")
            if not re.search(r"₽|руб|RUB", label, re.I):
                continue
            try:
                price = float(item.get("extracted_price"))
            except (TypeError, ValueError):
                match = re.search(r"\d[\d\s]*(?:[.,]\d{1,2})?", label)
                if not match:
                    continue
                price = float("".join(match[0].split()).replace(",", "."))
            if not np.isfinite(price) or price <= 0:
                continue
            results.append({"name": item.get("title") or "Товар без названия", "price": price,
                            "price_text": item.get("price") or "Цена не указана", "source_name": item.get("source") or "Интернет-магазин",
                            "product_url": item.get("link") or item.get("product_link") or "",
                            "image_url": item.get("thumbnail") or "", "description": item.get("snippet") or "Найдено через Google Shopping"})
        return results
