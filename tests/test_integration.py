"""Regression tests for the combined CSR, SQLite and recommendation paths."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.sparse import csr_matrix, isspmatrix_csr

from database import connect_db, init_db
from recommendation_math import cosine_similarity
from recommender import GiftRecommender


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "gifts.db"

    def test_sparse_cosine_matches_dense_with_empty_row(self):
        x = np.array([[1, 0, -.5], [0, 0, 0], [-1, 0, .5]])
        r = csr_matrix(x)
        np.testing.assert_allclose(cosine_similarity(r), cosine_similarity(x))
        np.testing.assert_allclose(cosine_similarity(r, x[:1]), [[1], [0], [-1]])
        self.assertEqual(cosine_similarity(csr_matrix((0, 0))).shape, (0, 0))

    def test_csr_and_pair_storage(self):
        init_db(self.db)
        m = GiftRecommender(self.db)
        self.assertTrue(isspmatrix_csr(m.build_preference_matrix()[0]))
        ids = m.create_demo_profiles()
        matrix, profiles, gifts = m.build_preference_matrix()
        self.assertTrue(isspmatrix_csr(matrix))
        self.assertEqual(matrix.nnz, 10)
        self.assertEqual(profiles, ids)
        self.assertEqual(matrix.shape, (3, len(gifts)))
        self.assertEqual(m.rebuild_similarity_matrix(), 6)
        np.testing.assert_allclose(m.get_similarity_matrix_full(), cosine_similarity(matrix))

    def test_empty_hybrid_search(self):
        init_db(self.db)
        m = GiftRecommender(self.db)
        rid = m.create_demo_profiles()[0]
        self.assertTrue(m.hybrid_recommend(1, rid, 1, search="чай").empty)
        self.assertTrue(m.hybrid_recommend(1, rid, 5000, category="missing", search="чай").empty)

    def test_legacy_demo_and_foreign_keys(self):
        with connect_db(self.db) as c:
            c.executescript("""
            CREATE TABLE Recipients(recipient_id INTEGER PRIMARY KEY, user_id INTEGER,
                name TEXT, gender TEXT, age INTEGER, interests TEXT, is_demo INTEGER DEFAULT 0);
            INSERT INTO Recipients VALUES(1,0,'demo','U',25,'',1),(2,1,'[ТЕСТ] Реальный','U',25,'',0);
            CREATE TABLE Interactions(interaction_id INTEGER PRIMARY KEY, user_id INTEGER,
                recipient_id INTEGER, gift_id INTEGER, action TEXT);
            INSERT INTO Interactions VALUES(1,0,1,1,'like');
            """)
        init_db(self.db)
        init_db(self.db)
        with connect_db(self.db) as c:
            self.assertEqual(c.execute("SELECT user_id,rating FROM Interactions").fetchall(), [(1, 1)])
            self.assertEqual(c.execute("PRAGMA foreign_key_check").fetchall(), [])
        m = GiftRecommender(self.db)
        m.add_favorite(1, 1, 1)
        self.assertEqual(m.remove_demo_profiles(), 1)
        with connect_db(self.db) as c:
            self.assertEqual(c.execute("SELECT recipient_id FROM Recipients").fetchall(), [(2,)])
            self.assertEqual(c.execute("SELECT * FROM Favorites").fetchall(), [])

    def test_personal_score_without_history_or_neighbors(self):
        init_db(self.db)
        with connect_db(self.db) as c:
            c.execute("INSERT INTO Recipients VALUES (1,1,'Алексей','U',28,'Книги, Электроника',0)")
        rows = GiftRecommender(self.db).hybrid_recommend(1, 1, 10000)
        self.assertFalse(rows.empty)
        self.assertTrue(rows.cf_score.isna().all() and rows.feedback_score.isna().all())
        expected = (.55 * rows.content_score + .05 * rows.budget_score) / .60
        np.testing.assert_allclose(rows.final_score, expected)
