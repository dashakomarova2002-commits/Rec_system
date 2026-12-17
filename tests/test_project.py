import math
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest

import numpy as np

from database import connect_db, init_db
from recommendation_math import TfidfEncoder, cosine_similarity
from recommender import GiftRecommender


class MathTests(unittest.TestCase):
    def test_signed_cosine_and_zero_vector(self):
        vectors = np.array([[1, -1], [1, -1], [-1, 1], [1, 1], [0, 0]])
        result = cosine_similarity(vectors)
        np.testing.assert_allclose(result[0], [1, 1, -1, 0, 0], atol=1e-12)
        np.testing.assert_array_equal(result[4], np.zeros(5))
        np.testing.assert_allclose(result, result.T)

    def test_tfidf_matches_hand_calculation(self):
        encoder = TfidfEncoder().fit(['cat cat dog', 'dog'])
        vector = encoder.transform(['cat cat dog'])[0]
        rare_idf = 1 + math.log(3 / 2)
        cat_weight = (1 + math.log(2)) * rare_idf
        norm = math.sqrt(cat_weight ** 2 + 1 + 2 * rare_idf ** 2)
        self.assertAlmostEqual(vector[encoder.vocabulary['cat']], cat_weight / norm)
        self.assertAlmostEqual(vector[encoder.vocabulary['dog']], 1 / norm)
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1)
        np.testing.assert_array_equal(encoder.transform(['unknown']), np.zeros((1, 4)))

    def test_empty_vocabulary(self):
        vectors = TfidfEncoder().fit(['', '!!!']).transform(['new', ''])
        self.assertEqual(vectors.shape, (2, 0))
        np.testing.assert_array_equal(cosine_similarity(vectors), np.zeros((2, 2)))


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'test.db'
        init_db(self.path)
        with connect_db(self.path) as conn:
            for name in ['Target', 'Neighbor', 'Opposite']:
                conn.execute("INSERT INTO Recipients(user_id,name,gender,age,interests) VALUES(1,?,'U',25,'Электроника')", (name,))
        self.engine = GiftRecommender(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_explicit_dislike_overrides_favorite_and_latest_wins(self):
        self.engine.add_favorite(1, 1, 5)
        self.assertEqual(self.engine.get_preference_matrix().loc[1, 5], 0.5)
        self.engine.save_feedback(1, 1, 5, 'like')
        self.engine.save_feedback(1, 1, 5, 'dislike')
        self.assertEqual(self.engine.get_preference_matrix().loc[1, 5], -1)
        self.assertTrue(self.engine.is_favorite(1, 1, 5))

    def test_collaborative_recommendation_and_opposite_profile(self):
        for profile in [1, 2]:
            self.engine.save_feedback(1, profile, 1, 'like')
            self.engine.save_feedback(1, profile, 2, 'dislike')
        self.engine.save_feedback(1, 2, 5, 'like')
        self.engine.save_feedback(1, 3, 1, 'dislike')
        self.engine.save_feedback(1, 3, 2, 'like')
        similarities = self.engine.get_similarity_matrix_full()
        self.assertAlmostEqual(similarities.loc[1, 2], 2 / math.sqrt(6))
        self.assertAlmostEqual(similarities.loc[1, 3], -1)
        self.assertAlmostEqual(self.engine.get_distance_matrix().loc[1, 3], 1)
        candidates = self.engine.get_neighbor_gift_recommendations(1, 6000)
        self.assertIn(5, candidates.gift_id.tolist())
        self.assertEqual(self.engine._neighbor_scores(1, [5])[5], 1)

    def test_filters_and_rated_exclusion(self):
        self.engine.save_feedback(1, 1, 5, 'dislike')
        result = self.engine.hybrid_recommend(1, 1, 5000, limit=100)
        self.assertFalse(result.empty)
        self.assertNotIn(5, result.gift_id.tolist())
        self.assertTrue((result.price <= 5000).all())
        self.assertTrue(result.final_score.between(0, 1).all())
        self.assertTrue((result.min_age <= 25).all() and (result.max_age >= 25).all())
        self.assertEqual(result.iloc[0]['category'], 'Электроника')
        with connect_db(self.path) as conn:
            conn.execute("UPDATE Recipients SET gender='F',age=8 WHERE recipient_id=1")
        result = self.engine.hybrid_recommend(1, 1, 5000, limit=100)
        self.assertTrue(result.gender.isin(['F', 'U']).all())
        self.assertTrue((result.min_age <= 8).all() and (result.max_age >= 8).all())

    def test_catalog_filters_before_limit(self):
        result = self.engine.hybrid_recommend(1, 1, 5000, limit=1, category='Книги', search='энциклопедия')
        # Adult profile excludes the encyclopedia; now allow its intended age.
        self.assertTrue(result.empty)
        with connect_db(self.path) as conn:
            conn.execute('UPDATE Recipients SET age=8 WHERE recipient_id=1')
        result = self.engine.hybrid_recommend(1, 1, 5000, limit=1, category='Книги', search='энциклопедия')
        self.assertEqual(result.gift_id.tolist(), [1055])

    def test_legacy_action_without_numeric_rating(self):
        with connect_db(self.path) as conn:
            conn.execute("INSERT INTO Interactions(user_id,recipient_id,gift_id,action) VALUES(1,1,5,'like')")
        result = self.engine.hybrid_recommend(1, 1, 10000)
        self.assertTrue(np.isfinite(result.final_score).all())
        self.assertNotIn(5, result.gift_id.tolist())

    def test_foreign_keys_reject_invalid_links_and_owner(self):
        for user, recipient, gift in [(1, 999, 5), (1, 1, 999), (2, 1, 5)]:
            with self.assertRaises(sqlite3.IntegrityError):
                self.engine.save_feedback(user, recipient, gift, 'like')
            with self.assertRaises(sqlite3.IntegrityError):
                self.engine.add_favorite(user, recipient, gift)
        with connect_db(self.path) as conn:
            self.assertEqual(conn.execute('PRAGMA foreign_keys').fetchone()[0], 1)
            self.assertEqual(conn.execute('PRAGMA foreign_key_check').fetchall(), [])

    def test_cascade_and_engine_refresh(self):
        self.engine.save_feedback(1, 1, 5, 'like')
        self.engine.save_feedback(1, 2, 5, 'like')
        self.engine.add_favorite(1, 1, 7)
        self.assertTrue(self.engine.delete_recipient(1))
        self.assertNotIn(1, self.engine.interactions.recipient_id.tolist())
        with connect_db(self.path) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM Favorites WHERE recipient_id=1').fetchone()[0], 0)
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM RecipientSimilarities WHERE profile_id=1 OR neighbor_profile_id=1').fetchone()[0], 0)
            conn.execute('DELETE FROM Gifts WHERE gift_id=5')
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM Interactions WHERE gift_id=5').fetchone()[0], 0)

    def test_demo_can_be_used_by_local_account(self):
        ids = self.engine.create_demo_profiles()
        self.assertEqual(len(ids), 3)
        self.engine.add_favorite(1, ids[0], 7)
        self.assertFalse(self.engine.hybrid_recommend(1, ids[0], 20000).empty)
        self.assertEqual(self.engine.remove_demo_profiles(), 3)
        with connect_db(self.path) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM Recipients').fetchone()[0], 3)

    def test_recipient_cascade_without_application_cleanup(self):
        self.engine.save_feedback(1, 1, 5, 'like')
        self.engine.save_feedback(1, 2, 5, 'like')
        self.engine.add_favorite(1, 1, 7)
        with connect_db(self.path) as conn:
            conn.execute('DELETE FROM Recipients WHERE recipient_id=1')
            for table in ['Favorites', 'Interactions']:
                self.assertEqual(conn.execute(f'SELECT COUNT(*) FROM {table} WHERE recipient_id=1').fetchone()[0], 0)
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM RecipientSimilarities WHERE profile_id=1 OR neighbor_profile_id=1').fetchone()[0], 0)
            self.assertEqual(conn.execute('PRAGMA foreign_key_check').fetchall(), [])

    def test_migrate_supplied_database_twice_preserves_rows(self):
        source = Path(__file__).resolve().parents[1] / 'gifts.db'
        if not source.exists():
            self.skipTest('Optional legacy database is absent')
        target = Path(self.tmp.name) / 'legacy.db'
        shutil.copy2(source, target)
        with connect_db(target) as conn:
            before = {table: conn.execute(f'SELECT * FROM {table} ORDER BY 1').fetchall()
                      for table in ['Recipients', 'Interactions', 'Favorites', 'RecipientSimilarities']}
        init_db(target)
        init_db(target)
        with connect_db(target) as conn:
            for table, rows in before.items():
                self.assertEqual(rows, conn.execute(f'SELECT * FROM {table} ORDER BY 1').fetchall())
            self.assertEqual(conn.execute('PRAGMA foreign_key_check').fetchall(), [])

    def test_invalid_legacy_migration_rolls_back(self):
        target = Path(self.tmp.name) / 'invalid.db'
        with connect_db(target) as conn:
            conn.execute('CREATE TABLE Interactions(interaction_id INTEGER PRIMARY KEY, user_id INTEGER, recipient_id INTEGER, gift_id INTEGER, action TEXT, rating INTEGER)')
            conn.execute("INSERT INTO Interactions VALUES(1,1,999,1,'like',1)")
        with self.assertRaisesRegex(ValueError, 'Interactions'):
            init_db(target)
        with connect_db(target) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM Interactions').fetchone()[0], 1)
            self.assertEqual(conn.execute('PRAGMA foreign_key_list(Interactions)').fetchall(), [])
            self.assertEqual(conn.execute("SELECT name FROM sqlite_master WHERE name LIKE '%_with_fk'").fetchall(), [])


if __name__ == '__main__':
    unittest.main()

