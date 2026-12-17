"""GiftFinder PRO 2.6 — transparent hybrid gift recommendations."""
from html import escape
from pathlib import Path
import os
from urllib.parse import quote_plus

import pandas as pd
import streamlit as st

from database import connect_db, init_db
from recommender import GiftRecommender

DB_PATH = Path(__file__).with_name("gifts.db")
USER_ID = 1  # Single local account; recipient profiles are the collaborative-filtering entities.

st.set_page_config(page_title="GiftFinder PRO", page_icon="🎁", layout="wide")
init_db(DB_PATH)
st.markdown("""
<style>
.stImage img { width:100%; height:190px; object-fit:cover; border-radius:10px; }
div[data-testid="stButton"] > button, div[data-testid="stLinkButton"] > a { width:100%; border-radius:9px; }
.gift-card-title { min-height:3.2em; }
.gift-card-description { min-height:3.4em; max-height:3.4em; overflow:hidden; }
div[data-testid="stVerticalBlockBorderWrapper"] { height:100%; min-height:690px; }
[data-testid="stMetricValue"] { font-size:1.55rem; }
</style>
""", unsafe_allow_html=True)

st.title("🎁 GiftFinder PRO")
st.caption("Гибридная рекомендательная система подбора подарков. Процент на карточке — нормированный рейтинг кандидата, не вероятность.")
for key, default in {"current_recipient_id": None, "recs": None, "page_index": 0,
                     "last_budget": 10000, "online_results": None}.items():
    st.session_state.setdefault(key, default)


def db_read(sql, params=()):
    with connect_db(DB_PATH) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def recipients_df():
    return db_read("SELECT * FROM Recipients ORDER BY recipient_id DESC")


def gender_label(code):
    return {"M": "Мужской", "F": "Женский", "U": "Не указан"}.get(code, "Не указан")


card_engine = GiftRecommender(DB_PATH)


def render_gift_card(gift, recipient_id, budget, context="catalog"):
    engine = card_engine
    gid = int(gift["gift_id"])
    with st.container(border=True):
        image_url = gift.get("image_url")
        if isinstance(image_url, str) and image_url.strip():
            try:
                st.image(image_url, width="stretch")
            except Exception:
                st.info("Фотография временно недоступна")
        else:
            st.markdown("<div style='height:190px;border-radius:10px;background:#eeeeee;display:flex;align-items:center;justify-content:center;color:#777'>Фото пока не добавлено</div>", unsafe_allow_html=True)

        st.markdown(f'<div class="gift-card-title"><b>{escape(str(gift.get("name", "Подарок")))}</b></div>', unsafe_allow_html=True)
        price = pd.to_numeric(pd.Series([gift.get("price")]), errors="coerce").iloc[0]
        st.markdown(f"### {price:,.0f} ₽".replace(",", " ") if pd.notna(price) else "### Цена не указана")
        description = str(gift.get("description") or "Описание отсутствует")
        st.markdown(f'<div class="gift-card-description">{escape(description[:180])}</div>', unsafe_allow_html=True)

        if context.startswith("recommendations"):
            score = int(gift.get("match_percent", 0))
            st.metric("Соответствие профилю", f"{score}%")
            st.progress(max(0, min(100, score)))
            st.caption(str(gift.get("reason", "Рекомендация алгоритма")))
            with st.expander("Из чего сложилась рекомендация"):
                st.write(f"Соответствие интересам и описанию: {float(gift.get('content_score', 0)):.3f}")
                st.write(f"Совпадение категории: {float(gift.get('category_score', 0)):.3f}")
                cf = gift.get("cf_score")
                st.write(f"Оценка по реакциям похожих профилей: {'нет данных' if pd.isna(cf) else f'{float(cf):.3f}'}")
                feedback = gift.get("feedback_score")
                st.write("Оценка по предыдущим реакциям:", "нет данных" if pd.isna(feedback) else f"{feedback:.3f}")
                st.write(f"Соответствие бюджету: {float(gift.get('budget_score', 0)):.3f}")
        else:
            st.caption(str(gift.get("category") or "Каталог подарков"))

        links = GiftRecommender.marketplace_links(gift.get("name", ""))
        l1, l2 = st.columns(2)
        with l1:
            st.link_button("Wildberries", links["wb_link"], width="stretch")
        with l2:
            st.link_button("Ozon", links["ozon_link"], width="stretch")
        st.link_button("Поиск Google", links["google_link"], width="stretch")

        favorite = engine.is_favorite(USER_ID, recipient_id, gid)
        f1, f2, f3 = st.columns(3)
        with f1:
            if st.button("❤️ Сохранено" if favorite else "♡ В избранное", key=f"fav-{context}-{recipient_id}-{gid}", width="stretch"):
                engine.remove_favorite(USER_ID, recipient_id, gid) if favorite else engine.add_favorite(USER_ID, recipient_id, gid)
                st.rerun()
        for col, action, label in [(f2, "like", "👍 Нравится"), (f3, "dislike", "👎 Не подходит")]:
            with col:
                if st.button(label, key=f"{action}-{context}-{recipient_id}-{gid}", width="stretch"):
                    engine.save_feedback(USER_ID, recipient_id, gid, action)
                    st.session_state.page_index = 0
                    st.rerun()


tab_recs, tab_fav, tab_catalog, tab_online, tab_profiles, tab_model = st.tabs([
    "✨ Рекомендации", "❤️ Избранное", "🗂️ Каталог", "🌐 Поиск в интернете", "👤 Профили", "📊 Модель"
])

# ----- Recipient profiles: create, edit and delete -----
with tab_profiles:
    st.subheader("Профили получателей")
    categories = ["Хобби и спорт", "Книги", "Электроника", "Кулинария", "Впечатления", "Игры",
                  "Красота", "Дом и уют", "Творчество", "Детям"]
    with st.expander("＋ Создать новый профиль", expanded=False):
        with st.form("create_profile_form", clear_on_submit=True):
            new_name = st.text_input("Имя получателя", key="new_name")
            c1, c2 = st.columns(2)
            with c1:
                new_gender = st.selectbox("Пол", ["Не указан", "Мужской", "Женский"], key="new_gender")
            with c2:
                new_age = st.number_input("Возраст", min_value=0, max_value=120, value=25, key="new_age")
            new_interests = st.multiselect("Интересы", categories, key="new_interests")
            create = st.form_submit_button("Создать профиль", type="primary")
        if create:
            if not new_name.strip():
                st.error("Введите имя получателя.")
            else:
                code = {"Мужской": "M", "Женский": "F", "Не указан": "U"}[new_gender]
                with connect_db(DB_PATH) as conn:
                    conn.execute("INSERT INTO Recipients(user_id,name,gender,age,interests) VALUES(?,?,?,?,?)",
                                 (USER_ID, new_name.strip(), code, int(new_age), ", ".join(new_interests)))
                st.success("Профиль создан.")
                st.session_state.recs = None
                st.rerun()

    profiles = recipients_df()
    if profiles.empty:
        st.info("Пока нет профилей. Создайте первый профиль выше.")
    else:
        st.markdown("### Редактирование существующего профиля")
        profile_ids = profiles["recipient_id"].astype(int).tolist()
        edit_id = st.selectbox("Выберите профиль", profile_ids,
                               format_func=lambda value: profiles.loc[profiles.recipient_id == value, "name"].iloc[0],
                               key="edit_profile_id")
        selected_profile = profiles[profiles.recipient_id == edit_id].iloc[0]
        current_interests = [x.strip() for x in str(selected_profile.get("interests") or "").split(",") if x.strip()]
        valid_interests = [x for x in current_interests if x in categories]
        with st.form(f"edit_profile_form_{edit_id}"):
            edit_name = st.text_input("Имя", value=str(selected_profile["name"] or ""))
            e1, e2 = st.columns(2)
            with e1:
                edit_gender_label = st.selectbox("Пол", ["Не указан", "Мужской", "Женский"],
                                                 index=["Не указан", "Мужской", "Женский"].index(gender_label(selected_profile["gender"])))
            with e2:
                edit_age = st.number_input("Возраст", min_value=0, max_value=120,
                                           value=int(selected_profile["age"] or 0))
            edit_interests = st.multiselect("Интересы", categories, default=valid_interests)
            save_profile = st.form_submit_button("💾 Сохранить изменения", type="primary")
        if save_profile:
            code = {"Мужской": "M", "Женский": "F", "Не указан": "U"}[edit_gender_label]
            if not edit_name.strip():
                st.error("Имя не может быть пустым.")
            else:
                GiftRecommender(DB_PATH).update_recipient(edit_id, edit_name, code, edit_age, edit_interests)
                st.session_state.recs = None
                st.success("Данные профиля обновлены. Рекомендации будут рассчитаны заново.")
                st.rerun()
        with st.expander("Удаление профиля"):
            st.warning("Удаление профиля также удалит его оценки, избранное и связи сходства. Отменить это действие нельзя.")
            confirm_delete = st.checkbox("Я подтверждаю удаление выбранного профиля", key=f"confirm-delete-{edit_id}")
            if st.button("Удалить профиль", disabled=not confirm_delete, key=f"delete-profile-{edit_id}"):
                GiftRecommender(DB_PATH).delete_recipient(edit_id)
                st.session_state.recs = None
                st.session_state.current_recipient_id = None
                st.success("Профиль удалён.")
                st.rerun()

profiles = recipients_df()
if profiles.empty:
    for tab in (tab_recs, tab_fav, tab_catalog, tab_online, tab_model):
        with tab:
            st.info("Сначала создайте профиль во вкладке «Профили».")
else:
    ids = profiles["recipient_id"].astype(int).tolist()
    default_id = st.session_state.current_recipient_id if st.session_state.current_recipient_id in ids else ids[0]
    profile_name = lambda value: profiles.loc[profiles.recipient_id == value, "name"].iloc[0]

    # ----- Recommendations -----
    with tab_recs:
        left, right = st.columns([1, 2.5], gap="large")
        with left:
            st.subheader("Кому подбираем?")
            rid = st.selectbox("Профиль получателя", ids, index=ids.index(default_id), format_func=profile_name, key="rec_profile")
            recipient = profiles[profiles.recipient_id == rid].iloc[0]
            st.session_state.current_recipient_id = int(rid)
            st.info(f"**{recipient['name']}** · {recipient['age']} лет\n\nПол: {gender_label(recipient['gender'])}\n\nИнтересы: {recipient['interests'] or 'не указаны'}")
            budget = st.slider("Бюджет, ₽", 500, 100000, 10000, 500, key="recommendation_budget")
            st.session_state.last_budget = budget
            criteria = (int(rid), int(budget))
            if st.session_state.get("criteria") != criteria:
                st.session_state.criteria = criteria
                st.session_state.recs = None
                st.session_state.page_index = 0
            if st.button("✨ Сформировать персональные рекомендации", type="primary", width="stretch"):
                st.session_state.recs = True
                st.session_state.page_index = 0
            recs = None
            if st.session_state.recs:
                ranked = card_engine.hybrid_recommend(USER_ID, int(rid), budget, limit=len(card_engine.gifts))
                pages = max(1, (len(ranked) + 11) // 12)
                if pages > 1 and st.button("🔄 Показать следующую подборку", width="stretch"):
                    st.session_state.page_index += 1
                page = st.session_state.page_index % pages
                recs = ranked.iloc[page * 12:(page + 1) * 12]
                if pages > 1:
                    st.caption(f"Страница {page + 1} из {pages}")
        with right:
            if recs is None:
                st.markdown("### Здесь появятся персональные рекомендации")
                st.caption("Система проанализирует интересы, возраст, пол, бюджет, предыдущие оценки и сходство с другими профилями.")
            elif recs.empty:
                st.warning("Новых неоценённых подарков по этим условиям пока нет. Увеличьте бюджет или откройте каталог.")
                st.caption("Откройте вкладку «Каталог», чтобы посмотреть все подходящие товары, включая уже оценённые.")
            else:
                recipient_name = str(recipient["name"])
                st.success(f"Профиль «{recipient_name}», найдено {len(recs)} вариантов")
                st.caption("Процент показывает нормированный итоговый рейтинг алгоритма, а не вероятность покупки или гарантированного одобрения.")
                for start in range(0, len(recs), 2):
                    cols = st.columns(2, gap="medium")
                    for offset, col in enumerate(cols):
                        pos = start + offset
                        if pos < len(recs):
                            with col:
                                render_gift_card(recs.iloc[pos], int(rid), budget, "recommendations")

    # ----- Favorites -----
    with tab_fav:
        st.subheader("Избранное ❤️")
        fav_id = st.selectbox("Для какого получателя", ids, index=ids.index(default_id), format_func=profile_name, key="favorites_profile")
        favorites = GiftRecommender(DB_PATH).get_favorites(USER_ID, int(fav_id))
        if favorites.empty:
            st.info("Избранное пока пустое. Добавляйте подарки сердечком на карточке.")
        else:
            st.success(f"Сохранено подарков: {len(favorites)}")
            for start in range(0, len(favorites), 3):
                cols = st.columns(3)
                for offset, col in enumerate(cols):
                    pos = start + offset
                    if pos < len(favorites):
                        with col:
                            render_gift_card(favorites.iloc[pos], int(fav_id), st.session_state.last_budget, "favorites")

    # ----- Catalogue -----
    with tab_catalog:
        st.subheader("Каталог подарков")
        engine = GiftRecommender(DB_PATH)
        c1, c2, c3 = st.columns(3)
        with c1:
            categories = ["Все категории"] + sorted(engine.gifts["category"].dropna().astype(str).unique().tolist())
            category = st.selectbox("Категория", categories)
        with c2:
            cat_budget = st.number_input("Максимальная цена, ₽", min_value=0, max_value=1000000, value=20000, step=500)
        with c3:
            search = st.text_input("Поиск по названию и описанию")
        cat_rid = st.selectbox("Профиль для фильтрации", ids, index=ids.index(default_id), format_func=profile_name, key="catalog_profile")
        cat_profile = profiles[profiles.recipient_id == cat_rid].iloc[0]

        # Персональная рекламная полка: рекомендации именно выбранному получателю.
        st.markdown("---")
        st.markdown(f"### ✨ Персональные предложения · {cat_profile['name']}")
        st.caption("Подборка формируется рекомендательным алгоритмом по интересам, возрасту, полу, бюджету и истории оценок. Это не случайная реклама.")
        catalog_recs = engine.hybrid_recommend(
            USER_ID, int(cat_rid), cat_budget or 1000000, limit=9,
            category=category, search=search)
        if catalog_recs.empty:
            st.info(f"Для профиля «{cat_profile['name']}» пока нет новых рекомендаций по выбранным фильтрам. Попробуйте изменить категорию, поиск или бюджет либо оцените больше товаров.")
        else:
            st.success(f"Алгоритм подобрал {len(catalog_recs)} персональных предложений для профиля «{cat_profile['name']}».")
            rec_cols = st.columns(3, gap="medium")
            for pos, col in enumerate(rec_cols):
                if pos < min(3, len(catalog_recs)):
                    with col:
                        render_gift_card(catalog_recs.iloc[pos], int(cat_rid), cat_budget, "recommendations_catalog")
            if len(catalog_recs) > 3:
                with st.expander(f"Показать ещё {len(catalog_recs) - 3} персональных предложений"):
                    more_cols = st.columns(3, gap="medium")
                    for pos in range(3, len(catalog_recs)):
                        with more_cols[(pos - 3) % 3]:
                            render_gift_card(catalog_recs.iloc[pos], int(cat_rid), cat_budget, "recommendations_catalog")
        st.markdown("---")
        st.markdown("### 🛍️ Все товары каталога")
        catalog = engine.get_catalog(cat_budget or None, category, cat_profile["gender"], cat_profile["age"], search)
        st.caption(f"Найдено товаров: {len(catalog)}")
        if catalog.empty:
            st.info("По заданным параметрам товаров нет.")
        else:
            for start in range(0, len(catalog), 3):
                cols = st.columns(3)
                for offset, col in enumerate(cols):
                    pos = start + offset
                    if pos < len(catalog):
                        with col:
                            render_gift_card(catalog.iloc[pos], int(cat_rid), cat_budget, "catalog")

    # ----- Online search -----
    with tab_online:
        st.subheader("Поиск товаров в интернете")
        st.caption("Автоматические товарные карточки загружаются через SerpAPI. Без ключа доступны прямые поисковые ссылки магазинов.")
        online_rid = st.selectbox("Профиль получателя", ids, index=ids.index(default_id), format_func=profile_name, key="online_profile")
        online_profile = profiles[profiles.recipient_id == online_rid].iloc[0]
        online_budget = st.number_input("Бюджет, ₽", min_value=0, max_value=1000000, value=10000, step=500, key="online_budget")
        query_default = str(online_profile["interests"] or "подарок")
        query = st.text_input("Поисковый запрос", value=query_default, key=f"online_query_{online_rid}")
        search_key = (online_rid, query, online_budget)
        if st.session_state.get("search_key") != search_key:
            st.session_state.search_key = search_key
            st.session_state.online_results = None
        if st.button("🔎 Найти товары", type="primary"):
            api_key = os.getenv("SERPAPI_KEY", "")
            try:
                api_key = api_key or st.secrets.get("SERPAPI_KEY", "")
            except Exception:
                pass
            search_query = f"{query} подарок" + (f" до {online_budget} рублей" if online_budget else "")
            if api_key:
                with st.spinner("Ищем товары..."):
                    try:
                        items = GiftRecommender.search_online_products(search_query, api_key, 12)
                        st.session_state.online_results = [x for x in items if not online_budget or x["price"] <= online_budget]
                        if not st.session_state.online_results:
                            st.info("Не найдено товаров с ценой в рублях в пределах бюджета.")
                    except RuntimeError as exc:
                        st.error(str(exc))
                        st.session_state.online_results = []
            else:
                st.session_state.online_results = []
                st.info("SERPAPI_KEY не настроен. Ниже сформированы ссылки на поисковые страницы.")
            q = quote_plus(search_query)
            st.link_button("Искать на Wildberries", f"https://www.wildberries.ru/catalog/0/search.aspx?search={q}", width="stretch")
            st.link_button("Искать на Ozon", f"https://www.ozon.ru/search/?text={q}", width="stretch")
            st.link_button("Искать в Google", f"https://www.google.com/search?q={q}", width="stretch")
        if st.session_state.online_results:
            results = st.session_state.online_results
            st.markdown("### Результаты поиска")
            for start in range(0, len(results), 3):
                cols = st.columns(3)
                for offset, col in enumerate(cols):
                    index = start + offset
                    if index >= len(results):
                        continue
                    item = results[index]
                    with col, st.container(border=True):
                        if item.get("image_url"):
                            st.image(item["image_url"], width="stretch")
                        st.markdown(f"**{item['name']}**")
                        st.markdown(f"**{item.get('price_text', 'Цена не указана')}**")
                        st.caption(item.get("source_name", "Интернет-магазин"))
                        if item.get("product_url"):
                            st.link_button("Открыть товар", item["product_url"], width="stretch")
                        if st.button("＋ Добавить в каталог", key=f"import-{index}", width="stretch"):
                            new_id, added = GiftRecommender(DB_PATH).add_catalog_product(item)
                            st.success(f"Товар добавлен (ID {new_id})." if added else "Этот товар уже есть в каталоге.")

    # ----- Matrix / model explanation -----
    with tab_model:
        st.subheader("Математическая модель рекомендательной системы")
        engine = GiftRecommender(DB_PATH)
        if st.button("Пересчитать матрицу сходства профилей"):
            pairs = engine.rebuild_similarity_matrix()
            st.success(f"Пересчёт завершён. Сохранено пар сходства: {pairs}.")
        summary = engine.matrix_summary()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Активные профили", summary["profiles"])
        m2.metric("Товары в матрице", summary["gifts"])
        m3.metric("Ненулевые значения", summary["ratings"])
        m4.metric("Направленные пары", summary["similarity_pairs"])
        st.write(f"Заполнение разреженной матрицы: **{summary['density']:.1%}**")
        st.progress(int(summary["density"] * 100))
        st.info("Строки матрицы предпочтений — профили получателей, столбцы — товары. Лайк = +1, дизлайк = −1, избранное без оценки = +0,5, отсутствие действия = 0. Для профилей рассчитывается знаковое косинусное сходство в диапазоне от −1 до 1. Расстояние нормируется по формуле d = (1 − сходство) / 2 и находится в диапазоне от 0 до 1. Отрицательное сходство означает противоположные оценки. Пары сохраняются в SQLite в таблице RecipientSimilarities.")
        st.caption("В матрице: лайк = +1, дизлайк = −1, избранное = +0,5. Явная оценка всегда важнее избранного; отсутствие действия = 0.")
        preference = engine.get_preference_matrix()
        if not preference.empty:
            st.markdown("**Матрица предпочтений (строки — профили, столбцы — товары)**")
            st.caption("1 — лайк, −1 — дизлайк, 0 — оценка отсутствует. Для компактности показываются ID профилей и товаров.")
            profile_name_map = dict(zip(profiles["recipient_id"].astype(int), profiles["name"].astype(str)))
            gift_name_map = dict(zip(engine.gifts["gift_id"].astype(int), engine.gifts["name"].astype(str)))
            preference.index = [f"{profile_name_map.get(int(x), x)} (ID {x})" for x in preference.index]
            preference.columns = [f"{gift_name_map.get(int(x), x)} (ID {x})" for x in preference.columns]
            st.dataframe(preference, width="stretch")
        else:
            st.info("Матрица предпочтений пока пуста: добавьте лайки или дизлайки.")

        engine.rebuild_similarity_matrix()
        similarity = engine.get_similarity_matrix_full()
        distances = engine.get_distance_matrix()
        if not similarity.empty:
            names = dict(zip(profiles["recipient_id"].astype(int), profiles["name"].astype(str)))
            similarity.index = [f"{names.get(int(x), x)} (ID {x})" for x in similarity.index]
            similarity.columns = [f"{names.get(int(x), x)} (ID {x})" for x in similarity.columns]
            distances.index = similarity.index
            distances.columns = similarity.columns
            st.markdown("**Матрица косинусного сходства профилей**")
            st.dataframe(similarity.round(3), width="stretch")
            st.markdown("**Матрица расстояний между профилями (d = (1 − similarity) / 2)**")
            st.dataframe(distances.round(3), width="stretch")
            st.caption("Сходство 1 означает одинаковое направление оценок, 0 — отсутствие линейной связи, −1 — противоположные оценки. Расстояние 0 означает совпадение, 1 — максимальное различие. Процент соответствия в карточке — нормированный рейтинг, а не вероятность успеха.")
        st.markdown("---")
        st.markdown("### 🔎 Кому и что рекомендует коллаборативная фильтрация")
        st.caption("Выберите получателя: ниже появятся похожие профили и конкретные товары, которые они оценили положительно, но выбранный получатель ещё не оценивал.")
        model_profile_ids = profiles["recipient_id"].astype(int).tolist()
        if model_profile_ids:
            model_rid = st.selectbox(
                "Получатель для анализа", model_profile_ids,
                format_func=lambda value: profiles.loc[profiles.recipient_id == value, "name"].iloc[0],
                key="model_target_profile")
            neighbors = engine.get_profile_neighbors(int(model_rid))
            if neighbors.empty:
                st.warning("Для этого профиля пока не найдено положительно похожих получателей. Добавьте оценки одинаковых товаров в нескольких профилях или загрузите демонстрационные данные ниже.")
            else:
                st.markdown("**Похожие получатели**")
                neighbor_view = neighbors.copy()
                neighbor_view["similarity"] = neighbor_view["similarity"].round(3)
                neighbor_view["distance"] = neighbor_view["distance"].round(3)
                st.dataframe(neighbor_view.rename(columns={
                    "name": "Похожий профиль", "similarity": "Сходство",
                    "distance": "Расстояние", "shared_ratings": "Общих товаров"
                })[["Похожий профиль", "Сходство", "Расстояние", "Общих товаров"]],
                    width="stretch", hide_index=True)
                cf_budget = st.number_input("Максимальный бюджет для рекомендаций похожих профилей, ₽",
                                            min_value=0, max_value=1000000, value=20000, step=500, key="model_cf_budget")
                neighbor_gifts = engine.get_neighbor_gift_recommendations(int(model_rid), cf_budget or 1000000, limit=12)
                if neighbor_gifts.empty:
                    st.info("Похожие профили найдены, но среди их положительных оценок пока нет товаров, которые одновременно не оценены выбранным получателем и укладываются в бюджет.")
                else:
                    st.success(f"Найдено {len(neighbor_gifts)} конкретных предложений на основе оценок похожих получателей.")
                    for start in range(0, len(neighbor_gifts), 3):
                        cols = st.columns(3)
                        for offset, col in enumerate(cols):
                            pos = start + offset
                            if pos < len(neighbor_gifts):
                                item = neighbor_gifts.iloc[pos]
                                with col, st.container(border=True):
                                    if str(item.get("image_url") or "").strip():
                                        st.image(item["image_url"], width="stretch")
                                    st.markdown(f"**{item.get('name', 'Подарок')}**")
                                    price = pd.to_numeric(pd.Series([item.get("price")]), errors="coerce").iloc[0]
                                    st.markdown(f"**{price:,.0f} ₽**".replace(",", " ") if pd.notna(price) else "Цена не указана")
                                    st.metric("Вес поддержки похожих профилей", f"{float(item.get('cf_score', 0)):.2f}")
                                    st.caption(f"Понравился профилям: {item.get('neighbor_names', '')}")
                                    st.write(item.get("reason", ""))
                                    links = GiftRecommender.marketplace_links(item.get("name", ""))
                                    b1, b2 = st.columns(2)
                                    with b1:
                                        st.link_button("Wildberries", links["wb_link"], width="stretch")
                                    with b2:
                                        st.link_button("Ozon", links["ozon_link"], width="stretch")

        st.markdown("---")
        st.markdown("### 🧪 Демонстрационные данные для проверки алгоритма")
        st.caption("Создаёт три профиля с пометкой [ТЕСТ] и заранее заданными лайками/дизлайками. Они нужны для учебной демонстрации коллаборативной фильтрации и не заменяют реальные пользовательские оценки.")
        demo_count = int(db_read("SELECT COUNT(*) AS n FROM Recipients WHERE is_demo=1").iloc[0]["n"])
        d1, d2 = st.columns(2)
        with d1:
            if st.button("Создать / пересоздать тестовые профили", type="primary", width="stretch"):
                try:
                    demo_ids = engine.create_demo_profiles()
                    st.success(f"Созданы тестовые профили: {', '.join(map(str, demo_ids))}. Матрицы пересчитаны.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Не удалось создать демонстрационные данные: {exc}")
        with d2:
            if st.button("Удалить тестовые профили", disabled=(demo_count == 0), width="stretch"):
                removed = engine.remove_demo_profiles()
                st.success(f"Удалено тестовых профилей: {removed}. Настоящие профили не затронуты.")
                st.rerun()
        st.caption(f"Сейчас в базе тестовых профилей: {demo_count}.")
        if summary["similarity_pairs"] == 0:
            st.warning("Пока нет пар между разными профилями. Добавьте общие оценки или создайте демонстрационные профили.")
