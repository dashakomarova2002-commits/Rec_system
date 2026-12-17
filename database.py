"""SQLite storage and backward-compatible migrations for GiftFinder PRO 2.6."""
from pathlib import Path
import sqlite3

DB_PATH = Path(__file__).with_name("gifts.db")


class DatabaseConnection(sqlite3.Connection):
    """Commit or roll back before releasing the file handle, including on Windows."""
    def __exit__(self, *exc):
        try:
            return super().__exit__(*exc)
        finally:
            self.close()


def connect_db(db_path=None):
    """Foreign-key enforcement is a per-connection setting in SQLite."""
    conn = sqlite3.connect(str(db_path or DB_PATH), timeout=20, factory=DatabaseConnection)
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _migrate_foreign_keys(conn):
    """Rebuild legacy child tables transactionally; never silently discard rows.

    Invalid legacy references abort initialization so the owner can correct them.
    SQLite cannot add FOREIGN KEY constraints with ALTER TABLE ADD COLUMN.
    """
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_recipient_owner ON Recipients(user_id, recipient_id)")
    definitions = {
        "Interactions": """interaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL, recipient_id INTEGER NOT NULL, gift_id INTEGER NOT NULL,
            action TEXT, rating INTEGER, created_at TEXT,
            FOREIGN KEY(user_id, recipient_id) REFERENCES Recipients(user_id, recipient_id) ON DELETE CASCADE,
            FOREIGN KEY(gift_id) REFERENCES Gifts(gift_id) ON DELETE CASCADE""",
        "Favorites": """favorite_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL, recipient_id INTEGER NOT NULL, gift_id INTEGER NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(user_id, recipient_id, gift_id),
            FOREIGN KEY(user_id, recipient_id) REFERENCES Recipients(user_id, recipient_id) ON DELETE CASCADE,
            FOREIGN KEY(gift_id) REFERENCES Gifts(gift_id) ON DELETE CASCADE""",
        "RecipientSimilarities": """profile_id INTEGER NOT NULL, neighbor_profile_id INTEGER NOT NULL,
            similarity REAL NOT NULL, distance REAL NOT NULL,
            computed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY(profile_id, neighbor_profile_id),
            FOREIGN KEY(profile_id) REFERENCES Recipients(recipient_id) ON DELETE CASCADE,
            FOREIGN KEY(neighbor_profile_id) REFERENCES Recipients(recipient_id) ON DELETE CASCADE""",
    }
    for table, definition in definitions.items():
        if conn.execute(f"PRAGMA foreign_key_list({table})").fetchall():
            continue
        original_columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
        columns = ",".join('"' + column + '"' for column in original_columns)
        conn.execute(f"CREATE TABLE {table}_with_fk ({definition})")
        try:
            conn.execute(f"INSERT INTO {table}_with_fk ({columns}) SELECT {columns} FROM {table}")
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Таблица {table}: некорректные ссылки или пустые обязательные поля. "
                             "Миграция отменена; исправьте исходные данные.") from exc
        conn.execute(f"DROP TABLE {table}")
        conn.execute(f"ALTER TABLE {table}_with_fk RENAME TO {table}")

# Additional starter catalogue. Existing gift IDs (1-10) and user data are untouched.
# Missing photos are filled with category-level illustrative images during migration.
EXTRA_GIFTS = [
    (1001, "Портативная Bluetooth-колонка", "Электроника", "electronics audio music bluetooth speaker", "U", 3500, "Компактная колонка для дома и поездок", 14, 99),
    (1002, "Пауэрбанк 20000 мА·ч", "Электроника", "electronics gadgets phone travel powerbank", "U", 2200, "Внешний аккумулятор для смартфона", 14, 99),
    (1003, "Электронная книга", "Электроника", "electronics books reading ebook", "U", 11000, "Устройство для чтения электронных книг", 12, 99),
    (1004, "Настольная лампа с регулировкой света", "Дом и уют", "home decor lighting desk lamp", "U", 2800, "Лампа для рабочего стола", 14, 99),
    (1005, "Умная розетка", "Электроника", "electronics smart home gadgets", "U", 1600, "Управление бытовыми приборами со смартфона", 16, 99),
    (1006, "Подписка на онлайн-кинотеатр", "Впечатления", "entertainment movies subscription cinema", "U", 1200, "Подарочная подписка на просмотр фильмов", 12, 99),
    (1007, "Набор для выращивания микрозелени", "Дом и уют", "home gardening plants hobby", "U", 1400, "Домашний мини-набор для выращивания зелени", 12, 99),
    (1008, "Френч-пресс", "Кулинария", "cooking coffee kitchen tea", "U", 1300, "Стеклянный френч-пресс для кофе и чая", 16, 99),
    (1009, "Набор specialty-кофе", "Кулинария", "coffee cooking drinks gourmet", "U", 1900, "Набор зернового кофе разных сортов", 18, 99),
    (1010, "Набор для приготовления суши", "Кулинария", "cooking sushi kitchen food", "U", 2100, "Базовый комплект для домашних роллов", 16, 99),
    (1011, "Кулинарная книга", "Книги", "books cooking recipes food", "U", 1100, "Иллюстрированная книга с рецептами", 12, 99),
    (1012, "Набор специй мира", "Кулинария", "cooking spices food gourmet", "U", 1500, "Подборка специй для разных кухонь", 18, 99),
    (1013, "Плед мягкий", "Дом и уют", "home cozy blanket comfort", "U", 2400, "Мягкий плед для дома", 0, 99),
    (1014, "Ароматический диффузор", "Дом и уют", "home aroma decor fragrance", "U", 1800, "Диффузор для ароматизации помещения", 18, 99),
    (1015, "Набор интерьерных свечей", "Дом и уют", "home decor candles cozy", "U", 1300, "Декоративные свечи для уютной атмосферы", 18, 99),
    (1016, "Настольный органайзер", "Дом и уют", "office desk organization stationery", "U", 900, "Органайзер для рабочего стола", 10, 99),
    (1017, "Фотоальбом в твёрдой обложке", "Дом и уют", "photo memories family album", "U", 1200, "Альбом для памятных фотографий", 0, 99),
    (1018, "Набор для рисования", "Творчество", "art drawing painting hobby creativity", "U", 1700, "Материалы для рисования и скетчинга", 6, 99),
    (1019, "Скетчбук", "Творчество", "art drawing sketchbook stationery", "U", 650, "Блокнот для зарисовок", 8, 99),
    (1020, "Набор акварельных красок", "Творчество", "art painting watercolor creativity", "U", 1400, "Акварельный набор для творчества", 8, 99),
    (1021, "Алмазная мозаика", "Творчество", "craft hobby art mosaic", "U", 1100, "Набор для создания декоративной картины", 10, 99),
    (1022, "Набор для вязания", "Творчество", "craft knitting yarn hobby", "U", 1600, "Пряжа и инструменты для вязания", 12, 99),
    (1023, "Пазл на 1000 деталей", "Игры", "games puzzle jigsaw hobby", "U", 1000, "Пазл для спокойного досуга", 12, 99),
    (1024, "Шахматы деревянные", "Игры", "games chess strategy boardgame", "U", 2600, "Комплект деревянных шахмат", 8, 99),
    (1025, "Карточная настольная игра", "Игры", "games cards party boardgame", "U", 900, "Компактная игра для компании", 12, 99),
    (1026, "Конструктор для взрослых", "Игры", "games building blocks creativity", "U", 4200, "Детализированный конструктор для сборки", 14, 99),
    (1027, "Набор для каллиграфии", "Творчество", "art calligraphy writing stationery", "U", 1300, "Перо и принадлежности для красивого письма", 12, 99),
    (1028, "Спортивная бутылка", "Хобби и спорт", "sport fitness gym bottle", "U", 850, "Многоразовая бутылка для тренировок", 10, 99),
    (1029, "Коврик для йоги", "Хобби и спорт", "sport fitness yoga exercise", "U", 1900, "Нескользящий коврик для занятий", 14, 99),
    (1030, "Набор эспандеров", "Хобби и спорт", "sport fitness workout exercise", "U", 1000, "Комплект резинок для домашних тренировок", 14, 99),
    (1031, "Массажный ролик", "Хобби и спорт", "sport fitness recovery massage", "U", 1500, "Ролик для самомассажа после тренировок", 16, 99),
    (1032, "Термокружка", "Хобби и спорт", "travel outdoor coffee thermos", "U", 1400, "Кружка для напитков в дороге", 14, 99),
    (1033, "Набор для кемпинга", "Хобби и спорт", "outdoor camping travel hobby", "U", 3200, "Полезные аксессуары для отдыха на природе", 16, 99),
    (1034, "Набор инструментов для велосипеда", "Хобби и спорт", "cycling sport repair tools", "U", 1800, "Компактный набор для обслуживания велосипеда", 14, 99),
    (1035, "Скакалка со счётчиком", "Хобби и спорт", "sport fitness cardio skipping", "U", 700, "Скакалка для домашних тренировок", 10, 99),
    (1036, "Спортивная поясная сумка", "Хобби и спорт", "sport running travel bag", "U", 1200, "Сумка для пробежек и прогулок", 14, 99),
    (1037, "Набор ухода за бородой", "Красота", "beauty grooming beard care", "M", 1800, "Средства и аксессуары для ухода за бородой", 18, 99),
    (1038, "Набор ухода за кожей", "Красота", "beauty skincare cosmetics care", "U", 2300, "Базовый набор косметического ухода", 16, 99),
    (1039, "Косметичка дорожная", "Красота", "beauty travel organizer cosmetics", "U", 900, "Компактная косметичка для поездок", 14, 99),
    (1040, "Набор для маникюра", "Красота", "beauty manicure nail care", "U", 1600, "Инструменты для домашнего маникюра", 16, 99),
    (1041, "Шёлковая маска для сна", "Красота", "beauty sleep relaxation care", "U", 1000, "Мягкая маска для комфортного сна", 16, 99),
    (1042, "Набор банных принадлежностей", "Красота", "beauty bath wellness care", "U", 1700, "Аксессуары для домашнего spa", 16, 99),
    (1043, "Сертификат на мастер-класс", "Впечатления", "experience workshop creativity learning", "U", 3000, "Подарок-впечатление с выбором тематики", 14, 99),
    (1044, "Билет в музей", "Впечатления", "experience museum culture art", "U", 900, "Посещение музейной экспозиции", 6, 99),
    (1045, "Сертификат на фотосессию", "Впечатления", "experience photography memories", "U", 5000, "Профессиональная индивидуальная фотосессия", 16, 99),
    (1046, "Дегустационный набор чая", "Кулинария", "tea drinks gourmet tasting", "U", 1300, "Несколько сортов листового чая", 16, 99),
    (1047, "Набор шоколада ручной работы", "Кулинария", "chocolate sweets gourmet food", "U", 1600, "Ассорти шоколадных конфет", 18, 99),
    (1048, "Набор для фондю", "Кулинария", "cooking kitchen fondue dessert", "U", 2500, "Комплект для приготовления фондю", 16, 99),
    (1049, "Многоразовый ланч-бокс", "Кулинария", "kitchen food lunchbox travel", "U", 1100, "Контейнер для еды с отделениями", 10, 99),
    (1050, "Набор форм для печенья", "Кулинария", "cooking baking pastry kitchen", "U", 750, "Формочки для домашней выпечки", 6, 99),
    (1051, "Ежедневник недатированный", "Книги", "books stationery planning journal", "U", 950, "Блокнот для планов и заметок", 14, 99),
    (1052, "Подарочное издание по искусству", "Книги", "books art culture design", "U", 2800, "Иллюстрированная книга об искусстве", 14, 99),
    (1053, "Научно-популярная книга", "Книги", "books science education nonfiction", "U", 1000, "Книга о науке и технологиях", 12, 99),
    (1054, "Комикс или графический роман", "Книги", "books comics graphic novel art", "U", 1200, "Иллюстрированная история", 12, 99),
    (1055, "Детская энциклопедия", "Книги", "books children education learning", "U", 1400, "Иллюстрированная энциклопедия для детей", 5, 12),
    (1056, "Набор для опытов", "Детям", "kids science education experiment", "U", 1800, "Познавательный набор для простых опытов", 7, 14),
    (1057, "Развивающий конструктор", "Детям", "kids building blocks education", "U", 1500, "Конструктор для развития логики", 4, 10),
    (1058, "Набор для лепки", "Детям", "kids craft modeling clay creativity", "U", 800, "Материалы для детского творчества", 3, 10),
    (1059, "Детская настольная игра", "Детям", "kids games boardgame family", "U", 1200, "Игра для семейного досуга", 5, 12),
    (1060, "Набор для сборки модели", "Творчество", "hobby model building craft", "U", 2100, "Модель для самостоятельной сборки", 12, 99),
]


def _columns(conn, table):
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _add_column(conn, table, name, declaration):
    if name not in _columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")


def init_db(db_path=None):
    """Create missing tables and add new fields without dropping legacy data."""
    path = str(db_path or DB_PATH)
    with connect_db(path) as conn:
        conn.executescript("""
        BEGIN IMMEDIATE;
        CREATE TABLE IF NOT EXISTS Gifts (
            gift_id INTEGER PRIMARY KEY, name TEXT, category TEXT, tags_en TEXT,
            gender TEXT, price REAL, description TEXT, image_url TEXT
        );
        CREATE TABLE IF NOT EXISTS Interactions (
            interaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER, recipient_id INTEGER, gift_id INTEGER,
            action TEXT, rating INTEGER
        );
        CREATE TABLE IF NOT EXISTS Recipients (
            recipient_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER, name TEXT, gender TEXT, age INTEGER, interests TEXT
        );
        CREATE TABLE IF NOT EXISTS Favorites (
            favorite_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL, recipient_id INTEGER NOT NULL,
            gift_id INTEGER NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(user_id, recipient_id, gift_id)
        );
        CREATE TABLE IF NOT EXISTS RecipientSimilarities (
            profile_id INTEGER NOT NULL,
            neighbor_profile_id INTEGER NOT NULL,
            similarity REAL NOT NULL,
            distance REAL NOT NULL,
            computed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY(profile_id, neighbor_profile_id)
        );
        """)
        # Additive migrations: existing tables and rows remain intact.
        _add_column(conn, "Gifts", "min_age", "INTEGER DEFAULT 0")
        _add_column(conn, "Gifts", "max_age", "INTEGER DEFAULT 120")
        _add_column(conn, "Gifts", "source", "TEXT DEFAULT 'catalog'")
        _add_column(conn, "Gifts", "product_url", "TEXT")
        _add_column(conn, "Gifts", "updated_at", "TEXT")
        _add_column(conn, "Interactions", "created_at", "TEXT")
        conn.execute("UPDATE Gifts SET min_age=0 WHERE min_age IS NULL")
        conn.execute("UPDATE Gifts SET max_age=120 WHERE max_age IS NULL")
        conn.execute("UPDATE Gifts SET source='catalog' WHERE source IS NULL OR source='' ")

        if "is_demo" not in _columns(conn, "Recipients"):
            _add_column(conn, "Recipients", "is_demo", "INTEGER NOT NULL DEFAULT 0")
            conn.execute("UPDATE Recipients SET is_demo=1 WHERE user_id=0 AND name IN ('[ТЕСТ] Алексей','[ТЕСТ] Мария','[ТЕСТ] Ирина')")
        _add_column(conn, "Interactions", "rating", "INTEGER")
        conn.execute("UPDATE Interactions SET rating=CASE action WHEN 'like' THEN 1 WHEN 'dislike' THEN -1 END WHERE rating IS NULL")
        # Keep the original seed records and append new IDs only when absent.
        conn.execute("""INSERT OR IGNORE INTO Gifts
            (gift_id,name,category,tags_en,gender,price,description,image_url,min_age,max_age,source)
            VALUES (1,'Спиннинг для рыбалки','Хобби и спорт','sport hobby fishing outdoor','M',2500,'Профессиональный спиннинг','https://images.unsplash.com/photo-1544551763-46a013bb70d5?w=800',14,99,'catalog')""")
        original = [
            (2, "Книга «Мастер и Маргарита»", "Книги", "books reading literature", "U", 800, "Классика в подарочном издании", "https://images.unsplash.com/photo-1544947950-fa07a98d237f?w=800", 14, 99, "catalog"),
            (3, "Кофемашина De'Longhi", "Электроника", "electronics appliances coffee kitchen", "U", 15000, "Автоматическая кофемашина", "https://images.unsplash.com/photo-1570968915860-54d5c301fa9f?w=800", 18, 99, "catalog"),
            (4, "Набор для выпечки", "Кулинария", "cooking baking kitchen pastry", "F", 3000, "Формы, скалка и кондитерский мешок", "https://images.unsplash.com/photo-1556910103-1c02745aae4d?w=800", 14, 99, "catalog"),
            (5, "Беспроводные наушники", "Электроника", "electronics music audio headphones", "U", 5000, "TWS-наушники с шумоподавлением", "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?w=800", 12, 99, "catalog"),
            (6, "Сертификат в спа", "Впечатления", "experience relax spa beauty massage", "F", 8000, "Расслабляющий массаж", "https://images.unsplash.com/photo-1544161515-4ab6ce6db874?w=800", 18, 99, "catalog"),
            (7, "Настольная игра Каркассон", "Игры", "games boardgames strategy fun", "U", 2000, "Стратегическая настольная игра", "https://images.unsplash.com/photo-1611891487122-207579d67d98?w=800", 8, 99, "catalog"),
            (8, "Смарт-часы", "Электроника", "electronics gadgets sport fitness", "M", 12000, "Умные часы и фитнес-трекер", "https://images.unsplash.com/photo-1523275335684-37898b6baf30?w=800", 14, 99, "catalog"),
            (9, "Парфюмерный набор", "Красота", "beauty perfume cosmetics fragrance", "F", 6000, "Набор миниатюр ароматов", "https://images.unsplash.com/photo-1541643600914-78b084683601?w=800", 18, 99, "catalog"),
            (10, "Механическая клавиатура", "Электроника", "electronics gaming pc keyboard", "M", 7000, "Клавиатура с RGB-подсветкой", "https://images.unsplash.com/photo-1595225476474-87563907a212?w=800", 14, 99, "catalog"),
        ]
        conn.executemany("""INSERT OR IGNORE INTO Gifts
            (gift_id,name,category,tags_en,gender,price,description,image_url,min_age,max_age,source)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)""", original)
        conn.executemany("""INSERT OR IGNORE INTO Gifts
            (gift_id,name,category,tags_en,gender,price,description,image_url,min_age,max_age,source)
            VALUES (?,?,?,?,?,?,?,?,?,?, 'catalog')""",
            [row[:7] + ("",) + row[7:] for row in EXTRA_GIFTS])

        # Category images are illustrative catalogue photos, not claims about exact models.
        category_images = {
            "Электроника": "https://images.unsplash.com/photo-1505740420928-5e560c06d30e?w=900",
            "Хобби и спорт": "https://images.unsplash.com/photo-1544551763-46a013bb70d5?w=900",
            "Книги": "https://images.unsplash.com/photo-1544947950-fa07a98d237f?w=900",
            "Кулинария": "https://images.unsplash.com/photo-1556910103-1c02745aae4d?w=900",
            "Впечатления": "https://images.unsplash.com/photo-1544161515-4ab6ce6db874?w=900",
            "Игры": "https://images.unsplash.com/photo-1611891487122-207579d67d98?w=900",
            "Красота": "https://images.unsplash.com/photo-1541643600914-78b084683601?w=900",
            "Дом и уют": "https://images.unsplash.com/photo-1616486338812-3dadae4b4ace?w=900",
            "Творчество": "https://images.unsplash.com/photo-1513364776144-60967b0f800f?w=900",
            "Детям": "https://images.unsplash.com/photo-1596461404969-9ae70f2830c1?w=900",
        }
        for category, image_url in category_images.items():
            conn.execute("UPDATE Gifts SET image_url=? WHERE category=? AND (image_url IS NULL OR TRIM(image_url)='')",
                         (image_url, category))

        # Legacy demo profiles belonged to account 0. Transfer their dependent
        # records in the same transaction before enforcing the composite keys.
        if conn.execute("SELECT 1 FROM Recipients WHERE is_demo=1 AND user_id=0").fetchone():
            conn.execute("PRAGMA defer_foreign_keys=ON")
            for table in ("Favorites", "Interactions"):
                conn.execute(f"""UPDATE {table} SET user_id=1 WHERE user_id=0 AND
                    recipient_id IN (SELECT recipient_id FROM Recipients WHERE is_demo=1 AND user_id=0)""")
            conn.execute("UPDATE Recipients SET user_id=1 WHERE is_demo=1 AND user_id=0")
        _migrate_foreign_keys(conn)
        violation = conn.execute("PRAGMA foreign_key_check").fetchone()
        if violation:
            raise ValueError(f"Некорректная ссылка в таблице {violation[0]}, строка {violation[1]}")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_gifts_price_gender ON Gifts(price,gender)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_gifts_category ON Gifts(category)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_interactions_user_recipient ON Interactions(user_id,recipient_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_interactions_gift ON Interactions(gift_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_favorites_user_recipient ON Favorites(user_id,recipient_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_similarity_profile ON RecipientSimilarities(profile_id, similarity)")

    return path


if __name__ == "__main__":
    print(f"База данных готова: {init_db()}")

